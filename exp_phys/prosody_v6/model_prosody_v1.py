"""Text-only prosody planning and support-aware supervision on a 100 Hz clock."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F

if __package__:
    from .dataset_prosody import TOKEN_SIZES, FS, HOP
    from .daemon_prosody_adapter import build_plan_payload, pitch_track, schedule_phrases
else:
    from dataset_prosody import TOKEN_SIZES, FS, HOP
    from daemon_prosody_adapter import build_plan_payload, pitch_track, schedule_phrases


def _intervals(duration, pause, mask, t0, tail):
    """Half-up rounding of cumulative seconds at 48 kHz, never per segment."""
    if (duration.ndim != 2 or duration.shape != pause.shape or duration.shape != mask.shape
            or mask.dtype != torch.bool or not math.isfinite(t0) or not math.isfinite(tail)
            or min(t0, tail) < 0):
        raise ValueError("invalid regulator geometry")
    invalid = (~torch.isfinite(duration) | ~torch.isfinite(pause)
               | ((duration <= 0) & mask) | (pause < 0)
               | (~mask & ((duration != 0) | (pause != 0))))
    if invalid.any() or (~mask[:, 0]).any() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("invalid or non-contiguous phone timing")
    if (pause.masked_select(~F.pad(mask[:, 1:], (0, 1))) != 0).any():
        raise ValueError("last phone cannot own a pause")
    middle = torch.stack([duration, pause], -1).flatten(1).double()
    edge = middle[:, :1]
    seconds = torch.cat((torch.full_like(edge, t0), middle, torch.full_like(edge, tail)), 1)
    ends = torch.floor(seconds.cumsum(1) * FS + .5).long()
    intervals = torch.diff(ends, dim=1, prepend=torch.zeros_like(ends[:, :1]))
    if ((seconds > 0) & (intervals <= 0)).any():
        raise ValueError("positive interval collapsed or overflowed at sample precision")
    return intervals


def _clock(intervals, frames=None):
    # Slots: 0 lead, 1 speech, 2 pause, ..., 2L+1 tail. Empty slots own no knots.
    endpoints = intervals.cumsum(1)
    samples = endpoints[:, -1]
    if frames is None:
        frames = int((samples.max() + HOP - 1) // HOP)
    t = torch.arange(frames, device=intervals.device)[None, :] * HOP
    slot = torch.searchsorted(endpoints, t.expand(len(samples), -1).contiguous(), right=True)
    valid = t < samples[:, None]
    slot = slot.clamp_max(intervals.size(1)-1)
    speech = valid & (slot % 2 == 1) & (slot < intervals.size(1)-1)
    pause = valid & (slot % 2 == 0) & (slot > 0)
    owner = torch.where(speech, (slot-1)//2, -1)
    length = intervals.gather(1, slot)
    start = endpoints.gather(1, slot) - length
    fraction = torch.where(valid, (t-start) / length.clamp_min(1), 0.)
    return dict(intervals=intervals, endpoints=endpoints, samples=samples, slot=slot,
                frame_mask=valid, speech=speech, pause_mask=pause, owner=owner, fraction=fraction)


def length_regulator(duration, pause, mask, *, t0=0., tail=0.):
    return _clock(_intervals(duration, pause, mask, t0, tail))


def _group_mean(x, group, mask):
    """Pool and broadcast within each phrase or syllable, ignoring all padding."""
    weight = mask.unsqueeze(-1).to(x.dtype)
    index = group.unsqueeze(-1)
    sums = torch.zeros_like(x).scatter_add(1, index.expand_as(x), x * weight)
    counts = torch.zeros_like(weight).scatter_add(1, index, weight)
    return (sums / counts.clamp_min(1)).gather(1, index.expand_as(x)) * weight


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Sequential(nn.Conv1d(width, width, 5, dilation=dilation,
                                             padding=2*dilation, groups=width),
                                  nn.Conv1d(width, 2*width, 1), nn.GLU(dim=1),
                                  nn.Conv1d(width, width, 1))

    def forward(self, x, valid):
        y = self.conv((self.norm(x) * valid).transpose(1, 2)).transpose(1, 2)
        return (x + y) * valid


class ProsodyBrainV1(nn.Module):
    """Predict the central schedule. Teacher timing enters only after all phone heads."""
    def __init__(self, width=192, blocks=4, heads=6, temporal_width=96):
        super().__init__()
        self.config = dict(width=width, blocks=blocks, heads=heads, temporal_width=temporal_width)
        self.embeddings = nn.ModuleDict({k: nn.Embedding(n, width) for k, n in TOKEN_SIZES.items()})
        self.condition = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("freq", torch.exp(torch.arange(0, width, 2) * (-math.log(10000)/width)))
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0., batch_first=True,
                                       activation="gelu", norm_first=True) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.rate_head = nn.Linear(width, 1)
        self.duration_head = nn.Linear(width, 2)
        self.pause_head = nn.Linear(width, 3)
        self.diph_head = nn.Linear(width, 1)
        self.prominence_head = nn.Linear(width, 1)
        self.to_frames = nn.Linear(width + 7, temporal_width)
        self.temporal = nn.ModuleList([TemporalBlock(temporal_width, d) for d in (1, 2, 4, 8)])
        self.frame_norm = nn.LayerNorm(temporal_width)
        self.pitch_head = nn.Linear(temporal_width, 1)
        self.voicing_head = nn.Linear(temporal_width, 1)
        self.pressure_head = nn.Linear(temporal_width, 1)
        # Start near 80 ms per phone and 120 ms per positive pause.
        for head in (self.rate_head, self.duration_head, self.pause_head):
            nn.init.normal_(head.weight, std=.01)
            nn.init.zeros_(head.bias)

    def _encode(self, tokens, phrase, syllable, boundary, profile, mask, word, f_ref):
        if (boundary & (~mask | ~F.pad(mask[:, 1:], (0, 1)) | ~tokens[:, :, 8].bool())).any():
            raise ValueError("nonlexical pause candidate")
        pos = torch.arange(tokens.size(1), device=tokens.device)[:, None] * self.freq
        x = sum(e(tokens[:, :, j]) for j, e in enumerate(self.embeddings.values()))
        x = x / math.sqrt(len(self.embeddings)) + self.condition(profile)[:, None]
        x = x + torch.cat((pos.sin(), pos.cos()), -1)[None, :, :x.size(-1)]
        for layer in self.encoder:
            x = layer(x, src_key_padding_mask=~mask)
        x = self.norm(x) * mask[..., None]
        rate = self.rate_head(_group_mean(x, phrase, mask)).squeeze(-1)
        d, ds = self.duration_head(x).unbind(-1)
        logit, p, ps = self.pause_head(x).unbind(-1)
        # Central speech seconds remain strictly above Rust's 5 ms input threshold.
        mu = torch.logaddexp(d-rate+math.log(.075), d.new_tensor(math.log(.005001)))
        pause_mu = p + math.log(.12)
        duration = mu.exp() * mask
        pause = pause_mu.exp() * (boundary & (logit >= 0))
        prominence = self.prominence_head(_group_mean(x, syllable, mask)).squeeze(-1)
        share = self.diph_head(x).squeeze(-1).sigmoid()
        params = dict(rate=rate, log_duration=mu, duration_log_std=F.logsigmoid(ds),
                      pause_logit=logit, log_pause=pause_mu, pause_log_std=F.logsigmoid(ps),
                      duration=duration, pause=pause, prominence=prominence,
                      child_share=share)
        return x, params

    def forward(self, inputs, *, teacher=None, predicted_mix=0., t0=.05, tail=.30):
        """Use measured timing per utterance with probability 1-predicted_mix."""
        if not 0 <= predicted_mix <= 1:
            raise ValueError("predicted_mix outside [0,1]")
        x, out = self._encode(**inputs)
        mask = inputs["mask"]
        if teacher is None or predicted_mix == 1:
            timing = _intervals(out["duration"], out["pause"], mask, t0, tail)
        else:
            if (teacher.dtype != torch.long or teacher.shape != (len(x), 2*x.size(1)+2)
                    or (teacher < 0).any() or not torch.equal(teacher[:, 1:-1:2] > 0, mask)):
                raise ValueError("invalid teacher intervals")
            timing = teacher
            if predicted_mix:
                pred = _intervals(out["duration"], out["pause"], mask, t0, tail)
                choose = torch.rand(len(x), 1, device=x.device) < predicted_mix
                timing = torch.where(choose, pred, teacher)
        clock = _clock(timing)
        idx = clock["owner"].clamp_min(0)
        speech = clock["speech"]
        context = x.gather(1, idx[..., None].expand(-1, -1, x.size(-1))) * speech[..., None]
        phase = clock["fraction"]
        t = torch.arange(idx.size(1), device=x.device)[None, :] * HOP
        progress = t / clock["samples"][:, None]
        cues = torch.stack((phase, torch.sin(phase * math.pi), progress,
                            speech, clock["pause_mask"],
                            out["prominence"].gather(1, idx) * speech,
                            out["rate"].gather(1, idx) * speech), -1)
        valid = clock["frame_mask"][..., None]
        y = self.to_frames(torch.cat((context, cues), -1)) * valid
        for block in self.temporal:
            y = block(y, valid)
        y = self.frame_norm(y)
        semitone = self.pitch_head(y).squeeze(-1)
        energy = self.pressure_head(y).squeeze(-1)
        out.update(clock=clock, semitone=semitone, voicing_logit=self.voicing_head(y).squeeze(-1),
                   energy=energy, pressure=energy.exp() * speech,
                   f0_hz=inputs["f_ref"][:, None] * torch.exp2(semitone / 12))
        return out

    @torch.inference_mode()
    def predict(self, inputs, *, t0=.05, tail=.30):
        """Accept only collate_inputs output. All durations and pitch commands are predicted."""
        training = self.training
        try:
            self.eval()
            out = self(inputs, t0=t0, tail=tail)
            out["predicted_clock"] = (t0, tail)
            return out
        finally:
            self.train(training)


def prediction_payload(prediction, index, *, utterance_id, text, body, phrases, t0, tail):
    """Materialize one central contour including UV drive. The source still gates voicing.

    Pressure is a relative RMS proxy. Each full speech knot owns one 10 ms
    multiplier; pauses, lead and tail receive no accent commands.
    """
    clock = prediction["clock"]
    count = sum(len(p["segments"]) for p in phrases)
    duration = prediction["duration"][index]
    if count != int((duration > 0).sum()) or not torch.all(duration[:count] > 0):
        raise ValueError("prediction does not match parent inventory")
    if prediction.get("predicted_clock") != (t0, tail):
        raise ValueError("require predict() output on this lead and tail clock")
    durs = duration[:count].tolist()
    pauses = prediction["pause"][index, :count].tolist()
    split = schedule_phrases(phrases, pauses)
    valid = clock["frame_mask"][index]
    track = pitch_track(prediction["f0_hz"][index, valid].tolist())
    pressure = prediction["pressure"][index, valid]
    if not torch.isfinite(pressure).all():
        raise ValueError("nonfinite pressure")
    # A frame starting in speech can straddle the start of a scheduled rest.
    # Apply only full 10 ms accents, never extending a residual through a gap.
    ends = clock["endpoints"][index, 1:2*count:2]
    stops = prediction["pause"][index, :count] > 0
    stops[-1] = True
    rest_starts = ends[stops]
    knots = torch.arange(len(pressure), device=ends.device) * HOP
    next_rest = torch.searchsorted(rest_starts, knots, right=True).clamp_max(len(rest_starts)-1)
    full = clock["speech"][index, valid] & (knots + HOP <= rest_starts[next_rest])
    spans = [[i/100, (i+1)/100, min(1.52, max(.5, v))]
             for i, v in enumerate(pressure.masked_fill(~full, 0.).tolist()) if v > 0]
    return build_plan_payload(utterance_id, text, body, split, durs, track,
                              t0=t0, tail=tail, breath_mul_spans=spans)


def matched_contours(out, targets):
    """Sample predictions at observed *relative* coordinates within each matching slot.

    Never interpolate target labels. A deleted pause or sub-knot phone with no
    predicted center has no contour support. Its timing error remains supervised.
    """
    ref = _clock(targets["timing"], targets["pitch_valid"].size(1))
    clock = out["clock"]
    slot = ref["slot"]
    end = clock["endpoints"].gather(1, slot)
    length = clock["intervals"].gather(1, slot)
    start = end - length
    first, last = (start + HOP-1)//HOP, (end-1)//HOP
    supported = ref["frame_mask"] & (first <= last)
    # Work from exact sample offsets, avoiding a float32 phase round trip
    # even for the identity mapping under teacher forcing.
    ref_length = targets["timing"].gather(1, slot)
    ref_start = ref["endpoints"].gather(1, slot) - ref_length
    knots = torch.arange(slot.size(1), device=slot.device) * HOP
    x = (start + (knots-ref_start).double() * length / ref_length.clamp_min(1)) / HOP
    x = torch.where(supported, x.clamp(min=first, max=last), 0.)
    lo, hi = x.floor().long(), x.ceil().long()
    weight = (x-lo).float()
    def sample(y):
        return torch.lerp(y.gather(1, lo), y.gather(1, hi), weight)
    return {k: sample(out[k]) for k in ("semitone", "voicing_logit", "energy")}, supported


def _nll(value, mu, log_std):
    return .5 * ((value-mu) * (-log_std).exp()).square() + log_std + .5*math.log(2*math.pi)


def _huber(error):
    return F.huber_loss(error, torch.zeros_like(error), reduction="none")


def prosody_loss(out, batch, *, distributed=False):
    """Mean over supported events per utterance, then over supported utterances.

    DDP averages gradients. Weight local numerators by world size / global
    supported utterances, and reduce detached numerators for exact reporting.
    """
    inp, target = batch["inputs"], batch["targets"]
    valid, boundary = inp["mask"], inp["boundary"]
    duration, pause = target["duration"], target["pause"]
    occurs = target["pause_occurs"]
    contour, matched = matched_contours(out, target)
    uv = matched & target["pitch_valid"]
    voiced = uv & target["voiced"]
    dp = contour["semitone"] - target["semitone"]
    delta = target["delta_mask"][:, 1:] & voiced[:, :-1] & voiced[:, 1:]
    prom = target["prominence_mask"] & valid
    # Boundary time includes preceding expected gaps, not the current gap.
    def ends(d, g):
        return torch.cumsum(d+g, 1)-g
    expected = out["pause_logit"].sigmoid() * out["log_pause"].exp() * boundary
    boundary_error = ends(out["duration"], expected) - ends(duration, pause)
    terms = {}
    def add(name, values, mask):
        count = mask.flatten(1).sum(1)
        total = values.masked_fill(~mask, 0.).flatten(1).sum(1)
        terms[name] = ((total / count.clamp_min(1)).sum(), count.sum(), (count > 0).sum())
    add("duration", _nll(duration.masked_fill(~valid, 1.).log(), out["log_duration"],
                         out["duration_log_std"]), valid)
    add("boundary", _huber(boundary_error), valid)
    add("speech_time", _huber((out["duration"] - duration).sum(1, keepdim=True)), valid.any(1, True))
    add("pause_bce", F.binary_cross_entropy_with_logits(out["pause_logit"], occurs.float(),
                                                        reduction="none"), boundary)
    add("pause_duration", _nll(target["log_pause"], out["log_pause"], out["pause_log_std"]),
        boundary & occurs)
    add("diphthong", _huber(out["child_share"] - target["child_proportions"][..., 0]),
        valid & inp["tokens"][:, :, 9].bool())
    add("pitch", _huber(dp), voiced)
    add("delta", _huber(dp.diff(dim=1)), delta)
    add("voicing", F.binary_cross_entropy_with_logits(contour["voicing_logit"],
                                                      target["voiced"].float(), reduction="none"), uv)
    add("energy", _huber(contour["energy"]-target["energy"]), matched & target["energy_mask"])
    add("prominence", _huber(out["prominence"]-target["prominence"]), prom)
    def pair(x):
        return x[:, :, None] - x[:, None, :]
    order = pair(target["prominence"])
    eligible = prom[:, :, None] & prom[:, None, :] & (pair(inp["phrase"]) == 0) & (order > 0)
    add("rank", F.softplus(-pair(out["prominence"])), eligible)
    names = tuple(terms)
    numerators, support, utterances = (torch.stack(xs) for xs in zip(*terms.values()))
    stats = torch.stack((numerators.detach(), support, utterances))
    world = 1
    if distributed:
        world = dist.get_world_size()
        dist.all_reduce(stats)
    denom = stats[2].clamp_min(1)
    loss = (numerators * world / denom).sum()
    return loss, dict(terms=dict(zip(names, stats[0]/denom)),
                      support=dict(zip(names, stats[1].long())),
                      utterances=dict(zip(names, stats[2].long())))
