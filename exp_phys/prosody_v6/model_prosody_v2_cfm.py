"""Two conditional OT flows, entirely upstream of phonation. All clocks are 48 kHz samples."""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F

if __package__:
    from . import daemon_prosody_adapter as wire
    from .dataset_prosody import TOKEN_SIZES
    from .dataset_prosody_v2 import NULL_STYLE, TEXT_DIM
    from .model_prosody_v1 import _clock, _intervals, length_regulator, matched_contours
else:
    import daemon_prosody_adapter as wire
    from dataset_prosody import TOKEN_SIZES
    from dataset_prosody_v2 import NULL_STYLE, TEXT_DIM
    from model_prosody_v1 import _clock, _intervals, length_regulator, matched_contours

SIGMA_MIN = 1e-4
MIN_DURATION = .005001
DURATION_UNIT, PAUSE_UNIT = .08, .12  # seconds
DURATION_SCALE, PAUSE_SCALE = .6, .85  # natural log units
ST_SCALE, ENERGY_SCALE = 4., 1.


def sinusoidal(x, width):
    freq = torch.arange(width // 2, device=x.device, dtype=torch.float32)
    angles = x.float()[..., None] * torch.exp(freq * (-2 * math.log(10000.) / width))
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def ot_path(x0, x1, t, mask, sigma_min=SIGMA_MIN):
    """t is [batch,1,1]. Use independent N(0,I) starts on supported coordinates."""
    a = 1. - sigma_min
    x0, x1, t = x0.float(), x1.float(), t.float()
    xt = (1. - a*t)*x0 + t*x1
    return xt.masked_fill(~mask, 0.), (x1 - a*x0).masked_fill(~mask, 0.)


def _noise(shape, device, generator):
    return torch.randn(shape, device=device, generator=generator, dtype=torch.float32)


def _guide(x, scale):
    if scale == 1.:
        return x.float()
    cond, null = x.float().chunk(2)
    return null + scale * (cond - null)


def _both(x, scale):
    return x if scale == 1. else torch.cat([x, x])


def _generator(device, generator, seed):
    if generator is not None and seed is not None:
        raise ValueError("pass either a generator or a seed")
    return torch.Generator(device=device).manual_seed(seed) if seed is not None else generator


class PhoneEncoder(nn.Module):
    def __init__(self, width, heads, layers, text_dim, p_drop_text, p_uncond):
        super().__init__()
        self.width = width
        self.p_drop_text, self.p_uncond = p_drop_text, p_uncond
        self.embeddings = nn.ModuleList(nn.Embedding(size, width) for size in TOKEN_SIZES.values())
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width),
                                       nn.SiLU(), nn.Linear(width, width))
        self.style_emb = nn.Embedding(NULL_STYLE + 1, width)
        self.profile = nn.Linear(3, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0., batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)

    def forward(self, inputs, *, cfg=False, generator=None):
        tokens, valid = inputs["tokens"], inputs["mask"]
        b, length = valid.shape
        style, keep = inputs["style_id"], inputs["has_text"]
        if self.training:
            def draw():
                return torch.rand(b, device=tokens.device, generator=generator)
            style = style.masked_fill(draw() < self.p_uncond, NULL_STYLE)
            keep = keep & (draw() >= self.p_drop_text)
        # Project text once, even when evaluating both branches of CFG.
        text = self.text_proj(inputs["text"]) * keep[:, None, None]
        x = sum(emb(tokens[..., j]) for j, emb in enumerate(self.embeddings))
        x = x / math.sqrt(len(self.embeddings)) + self.profile(inputs["profile"])[:, None] + text
        x = x + sinusoidal(torch.arange(length, device=x.device), self.width)
        if cfg:
            style = torch.cat([style, torch.full_like(style, NULL_STYLE)])
            x, valid = torch.cat([x, x]), torch.cat([valid, valid])
        style = self.style_emb(style)[:, None]
        hidden = self.encoder(x + style, src_key_padding_mask=~valid)
        return hidden * valid[..., None], style


class AdaBlock(nn.Module):
    """ConvNeXt residual, FiLM-modulated by time with a zero-initialized residual gate."""
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 5, groups=width, padding=2*dilation, dilation=dilation)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mod = nn.Linear(width, 3*width)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))

    def forward(self, x, time, mask):
        shift, scale, gate = self.mod(time).chunk(3, dim=-1)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.ff(self.norm(h) * (1 + scale) + shift)
        return (x + gate*h) * mask


class Velocity(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.width = width
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.state = nn.Linear(2, width)
        self.blocks = nn.ModuleList(AdaBlock(width, 2**(i % 5)) for i in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t, context, valid):
        time = self.time(sinusoidal(t.reshape(-1)*1000., self.width))[:, None]
        mask = valid[..., None]
        h = (context + self.state(x) + time) * mask
        for block in self.blocks:
            h = block(h, time, mask)
        return self.out(h).float() * mask

    def training_flow(self, x1, support, context, valid, generator):
        t = torch.rand(len(x1), 1, 1, device=x1.device, generator=generator)
        xt, u = ot_path(_noise(x1.shape, x1.device, generator), x1, t, support)
        v = self(xt, t, context, valid).masked_fill(~support, 0.)
        return dict(v_pred=v, u_t=u, x1_hat=xt+(1.-t)*v, support=support)

    @torch.no_grad()
    def sample(self, context, valid, support, *, generator, temp, ode_steps, guidance_scale):
        if (not isinstance(ode_steps, int) or ode_steps < 1 or not math.isfinite(temp)
                or temp < 0 or not math.isfinite(guidance_scale)):
            raise ValueError("invalid sampler controls")
        x = _noise(support.shape, context.device, generator) * temp * support
        dt = 1. / ode_steps
        mask = _both(valid, guidance_scale)
        # Times are common to the entire minibatch, including both style branches.
        times = torch.arange(2*ode_steps, device=x.device, dtype=torch.float32) * (dt/2.)
        def velocity(state, i):
            result = self(_both(state, guidance_scale), times[i], context, mask)
            return _guide(result, guidance_scale) * support
        for i in range(0, 2*ode_steps, 2):
            mid = x + (.5*dt)*velocity(x, i)
            x = x + dt*velocity(mid, i+1)
        return x


class DurationPauseCFM(Velocity):
    def __init__(self, width, layers):
        super().__init__(width, layers)
        self.condition = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width))
        self.pause_head = nn.Linear(width, 1)

    def prepare(self, hidden, style):
        c = self.condition(hidden + style)
        return c, self.pause_head(c).squeeze(-1).float()

    @staticmethod
    def targets(target, valid, boundary):
        occurs = boundary & target["pause_occurs"]
        d = target["duration"].masked_fill(~valid, DURATION_UNIT)
        p = target["pause"].masked_fill(~occurs, PAUSE_UNIT)
        x1 = torch.stack([(d/DURATION_UNIT).log()/DURATION_SCALE,
                          (p/PAUSE_UNIT).log()/PAUSE_SCALE], -1)
        return x1, torch.stack([valid, occurs], -1)

    def timing(self, context, logit, valid, boundary, **sampler):
        active = boundary & (logit >= 0.)
        support = torch.stack([valid, active], -1)
        z = self.sample(context, valid, support, **sampler)
        d = DURATION_UNIT * (z[..., 0]*DURATION_SCALE).exp()
        p = PAUSE_UNIT * (z[..., 1]*PAUSE_SCALE).exp()
        return d.clamp_min(MIN_DURATION)*valid, p*active


class ContourCFM(Velocity):
    """Compute clock context and attention once, then share across all midpoint evaluations."""
    def __init__(self, width, layers, heads):
        super().__init__(width, layers)
        self.frames = nn.Linear(width + 5, width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.voicing_head = nn.Linear(width, 1)

    def prepare(self, hidden, style, clock, scale=1.):
        speech, valid = clock["speech"], clock["frame_mask"]
        index = _both(clock["owner"].clamp_min(0), scale)
        context = hidden.gather(1, index[..., None].expand(-1, -1, self.width))
        phase = clock["fraction"]
        progress = torch.arange(phase.size(1), device=phase.device)*wire.HOP / clock["samples"][:, None]
        cues = torch.stack([phase, (phase*math.pi).sin(), progress, speech, clock["pause_mask"]], -1)
        frame = torch.cat((context * _both(speech, scale)[..., None], _both(cues, scale)), -1)
        frame = self.frames(frame) + style
        valid = _both(valid, scale)
        attn, _ = self.attention(frame, frame, frame, key_padding_mask=~valid, need_weights=False)
        return self.norm(frame + attn) * valid[..., None]

    def logits(self, context):
        return self.voicing_head(context).squeeze(-1).float()


def _teacher_clock(timing, mask, frames=None):
    if (timing.dtype != torch.long or timing.shape != (len(mask), 2*mask.size(1)+2)
            or (timing < 0).any() or not torch.equal(timing[:, 1:-1:2] > 0, mask)
            or (timing[:, 2:-1:2].masked_select(~F.pad(mask[:, 1:], (0, 1))) != 0).any()):
        raise ValueError("invalid teacher timing")
    return _clock(timing, frames)


def _match_context(context, clock, targets):
    """Pull predicted context onto observed knots, without stretching any labels or noise.

    Reuse the v1 within-slot prediction coordinates. A deleted slot has no support.
    """
    pos = torch.arange(context.size(1), device=context.device, dtype=torch.float32)
    pos = pos.expand(context.size(0), -1)
    mapped, support = matched_contours(dict(clock=clock, semitone=pos, voicing_logit=pos,
                                            energy=pos), targets)
    x = mapped["semitone"]
    def get(i):
        return context.gather(1, i.long()[..., None].expand(-1, -1, context.size(2)))
    y = torch.lerp(get(x.floor()), get(x.ceil()), (x - x.floor()).to(context.dtype)[..., None])
    return y * support[..., None], support


def _losses(terms, distributed):
    """Within-utterance means, then equal weight per supported utterance across ranks."""
    nums, counts = [], []
    for values, mask in terms.values():
        n = mask.sum(1)
        nums.append((values.float().masked_fill(~mask, 0.).sum(1) / n.clamp_min(1)).sum())
        counts.append((n > 0).float().sum())
    numerators = torch.stack(nums)
    stats = torch.stack((numerators.detach(), torch.stack(counts)))
    if distributed:
        dist.all_reduce(stats)
    denom = stats[1].clamp_min(1)
    loss = (numerators / denom).sum() * (dist.get_world_size() if distributed else 1)
    return loss, dict(zip(terms, stats[0]/denom))


class ProsodyBrainV2(nn.Module):
    def __init__(self, width=192, heads=4, encoder_layers=4, duration_layers=4,
                 contour_layers=6, text_dim=TEXT_DIM, p_drop_text=.10, p_uncond=.15,
                 pause_pos_weight=1., smooth_weight=.05):
        super().__init__()
        if (min(width, heads, encoder_layers, duration_layers, contour_layers) < 1
                or width % 2 or width % heads or not 0 <= p_drop_text <= 1
                or not 0 <= p_uncond <= 1 or not 0 < pause_pos_weight < math.inf
                or not 0 <= smooth_weight < math.inf):
            raise ValueError("invalid planner configuration")
        self.config = dict(width=width, heads=heads, encoder_layers=encoder_layers,
                           duration_layers=duration_layers, contour_layers=contour_layers,
                           text_dim=text_dim, p_drop_text=p_drop_text, p_uncond=p_uncond,
                           pause_pos_weight=pause_pos_weight, smooth_weight=smooth_weight)
        self.encoder = PhoneEncoder(width, heads, encoder_layers, text_dim, p_drop_text, p_uncond)
        self.stage_a = DurationPauseCFM(width, duration_layers)
        self.stage_b = ContourCFM(width, contour_layers, heads)

    def forward(self, inputs, targets, *, predicted_mix=0., generator=None, distributed=False):
        """Train on recording timing or a sampled per-utterance clock. No targets enter the encoder."""
        if not 0 <= predicted_mix <= 1:
            raise ValueError("predicted_mix must lie in [0,1]")
        valid, boundary = inputs["mask"], inputs["boundary"] & inputs["mask"]
        hidden, style = self.encoder(inputs, generator=generator)
        cond, pause_logit = self.stage_a.prepare(hidden, style)
        pause_logit = pause_logit * boundary
        x1, support = self.stage_a.targets(targets, valid, boundary)
        a = self.stage_a.training_flow(x1, support, cond, valid, generator)
        timing = targets["timing"]
        if predicted_mix:
            # Sample independently from labels and detach the discrete clock.
            with torch.no_grad():
                duration, pause = self.stage_a.timing(
                    cond, pause_logit, valid, boundary, generator=generator,
                    temp=1., ode_steps=12, guidance_scale=1.)
                pred = _intervals(duration, pause, valid, .05, .30)
                choose = torch.rand(len(valid), 1, device=valid.device, generator=generator)
                timing = torch.where(choose < predicted_mix, pred, timing)
            clock = _clock(timing)
            context = self.stage_b.prepare(hidden, style, clock)
            context, frame_mask = _match_context(context, clock, targets)
        else:
            # Stage 5 already checked these intervals. Keep the common training
            # path free of host synchronizations for timing and frame count.
            clock = _clock(timing, targets["pitch_valid"].size(1))
            context = self.stage_b.prepare(hidden, style, clock)
            frame_mask = clock["frame_mask"]
        voicing_logit = self.stage_b.logits(context) * frame_mask
        uv = frame_mask & targets["pitch_valid"]
        voiced = uv & targets["voiced"]
        energy = frame_mask & targets["energy_mask"]
        x1 = torch.stack((targets["semitone"]/ST_SCALE, targets["energy"]/ENERGY_SCALE), -1)
        b = self.stage_b.training_flow(x1, torch.stack((voiced, energy), -1),
                                       context, frame_mask, generator)
        # Positive weighting shifts the optimal logit by log(weight). Compensate
        # in the training objective so the exposed logit retains a 0.5 threshold.
        w = self.config["pause_pos_weight"]
        event = F.binary_cross_entropy_with_logits(
            pause_logit + math.log(w), targets["pause_occurs"].float(),
            pos_weight=pause_logit.new_tensor(w), reduction="none")
        voicing = F.binary_cross_entropy_with_logits(
            voicing_logit, targets["voiced"].float(), reduction="none")
        delta_ok = targets["delta_mask"][:, 1:] & voiced[:, 1:] & voiced[:, :-1]
        delta = b["x1_hat"][..., 0].diff(dim=1)
        da = (a["v_pred"] - a["u_t"]).square()
        db = (b["v_pred"] - b["u_t"]).square()
        terms = dict(duration=(da[..., 0], valid), pause=(da[..., 1], support[..., 1]),
                     pause_bce=(event, boundary), f0=(db[..., 0], voiced),
                     energy=(db[..., 1], energy), vuv_bce=(voicing, uv),
                     smooth=(delta.square()*self.config["smooth_weight"], delta_ok))
        loss, stats = _losses(terms, distributed)
        return dict(loss=loss, terms=stats, stage_a=a, stage_b=b, clock=clock,
                    pause_logit=pause_logit, voicing_logit=voicing_logit, frame_mask=frame_mask)

    @contextmanager
    def _evaluating(self):
        was_training = self.training
        try:
            self.eval()
            yield
        finally:
            self.train(was_training)

    def _timing(self, inputs, hidden, style, teacher, sampler):
        valid, boundary = inputs["mask"], inputs["boundary"] & inputs["mask"]
        context, logit = self.stage_a.prepare(hidden, style)
        logit = _guide(logit, sampler["guidance_scale"]) * boundary
        if teacher is None:
            duration, pause = self.stage_a.timing(context, logit, valid, boundary, **sampler)
        else:
            duration, pause = teacher[:, 1:-1:2]/wire.FS, teacher[:, 2:-1:2]/wire.FS
        return dict(duration=duration, pause=pause, pause_logit=logit)

    @torch.no_grad()
    def predict_timing(self, inputs, *, seed=None, generator=None, guidance_scale=1.,
                       temp=1., ode_steps=12):
        """Stage A only, for the Rust probe before the actual contour clock is known."""
        with self._evaluating():
            rng = _generator(inputs["mask"].device, generator, seed)
            hidden, style = self.encoder(inputs, cfg=guidance_scale != 1.)
            sampler = dict(generator=rng, guidance_scale=guidance_scale, temp=temp, ode_steps=ode_steps)
            return self._timing(inputs, hidden, style, None, sampler)

    @torch.no_grad()
    def predict(self, inputs, *, t0=.05, tail=.30, seed=None, generator=None,
                guidance_scale=1., temp=1., ode_steps=12, anchor_hz=None, teacher_timing=None):
        with self._evaluating():
            valid = inputs["mask"]
            rng = _generator(valid.device, generator, seed)
            sampler = dict(generator=rng, guidance_scale=guidance_scale, temp=temp, ode_steps=ode_steps)
            hidden, style = self.encoder(inputs, cfg=guidance_scale != 1.)
            if teacher_timing is not None:
                clock = _teacher_clock(teacher_timing, valid)
            out = self._timing(inputs, hidden, style, teacher_timing, sampler)
            if teacher_timing is None:
                clock = length_regulator(out["duration"], out["pause"], valid, t0=t0, tail=tail)
            context = self.stage_b.prepare(hidden, style, clock, guidance_scale)
            frames = clock["frame_mask"]
            uv = _guide(self.stage_b.logits(context), guidance_scale) * frames
            # Match training support: Stage B OT flow is masked to (voiced, energy)
            # with zeros on unvoiced/pause frames; injecting N(0,1) onto unvoiced
            # frames leaks erratic drift through the dilated conv stack.
            voiced = (uv >= 0) & frames
            speech_mask = (clock["speech"] > 0.5) & frames
            voiced = torch.where(voiced.any(1, keepdim=True), voiced, speech_mask)
            voiced = torch.where(voiced.any(1, keepdim=True), voiced, frames)
            energy_sup = torch.where(speech_mask.any(1, keepdim=True), speech_mask, frames)
            support = torch.stack((voiced, energy_sup), -1)
            z = self.stage_b.sample(context, frames, support, **sampler)
            st_raw, energy = z[..., 0]*ST_SCALE, z[..., 1]*ENERGY_SCALE
            # Linearly interpolate semitones across unvoiced/pause frames from
            # nearest voiced endpoints (holding boundary values, zeroing pad).
            st = st_raw.clone()
            seq_len = st.size(1)
            idx_t = torch.arange(seq_len, device=st.device)[None, :]
            left = torch.where(voiced, idx_t, -1).cummax(1).values
            right = torch.where(voiced, idx_t, seq_len).flip(1).cummin(1).values.flip(1)
            has_l, has_r = left >= 0, right < seq_len
            li, ri = left.clamp_min(0), right.clamp_max(seq_len - 1)
            lv, rv = st_raw.gather(1, li), st_raw.gather(1, ri)
            denom = (ri - li).clamp_min(1).to(st.dtype)
            frac = (idx_t - li).to(st.dtype) / denom
            interp = torch.where(has_l & has_r, torch.lerp(lv, rv, frac),
                                 torch.where(has_l, lv, rv))
            st = torch.where(voiced, st_raw, interp) * frames
            if anchor_hz is None:
                anchor = torch.where(inputs["profile"][:, 0].bool(),
                                     wire.BASE["female"], wire.BASE["male"])
            else:
                anchor = torch.as_tensor(anchor_hz, dtype=torch.float32, device=valid.device)
                anchor = anchor.reshape(-1).expand(len(valid))
                if not torch.isfinite(anchor).all() or (anchor <= 0).any():
                    raise ValueError("expected positive finite anchor_hz")
            out.update(clock=clock, semitone=st, voicing_logit=uv, energy=energy,
                       f0_hz=anchor[:, None] * torch.exp2(st/12) * frames,
                       pressure=energy.exp() * clock["speech"])
            return out

    def predict_on_timing(self, inputs, teacher_timing, **kwargs):
        """Use the exact sample intervals returned by the Rust phone_teacher probe."""
        return self.predict(inputs, teacher_timing=teacher_timing, **kwargs)
