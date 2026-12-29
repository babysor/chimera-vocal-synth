#!/usr/bin/env python3
"""Whole-recording, envelope-only alignment. Run once with four visible GPUs.

The daemon is single-owner. Each GPU worker owns a disjoint set of packed
shards. The NumPy DP and timeline functions are usable without PyTorch.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

if __package__:
    from .train_diff_brain import ROOT, _read_audio, _save_new, blocked_texts, read_manifest, torch
    from .physical_speaker_encoder import assert_disjoint_refs, recording_keys, reference_stats, text_key
    from .loss_v2 import FS, HOP, mel_matrix, pitch_targets
else:
    from train_diff_brain import ROOT, _read_audio, _save_new, blocked_texts, read_manifest, torch
    from physical_speaker_encoder import assert_disjoint_refs, recording_keys, reference_stats, text_key
    from loss_v2 import FS, HOP, mel_matrix, pitch_targets

CACHE_VERSION = 2
STEP, TAIL = 240, .3
CENTROIDS = dict(silence=(.05, .05), closure=(.2, .1), release=(.45, .85),
                 frication=(.3, .9), vowel=(.9, .6), sonorant=(.75, .4))
MANNERS = ("", "vowel", "stop", "nasal", "fricative", "affricate",
           "approximant", "lateral", "tap", "trill", "glottal")
VOICELESS = set("p t t̪ ʈ c k q ʔ ɸ f θ s ʃ ʂ ç x χ ħ h ɬ ts tʃ ɕ tɕ tʂ pf".split())


def align_dp(energy, kinds, nominal_hops, uid="input",
             mms_speech=None, mms_pos=None, phase_u=None):
    """Prefix-sum DP over all integer end times. Return J+1 hop boundaries."""
    e = np.asarray(energy, dtype=np.float64)
    d0 = np.asarray(nominal_hops, dtype=np.float64)
    if (e.ndim != 2 or e.shape[1] != 2 or not len(e) or d0.shape != (len(kinds),)
            or not np.isfinite(e).all() or not np.isfinite(d0).all()):
        raise ValueError(f"{uid}: invalid DP input")
    n = len(e)
    prefix = {}
    for k, center in CENTROIDS.items():
        hop_cost = ((e - center) ** 2).sum(1)
        if mms_speech is not None:
            sp = np.asarray(mms_speech, dtype=np.float64)
            hop_cost = hop_cost + (2.5 * sp if k == "silence" else 2.5 * (1.0 - sp))
        prefix[k] = np.r_[0., np.cumsum(hop_cost)]
    mms_pos_ends = None
    if mms_pos is not None and phase_u is not None:
        mms_pos_ends = np.r_[0.0, np.asarray(mms_pos, dtype=np.float64)]
    prev = np.full(n + 1, np.inf)
    prev[0] = 0.
    back = np.full((len(kinds), n + 1), -1, np.int32)
    times = np.arange(n + 1)
    for j, (kind, nominal) in enumerate(zip(kinds, d0)):
        if kind not in prefix or nominal < 0 or (kind != "silence" and nominal == 0):
            raise ValueError(f"{uid}: invalid phase {j} {kind} {nominal}")
        c = prefix[kind]
        base = prev - c
        if kind == "silence":
            best = np.minimum.accumulate(base)
            back[j] = np.maximum.accumulate(np.where(base == best, times, 0))
            prev = c + best
            continue
        lo, hi = max(1, math.floor(.25 * nominal)), min(n, math.ceil(4.0 * nominal))
        if lo > hi:
            raise ValueError(f"{uid}: impossible duration at phase {j}")
        durations = np.arange(hi, lo - 1, -1)
        # A strided view of prev[t-d]-C[t-d] for all reachable (t,d).
        view = np.lib.stride_tricks.sliding_window_view(
            np.pad(base[:n + 1 - lo], (hi - lo, 0), constant_values=np.inf), len(durations))
        scores = view + 1.0 * np.log(durations / nominal) ** 2
        choice = scores.argmin(1)
        prev = np.full(n + 1, np.inf)
        prev[lo:] = c[lo:] + scores[times[:len(choice)], choice]
        if mms_pos_ends is not None:
            prev[lo:] = prev[lo:] + 1.5 * ((mms_pos_ends[lo:] - float(phase_u[j])) / 0.08) ** 2
        back[j, lo:] = times[lo:] - durations[choice]
    if not np.isfinite(prev[n]):
        raise ValueError(f"{uid}: impossible path through {len(kinds)} phases to hop {n}")
    ends = np.empty(len(kinds) + 1, dtype=np.int64)
    ends[-1] = n
    for j in reversed(range(len(kinds))):
        ends[j] = back[j, ends[j + 1]]
    if ends[0] != 0 or np.any(np.diff(ends) < 0):
        raise ValueError(f"{uid}: bad DP backtrack")
    return ends


def _silent(seg):
    return seg["kind"] in ("silence", "pause", "sil") or seg["ipa"] in ("", "_")


def _phases(segments, end, uid):
    """Preserve the expanded segment index through split closure/release."""
    kinds, phones, bounds = [], [], [0.]
    def add(kind, phone, stop):
        kinds.append(kind)
        phones.append(phone)
        bounds.append(stop)

    for i, seg in enumerate(segments):
        a, b, kind, ipa = seg["t0"], seg["t1"], seg["kind"], seg["ipa"]
        if not (math.isfinite(a) and math.isfinite(b) and a >= bounds[-1] - 1e-9 and b > a):
            raise ValueError(f"{uid}: invalid segment {i} {seg}")
        if i == 0 or a > bounds[-1] + 1e-9:
            add("silence", -1, a)
        if _silent(seg):
            add("silence", i, b)
        elif kind in ("stop", "affricate"):
            if kind == "stop":
                split = .55 if ipa in VOICELESS else .75
            else:
                split = .5
            add("closure", i, a + split * (b - a))
            add("release" if kind == "stop" else "frication", i, b)
        elif kind in ("fricative", "aspiration") or (kind == "glottal" and ipa in ("h", "ɦ")):
            add("frication", i, b)
        elif kind == "tap" or (kind == "glottal" and ipa == "ʔ"):
            add("closure", i, b)
        elif kind == "vowel":
            add("vowel", i, b)
        elif kind in ("nasal", "approximant", "lateral", "trill"):
            add("sonorant", i, b)
        else:
            raise ValueError(f"{uid}: unknown phone {i} {kind}/{ipa}/")
    if not segments or not math.isclose(end, bounds[-1], rel_tol=0., abs_tol=1e-8):
        raise ValueError(f"{uid}: cached segment/plan end mismatch")
    add("silence", -1, end + TAIL)
    return kinds, np.array(phones), np.array(bounds)


def _phone_data(segments, raw, uid):
    """Read the actual categorical flags and verify cached segment membership."""
    cats = np.zeros((len(segments), 5), np.float32)
    final = np.empty(len(segments), np.int64)
    last = len(segments) - 1
    times = np.arange(len(raw)) * .01
    active = np.zeros(len(raw), bool)
    for i in reversed(range(len(segments))):
        seg = segments[i]
        a, b = seg["t0"], seg["t1"]
        if _silent(seg):
            continue
        start, stop = np.searchsorted(times, [a, b])
        active[start:stop] = True
        rows = raw[start:stop]
        t = times[start:stop]
        if i + 1 < len(segments) and (_silent(segments[i + 1]) or segments[i + 1]["t0"] > b + 1e-9):
            last = i
        elif start < stop and rows[-1, 29] == 1.0 and t[-1] < segments[last]["t1"] - .15:
            # Rust render.rs marks zero-pause phrase boundaries via `boundaries[i]`;
            # infer those boundaries from col 29 while still validating all other knots.
            last = i
        final[i] = last
        kind = seg["kind"]
        if kind == "aspiration" or (kind == "glottal" and seg["ipa"] == "h"):
            kind = "fricative"
        manner = MANNERS.index(kind)
        # Extremely short expanded targets may not intersect a daemon knot.
        unvoiced = raw[start, 23] if start < stop else float(seg["ipa"] in VOICELESS)
        cats[i] = (manner == 1, manner in (1, 3, 6, 7), unvoiced,
                   manner / 10., (seg.get("stress") or 0) / 2.)
        end_time = segments[last]["t1"]
        if (np.any(rows[:, 21:26] != cats[i]) or
                np.any(abs(rows[:, 26] - (t - a) / (b - a)) > 2e-5) or
                np.any(abs(rows[:, 27] - min(.5, b - a)) > 2e-6) or
                np.any(rows[:, 29] != ((i == last) | (t >= end_time - .15)))):
            raise ValueError(f"{uid}: daemon replan or phone mismatch at {i} ({seg['ipa']})")
    if np.any(raw[~active, 21:28] != 0) or np.any(raw[~active, 29] != 0):
        raise ValueError(f"{uid}: unexpected active phone outside cached timeline")
    return cats, final


def warp_plan(plan, info, energy, samples, uid, mms_speech=None, mms_pos=None):
    """Warp plan time only. No pitch, voicing or target PCM is visible here."""
    raw, end, segments = plan["features"], plan["end"], info["segments"]
    if (info["id"] != uid or plan["stem"] != uid or not math.isfinite(end)
            or not math.isclose(end, info["end"], abs_tol=1e-8, rel_tol=0)
            or not math.isclose(plan["dt"], .01, abs_tol=1e-8)
            or raw.shape != (plan["n_frames"], 31) or len(raw) != math.ceil((end + TAIL) / .01)
            or not np.isfinite(raw).all() or not np.all(raw[:, 30] == raw[0, 30])
            or len(energy) != (samples + STEP - 1) // STEP):
        raise ValueError(f"{uid}: inconsistent plan ID, geometry, rate or end")
    kinds, phones, src = _phases(segments, end, uid)
    cats, final = _phone_data(segments, raw, uid)
    phase_u = np.clip(src[1:] / max(end, 1e-6), 0.0, 1.0)
    hops = align_dp(energy, kinds, np.diff(src) * (FS / STEP), uid,
                    mms_speech=mms_speech, mms_pos=mms_pos, phase_u=phase_u)
    dst = np.minimum(hops * STEP, samples)
    if dst[-1] != samples or np.any(np.diff(dst)[np.array(kinds) != "silence"] <= 0):
        raise ValueError(f"{uid}: incomplete or collapsed phone")
    first = np.full(len(segments), samples, np.int64)
    last = np.zeros(len(segments), np.int64)
    for j, phone in enumerate(phones):
        if phone >= 0:
            first[phone] = min(first[phone], dst[j])
            last[phone] = dst[j + 1]
    knots = np.arange(0, samples, HOP)
    j = np.searchsorted(dst, knots, side="right") - 1
    alpha = (knots - dst[j]) / (dst[j + 1] - dst[j])
    original = (src[j] + alpha * (src[j + 1] - src[j])) * 100
    lo = np.minimum(original.astype(int), len(raw) - 1)
    hi = np.minimum(lo + 1, len(raw) - 1)
    warped = np.zeros((len(knots), 31), np.float32)
    warped[:, :21] = raw[lo, :21] + (original - lo)[:, None] * (raw[hi, :21] - raw[lo, :21])
    on = (np.array(kinds)[j] != "silence")
    i = phones[j[on]]
    dur = last[i] - first[i]
    warped[on, 21:26] = cats[i]
    warped[on, 26] = (knots[on] - first[i]) / dur
    warped[on, 27] = np.minimum(dur / FS, .5)
    warped[:, 28] = np.clip((knots - first[0]) / max(1, last[-1] - first[0]), 0., 1.)
    warped[on, 29] = (i == final[i]) | (knots[on] >= last[final[i]] - .15 * FS)
    warped[:, 30] = raw[0, 30]
    timeline = dict(segments=segments, phase=kinds, phone=phones.tolist(),
                    planned_voicing=[not _silent(s) and bool(cats[i, 2] == 0)
                                     for i, s in enumerate(segments)],
                    plan_seconds=src.tolist(), audio_samples=dst.tolist(),
                    aligned_phones=np.stack((first, last), 1).tolist())
    return warped, timeline


def onsets(track):
    """0→1 transitions with three observed off and three observed on knots."""
    track = np.asarray(track, bool)
    if len(track) < 6:
        return np.empty(0, dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(track, 6)
    return np.flatnonzero(~windows[:, :3].any(1) & windows[:, 3:].all(1)) + 3


def onset_counts(pred, ref):
    """Greedy earliest admissible pairing maximizes ordered match count."""
    p, r = onsets(pred), onsets(ref)
    i = j = hits = 0
    while i < len(p) and j < len(r):
        if p[i] < r[j] - 4:
            i += 1
        elif p[i] > r[j] + 4:
            j += 1
        else:
            i += 1
            j += 1
            hits += 1
    return hits, len(p), len(r)


def _gate_clip(plan, timeline, samples, voiced, valid):
    t = np.arange(len(plan)) * .01
    segs = timeline["segments"]
    starts = np.array([s["t0"] for s in segs])
    stops = np.array([s["t1"] for s in segs])
    def baseline(times):
        idx = np.searchsorted(stops, times, side="right")
        pos = idx.clip(max=len(stops) - 1)
        return ((idx < len(stops)) & (times >= starts[pos])
                & np.asarray(timeline["planned_voicing"])[pos])
    tracks = {"t0": baseline(t),
              "endpoint_linear": baseline(t * timeline["plan_seconds"][-1] * FS / samples),
              "dp": (plan[:, 27] > 0) & (plan[:, 23] == 0)}
    return {name: onset_counts(v[valid], voiced[valid]) for name, v in tracks.items()}


def gate_summary(rows):
    result = {}
    for sex in ("male", "female"):
        group = [r for r in rows if r["body"] == sex and "gate" in r]
        if len(group) != 32:
            raise ValueError(f"need 32 {sex} validation clips, got {len(group)}")
        scores = {}
        for name in ("t0", "endpoint_linear", "dp"):
            hits, pred, ref = (int(v) for v in np.sum([r["gate"][name] for r in group], 0))
            scores[name] = dict(matches=hits, predicted=pred, reference=ref,
                                precision=hits / max(pred, 1), recall=hits / max(ref, 1),
                                f1=2 * hits / max(pred + ref, 1))
        gain = scores["dp"]["f1"] - max(scores[name]["f1"] for name in ("t0", "endpoint_linear"))
        passed = (scores["dp"]["reference"] >= 50 and scores["dp"]["f1"] >= .75
                  and (gain >= .10 or math.isclose(gain, .10, abs_tol=1e-15, rel_tol=0.)))
        result[sex] = dict(scores=scores, improvement=gain, passed=passed, ids=[r["id"] for r in group])
        print(json.dumps(dict(gate=sex, **scores, improvement=gain, passed=passed)), flush=True)
    return result


def _envelopes(audio, lengths):
    # Center a 20 ms periodic Hann at each 5 ms hop midpoint. The last hop
    # contributes even when partial. Samples outside the recording are zero.
    n = 960
    padded = torch.nn.functional.pad(audio, (360, 600))
    win = torch.hann_window(n, device=audio.device)
    power = torch.stft(padded, n, STEP, window=win, center=False, return_complex=True).abs().square()
    power = power[:, :, :(audio.size(1) + STEP - 1) // STEP]
    bands = torch.stack((power[:, 2:40].sum(1), power[:, 40:241].sum(1)), -1)
    valid = torch.arange(bands.size(1), device=audio.device) * STEP < lengths[:, None]
    db = 10. * bands.clamp_min(1e-20).log10()
    ref = torch.nanquantile(db.masked_fill(~valid[..., None], float("nan")), .95, dim=1)
    return (1. + (db - ref[:, None]) / 40.).clamp(0., 1.)


_MMS_LOCAL = threading.local()


def _get_mms_worker(device, state_dict=None):
    holder = getattr(_MMS_LOCAL, "holder", None)
    if holder is None or holder[0] != device:
        import torchaudio
        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False)
        if state_dict is not None:
            model.load_state_dict(state_dict)
        model = model.to(device).eval()
        holder = (device, model, bundle.get_tokenizer(), bundle.get_aligner())
        _MMS_LOCAL.holder = holder
    return holder[1:]


def _mms_curves(model, tokenizer, aligner, x, lengths, texts):
    """GPU-batched MMS_FA forced alignment -> per-clip (mms_speech, mms_pos) at 5 ms hops."""
    import torchaudio
    x16 = torchaudio.functional.resample(x, FS, 16000)
    lengths16 = ((lengths * 16000) + FS - 1) // FS
    lengths16 = lengths16.clamp(min=1, max=x16.size(1))
    with torch.inference_mode():
        emission, e_lens = model(x16, lengths16)
    emission_cpu = emission.float().cpu()
    e_lens_cpu = e_lens.cpu().tolist()
    results = []
    for i, text in enumerate(texts):
        s = int(lengths[i].item())
        n_hops = (s + STEP - 1) // STEP
        el = int(e_lens_cpu[i])
        words = [w.strip("'") for w in re.findall(r"[a-z']+", text.lower())]
        words = [w for w in words if w]
        if not words or el <= 0:
            results.append((None, None))
            continue
        try:
            tokens = tokenizer(words)
            word_spans = aligner(emission_cpu[i, :el], tokens)
            chars = [sp for w in word_spans for sp in w]
            if not chars:
                results.append((None, None))
                continue
            scale = n_hops / float(el)
            first_start = chars[0].start * scale
            last_end = chars[-1].end * scale
            speech = np.zeros(n_hops, dtype=np.float64)
            lo_idx = max(0, int(math.floor(first_start)))
            hi_idx = min(n_hops, int(math.ceil(last_end)))
            speech[lo_idx:hi_idx] = 1.0
            for wa, wb in zip(word_spans, word_spans[1:]):
                if wa and wb:
                    g0 = wa[-1].end * scale
                    g1 = wb[0].start * scale
                    if g1 - g0 >= 12.0:
                        a_i = max(0, int(math.ceil(g0)))
                        b_i = min(n_hops, int(math.floor(g1)))
                        if b_i > a_i:
                            speech[a_i:b_i] = 0.0
            pts_t = [first_start]
            pts_u = [0.0]
            k_tot = len(chars)
            for k, sp in enumerate(chars):
                mid = 0.5 * (sp.start + sp.end) * scale
                if mid > pts_t[-1]:
                    pts_t.append(mid)
                    pts_u.append((k + 0.5) / k_tot)
            if last_end > pts_t[-1]:
                pts_t.append(last_end)
                pts_u.append(1.0)
            else:
                pts_u[-1] = 1.0
            grid = np.arange(n_hops, dtype=np.float64) + 0.5
            pos = np.interp(grid, np.asarray(pts_t), np.asarray(pts_u), left=0.0, right=1.0)
            pos = np.maximum.accumulate(np.clip(pos, 0.0, 1.0))
            results.append((speech, pos))
        except Exception:
            results.append((None, None))
    return results


def _analyze(audio, texts, device, mms_state=None):
    """One length bucket. Only compact features leave the GPU."""
    x = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).pin_memory().to(device, non_blocking=True)
    lengths = torch.tensor([len(a) for a in audio], device=device)
    energy = _envelopes(x, lengths)
    targets = pitch_targets(x, lengths)
    window = torch.hann_window(2048, device=device)
    p = torch.stft(x, 2048, HOP, window=window, center=False, return_complex=True).abs().square()
    bank = torch.tensor(mel_matrix(), dtype=x.dtype, device=device)
    mel = (p.transpose(1, 2) @ bank.T + 1e-5).log()
    valid = torch.arange(mel.size(1), device=device) * HOP + 2048 <= lengths[:, None]
    stats = reference_stats(mel, valid, targets["f0"], targets["voiced"], targets["pitch_valid"])
    model, tokenizer, aligner = _get_mms_worker(device, mms_state)
    mms = _mms_curves(model, tokenizer, aligner, x, lengths, texts)
    return energy.cpu().numpy(), {k: v.cpu() for k, v in targets.items()}, mel.cpu(), stats.cpu(), mms


def _write_bucket(dest, rank, shard, split, items, gate_ids, mms_state=None):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    started = time.monotonic()
    audio = [torch.from_numpy(it[1]) for it in items]
    ids = [it[0]["id"] for it in items]
    texts = [it[0]["text"] for it in items]
    if min(map(len, audio)) < 2048:
        raise ValueError(f"incomplete reference Mel window among {ids}")
    energy, targets, mel, stats, mms = _analyze(audio, texts, device, mms_state)
    fft_done = time.monotonic()
    name = f"{split}_{rank}_{shard:04d}.pt"
    packed = defaultdict(list)
    offsets = dict(pcm=0, plan=0, ordinary=0, mel=0)
    index, timelines = [], []
    mms_ok = 0
    for i, (row, x, raw, info) in enumerate(items):
        uid = row["id"]
        if raw["is_female"] != (row["body"] == "female"):
            raise ValueError(f"{uid}: gender does not match daemon plan")
        s = len(x)
        mms_sp, mms_po = mms[i]
        if mms_sp is not None:
            mms_ok += 1
        plan, timeline = warp_plan(raw, info, energy[i, :(s + STEP - 1) // STEP], s, uid,
                                   mms_speech=mms_sp, mms_pos=mms_po)
        f, r = len(plan), 1 + (s - 2048) // HOP
        timelines.append(timeline)
        entry = dict(row, path=str(row["path"]), shard=name, split=split, local=i,
                     samples=s, frames=f, ordinary_frames=len(raw["features"]), mel_frames=r,
                     offsets=offsets.copy(), voiced_support=bool(stats[i, -1] > 0))
        parts = dict(pcm=audio[i], plan=torch.from_numpy(plan),
                     ordinary=torch.from_numpy(raw["features"]), mel=mel[i, :r])
        for key, tensor in parts.items():
            packed[key].append(tensor)
            offsets[key] += len(tensor)
        for key, tensor in targets.items():
            packed[key].append(tensor[i, :f])
        if uid in gate_ids:
            entry["gate"] = _gate_clip(plan, timeline, s, packed["voiced"][-1].numpy(),
                                       packed["pitch_valid"][-1].numpy())
        index.append(entry)
    data = {key: torch.cat(values) for key, values in packed.items()}
    for key in ("plan", "mel", "f0", "rho"):
        if not torch.isfinite(data[key]).all():
            raise ValueError(f"non-finite {key} among {ids}")
    if not torch.isfinite(stats).all():
        raise ValueError(f"non-finite reference summary among {ids}")
    total = total_sq = None
    if split == "train":
        z = data["plan"].double()
        total, total_sq = z.sum(0), z.square().sum(0)
    dp_done = time.monotonic()
    _save_new(dict(data, ids=ids, offsets=[r["offsets"] for r in index], timelines=timelines),
              dest / name)
    return (index, stats, total, total_sq,
            dict(fft_s=fft_done - started, dp_s=dp_done - fft_done,
                 write_s=time.monotonic() - dp_done, mms_ok=mms_ok, mms_total=len(items)))


def _reference_index(meta, panels):
    """Training draws from distinct prompt groups. Unseen enrollment is fixed."""
    rng = random.Random(meta["seed"])
    meta["speakers"], meta["queries"], meta["references"] = {}, {}, {}
    missing = []
    for split, rows in meta["index"].items():
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["speaker"]].append(i)
        meta["speakers"][split] = dict(groups)
        refs, queries = {}, []
        for speaker, indices in groups.items():
            possible = [i for i in indices if rows[i]["voiced_support"]]
            rng.shuffle(possible)
            if split == "val":
                # Prefer globally unique prompts so no other validation query
                # reuses an enrollment transcript.
                other = {text_key(r["text"]) for r in rows if r["speaker"] != speaker}
                texts = [text_key(rows[i]["text"]) for i in indices]
                enrollment = [i for i in possible if text_key(rows[i]["text"]) not in other
                              and texts.count(text_key(rows[i]["text"])) == 1][:3]
                if len(enrollment) != 3 or len(indices) <= 3:
                    missing.append(speaker)
                    continue
                for i in indices:
                    if i not in enrollment:
                        assert_disjoint_refs(rows[i], [rows[j] for j in enrollment], panels)
                        refs[i] = enrollment
                        queries.append(i)
            else:
                for i in indices:
                    choices = defaultdict(list)
                    for j in possible:
                        if (text_key(rows[i]["text"]) != text_key(rows[j]["text"])
                                and not recording_keys(rows[i]) & recording_keys(rows[j])):
                            choices[text_key(rows[j]["text"])].append(j)
                    if len(choices) < 3:
                        missing.append(rows[i]["id"])
                        continue
                    refs[i] = list(choices.values())
                    queries.append(i)
        meta["queries"][split] = sorted(queries)
        meta["references"][split] = refs
    if missing:
        raise ValueError(f"missing disjoint K=3 enrollment for {missing}")


def _decode(row):
    t = time.monotonic()
    return _read_audio(row), time.monotonic() - t


def build_cache(args):
    from eval_harness import ChimeraDaemon
    from p2_motor_model import extract_plan_features_daemon

    class NoCavityDaemon(ChimeraDaemon):
        def _call(self, payload):
            if payload["cmd"] == "plan_features":
                if any(set(job) != {"plan_id", "stem"} for job in payload["jobs"]):
                    raise ValueError("cached phone times cannot be used with replanning options")
                payload = dict(payload, disable_cavity=True)
            return super()._call(payload)

    started = time.monotonic()
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"alignment requires {args.gpus} visible CUDA devices")
    torch.set_num_threads(1)
    splits, excluded = read_manifest(args.manifest, max_train=1400, max_val=200, seed=args.seed)
    panels = blocked_texts()
    counts = {k: len(v) for k, v in splits.items()}
    print(json.dumps(dict(selected=counts, panel_excluded=excluded)), flush=True)
    if counts != {"train": 1400, "val": 200}:
        raise ValueError("require 1400 train / 200 val after panel exclusion")
    if {r["speaker"] for r in splits["train"]} & {r["speaker"] for r in splits["val"]}:
        raise ValueError("train/validation speaker overlap")
    if any(text_key(r["text"]) in panels for rows in splits.values() for r in rows):
        raise ValueError("panel leakage")
    rng = random.Random(args.seed)
    gate_ids = {uid for sex in ("male", "female") for uid in rng.sample(
        [r["id"] for r in splits["val"] if r["body"] == sex], 32)}
    dest = args.cache_dir
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "meta.pt").exists() or next(dest.glob("*.pt"), None) is not None:
        raise FileExistsError(f"use a fresh cache directory, found existing data in {dest}")
    meta = dict(version=CACHE_VERSION, fs=FS, hop=HOP, seed=args.seed, manifest=str(args.manifest),
                binary=str(args.bin.resolve()), panel_excluded=excluded, counts=counts,
                config=dict(no_cavity=True, disable_cavity=True, plan_config={}, tail=TAIL,
                            step=STEP, daemon_batch=64, bucket=32, gpus=args.gpus, jobs=args.jobs,
                            pitch_mask="complete 1920 centered at 480*f", k=3),
                index={}, reference_stats={})
    totals = torch.zeros(2, 31, dtype=torch.float64)
    by_id, timings = {}, defaultdict(float)
    pending = deque()
    n_jobs = 0
    # Pre-download MMS_FA once on CPU before spawning GPU worker threads.
    import torchaudio
    mms_model_cpu = torchaudio.pipelines.MMS_FA.get_model(with_star=False)
    mms_state = {k: v.cpu() for k, v in mms_model_cpu.state_dict().items()}
    del mms_model_cpu
    daemon = NoCavityDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    streaming = time.monotonic()

    def receive():
        future, uids = pending.popleft()
        try:
            entries, stats, total, square, times = future.result()
        except Exception as exc:
            raise RuntimeError(f"alignment failed in {uids}: {exc}") from exc
        for entry, stat in zip(entries, stats):
            if entry["id"] in by_id:
                raise ValueError(f"duplicate output {entry['id']}")
            by_id[entry["id"]] = (entry, stat)
        if total is not None:
            totals[0].add_(total)
            totals[1].add_(square)
        for key, value in times.items():
            timings[key] += value
        n = len(by_id)
        if n == 128 or n % 256 == 0 or n == sum(counts.values()):
            rate = n / (time.monotonic() - streaming)
            print(json.dumps(dict(complete=n, clips_s=rate, eta_s=(1600 - n) / rate,
                                  worker_seconds=dict(timings))), flush=True)

    try:
        with ThreadPoolExecutor(min(4, args.jobs)) as readers, ExitStack() as stack:
            # Keep GPU contexts and writers thread-local. Rotate the assignment
            # so that the longer half-buckets do not always go to the same GPU.
            workers = [stack.enter_context(ThreadPoolExecutor(1)) for _ in range(args.gpus)]
            for split, rows in splits.items():
                for start in range(0, len(rows), 64):
                    batch = rows[start:start + 64]
                    ids = {r["id"] for r in batch}
                    reads = [readers.submit(_decode, row) for row in batch]
                    before = time.monotonic()
                    plans = extract_plan_features_daemon(daemon, batch, {})
                    info = daemon.get_cached_plan_info(batch)
                    timings["daemon_s"] += time.monotonic() - before
                    if set(plans) != ids or set(info) != ids:
                        raise ValueError(f"daemon membership mismatch for {sorted(ids)}")
                    items = []
                    for row, future in zip(batch, reads):
                        x, elapsed = future.result()
                        timings["decode_s"] += elapsed
                        items.append((row, x, plans[row["id"]], info[row["id"]]))
                    items.sort(key=lambda item: len(item[1]))
                    for pos in range(0, len(items), 32):
                        chunk = items[pos:pos + 32]
                        shard, slot = divmod(n_jobs, args.gpus)
                        rank = (slot + shard) % args.gpus
                        job = workers[rank].submit(_write_bucket, dest, rank, shard,
                                                   split, chunk, gate_ids, mms_state)
                        pending.append((job, [r["id"] for r, *_ in chunk]))
                        n_jobs += 1
                        if len(pending) >= 2 * args.gpus:
                            receive()
            while pending:
                receive()
    finally:
        daemon.close()
    if set(by_id) != {r["id"] for rows in splits.values() for r in rows}:
        raise ValueError("incomplete cache ID coverage")
    for split, rows in splits.items():
        entries, stats = zip(*(by_id[r["id"]] for r in rows))
        meta["index"][split] = list(entries)
        meta["reference_stats"][split] = torch.stack(stats)
    frames = sum(r["frames"] for r in meta["index"]["train"])
    mean = totals[0] / frames
    meta["feat_mean"] = mean.float()
    meta["feat_std"] = (totals[1] / frames - mean.square()).clamp_min(0.).sqrt().float()
    refs = meta["reference_stats"]["train"].double()
    refs = refs[refs[:, -1] > 0]
    meta["ref_mean"] = refs.mean(0).float()
    meta["ref_std"] = refs.std(0, unbiased=False).float()
    _reference_index(meta, panels)
    meta["gate"] = gate_summary(meta["index"]["val"])
    meta["gate_passed"] = all(v["passed"] for v in meta["gate"].values())
    meta["audit"] = dict(worker_seconds=dict(timings), elapsed_s=time.monotonic() - started,
                         enrolled_val=counts["val"] - len(meta["queries"]["val"]),
                         val_queries=len(meta["queries"]["val"]), panel_overlap=0)
    _save_new(meta, dest / "meta.pt.tmp")
    (dest / "meta.pt.tmp").replace(dest / "meta.pt")
    print(json.dumps(dict(cache=str(dest), gate_passed=meta["gate_passed"], **meta["audit"])), flush=True)
    if args.enforce_gate and not meta["gate_passed"]:
        raise SystemExit("alignment gate failed; cache marked ineligible for training")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "vctk48/manifest.json")
    parser.add_argument("--bin", type=Path, default=ROOT / "target/release/chimera_v7_p2")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--enforce-gate", action="store_true")
    args = parser.parse_args()
    if min(args.jobs, args.gpus) < 1:
        parser.error("jobs and gpus must be positive")
    if torch is None:
        parser.error("CUDA PyTorch is required to build the cache")
    build_cache(args)


if __name__ == "__main__":
    main()
