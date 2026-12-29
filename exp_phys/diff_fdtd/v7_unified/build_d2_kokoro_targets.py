#!/usr/bin/env python3
"""Build D2 Kokoro targets, or pack completed manifest*.json shards with --pack-out."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import unicodedata

import numpy as np
import soundfile as sf

PHYS = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(PHYS.parent))

from exp_phys.prosody_v6 import daemon_prosody_adapter as wire
from exp_phys.prosody_v6.daemon_prosody_adapter import FS, HOP

REPO_ID = "hexgrad/Kokoro-82M"
VOICES = {"female": "af_heart", "male": "am_michael"}
SOURCE_SR = 24000
SCHEMA = "d2_kokoro_targets_v1"
PANEL = PHYS / "panel.json"
CONFIG = PHYS / "configs/route_a_v6_p3.json"
MOTOR = PHYS / "runs/p2_motor_v3/best_p2_motor_v3.pt"


def _key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _vector(x, name):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x).squeeze()
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"missing, nonfinite or malformed {name}")
    return x


def synthesize(pipeline, text, voice, *, audio_only=False):
    """Consume every KPipeline.Result, keeping each chunk on its own 24 kHz clock."""
    audio, pitch, tokens, captured = [], [], [], []
    offset = 0
    # 0.9.4 forward_with_tokens returns only audio and pred_dur. Capture the
    # actual F0_pred argument of decoder(asr, F0_pred, N_pred, style) once.
    decoder = getattr(getattr(pipeline, "model", None), "decoder", None)
    hook = None
    if decoder is not None and not audio_only:
        hook = decoder.register_forward_pre_hook(lambda _, args: captured.append(args[1]))
    try:
        for result in pipeline(text, voice=voice):
            wav = _vector(result.audio, "audio").astype(np.float32, copy=False)
            audio.append(wav)
            if audio_only:
                continue
            output = getattr(result, "output", None)
            dur = _vector(getattr(result, "pred_dur", getattr(output, "pred_dur", None)), "pred_dur")
            f0 = captured.pop() if captured else getattr(result, "F0_pred", None)
            if f0 is None:
                f0 = getattr(output, "F0_pred", None)
            f0 = _vector(f0, "F0_pred")
            if (captured or np.any(dur < 1) or np.any(dur != np.floor(dur))
                    or dur.sum() * 600 != len(wav) or len(f0) * 300 != len(wav)):
                raise ValueError("inconsistent Kokoro 40 Hz / 80 Hz / audio clocks")
            # join_timestamps indexes pred_dur by phoneme, between BOS and EOS.
            ps = getattr(result, "phonemes", None)
            if not result.tokens or (ps is not None and len(ps) + 2 != len(dur)):
                raise ValueError("incomplete Kokoro token/duration coverage")
            pitch.append(f0)
            for token in result.tokens:
                if not _key(token.text):  # punctuation still contributes to the measured gap
                    continue
                a, b = token.start_ts, token.end_ts
                if (not token.phonemes or a is None or b is None
                        or not 0 <= a < b <= len(wav) / SOURCE_SR):
                    raise ValueError(f"invalid Kokoro word span for {token.text!r}")
                tokens.append((token.text, offset / SOURCE_SR + a, offset / SOURCE_SR + b))
            offset += len(wav)
    finally:
        if hook is not None:
            hook.remove()
    if not audio:
        raise ValueError("empty Kokoro synthesis")
    return np.concatenate(audio), tokens, np.concatenate(pitch) if pitch else None


def pitch_track(hz80):
    """Interpolate at absolute 10 ms knots, bridging only unvoiced intervals."""
    hz80 = _vector(hz80, "F0_pred")
    voiced = np.flatnonzero(hz80 >= 50)
    if not len(voiced):
        raise ValueError("no voiced Kokoro frames")
    knots = np.arange((len(hz80) * 5 + 3) // 4) * 0.8
    return wire.pitch_track(np.interp(knots, voiced, hz80[voiced].clip(max=450)))


def align_words(phrases, tokens):
    """Consume all lexical tokens in order. A contraction can own multiple pieces."""
    spans, i = [], 0
    for ph in phrases:
        for word in ph["words"]:
            key, matched = _key(word), ""
            if not key or i == len(tokens):
                raise ValueError(f"missing word {word!r}")
            start = tokens[i][1]
            while matched != key:
                if i == len(tokens):
                    raise ValueError(f"incomplete word {word!r}")
                part, a, end = tokens[i]
                if matched and not any(c in word + part for c in "'’-"):
                    raise ValueError(f"multiple lexical words for {word!r}")
                matched += _key(part)
                if (not key.startswith(matched) or not 0 <= a < end
                        or (i and a < tokens[i - 1][2])):
                    raise ValueError(f"word or span mismatch at {word!r}: {matched!r}")
                i += 1
            spans.append((start, end))
    if not spans or i != len(tokens):
        raise ValueError("unmatched Kokoro word count")
    return np.asarray(spans, dtype=np.float64)


def schedule(front, spans, blocked_splits=()):
    """Allocate unexpanded parent durations and one pause slot per parent."""
    segments = [s for p in front["phrases"] for s in p["segments"]]
    flat = front["flat"]
    ends = [i for i, s in enumerate(segments) if s.get("wordEnd")]
    if (len(ends) != len(spans) or len(segments) != len(flat) or not ends
            or ends[-1] != len(segments) - 1
            or any(s.get("wordEnd", False) != f["wordEnd"] for s, f in zip(segments, flat))):
        raise ValueError("Rust word/segment coverage mismatch")
    blocked = set(blocked_splits)
    work = np.asarray(spans, dtype=np.float64).copy()
    for i in range(len(work) - 1):
        gap = work[i + 1, 0] - work[i, 1]
        if 0 < gap < .020 - 1e-12 or (i + 1) in blocked:
            work[i, 1] = work[i + 1, 0]
    durs, pauses = np.zeros(len(segments)), np.zeros(len(segments))
    first = 0
    for i, last in enumerate(ends):
        sl = slice(first, last + 1)
        weights = [s.get("dur") for s in segments[sl]]
        if any(w is None for w in weights):
            weights = [1.5 if f["isVowel"] else 1. for f in flat[sl]]
        duration = work[i, 1] - work[i, 0]
        if min(weights) <= 0 or duration <= .005 * len(weights):
            raise ValueError("word too short or invalid segment weights")
        durs[sl] = duration * np.asarray(weights) / sum(weights)
        if min(durs[sl]) <= .005:
            durs[sl] = .005 + (duration - .005 * len(weights)) * np.asarray(weights) / sum(weights)
        if i + 1 < len(work):
            gap = work[i + 1, 0] - work[i, 1]
            if gap >= .020 - 1e-12 and (i + 1) not in blocked:
                pauses[last] = gap
        first = last + 1
    flat_phrase = [dict(
        words=[w for p in front["phrases"] for w in p["words"]],
        segments=segments,
        intonation=front["phrases"][-1]["intonation"],
        pause=0.0,
    )]
    return wire.schedule_phrases(flat_phrase, pauses), durs, np.asarray(ends)


def _resolved_parents(info, flat):
    segs = [(s["t0"], s["t1"]) for s in info["segments"]
            if s["ipa"] not in ("", "_") and s["kind"] not in ("silence", "pause", "sil")]
    edges = np.r_[0, np.cumsum([1 + int(f["isDiph"]) for f in flat])]
    times = np.asarray(segs)
    if (len(times) != edges[-1] or not np.isfinite(times).all()
            or np.any(times[:, 1] <= times[:, 0]) or np.any(times[1:, 0] < times[:-1, 1])):
        raise ValueError("invalid expanded Rust segment coverage")
    return times[edges[:-1], 0], times[edges[1:] - 1, 1]


def resolve_plan(daemon, cfg, row, front, spans, track, seconds):
    """Subtract Rust's own breath leads and compensate its phone duration scales."""
    spans = np.asarray(spans, dtype=np.float64)
    blocked_splits = set()
    work_spans = spans.copy()
    for i in range(len(work_spans) - 1):
        if 0 < work_spans[i + 1, 0] - work_spans[i, 1] < .020 - 1e-12:
            work_spans[i, 1] = work_spans[i + 1, 0]
    phrases, target, ends = schedule(front, work_spans, blocked_splits)
    lead, tail = work_spans[0, 0], seconds - work_spans[-1, 1]
    durs = target.copy()
    adapter = wire.ProsodyAdapter(daemon, daemon)
    body = row["body"]
    for attempt in range(5):
        payload = wire.build_plan_payload("d2", row["text"], body, phrases, durs.tolist(),
                                          track, t0=lead, tail=tail)
        plan = adapter.register(payload, profile=cfg["profile_" + body], v2=cfg["v2_" + body],
                                model_revision=REPO_ID, frontend_revision=cfg["name"])
        info, = wire.call(daemon, dict(cmd="cached_plan_info", plan_ids=[plan.plan_id]))["items"]
        a, b = _resolved_parents(info, front["flat"])
        actual = np.column_stack((a[np.r_[0, ends[:-1] + 1]], b[ends]))
        if np.array_equal(np.rint(actual * FS), np.rint(work_spans * FS)):
            features = adapter.plan_features(plan)
            if abs(features["end"] - b[-1]) * FS > .5:
                raise ValueError("profile changed the resolved plan endpoint")
            return plan.job(), features, tail
        if attempt == 4:
            break
        # A split phrase can already include a Rust onset inside the requested gap.
        j = 0
        unsplit = False
        for ph in phrases[:-1]:
            j += len(ph["words"])
            ph["pause"] += work_spans[j, 0] - work_spans[j - 1, 1] - (actual[j, 0] - actual[j - 1, 1])
            if ph["pause"] < -.5 / FS:
                raw_gap = spans[j, 0] - spans[j - 1, 1]
                if raw_gap <= .085 and j not in blocked_splits:
                    blocked_splits.add(j)
                    work_spans[j - 1, 1] = spans[j, 0]
                    unsplit = True
                else:
                    raise ValueError("gap shorter than Rust onset")
            else:
                ph["pause"] = max(0., ph["pause"])
        if unsplit:
            phrases, target, ends = schedule(front, work_spans, blocked_splits)
            durs = target.copy()
            lead, tail = work_spans[0, 0], seconds - work_spans[-1, 1]
            continue
        lead += work_spans[0, 0] - a[0]
        durs *= target / (b - a)
        if lead < -.5 / FS:
            raise ValueError("leading silence shorter than Rust onset")
        lead = max(0., lead)
    raise ValueError("resolved Rust word spans disagree with Kokoro")


class Physics:
    """The ordinary P2 v3 + Trace v2 path used by build_base_phys_sidecar_v5."""

    def __init__(self, daemon, motor, device):
        import torch
        from exp_phys.diff_fdtd import build_base_phys_sidecar_v5 as v5
        from exp_phys.p2_motor_model import P2MotorNetV3
        from exp_phys.prosody_v6.dataset_prosody import fetch_frontends

        self.daemon, self.fetch, self.v5 = daemon, fetch_frontends, v5
        self.cfg = json.loads(CONFIG.read_text())
        self.profiles = v5.profiles(self.cfg)
        ck = torch.load(motor, map_location="cpu", weights_only=True)
        if ck["arch"] != "p2_v3_phys_lp":
            raise ValueError("expected P2 motor v3")
        self.net = P2MotorNetV3(ch=ck["ch"], sigma=ck["sigma"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval().to(device)
        self.device = device
        self.alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))

    def predict(self, x):
        import torch

        with torch.inference_mode():
            motor = self.net(torch.from_numpy(x[None]).to(self.device), **self.alphas)[0].cpu().numpy()
        if motor.shape != (len(x), 12) or not np.isfinite(motor).all():
            raise ValueError("invalid P2 track")
        limits = np.asarray(wire.MOTOR_LIMIT)
        return np.clip(motor, -limits, limits).round(4)

    def trace(self, row, job, features, tail):
        x = np.asarray(features["features"], np.float32)
        motor = self.predict(x)
        # ProsodyAdapter.trace_physics restricts output to prosody_v6. Send the
        # same request directly so the only disposable trace is private to /tmp.
        with tempfile.TemporaryDirectory(prefix="ut_d2_", dir="/tmp") as td:
            job["motor_track_100hz"] = motor.tolist()
            reply = wire.call(self.daemon, dict(cmd="trace_physics", jobs=[job], out_dir=td,
                                                disable_cavity=True, float=True))
            if reply["n"] != 1:
                raise RuntimeError("incomplete Rust trace")
            np.save(Path(td) / "d2_motor.npy", motor)
            np.savez(Path(td) / "d2_source.npz", end=features["end"], features=x[:, [3, -10, -7, -5, -4]])
            trace = self.v5.read_trace_v5(td, dict(id="d2", body=row["body"]))
        controls = self.v5.prepare_controls(trace, self.profiles[row["body"]])
        bp = self.v5.pack_controls_v5(controls)
        wire.validate_matched(features, trace[0], bp, tail=tail, schema=self.v5.SCHEMA)
        return trace[0]["n_samples_out"], bp


def _bare_plan(daemon, job, physical):
    # The registered plan already owns the sex anchor, F0 contour and timing.
    bare_job = dict(plan_id=job["plan_id"], stem=job["stem"])
    bare, = wire.call(daemon, dict(cmd="plan_features", jobs=[bare_job],
                                   disable_cavity=True, float=True))["items"]
    for key in ("stem", "dt", "n_frames", "feat_dim", "end", "is_female", "base_f0"):
        if bare.get(key) != physical[key]:
            raise ValueError(f"bare/P2 plan mismatch: {key}")
    x = np.asarray(bare["features"], np.float32)
    ref = np.asarray(physical["features"], np.float32)
    if x.shape != (physical["n_frames"], 31) or not np.isfinite(x).all():
        raise ValueError("invalid bare plan features")
    if not np.array_equal(x[:, 0], ref[:, 0]):
        raise ValueError("bare/P2 plan mismatch: F0 contour")
    if not (np.all(x[:, 30] == bare["is_female"]) and np.array_equal(x[:, 30], ref[:, 30])):
        raise ValueError("bare/P2 plan mismatch: sex column")
    return x[:, :30]


def lock_wave(wav, samples, last_end):
    """Correct only the tail after the last measured word, never the clock."""
    delta = samples - len(wav)
    if abs(delta) > 2 * HOP:
        raise ValueError(f"drift exceeds 20 ms ({delta} samples)")
    if abs(delta) > HOP or min(samples, len(wav)) < round(last_end * FS):
        raise ValueError(f"cannot correct {delta} samples within 10 ms of tail silence")
    return np.pad(wav, (0, delta)) if delta > 0 else wav[:samples]


def _correlation(hz80, plan, body):
    # Compare the Rust log2-F0 feature to the teacher at voiced 80 Hz knots.
    i = np.flatnonzero((hz80 >= 50) & (hz80 <= 450))
    i = i[i * 1.25 <= len(plan) - 1]
    actual = np.interp(i * 1.25, np.arange(len(plan)), wire.BASE[body] * np.exp2(plan[:, 0]))
    if len(i) > 1 and np.ptp(actual) and np.ptp(hz80[i]):
        return float(np.corrcoef(actual, hz80[i])[0, 1])
    return None


@contextmanager
def _atomic(path):
    """Publish complete new files without replacing another worker's output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix) as tmp:
        yield tmp
        tmp.flush()
        os.link(tmp.name, path)


def _check(plan, bp, n):
    wire.validate_lengths(n, len(plan), len(bp))
    if (n < 2048 or plan.shape[1:] != (30,) or bp.shape[1:] != (wire.BASE_PHYS_V5_DIM,)
            or any(x.dtype != np.float16 or not np.isfinite(x).all() for x in (plan, bp))):
        raise ValueError("invalid D2 teacher inputs")


def render(row, pipeline, physics, root, stats):
    import soxr

    voice = VOICES[row["body"]]
    src, tokens, hz80 = synthesize(pipeline, row["text"], voice, audio_only=physics is None)
    wav = soxr.resample(src, SOURCE_SR, FS, quality="HQ")
    if len(wav) != 2 * len(src) or not np.isfinite(wav).all():
        raise ValueError("invalid 48 kHz audio")
    rec = dict(row, voice=voice, target_sr=SOURCE_SR, finite=True)
    wav_path = Path("wavs") / row["stem"]
    if physics is not None:
        front = physics.fetch(physics.daemon, [row])[row["id"]]
        spans = align_words(front["phrases"], tokens)
        job, feat, tail = resolve_plan(physics.daemon, physics.cfg, row, front, spans,
                                       pitch_track(hz80), len(src) / SOURCE_SR)
        stats["aligned"] += 1
        plan = _bare_plan(physics.daemon, job, feat)
        n, bp = physics.trace(row, job, feat, tail)
        rec.update(raw_drift_ms=(n - len(wav)) * 1000 / FS,
                   voiced_f0_corr=_correlation(hz80, plan, row["body"]))
        wav = lock_wave(wav, n, spans[-1, 1])
        plan, bp = plan.astype(np.float16), bp.astype(np.float16)
        _check(plan, bp, len(wav))
        rec.update(ordinary_frames=len(plan), phys_frames=len(bp), plan_word_timings=spans.tolist(),
                   drift_ms=(n - len(wav)) * 1000 / FS, length_parity=len(wav) == n,
                   inputs_rel=f"inputs/{row['cache']}/{row['stem']}.npz")
        wav_path = wav_path.parent / row["cache"] / row["stem"]
    rec.update(ordinary_samples=len(wav), wav_rel=f"{wav_path}.wav",
               rms=float(np.sqrt(np.mean(wav ** 2))), peak=float(np.max(np.abs(wav))))
    if rec["rms"] <= 1e-4:
        raise ValueError("low RMS")
    if physics is not None:
        with _atomic(root / rec["inputs_rel"]) as out:
            np.savez(out, plan=plan, base_phys=bp)
    with _atomic(root / rec["wav_rel"]) as out:
        sf.write(out, np.clip(wav, -1., 1.), FS, format="WAV", subtype="PCM_16")
    return rec


def _blocked():
    keys = set()
    for path, splits in ((PANEL, ("dev16", "held16")), (PHYS / "panel_v2.json", ("dev48", "held64")),
                         (PHYS / "diff_fdtd/paired_modern_32.json", ("paired_modern_32",))):
        panel = json.loads(path.read_text())
        for split in splits:
            if not panel[split]:
                raise ValueError(f"empty {path} {split}")
            keys.update(_key(r["text"]) for r in panel[split])
    return keys


def _rows(path):
    if path.suffix == ".jsonl":
        with path.open() as f:
            return [json.loads(line) for line in f if line.strip()]
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return obj
    if "rows" in obj:
        return obj["rows"]
    return [r for group in obj.values() if isinstance(group, list) for r in group]


def selection(path, section=None, smoke=False):
    """Text-only rows get both voices. Keep existing D1 IDs for the text cache."""
    evaluation = path is None
    source = json.loads(PANEL.read_text())["dev16"] if evaluation else _rows(path)
    blocked = set() if evaluation else _blocked()
    rows, seen = [], set()
    for i, row in enumerate(source):
        if isinstance(row, str):
            row = {"text": row}
        uid, cache = str(row.get("id", f"d2_{i:07d}")), row.get("cache", "kokoro")
        text = row["text"]
        key = _key(text)
        if not key or not cache or Path(cache).name != cache or cache == ".." or not uid:
            raise ValueError(f"invalid selection row {i}")
        if key in blocked:
            print(f"[d2] blocked evaluation transcript {uid}", file=sys.stderr)
            continue
        bodies = [row["body"]] if "body" in row else VOICES
        for body in bodies:
            name = uid if "body" in row else f"{uid}_{body}"
            stem = name.replace("/", "_").replace("\\", "_")
            if body not in VOICES or (cache, stem) in seen:
                raise ValueError(f"bad body or duplicate output for {name}")
            seen.add((cache, stem))
            rows.append(dict(index=len(rows), id=name, cache=cache, stem=stem, text=text, body=body,
                             speaker=row.get("speaker", ""), shard=row.get("shard", "")))
    if section:
        start, end = section.split(":")
        rows = rows[slice(int(start) if start else None, int(end) if end else None)]
    if smoke:
        pools = [[r for r in rows if r["body"] == sex] for sex in VOICES]
        rows = [r for pool in pools for r in pool[:5]]
        if len(rows) != 10:
            raise ValueError("smoke requires five eligible clips per body")
    if not rows:
        raise ValueError("no eligible D2 clips")
    return rows


def _timings(row):
    x = np.asarray(row["plan_word_timings"], np.float64)
    if (not x.size or x.shape[1:] != (2,) or not np.isfinite(x).all() or x[0, 0] < 0
            or np.any(x[:, 1] <= x[:, 0]) or np.any(x[1:, 0] < x[:-1, 1])
            or round(x[-1, 1] * FS) > row["ordinary_samples"]):
        raise ValueError(f"invalid word timings for {row['id']}")
    # Preserve the side of half-open 200 Hz knots, as in pack_d1_teacher_bundle.
    out = x.astype(np.float32)
    knot = np.rint(x * 200) * (1 / 200)
    crossed = (x <= knot) != (out <= knot)
    direction = np.where(x <= knot, -np.inf, np.inf)
    out[crossed] = np.nextafter(out[crossed], direction[crossed], dtype=np.float32)
    return out


def bundle_arrays(root, manifests):
    rows, blocked = [], _blocked()
    for path in manifests:
        shard = json.loads(path.read_text())
        if shard["schema"] != SCHEMA:
            raise ValueError(f"not a D2 training shard: {path}")
        rows.extend(shard["rows"])
    rows.sort(key=lambda r: r["index"])
    if not rows or any(len({r[k] for r in rows}) != len(rows) for k in ("index", "wav_rel")):
        raise ValueError("empty or overlapping D2 shards")
    bundle = dict(ids=[], texts=[], caches=[], is_female=[], ordinary_samples=[], target_sr=[],
                  plan=[], base_phys=[], wav=[], plan_word_timings=[])
    total, squares, count = np.zeros(30), np.zeros(30), 0
    for r in rows:
        if (_key(r["text"]) in blocked or r["target_sr"] != SOURCE_SR
                or r["voice"] != VOICES[r["body"]]):
            raise ValueError(f"invalid training target {r['id']}")
        n = r["ordinary_samples"]
        with np.load(root / r["inputs_rel"], allow_pickle=False) as data:
            plan, bp = data["plan"], data["base_phys"]
        _check(plan, bp, n)
        with sf.SoundFile(root / r["wav_rel"]) as src:
            if src.samplerate != FS or src.channels != 1 or src.subtype != "PCM_16" or len(src) != n:
                raise ValueError(f"invalid D2 WAV {src.name}")
            wav = src.read(dtype="int16")
        total += plan.sum(0, dtype=np.float64)
        squares += np.einsum("ij,ij->j", plan, plan, dtype=np.float64)
        count += len(plan)
        for k, v in dict(ids=r["id"], texts=r["text"], caches=r["cache"], target_sr=SOURCE_SR,
                         is_female=r["body"] == "female", ordinary_samples=n, plan=plan,
                         base_phys=bp, wav=wav, plan_word_timings=_timings(r)).items():
            bundle[k].append(v)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    bundle["meta"] = dict(feat_mean=mean.astype(np.float32), feat_std=std.astype(np.float32))
    return bundle


def pack_bundle(root, path, manifests=None, canonical_meta=None):
    import torch

    bundle = bundle_arrays(root, root.glob("manifest*.json") if manifests is None else manifests)
    for key in ("plan", "base_phys", "wav", "plan_word_timings"):
        bundle[key] = [torch.from_numpy(x) for x in bundle[key]]
    bundle["meta"] = {k: torch.from_numpy(x) for k, x in bundle["meta"].items()}
    if canonical_meta is not None:
        from exp_phys.diff_fdtd.v7_unified.pack_d1_teacher_bundle import norm_stats
        bundle["d2_plan_stats"] = bundle["meta"]
        bundle["meta"] = norm_stats(canonical_meta)
    with _atomic(path) as out:
        torch.save(bundle, out)
    print(f"[d2] packed {len(bundle['ids'])} clips into {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--selection-file", type=Path, help="D1 selection, JSON panel, or text JSONL")
    ap.add_argument("--slice", metavar="START:END")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--smoke-only", action="store_true")
    modes.add_argument("--eval-dev16-teacher", action="store_true")
    ap.add_argument("--pack-out", type=Path, help="pack this run, or existing shards without --selection-file")
    ap.add_argument("--canonical-meta", type=Path, help="D1 bundle or meta.pt for V7 normalization")
    ap.add_argument("--bin", type=Path, help="Trace v2 Chimera binary")
    ap.add_argument("--motor-ckpt", type=Path, default=MOTOR)
    args = ap.parse_args(argv)
    if args.canonical_meta and not args.pack_out:
        ap.error("--canonical-meta requires --pack-out")
    root = args.out_dir
    evaluation = args.eval_dev16_teacher
    if evaluation and (args.selection_file or args.slice or args.pack_out):
        ap.error("dev16 is a standalone evaluation")
    if not evaluation and not args.selection_file:
        if not args.pack_out or args.slice or args.smoke_only:
            ap.error("training requires --selection-file")
        pack_bundle(root, args.pack_out, canonical_meta=args.canonical_meta)
        return 0
    rows = selection(args.selection_file, args.slice, args.smoke_only)
    tag = "_" + args.slice.replace(":", "_") if args.slice else ""
    manifest = root / ("teacher_meta.json" if evaluation else f"manifest{tag}.json")
    if manifest.exists():
        raise FileExistsError(manifest)

    from kokoro import KPipeline
    from exp_phys.eval_harness import ChimeraDaemon, DEFAULT_BIN

    pipeline = KPipeline(lang_code="a", repo_id=REPO_ID)
    accepted, failures = [], []
    stats = Counter()
    daemon = None if evaluation else ChimeraDaemon(bin_path=args.bin or DEFAULT_BIN, jobs=1, no_cavity=True)
    try:
        physics = None if evaluation else Physics(daemon, args.motor_ckpt, pipeline.model.device)
        for row in rows:
            try:
                rec = render(row, pipeline, physics, root, stats)
                accepted.append(rec)
                if args.smoke_only:
                    print(json.dumps(rec, allow_nan=False), flush=True)
            except (ValueError, FloatingPointError) as exc:
                failures.append(dict(id=row["id"], cache=row["cache"], error=str(exc)))
                print(f"[d2] rejected {row['id']}: {exc}", file=sys.stderr, flush=True)
            finally:
                if daemon is not None:
                    wire.call(daemon, dict(cmd="clear"))
    finally:
        if daemon is not None:
            daemon.close()

    counts = Counter(f"{r['cache']}:{r['body']}" for r in accepted)
    stats.update(total_valid=len(accepted), rendered_now=len(accepted), failed=len(failures))
    if not evaluation:
        stats["word_alignment_rate"] = stats["aligned"] / len(rows)
    config = dict(model=REPO_ID, voices=VOICES, sample_rate=FS, subtype="PCM_16", target_sr=SOURCE_SR,
                  selection_file=str(args.selection_file or PANEL), slice=args.slice)
    obj = dict(schema="d2_kokoro_dev16_v1" if evaluation else SCHEMA, config=config,
               stats=dict(stats, breakdown=counts), failures=failures, rows=accepted)
    with _atomic(manifest) as out:
        out.write(json.dumps(obj, allow_nan=False, indent=2).encode())
    print(f"[d2] {manifest} {json.dumps(obj['stats'])}", flush=True)
    if args.pack_out and accepted:
        pack_bundle(root, args.pack_out, [manifest], args.canonical_meta)
    return int(bool(failures) or not accepted)


if __name__ == "__main__":
    raise SystemExit(main())
