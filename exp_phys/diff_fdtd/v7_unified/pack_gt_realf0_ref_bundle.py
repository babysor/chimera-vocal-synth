#!/usr/bin/env python3
"""Pack aligned Stage 5 recordings, real pitch and disjoint enrollment for D1."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import uuid
import zlib

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from exp_phys.diff_fdtd.physical_speaker_encoder import recording_keys, text_key
from exp_phys.prosody_v6 import daemon_prosody_adapter as wire

SCHEMA = "v7r6_aligned_gt_logf0_v1"
PLAN_LOG2_F0 = 0  # Rust plan_features, see build_d2_kokoro_targets._correlation
RATES = {"cache_v3": 48000, "cache_v5_clean": 24000, "cache_a2_hifitts": 44100}
PHYS = Path(__file__).resolve().parents[2]


def build_f0_carrier(f0, voiced, pitch_valid, frames_200hz):
    """Interpolate only measured voiced knots. Hold both outer edges."""
    f, v, valid = map(np.asarray, (f0, voiced, pitch_valid))
    if (f.ndim != 1 or len(f) != (frames_200hz + 1) // 2 or v.shape != f.shape
            or valid.shape != f.shape or v.dtype != np.bool_ or valid.dtype != np.bool_
            or not np.isfinite(f).all() or (v & ~valid).any() or (f[v] <= 0).any()):
        raise ValueError("invalid 100 Hz pitch, VUV mask or 200 Hz endpoint")
    knots = np.flatnonzero(v & valid)
    if not len(knots):
        raise ValueError("cannot build a positive carrier without a valid voiced knot")
    hz = f[knots]
    carrier = np.exp2(np.interp(np.arange(frames_200hz), 2 * knots, np.log2(hz.astype(np.float64))))
    carrier = carrier.astype(np.float32)
    carrier[2 * knots] = hz
    return carrier


def inject_f0(plan, bp, body, f0, voiced, valid):
    """Modify owned FP32 arrays before cropping. UV values remain transport only."""
    carrier = build_f0_carrier(f0, voiced, valid, len(bp))
    idx, _ = wire.BASE_PHYS_V5_SLICES["f0"]
    bp[:, idx] = carrier
    plan[:, PLAN_LOG2_F0] = np.log2(carrier[::2] / wire.BASE[body])


def source_keys(data, i):
    keys = recording_keys({"id": data["ids"][i]})
    if "recording_keys" in data:
        keys.update(data["recording_keys"][i])
    return keys


def enrollment_indices(data, seed):
    """Fixed per (corpus, speaker, query), independent of rank, step and crop RNG."""
    ids = data["ids"]
    if not ids or any(len(data[k]) != len(ids) for k in ("caches", "speaker_ids", "texts")):
        raise ValueError("inconsistent enrollment rows")
    groups = defaultdict(list)
    texts = [text_key(t) for t in data["texts"]]
    sources = [source_keys(data, i) for i in range(len(ids))]
    if data.get("bundle_schema") != SCHEMA:
        panels = blocked_panel_rows()
        excluded = {text_key(r["text"]) for r in panels}
        blocked = set().union(*(recording_keys(r) for r in panels))
        if any(text in excluded or keys & blocked for text, keys in zip(texts, sources)):
            raise ValueError("training enrollment overlaps an excluded panel")
    for i, (cache, spk) in enumerate(zip(data["caches"], data["speaker_ids"])):
        if not cache or spk is None or not str(spk).strip() or not ids[i]:
            raise ValueError("missing corpus, speaker or recording ID")
        groups[cache, str(spk)].append(i)

    result = [None] * len(ids)
    for (cache, speaker), pool in groups.items():
        # Randomize the speaker pool once. Rotate per query, then backtrack only
        # on collisions (two microphones, overlapping crops, repeated prompts).
        random.Random(f"{seed}/{cache}/{speaker}").shuffle(pool)
        for q in pool:
            offset = random.Random(f"{seed}/{cache}/{speaker}/{ids[q]}").randrange(len(pool))

            def choose(start, used, taken, refs):
                if len(refs) == 3:
                    return refs
                for pos in range(start, len(pool)):
                    j = pool[(offset + pos) % len(pool)]
                    if texts[j] in used or sources[j] & taken:
                        continue
                    found = choose(pos + 1, used | {texts[j]}, taken | sources[j], refs + (j,))
                    if found is not None:
                        return found
                return None

            result[q] = choose(0, {texts[q]}, sources[q], ())
            if result[q] is None:
                raise ValueError(f"{cache}/{speaker}/{ids[q]}: need 3 disjoint same-speaker references")
    return tuple(result)


def blocked_panel_rows():
    rows = []
    for path, keys in ((PHYS / "panel.json", ("dev16", "held16")),
                       (PHYS / "panel_v2.json", ("dev48", "held64")),
                       (PHYS / "diff_fdtd/paired_modern_32.json", ("paired_modern_32",))):
        panel = json.loads(path.read_text())
        for key in keys:
            if not panel[key]:
                raise ValueError(f"empty exclusion panel {path}/{key}")
            rows.extend(panel[key])
    return rows


def _select(roots, speakers, limit, balance_sex, norm_path):
    import torch
    from . import pack_d1_teacher_bundle as pack

    panels = blocked_panel_rows()
    excluded = {text_key(r["text"]) for r in panels}
    sources = set().union(*(recording_keys(r) for r in panels))
    rows, seen, norm = [], set(), None
    for root in roots:
        if root.name not in RATES:
            raise ValueError(f"unknown native bandwidth for {root}")
        meta = pack._shard(root, "meta.pt")
        if (meta["fs"], meta["hop"]) != (wire.FS, wire.HOP) or meta["version"] not in (3, 5):
            raise ValueError(f"{root}: expected 48 kHz Stage 5 cache and 100 Hz plan")
        if (root / "meta.pt").resolve() == norm_path:
            norm = _norm(meta)
        source_file = root / "source_meta.json"
        source = json.loads(source_file.read_text()) if source_file.exists() else {}
        index = meta["index"]["train"]
        stats = meta.get("reference_stats", {}).get("train")
        if stats is not None and stats.shape != (len(index), 162):
            raise ValueError(f"{root}: invalid reference_stats")
        for i in meta["queries"]["train"]:
            row = index[i]
            uid, speaker = row["id"], str(row["speaker"])
            if speakers and speaker not in speakers:
                continue
            tags = source.get(uid, {})
            keys = recording_keys(row) | recording_keys(tags)
            if text_key(row["text"]) in excluded or keys & sources:
                continue
            if (not uid or uid in seen or row.get("split", "train") != "train"
                    or row["body"] not in wire.BASE or row["speaker"] is None or not speaker.strip()):
                raise ValueError(f"{root}/{uid}: duplicate ID or invalid train metadata")
            seen.add(uid)
            if any(d.get(k) not in (None, RATES[root.name]) for d in (row, tags)
                   for k in ("source_sr", "original_sr", "orig_sr")):
                raise ValueError(f"{uid}: original sample rate disagrees with {root.name}")
            rows.append((root, row, sorted(keys), stats[i] if stats is not None else None))
        del meta, source
    if norm is None:
        norm = _norm(torch.load(norm_path, map_location="cpu", weights_only=True, mmap=True))
    if balance_sex:
        by_sex = [[r for r in rows if r[1]["body"] == sex] for sex in ("male", "female")]
        rows = [r for pair in zip(*by_sex) for r in pair]
    rows = rows[:limit]
    if not rows:
        raise ValueError("no eligible training clips for the requested speakers and balance")
    return rows, norm


def _norm(meta):
    import torch
    from .pack_d1_teacher_bundle import norm_stats

    norm = norm_stats(meta)
    for key in ("ref_mean", "ref_std"):
        if key in meta:
            value = torch.as_tensor(meta[key]).float().clone()
            if (value.shape != (162,) or not torch.isfinite(value).all()
                    or (key == "ref_std" and (value < 0).any())):
                raise ValueError(f"invalid canonical {key}")
            norm[key] = value
    if ("ref_mean" in norm) != ("ref_std" in norm):
        raise ValueError("reference normalization requires both ref_mean and ref_std")
    return norm


def _aligned_word_timings(cache, row, data):
    """Expose aligned words in seconds under the D1 timing key, with its knot guard."""
    from . import pack_d1_teacher_bundle as pack
    from . import text_features

    uid, j = row["id"], row["local"]
    if uid not in cache.features:
        raise ValueError(f"{uid}: missing --text-cache features")
    tl = data["timelines"][j]
    spans = row.get("word_timings", tl.get("word_timings"))
    if spans is None:
        front = (cache.frontends or {}).get(uid)
        if isinstance(front, bytes):
            front = json.loads(zlib.decompress(front))
        if not front:
            raise ValueError(f"{uid}: need aligned word_timings or cached frontend")
        samples = text_features._word_spans(tl, front, ordinary=False)
        spans = np.asarray(samples, dtype=np.float64) / wire.FS
    return pack._plan_word_timings(cache, dict(id=uid, plan_word_timings=spans), data, j)


def _extract(row, data, sc, cache):
    import torch

    uid, j, n, off = row["id"], row["local"], row["samples"], row["offsets"]
    a, mid, _ = sc["offsets"][j]  # aligned half, never the ordinary trace
    t = row["plan_frames"] if "plan_frames" in row else row["frames"]
    if (data["ids"][j] != uid or sc["sex"][j] != row["body"] or n < 2048
            or t != (n + 479) // 480 or mid - a != (n + 239) // 240
            or min(a, off["plan"], off["pcm"], off["mel"]) < 0
            or ("offsets" in data and data["offsets"][j] != off)):
        raise ValueError(f"{uid}: inconsistent aligned endpoints or stale cache")
    start, m = off["plan"], row["mel_frames"]
    pcm = data["pcm"][off["pcm"]:off["pcm"] + n]
    if pcm.shape != (n,) or pcm.dtype not in (torch.int16, torch.float32):
        raise ValueError(f"{uid}: expected aligned mono int16 or float32 PCM")
    pitch = [data[k][start:start + t].clone() for k in ("f0", "voiced", "pitch_valid")]
    plan = data["plan"][start:start + t, :30].to(
        dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    bp = sc["base_phys"][a:mid].clone()
    mel = data["mel"][off["mel"]:off["mel"] + m].to(dtype=torch.float16, copy=True)
    if (plan.shape != (t, 30) or mel.shape != (m, 80) or not m
            or not all(torch.isfinite(x).all() for x in (plan, bp, mel, pcm))):
        raise ValueError(f"{uid}: incomplete or nonfinite aligned inputs")
    inject_f0(plan.numpy(), bp.numpy(), row["body"], *pitch)
    return dict(wav=pcm.clone(), plan=plan, base_phys=bp, ref_mel=mel,
                f0_100hz=pitch[0], voiced_100hz=pitch[1], pitch_valid_100hz=pitch[2],
                plan_word_timings=_aligned_word_timings(cache, row, data))


def pack_bundle(cache_dirs, norm_meta, text_cache, out, max_clips=None, speakers=None, balance_sex=False):
    import torch
    from exp_phys.diff_fdtd.build_base_phys_sidecar_v5 import CONFIG, validate_sidecar
    from . import pack_d1_teacher_bundle as pack
    from .text_features import TextCache

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"choose a fresh GT bundle path: {out}")
    roots = [Path(p) for p in _values(cache_dirs)]
    if not roots or len({p.name for p in roots}) != len(roots) or (max_clips is not None and max_clips < 1):
        raise ValueError("expected distinct cache directories and a positive --max-clips")
    canonical = next((r for r in roots if r.name == "cache_v3"), roots[0].parent / "cache_v3")
    norm_path = Path(norm_meta or canonical / "meta.pt").resolve()
    selected, norm = _select(roots, set(_values(speakers)), max_clips, balance_sex, norm_path)
    cache = TextCache(text_cache)
    cfg = json.loads(CONFIG.read_text())
    rows = [item[1] for item in selected]
    size = len(rows)
    bundle = dict(bundle_schema=SCHEMA, bundle_id=uuid.uuid4().hex, meta=norm,
                  ids=[r["id"] for r in rows], texts=[r["text"] for r in rows],
                  caches=[root.name for root, *_ in selected],
                  speaker_ids=[str(r["speaker"]) for r in rows],
                  recording_keys=[item[2] for item in selected],
                  is_female=[r["body"] == "female" for r in rows],
                  ordinary_samples=[r["samples"] for r in rows],
                  target_sr=[RATES[root.name] for root, *_ in selected],
                  text_cache_meta=dict(has_plan_word_timings=True, present=size, missing=0))
    stats = [item[3] for item in selected]
    if any(s is not None for s in stats):
        # A missing clip's statistics must contribute exactly zero after V4
        # normalization, as in PhysicalSpeakerEncoderV4(ref_stats=None).
        neutral = norm.get("ref_mean", torch.zeros(162))
        bundle["ref_stats"] = torch.stack([s if s is not None else neutral for s in stats])
        if not torch.isfinite(bundle["ref_stats"]).all():
            raise ValueError("nonfinite enrollment statistics")
    shards = defaultdict(list)
    for i, (root, row, _, _) in enumerate(selected):
        shards[root, row["shard"]].append(i)
    del selected, stats
    voiced_logs = defaultdict(list)
    speakers = list(zip(bundle["caches"], bundle["speaker_ids"]))
    for (root, name), indices in shards.items():
        data, sc = pack._shard(root, name), pack._shard(root / pack.SIDECAR, name)
        validate_sidecar(sc, data["ids"], cfg)
        for i in indices:
            clip = _extract(rows[i], data, sc, cache)
            for key, value in clip.items():
                if key not in bundle:
                    bundle[key] = [None] * size
                bundle[key][i] = value
            voiced_logs[speakers[i]].append(np.log2(clip["f0_100hz"].numpy()[clip["voiced_100hz"].numpy()]))
        del data, sc
    # Descriptive speaker anchor only. Pitch supervision always uses the raw masks.
    anchors = {key: float(np.exp2(np.median(np.concatenate(parts)))) for key, parts in voiced_logs.items()}
    bundle["ref_f0_hz"] = [anchors[key] for key in speakers]
    pack.atomic_save(bundle, out)
    print(f"Packed {size} aligned clips, {len(anchors)} speakers into {out}")


def _values(values):
    if isinstance(values, (str, Path)):
        values = [values]
    return [x.strip() for value in values or () for x in str(value).split(",") if x.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dirs", nargs="+", required=True, help="space or comma separated Stage 5 roots")
    p.add_argument("--norm-meta", type=Path, help="defaults to sibling cache_v3/meta.pt")
    p.add_argument("--text-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-clips", type=int)
    p.add_argument("--speakers", nargs="+", help="space or comma separated speaker IDs")
    p.add_argument("--balance-sex", action="store_true")
    pack_bundle(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
