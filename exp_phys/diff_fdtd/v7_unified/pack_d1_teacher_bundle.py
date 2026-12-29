#!/usr/bin/env python3
"""Pack completed D1 WAVs with their corresponding ordinary V7 inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import zlib

import soundfile as sf
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


SIDECAR = "base_phys_v5_r73b"
SR = 48000


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        name = tmp.name
    try:
        torch.save(payload, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _ready(rows, d1_dir, limit):
    """Use selection order within each quota. Never open a shard for an unready WAV."""
    pools = {"male": [], "female": []}
    seen = set()
    for index, row in enumerate(rows):
        cache, uid, sex = row["cache"], row["id"], row["body"]
        if not cache or Path(cache).name != cache or cache == ".." or sex not in pools:
            raise ValueError(f"invalid cache or body for {uid!r}")
        stem = uid.replace("/", "_").replace("\\", "_")
        path = d1_dir / "wavs" / cache / f"{stem}.wav"
        if path in seen:
            raise ValueError(f"duplicate D1 WAV path {path}")
        seen.add(path)
        if not path.is_file():
            continue
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as exc:
            print(f"Skipping unreadable WAV {path}: {exc}", flush=True)
            continue
        if info.frames != row["ordinary_samples"] or info.samplerate != SR or not info.frames:
            print(f"Skipping {path} ({info.frames} samples at {info.samplerate} Hz)", flush=True)
            continue
        if info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError(f"{path}: D1 requires mono PCM_16")
        pools[sex].append((index, row, path))
        if len(pools["male"]) >= (limit + 1) // 2 and len(pools["female"]) >= limit // 2:
            break
    return pools


def _shard(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid shard name {name!r}")
    return torch.load(root / path, map_location="cpu", weights_only=True, mmap=True)


def _extract(row, entry, path, data, sc):
    uid, n, j = row["id"], row["ordinary_samples"], entry["local"]
    nf = entry["ordinary_frames"]
    if (data["ids"][j] != uid or sc["ids"][j] != uid or sc["sex"][j] != row["body"]
            or int(sc["ordinary_samples"][j]) != n or entry["body"] != row["body"]
            or entry["text"] != row["text"] or row.get("ordinary_frames", nf) != nf
            or row.get("shard", entry["shard"]) != entry["shard"]):
        raise ValueError(f"{uid}: stale selection, cache index or sidecar")
    start = entry["offsets"]["ordinary"]
    _, mid, end = sc["offsets"][j]
    expected = (n + 479) // 480
    if (start < 0 or mid < 0 or end - mid != (n + 239) // 240
            or not (nf == expected or (n % 480 == 0 and nf == expected + 1))):
        raise ValueError(f"{uid}: inconsistent ordinary endpoints")
    # A view into an mmap would make torch.save serialize the entire shard.
    plan = data["ordinary"][start:start + nf, :30].to(
        dtype=torch.float16, copy=True, memory_format=torch.contiguous_format)
    bp = sc["base_phys"][mid:end].to(dtype=torch.float16, copy=True,
                                      memory_format=torch.contiguous_format)
    if (plan.shape != (nf, 30) or bp.ndim != 2 or len(bp) != end - mid
            or not torch.isfinite(plan).all() or not torch.isfinite(bp).all()):
        raise ValueError(f"{uid}: truncated or nonfinite fp16 inputs")
    wav, rate = sf.read(path, dtype="int16")
    if rate != SR or wav.shape != (n,):
        raise ValueError(f"{path}: WAV changed during packing")
    return plan, bp, torch.from_numpy(wav)


def _plan_word_timings(cache, row, data, index):
    """Resolve the same unexpanded, ordinary word spans as clip_text."""
    from exp_phys.diff_fdtd.v7_unified import text_features

    uid = row["id"]
    if uid not in cache.features:
        return None
    key = "plan_word_timings"
    if key in row:
        spans = row[key]
    else:
        tl = data["timelines"][index]
        if key in tl:
            spans = tl[key]
        else:
            front = (cache.frontends or {}).get(uid)
            if isinstance(front, bytes):
                front = json.loads(zlib.decompress(front))
            if not front:
                raise ValueError(f"{uid} has features but lacks lexical timing or frontend")
            spans = text_features._word_spans(tl, front, ordinary=True)

    spans = torch.as_tensor(spans, dtype=torch.float64)
    if (spans.shape != (len(cache[uid]), 2) or not spans.numel()
            or not torch.isfinite(spans).all() or (spans[:, 1] < spans[:, 0]).any()
            or (spans[1:, 0] < spans[:-1, 1]).any()):
        raise ValueError(f"{uid}: invalid or mismatched plan_word_timings")
    # A float32 round-up of e.g. 0.050 would move a half-open boundary
    # by a whole motor frame. Preserve its side of the 200 Hz knot.
    out = spans.float().contiguous()
    if not torch.isfinite(out).all():
        raise ValueError(f"{uid}: plan_word_timings overflow float32")
    knot = (spans * 200).round() * (1 / 200)
    crossed = (spans <= knot) != (out.double() <= knot)
    if crossed.any():
        direction = torch.where(spans <= knot, -torch.inf, torch.inf)
        out[crossed] = torch.nextafter(out[crossed], direction[crossed])
    return out


def norm_stats(source):
    """Accept a cache meta.pt or the embedded meta from a packed D1 bundle."""
    if isinstance(source, (str, Path)):
        source = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    meta = source.get("meta", source)
    stats = {k: torch.as_tensor(meta[k]).clone() for k in ("feat_mean", "feat_std")}
    if any(x.ndim != 1 or len(x) < 30 or not torch.isfinite(x).all() for x in stats.values()):
        raise ValueError("expected finite V7 planner normalization vectors")
    if not stats["feat_mean"][17] < .05:
        raise ValueError("expected bare plans with feat_mean[17] < 0.05 (epilarynx)")
    return stats


def _pack(selected, cache_root, text_cache=None, norm_meta=None):
    from exp_phys.diff_fdtd.build_base_phys_sidecar_v5 import CONFIG, validate_sidecar
    cfg = json.loads(CONFIG.read_text())
    rows = [row for _, row, _ in selected]
    size = len(rows)
    bundle = dict(ids=[r["id"] for r in rows], texts=[r["text"] for r in rows],
                  caches=[r["cache"] for r in rows], is_female=[r["body"] == "female" for r in rows],
                  ordinary_samples=[r["ordinary_samples"] for r in rows],
                  plan=[None] * size, base_phys=[None] * size, wav=[None] * size)
    if text_cache is not None:
        bundle["plan_word_timings"] = [None] * size
    by_cache = defaultdict(dict)
    for i, row in enumerate(rows):
        by_cache[row["cache"]][row["id"]] = i
    if norm_meta is not None:
        bundle["meta"] = norm_stats(norm_meta)
    for cache, wanted in sorted(by_cache.items()):
        root = cache_root / cache
        meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=True)
        if "meta" not in bundle:
            bundle["meta"] = norm_stats(meta)
        groups = defaultdict(list)
        for entry in meta["index"]["train"]:
            if entry["id"] in wanted:
                groups[entry["shard"]].append((wanted.pop(entry["id"]), entry))
        del meta
        if wanted:
            raise ValueError(f"{cache}: missing training entry for {next(iter(wanted))}")
        for name, items in groups.items():
            data, sc = _shard(root, name), _shard(root / SIDECAR, name)
            validate_sidecar(sc, data["ids"], cfg)
            for i, entry in items:
                _, row, path = selected[i]
                bundle["plan"][i], bundle["base_phys"][i], bundle["wav"][i] = _extract(
                    row, entry, path, data, sc)
                if text_cache is not None:
                    bundle["plan_word_timings"][i] = _plan_word_timings(
                        text_cache, row, data, entry["local"])
            del data, sc
    if text_cache is not None:
        present = sum(s is not None for s in bundle["plan_word_timings"])
        bundle["text_cache_meta"] = dict(has_plan_word_timings=True, present=present,
                                         missing=size - present)
    return bundle


def pack_bundle(selection_file, d1_dir, cache_root, out, max_clips=2000, text_cache=None, norm_meta=None):
    if max_clips < 1:
        raise ValueError("--max-clips must be positive")
    rows = json.loads(Path(selection_file).read_text())["rows"]
    pools = _ready(rows, Path(d1_dir), max_clips)
    male, female = pools["male"], pools["female"]
    # The limit is a ceiling. A partial D1 run must not turn a missing
    # quota into a large surplus of the other sex.
    pairs = min(max_clips // 2, len(male), len(female))
    nm = nf = pairs
    if 2 * pairs < max_clips:
        if len(male) > pairs:
            nm += 1
        elif len(female) > pairs:
            nf += 1
    chosen = sorted(male[:nm] + female[:nf])
    if not chosen:
        raise ValueError("no ready D1 clips")
    if text_cache is not None:
        from exp_phys.diff_fdtd.v7_unified.text_features import TextCache
        text_cache = TextCache(text_cache)
    bundle = _pack(chosen, Path(cache_root), text_cache, norm_meta)
    atomic_save(bundle, out)
    summary = ""
    if text_cache is not None:
        summary = " text_timings: present={present} missing={missing}".format(**bundle["text_cache_meta"])
    print(f"{len(chosen)} clips (M={nm}, F={len(chosen) - nm}), "
          f"{Path(out).stat().st_size / 1e6:.2f} MB -> {out}{summary}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection-file", "d1-dir", "cache-root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--max-clips", type=int, default=2000)
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--norm-meta", type=Path, help="canonical meta.pt or D1 bundle")
    pack_bundle(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
