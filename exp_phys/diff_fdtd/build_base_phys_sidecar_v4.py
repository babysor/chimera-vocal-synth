#!/usr/bin/env python3
"""Build immutable RouteA_v6_p4_P2v3 r5 controls in cache_v3/base_phys_v4.

Ordinary rows use the 100 Hz zipper rung. Aligned rows follow the inverse
cache timeline on the 750 Hz trace. Av and both branch lengths are already
profile-scaled. Abduction is a resting aperture in cm².
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
for path in (EXP_PHYS, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_base_phys_sidecar_v3 as v3
from build_base_phys_sidecar import HOP_OUT, _interp_rows
from p2_motor_model import FEAT_DIM, MOTOR_DIM
import step0_parity_gate as step0
import step0_parity_gate_v4 as gate
from step0_parity_gate_v4 import BASE_F0, ROOT, w

TARGET = "RouteA_v6_p4_P2v3"
SIDECAR = "base_phys_v4_r72"
SCHEMA_KEY = "v4_r72_schema"
AREA_FLOOR = 1.e-3
BASE_PHYS_V4_DIM = 94
CONFIG = EXP_PHYS / "configs" / "route_a_v6_p3.json"
BIN = ROOT / "v4_r7_staging" / "chimera_v8_trace_v2"
MOTOR = ROOT / "runs" / "p2_motor_v3" / "best_p2_motor_v3.pt"


@lru_cache(maxsize=1)
def _profiles(config_json):
    # _mapping validates the actual dev16 panel. Cache its two profiles per
    # process, independently of which speakers happen to be in this shard.
    items = json.loads((EXP_PHYS / "panel.json").read_text())["dev16"]
    return gate._mapping(json.loads(config_json), items)


def _profile(cfg, sex):
    if sex not in BASE_F0:
        raise ValueError(f"invalid voice {sex!r}")
    return _profiles(json.dumps(cfg, allow_nan=False))[sex]


def pack_controls_v4(c):
    """Pack _prepare_controls output as [F,94] float32, with no further scaling."""
    weights = c["jet"][:, 18:35]
    level = weights.sum(-1)
    pos = (weights * np.arange(17)).sum(-1) / np.where(level > 0, level, 1.)
    # art = teeth, lat, labio, voice, abd, son, onset, ptk, gap.
    packed = np.column_stack((
        c["A"], c["open_g"],                                       # 0:36, 36:71
        c["Av"], c["Psub"], c["dp"], c["f0"], c["voicing"],       # 71:76
        c["oq"], c["skew"], np.clip(c["abduction"], 0., .50),
        c["sharp"], c["ph_len"], c["or_len"],                     # 76:82
        pos.astype(np.float32), level, c["art"], c["vowel"],      # 82:84, 84:93, 93
    )).astype(np.float32, copy=False)
    if packed.shape != (len(weights), BASE_PHYS_V4_DIM) or not np.isfinite(packed).all():
        raise ValueError("expected finite 94-column v4 controls")
    return packed


def read_trace_v4(directory, uid, sex, cfg):
    """Read a no-cavity trace, including optional 100 Hz plan articulation."""
    if not uid or uid in (".", "..") or Path(uid).name != uid:
        raise ValueError(f"invalid trace stem {uid!r}")
    _profile(cfg, sex)
    # The r5 reader uses step0._load_trace and checks the voice, 96/48 kHz
    # durations, 750 Hz geometry, nonnegative Ag and all three data arrays.
    try:
        meta, _, ctrl, wav, plan_art, _ = gate._read(
            Path(directory), {"id": uid, "body": sex}, step0)
    except (AssertionError, KeyError, TypeError, FloatingPointError) as exc:
        raise ValueError(f"{uid} invalid physics trace: {exc}") from exc
    if meta.get("schema_version", 1) < 2:
        raise ValueError(f"{uid} expected Trace v2 (schema_version >= 2)")
    n = len(wav)
    if (meta.get("stem", uid) != uid or wav.ndim != 1
            or meta.get("fs_out", step0.FS_OUT) != step0.FS_OUT
            or meta.get("oversample", 2) != 2 or meta.get("ctrl_every", 128) != 128
            or any(not isinstance(meta[k], int) or meta[k] < 2 for k in ("n_ph", "n_or"))
            or ctrl.shape != (meta["n_ctrl"], meta["row_width"])):
        raise ValueError(f"{uid} invalid trace geometry or rate")
    if plan_art is not None:
        frames = (n + HOP_OUT - 1) // HOP_OUT
        if (plan_art.ndim != 2 or plan_art.shape[1] != 4 or not len(plan_art)
                or abs(len(plan_art) - frames) > 1 or plan_art.dtype != np.float32
                or not np.isfinite(plan_art).all()):
            raise ValueError(f"{uid} invalid 100 Hz plan_art")
    return meta, ctrl, n, plan_art


def ordinary_controls_v4(meta, ctrl, n_samples_out, cfg, sex, plan_art, frames=None,
                         *, allow_tail_mismatch=False):
    """Use the exact rung2b 100 Hz windows, held targets and plan filter (no aux)."""
    c = gate._prepare_controls(meta, ctrl, 2 * n_samples_out, hz=100,
                               m=_profile(cfg, sex), step0=step0, plan_art=plan_art,
                               use_aux=False)
    packed = pack_controls_v4(c)
    np.clip(packed, *_limits(False, sex == "female"), out=packed)
    if sex == "female":
        packed[:, 15:18] = 1.
        packed[:, 34:36] = 1.
    if frames is None or frames == len(packed):
        return packed
    # The cache uses ceil(plan duration / .01), while Rust rounds to samples.
    if frames <= 0 or (not allow_tail_mismatch and abs(frames - len(packed)) > 1):
        raise ValueError(f"expected {frames} ordinary frames, trace has {len(packed)}")
    if abs(frames - len(packed)) > 1:
        print(f"[sidecar_v4 WARN] ordinary frame mismatch: cache={frames} trace={len(packed)}", flush=True)
    if frames < len(packed):
        return packed[:frames]
    return np.concatenate((packed, np.repeat(packed[-1:], frames - len(packed), axis=0)))


def _limits(aligned, is_female=False):
    """Bounds shared by clipping and sidecar validation, per-sex CFL safe."""
    lo = np.full(BASE_PHYS_V4_DIM, -np.inf, np.float32)
    hi = np.full(BASE_PHYS_V4_DIM, np.inf, np.float32)
    lo[:36] = AREA_FLOOR
    lo[36:71], hi[36:71] = 0., 1.
    lo[71:73] = 0.  # Av, lung pressure. Column 73 is signed subglottal pressure.
    lo[78], hi[78] = 0., .50
    n_ph, n_or = (15, 16) if is_female else (18, 18)
    lo[80] = n_ph * w.C * w.H / .97
    lo[81] = n_or * w.C * w.H / .97
    lo[82:84], hi[82] = 0., 16.
    lo[92] = -1.  # gap sentinel -1.0 means closed / invalid
    lo[93], hi[93] = 0., 1.
    if aligned:
        lo[74:80] = [55., 0., .24, .45, 0., .24]
        hi[74:80] = [420., 1., .86, .80, .50, .96]
    return lo, hi


_ALIGNED_LIMITS_M = _limits(True, False)
_ALIGNED_LIMITS_F = _limits(True, True)
_ORDINARY_LIMITS_M = _limits(False, False)
_ORDINARY_LIMITS_F = _limits(False, True)


def aligned_controls_v4(meta, ctrl, n_samples_out, cfg, sex, plan_art, row, timeline):
    """Sample r7.2 controls at the inverse DP times used by align_v3_mms.warp_plan."""
    is_female = sex == "female"
    src = np.asarray(timeline["plan_seconds"], np.float64)
    dst = np.asarray(timeline["audio_samples"], np.float64)
    knots = np.arange(0, row["samples"], HOP_OUT, dtype=np.float64)
    if (not len(knots) or len(knots) != row["frames"] or src.ndim != 1 or len(src) < 2
            or src.shape != dst.shape or not np.isfinite(src).all() or not np.isfinite(dst).all()
            or src[0] < 0 or dst[0] != 0 or dst[-1] != row["samples"]
            or (np.diff(src) < 0).any() or (np.diff(dst) < 0).any()):
        raise ValueError(f"invalid DP timeline for {row['id']}")
    j = np.searchsorted(dst, knots, side="right") - 1
    alpha = (knots - dst[j]) / (dst[j + 1] - dst[j])
    seconds = src[j] + alpha * (src[j + 1] - src[j])
    c = gate._prepare_controls(meta, ctrl, 2 * n_samples_out, hz=750,
                               m=_profile(cfg, sex), step0=step0, plan_art=plan_art,
                               use_aux=False)
    native = pack_controls_v4(c)
    pos = np.clip(seconds * 750., 0., len(native) - 1)
    # Preserve gap sentinel (-1.0) separately so interpolating across closures
    # never synthesizes a fictitious narrow gap.
    gap_native = native[:, 92].copy()
    valid_gap = gap_native > 2.e-4
    nearest = np.rint(pos).astype(np.intp)
    out = _interp_rows(native, pos)
    gap_interp = np.where(valid_gap[nearest], np.maximum(gap_native[nearest], 2.e-4), -1.)
    lo_idx = np.floor(pos).astype(np.intp)
    hi_idx = np.minimum(lo_idx + 1, len(native) - 1)
    both_valid = valid_gap[lo_idx] & valid_gap[hi_idx]
    w_hi = pos - lo_idx
    gap_interp[both_valid] = (1. - w_hi[both_valid]) * gap_native[lo_idx[both_valid]] + w_hi[both_valid] * gap_native[hi_idx[both_valid]]
    out[:, 92] = gap_interp.astype(np.float32)
    np.clip(out, *(_ALIGNED_LIMITS_F if is_female else _ALIGNED_LIMITS_M), out=out)
    gates = out[:, 36:71]
    gates[native[nearest, 36:71] == 0.] = 0.
    if is_female:
        out[:, 15:18] = 1.
        out[:, 34:36] = 1.
    return out


def _precompute(pool, items, cfg, motor):
    """Obtain motor tracks and articulation from the same Route A plan."""
    plans = [pool.submit(v3._features, items[i:i + 32], cfg) for i in range(0, len(items), 32)]
    net, alphas = v3._motor(motor)
    features, plan_art = {}, {}
    for future in as_completed(plans):
        features.update(future.result())
    for item in items:
        uid, sex = item["id"], item["body"]
        pf = features[uid]
        if (pf["base_f0"] != BASE_F0[sex] or pf["is_female"] != (sex == "female")
                or pf["dt"] != .01 or pf["n_frames"] <= 0
                or pf["features"].shape != (pf["n_frames"], FEAT_DIM)):
            raise ValueError(f"{uid} unexpected Route A plan")
        plan_art[uid] = np.ascontiguousarray(pf["features"][:, [12, 13, 14, 19]], np.float32)
    # Retain v3's exact-length batches for the edge-replicated P2 low-pass.
    tracks = v3._predict(net, features, alphas)
    for uid, art in plan_art.items():
        track = tracks[uid]
        if track.shape != (len(art), MOTOR_DIM) or not np.isfinite(track).all():
            raise ValueError(f"{uid} invalid 100 Hz P2 motor track")
    return tracks, plan_art, alphas


def _validate(sidecar, rows, cfg):
    name = rows[0]["shard"]
    if (sidecar.get("target") != TARGET or sidecar.get("av_scaled") is not True
            or sidecar.get("abd_unit") != "cm²" or sidecar.get(SCHEMA_KEY) is not True
            or sidecar.get("disable_cavity") is not True or sidecar.get("config") != cfg
            or sidecar.get("ids") != [r["id"] for r in rows]
            or sidecar.get("sex") != [r["body"] for r in rows]):
        raise ValueError(f"incompatible immutable v4 r7.2 sidecar for {name}")
    for key in ("alpha_m", "alpha_f"):
        value = sidecar.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"invalid {key} in {name}")
    shapes = dict(base_body=(len(rows), 2),
                  base_phys=(sum(r["frames"] for r in rows), BASE_PHYS_V4_DIM),
                  ord_base_phys=(sum(r["ordinary_frames"] for r in rows), BASE_PHYS_V4_DIM))
    for key, shape in shapes.items():
        x = sidecar.get(key)
        if not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != torch.float32:
            raise ValueError(f"invalid {key} shape or dtype in {name}")
        a = x.numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {key} in {name}")
        if key == "base_body":
            if (a <= 0).any() or (a[:, 1] >= 1).any():
                raise ValueError(f"invalid body geometry in {name}")
            continue
        # Per-row sex bounds & female unit pad verification
        off = 0
        span_key = "frames" if key == "base_phys" else "ordinary_frames"
        for r in rows:
            n = r[span_key]
            seg = a[off:off + n]
            off += n
            is_f = r["body"] == "female"
            if key == "base_phys":
                lo, hi = _ALIGNED_LIMITS_F if is_f else _ALIGNED_LIMITS_M
            else:
                lo, hi = _ORDINARY_LIMITS_F if is_f else _ORDINARY_LIMITS_M
            if (seg.min(0) < lo).any() or (seg.max(0) > hi).any():
                raise ValueError(f"out-of-range {key} for {r['id']} in {name}")
            if is_f and (not np.all(seg[:, 15:18] == 1.) or not np.all(seg[:, 34:36] == 1.)):
                raise ValueError(f"bad female unit padding in {key} for {r['id']}")


def _process_shard(cache, name, rows, cfg, tracks, plan_art, alphas):
    dest = cache / SIDECAR / name
    sh = torch.load(cache / name, mmap=True, map_location="cpu", weights_only=True)
    if ([r["id"] for r in rows] != sh["ids"] or len(sh["timelines"]) != len(rows)
            or sum(r["frames"] for r in rows) != len(sh["plan"])
            or sum(r["ordinary_frames"] for r in rows) != len(sh["ordinary"])):
        raise ValueError(f"{name} does not match cache index")
    # v3._init_worker owns one persistent, no-cavity ChimeraDaemon per worker.
    v3._daemon.ensure_plans(rows)
    jobs = [v3._job(r, tracks[r["id"]], cfg) for r in rows]
    aligned, ordinary, bodies = [], [], []
    with tempfile.TemporaryDirectory(prefix="ut_bphys_v4_") as td:
        v3._daemon._call(dict(cmd="trace_physics", out_dir=str(Path(td).resolve()),
                              jobs=jobs, disable_cavity=True, float=True))
        for row in rows:
            uid, sex = row["id"], row["body"]
            meta, ctrl, n, _ = read_trace_v4(td, uid, sex, cfg)
            art = plan_art[uid]
            raw = ordinary_controls_v4(meta, ctrl, n, cfg, sex, art, row["ordinary_frames"],
                                       allow_tail_mismatch=True)
            ordinary.append(raw)
            timeline = sh["timelines"][row["local"]]
            aligned.append(aligned_controls_v4(meta, ctrl, n, cfg, sex, art, row, timeline))
            total = raw[:, 80] + raw[:, 81]
            bodies.append([np.median(total), np.median(raw[:, 80] / total)])
    sidecar = dict(target=TARGET, av_scaled=True, abd_unit="cm²", v4_r72_schema=True,
                   area_floor=AREA_FLOOR, config=cfg, disable_cavity=True, **alphas,
                   ids=list(sh["ids"]), sex=[r["body"] for r in rows],
                   base_body=torch.from_numpy(np.asarray(bodies, dtype=np.float32)),
                   base_phys=torch.from_numpy(np.concatenate(aligned)),
                   ord_base_phys=torch.from_numpy(np.concatenate(ordinary)))
    _validate(sidecar, rows, cfg)
    # Publish the closed temp file atomically, without replacing an existing shard.
    stream = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.stem + ".",
                                         suffix=".pt.tmp", delete=False)
    try:
        with stream:
            torch.save(sidecar, stream)
        os.link(stream.name, dest)
    finally:
        os.unlink(stream.name)
    return name, len(rows), dest.stat().st_size


def _build(args, cfg, out):
    start = time.monotonic()
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=True)
    if (meta.get("version") != 3 or meta.get("fs") != step0.FS_OUT or meta.get("hop") != HOP_OUT):
        raise ValueError("expected cache_v3 with 48 kHz audio and a 480-sample hop")
    shards = {}
    for split in ("train", "val"):
        for row in meta["index"][split]:
            name, uid = row["shard"], row["id"]
            if (Path(name).name != name or not name.endswith(".pt")
                    or not uid or uid in (".", "..") or Path(uid).name != uid
                    or row["body"] not in BASE_F0 or min(row["frames"], row["ordinary_frames"]) < 1):
                raise ValueError(f"invalid cache member {name}/{uid}")
            shards.setdefault(name, []).append(row)

    pending, unique = {}, {}
    total_bytes = 0
    previous = None
    for name, rows in shards.items():
        rows.sort(key=lambda r: r["local"])
        if ([r["local"] for r in rows] != list(range(len(rows)))
                or len({r["id"] for r in rows}) != len(rows)):
            raise ValueError(f"invalid clip ordering in {name}")
        dest = out / name
        if dest.is_symlink():
            raise ValueError(f"refusing sidecar symlink {dest}")
        if dest.exists():
            saved = torch.load(dest, mmap=True, map_location="cpu", weights_only=True)
            _validate(saved, rows, cfg)
            alphas = {k: saved[k] for k in ("alpha_m", "alpha_f")}
            if previous is not None and alphas != previous:
                raise ValueError("mixed P2 alphas in existing sidecars")
            previous = alphas
            total_bytes += dest.stat().st_size
            continue
        pending[name] = rows
        for r in rows:
            item = {k: r[k] for k in ("id", "text", "body")}
            if unique.setdefault(r["id"], item) != item:
                raise ValueError(f"conflicting plans for {r['id']}")

    workers = min(len(pending), args.workers)
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError("P2MotorNetV3 precomputation requires CUDA GPU 0")
        print(f"[sidecar] {len(unique)} unique clips, {len(pending)} shards, "
              f"{workers} workers x {args.jobs_per_worker} jobs", flush=True)
        torch.backends.cudnn.allow_tf32 = False  # Match step0_parity_gate_v4.
        # A clean forkserver shares CPU imports without inheriting CUDA state.
        mp.set_forkserver_preload(["numpy", "torch"])
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"),
                                 initializer=v3._init_worker,
                                 initargs=(args.bin.resolve(), args.jobs_per_worker)) as pool:
            tracks, plan_art, alphas = _precompute(pool, list(unique.values()), cfg, args.motor)
            if previous is not None and previous != alphas:
                raise ValueError("P2 alphas differ from existing sidecars")
            print(f"[sidecar] P2 tracks ready in {time.monotonic() - start:.2f}s {alphas}", flush=True)
            futures = []
            for name, rows in sorted(pending.items(),
                                     key=lambda p: -sum(r["ordinary_frames"] for r in p[1])):
                subset = {r["id"]: tracks[r["id"]] for r in rows}
                art = {uid: plan_art[uid] for uid in subset}
                futures.append(pool.submit(_process_shard, args.cache_dir, name,
                                           rows, cfg, subset, art, alphas))
            clips = 0
            for i, future in enumerate(as_completed(futures), 1):
                name, count, size = future.result()
                total_bytes += size
                clips += count
                elapsed = time.monotonic() - start
                print(f"[sidecar] {i}/{len(pending)} {name} {clips / elapsed:.1f} clips/s", flush=True)
    print(json.dumps(dict(target=TARGET, shards=len(shards), done=len(pending),
                          skipped=len(shards) - len(pending), train_clips=len(meta["index"]["train"]),
                          val_clips=len(meta["index"]["val"]), total_mb=round(total_bytes / 2**20, 2),
                          elapsed_s=round(time.monotonic() - start, 2), nonfinite=0)), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--motor", type=Path, default=MOTOR)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--jobs-per-worker", type=int, default=10)
    args = ap.parse_args(argv)
    if min(args.workers, args.jobs_per_worker) < 1:
        ap.error("worker and job counts must be positive")
    cfg = json.loads(args.config.read_text())
    _profiles(json.dumps(cfg, allow_nan=False))
    torch.set_num_threads(1)
    out = args.cache_dir / SIDECAR
    out.mkdir(exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _build(args, cfg, out)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
