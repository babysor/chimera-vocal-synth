#!/usr/bin/env python3
"""Build immutable RouteA_v6_p4_P2v3 sidecars in cache_v2/base_phys_v3.

Av already includes the profile's nasalCoupling (av_scaled=True). Abduction
is the Rust resting aperture in cm². Consumers must use both columns as-is.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import math
import multiprocessing as mp
from multiprocessing.util import Finalize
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

from build_base_phys_sidecar import BASE_PHYS_DIM, HOP_OUT, _finalize_clamps, _interp_rows, _pack_750
from eval_harness import ChimeraDaemon
from p2_motor_model import (FEAT_DIM, MAX_AMP, MOTOR_DIM, P2MotorNetV3,
                            extract_plan_features_daemon, predict_motor_tracks)
from step0_parity_gate_v3 import BASE_F0, ROOT

TARGET = "RouteA_v6_p4_P2v3"
CONFIG = EXP_PHYS / "configs" / "route_a_v6_p3.json"
BIN = ROOT / "target" / "release" / "chimera_v8_trace"
MOTOR = ROOT / "runs" / "p2_motor_v3" / "best_p2_motor_v3.pt"
SIDECAR = "base_phys_v3"


def _pack_750_v3(meta, ctrl, cfg, sex):
    """32 A, 31 gates, Av, Psub, f0, voicing, oq, skew, abd, sharp, jet_center."""
    if (ctrl.ndim != 2 or not len(ctrl) or ctrl.shape[1] != meta["n_ph"] + meta["n_or"] + 13
            or not np.isfinite(ctrl).all()):
        raise ValueError("invalid 750 Hz controls")
    coupling = float(cfg["profile_" + sex]["nasalCoupling"])
    if not math.isfinite(coupling) or coupling <= 0:
        raise ValueError(f"invalid nasalCoupling for {sex}")
    packed, body = _pack_750(meta, ctrl)
    packed[:, 63] *= coupling  # The only application of nasalCoupling.
    packed[:, 69] = ctrl[:, -4].clip(0., .50)  # abduction in cm²
    return packed, body


def read_trace(directory, uid, sex, cfg):
    if not uid or Path(uid).name != uid:
        raise ValueError(f"invalid trace stem {uid!r}")
    meta = json.loads((directory / f"{uid}_trace.json").read_text())
    n = int(meta["n_samples_out"])
    if (meta["base_f0"] != BASE_F0[sex] or meta["is_female"] != (sex == "female")
            or meta["fs_internal"] != 96000 or meta["ctrl_hz"] != 750
            or n <= 0 or meta["n_ag_96k"] != 2 * n or meta["n_ctrl"] != (2 * n + 127) // 128):
        raise ValueError(f"{uid} trace does not match {TARGET} geometry or voice")
    ctrl = np.fromfile(directory / f"{uid}_ctrl.f32", dtype=np.float32)
    packed, body = _pack_750_v3(meta, ctrl.reshape(meta["n_ctrl"], meta["row_width"]), cfg, sex)
    return packed, body, n


def ordinary_controls(packed, frames):
    pos = np.arange(frames, dtype=np.float64) * .01 * 750.
    return _finalize_clamps(_interp_rows(packed, pos))


def _aligned_controls(packed, row, timeline):
    # Piecewise linear inverse of the cache's existing DP timeline.
    src = np.asarray(timeline["plan_seconds"], dtype=np.float64)
    dst = np.asarray(timeline["audio_samples"], dtype=np.float64)
    knots = np.arange(0, row["samples"], HOP_OUT, dtype=np.float64)
    if len(knots) != row["frames"] or len(src) < 2 or src.shape != dst.shape:
        raise ValueError(f"invalid DP timeline for {row['id']}")
    j = np.clip(np.searchsorted(dst, knots, side="right") - 1, 0, len(src) - 2)
    alpha = np.clip((knots - dst[j]) / np.maximum(dst[j + 1] - dst[j], 1.), 0., 1.)
    t_sec = src[j] + alpha * (src[j + 1] - src[j])
    return _finalize_clamps(_interp_rows(packed, t_sec * 750.))


def _init_worker(binary, jobs):
    # Each worker owns one persistent CPU daemon. Only the parent touches CUDA.
    global _daemon
    torch.set_num_threads(1)
    _daemon = ChimeraDaemon(bin_path=binary, jobs=jobs, no_cavity=True)
    Finalize(None, _daemon.close, exitpriority=10)


def _features(items, cfg):
    return extract_plan_features_daemon(_daemon, items, cfg)


def _motor(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected a p2_v3_phys_lp motor checkpoint")
    net = P2MotorNetV3(feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
                       motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
                       ch=int(ck.get("ch", 128)), sigma=float(ck.get("sigma", 4.5)))
    net.load_state_dict(ck["state_dict"])
    alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
    if not all(map(math.isfinite, alphas.values())):
        raise ValueError("non-finite P2 alpha")
    return net.eval().to("cuda:0"), alphas


@torch.inference_mode()
def _predict(net, features, alphas):
    # predict_motor_tracks runs a forward + D2H sync per clip. Coalesce exact
    # lengths on the same V3 branch so edge-replicated LP never sees padding.
    groups = {}
    for uid, pf in features.items():
        groups.setdefault(pf["n_frames"], []).append(uid)
    tracks, single = {}, {}
    for ids in groups.values():
        if len(ids) == 1:
            single[ids[0]] = features[ids[0]]
            continue
        x = np.stack([features[uid]["features"] for uid in ids])
        y = net(torch.from_numpy(x).to("cuda:0"), alpha=1., **alphas)
        tracks.update(zip(ids, y.cpu().numpy()))
    tracks.update(predict_motor_tracks(net, single, device="cuda:0", alpha=1., **alphas))
    return tracks


def _precompute(pool, items, cfg, motor):
    plans = [pool.submit(_features, items[i:i + 32], cfg) for i in range(0, len(items), 32)]
    net, alphas = _motor(motor)
    features = {}
    for future in as_completed(plans):
        features.update(future.result())
    for item in items:
        uid, sex = item["id"], item["body"]
        pf = features[uid]
        if (pf["base_f0"] != BASE_F0[sex] or pf["is_female"] != (sex == "female")
                or pf["features"].shape != (pf["n_frames"], FEAT_DIM) or pf["n_frames"] <= 0):
            raise ValueError(f"{uid} unexpected Route A plan")
    tracks = _predict(net, features, alphas)
    for uid, track in tracks.items():
        if track.shape != (features[uid]["n_frames"], MOTOR_DIM) or not np.isfinite(track).all():
            raise ValueError(f"{uid} invalid 100 Hz P2 motor track")
    return tracks, alphas


def _job(row, track, cfg):
    uid, sex = row["id"], row["body"]
    clipped = np.clip(track, -MAX_AMP / .6, MAX_AMP / .6)
    return dict(plan_id=uid, stem=uid, profile=cfg["profile_" + sex], v2=cfg["v2_" + sex],
                f0_hz=BASE_F0[sex], motor_track_100hz=np.round(clipped.astype(np.float64), 4).tolist())

def _validate(sidecar, rows, cfg):
    ids = [r["id"] for r in rows]
    if (sidecar.get("target") != TARGET or sidecar.get("av_scaled") is not True
            or sidecar.get("config") != cfg or sidecar["ids"] != ids
            or sidecar["sex"] != [r["body"] for r in rows]):
        raise ValueError(f"incompatible immutable v3 sidecar for {rows[0]['shard']}")
    shapes = dict(base_body=(len(rows), 2),
                  base_phys=(sum(r["frames"] for r in rows), BASE_PHYS_DIM),
                  ord_base_phys=(sum(r["ordinary_frames"] for r in rows), BASE_PHYS_DIM))
    for name, shape in shapes.items():
        x = sidecar[name]
        if (x.shape != shape or x.dtype != torch.float32 or not np.isfinite(x.numpy()).all()
                or (name != "base_body" and (x[:, 69].min() < 0 or x[:, 69].max() > .5))):
            raise ValueError(f"invalid {name} in {rows[0]['shard']}")


def _process_shard(cache, name, rows, cfg, tracks, alphas):
    dest = cache / SIDECAR / name
    sh = torch.load(cache / name, mmap=True, map_location="cpu", weights_only=True)
    if ([r["id"] for r in rows] != sh["ids"] or sum(r["frames"] for r in rows) != len(sh["plan"])
            or sum(r["ordinary_frames"] for r in rows) != len(sh["ordinary"])):
        raise ValueError(f"{name} does not match cache index")
    _daemon.ensure_plans(rows)
    jobs = [_job(row, tracks[row["id"]], cfg) for row in rows]
    aligned, ordinary, bodies = [], [], []
    with tempfile.TemporaryDirectory(prefix="ut_bphys_v3_") as td:
        _daemon._call(dict(cmd="trace_physics", out_dir=str(Path(td).resolve()),
                           jobs=jobs, disable_cavity=True, float=True))
        for row in rows:
            uid = row["id"]
            packed, body, _ = read_trace(Path(td), uid, row["body"], cfg)
            aligned.append(_aligned_controls(packed, row, sh["timelines"][row["local"]]))
            ordinary.append(ordinary_controls(packed, row["ordinary_frames"]))
            bodies.append(body)
    sidecar = dict(target=TARGET, av_scaled=True, abd_unit="cm²", config=cfg,
                   disable_cavity=True, **alphas, ids=list(sh["ids"]),
                   sex=[r["body"] for r in rows], base_body=torch.from_numpy(np.stack(bodies)),
                   base_phys=torch.from_numpy(np.concatenate(aligned)),
                   ord_base_phys=torch.from_numpy(np.concatenate(ordinary)))
    _validate(sidecar, rows, cfg)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    # A crash may leave a partial .pt.tmp. A resumed writer never needs to
    # truncate it or treat it as a finished shard.
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.stem + ".",
                                     suffix=".pt.tmp", delete=False) as stream:
        tmp = Path(stream.name)
        torch.save(sidecar, stream)
    os.replace(tmp, dest)
    return name, len(rows), dest.stat().st_size


def _build(args, cfg, out):
    start = time.monotonic()
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=True)
    shards = {}
    for split in ("train", "val"):
        for row in meta["index"][split]:
            name, uid = row["shard"], row["id"]
            if (Path(name).name != name or not name.endswith(".pt")
                    or not uid or Path(uid).name != uid or row["body"] not in BASE_F0):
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
        # A clean forkserver shares CPU imports without inheriting CUDA state.
        mp.set_forkserver_preload(["numpy", "torch"])
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"),
                                 initializer=_init_worker,
                                 initargs=(args.bin.resolve(), args.jobs_per_worker)) as pool:
            tracks, alphas = _precompute(pool, list(unique.values()), cfg, args.motor)
            if previous is not None and previous != alphas:
                raise ValueError("P2 alphas differ from existing sidecars")
            print(f"[sidecar] P2 tracks ready in {time.monotonic() - start:.2f}s {alphas}", flush=True)
            futures = []
            for name, rows in sorted(pending.items(),
                                     key=lambda p: -sum(r["ordinary_frames"] for r in p[1])):
                subset = {r["id"]: tracks[r["id"]] for r in rows}
                futures.append(pool.submit(_process_shard, args.cache_dir, name,
                                           rows, cfg, subset, alphas))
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
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v2")
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--motor", type=Path, default=MOTOR)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--jobs-per-worker", type=int, default=10)
    args = ap.parse_args(argv)
    if min(args.workers, args.jobs_per_worker) < 1:
        ap.error("worker and job counts must be positive")
    cfg = json.loads(args.config.read_text())
    if cfg["name"] != "RouteA_v6_p3" or cfg.get("disable_cavity") is not True:
        ap.error("expected the no-cavity Route A v6 p3 config")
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
