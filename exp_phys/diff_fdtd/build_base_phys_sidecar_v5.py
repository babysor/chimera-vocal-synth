#!/usr/bin/env python3
"""Immutable r7.3b controls. Both clocks share one packed tensor per cache shard."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if sys.path[0] != str(HERE):
    sys.path.insert(0, str(HERE))
import step0_parity_gate_v4 as gate
import step0_parity_gate as step0
from step0_parity_gate_v4 import ROOT, w

CONFIG = HERE.parent / "configs/route_a_v6_p3.json"
PANEL = HERE.parent / "panel.json"
BIN = ROOT / "v4_r7_staging/chimera_v8_trace_v2"
MOTOR = ROOT / "runs/p2_motor_v3/best_p2_motor_v3.pt"
DIAG = Path("/tmp/r73_diag_traces/traces")
TARGET = "RouteA_v6_p4_P2v3"
SIDECAR = "base_phys_v5_r73b"
HZ, HOP_OUT = 200, 240
# Half-open ranges are serializable with weights_only=True, including scalars.
_WIDTHS = dict(A=36, open_g=35, jet=35, Av=1, Psub=1, dp=1, f0=1, voicing=1,
               oq=1, skew=1, abduction=1, sharp=1, ph_len=1, or_len=1, art=13,
               son=1, vowel=1, effort_pressure=1, d_asym=1, d_gap=1, closure=1,
               contact=1, tail=1, closure_sharp=1, s_oq=1, s_asym=1, s_asp=1,
               sublingual_area=1, A_vol=36, A_min=36, sheen_ctrl=3)
BASE_PHYS_V5_SLICES = {}
BASE_PHYS_V5_DIM = 0
for _key, _width in _WIDTHS.items():
    BASE_PHYS_V5_SLICES[_key] = (BASE_PHYS_V5_DIM, BASE_PHYS_V5_DIM + _width)
    BASE_PHYS_V5_DIM += _width
SCHEMA = dict(target=TARGET, v5_r73b_200hz_schema=True, control_hz=HZ, closed_loop=True,
              use_aux=True, disable_cavity=True, dim=BASE_PHYS_V5_DIM,
              slices=BASE_PHYS_V5_SLICES, av_scaled=True, abd_unit="cm²")


def pack_controls_v5(c):
    x = np.empty((len(c["A"]), BASE_PHYS_V5_DIM), np.float32)
    for key, (lo, hi) in BASE_PHYS_V5_SLICES.items():
        x[:, lo:hi] = c[key][:, None] if hi == lo + 1 else c[key]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite r7.3b controls")
    return x


def unpack_controls_v5(x):
    """Zero-copy views for NumPy and batched torch tensors."""
    if x.shape[-1] != BASE_PHYS_V5_DIM:
        raise ValueError("wrong r7.3b control width")
    return {k: x[..., i] if j == i + 1 else x[..., i:j]
            for k, (i, j) in BASE_PHYS_V5_SLICES.items()}


def profiles(cfg):
    return gate._mapping(cfg, json.loads(PANEL.read_text())["dev16"])


def read_trace_v5(directory, row):
    trace = gate._read(Path(directory), row, step0)
    if len(trace) != 8 or any(x is None for x in trace[5:]):
        raise ValueError(f"{row['id']}: require Trace v2 aux, P2 motor and source plan")
    return trace


def prepare_controls(trace, profile, hz=HZ):
    meta, ag, ctrl, _, art, aux, motor, source = trace
    return gate._prepare_controls(meta, ctrl, len(ag), hz=hz, m=profile, step0=step0,
                                  plan_art=art, aux=aux, use_aux=True, motor_track=motor,
                                  source_plan=source, prepare_glottis=True)


def aligned_controls_v5(native, timeline, samples):
    """Inverse DP on 48 kHz sample coordinates, including collapsed silence spans."""
    src = np.asarray(timeline["plan_seconds"], np.float64)
    dst = np.asarray(timeline["audio_samples"], np.float64)
    if (len(src) < 2 or src.shape != dst.shape or dst[0] != 0 or dst[-1] != samples
            or src[0] < 0 or not np.isfinite([src, dst]).all()
            or (np.diff(src) < 0).any() or (np.diff(dst) < 0).any()):
        raise ValueError("invalid inverse DP timeline")
    pos = np.interp(np.arange(0, samples, HOP_OUT), dst, src) * 750
    n = len(native["A"])
    if pos[-1] >= n:
        if pos[-1] - (n - 1) > 225:  # > 300 ms tail overhang indicates real mismatch
            raise ValueError(f"DP knot {pos[-1]} outside {n}-row Route A trace")
        pos = np.minimum(pos, float(n - 1))
    lo = pos.astype(np.intp)
    hi = np.minimum(lo + 1, n - 1)
    near = np.minimum(np.rint(pos).astype(np.intp), hi)
    c = {}
    for key, a in native.items():
        if key in ("open_g", "jet"):
            c[key] = a[near]
            continue
        t = (pos - lo).reshape((-1,) + (1,) * (a.ndim - 1))
        c[key] = (a[lo] + t * (a[hi] - a[lo])).astype(np.float32)
    c["art"][:, 8:] = native["art"][near, 8:]  # gap sentinel and legacy sites
    for key in ("A", "A_min", "A_vol"):
        a = native[key][near]
        np.copyto(c[key], a, where=(a < w.CLOSED) | (c[key] < w.CLOSED))
    np.minimum(c["A_min"], c["A"], out=c["A_min"])
    return c


def cache_roots(args):
    return [Path(p) for p in args.cache_dirs.split(",")] if args.cache_dirs else [args.cache_dir]


def cache_meta(root):
    meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=True)
    if meta["version"] not in (3, 5) or (meta["fs"], meta["hop"]) != (48000, 480):
        raise ValueError(f"{root}: expected v3/v5 cache, 48 kHz audio and 100 Hz plan")
    return meta


def validate_sidecar(sc, ids, cfg):
    x = sc["base_phys"]
    if (any(sc.get(k) != v for k, v in SCHEMA.items()) or sc["ids"] != ids or sc["config"] != cfg
            or any(len(sc[k]) != len(ids) for k in ("offsets", "sex", "ordinary_samples"))
            or x.dtype != torch.float32 or not x.is_contiguous()
            or x.shape != (sc["offsets"][-1][2], BASE_PHYS_V5_DIM)):
        raise ValueError(f"incompatible {SIDECAR} shard starting at {ids[0]}")


def _publish(dest, data):
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp") as f:
        torch.save(data, f)
        f.flush()
        os.link(f.name, dest)  # atomic, refuses to clobber a completed shard


def _process_shard(root, name, rows, cfg, alphas, plans):
    import build_base_phys_sidecar_v3 as v3
    data = torch.load(root / name, mmap=True, map_location="cpu", weights_only=True)
    ids = [r["id"] for r in rows]
    if data["ids"] != ids or [r["local"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"cache index mismatch in {name}")
    mapping = profiles(cfg)
    v3._daemon.ensure_plans(rows)
    blocks, offsets, sizes = [], [], []
    start = 0
    with tempfile.TemporaryDirectory(prefix="ut_r73b_") as td:
        jobs = []
        for row in rows:
            uid = row["id"]
            track, end, features = plans[uid]
            job = v3._job(row, track, cfg)
            jobs.append(job)
            # Persist the actual clipped, four-decimal wire values for gate._read.
            np.save(Path(td) / f"{uid}_motor.npy", np.asarray(job["motor_track_100hz"]))
            np.savez(Path(td) / f"{uid}_source.npz", end=end, features=features)
        v3._daemon._call(dict(cmd="trace_physics", out_dir=td, jobs=jobs,
                              disable_cavity=True, float=True))
        for row in rows:
            trace = read_trace_v5(td, row)
            profile = mapping[row["body"]]
            ordinary = prepare_controls(trace, profile)
            aligned = aligned_controls_v5(prepare_controls(trace, profile, 750),
                                           data["timelines"][row["local"]], row["samples"])
            blocks.extend((pack_controls_v5(aligned), pack_controls_v5(ordinary)))
            mid = start + len(blocks[-2])
            offsets.append((start, mid, mid + len(blocks[-1])))
            start = offsets[-1][2]
            sizes.append(len(trace[3]))  # actual Rust samples, even for a partial last knot
    sc = dict(**SCHEMA, **alphas, config=cfg, ids=ids, sex=[r["body"] for r in rows],
              offsets=offsets, ordinary_samples=sizes, base_phys=torch.from_numpy(np.concatenate(blocks)))
    _publish(root / SIDECAR / name, sc)
    return len(rows)


@torch.inference_mode()
def _motor_plans(pool, rows, args, cfg):
    import build_base_phys_sidecar_v3 as v3
    from p2_motor_model import P2MotorNetV3
    ck = torch.load(args.motor, map_location="cpu", weights_only=False)
    if ck["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected P2 motor v3")
    net = P2MotorNetV3(ch=ck.get("ch", 128), sigma=ck.get("sigma", 4.5))
    net.load_state_dict(ck["state_dict"])
    net.eval().to(args.device)
    alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
    items = [{k: r[k] for k in ("id", "body", "text")} for r in rows]
    voices = {r["id"]: r["body"] for r in rows}
    if len(voices) != len(rows):
        raise ValueError("duplicate plan IDs in cache")
    futures = [pool.submit(v3._features, items[i:i + 32], cfg) for i in range(0, len(items), 32)]
    groups = defaultdict(list)
    for future in as_completed(futures):
        for uid, p in future.result().items():
            if (p["dt"] != .01 or p["base_f0"] != gate.BASE_F0[voices[uid]]
                    or p["is_female"] != (voices[uid] == "female")):
                raise ValueError(f"unexpected Route A plan for {uid}")
            groups[p["n_frames"]].append((uid, p))
    # No padding through P2's edge-replicated low-pass filters.
    plans = {}
    for group in groups.values():
        for i in range(0, len(group), 128):
            batch = group[i:i + 128]
            x = np.stack([p["features"] for _, p in batch])
            y = net(torch.from_numpy(x).to(args.device), alpha=1., **alphas).cpu().numpy()
            if not np.isfinite(y).all():
                raise FloatingPointError("nonfinite P2 prediction")
            for (uid, p), track in zip(batch, y):
                plans[uid] = track, p["end"], p["features"][:, [3, -10, -7, -5, -4]]
    return plans, alphas


def build(root, args, cfg):
    import build_base_phys_sidecar_v3 as v3
    meta = cache_meta(root)
    out = root / SIDECAR
    out.mkdir(exist_ok=True)
    shards = defaultdict(list)
    for split in ("train", "val"):
        for r in meta["index"][split]:
            if (Path(r["shard"]).name != r["shard"] or not r["shard"].endswith(".pt")
                    or not r["id"] or Path(r["id"]).name != r["id"] or r["body"] not in gate.BASE_F0):
                raise ValueError("invalid cache member")
            shards[r["shard"]].append(r)
    pending, previous = {}, set()
    for name, rows in shards.items():
        rows.sort(key=lambda r: r["local"])
        dest = out / name
        if not dest.exists():
            pending[name] = rows
            continue
        if not args.resume:
            raise FileExistsError(f"{dest} exists, use --resume")
        sc = torch.load(dest, mmap=True, map_location="cpu", weights_only=True)
        validate_sidecar(sc, [r["id"] for r in rows], cfg)
        if sc["sex"] != [r["body"] for r in rows]:
            raise ValueError(f"sex mismatch in {name}")
        previous.add((sc["alpha_m"], sc["alpha_f"]))
    print(f"{root}: {len(pending)}/{len(shards)} shards pending", flush=True)
    if len(previous) > 1:
        raise ValueError("mixed P2 alphas in completed shards")
    if not pending:
        return
    started = time.monotonic()
    rows = [r for group in pending.values() for r in group]
    workers = min(len(pending), args.workers)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"),
                             initializer=v3._init_worker, initargs=(args.bin.resolve(), args.jobs)) as pool:
        plans, alphas = _motor_plans(pool, rows, args, cfg)
        if previous and previous != {(alphas["alpha_m"], alphas["alpha_f"])}:
            raise ValueError("P2 alphas differ from completed shards")
        order = sorted(pending, key=lambda k: -sum(r["ordinary_frames"] for r in pending[k]))
        futures = [pool.submit(_process_shard, root, k, pending[k], cfg, alphas,
                               {r["id"]: plans[r["id"]] for r in pending[k]}) for k in order]
        done = 0
        for f in as_completed(futures):
            done += f.result()
            rate = done * 60 / (time.monotonic() - started)
            print(f"{root} {done}/{len(rows)} {rate:.1f} clips/min ETA {(len(rows)-done)/rate:.1f} min",
                  flush=True)


def diag_traces(directory=DIAG):
    mapping = profiles(json.loads(CONFIG.read_text()))
    for sex, m in mapping.items():
        row = dict(id=f"d_{sex[0]}01_conv", body=sex)
        yield row, m, read_trace_v5(directory, row)


def round_trip(directory=DIAG):
    for row, profile, trace in diag_traces(directory):
        c = prepare_controls(trace, profile)
        x = pack_controls_v5(c)
        restored = unpack_controls_v5(x)
        assert c.keys() == restored.keys() and x.flags.c_contiguous
        for k in c:
            np.testing.assert_allclose(restored[k], c[k], atol=1e-6, rtol=1e-6, err_msg=k)
        err = max(abs(restored[k] - v.astype(np.float32)).max() for k, v in c.items())
        print(f"{row['id']} {x.shape} round-trip PASS max_abs_fp32={err:g}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    p.add_argument("--cache-dirs", help="comma-separated, e.g. cache_v3,cache_v5_clean")
    p.add_argument("--bin", type=Path, default=BIN)
    p.add_argument("--no-cavity", action="store_true", default=True, help="always enabled")
    p.add_argument("--motor", type=Path, default=MOTOR)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--device", default="cuda:0", help="P2 inference device, cpu for local builds")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--test", "--self-test", action="store_true")
    p.add_argument("--trace-dir", type=Path, default=DIAG)
    args = p.parse_args()
    if args.test:
        return round_trip(args.trace_dir)
    if min(args.workers, args.jobs) < 1:
        p.error("workers and jobs must be positive")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    mp.set_forkserver_preload(["numpy", "torch"])
    cfg = json.loads(args.config.read_text())
    for root in cache_roots(args):
        build(root, args, cfg)


if __name__ == "__main__":
    main()
