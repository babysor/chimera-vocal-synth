#!/usr/bin/env python3
"""Build immutable base_phys sidecar shards for cache_v2 from chimera_v8_trace.

Writes strictly to <cache_dir>/base_phys/<shard_name> without touching cache_v2/*.pt.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
if str(EXP_PHYS) not in sys.path:
    sys.path.insert(0, str(EXP_PHYS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_harness import ChimeraDaemon  # noqa: E402

FS_OUT = 48000
HOP_OUT = 480
BASE_PHYS_DIM = 72  # 32 A + 31 open_g + 9 [Av, Psub, f0, voicing, oq, skew, abd, sharp, jet_center]


def _resample_branch(arr: np.ndarray, n_dst: int) -> np.ndarray:
    _, n_src = arr.shape
    if n_src == n_dst:
        return arr.astype(np.float32, copy=True)
    x_src = (np.arange(n_src, dtype=np.float64) + 0.5) / n_src
    x_dst = (np.arange(n_dst, dtype=np.float64) + 0.5) / n_dst
    idx = np.clip(np.searchsorted(x_src, x_dst, side="right") - 1, 0, n_src - 2)
    denom = np.maximum(x_src[idx + 1] - x_src[idx], 1e-12)
    w = np.clip((x_dst - x_src[idx]) / denom, 0.0, 1.0)
    return (arr[:, idx] * (1.0 - w)[None, :] + arr[:, idx + 1] * w[None, :]).astype(np.float32)


def _interp_rows(mat: np.ndarray, pos: np.ndarray) -> np.ndarray:
    n_src = mat.shape[0]
    if n_src == 1:
        return np.repeat(mat, len(pos), axis=0).astype(np.float32)
    p = np.clip(pos, 0.0, float(n_src - 1))
    lo = np.floor(p).astype(np.int64)
    hi = np.minimum(lo + 1, n_src - 1)
    w = (p - lo).astype(np.float32)[:, None]
    return (mat[lo] * (1.0 - w) + mat[hi] * w).astype(np.float32)


def _pack_750(meta: dict, ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_ph, n_or = int(meta["n_ph"]), int(meta["n_or"])
    n_ctrl = ctrl.shape[0]
    ph_raw = _resample_branch(ctrl[:, :n_ph], 16)
    or_raw = _resample_branch(ctrl[:, n_ph:n_ph + n_or], 16)
    area_raw = np.maximum(np.concatenate((ph_raw, or_raw), axis=1), 0.0).astype(np.float32)

    face_min = np.minimum(area_raw[:, :-1], area_raw[:, 1:])
    u = np.clip((face_min - 0.002) / (0.02 - 0.002), 0.0, 1.0)
    open_g = np.where(face_min <= 0.002, 0.0, u * u * (3.0 - 2.0 * u)).astype(np.float32)

    extra = ctrl[:, n_ph + n_or:]
    # [ph_len, or_len, velum_port, p_lung, p_sub, f0, voicing, oq, skew, abduction, sharp, oral_noise_idx, noise_level]
    ph_len = extra[:, 0]
    or_len = extra[:, 1]
    l_tot = float(np.clip(np.median(ph_len + or_len), 14.0, 20.0))
    phi = float(np.clip(np.median(ph_len / np.maximum(ph_len + or_len, 1e-6)), 0.44, 0.56))
    base_body = np.array([l_tot, phi], dtype=np.float32)

    av = np.maximum(extra[:, 2], 0.0).astype(np.float32)
    psub = np.maximum(extra[:, 3], 0.0).astype(np.float32)  # p_lung (CGS dyn/cm^2)
    f0 = np.clip(extra[:, 5], 55.0, 420.0).astype(np.float32)
    voicing = np.clip(extra[:, 6], 0.0, 1.0).astype(np.float32)
    oq = np.clip(extra[:, 7], 0.24, 0.86).astype(np.float32)
    skew = np.clip(extra[:, 8], 0.45, 0.80).astype(np.float32)
    abd = np.clip(extra[:, 9], 0.0, 1.0).astype(np.float32)
    sharp = np.clip(extra[:, 10], 0.24, 0.96).astype(np.float32)
    noise_idx = extra[:, 11]
    noise_lvl = extra[:, 12]

    valid = (noise_idx >= 0) & (noise_lvl > 0)
    if n_or > 1:
        mapped = 16.0 + 14.0 * np.clip(noise_idx / float(n_or - 1), 0.0, 1.0)
    else:
        mapped = np.full(n_ctrl, 29.0, dtype=np.float32)
    or_faces = np.minimum(area_raw[:, 16:31], area_raw[:, 17:32])
    min_a = np.min(or_faces, axis=1)
    idx_min = 16.0 + np.argmin(or_faces, axis=1).astype(np.float32)
    idx_down = np.minimum(idx_min + 1.0, 29.0)
    blend = np.clip((0.35 - min_a) / 0.25, 0.0, 1.0).astype(np.float32)
    constr_center = blend * idx_down + (1.0 - blend) * 29.0
    jet_center = np.where(valid, mapped, constr_center).astype(np.float32)

    m750 = np.concatenate((
        area_raw,
        open_g,
        np.stack((av, psub, f0, voicing, oq, skew, abd, sharp, jet_center), axis=1),
    ), axis=1).astype(np.float32)
    assert m750.shape == (n_ctrl, BASE_PHYS_DIM)
    return m750, base_body


def _finalize_clamps(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    out[:, :32] = np.maximum(out[:, :32], 0.04)
    g = np.clip(out[:, 32:63], 0.0, 1.0)
    g[g < 0.01] = 0.0
    out[:, 32:63] = g
    out[:, 63] = np.maximum(out[:, 63], 0.0)
    out[:, 64] = np.maximum(out[:, 64], 0.0)
    out[:, 65] = np.clip(out[:, 65], 55.0, 420.0)
    out[:, 66] = np.clip(out[:, 66], 0.0, 1.0)
    out[:, 67] = np.clip(out[:, 67], 0.24, 0.86)
    out[:, 68] = np.clip(out[:, 68], 0.45, 0.80)
    out[:, 69] = np.clip(out[:, 69], 0.0, 1.0)
    out[:, 70] = np.clip(out[:, 70], 0.24, 0.96)
    out[:, 71] = np.clip(out[:, 71], 16.0, 30.0)
    return out


def _process_worker(task: tuple[list[str], str, str, dict, int]) -> dict:
    shard_names, cache_dir_s, bin_path_s, row_by_shard, jobs_per_worker = task
    cache_dir = Path(cache_dir_s)
    out_dir = cache_dir / "base_phys"
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = Path(bin_path_s)

    n_clips = 0
    n_done = 0
    n_skip = 0
    t0 = time.monotonic()
    daemon = ChimeraDaemon(bin_path=bin_path.resolve(), jobs=jobs_per_worker, no_cavity=True)
    try:
        for shard_name in shard_names:
            dest = out_dir / shard_name
            rows = sorted(row_by_shard[shard_name], key=lambda r: r["local"])
            sh = torch.load(cache_dir / shard_name, mmap=True, map_location="cpu", weights_only=True)
            if dest.is_file():
                try:
                    prev = torch.load(dest, map_location="cpu", weights_only=True)
                    if (prev.get("ids") == sh["ids"]
                            and prev["base_phys"].shape == (sh["plan"].shape[0], BASE_PHYS_DIM)
                            and prev["ord_base_phys"].shape == (sh["ordinary"].shape[0], BASE_PHYS_DIM)
                            and torch.isfinite(prev["base_phys"]).all()
                            and torch.isfinite(prev["ord_base_phys"]).all()):
                        n_skip += 1
                        n_clips += len(rows)
                        continue
                except Exception:
                    pass

            with tempfile.TemporaryDirectory(prefix="ut_bphys_") as td_s:
                td = Path(td_s)
                plan_items = [{"id": r["id"], "text": r["text"], "body": r["body"]} for r in rows]
                daemon.ensure_plans(plan_items)
                jobs = [{"plan_id": r["id"], "stem": r["id"]} for r in rows]
                resp = daemon._call({
                    "cmd": "trace_physics",
                    "out_dir": str(td),
                    "jobs": jobs,
                    "disable_cavity": True,
                    "float": True,
                })
                if not resp.get("ok"):
                    raise RuntimeError(f"trace_physics failed on {shard_name}: {resp}")

                bp_chunks = []
                obp_chunks = []
                bodies = []
                for idx, r in enumerate(rows):
                    uid = r["id"]
                    assert sh["ids"][r["local"]] == uid, f"id mismatch in {shard_name}"
                    assert r["local"] == idx, f"local ordering mismatch in {shard_name}"
                    tmeta = json.loads((td / f"{uid}_trace.json").read_text())
                    n_ctrl = int(tmeta["n_ctrl"])
                    row_w = int(tmeta["row_width"])
                    ctrl_hz = float(tmeta["ctrl_hz"])
                    ctrl = np.fromfile(td / f"{uid}_ctrl.f32", dtype=np.float32).reshape(n_ctrl, row_w)
                    if not np.isfinite(ctrl).all():
                        raise ValueError(f"non-finite ctrl in {shard_name}/{uid}")
                    m750, base_body = _pack_750(tmeta, ctrl)

                    tl = sh["timelines"][r["local"]]
                    src = np.asarray(tl["plan_seconds"], dtype=np.float64)
                    dst = np.asarray(tl["audio_samples"], dtype=np.float64)
                    knots = np.arange(0, int(r["samples"]), HOP_OUT, dtype=np.float64)
                    assert len(knots) == int(r["frames"]), f"frames mismatch {uid}"
                    j = np.clip(np.searchsorted(dst, knots, side="right") - 1, 0, len(src) - 2)
                    denom = np.maximum(dst[j + 1] - dst[j], 1.0)
                    alpha = np.clip((knots - dst[j]) / denom, 0.0, 1.0)
                    t_sec = src[j] + alpha * (src[j + 1] - src[j])
                    pos_al = np.clip(t_sec * ctrl_hz, 0.0, float(n_ctrl - 1))
                    bp = _finalize_clamps(_interp_rows(m750, pos_al))

                    f_ord = int(r["ordinary_frames"])
                    pos_ord = np.clip(np.arange(f_ord, dtype=np.float64) * 0.01 * ctrl_hz, 0.0, float(n_ctrl - 1))
                    obp = _finalize_clamps(_interp_rows(m750, pos_ord))

                    if not np.isfinite(bp).all() or not np.isfinite(obp).all():
                        raise ValueError(f"non-finite warped base_phys in {shard_name}/{uid}")
                    bp_chunks.append(bp)
                    obp_chunks.append(obp)
                    bodies.append(base_body)

                base_phys_t = torch.from_numpy(np.concatenate(bp_chunks, axis=0))
                ord_base_phys_t = torch.from_numpy(np.concatenate(obp_chunks, axis=0))
                base_body_t = torch.from_numpy(np.stack(bodies, axis=0))
                assert base_phys_t.shape == (sh["plan"].shape[0], BASE_PHYS_DIM), (
                    f"{shard_name}: {base_phys_t.shape} vs {sh['plan'].shape[0]}"
                )
                assert ord_base_phys_t.shape == (sh["ordinary"].shape[0], BASE_PHYS_DIM), (
                    f"{shard_name}: {ord_base_phys_t.shape} vs {sh['ordinary'].shape[0]}"
                )

                tmp = dest.with_suffix(".pt.tmp")
                torch.save(
                    dict(
                        ids=list(sh["ids"]),
                        base_phys=base_phys_t,
                        ord_base_phys=ord_base_phys_t,
                        base_body=base_body_t,
                    ),
                    tmp,
                )
                os.replace(tmp, dest)
                n_done += 1
                n_clips += len(rows)
                print(f"  [worker {os.getpid()}] saved {shard_name} ({len(rows)} clips, {base_phys_t.shape[0]} al frames)", flush=True)
    finally:
        daemon.close()
    return dict(done=n_done, skipped=n_skip, clips=n_clips, elapsed_s=time.monotonic() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/ut-phys/cache_v2"))
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v8_trace"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--jobs-per-worker", type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    meta = torch.load(args.cache_dir / "meta.pt", weights_only=True, map_location="cpu")
    row_by_shard: dict[str, list[dict]] = {}
    for split in ("train", "val"):
        for r in meta["index"][split]:
            row_by_shard.setdefault(r["shard"], []).append(r)

    shard_names = sorted(row_by_shard.keys())
    print(f"[sidecar] Building base_phys for {len(shard_names)} shards ({sum(len(v) for v in row_by_shard.values())} clips) with {args.workers}x{args.jobs_per_worker} workers...", flush=True)

    buckets = [shard_names[i::args.workers] for i in range(args.workers)]
    tasks = [
        (b, str(args.cache_dir), str(args.bin), {k: row_by_shard[k] for k in b}, args.jobs_per_worker)
        for b in buckets if b
    ]
    if len(tasks) == 1:
        res = [_process_worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            res = list(pool.map(_process_worker, tasks))

    # Final integrity receipt
    out_dir = args.cache_dir / "base_phys"
    total_bytes = 0
    total_train = 0
    total_val = 0
    for sn in shard_names:
        p = out_dir / sn
        assert p.is_file(), f"missing sidecar {p}"
        total_bytes += p.stat().st_size
        n = len(row_by_shard[sn])
        if sn.startswith("train_"):
            total_train += n
        else:
            total_val += n

    receipt = dict(
        shards=len(shard_names),
        train_clips=total_train,
        val_clips=total_val,
        done=sum(x["done"] for x in res),
        skipped=sum(x["skipped"] for x in res),
        total_mb=round(total_bytes / (1024 * 1024), 2),
        elapsed_s=round(time.monotonic() - t0, 2),
        nonfinite=0,
    )
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
