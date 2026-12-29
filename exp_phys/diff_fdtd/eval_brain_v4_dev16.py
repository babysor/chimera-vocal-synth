#!/usr/bin/env python3
"""Evaluate Stage 4 on no-cavity dev16 using the 100 Hz Route A zipper traces."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
for path in (EXP_PHYS, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from diff_motor_brain_v4 import CONFIG, TARGET, TRACT_KEYS, make_noise_v4
from eval_brain_v3_dev16 import _plans, _score
from physical_speaker_encoder import text_key
from step0_parity_gate_v4 import BASE_F0, ROOT, _mapping
from train_diff_brain_v4 import Planner, TRACE_DIR, _Clips, _pad_ref_mels, load_planner
from waveguide_v4_cuda import (BODY_NAMES, GLOT_V6_NAMES, PROP_NAMES, DiffMultiOrganTractV4,
                               radiate_and_propagate_48k)

BIN = ROOT / "v4_r7_staging" / "chimera_v8_trace_v2"


def _enroll(planner, meta, items, cache_dir, use_trace_body, device):
    """Select K=3 voiced clips from one unseen validation speaker of each sex."""
    train = {row["speaker"] for row in meta["index"]["train"]}
    panel = {text_key(it["text"]) for it in items}
    dataset = _Clips(cache_dir, meta, "val")
    candidates = {sex: {} for sex in BASE_F0}
    for j, row in enumerate(dataset.rows):
        if row["voiced_support"] and row["speaker"] not in train and text_key(row["text"]) not in panel:
            candidates[row["body"]].setdefault(row["speaker"], []).append(j)

    selected = {}
    for sex, groups in candidates.items():
        speaker = next((spk for spk in sorted(groups) if len(groups[spk]) >= 3), None)
        if speaker is None:
            raise ValueError(f"missing three voiced, disjoint validation references for {sex}")
        selected[sex] = groups[speaker][:3]

    mel, mask = _pad_ref_mels([[dataset.ref_mel(j) for j in refs] for refs in selected.values()])
    stats = torch.stack([dataset.stats[refs] for refs in selected.values()])
    is_fem = torch.tensor([sex == "female" for sex in selected], dtype=torch.bool, device=device)
    encoded = planner.encoder(mel.to(device), mask.to(device), stats.to(device), is_female=is_fem)
    voices, speakers = {}, {}
    for i, (sex, refs) in enumerate(selected.items()):
        body, prop, glot, f0, scale, level, z = (v[i:i + 1] for v in encoded[:7])
        if use_trace_body:
            body, prop, glot, level = (v[None] for v in planner.encoder.profile_anchors(sex))
            scale = None
        voices[sex] = body, prop, glot, f0, scale, level, z
        anatomy = dict(zip(BODY_NAMES, body[0].tolist()))
        speakers[sex] = dict(
            speaker=dataset.rows[refs[0]]["speaker"], ref_ids=[dataset.rows[j]["id"] for j in refs],
            **{k: anatomy[k] for k in ("L_cm", "phi", "k", "fossa_len", "teeth_scale")},
            Fref=float(f0[0]), l_scale=1. if scale is None else float(scale[0]),
            spoken_level=float(level[0]), z_norm=float(z.norm()),
            prop=dict(zip(PROP_NAMES, prop[0].tolist())), glot=dict(zip(GLOT_V6_NAMES, glot[0].tolist())))
    return voices, speakers


@torch.inference_mode()
def _render(args, planner, meta, items, cfg, plans, device):
    from build_base_phys_sidecar_v4 import ordinary_controls_v4, read_trace_v4

    tract = DiffMultiOrganTractV4(fs=96000, frame_hz=100).to(device)
    voices, speakers = _enroll(planner, meta, items, args.cache_dir, args.use_trace_body, device)
    pending = {}
    for it in items:
        uid, sex = it["id"], it["body"]
        trace, ctrl, samples, plan_art = read_trace_v4(args.trace_dir, uid, sex, cfg)
        plan = plans[uid]
        frames = (samples + 479) // 480
        if (plan["base_f0"] != BASE_F0[sex] or plan["is_female"] != (sex == "female")
                or plan["dt"] != .01 or plan["features"].shape != (frames, 31)):
            raise ValueError(f"{uid} unexpected plan for {sex}, {samples} samples and {frames} frames")
        base = ordinary_controls_v4(trace, ctrl, samples, cfg, sex, plan_art, frames=frames)
        body, prop, glot, f0, scale, level, z = voices[sex]
        # Use one stream per single-block tract, preserving each native last knot.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            bp = torch.from_numpy(base)[None].to(device, non_blocking=True)
            x = torch.from_numpy(plan["features"])[None].to(device, non_blocking=True)
            u = planner.brain(x, bp, z)
            noise = make_noise_v4([uid], [samples], args.seed, device)
            is_fem_row = torch.tensor([sex == "female"], dtype=torch.bool, device=device)
            controls = planner.brain.physical_controls(
                u, bp, body, prop, glot, samples, noise, f0_target=f0, l_scale=scale,
                retarget_f0=not args.no_retarget_f0, is_female=is_fem_row)
            q = tract(*(controls[key] for key in TRACT_KEYS))
            pcm = radiate_and_propagate_48k(q, controls["prop"]) * level[:, None]
            pending[uid] = stream, pcm[0], torch.isfinite(q).all(), u.abs().mean()

    raw, norms = {}, []
    for uid, (stream, pcm, finite, norm) in pending.items():
        stream.synchronize()
        y = pcm.cpu().numpy()
        if not bool(finite) or not np.isfinite(y).all() or not np.any(y):
            raise FloatingPointError(f"{uid} invalid v4 render")
        raw[uid] = y
        norms.append(float(norm))
    return raw, speakers, float(np.mean(norms))


def _target_rms(args, items):
    if args.target_rms is not None:
        return args.target_rms
    if not (args.step0 and args.use_trace_body and args.no_retarget_f0):
        return .04446
    # The parity gate derives its common gain target from the paired Rust rung.
    # read_trace_v4 returns only controls and duration, so load audio for this case.
    rms = []
    for it in items:
        y, sr = sf.read(args.trace_dir / f"{it['id']}_rust.wav", dtype="float32")
        if sr != 48000:
            raise ValueError(f"unexpected Rust sample rate for {it['id']}")
        rms.append(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    target = float(np.median(rms))
    if not math.isfinite(target) or target <= 0:
        raise ValueError("invalid Rust panel median RMS")
    return target


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--step0", action="store_true")
    mode.add_argument("--ckpt", type=Path)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--panel", type=Path, default=EXP_PHYS / "panel.json")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    ap.add_argument("--no-cavity", action="store_true", default=True, help="always enabled")
    ap.add_argument("--use-trace-body", action="store_true",
                    help="use static Route A anatomy, propagation, folds and spoken level")
    ap.add_argument("--no-retarget-f0", action="store_true")
    ap.add_argument("--target-rms", type=float,
                    help="panel median RMS (default .04446, paired Rust median in step-0 parity mode)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.seed < 0 or (args.target_rms is not None and
                         (not math.isfinite(args.target_rms) or args.target_rms <= 0)):
        ap.error("expected positive finite target RMS and nonnegative seed")
    return args


def main():
    args = parse_args()
    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("v4 dev16 rendering requires CUDA PyTorch")
    if args.out.exists():
        raise FileExistsError(f"select a fresh --out, {args.out} exists")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    cfg = json.loads(args.config.read_text())
    items = json.loads(args.panel.read_text())["dev16"]
    _mapping(cfg, items)  # 8M + 8F, unique IDs, no cavity, physically valid profiles
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=True)
    if meta["version"] != 3 or (meta["fs"], meta["hop"]) != (48000, 480):
        raise ValueError("expected a cache_v3 enrollment index")
    planner = Planner(meta, cfg)
    gain, step = load_planner(planner, args.ckpt) if args.ckpt else (None, 0)
    planner.to(device).eval()
    plans = _plans(args, items, cfg)
    raw, speakers, mean_abs_u = _render(args, planner, meta, items, cfg, plans, device)
    target_rms = _target_rms(args, items)
    # Reuse v3's Scorer, Whisper word counts, true flutter and band summaries.
    scores = _score(items, raw, target_rms)
    report = dict(target=TARGET, mode="step0" if args.step0 else "ckpt",
                  ckpt=str(args.ckpt) if args.ckpt else None, ckpt_step=step, ckpt_gain=gain,
                  trace_dir=str(args.trace_dir), disable_cavity=True, av_scaled=True, v4_r72_schema=True,
                  sidecar="base_phys_v4_r72",
                  cache_dir=str(args.cache_dir), panel=str(args.panel), config=str(args.config),
                  use_trace_body=args.use_trace_body, retarget_f0=not args.no_retarget_f0,
                  seed=args.seed, target_rms=target_rms, speakers=speakers, mean_abs_u=mean_abs_u,
                  **scores, elapsed_s=round(time.monotonic() - start, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x") as dest:
        dest.write(data + "\n")
    ov, ma, fe = report["overall"], report["male"], report["female"]
    tfl = "n/a" if ov["true_flutter"] is None else f"{ov['true_flutter']:.4f}"
    print(f"[eval_v4] {report['mode']} step={step} mean|u|={mean_abs_u:.5f} "
          f"UV2={ov['utmosv2']:.3f} (M={ma['utmosv2']:.3f} F={fe['utmosv2']:.3f}) "
          f"WER={ov['wer']:.1%} (M={ma['wer']:.1%} F={fe['wer']:.1%}) "
          f"tfl={tfl} pk={ov['peak_max']:.3f} ov1={ov['n_over_1']}")
    print(f"  <300={ov['E_lt300']:.4f} 300-1k={ov['E_300_1k']:.4f} "
          f"1-4k={ov['E_1_4k']:.4f} 4-12k={ov['E_4_12k']:.4f}")
    for cat, result in report["per_cat"].items():
        print(f"  per_cat {cat} UV2={result['utmosv2']:.3f} WER={result['wer']:.1%}")


if __name__ == "__main__":
    main()
