#!/usr/bin/env python3
"""Score the 82-node v3 residual planner on the no-cavity Route A dev16 panel."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
for path in (EXP_PHYS, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_base_phys_sidecar_v3 import BIN, CONFIG, TARGET, ordinary_controls, read_trace
from diff_motor_brain_v3 import TRACT_KEYS, band_noise_v3
from eval_brain_v25_dev16 import _band_stats, _pick_val_refs
from eval_harness import ChimeraDaemon, Scorer
from p2_motor_model import compute_true_voiced_flutter_stats, extract_plan_features_daemon
from physical_speaker_encoder import text_key
from step0_parity_gate_v3 import BASE_F0, ROOT, _mapping
from train_diff_brain_v3 import Planner, TRACE_DIR, load_planner
from waveguide_v3_cuda import (BODY_NAMES, PROP_NAMES, DiffMultiOrganTractV3,
                               body_from_route_a_config, propagation_from_route_a_config,
                               radiate_and_propagate_48k)

FS_OUT = 48000
BANDS = ("E_lt300", "E_300_1k", "E_1_4k", "E_4_12k")


def _plans(args, items, cfg):
    # Only request features for the planner. Never regenerate the P2 traces.
    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=8, no_cavity=True)
    try:
        return extract_plan_features_daemon(daemon, items, cfg)
    finally:
        daemon.close()


def _enroll(planner, meta, items, cfg, use_trace_body, device):
    refs = _pick_val_refs(meta)
    train_speakers = {row["speaker"] for row in meta["index"]["train"]}
    val_texts = {row["id"]: text_key(row["text"]) for row in meta["index"]["val"]}
    panel = {text_key(it["text"]) for it in items}
    voices, speakers = {}, {}
    for sex, ref in refs.items():
        if ref["speaker"] in train_speakers or any(val_texts[uid] in panel for uid in ref["ids"]):
            raise ValueError(f"enrollment overlaps training speakers or dev16 for {sex}")
        body, prop, glot, z, _ = planner.encoder(ref["stats"][None].to(device))
        if use_trace_body:
            # Same static profile as the parity gate. Per-utterance measured
            # L and phi are inserted during rendering. Keep the learned source.
            body = body.new_tensor(body_from_route_a_config(cfg, sex))[None]
            values = propagation_from_route_a_config(cfg, sex)
            prop = prop.new_tensor([values[k] for k in PROP_NAMES])[None]
        voices[sex] = body, prop, glot, z
        anatomy = dict(zip(BODY_NAMES, body[0].tolist()))
        propagation = dict(zip(PROP_NAMES, prop[0].tolist()))
        fref, a0, leak = glot[0].tolist()
        speakers[sex] = dict(speaker=ref["speaker"], ref_ids=ref["ids"],
                             **{k: anatomy[k] for k in ("L_cm", "phi", "k", "fossa_len", "teeth_scale")},
                             Fref=fref, a0=a0, leak=leak, prop=propagation, z_norm=float(z.norm()))
    return voices, speakers


@torch.inference_mode()
def _render(args, planner, meta, items, cfg, plans, device):
    tract = DiffMultiOrganTractV3(fs=96000, frame_hz=100).to(device)
    voices, speakers = _enroll(planner, meta, items, cfg, args.use_trace_body, device)
    pending, measured = {}, {}
    for it in items:
        uid, sex = it["id"], it["body"]
        # read_trace applies nasalCoupling once and bounds abduction in cm².
        packed, geometry, samples = read_trace(args.trace_dir, uid, sex, cfg)
        plan = plans[uid]
        frames = (samples + 479) // 480
        if (plan["base_f0"] != BASE_F0[sex] or plan["is_female"] != (sex == "female")
                or plan["features"].shape != (frames, 31)):
            raise ValueError(f"{uid} plan {plan['features'].shape} incompatible with "
                             f"{samples} traced samples ({frames} frames) or voice")
        base = ordinary_controls(packed, frames)
        body, prop, glot, z = voices[sex]
        if args.use_trace_body:
            measured[uid] = geometry.tolist()
            body = body.clone()
            body[0, :2] = torch.from_numpy(geometry).to(device)
        # Preserve each native last knot and sample count. A separate stream
        # per tract lets the single-block CUDA kernels run concurrently.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            bp = torch.from_numpy(base)[None].to(device, non_blocking=True)
            x = torch.from_numpy(plan["features"])[None].to(device, non_blocking=True)
            u = planner.brain(x, bp, z)
            noise = band_noise_v3([uid], [samples], args.seed, device)
            controls = planner.brain.physical_controls(
                u, bp, body, prop, glot, samples, noise, retarget_f0=not args.no_retarget_f0)
            q = tract(*(controls[key] for key in TRACT_KEYS))
            pcm = radiate_and_propagate_48k(q, controls["prop"])
            pending[uid] = (stream, pcm[0], torch.isfinite(q).all(), u.abs().mean(), body)

    raw, norms = {}, []
    for uid, (stream, pcm, finite, norm, _) in pending.items():
        stream.synchronize()
        y = pcm.cpu().numpy()
        if not bool(finite) or not np.isfinite(y).all() or not np.any(y):
            raise FloatingPointError(f"{uid} invalid v3 render")
        raw[uid] = y
        norms.append(float(norm))
    for sex, info in speakers.items():
        if args.use_trace_body:
            lengths = {it["id"]: measured[it["id"]] for it in items if it["body"] == sex}
            info["trace_L_cm_phi"] = lengths
            info["L_cm"], info["phi"] = next(iter(lengths.values()))
        p = info["prop"]
        print(f"{sex} ({info['speaker']}) L_cm={info['L_cm']:.4f} phi={info['phi']:.4f} "
              f"k={info['k']:.4f} fossa_len={info['fossa_len']:.4f} teeth_scale={info['teeth_scale']:.4f} "
              f"Fref={info['Fref']:.2f} a0={info['a0']:.4f} chest_tilt={p['chest_tilt']:.4f} "
              f"mid_db={p['mid_db']:.4f} directivity_db={p['directivity_db']:.4f} "
              f"|z|={info['z_norm']:.4f}", flush=True)
    return raw, speakers, float(np.mean(norms))


def _aggregate(clips):
    errors = sum(c["errors"] for c in clips)
    words = sum(c["ref_words"] for c in clips)
    fl = [c["true_flutter"] for c in clips if c["true_flutter"] is not None]
    return dict(n=len(clips), errors=errors, ref_words=words, wer=errors / max(1, words),
                utmosv2=float(np.mean([c["utmosv2"] for c in clips])),
                true_flutter=float(np.mean(fl)) if fl else None,
                peak_max=max(c["band"]["peak"] for c in clips),
                n_over_1=sum(c["band"]["n_over_1"] for c in clips),
                **{k: float(np.mean([c["band"][k] for c in clips])) for k in (*BANDS, "crest")})


def _score(items, raw, target_rms):
    # Match the v2.5 dev16 convention, one global median-RMS gain per panel.
    rms = [np.sqrt(np.mean(y.astype(np.float64) ** 2)) for y in raw.values()]
    gain = target_rms / float(np.median(rms))
    with tempfile.TemporaryDirectory(prefix="ut_eval_v3_") as td:
        dest = Path(td)
        bands, flutter = {}, {}
        for uid, pcm in raw.items():
            y = (pcm * gain).astype(np.float32)
            sf.write(str(dest / f"{uid}.wav"), y, FS_OUT, subtype="FLOAT")
            bands[uid] = _band_stats(y)
            flutter[uid] = compute_true_voiced_flutter_stats(y, FS_OUT)["ratio"]
        scorer = Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
        mos = scorer.score_utmos_dir(dest, items)
        clips = []
        for it in items:
            uid = it["id"]
            wh = scorer.score_whisper(dest / f"{uid}.wav", it["text"])
            clips.append(dict(id=uid, body=it["body"], cat=it["cat"], text=it["text"],
                              utmosv2=float(mos[uid]), hyp=wh["hyp"], wer=float(wh["wer"]),
                              errors=int(wh["errs"]), ref_words=int(wh["n_words"]),
                              true_flutter=flutter[uid] if math.isfinite(flutter[uid]) else None,
                              band=bands[uid]))
    return dict(eval_global_gain=gain, clips=clips, overall=_aggregate(clips),
                male=_aggregate([c for c in clips if c["body"] == "male"]),
                female=_aggregate([c for c in clips if c["body"] == "female"]),
                per_cat={cat: _aggregate([c for c in clips if c["cat"] == cat])
                         for cat in sorted({c["cat"] for c in clips})})

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--step0", action="store_true")
    mode.add_argument("--ckpt", type=Path)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v2")
    ap.add_argument("--bin", type=Path, default=BIN)
    ap.add_argument("--panel", type=Path, default=EXP_PHYS / "panel.json")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    ap.add_argument("--no-cavity", action="store_true", default=True, help="always enabled")
    ap.add_argument("--use-trace-body", action="store_true",
                    help="use measured length/phi and Route A anatomy and propagation")
    ap.add_argument("--no-retarget-f0", action="store_true")
    ap.add_argument("--target-rms", type=float, default=.04446)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not math.isfinite(args.target_rms) or args.target_rms <= 0 or args.seed < 0:
        ap.error("expected positive finite target RMS and nonnegative seed")
    return args


def main():
    args = parse_args()
    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("v3 dev16 rendering requires CUDA PyTorch")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    cfg = json.loads(args.config.read_text())
    items = json.loads(args.panel.read_text())["dev16"]
    _mapping(cfg, items)  # 8M + 8F, unique IDs, no cavity, physically valid profiles
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=True)
    planner = Planner(meta, cfg)
    gain, step = load_planner(planner, args.ckpt) if args.ckpt else (None, 0)
    planner.to(device).eval()
    plans = _plans(args, items, cfg)
    raw, speakers, mean_abs_u = _render(args, planner, meta, items, cfg, plans, device)
    report = dict(target=TARGET, mode="step0" if args.step0 else "ckpt",
                  ckpt=str(args.ckpt) if args.ckpt else None, ckpt_step=step, ckpt_gain=gain,
                  trace_dir=str(args.trace_dir), disable_cavity=True, av_scaled=True,
                  use_trace_body=args.use_trace_body, retarget_f0=not args.no_retarget_f0,
                  seed=args.seed, target_rms=args.target_rms, speakers=speakers, mean_abs_u=mean_abs_u,
                  **_score(items, raw, args.target_rms), elapsed_s=round(time.monotonic() - start, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ov, ma, fe = report["overall"], report["male"], report["female"]
    tfl = "n/a" if ov["true_flutter"] is None else f"{ov['true_flutter']:.4f}"
    print(f"[eval_v3] {report['mode']} step={step} mean|u|={mean_abs_u:.5f} "
          f"UV2={ov['utmosv2']:.3f} (M={ma['utmosv2']:.3f} F={fe['utmosv2']:.3f}) "
          f"WER={ov['wer']:.1%} (M={ma['wer']:.1%} F={fe['wer']:.1%}) "
          f"tfl={tfl} pk={ov['peak_max']:.3f} ov1={ov['n_over_1']}")
    print(f"  <300={ov['E_lt300']:.4f} 300-1k={ov['E_300_1k']:.4f} "
          f"1-4k={ov['E_1_4k']:.4f} 4-12k={ov['E_4_12k']:.4f}")
    for cat, result in report["per_cat"].items():
        print(f"  per_cat {cat} UV2={result['utmosv2']:.3f} WER={result['wer']:.1%}")


if __name__ == "__main__":
    main()
