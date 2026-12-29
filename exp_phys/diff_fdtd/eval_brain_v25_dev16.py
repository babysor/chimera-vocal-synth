#!/usr/bin/env python3
"""Evaluate residual DiffMotorBrainV25 + PhysicalSpeakerEncoder on dev16 (8M+8F, --no-cavity)."""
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
if str(EXP_PHYS) not in sys.path:
    sys.path.insert(0, str(EXP_PHYS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_base_phys_sidecar import _finalize_clamps, _interp_rows, _pack_750  # noqa: E402
from diff_motor_brain_v2 import band_noise_v25  # noqa: E402
from eval_harness import ChimeraDaemon, Scorer  # noqa: E402
from p2_motor_model import compute_true_voiced_flutter, extract_plan_features_daemon  # noqa: E402
from train_diff_brain_v2 import Planner, TRACT_KEYS  # noqa: E402
from waveguide_v2_cuda import DiffMultiOrganTract, radiate_and_decimate_48k  # noqa: E402

FS_OUT = 48000
FS_INT = 96000


def _band_stats(w: np.ndarray) -> dict[str, float]:
    spec = np.abs(np.fft.rfft(w.astype(np.float64))) ** 2
    fr = np.fft.rfftfreq(len(w), 1.0 / FS_OUT)
    tot = max(float(spec.sum()), 1e-20)

    def bw(lo: float, hi: float) -> float:
        return float(spec[(fr >= lo) & (fr < hi)].sum() / tot)

    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    pk = float(np.max(np.abs(w))) if len(w) else 0.0
    return dict(
        rms=rms, peak=pk, crest=pk / max(rms, 1e-12),
        n_over_1=int(np.sum(np.abs(w) > 1.0)),
        E_lt300=bw(0, 300), E_300_1k=bw(300, 1000),
        E_1_4k=bw(1000, 4000), E_4_12k=bw(4000, 12000),
    )


def _pick_val_refs(meta: dict) -> dict[str, torch.Tensor]:
    """Pick 3 voiced clips of one unseen male and one unseen female val speaker."""
    val_rows = meta["index"]["val"]
    stats = meta["reference_stats"]["val"]
    out = {}
    for sex in ("male", "female"):
        by_spk: dict[str, list[int]] = {}
        for idx, r in enumerate(val_rows):
            if r["body"] == sex and r.get("voiced_support", True):
                by_spk.setdefault(r["speaker"], []).append(idx)
        for spk in sorted(by_spk.keys()):
            if len(by_spk[spk]) >= 3:
                chosen = by_spk[spk][:3]
                out[sex] = dict(
                    speaker=spk,
                    ids=[val_rows[i]["id"] for i in chosen],
                    stats=stats[chosen],
                )
                break
        if sex not in out:
            raise RuntimeError(f"no val speaker with >=3 voiced clips for {sex}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/ut-phys/cache_v2"))
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v8_trace"))
    ap.add_argument("--panel", type=Path, default=EXP_PHYS / "panel.json")
    ap.add_argument("--trace-dir", type=Path, default=Path("/workspace/ut-phys/runs/step0_parity/traces"))
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--step0", action="store_true")
    ap.add_argument("--no-retarget-f0", action="store_true")
    ap.add_argument("--target-rms", type=float, default=0.04446)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not args.step0 and args.ckpt is None:
        ap.error("provide either --step0 or --ckpt <path>")

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    meta = torch.load(args.cache_dir / "meta.pt", weights_only=True, map_location="cpu")
    planner = Planner(meta, residual=True).to(device).eval()
    ckpt_gain = None
    ckpt_step = 0
    if args.ckpt is not None:
        st = torch.load(args.ckpt, weights_only=True, map_location="cpu")
        planner.load_state_dict(st["planner"])
        ckpt_gain = float(st.get("gain", 0.0)) or None
        ckpt_step = int(st.get("step", 0))
    tract = DiffMultiOrganTract(fs=FS_INT, frame_hz=100).to(device)

    dev16 = json.loads(args.panel.read_text())["dev16"]
    assert len(dev16) == 16
    val_refs = _pick_val_refs(meta)

    # Extract unwarped 100 Hz plan features [F, 31] from daemon (no-cavity).
    class NoCavityDaemon(ChimeraDaemon):
        def _call(self, payload):
            if payload["cmd"] == "plan_features":
                payload = dict(payload, disable_cavity=True)
            return super()._call(payload)

    daemon = NoCavityDaemon(bin_path=args.bin.resolve(), jobs=8, no_cavity=True)
    try:
        plans = extract_plan_features_daemon(daemon, dev16, {})
    finally:
        daemon.close()

    # Print predicted speaker anatomy for M & F
    spk_summary = {}
    with torch.inference_mode():
        for sex in ("male", "female"):
            ref_t = val_refs[sex]["stats"][None].to(device)
            body_t, z_t, _ = planner.encoder.encode_stats(ref_t)
            bv = body_t[0].cpu().numpy()
            spk_summary[sex] = dict(
                speaker=val_refs[sex]["speaker"],
                ref_ids=val_refs[sex]["ids"],
                L_cm=float(bv[0]), phi=float(bv[1]), R=float(bv[2]),
                M=float(bv[3]), rR=float(bv[5]), rL=float(bv[6]),
                fossa_hz=float(bv[7]), Fref=float(bv[10]),
                oq0=float(bv[11]), skew0=float(bv[12]), a0=float(bv[13]),
                leak=float(bv[14]), P0=float(bv[15]),
                z_norm=float(z_t.norm()),
            )
    print(f"[eval_v25] step={ckpt_step} speaker anatomy:")
    for sex, d in spk_summary.items():
        print(f"  {sex:6s} ({d['speaker']}): L={d['L_cm']:.2f}cm phi={d['phi']:.3f} R={d['R']:.0f} rL={d['rL']:.3f} fossa={d['fossa_hz']:.0f}Hz Fref={d['Fref']:.1f}Hz a0={d['a0']:.3f} |z|={d['z_norm']:.3f}")

    raw_pcms = {}
    raw_rms = []
    u_norms = []
    with torch.inference_mode():
        for it in dev16:
            iid = it["id"]
            sex = it["body"]
            tmeta = json.loads((args.trace_dir / f"{iid}_trace.json").read_text())
            ctrl = np.fromfile(args.trace_dir / f"{iid}_ctrl.f32", dtype=np.float32).reshape(
                int(tmeta["n_ctrl"]), int(tmeta["row_width"])
            )
            m750, _ = _pack_750(tmeta, ctrl)
            p_obj = plans[iid]
            plan_np = p_obj["features"] if isinstance(p_obj, dict) else p_obj
            f_len = plan_np.shape[0]
            pos = np.clip(np.arange(f_len, dtype=np.float64) * 0.01 * float(tmeta["ctrl_hz"]),
                          0.0, float(tmeta["n_ctrl"] - 1))
            bp_np = _finalize_clamps(_interp_rows(m750, pos))
            samples = int(tmeta["n_samples_out"])
            if (samples + 480 - 1) // 480 != f_len:
                samples = min(samples, f_len * 480)
                if (samples + 480 - 1) // 480 != f_len:
                    samples = f_len * 480

            plan_t = torch.from_numpy(plan_np)[None].to(device)
            bp_t = torch.from_numpy(bp_np)[None].to(device)
            ref_t = val_refs[sex]["stats"][None].to(device)
            lens_t = torch.tensor([samples], device=device)
            fr_t = torch.tensor([f_len], device=device)
            noise_t = band_noise_v25([iid], [samples], args.seed, device)

            body_t, z_t, _ = planner.encoder.encode_stats(ref_t)
            u_t = planner.brain(plan_t, bp_t, z_t, fr_t)
            u_norms.append(float(u_t.abs().mean()))
            controls = planner.brain.physical_controls(
                u_t, bp_t, body_t, samples, noise_t,
                frame_lengths=fr_t, retarget_f0=not args.no_retarget_f0,
            )
            q = tract(*(controls[k] for k in TRACT_KEYS))
            if not torch.isfinite(q).all():
                raise FloatingPointError(f"non-finite Q on {iid}")
            last = q.gather(1, (2 * lens_t - 1)[:, None])
            valid = torch.arange(q.size(1), device=device) < (2 * lens_t)[:, None]
            pcm = radiate_and_decimate_48k(torch.where(valid, q, last), fs=FS_INT)
            pcm_np = pcm[0, :samples].cpu().numpy()
            raw_pcms[iid] = pcm_np
            raw_rms.append(float(np.sqrt(np.mean(pcm_np.astype(np.float64) ** 2))))

    gain = args.target_rms / max(float(np.median(raw_rms)), 1e-12)
    with tempfile.TemporaryDirectory(prefix="ut_eval_v25_") as td_s:
        td = Path(td_s)
        stats_map = {}
        for it in dev16:
            iid = it["id"]
            scaled = (raw_pcms[iid] * gain).astype(np.float32)
            sf.write(str(td / f"{iid}.wav"), scaled, FS_OUT, subtype="FLOAT")
            stats_map[iid] = _band_stats(scaled)

        scorer = Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
        mos_map = scorer.score_utmos_dir(td, dev16)
        clips = []
        for it in dev16:
            iid = it["id"]
            wp = td / f"{iid}.wav"
            wh = scorer.score_whisper(wp, it["text"])
            fl = compute_true_voiced_flutter(wp)
            clips.append(dict(
                id=iid, body=it["body"], cat=it["cat"], text=it["text"],
                utmosv2=float(mos_map[iid]),
                wer=float(wh["wer"]),
                hyp=wh["hyp"],
                errors=int(wh.get("errs", round(wh["wer"] * wh["n_words"]))),
                ref_words=int(wh["n_words"]),
                true_flutter=float(fl) if math.isfinite(fl) else None,
                band=stats_map[iid],
            ))

    def agg(sub):
        te = sum(c["errors"] for c in sub)
        tw = max(sum(c["ref_words"] for c in sub), 1)
        fls = [c["true_flutter"] for c in sub if c["true_flutter"] is not None]
        return dict(
            n=len(sub),
            utmosv2=float(np.mean([c["utmosv2"] for c in sub])),
            wer=float(te / tw),
            true_flutter=float(np.mean(fls)) if fls else None,
            E_lt300=float(np.mean([c["band"]["E_lt300"] for c in sub])),
            E_300_1k=float(np.mean([c["band"]["E_300_1k"] for c in sub])),
            E_1_4k=float(np.mean([c["band"]["E_1_4k"] for c in sub])),
            E_4_12k=float(np.mean([c["band"]["E_4_12k"] for c in sub])),
            peak_max=float(np.max([c["band"]["peak"] for c in sub])),
            crest=float(np.mean([c["band"]["crest"] for c in sub])),
            n_over_1=int(sum(c["band"]["n_over_1"] for c in sub)),
        )

    per_cat = {}
    for cat in sorted({c["cat"] for c in clips}):
        sub = [c for c in clips if c["cat"] == cat]
        per_cat[cat] = dict(
            utmosv2=float(np.mean([c["utmosv2"] for c in sub])),
            wer=float(sum(c["errors"] for c in sub) / max(sum(c["ref_words"] for c in sub), 1)),
        )

    report = dict(
        mode="step0" if args.step0 else "ckpt",
        ckpt=str(args.ckpt) if args.ckpt else None,
        ckpt_step=ckpt_step,
        ckpt_gain=ckpt_gain,
        eval_global_gain=gain,
        retarget_f0=not args.no_retarget_f0,
        mean_abs_u=float(np.mean(u_norms)),
        speakers=spk_summary,
        overall=agg(clips),
        male=agg([c for c in clips if c["body"] == "male"]),
        female=agg([c for c in clips if c["body"] == "female"]),
        per_cat=per_cat,
        clips=clips,
        elapsed_s=round(time.monotonic() - t0, 2),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    ov, ma, fe = report["overall"], report["male"], report["female"]
    print(
        f"\n[eval_v25] {report['mode']} step={ckpt_step} | mean|u|={report['mean_abs_u']:.4f} "
        f"| UV2={ov['utmosv2']:.3f} (M={ma['utmosv2']:.3f} F={fe['utmosv2']:.3f}) "
        f"| WER={ov['wer']*100:.1f}% (M={ma['wer']*100:.1f}% F={fe['wer']*100:.1f}%) "
        f"| tfl={ov['true_flutter']:.3f} | pk={ov['peak_max']:.2f} ov1={ov['n_over_1']}"
    )
    print(
        f"  bands: <300={ov['E_lt300']:.3f} 300-1k={ov['E_300_1k']:.3f} "
        f"1-4k={ov['E_1_4k']:.3f} 4-12k={ov['E_4_12k']:.3f}"
    )


if __name__ == "__main__":
    main()
