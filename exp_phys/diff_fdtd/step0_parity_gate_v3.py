#!/usr/bin/env python3
"""Four-rung RouteA_v6_p4_P2v3 / physical CUDA comparison on dev16.

All render jobs use --no-cavity. P2 acts on the motor plan only. Rust Ag and
the two analytic zipper conditions use the same trace and lung-pressure drive.
The three CUDA rungs retain step0's single median-RMS gain per rung.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = Path("/workspace/ut-phys")
for path in (EXP, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import waveguide_v3_cuda as w

RUST = "rung0_v6p4_p2v3"
RUNGS = (("rung1a_v3_rustag", 750, True), ("rung2a_v3_zipper_750", 750, False),
         ("rung2b_v3_zipper_100", 100, False))
BASE_F0 = {"male": 84.5, "female": 168.0}
ZIPPER_A0 = {"male": 0.155, "female": 0.115}  # cm², not in the v6_p3 profiles


def _mapping(cfg, items):
    if cfg["name"] != "RouteA_v6_p3" or cfg.get("disable_cavity") is not True:
        raise ValueError("expected no-cavity Route A v6 p3 configuration")
    if (Counter(it["body"] for it in items) != {"male":8, "female":8}
            or len({it["id"] for it in items}) != 16):
        raise ValueError("dev16 requires 16 unique items, 8 male and 8 female")
    mapping = {}
    for sex, f0 in BASE_F0.items():
        body = w.body_from_route_a_config(cfg, sex)
        prop = w.propagation_from_route_a_config(cfg, sex)
        nasal = cfg["profile_"+sex]["nasalCoupling"]
        if (body.shape != (w.BODY_DIM,) or not np.isfinite(body).all() or (body<0).any()
                or not np.isfinite(list(prop.values())).all() or not nasal>0):
            raise ValueError("invalid profile mapping for "+sex)
        fixed = w._unpack(w._fixed(body[None]))
        if np.min(fixed["dx"]) <= w.C/w.FS or not np.all(fixed["area"]>0):
            raise ValueError("unstable or nonpositive rest geometry for "+sex)
        mapping[sex] = dict(base_f0=f0, a0=ZIPPER_A0[sex], body=dict(zip(w.BODY_NAMES,body.tolist())),
                            nasal_coupling=nasal, propagation=prop)
    return mapping


def _trace(args, items, cfg, trace_dir):
    import torch
    from eval_harness import ChimeraDaemon
    from p2_motor_model import (MAX_AMP, FEAT_DIM, MOTOR_DIM, P2MotorNetV3,
                                extract_plan_features_daemon, predict_motor_tracks)
    # Same p2_v3_phys_lp branch as load_p2_motor. Read once for both the
    # network and the sex-specific best alphas used in eval_held64_final.
    ck = torch.load(str(args.motor), map_location="cpu", weights_only=False)
    if ck["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected a p2_v3_phys_lp checkpoint")
    net = P2MotorNetV3(feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
                        motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
                        ch=int(ck.get("ch", 128)), sigma=float(ck.get("sigma", 4.5)))
    net.load_state_dict(ck["state_dict"])
    net = net.eval().to("cuda")
    alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
    del ck
    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    try:
        features = extract_plan_features_daemon(daemon, items, cfg)
        tracks = predict_motor_tracks(net, features, device="cuda", alpha=1., **alphas)
        jobs = []
        for it in items:
            iid, sex = it["id"], it["body"]
            base_f0 = BASE_F0[sex]
            if features[iid]["base_f0"] != base_f0:
                raise ValueError(f"{iid} wrong plan_features base_f0")
            tr = tracks[iid]
            if tr.shape != (features[iid]["n_frames"], MOTOR_DIM) or not np.isfinite(tr).all():
                raise ValueError(f"{iid} invalid 100 Hz P2 motor track")
            # render_with_motor_daemon serialisation. resolve_job reads
            # f0_hz, the plan_features response and trace metadata say base_f0.
            tr_c = np.clip(np.nan_to_num(tr, nan=0., posinf=0., neginf=0.),
                           -MAX_AMP/.6, MAX_AMP/.6)
            jobs.append(dict(plan_id=iid, stem=iid, profile=cfg["profile_"+sex],
                v2=cfg["v2_"+sex], f0_hz=base_f0,
                motor_track_100hz=np.round(tr_c.astype(np.float64), 4).tolist()))
        daemon._call(dict(cmd="trace_physics", out_dir=str(trace_dir.resolve()), jobs=jobs,
                          disable_cavity=True, float=True))
    finally:
        daemon.close()
    return alphas


def _read(trace_dir, it, step0):
    iid = it["id"]
    meta, ag, ctrl, wav = step0._load_trace(trace_dir, iid)
    if (meta["base_f0"] != BASE_F0[it["body"]] or meta["is_female"] != (it["body"]=="female")
            or meta["fs_internal"]!=96000 or meta["ctrl_hz"]!=750 or len(ag)!=2*len(wav)
            or not len(wav) or meta["n_ag_96k"]!=len(ag) or meta["n_samples_out"]!=len(wav)
            or meta["row_width"]!=meta["n_ph"]+meta["n_or"]+13
            or meta["n_ctrl"]!=(len(ag)+127)//128):
        raise ValueError(f"{iid} unexpected trace geometry, rate, F0 or duration: {meta}")
    if ag.min()<0 or not all(np.isfinite(x).all() for x in (ag,ctrl,wav)):
        raise FloatingPointError(f"{iid} nonphysical trace")
    return meta,ag,ctrl,wav


def _diff_zipper_ag_v3(f0_hz, voicing, oq, skew, sharp, abduction, t_len, hop,
                       a0=0.13, leak=0.004):
    """Step 0 zipper pulse with the Rust trace's resting glottal area in cm²."""
    import torch
    knots = torch.stack((f0_hz, voicing, oq, skew, sharp, abduction), dim=-1)
    end = torch.cat((knots[:, 1:], knots[:, -1:]), dim=1)
    frac = torch.arange(hop, device=knots.device, dtype=knots.dtype) / float(hop)
    seq = torch.lerp(knots[:, :, None], end[:, :, None], frac[None, None, :, None]).flatten(1, 2)[:, :t_len]
    hz, v, oq_t, sk_t, sh_t, abd_t = seq.unbind(-1)

    hz = hz.clamp(45.0, 500.0)
    v = v.clamp(0.0, 1.0)
    oq_t = oq_t.clamp(0.24, 0.86)
    sk_t = sk_t.clamp(0.45, 0.80)
    sh_t = sh_t.clamp(0.24, 0.96)
    abd_t = abd_t.clamp(0.0, 1.0)
    cycles = (hz.cumsum(dim=1, dtype=torch.float64) - hz) / float(w.FS)
    ph = (cycles - cycles.detach().floor()).to(hz.dtype)

    tp = oq_t * sk_t
    tc = (oq_t * (1.0 - sk_t)).clamp_min(1e-4)
    a1, a2 = 0.42, 0.58
    slope_end = 0.5 * math.pi * sh_t * (1.0 + a2)
    open_val = 0.5 - 0.5 * torch.cos(math.pi * (ph / tp.clamp_min(1e-4)).clamp(0.0, 1.0))

    # Accelerating mucosal closure with a smooth contact fillet.
    u = ((ph - tp) / tc).clamp(min=0.0, max=4.0)
    ua = u.clamp(max=1.0) * (a1 + a2 * u.clamp(max=1.0))
    cos_part = (1.0 - sh_t) * (0.5 + 0.5 * torch.cos(math.pi * ua)) + sh_t * torch.cos(0.5 * math.pi * ua)
    lin_part = (-slope_end * (u - 1.0)).clamp(min=-2.0)
    raw = torch.where(u <= 1.0, cos_part, lin_part)
    fil_phase = (0.00008 * hz).clamp(0.002, 0.06)
    eps = 0.35 * slope_end * (fil_phase / tc).clamp(0.01, 0.5)
    sm = 0.5 * (raw + torch.sqrt(raw * raw + eps * eps + 1e-12))

    # Normalize the endpoint at phase 1 before blending with the opening.
    u_end = ((1.0 - tp) / tc).clamp(min=1.0, max=4.0)
    raw_end = (-slope_end * (u_end - 1.0)).clamp(min=-2.0)
    fl_end = 0.5 * (raw_end + torch.sqrt(raw_end * raw_end + eps * eps + 1e-12))
    pulse = (sm - fl_end).clamp_min(0.0) / (1.0 - fl_end).clamp_min(0.25)
    psi = torch.where(ph < tp, open_val, pulse).clamp(0.0, 1.0)

    eff_abd = abd_t * (1.0 - v).clamp(0.0, 1.0)
    ag = leak * (0.3 + 0.7 * (1.0 - v)) + 1.0 * eff_abd + v * a0 * psi
    return ag.clamp(0.0, 0.50)


def _make_noise_v3(uid, t_len, device):
    """Same per-clip white draw across rungs, band-limited before bounding xi."""
    import torch
    key = np.random.SeedSequence([42, *uid.encode("utf-8")]).generate_state(1, np.uint64)
    gen = torch.Generator(device=device).manual_seed(int(key[0]))
    white = torch.randn((1, t_len), generator=gen, device=device, dtype=torch.float32)
    n_fft = 1 << (t_len - 1).bit_length()
    spec = torch.fft.rfft(white, n=n_fft)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / w.FS, device=device)
    band = ((freqs >= 500.0) & (freqs <= 12000.0)).float()
    out = torch.fft.irfft(spec * band, n=n_fft)[..., :t_len]
    return (out / out.std().clamp_min(1e-6)).tanh()


def _render(traces, items, profile, prop, hz, use_rust_ag, step0, streams):
    import torch
    hop = w.FS//hz
    tract = w.DiffMultiOrganTractV3(frame_hz=hz)
    pending = {}
    with torch.inference_mode():
        for it, stream in zip(items,streams):
            iid = it["id"]
            meta, ag, ctrl, _ = traces[iid]
            m = profile[it["body"]]
            # Reuse v2.3's center resampling, exact contact masks, finite
            # pockets, 750 Hz smoothing, median lengths and jet site weights.
            c = step0._prepare_controls(meta, ctrl, len(ag), hz, use_psub=False)
            body = np.array([m["body"][k] for k in w.BODY_NAMES], np.float32)
            body[:2] = c["body"][:2]
            c["body"] = body
            c["Av"] *= m["nasal_coupling"]
            if body[0]*min(body[1],1-body[1])/16 <= w.C/w.FS:
                raise ValueError(f"{iid} unstable oral/pharyngeal spacing")
            with torch.cuda.stream(stream):
                def gpu(x):
                    return torch.from_numpy(x)[None].to("cuda",non_blocking=True)
                a = gpu(ag) if use_rust_ag else _diff_zipper_ag_v3(
                    *(gpu(c[k]) for k in ("f0","voicing","oq","skew","sharp","abduction")),
                    len(ag), hop, a0=m["a0"])
                q = tract(gpu(c["A"]),gpu(c["open_g"]),gpu(c["Av"]),gpu(c["Psub"]),
                          a,gpu(body),gpu(c["jet"]),_make_noise_v3(iid,len(ag),a.device))
                pcm = w.radiate_and_propagate_48k(q, prop[it["body"]])
                pending[iid] = (pcm[0],a[0],torch.isfinite(q).all())
    raw, ags = {}, []
    for it, stream in zip(items, streams):
        iid = it["id"]
        stream.synchronize()
        pcm,a,finite = pending[iid]
        raw[iid] = pcm.cpu().numpy()
        ags.append(a.cpu().numpy())
        if not bool(finite) or not np.isfinite(raw[iid]).all():
            raise FloatingPointError(f"{iid} nonfinite acoustic output at {hz} Hz")
    return raw,ags


def _write(root, name, pcms, ags, step0, target=None):
    import soundfile as sf
    dest = root/name
    dest.mkdir()
    med = float(np.median([np.sqrt(np.mean(y.astype(np.float64)**2)) for y in pcms.values()]))
    if not med>0:
        raise ValueError("silent rung "+name)
    gain = 1. if target is None else target/med
    stats = {}
    for iid, y in pcms.items():
        audio = (y*gain).astype(np.float32)
        sf.write(str(dest/(iid+".wav")), audio, 48000, subtype="FLOAT")
        stats[iid] = step0._band_stats(audio)
    return med, (dest, stats, gain, ags)


def _score(name, data, items, scorer, step0):
    dest, stats, gain, ags = data
    result = step0._score_rung(name, items, dest, scorer, ags, stats)
    result["global_gain"] = gain
    categories = {}
    for category in sorted({it["cat"] for it in items}):
        clips = [r for r in result["clips"] if r["cat"]==category]
        errors = sum(r["errors"] for r in clips)
        words = sum(r["ref_words"] for r in clips)
        categories[category] = dict(n=len(clips), errors=errors, ref_words=words, wer=errors/words)
    result["categories"] = categories
    r = result["overall"]
    tfl = "n/a" if r["true_flutter"] is None else f"{r['true_flutter']:.4f}"
    print(f"{name} UV2={r['utmosv2']:.4f} WER={r['wer']:.2%} tfl={tfl} "
          f"pk={r['peak_max']:.4f} ov1={r['n_over_1']} "
          f"<300={r['E_lt300']:.4f} 300-1k={r['E_300_1k']:.4f} "
          f"1-4k={r['E_1_4k']:.4f} 4-12k={r['E_4_12k']:.4f}",flush=True)
    print("  WER "+" ".join(f"{cat}={s['wer']:.2%}" for cat,s in categories.items()),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=EXP/"configs/route_a_v6_p3.json")
    parser.add_argument("--panel",type=Path,default=EXP/"panel.json")
    parser.add_argument("--bin",type=Path,default=ROOT/"target/release/chimera_v8_trace")
    parser.add_argument("--motor",type=Path,default=ROOT/"runs/p2_motor_v3/best_p2_motor_v3.pt")
    parser.add_argument("--work-dir",type=Path,default=ROOT/"runs/step0_parity_v3")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/step0_parity_gate_v3.json")
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    items = json.loads(args.panel.read_text())["dev16"]
    mapping = _mapping(cfg,items)
    report = dict(target="RouteA_v6_p4_P2v3",bin=str(args.bin),motor=str(args.motor),
                  disable_cavity=True,config=str(args.config),panel=str(args.panel),
                  n_clips=len(items),mapping=mapping, rungs={})
    if args.dry_run:
        print(json.dumps(dict(report, ladder=[RUST]+[a[0] for a in RUNGS]),indent=2))
        return
    import torch
    import step0_parity_gate as step0
    from eval_harness import Scorer
    if not torch.cuda.is_available():
        parser.error("rendering requires CUDA")
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if any((args.work_dir/name).exists() for name in ("traces",RUST,*(x[0] for x in RUNGS))):
        parser.error("select a fresh --work-dir to avoid mixing dev16 runs")
    if args.out.exists():
        parser.error("choose a fresh --out")
    trace_dir = args.work_dir/"traces"
    trace_dir.mkdir()
    print("Tracing dev16 with RouteA_v6_p4_P2v3 --no-cavity",flush=True)
    report["alphas"] = _trace(args,items,cfg,trace_dir)
    traces = {it["id"]:_read(trace_dir,it,step0) for it in items}
    target, source = _write(args.work_dir,RUST,{k:x[3] for k,x in traces.items()},
                            [x[1] for x in traces.values()],step0)
    report["target_rms"] = target
    sources = {RUST:source}
    # Keep unequal clip lengths and their original terminal spline knots.
    # Independent streams let multiple one-CTA tracts run concurrently.
    prop = {sex:torch.tensor([m["propagation"][k] for k in w.PROP_NAMES],
                            device="cuda",dtype=torch.float64) for sex,m in mapping.items()}
    streams = [torch.cuda.Stream() for _ in items]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for name,hz,rust in RUNGS:
        print(f"Rendering {name}",flush=True)
        raw, ags = _render(traces,items,mapping,prop,hz,rust,step0,streams)
        _,sources[name] = _write(args.work_dir,name,raw,ags,step0,target)
    scorer = Scorer(need_whisper=True,device="cuda",whisper_device="cuda",num_workers=0)
    for name,data in sources.items():
        report["rungs"][name] = _score(name,data,items,scorer,step0)
    report["elapsed_s"] = time.monotonic()-start
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as dest:
        json.dump(report,dest,allow_nan=False,indent=2)
        dest.write("\n")


if __name__=="__main__":
    main()

