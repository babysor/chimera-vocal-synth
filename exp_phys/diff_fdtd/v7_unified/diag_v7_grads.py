"""Per-loss gradient norm & pairwise cosine conflict diagnostic for v7_unified.

Supports:
  - --cpu-fixture: fast CPU run using local M+F 60ms Rust trace fixtures (or synthetic mixed).
  - --cuda-cache:  1-batch H800 run on a real training cache (with WavLM SSL & optional --mrd).

Compares default balhf weights (L_low=0.20, L_4band=0.50, L_hb=0.45) vs legacy
959120 weights (L_low=0.40, L_4band=0.50, L_hb=0.25) in a single forward/backward graph
when --compare-legacy is set (default on --cpu-fixture).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from . import brain_v7 as brain
from . import loss_v7 as loss
from . import train_v7 as train

v5 = brain.v5
SLICES = ("ALL", "motor", "glot", "body", "prop")


def _flatten(grads, params):
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float64))
        else:
            parts.append(g.detach().double().reshape(-1))
    return torch.cat(parts)


def _norm(vec):
    return float(vec.norm().item())


def _cos(a, b):
    na, nb = a.norm().item(), b.norm().item()
    if na < 1e-30 or nb < 1e-30:
        return None
    return float((a @ b).item() / (na * nb))


def _slice_groups(planner):
    named = [(n, p) for n, p in planner.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    idx = {s: [] for s in SLICES}
    for i, (n, p) in enumerate(named):
        idx["ALL"].append(i)
        if ".glot_profile." in n:
            idx["glot"].append(i)
        elif ".body_profile." in n:
            idx["body"].append(i)
        elif ".prop_profile." in n:
            idx["prop"].append(i)
        else:
            idx["motor"].append(i)
    offsets, cur = [], 0
    for p in params:
        offsets.append((cur, cur + p.numel()))
        cur += p.numel()
    masks = {}
    for s, inds in idx.items():
        if not inds:
            masks[s] = torch.zeros(0, dtype=torch.long)
            continue
        chunks = [torch.arange(offsets[i][0], offsets[i][1]) for i in inds]
        masks[s] = torch.cat(chunks)
    return named, params, masks


def _build_cpu_batch(frames=12):
    """Build a valid M+F paired batch matching LossV7 (>=2048 samples)."""
    from .test_v7_unified import trace_cases
    items = list(trace_cases())
    if len(items) < 2:
        raise RuntimeError("expected male + female fixtures from trace_cases()")
    bps, noises, is_f, sizes = [], [], [], []
    for sex, _start, bp, _params, src in items[:2]:
        bps.append(torch.from_numpy(bp).float())
        noises.append(torch.from_numpy(src.noise).float())
        is_f.append(sex == "female")
        sizes.append(len(src.air) // 2)
    f = min(len(x) for x in bps)
    bps = torch.stack([x[:f] for x in bps])
    n = f * 240
    noises = torch.stack([x[:2 * n] for x in noises])
    sizes = [n, n]
    pf = (f + 1) // 2
    torch.manual_seed(42)
    # Construct a smooth synthetic target pcm slightly perturbed in HF & <300 Hz
    # so spectral terms (L_low, L_4band, L_hb, mel, mrstft) all carry live signal.
    t = torch.arange(n, dtype=torch.float32) / 48000.0
    f0_m, f0_f = 130.0, 220.0
    target = torch.stack([
        0.15 * torch.sin(2 * math.pi * f0_m * t) + 0.06 * torch.sin(2 * math.pi * 650 * t)
        + 0.03 * torch.sin(2 * math.pi * 2400 * t) + 0.02 * torch.sin(2 * math.pi * 6200 * t),
        0.15 * torch.sin(2 * math.pi * f0_f * t) + 0.06 * torch.sin(2 * math.pi * 880 * t)
        + 0.03 * torch.sin(2 * math.pi * 2900 * t) + 0.02 * torch.sin(2 * math.pi * 7200 * t),
    ])
    target = (target + 0.004 * torch.randn_like(target)).clamp(-0.9, 0.9)
    pitch_valid = torch.ones(2, pf, dtype=torch.bool)
    voiced = torch.ones(2, pf, dtype=torch.bool)
    f0_100 = torch.stack([torch.full((pf,), f0_m), torch.full((pf,), f0_f)])
    rho = torch.full((2, pf), 0.75)
    return dict(
        base_phys=bps,
        plan=torch.randn(2, pf, 30),
        frames=torch.full((2,), f),
        plan_lengths=torch.full((2,), pf),
        is_female=torch.tensor(is_f, dtype=torch.bool),
        sizes=sizes,
        lengths=torch.tensor(sizes),
        noise=noises,
        pcm=target,
        target_sr=torch.tensor([48000, 48000]),
        f0=f0_100,
        pitch_valid=pitch_valid,
        voiced=voiced,
        rho=rho,
        text_features=torch.randn(2, f, 768) * 0.2,
    )


def analyze_grads(terms_weighted, raw_terms, weights_map, params, masks, label,
                  *, profile_lr_scale=20.0):
    """Compute exact per-term gradients on a single retained graph."""
    term_names = [k for k, v in terms_weighted.items() if v.requires_grad]
    total = sum(terms_weighted[k] for k in term_names)
    g_total = _flatten(torch.autograd.grad(total, params, retain_graph=True, allow_unused=True), params)

    vecs = {}
    rows = []
    for name in term_names:
        g = _flatten(torch.autograd.grad(terms_weighted[name], params, retain_graph=True, allow_unused=True), params)
        vecs[name] = g
        row = dict(
            term=name,
            raw=float(raw_terms[name].detach().item()),
            weight=float(weights_map[name]),
            weighted=float(terms_weighted[name].detach().item()),
        )
        for s in SLICES:
            idx = masks[s]
            row[f"gn_{s}"] = _norm(g[idx]) if idx.numel() else 0.0
        row["cos_total_ALL"] = _cos(g, g_total)
        row["cos_total_prop"] = _cos(g[masks["prop"]], g_total[masks["prop"]]) if masks["prop"].numel() else None
        # Effective step scale when profile_lr_scale multiplies static profiles
        row["eff_prop_vs_motor"] = (
            (row["gn_prop"] * profile_lr_scale) / max(row["gn_motor"], 1e-12)
            if row["gn_motor"] > 0 else None
        )
        rows.append(row)

    sum_all = sum(r["gn_ALL"] for r in rows) or 1.0
    sum_prop = sum(r["gn_prop"] for r in rows) or 1.0
    for r in rows:
        r["pct_ALL"] = 100.0 * r["gn_ALL"] / sum_all
        r["pct_prop"] = 100.0 * r["gn_prop"] / sum_prop

    # Pairwise cosines on ALL and on prop
    focus = [n for n in ("L_low", "L_4band", "L_hb", "mel", "mrstft", "L_vowel", "L_event", "ssl", "phys", "smooth", "mrd")
             if n in vecs]
    pairs_all, pairs_prop, conflicts = {}, {}, []
    for i, a in enumerate(focus):
        for b in focus[i + 1:]:
            ca = _cos(vecs[a], vecs[b])
            cp = _cos(vecs[a][masks["prop"]], vecs[b][masks["prop"]]) if masks["prop"].numel() else None
            pairs_all[f"{a}|{b}"] = ca
            pairs_prop[f"{a}|{b}"] = cp
            if (ca is not None and ca < -0.20) or (cp is not None and cp < -0.20):
                conflicts.append(dict(pair=f"{a}|{b}", cos_ALL=ca, cos_prop=cp))
    conflicts.sort(key=lambda d: min(d["cos_ALL"] if d["cos_ALL"] is not None else 1.0,
                                     d["cos_prop"] if d["cos_prop"] is not None else 1.0))

    print(f"\n=== [{label}] total_loss={float(total.detach().item()):.4f}  total_grad_ALL={_norm(g_total):.4f}  "
          f"motor={_norm(g_total[masks['motor']]):.4f}  glot={_norm(g_total[masks['glot']]):.4f}  "
          f"body={_norm(g_total[masks['body']]):.4f}  prop={_norm(g_total[masks['prop']]):.4f} ===")
    print(f"{'term':14s} {'raw':>8s} {'w':>6s} {'w*t':>8s} {'g_ALL':>8s} {'%ALL':>6s} {'g_mot':>8s} {'g_glo':>8s} {'g_bod':>8s} {'g_prp':>8s} {'%prp':>6s} {'cosA':>6s} {'cosP':>6s}")
    for r in sorted(rows, key=lambda d: d["gn_ALL"], reverse=True):
        ca = "   n/a" if r["cos_total_ALL"] is None else f"{r['cos_total_ALL']:+6.3f}"
        cp = "   n/a" if r["cos_total_prop"] is None else f"{r['cos_total_prop']:+6.3f}"
        print(f"{r['term']:14s} {r['raw']:8.4f} {r['weight']:6.3f} {r['weighted']:8.4f} "
              f"{r['gn_ALL']:8.4f} {r['pct_ALL']:5.1f}% {r['gn_motor']:8.4f} {r['gn_glot']:8.4f} "
              f"{r['gn_body']:8.4f} {r['gn_prop']:8.4f} {r['pct_prop']:5.1f}% {ca} {cp}")

    print("--- Key pairs (L_low / L_hb / L_4band / mel / mrstft / phys) ---")
    for k in ("L_low|L_hb", "L_low|L_4band", "L_4band|L_hb", "mel|mrstft", "L_low|mel", "L_hb|mel", "L_low|phys", "L_hb|phys"):
        if k in pairs_all:
            ca = "n/a" if pairs_all[k] is None else f"{pairs_all[k]:+.3f}"
            cp = "n/a" if pairs_prop[k] is None else f"{pairs_prop[k]:+.3f}"
            print(f"  {k:18s}: cos_ALL={ca:>6s}  cos_prop={cp:>6s}")
    if conflicts:
        print(f"--- Strong conflicts (cos < -0.20, count={len(conflicts)}) ---")
        for c in conflicts[:10]:
            ca = "n/a" if c["cos_ALL"] is None else f"{c['cos_ALL']:+.3f}"
            cp = "n/a" if c["cos_prop"] is None else f"{c['cos_prop']:+.3f}"
            print(f"  {c['pair']:24s}: cos_ALL={ca:>6s}  cos_prop={cp:>6s}")
    return dict(
        label=label,
        total_loss=float(total.detach().item()),
        total_grad={s: _norm(g_total[masks[s]]) for s in SLICES},
        rows=rows,
        key_pairs={k: dict(cos_ALL=pairs_all[k], cos_prop=pairs_prop[k]) for k in pairs_all},
        conflicts=conflicts,
    )


def run_cpu_fixture(args):
    t0 = time.monotonic()
    device = torch.device("cpu")
    planner = brain.PlannerV7(d_model=64, n_layers=1, grad_checkpoint=False).to(device).train()
    # Slightly perturb zero-init text/dyn6? Keep pure --from-rust step-0 behavior so
    # we inspect actual initial gradients from Rust!
    batch = _build_cpu_batch()
    criterion = loss.LossV7(device=device)
    named, params, masks = _slice_groups(planner)

    y, controls, base, u = planner(batch)
    loss_batch = dict(batch, base_phys=base)
    raw = criterion(y, loss_batch, controls)
    raw["phys"] = loss.physical_trust_region_loss(
        controls, base, batch["frames"],
        profiles=(planner.brain.body_profile, planner.brain.glot_profile, planner.brain.prop_profile))
    raw["smooth"] = loss.smoothness_loss_v7(u, batch["frames"], controls=controls)

    # Check if text/dyn6/events are finite & active
    reports = []
    configs = [
        ("balhf_v7_default", dict(criterion.weights, phys=args.phys_weight, smooth=args.smooth_weight)),
    ]
    if args.compare_legacy:
        legacy_w = dict(criterion.weights, L_low=0.40, L_4band=0.50, L_hb=0.25,
                        phys=args.phys_weight, smooth=args.smooth_weight)
        configs.append(("legacy_959120_w", legacy_w))

    for label, wmap in configs:
        tw = {k: raw[k] * float(wmap[k]) for k in wmap if k in raw and float(wmap[k]) > 0}
        reports.append(analyze_grads(tw, raw, wmap, params, masks, label,
                                     profile_lr_scale=args.profile_lr_scale))

    elapsed = time.monotonic() - t0
    print(f"\nDONE cpu-fixture in {elapsed:.2f}s (device=cpu, B=2, frames={batch['frames'][0].item()}, n_params={sum(p.numel() for p in params)})")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(reports, indent=2))
        print(f"Saved {args.out_json}")
    return reports


def run_cuda_cache(args):
    if not torch.cuda.is_available():
        raise RuntimeError("--cuda-cache requires CUDA")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.cufft_plan_cache.max_size = 128

    cfg = json.loads(Path(args.config).read_text())
    fake_args = argparse.Namespace(
        cache_dirs=args.cache_dirs,
        corpus_weights="0.25,0.45,0.30" if len(args.cache_dirs.split(",")) == 3 else None,
        allow_relaxed_gate=args.allow_relaxed_gate,
        panel=Path(args.panel),
        trace_dir=Path(args.trace_dir) if args.trace_dir else Path("."),
        text_cache=Path(args.text_cache) if args.text_cache else None,
        paired_eval_panel=None,
        paired_eval_trace_dir=None,
        mrd=None,
        judge_dir=None,
        build_traces=False,
        crop_frames=args.crop_frames,
        max_ordinary_frames=750,
        batch_size=args.batch_size,
        ordinary_batch_size=max(1, args.batch_size // 4),
        ordinary_frac=0.0,
        seed=args.seed,
        steps=1,
        stage=2,
        cache_dir=Path(args.cache_dirs.split(",")[0].strip()),
    )
    dataset, _val, metas, ids = train._data(fake_args, cfg, rank=0, world=1)
    # Force aligned-only batch matching real 400-frame training crops
    reqs = []
    for ci, q in enumerate(ids):
        if not q["train"]:
            continue
        for k in range(min(args.batch_size - len(reqs), len(q["train"]))):
            reqs.append((ci, q["train"][k], False, args.seed + len(reqs)))
        if len(reqs) >= args.batch_size:
            break
    if not reqs:
        raise RuntimeError("no aligned training utterances found")
    host = train.collate([dataset[r] for r in reqs])
    batch = train.t.to_device(host, device, args.seed)

    planner = brain.PlannerV7(metas[0], cfg, stage=2, grad_checkpoint=False).to(device).train()
    if args.text_cache is None:
        planner.brain.text_proj.requires_grad_(False)
        planner.brain.text_norm.requires_grad_(False)
    brain.wave._torch_lib(planner.level)
    tract = brain.UnifiedTract(16)
    criterion = loss.LossV7(device=device)
    ssl_teacher = loss.v4.v3.WavLM12Match(device, band_weights=(0., .4, .6), cmn="mid").eval()
    mrd_teacher = loss.load_frozen_mrd(args.mrd, device) if args.mrd else None
    named, params, masks = _slice_groups(planner)

    y, controls, base, u = planner(batch, tract)
    loss_batch = dict(batch, base_phys=base)
    raw = criterion(y, loss_batch, controls)
    raw["ssl"] = ssl_teacher(y, batch["pcm"].detach(), batch["sizes"], batch["ids"], use_cache=False)
    raw["phys"] = loss.physical_trust_region_loss(
        controls, base, batch["frames"],
        profiles=(planner.brain.body_profile, planner.brain.glot_profile, planner.brain.prop_profile))
    raw["smooth"] = loss.smoothness_loss_v7(u, batch["frames"], controls=controls)
    if mrd_teacher is not None:
        raw["mrd"] = mrd_teacher(y, batch, base)

    configs = [
        ("cuda_balhf_v7", dict(criterion.weights, L_low=args.low_weight, L_4band=args.fourband_weight,
                               L_hb=args.hb_weight, ssl=4.0, phys=args.phys_weight, smooth=args.smooth_weight)),
    ]
    if args.compare_legacy:
        configs.append(("cuda_legacy_959120", dict(criterion.weights, L_low=0.40, L_4band=0.50,
                                                   L_hb=0.25, ssl=4.0, phys=args.phys_weight, smooth=args.smooth_weight)))
    reports = []
    for label, wmap in configs:
        if mrd_teacher is not None:
            wmap["mrd"] = loss.MRD_WEIGHT
        tw = {k: raw[k] * float(wmap[k]) for k in wmap if k in raw and float(wmap[k]) > 0}
        reports.append(analyze_grads(tw, raw, wmap, params, masks, label,
                                     profile_lr_scale=args.profile_lr_scale))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(reports, indent=2))
        print(f"Saved {args.out_json}")
    return reports


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-fixture", action="store_true")
    mode.add_argument("--cuda-cache", action="store_true")
    p.add_argument("--compare-legacy", action="store_true", default=True)
    p.add_argument("--low-weight", type=float, default=loss.WEIGHTS["L_low"])
    p.add_argument("--fourband-weight", type=float, default=loss.WEIGHTS["L_4band"])
    p.add_argument("--hb-weight", type=float, default=loss.WEIGHTS["L_hb"])
    p.add_argument("--phys-weight", type=float, default=0.10)
    p.add_argument("--smooth-weight", type=float, default=0.01)
    p.add_argument("--profile-lr-scale", type=float, default=20.0)
    p.add_argument("--cache-dirs", default="")
    p.add_argument("--trace-dir", default="")
    p.add_argument("--text-cache", default="")
    p.add_argument("--mrd", default="")
    p.add_argument("--config", default=str(v5.CONFIG))
    p.add_argument("--panel", default=str(train.t.PANEL))
    p.add_argument("--allow-relaxed-gate", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop-frames", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", default="")
    args = p.parse_args(argv)
    if args.cpu_fixture:
        run_cpu_fixture(args)
    else:
        run_cuda_cache(args)


if __name__ == "__main__":
    main()
