#!/usr/bin/env python3
"""Surrogate-Gradient-Guided 108D Trust-Region Real-Engine Optimizer + Cardinal-Vowel phoneShift.

Designed from the ECAPA2 Causal Attribution Microscope discovery:
  - Static LTAS / mean tract is 99% saturated (+0.004 EC2).
  - 80% of the ECAPA2 gap sits in 0-4.5 kHz at 1.25-4.0 ms quefrency (125-400 Hz resolution):
    exact formant positions/bandwidths (B1-B4), side-cavity pole-zero antiresonances (fossa,
    vallecula, sphenoid, nasal, trachea, mucosa/walls), higher-order cosine tract (tractCos1..16),
    continuous F0-coupled BodyMix (`v9_f0_body_mix`), and per-vowel articulation (`phoneShift`).

Instead of blind black-box CMA-ES in 26 dims (which freezes 82 dims and needs hundreds of renders),
this module computes exact 108D differentiable gradients + top-K randomized-SVD active subspace
from the GPU surrogate ensemble (~12 ms on RTX 5090), then performs online Trust-Region
Real-Engine Ridge-Gradient updates across ALL 108 physical dimensions in 6-8 fast batches (~8-12s).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from param_space import (
    LASER_ALL_KEYS,
    V5_COSINE_KEYS,
    all_specs,
    default_u,
    u_to_profile,
    u_to_z,
    v9_f0_body_mix,
    z_to_u,
)
from predict_profile import _load_surrogate_cached, _targets_avg_feature, unpack_feature_v8
from train_surrogate_v10 import DifferentiableForwardSurrogateV10
from train_surrogate_v11 import WIDE4_BOUNDS, DifferentiableForwardSurrogateV11
from tts_losses import TargetCache

DEFAULT_SURROGATE_V10 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v10_bm.pt"
DEFAULT_SURROGATE_V11 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v11_wide.pt"
_V10_CACHE: dict[str, tuple[float, list[DifferentiableForwardSurrogateV10], dict[str, Any]]] = {}
_V11_CACHE: dict[str, tuple[float, list[DifferentiableForwardSurrogateV11], dict[str, Any]]] = {}


def load_surrogate_v11_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV11], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V11_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV11] = []
    for sd in ckpt["states"]:
        m = DifferentiableForwardSurrogateV11(
            u_dim=int(ckpt["u_dim"]),
            hidden=int(ckpt.get("hidden", 896)),
            n_blocks=int(ckpt.get("n_blocks", 5)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V11_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


def load_surrogate_v10_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV10], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V10_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV10] = []
    for sd in ckpt["state_dicts"]:
        m = DifferentiableForwardSurrogateV10(
            u_dim=int(ckpt["u_dim"]),
            hidden=int(ckpt.get("hidden", 768)),
            n_blocks=int(ckpt.get("n_blocks", 5)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V10_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


def _bm_to_vec(bm_obj: Any, sex: str) -> tuple[float, float]:
    if isinstance(bm_obj, dict):
        return float(bm_obj.get("female", 0.0)), float(bm_obj.get("child", 0.0))
    if bm_obj == "female":
        return 1.0, 0.0
    if bm_obj == "child":
        return 0.0, 1.0
    if bm_obj == "male":
        return 0.0, 0.0
    return (1.0, 0.0) if sex == "female" else (0.0, 0.0)


def surrogate_v10_optimize_joint(
    v10_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 160,
    n_restarts: int = 8,
    lr: float = 0.06,
    device: str | None = None,
) -> tuple[np.ndarray, Any, dict[str, float]]:
    """Jointly optimize 108D physical `u` AND continuous `(female_w, child_w)` BodyMix on `surrogate_v10_bm.pt`."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v10_cached(v10_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return u_anchor.copy(), sex, {"pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.75}

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1077)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.45, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    # Half restarts start at v9_f0_body_mix, half at nominal sex so Adam explores both cleanly
    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    for ri in range(n_restarts):
        if ri % 2 == 0:
            bm0_np[ri] = [fw0, cw0]
        else:
            bm0_np[ri] = [1.0 if sex == "female" else 0.0, 0.0]

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa
    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)

    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([{"params": [z_param], "lr": lr}, {"params": [bm_param], "lr": lr * 0.18}])

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()

    w_mel = 0.25 if has_channel_color else 0.65
    w_bnd = 0.20 if has_channel_color else 0.45
    w_src = 0.35 if est_reverb > 0.35 else 0.65

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.18 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        if sex == "male":
            fw_hi_m = 0.05 if f0_hz < 102.0 else float(np.clip(0.05 + 0.53 * (f0_hz - 102.0) / 30.0, 0.05, 0.58))
            fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m)
            cw_eff = torch.zeros_like(fw_eff)
        else:
            cw_eff = bm_param[:, 1].clamp(0.0, 0.16)
            fw_eff = bm_param[:, 0].clamp(0.64, 1.0)
            fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
        bm_eff = torch.stack([fw_eff, cw_eff], dim=-1)

        preds = [m(u_eff, bm_eff) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.55 * utm_s.std(0)

        l_sv = 3.2 * (1.0 - cos_sv)
        l_ec2 = (9.5 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.0 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.25 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = 22.0 * F.relu(3.84 - utm_pess).pow(2)
        l_prior = 0.010 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.012 * (((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    with torch.inference_mode():
        bi = int(torch.argmin(best_loss).item())
        u_out = best_u[bi].cpu().numpy().astype(np.float64)
        bm_v = best_bm[bi].cpu().numpy()
        fw_out, cw_out = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_out < 0.02:
            bm_out: Any = "male"
        elif sex == "female" and abs(fw_out - 1.0) < 0.02 and cw_out < 0.02:
            bm_out = "female"
        else:
            bm_out = {"female": fw_out, "child": cw_out}
        pb = [m(best_u[bi : bi + 1], best_bm[bi : bi + 1]) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": bm_out,
        }
    return u_out, bm_out, diag


def surrogate_v11_optimize_joint(
    v11_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 160,
    n_restarts: int = 10,
    lr: float = 0.06,
    device: str | None = None,
) -> tuple[list[tuple[np.ndarray, Any, np.ndarray]], dict[str, Any]]:
    """Jointly optimize 114D `(u_108, female_w, child_w, wide_4)` on `surrogate_v11_wide.pt`.

    Returns TWO Pareto seeds `[(u_ec2, bm_ec2, w4_ec2), (u_clean, bm_clean, w4_clean)]` so real-engine
    selection gets both max-ECAPA2 and high-UTMOS wide-anatomy candidates in one 0.25s GPU pass.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v11_cached(v11_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return [(u_anchor.copy(), sex, np.zeros(4, dtype=np.float64))], {"pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.75}

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1177)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.45, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    w4_0_np = np.zeros((n_restarts, 4), dtype=np.float32)
    fw_hi_m11 = 0.05 if f0_hz < 102.0 else float(np.clip(0.05 + 0.53 * (f0_hz - 102.0) / 30.0, 0.05, 0.58))
    for ri in range(n_restarts):
        if ri % 3 == 0:
            bm0_np[ri] = [min(fw0, fw_hi_m11) if sex == "male" else fw0, cw0]
        elif ri % 3 == 1:
            bm0_np[ri] = [1.0 if sex == "female" else (min(0.32, fw_hi_m11) if f0_hz >= 122.0 else 0.0), 0.0]
        else:
            bm0_np[ri] = [0.74 if sex == "female" else min(0.24, fw_hi_m11), 0.0]
        if sex == "male" and f0_hz < 98.0 and ri % 2 == 1:
            w4_0_np[ri] = [0.04, 0.03, -0.18, 0.12]
        elif ri >= 2:
            w4_0_np[ri] = [0.0, 0.0, 0.0, 0.12 if ri % 2 == 0 else 0.0]

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa

    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    # First half restarts = max-EC2 Pareto, second half = strict high-UTMOS Pareto
    n_half = n_restarts // 2
    utm_floor_vec = torch.tensor(
        [3.82 if i < n_half else 3.92 for i in range(n_restarts)], device=dev, dtype=torch.float32
    )
    utm_w_vec = torch.tensor(
        [20.0 if i < n_half else 42.0 for i in range(n_restarts)], device=dev, dtype=torch.float32
    )

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    w4_param = torch.tensor(w4_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [z_param], "lr": lr},
        {"params": [bm_param], "lr": lr * 0.16},
        {"params": [w4_param], "lr": lr * 0.14},
    ])

    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()
    best_w4 = w4_param.detach().clone()

    w_mel = 0.25 if has_channel_color else 0.65
    w_bnd = 0.20 if has_channel_color else 0.45
    w_src = 0.35 if est_reverb > 0.35 else 0.65

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.16 * scale_lr
        opt.param_groups[2]["lr"] = lr * 0.14 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        if sex == "male":
            fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m11)
            cw_eff = torch.zeros_like(fw_eff)
        else:
            cw_eff = bm_param[:, 1].clamp(0.0, 0.16)
            fw_eff = bm_param[:, 0].clamp(0.60, 1.0)
            fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
        bm_eff = torch.stack([fw_eff, cw_eff], dim=-1)
        w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)

        preds = [m(u_eff, bm_eff, w4_eff) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.60 * utm_s.std(0)

        l_sv = 3.2 * (1.0 - cos_sv)
        l_ec2 = (10.5 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.5 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.25 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = utm_w_vec * F.relu(utm_floor_vec - utm_pess).pow(2)
        l_prior = 0.009 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.011 * (((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_w4 = 0.14 * (w4_eff[:, 0] ** 2 + w4_eff[:, 1] ** 2) + 0.04 * (w4_eff[:, 2] ** 2) + 0.025 * (w4_eff[:, 3] ** 2)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def + l_w4
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
            best_w4 = torch.where(imp[:, None], w4_eff, best_w4)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    def _decode_idx(idx: int) -> tuple[np.ndarray, Any, np.ndarray]:
        u_o = best_u[idx].cpu().numpy().astype(np.float64)
        bm_v = best_bm[idx].cpu().numpy()
        w4_o = best_w4[idx].cpu().numpy().astype(np.float64)
        fw_o, cw_o = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_o < 0.02:
            bm_o: Any = "male"
        elif sex == "female" and abs(fw_o - 1.0) < 0.02 and cw_o < 0.02:
            bm_o = "female"
        else:
            bm_o = {"female": fw_o, "child": cw_o}
        return u_o, bm_o, w4_o

    with torch.inference_mode():
        bi_ec2 = int(torch.argmin(best_loss[:n_half]).item())
        bi_cln = n_half + int(torch.argmin(best_loss[n_half:]).item())
        seeds_out = [_decode_idx(bi_ec2), _decode_idx(bi_cln)]
        pb = [m(best_u[bi_ec2 : bi_ec2 + 1], best_bm[bi_ec2 : bi_ec2 + 1], best_w4[bi_ec2 : bi_ec2 + 1]) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": seeds_out[0][1],
            "opt_wide4": [round(float(x), 3) for x in seeds_out[0][2]],
        }
    return seeds_out, diag

# Microscope v3: exact 1.25-4.0 ms quefrency (125-400 Hz bandwidth & side-cavity pole-zero) keys
FINE_TRACT_BW_KEYS = frozenset({
    "pharynxScale", "oralScale", "larynxOffset", "epilarynx", "rootOffset",
    "pharynxAreaScale", "oralAreaScale", "lipAreaScale", "oralAreaTaper",
    "fossaScale", "fossaAreaScale", "fossaAsym",
    "valleculaScale", "sphenoidScale",
    "nasalScale", "nasalCoupling", "tracheaScale", "tracheaAreaScale",
    "pharynxWallR", "oralWallR", "wallMassScale", "thermalLossScale", "thermalHz",
    "mucosaR", "mucosaHz", "oralMucosa", "lipRadiation", "lipBaffle",
    *V5_COSINE_KEYS,
    "tractCos9", "tractCos10", "tractCos11", "tractCos12",
    "tractCos13", "tractCos14", "tractCos15", "tractCos16",
})

# 4 cardinal English vowel groups for compact 8D speaker-specific `phoneShift` (TbX, TbY)
CARDINAL_VOWEL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("high_front", ("i", "ɪ", "eɪ")),
    ("low_front", ("ɛ", "æ")),
    ("low_back", ("ɑ", "ɔ", "ʌ")),
    ("high_back", ("u", "ʊ", "oʊ")),
)


def decode_cardinal_phone_shift(w8: np.ndarray, max_shift: float = 0.22) -> dict[str, dict[str, float]] | None:
    """Map an 8D vector (4 vowel groups x [TbX, TbY]) into a bounded CHIMERA VoiceProfile.phoneShift."""
    w = np.clip(np.asarray(w8, dtype=np.float64), -max_shift, max_shift)
    if float(np.max(np.abs(w))) < 0.012:
        return None
    out: dict[str, dict[str, float]] = {}
    for gi, (_, phones) in enumerate(CARDINAL_VOWEL_GROUPS):
        dx = round(float(w[2 * gi]), 4)
        dy = round(float(w[2 * gi + 1]), 4)
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            continue
        patch: dict[str, float] = {}
        if abs(dx) >= 0.01:
            patch["tbX"] = dx
        if abs(dy) >= 0.01:
            patch["tbY"] = dy
        for ph in phones:
            out[ph] = dict(patch)
    return out or None


def compute_surrogate_108d_directions(
    surr_ckpt_path: Path,
    targets: list[TargetCache],
    z_cur_np: np.ndarray,
    sex: str,
    *,
    body_mix_obj: Any = None,
    wide4_vec: np.ndarray | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    n_svd: int = 10,
    n_rsvd_probes: int = 14,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute exact 108D surrogate gradients + top-K ECAPA2/SV Jacobian SVD basis in ~12 ms on GPU."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_v11 = DEFAULT_SURROGATE_V11.exists() and ("v11" in str(surr_ckpt_path) or surr_ckpt_path == DEFAULT_SURROGATE_V11)
    use_v10 = (not use_v11) and DEFAULT_SURROGATE_V10.exists() and ("v10" in str(surr_ckpt_path) or surr_ckpt_path == DEFAULT_SURROGATE_V10)
    if use_v11:
        models_v11, ckpt = load_surrogate_v11_cached(surr_ckpt_path, dev)
    elif use_v10:
        models_v10, ckpt = load_surrogate_v10_cached(surr_ckpt_path, dev)
    else:
        models, ckpt = _load_surrogate_cached(surr_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return {"ok": False}

    # Mask: allow ALL LASER_ALL_KEYS except F0 (index 0 stays calibrated) and extreme noise floors
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    fine_bw_np = np.array(
        [i > 0 and (s.key in FINE_TRACT_BW_KEYS) and (s.key in LASER_ALL_KEYS) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    mask_t = torch.from_numpy(active_np).to(dev)
    fine_mask_t = torch.from_numpy(fine_bw_np).to(dev)

    feat_avg = _targets_avg_feature(targets)
    tgt = unpack_feature_v8(feat_avg)
    tgt_sv = torch.from_numpy(tgt["sv"]).to(dev)
    tgt_ec2 = torch.from_numpy(tgt["ec2"]).to(dev)
    has_ec2 = float(np.linalg.norm(tgt["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(tgt["lpc"]).to(dev)

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc_np = ((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)
    w_lpc = torch.from_numpy(w_lpc_np).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn).sum()
        sl = ((v - my) * wn * dx).sum() / varx
        return (v - my - sl * dx) * w_lpc

    tgt_lpc_dt = _detilt(tgt_lpc)

    z_t = torch.tensor(z_cur_np, device=dev, dtype=torch.float32, requires_grad=True)
    u_t = torch.sigmoid(z_t.clamp(-3.8, 3.8)).unsqueeze(0)
    if use_v11:
        fw, cw = _bm_to_vec(body_mix_obj, sex)
        bm_t = torch.tensor([[fw, cw]], device=dev, dtype=torch.float32)
        w4_np = np.zeros(4, dtype=np.float32) if wide4_vec is None else np.asarray(wide4_vec, dtype=np.float32)
        w4_t = torch.tensor([w4_np.tolist()], device=dev, dtype=torch.float32)
        preds = [m(u_t, bm_t, w4_t) for m in models_v11]
    elif use_v10:
        fw, cw = _bm_to_vec(body_mix_obj, sex)
        bm_t = torch.tensor([[fw, cw]], device=dev, dtype=torch.float32)
        preds = [m(u_t, bm_t) for m in models_v10]
    else:
        isf_t = torch.tensor([1.0 if sex == "female" else 0.0], device=dev, dtype=torch.float32)
        preds = [m(u_t, isf_t) for m in models]
    sv_m = F.normalize(torch.stack([p["sv"] for p in preds], dim=0).mean(dim=0).squeeze(0), dim=-1)
    ec2_m = F.normalize(torch.stack([p["ec2"] for p in preds], dim=0).mean(dim=0).squeeze(0), dim=-1)
    lpc_m = torch.stack([p["lpc"] for p in preds], dim=0).mean(dim=0).squeeze(0)
    utm_m = torch.stack([p["utmos"] for p in preds], dim=0).mean()

    cos_sv = (sv_m * tgt_sv).sum()
    cos_ec2 = (ec2_m * tgt_ec2).sum() if has_ec2 else torch.tensor(0.0, device=dev)
    neg_lpc = -(_detilt(lpc_m) - tgt_lpc_dt).abs().sum() / w_lpc.sum().clamp_min(1.0)

    def _grad(scalar: torch.Tensor, retain: bool = True) -> np.ndarray:
        g = torch.autograd.grad(scalar, z_t, retain_graph=retain, allow_unused=True)[0]
        if g is None:
            return np.zeros(d, dtype=np.float64)
        g = g * mask_t
        v = g.detach().cpu().numpy().astype(np.float64)
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-8)

    g_ec2 = _grad(cos_ec2, retain=True) if has_ec2 else np.zeros(d, dtype=np.float64)
    g_sv = _grad(cos_sv, retain=True)
    g_lpc = _grad(neg_lpc, retain=True)
    g_utm = _grad(utm_m, retain=True)

    # Fine-tract / bandwidth / side-cavity restricted EC2+LPC ascent direction (Microscope v3!)
    g_fine_raw = (0.72 * g_ec2 + 0.28 * g_lpc) * fine_bw_np
    g_fine = g_fine_raw / max(float(np.linalg.norm(g_fine_raw)), 1e-8)

    # Combined speaker identity gradient + UTMOS-safe orthogonalized gradient
    g_id_raw = 0.72 * g_ec2 + 0.28 * g_sv if has_ec2 else g_sv
    g_id = g_id_raw / max(float(np.linalg.norm(g_id_raw)), 1e-8)
    dot_u = float(np.dot(g_id, g_utm))
    if dot_u < 0.0:
        g_safe_raw = g_id - dot_u * g_utm + 0.15 * g_utm
    else:
        g_safe_raw = g_id
    g_safe = g_safe_raw / max(float(np.linalg.norm(g_safe_raw)), 1e-8)

    # Randomized SVD of Jacobian J_{ec2+sv}(z_cur) via n_rsvd_probes fast VJPs -> top-K active 108D directions!
    rng = torch.Generator(device=dev)
    rng.manual_seed(1337)
    rows: list[np.ndarray] = [g_ec2, g_sv, g_lpc, g_fine, g_utm]
    for pi in range(n_rsvd_probes):
        r_ec2 = torch.randn(ec2_m.shape, generator=rng, device=dev)
        r_sv = torch.randn(sv_m.shape, generator=rng, device=dev)
        proj = (ec2_m * r_ec2).sum() + 0.45 * (sv_m * r_sv).sum()
        gp = torch.autograd.grad(proj, z_t, retain_graph=(pi < n_rsvd_probes - 1))[0]
        if gp is not None:
            v = (gp * mask_t).detach().cpu().numpy().astype(np.float64)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                rows.append(v / nv)

    M = np.stack(rows, axis=0)  # [R, 108]
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    V_k = Vt[: min(n_svd, Vt.shape[0]), :].astype(np.float64)  # orthonormal [K, 108]

    return {
        "ok": True,
        "g_ec2": g_ec2,
        "g_sv": g_sv,
        "g_lpc": g_lpc,
        "g_utm": g_utm,
        "g_id": g_id,
        "g_safe": g_safe,
        "g_fine": g_fine,
        "V_k": V_k,
        "active_mask": active_np.astype(np.float64),
        "pred_ec2": float(cos_ec2.item()),
        "pred_sv": float(cos_sv.item()),
        "pred_utm": float(utm_m.item()),
    }


def _fit_local_real_gradient(
    z_best: np.ndarray,
    hist_z: list[np.ndarray],
    hist_y: list[float],
    V_basis: np.ndarray,
    *,
    ridge: float = 0.35,
    max_hist: int = 48,
) -> np.ndarray | None:
    """Fit a ridge-regularized local real-engine ascent direction in active 108D subspace V_basis."""
    if len(hist_z) < 6:
        return None
    zs = np.stack(hist_z[-max_hist:], axis=0)
    ys = np.asarray(hist_y[-max_hist:], dtype=np.float64)
    dz = zs - z_best[None, :]  # [N, 108]
    # Project onto orthonormal basis V_basis [K, 108] -> [N, K]
    X = dz @ V_basis.T
    # Distance-weighted ridge regression so nearby real-engine evaluations dominate
    dist2 = np.sum(X ** 2, axis=1)
    w = np.exp(-0.22 * dist2)
    y_best = float(np.max(ys))
    dy = ys - y_best
    Xw = X * w[:, None]
    A = Xw.T @ X + ridge * np.eye(X.shape[1], dtype=np.float64)
    b = Xw.T @ dy
    try:
        coeff = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    g_full = V_basis.T @ coeff  # back to 108D!
    ng = float(np.linalg.norm(g_full))
    if ng < 1e-8 or not np.isfinite(ng):
        return None
    return g_full / ng


def resolve_body_mix_profile(
    u: np.ndarray,
    sex: str,
    *,
    use_body_mix: bool,
    base_profile_fn: Callable[[np.ndarray], dict[str, Any]],
) -> dict[str, Any]:
    """Build VoiceProfile and optionally apply 341448b continuous F0-coupled BodyMix (`v9_f0_body_mix`)."""
    prof = base_profile_fn(u)
    if not use_body_mix:
        return prof
    f0_hz = float(prof.get("f0Hz", 118.0 if sex == "male" else 185.0))
    bm, rel_scale = v9_f0_body_mix(sex, f0_hz)
    prof["base"] = bm
    if abs(rel_scale - 1.0) > 1e-4:
        for lk in ("pharynxScale", "oralScale"):
            if lk in prof:
                prof[lk] = round(float(np.clip(float(prof[lk]) / rel_scale, 0.84, 1.18)), 5)
    return prof


def surrogate_guided_108d_refine(
    u_init: np.ndarray,
    sc_init: dict[str, Any],
    surr_ckpt_path: Path | None,
    targets: list[TargetCache],
    sex: str,
    *,
    eval_u_fn: Callable[[list[np.ndarray], str], list[dict[str, Any]]],
    eval_prof_fn: Callable[[list[dict[str, Any]], str], list[dict[str, Any]]] | None = None,
    u_to_prof_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
    body_mix_obj: Any = None,
    wide4_vec: np.ndarray | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    n_rounds: int = 6,
    pop_per_round: int = 12,
    do_phone_shift: bool = True,
    phone_rounds: int = 2,
) -> tuple[np.ndarray, dict[str, Any], dict[str, dict[str, float]] | None, list[np.ndarray]]:
    """Run 108D Surrogate-Guided Trust-Region Real-Engine Refinement + optional 8D Cardinal-Vowel phoneShift.

    Returns:
      (best_u, best_score, best_phone_shift, milestone_snapshots)
    """
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    best_u = u_init.copy()
    best_sc = dict(sc_init)
    z_best = u_to_z(best_u)
    snapshots: list[np.ndarray] = [best_u.copy()]

    # Higher objective = better (-loss) for local real-engine gradient fitting
    hist_z: list[np.ndarray] = [z_best.copy()]
    hist_y: list[float] = [-float(best_sc["loss"])]
    rng = np.random.default_rng(2026)

    trust_r = 1.0
    basis_info: dict[str, Any] = {"ok": False}

    for ri in range(n_rounds):
        # Recompute exact 108D surrogate gradients + SVD active subspace at current z_best on rounds 0, 2, 4
        if surr_ckpt_path is not None and surr_ckpt_path.exists() and (ri % 2 == 0 or not basis_info.get("ok")):
            basis_info = compute_surrogate_108d_directions(
                surr_ckpt_path,
                targets,
                z_best,
                sex,
                body_mix_obj=body_mix_obj,
                wide4_vec=wide4_vec,
                high_cut_hz=high_cut_hz,
                low_cut_hz=low_cut_hz,
                n_svd=10,
                n_rsvd_probes=14,
            )

        if not basis_info.get("ok"):
            break

        g_ec2 = basis_info["g_ec2"]
        g_id = basis_info["g_id"]
        g_safe = basis_info["g_safe"]
        g_fine = basis_info["g_fine"]
        V_k = basis_info["V_k"]  # [K, 108]
        active_mask = basis_info["active_mask"]

        # Fit online real-engine local ascent direction in 108D from actual FDTD evaluations!
        g_real = _fit_local_real_gradient(z_best, hist_z, hist_y, V_k, ridge=0.40)

        cands_z: list[np.ndarray] = []
        if ri == 0 or g_real is None:
            # Round 0: multi-scale line search along exact 108D surrogate EC2 / ID / UTMOS-safe / Fine-BW gradients
            for alpha in (0.45, 1.05, 1.85):
                cands_z.append(z_best + (alpha * trust_r) * g_ec2)
            for alpha in (0.50, 1.20, 2.00):
                cands_z.append(z_best + (alpha * trust_r) * g_id)
            for alpha in (0.65, 1.45):
                cands_z.append(z_best + (alpha * trust_r) * g_safe)
            for alpha in (0.70, 1.50):
                cands_z.append(z_best + (alpha * trust_r) * g_fine)
            # 2 orthogonal active-subspace exploration probes
            while len(cands_z) < pop_per_round:
                coeff = rng.normal(0.0, 0.75 * trust_r, size=V_k.shape[0])
                cands_z.append(z_best + (coeff @ V_k) * active_mask)
        else:
            # Rounds 1..N-1: Hybrid Real-Engine Quasi-Gradient + Fresh 108D Surrogate + SVD Trust-Region!
            g_hyb = 0.60 * g_real + 0.40 * g_safe
            g_hyb /= max(float(np.linalg.norm(g_hyb)), 1e-8)
            g_hyb_fine = (0.55 * g_real + 0.45 * g_fine)
            g_hyb_fine /= max(float(np.linalg.norm(g_hyb_fine)), 1e-8)

            for alpha in (0.35, 0.80, 1.40):
                cands_z.append(z_best + (alpha * trust_r) * g_real)
            for alpha in (0.45, 1.10, 1.80):
                cands_z.append(z_best + (alpha * trust_r) * g_hyb)
            for alpha in (0.65, 1.35):
                cands_z.append(z_best + (alpha * trust_r) * g_hyb_fine)
            # Remaining slots: structured trust-region exploration in top-K active 108D subspace
            while len(cands_z) < pop_per_round:
                coeff = rng.normal(0.0, 0.62 * trust_r, size=V_k.shape[0])
                # Slight bias toward top singular vectors + g_safe
                step = (coeff @ V_k) + (0.25 * trust_r) * g_safe
                cands_z.append(z_best + step * active_mask)

        # Clip safely to logit bounds and keep F0 locked to calibrated value
        u_cands: list[np.ndarray] = []
        z_clipped: list[np.ndarray] = []
        for z_try in cands_z[:pop_per_round]:
            zc = np.clip(z_try, -3.5, 3.5)
            zc[0] = z_best[0]
            z_clipped.append(zc)
            u_cands.append(z_to_u(zc))

        scs = eval_u_fn(u_cands, f"g108_r{ri}")
        improved = False
        for zc, uc, sc in zip(z_clipped, u_cands, scs):
            loss_v = float(sc["loss"])
            hist_z.append(zc)
            hist_y.append(-loss_v)
            if loss_v < float(best_sc["loss"]):
                best_sc = dict(sc)
                best_u = uc.copy()
                z_best = zc.copy()
                improved = True

        if improved:
            trust_r = min(1.35, trust_r * 1.12)
            snapshots.append(best_u.copy())
        else:
            trust_r = max(0.32, trust_r * 0.68)

    # Optional Stage B: Fast 8D Cardinal-Vowel `phoneShift` Polish (directly targets Microscope v2 +0.036-0.045!)
    best_ps: dict[str, dict[str, float]] | None = None
    if do_phone_shift and eval_prof_fn is not None and u_to_prof_fn is not None and phone_rounds > 0:
        w_best = np.zeros(8, dtype=np.float64)
        ps_hist_w: list[np.ndarray] = [w_best.copy()]
        ps_hist_y: list[float] = [-float(best_sc["loss"])]
        sig_ps = 0.11
        base_prof = u_to_prof_fn(best_u)
        for pr in range(phone_rounds):
            w_cands: list[np.ndarray] = []
            # If we have history on round >= 1, include ridge gradient step in 8D vowel space
            if pr > 0 and len(ps_hist_w) >= 6:
                X = np.stack(ps_hist_w, axis=0) - w_best[None, :]
                dy = np.asarray(ps_hist_y, dtype=np.float64) - max(ps_hist_y)
                try:
                    gw = np.linalg.solve(X.T @ X + 0.04 * np.eye(8), X.T @ dy)
                    ngw = float(np.linalg.norm(gw))
                    if ngw > 1e-6:
                        gw = gw / ngw
                        for a in (0.06, 0.12, 0.18):
                            w_cands.append(np.clip(w_best + a * gw, -0.22, 0.22))
                except np.linalg.LinAlgError:
                    pass
            while len(w_cands) < 10:
                w_cands.append(np.clip(w_best + rng.normal(0.0, sig_ps, size=8), -0.22, 0.22))

            profs_ps: list[dict[str, Any]] = []
            for wc in w_cands:
                p_copy = dict(base_prof)
                ps_dict = decode_cardinal_phone_shift(wc)
                if ps_dict:
                    p_copy["phoneShift"] = ps_dict
                else:
                    p_copy.pop("phoneShift", None)
                profs_ps.append(p_copy)

            scs_ps = eval_prof_fn(profs_ps, f"ps_r{pr}")
            ps_imp = False
            for wc, sc in zip(w_cands, scs_ps):
                lv = float(sc["loss"])
                ps_hist_w.append(wc)
                ps_hist_y.append(-lv)
                if lv < float(best_sc["loss"]):
                    best_sc = dict(sc)
                    w_best = wc.copy()
                    best_ps = decode_cardinal_phone_shift(w_best)
                    ps_imp = True
            sig_ps = sig_ps * (1.05 if ps_imp else 0.65)

    return best_u, best_sc, best_ps, snapshots

