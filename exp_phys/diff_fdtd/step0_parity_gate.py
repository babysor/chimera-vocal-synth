#!/usr/bin/env python3
"""Step-0 zero-training pure-physics parity ladder on dev16 (8M + 8F).

Compares on identical dev16 sentences (strictly --no-cavity / disable_cavity=true):
  rung0_rust              : Native Rust chimera_v8_trace output
  rung1a_cuda_rustag_plung: GPU 54-node DiffMultiOrganTract (750 Hz) + exact Rust 96 kHz Ag + p_lung
  rung1b_cuda_rustag_psub : GPU 54-node DiffMultiOrganTract (750 Hz) + exact Rust 96 kHz Ag + p_sub
  rung2a_cuda_zipper_750  : GPU 54-node DiffMultiOrganTract (750 Hz) + differentiable zipper_slice glottis
  rung2b_cuda_zipper_100  : GPU 54-node DiffMultiOrganTract (100 Hz) + differentiable zipper_slice glottis
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
if str(EXP_PHYS) not in sys.path:
    sys.path.insert(0, str(EXP_PHYS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_harness import ChimeraDaemon, Scorer  # noqa: E402
from p2_motor_model import compute_true_voiced_flutter  # noqa: E402
from waveguide_v2_cuda import DiffMultiOrganTract, radiate_and_decimate_48k  # noqa: E402

FS_OUT = 48000
FS_INT = 96000


def _resample_branch(arr: np.ndarray, n_dst: int) -> np.ndarray:
    """Linearly resample [K, n_src] branch cell centers onto [K, n_dst]."""
    _, n_src = arr.shape
    if n_src == n_dst:
        return arr.astype(np.float32, copy=True)
    x_src = (np.arange(n_src, dtype=np.float64) + 0.5) / n_src
    x_dst = (np.arange(n_dst, dtype=np.float64) + 0.5) / n_dst
    idx = np.clip(np.searchsorted(x_src, x_dst, side="right") - 1, 0, n_src - 2)
    denom = np.maximum(x_src[idx + 1] - x_src[idx], 1e-12)
    w = np.clip((x_dst - x_src[idx]) / denom, 0.0, 1.0)
    out = arr[:, idx] * (1.0 - w)[None, :] + arr[:, idx + 1] * w[None, :]
    return out.astype(np.float32)


def _resample_time(arr: np.ndarray, n_dst: int) -> np.ndarray:
    """Linearly resample [K, ...] along axis 0 onto [n_dst, ...]."""
    n_src = arr.shape[0]
    if n_src == n_dst:
        return arr.astype(np.float32, copy=True)
    if n_src == 1:
        return np.repeat(arr, n_dst, axis=0).astype(np.float32)
    pos = np.linspace(0.0, n_src - 1, n_dst, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_src - 1)
    w = (pos - lo).astype(np.float32)
    if arr.ndim == 2:
        return arr[lo] * (1.0 - w)[:, None] + arr[hi] * w[:, None]
    return arr[lo] * (1.0 - w) + arr[hi] * w


def _gauss_smooth_time(arr: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase 1D Gaussian smoother along axis 0 with reflect edge padding."""
    if sigma_frames <= 0.15 or arr.shape[0] < 3:
        return arr.astype(np.float32, copy=True)
    radius = max(1, int(math.ceil(3.0 * sigma_frames)))
    radius = min(radius, arr.shape[0] - 1)
    idx = np.arange(-radius, radius + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (idx / sigma_frames) ** 2)
    ker /= ker.sum()
    if arr.ndim == 1:
        pad = np.pad(arr.astype(np.float64), (radius, radius), mode="reflect")
        return np.convolve(pad, ker, mode="valid").astype(np.float32)
    pad = np.pad(arr.astype(np.float64), ((radius, radius), (0, 0)), mode="reflect")
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(arr.shape[1]):
        out[:, c] = np.convolve(pad[:, c], ker, mode="valid")
    return out.astype(np.float32)


def _build_open_g(area_raw: np.ndarray, frame_hz: int) -> np.ndarray:
    """Preserve true oral/pharyngeal seals in open_g [K, 31] before pocket floor clamp.

    Smooths seal onset/release over ~3 ms while keeping exact 0.0 inside sealed interiors.
    """
    face_min = np.minimum(area_raw[:, :-1], area_raw[:, 1:])
    # Smooth transition between 0.002 cm^2 (hard contact seal) and 0.02 cm^2 (open).
    u = np.clip((face_min - 0.002) / (0.02 - 0.002), 0.0, 1.0)
    open_raw = u * u * (3.0 - 2.0 * u)
    open_raw[face_min <= 0.002] = 0.0
    if frame_hz < 300:
        return open_raw.astype(np.float32)
    sigma = frame_hz * 0.002
    open_sm = _gauss_smooth_time(open_raw, sigma)
    is_zero = open_raw <= 0.0
    padded = np.pad(is_zero, ((1, 1), (0, 0)), mode="edge")
    sealed_interior = padded[1:-1] & padded[:-2] & padded[2:]
    open_g = np.clip(np.where(sealed_interior, 0.0, open_sm), 0.0, 1.0)
    return open_g.astype(np.float32)


def _build_jet(
    area_raw: np.ndarray,
    oral_noise_idx: np.ndarray,
    noise_level: np.ndarray,
    n_or: int,
) -> np.ndarray:
    """Map oral constriction / noise source index to normalized anterior jet weights [K, 31]."""
    k = len(oral_noise_idx)
    faces = np.arange(16, 31, dtype=np.float32)
    jet = np.zeros((k, 31), dtype=np.float32)
    valid = (oral_noise_idx >= 0) & (noise_level > 0)
    if n_or > 1:
        mapped = 16.0 + 14.0 * np.clip(oral_noise_idx / float(n_or - 1), 0.0, 1.0)
    else:
        mapped = np.full(k, 29.0, dtype=np.float32)
    face_min = np.minimum(area_raw[:, 16:31], area_raw[:, 17:32])
    min_a = np.min(face_min, axis=1)
    idx_min = 16.0 + np.argmin(face_min, axis=1).astype(np.float32)
    idx_down = np.minimum(idx_min + 1.0, 29.0)
    blend = np.clip((0.35 - min_a) / 0.25, 0.0, 1.0).astype(np.float32)
    constr_center = blend * idx_down + (1.0 - blend) * 29.0
    centers = np.where(valid, mapped, constr_center).astype(np.float32)
    logits = -0.5 * ((faces[None, :] - centers[:, None]) / 0.8) ** 2
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    jet[:, 16:31] = w
    return jet


def _diff_zipper_ag(
    f0_hz: torch.Tensor,
    voicing: torch.Tensor,
    oq: torch.Tensor,
    skew: torch.Tensor,
    sharp: torch.Tensor,
    abduction: torch.Tensor,
    t_len: int,
    hop: int,
    a0: float = 0.13,
    leak: float = 0.004,
) -> torch.Tensor:
    """Differentiable Birkholz-Titze raised-cosine + accelerating mucosal closing pulse.

    Approximates crates/chimera/src/sources/glottis.rs::zipper_slice with smooth C^inf
    contact fillet (0.5*(raw + sqrt(raw^2 + eps^2))) and ms->phase fillet scaling.
    Inputs are [B, F] at frame_hz = 96000 // hop.
    """
    knots = torch.stack((f0_hz, voicing, oq, skew, sharp, abduction), dim=-1)
    end = torch.cat((knots[:, 1:], knots[:, -1:]), dim=1)
    w = torch.arange(hop, device=knots.device, dtype=knots.dtype) / float(hop)
    seq = torch.lerp(knots[:, :, None], end[:, :, None], w[None, None, :, None]).flatten(1, 2)[:, :t_len]
    hz, v, oq_t, sk_t, sh_t, abd_t = seq.unbind(-1)

    hz = hz.clamp(45.0, 500.0)
    v = v.clamp(0.0, 1.0)
    oq_t = oq_t.clamp(0.24, 0.86)
    sk_t = sk_t.clamp(0.45, 0.80)
    sh_t = sh_t.clamp(0.24, 0.96)
    abd_t = abd_t.clamp(0.0, 1.0)

    cycles = (hz.cumsum(dim=1, dtype=torch.float64) - hz) / float(FS_INT)
    ph = (cycles - cycles.detach().floor()).to(hz.dtype)

    tp = oq_t * sk_t
    tc = (oq_t * (1.0 - sk_t)).clamp_min(1e-4)
    # Accelerating mucosal closing edge (CLOSE_ACCEL = 0.58 from glottis.rs)
    a1, a2 = 0.42, 0.58
    slope_end = 0.5 * math.pi * sh_t * (1.0 + a2)

    # Opening branch: raised cosine
    open_val = 0.5 - 0.5 * torch.cos(math.pi * (ph / tp.clamp_min(1e-4)).clamp(0.0, 1.0))

    # Closing branch: blended cosine + linear continuation + smooth C^inf contact fillet
    u = ((ph - tp) / tc).clamp(min=0.0, max=4.0)
    ua = u.clamp(max=1.0) * (a1 + a2 * u.clamp(max=1.0))
    cos_part = (1.0 - sh_t) * (0.5 + 0.5 * torch.cos(math.pi * ua)) + sh_t * torch.cos(0.5 * math.pi * ua)
    lin_part = (-slope_end * (u - 1.0)).clamp(min=-2.0)
    raw = torch.where(u <= 1.0, cos_part, lin_part)

    # Physical ms->phase contact fillet (~0.08 ms floor prevents buzz without muffling 1-4 kHz)
    fil_phase = (0.00008 * hz).clamp(0.002, 0.06)
    eps = 0.35 * slope_end * (fil_phase / tc).clamp(0.01, 0.5)
    sm = 0.5 * (raw + torch.sqrt(raw * raw + eps * eps + 1e-12))

    # Endpoint normalization at phase=1.0 so pulse vanishes smoothly at closure
    u_end = ((1.0 - tp) / tc).clamp(min=1.0, max=4.0)
    raw_end = (-slope_end * (u_end - 1.0)).clamp(min=-2.0)
    fl_end = 0.5 * (raw_end + torch.sqrt(raw_end * raw_end + eps * eps + 1e-12))
    pulse = ((sm - fl_end).clamp_min(0.0)) / (1.0 - fl_end).clamp_min(0.25)

    # Smooth window transition at tp
    psi = torch.where(ph < tp, open_val, pulse).clamp(0.0, 1.0)

    # Gate resting abduction strongly OFF during high voicing
    eff_abd = abd_t * (1.0 - v).clamp(0.0, 1.0)
    ag = leak * (0.3 + 0.7 * (1.0 - v)) + 0.28 * eff_abd + v * a0 * psi
    return ag.clamp(0.0, 0.40)


def _band_stats(w: np.ndarray, sr: int = FS_OUT) -> dict[str, float]:
    spec = np.abs(np.fft.rfft(w.astype(np.float64))) ** 2
    fr = np.fft.rfftfreq(len(w), 1.0 / sr)
    tot = max(float(spec.sum()), 1e-20)
    def bw(lo: float, hi: float) -> float:
        return float(spec[(fr >= lo) & (fr < hi)].sum() / tot)
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    pk = float(np.max(np.abs(w))) if len(w) else 0.0
    return {
        "rms": rms,
        "peak": pk,
        "crest": pk / max(rms, 1e-12),
        "n_over_1": int(np.sum(np.abs(w) > 1.0)),
        "E_lt300": bw(0, 300),
        "E_300_1k": bw(300, 1000),
        "E_1_4k": bw(1000, 4000),
        "E_4_12k": bw(4000, 12000),
    }


def _ag_stats(ag: np.ndarray) -> dict[str, float]:
    return {
        "p10": float(np.percentile(ag, 10)),
        "p50": float(np.percentile(ag, 50)),
        "p95": float(np.percentile(ag, 95)),
        "max": float(np.max(ag)),
        "closed_frac_lt01": float(np.mean(ag < 0.01)),
    }


def _make_noise(uid: str, t_len: int, device: torch.device) -> torch.Tensor:
    key = np.random.SeedSequence([42, *list(uid.encode("utf-8"))]).generate_state(1, np.uint64)
    gen = torch.Generator(device=device).manual_seed(int(key[0]))
    white = torch.randn((1, t_len), generator=gen, device=device, dtype=torch.float32)
    n_fft = 1 << (t_len - 1).bit_length()
    spec = torch.fft.rfft(white, n=n_fft)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / FS_INT, device=device)
    band = ((freqs >= 2000.0) & (freqs <= 12000.0)).float()
    out = torch.fft.irfft(spec * band, n=n_fft)[..., :t_len]
    out = out / out.std().clamp_min(1e-6)
    return out.tanh()


def _load_trace(trace_dir: Path, stem: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    meta = json.loads((trace_dir / f"{stem}_trace.json").read_text())
    ag = np.fromfile(trace_dir / f"{stem}_ag96k.f32", dtype=np.float32)
    ctrl = np.fromfile(trace_dir / f"{stem}_ctrl.f32", dtype=np.float32).reshape(meta["n_ctrl"], meta["row_width"])
    rust_wav, sr = sf.read(str(trace_dir / f"{stem}_rust.wav"), dtype="float32")
    assert sr == FS_OUT
    return meta, ag, ctrl, rust_wav


def _prepare_controls(meta: dict, ctrl: np.ndarray, t_len: int, frame_hz: int, use_psub: bool):
    n_ph, n_or = meta["n_ph"], meta["n_or"]
    hop = FS_INT // frame_hz
    f_dst = (t_len + hop - 1) // hop

    ph_raw = _resample_branch(ctrl[:, :n_ph], 16)
    or_raw = _resample_branch(ctrl[:, n_ph:n_ph + n_or], 16)
    area_raw = np.concatenate((ph_raw, or_raw), axis=1)
    area_raw = _resample_time(area_raw, f_dst)
    # Light smoothing only at high frame rate (750 Hz); at 100 Hz rely on native
    # C^2 cubic B-spline interpolation inside the CUDA kernel to avoid double-blurring.
    if frame_hz >= 300:
        area_raw = np.maximum(_gauss_smooth_time(area_raw, frame_hz * 0.0015), 0.0)
    open_g = _build_open_g(area_raw, frame_hz)
    area_clamped = np.maximum(area_raw, 0.04).astype(np.float32)

    extra = ctrl[:, n_ph + n_or:]
    # [ph_len, or_len, velum_port, p_lung, p_sub, f0, voicing, oq, skew, abduction, sharp, oral_noise_idx, noise_level]
    ph_len = extra[:, 0]
    or_len = extra[:, 1]
    l_tot = float(np.median(ph_len + or_len))
    phi = float(np.clip(np.median(ph_len / np.maximum(ph_len + or_len, 1e-6)), 0.44, 0.56))
    l_tot = float(np.clip(l_tot, 14.0, 20.0))

    velum = np.maximum(_resample_time(extra[:, 2], f_dst), 0.0)
    p_src = extra[:, 4] if use_psub else extra[:, 3]
    p_src = np.maximum(_resample_time(p_src, f_dst), 0.0)
    f0 = np.clip(_resample_time(extra[:, 5], f_dst), 55.0, 420.0)
    voicing = np.clip(_resample_time(extra[:, 6], f_dst), 0.0, 1.0)
    oq = np.clip(_resample_time(extra[:, 7], f_dst), 0.24, 0.86)
    skew = np.clip(_resample_time(extra[:, 8], f_dst), 0.45, 0.80)
    abduction = np.clip(_resample_time(extra[:, 9], f_dst), 0.0, 1.0)
    sharp = np.clip(_resample_time(extra[:, 10], f_dst), 0.24, 0.96)
    noise_idx = _resample_time(extra[:, 11], f_dst)
    noise_lvl = _resample_time(extra[:, 12], f_dst)
    jet = _build_jet(area_raw, noise_idx, noise_lvl, n_or)

    # Neutral spoken body with traced L_cm & phi (R=1400 -> pharynx~2198, oral~1302; rL=0.50 baffle)
    body = np.array([
        l_tot, phi, 1400.0, 2.1, 3.0e5,
        1.0, 0.50, 4500.0, 4.0, 1.0,
        150.0, 0.61, 0.65, 0.13, 0.004, 8.0,
    ], dtype=np.float32)

    return dict(
        A=area_clamped, open_g=open_g, Av=velum, Psub=p_src,
        body=body, jet=jet, f0=f0, voicing=voicing,
        oq=oq, skew=skew, abduction=abduction, sharp=sharp,
    )


def _score_rung(name: str, items: list[dict], out_dir: Path, scorer: Scorer, ag_list: list[np.ndarray] | None,
                raw_stats: dict[str, dict]) -> dict:
    mos_map = scorer.score_utmos_dir(out_dir, items)
    per_clip = []
    for it in items:
        iid = it["id"]
        wav_path = out_dir / f"{iid}.wav"
        w, sr = sf.read(str(wav_path), dtype="float32")
        wh = scorer.score_whisper(wav_path, it["text"])
        fl = compute_true_voiced_flutter(wav_path)
        per_clip.append(dict(
            id=iid, body=it["body"], cat=it["cat"], text=it["text"],
            utmosv2=float(mos_map[iid]),
            wer=float(wh["wer"]),
            hyp=wh["hyp"],
            errors=int(round(wh["wer"] * wh["n_words"])),
            ref_words=int(wh["n_words"]),
            true_flutter=float(fl) if math.isfinite(fl) else None,
            band=raw_stats[iid],
        ))
    def agg(sub: list[dict]) -> dict:
        tot_err = sum(c["errors"] for c in sub)
        tot_w = max(sum(c["ref_words"] for c in sub), 1)
        fls = [c["true_flutter"] for c in sub if c["true_flutter"] is not None]
        return dict(
            n=len(sub),
            utmosv2=float(np.mean([c["utmosv2"] for c in sub])),
            wer=float(tot_err / tot_w),
            true_flutter=float(np.mean(fls)) if fls else None,
            E_lt300=float(np.mean([c["band"]["E_lt300"] for c in sub])),
            E_300_1k=float(np.mean([c["band"]["E_300_1k"] for c in sub])),
            E_1_4k=float(np.mean([c["band"]["E_1_4k"] for c in sub])),
            E_4_12k=float(np.mean([c["band"]["E_4_12k"] for c in sub])),
            rms=float(np.mean([c["band"]["rms"] for c in sub])),
            peak_max=float(np.max([c["band"]["peak"] for c in sub])),
            crest=float(np.mean([c["band"]["crest"] for c in sub])),
            n_over_1=int(sum(c["band"]["n_over_1"] for c in sub)),
        )
    res = dict(
        rung=name,
        overall=agg(per_clip),
        male=agg([c for c in per_clip if c["body"] == "male"]),
        female=agg([c for c in per_clip if c["body"] == "female"]),
        clips=per_clip,
    )
    if ag_list is not None:
        all_ag = [_ag_stats(a) for a in ag_list]
        res["ag_stats"] = {k: float(np.mean([d[k] for d in all_ag])) for k in all_ag[0]}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v8_trace"))
    ap.add_argument("--panel", type=Path, default=EXP_PHYS / "panel.json")
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/ut-phys/runs/step0_parity"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/ut-phys/runs/step0_parity_gate.json"))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    panel = json.loads(args.panel.read_text())
    dev16 = panel["dev16"]
    assert len(dev16) == 16

    trace_dir = args.work_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    print(f"[step0] Tracing {len(dev16)} dev16 clips with {args.bin} (--no-cavity)...", flush=True)
    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    try:
        daemon.ensure_plans(dev16)
        jobs = [{"plan_id": it["id"], "stem": it["id"]} for it in dev16]
        resp = daemon._call({
            "cmd": "trace_physics",
            "out_dir": str(trace_dir),
            "jobs": jobs,
            "disable_cavity": True,
            "float": True,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"trace_physics failed: {resp}")
    finally:
        daemon.close()

    traces = {}
    rust_dir = args.work_dir / "rung0_rust"
    rust_dir.mkdir(parents=True, exist_ok=True)
    rust_rms = []
    rust_stats = {}
    for it in dev16:
        iid = it["id"]
        meta, ag, ctrl, wav = _load_trace(trace_dir, iid)
        traces[iid] = (meta, ag, ctrl, wav)
        sf.write(str(rust_dir / f"{iid}.wav"), wav, FS_OUT, subtype="FLOAT")
        st = _band_stats(wav)
        rust_stats[iid] = st
        rust_rms.append(st["rms"])
    target_rms = float(np.median(rust_rms))
    print(f"[step0] Rust median RMS={target_rms:.5f}, trace done in {time.monotonic() - t0:.1f}s", flush=True)

    device = torch.device("cuda:0")
    rungs_spec = [
        ("rung1a_cuda_rustag_plung", 750, "rust", False),
        ("rung1b_cuda_rustag_psub",  750, "rust", True),
        ("rung2a_cuda_zipper_750",   750, "zipper", False),
        ("rung2b_cuda_zipper_100",   100, "zipper", False),
    ]
    rung_raw = {}
    rung_ag = {}
    for rname, frame_hz, ag_mode, use_psub in rungs_spec:
        print(f"[step0] Rendering {rname} (frame_hz={frame_hz}, ag={ag_mode}, psub={use_psub})...", flush=True)
        tract = DiffMultiOrganTract(fs=FS_INT, frame_hz=frame_hz).to(device)
        hop = FS_INT // frame_hz
        out_dir = args.work_dir / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_pcms = {}
        raw_rms = []
        ag_list = []
        with torch.inference_mode():
            for it in dev16:
                iid = it["id"]
                meta, ag_rust, ctrl, _ = traces[iid]
                t_len = len(ag_rust)
                # Ensure even length for 48 kHz decimation
                t_even = t_len - (t_len % 2)
                ag_rust = ag_rust[:t_even]
                c = _prepare_controls(meta, ctrl, t_even, frame_hz, use_psub)
                A_t = torch.from_numpy(c["A"])[None].to(device)
                g_t = torch.from_numpy(c["open_g"])[None].to(device)
                Av_t = torch.from_numpy(c["Av"])[None].to(device)
                Ps_t = torch.from_numpy(c["Psub"])[None].to(device)
                body_t = torch.from_numpy(c["body"])[None].to(device)
                jet_t = torch.from_numpy(c["jet"])[None].to(device)
                xi_t = _make_noise(iid, t_even, device)
                if ag_mode == "rust":
                    Ag_t = torch.from_numpy(ag_rust)[None].to(device)
                else:
                    Ag_t = _diff_zipper_ag(
                        torch.from_numpy(c["f0"])[None].to(device),
                        torch.from_numpy(c["voicing"])[None].to(device),
                        torch.from_numpy(c["oq"])[None].to(device),
                        torch.from_numpy(c["skew"])[None].to(device),
                        torch.from_numpy(c["sharp"])[None].to(device),
                        torch.from_numpy(c["abduction"])[None].to(device),
                        t_even, hop,
                    )
                ag_list.append(Ag_t[0].cpu().numpy())
                q = tract(A_t, g_t, Av_t, Ps_t, Ag_t, body_t, jet_t, xi_t)
                if not torch.isfinite(q).all():
                    raise FloatingPointError(f"{rname}/{iid}: non-finite tract Q")
                pcm = radiate_and_decimate_48k(q, fs=FS_INT)[0].cpu().numpy()
                raw_pcms[iid] = pcm
                raw_rms.append(float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))))
        # ONE global scalar gain matching Rung-0 median RMS (zero per-clip matching!)
        med_rms = float(np.median(raw_rms))
        gain = target_rms / max(med_rms, 1e-12)
        stats_map = {}
        for it in dev16:
            iid = it["id"]
            scaled = (raw_pcms[iid] * gain).astype(np.float32)
            sf.write(str(out_dir / f"{iid}.wav"), scaled, FS_OUT, subtype="FLOAT")
            stats_map[iid] = _band_stats(scaled)
        rung_raw[rname] = (out_dir, stats_map, gain)
        rung_ag[rname] = ag_list
        print(f"  {rname}: med_rms={med_rms:.4e} gain={gain:.4e}", flush=True)

    print("[step0] Scoring all 5 rungs with UTMOSv2 + Whisper + true_flutter...", flush=True)
    scorer = Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
    results = {}
    results["rung0_rust"] = _score_rung(
        "rung0_rust", dev16, rust_dir, scorer,
        [traces[it["id"]][1] for it in dev16], rust_stats,
    )
    for rname, *_ in rungs_spec:
        out_dir, stats_map, gain = rung_raw[rname]
        r = _score_rung(rname, dev16, out_dir, scorer, rung_ag[rname], stats_map)
        r["global_gain"] = gain
        results[rname] = r

    report = dict(
        bin=str(args.bin),
        panel=str(args.panel),
        n_clips=len(dev16),
        target_rms=target_rms,
        elapsed_s=time.monotonic() - t0,
        rungs=results,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== STEP 0 PARITY LADDER SUMMARY (dev16, 8M+8F) ===")
    for rname, r in results.items():
        ov = r["overall"]
        ma = r["male"]
        fe = r["female"]
        ag = r["ag_stats"]
        print(
            f"{rname:26s} | UV2={ov['utmosv2']:.3f} (M={ma['utmosv2']:.3f} F={fe['utmosv2']:.3f}) "
            f"| WER={ov['wer']*100:5.1f}% (M={ma['wer']*100:4.1f}% F={fe['wer']*100:4.1f}%) "
            f"| tfl={ov['true_flutter']:.3f} | E1-4k={ov['E_1_4k']:.3f} E4-12k={ov['E_4_12k']:.3f} "
            f"| pk={ov['peak_max']:.2f} | Ag_p50={ag['p50']:.3f} cls={ag['closed_frac_lt01']:.2f}"
        )


if __name__ == "__main__":
    main()
