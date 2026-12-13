#!/usr/bin/env python3
"""Self-Contained Path A CHCV-SpkSmooth v7 + CHCF0003 Runtime for CHIMERA GUI & Voice-Clone Server.

100% faithful to CHIMERA's physical-modeling design (ZERO 513-bin colliding r_cpx, ZERO neural vocoder replacement):
  - Input: CHIMERA native physical vocal-tract rendered waveform (`chimera render daemon`, `CHCF0002` + optional `CHCF0003` `"post_override"`).
  - Stage 1: Unit-Sphere 226-Real-Speaker Strictly-Causal Smooth WOLA Cavity (`H+N` min-phase + 24-knot monotonic formant warp +
    `H1..H32` harmonic-index glottal filter + 32-band continuous all-pass + tri-harmonic warmth + phase-aligned 2-tap memory).
  - Stage 2: Strictly-Causal 31.5ms Pitch-Synchronous Gated WaveNet Glottal-Radiation Refiner (`c=96`, 12 layers, RMS-gated `scale=0.65`).
  - Enrollment: Zero-Shot (`<0.3s`) or FiLM-only `TZ` (`3,128` scalars, ~10s on GPU) strictly from user clips; saves compact ~25 KB speaker packs.
  - Inference: Single-pass streaming causal GPU pass (~50ms per sentence, >30x faster than real time!).
"""
from __future__ import annotations

import io
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from tts_losses import active_rms_normalize, load_mono, resample_audio

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "out/hill/voice-clone-v7-planA/models"
SPEAKER_DIR = REPO / "out/hill/voice-clone-v7-planA/speakers"
DEFAULT_CHCV_V7 = MODEL_DIR / "chcv_v7_last.pt"
DEFAULT_CHCF0003 = MODEL_DIR / "chcf0003_best.pt"

SR = 16000
N_FFT = 1024
HOP = 128
WIN = 512
N_BINS = N_FFT // 2 + 1
NB_FEAT = 64

BASES_48 = [
    "<unk>", "i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "ɚ", "ɝ",
    "aɪ", "aʊ", "ɔɪ", "ɐ", "p", "b", "t", "d", "k", "g", "ɡ", "tʃ", "dʒ", "f", "v",
    "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɫ", "ɹ", "w", "j", "ɾ", "ʔ", "_",
]
BASE_TO_ID = {p: i for i, p in enumerate(BASES_48)}
VOWEL_CHARS = set("iɪeɛæaɑɒɔoʊuʌəɚɝɨɐ")
TONE_MAP = {"Statement": 1, "Continuation": 2, "Flat": 3, "Question": 4, "Alternative": 5, "Exclamation": 6}

ANCHOR_TEXTS = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
]


def _strip_diac(ipa: str) -> str:
    return "".join(c for c in ipa if c not in "\u0318\u0319\u031d\u031e\u031f\u0320")


def _mel_hz(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _inv_mel_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def build_basis_gen(nb: int, f_lo: float, f_hi: float, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mel_c = np.linspace(_mel_hz(np.array([f_lo]))[0], _mel_hz(np.array([f_hi]))[0], nb)
    centers = _inv_mel_hz(mel_c)
    B = np.zeros((nb, len(freqs)), dtype=np.float32)
    for bi in range(nb):
        lo = centers[bi - 1] if bi > 0 else max(0.0, 2 * centers[0] - centers[1])
        hi = centers[bi + 1] if bi + 1 < nb else min(SR / 2.0, 2 * centers[-1] - centers[-2])
        c = centers[bi]
        up = (freqs >= lo) & (freqs <= c)
        dn = (freqs > c) & (freqs <= hi)
        if c > lo:
            B[bi, up] = (freqs[up] - lo) / (c - lo)
        if hi > c:
            B[bi, dn] = (hi - freqs[dn]) / (hi - c)
    B[0, freqs <= centers[0]] = 1.0
    B[-1, freqs >= centers[-1]] = 1.0
    B /= np.maximum(B.sum(axis=0, keepdims=True), 1e-6)
    W = B / np.maximum(B.sum(axis=1, keepdims=True), 1e-6)
    return B.astype(np.float32), W.astype(np.float32)


def build_smooth_freq_basis(nb: int, f_lo: float = 55.0, f_hi: float = 7700.0) -> torch.Tensor:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    mel_f = 2595.0 * np.log10(1.0 + freqs / 700.0)
    mel_c = np.linspace(2595.0 * np.log10(1.0 + f_lo / 700.0), 2595.0 * np.log10(1.0 + f_hi / 700.0), nb)
    dm = float(mel_c[1] - mel_c[0])
    sig = 0.85 * dm
    B = np.exp(-0.5 * ((mel_f[None, :] - mel_c[:, None]) / sig) ** 2)
    B /= np.maximum(B.sum(axis=0, keepdims=True), 1e-7)
    return torch.from_numpy(B.astype(np.float32))


def build_band_interp(n_src: int, n_dst: int) -> torch.Tensor:
    xs = np.linspace(0.0, n_src - 1.0, n_dst)
    M = np.zeros((n_src, n_dst), dtype=np.float32)
    for j, x in enumerate(xs):
        i0 = int(math.floor(x))
        i1 = min(n_src - 1, i0 + 1)
        a = float(x - i0)
        M[i0, j] += 1.0 - a
        M[i1, j] += a
    return torch.from_numpy(M)


def compute_ltas64(x16: np.ndarray, W_ana64: np.ndarray, win_np: np.ndarray) -> np.ndarray:
    pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_fr = (len(pad) - WIN) // HOP + 1
    fr = np.lib.stride_tricks.as_strided(pad, shape=(n_fr, WIN), strides=(pad.strides[0] * HOP, pad.strides[0]))
    pwr = (np.abs(np.fft.rfft(fr * win_np[None, :], n=N_FFT, axis=1)) ** 2).astype(np.float32)
    be = np.log(pwr @ W_ana64.T + 1e-7)
    e = np.mean(be, axis=1)
    mask = e > (np.percentile(e, 95) - 3.0)
    if np.sum(mask) < 4:
        mask = np.ones(n_fr, dtype=bool)
    v = be[mask].mean(axis=0)
    v = v - float(np.mean(v))
    return (v / max(float(np.std(v)), 1e-4)).astype(np.float32)


def extract_feat_159(
    x16: np.ndarray,
    W_ana64: np.ndarray,
    vc6: list[float],
    emo_id: int,
    spans: list[list[float]],
    win_np: np.ndarray,
) -> np.ndarray:
    pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_fr = (len(pad) - WIN) // HOP + 1
    fr = np.lib.stride_tricks.as_strided(pad, shape=(n_fr, WIN), strides=(pad.strides[0] * HOP, pad.strides[0]))
    pwr = (np.abs(np.fft.rfft(fr * win_np[None, :], n=N_FFT, axis=1)) ** 2).astype(np.float32)
    be = np.log(pwr @ W_ana64.T + 1e-7)
    d1 = np.zeros_like(be)
    d1[1:] = be[1:] - be[:-1]
    eng = np.log(np.mean(pwr, axis=1, keepdims=True) + 1e-8)
    lo = np.mean(pwr[:, 1:24], axis=1, keepdims=True) + 1e-8
    mid = np.mean(pwr[:, 24:128], axis=1, keepdims=True) + 1e-8
    hi = np.mean(pwr[:, 128:], axis=1, keepdims=True) + 1e-8
    tilt = np.log(hi / lo)
    flux = np.zeros((n_fr, 1), dtype=np.float32)
    flux[1:, 0] = np.sqrt(np.mean((be[1:] - be[:-1]) ** 2, axis=1) + 1e-8)
    voic = np.log((lo + mid) / (hi + 1e-6)) * 0.25
    vc = np.zeros(6, dtype=np.float32)
    for i in range(min(6, len(vc6))):
        vc[i] = float(vc6[i])
    vc_n = np.array([
        vc[0],
        (vc[1] - 150.0) / 60.0,
        (vc[2] - 1.0) * 3.0,
        (vc[3] - 1.0) * 3.0,
        (vc[4] - 0.76) * 4.0,
        (vc[5] - 0.08) * 10.0,
    ], dtype=np.float32)
    emo_oh = np.zeros(5, dtype=np.float32)
    if 0 <= emo_id < 5:
        emo_oh[emo_id] = 1.0
    txt = np.zeros((n_fr, 16), dtype=np.float32)
    if spans:
        ts = (np.arange(n_fr, dtype=np.float32) + 0.5) * (HOP / float(SR))
        for sp in spans:
            if len(sp) < 10:
                continue
            t0, t1, cl, str_v, pos_p, pos_u, dur_l, is_f, is_w, is_q = sp[:10]
            m = (ts >= t0) & (ts < t1)
            if not np.any(m):
                continue
            ci = int(max(0, min(7, round(cl))))
            txt[m, ci] = 1.0
            txt[m, 8] = float(str_v)
            txt[m, 9] = float(pos_p)
            txt[m, 10] = float(pos_u)
            txt[m, 11] = float(dur_l)
            txt[m, 12] = float(is_f)
            txt[m, 13] = float(is_w)
            txt[m, 14] = float(is_q)
            txt[m, 15] = np.clip((ts[m] - t0) / max(float(t1 - t0), 1e-3), 0.0, 1.0)
    stat = np.broadcast_to(np.concatenate([vc_n, emo_oh])[None, :], (n_fr, 11))
    feat = np.concatenate([be * 0.20, d1 * 0.50, eng * 0.25, tilt * 0.25, flux * 0.50, voic, stat, txt], axis=1).astype(np.float32)
    return feat.T


def compute_bases(x_pad: torch.Tensor, win_t: torch.Tensor):
    B, L = x_pad.shape
    rem = (HOP - ((L + WIN) % HOP)) % HOP
    xp = F.pad(x_pad, (WIN - HOP, WIN + rem))
    Z = torch.stft(xp, N_FFT, HOP, WIN, window=win_t, center=False, return_complex=True).transpose(1, 2)
    Z_prev = torch.zeros_like(Z)
    Z_prev[:, 1:] = Z[:, :-1]
    frames = xp.unfold(1, WIN, HOP)[:, : Z.shape[1], :] * win_t.view(1, 1, WIN)
    rms = torch.sqrt(frames.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    u = (frames / (rms * 2.5)).clamp(-2.0, 2.0)
    u2 = u * u
    u2 = u2 - u2.mean(dim=-1, keepdim=True)
    Z_even = torch.fft.rfft(u2 * (rms * 0.85) * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    Z_odd = torch.fft.rfft(torch.tanh(1.6 * u) * (rms * 0.85) * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    Z_cub = torch.fft.rfft((u * u * u - 1.5 * u) * (rms * 0.45) * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    return Z, Z_prev, Z_even, Z_odd, Z_cub, xp.shape[1]


def synth_waves(Z_out: torch.Tensor, win_t: torch.Tensor, lens: list[int]) -> list[torch.Tensor]:
    B, T, _ = Z_out.shape
    frames_t = torch.fft.irfft(Z_out, n=N_FFT, dim=-1)[:, :, :WIN] * win_t.view(1, 1, WIN)
    L_pad = (T - 1) * HOP + WIN
    out = F.fold(frames_t.transpose(1, 2), output_size=(1, L_pad), kernel_size=(1, WIN), stride=(1, HOP)).squeeze(1).squeeze(1)
    win_sq = win_t.pow(2).view(1, WIN, 1).expand(1, WIN, T)
    norm = F.fold(win_sq, output_size=(1, L_pad), kernel_size=(1, WIN), stride=(1, HOP)).squeeze(1).squeeze(1).clamp_min(1e-6)
    out = out / (norm * 0.5 * (WIN / HOP))
    out = out * (0.5 * (WIN / HOP))
    return [out[bi, WIN - HOP : WIN - HOP + lens[bi]] for bi in range(B)]


def min_phase_from_log_mag(lm: torch.Tensor) -> torch.Tensor:
    B, T, K = lm.shape
    full = torch.cat([lm, lm[:, :, 1:-1].flip(-1)], dim=-1)
    ceps = torch.fft.ifft(full, dim=-1).real
    w = torch.zeros(N_FFT, device=lm.device, dtype=lm.dtype)
    w[0] = 1.0
    w[1 : N_FFT // 2] = 2.0
    w[N_FFT // 2] = 1.0
    analytic = torch.fft.fft(ceps * w.view(1, 1, N_FFT), dim=-1)[:, :, :K]
    return torch.exp(torch.complex(analytic.real.clamp(-4.5, 4.5), analytic.imag))


def estimate_causal_f0_and_mask_batch(x_pad: torch.Tensor, f0_med_b: torch.Tensor, T_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    B, L = x_pad.shape
    dev = x_pad.device
    rem = (HOP - ((L + WIN) % HOP)) % HOP
    xp = F.pad(x_pad, (WIN - HOP, WIN + rem))
    frames = xp.unfold(1, WIN, HOP)[:, :T_out, :]
    T = frames.shape[1]
    ac_fft = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    ac = torch.fft.irfft(ac_fft.abs().pow(2), n=N_FFT, dim=-1)[:, :, :320]
    ac0 = ac[:, :, :1].clamp_min(1e-8)
    ac_n = ac / ac0
    f0_out = torch.empty((B, T), device=dev, dtype=torch.float32)
    for bi in range(B):
        fm = float(f0_med_b[bi].item())
        lo_lag = max(36, int(round(SR / min(420.0, fm * 1.90))))
        hi_lag = min(300, int(round(SR / max(58.0, fm * 0.55))))
        seg = ac_n[bi, :, lo_lag:hi_lag]
        pk_v, pk_i = seg.max(dim=-1)
        lags = (pk_i + lo_lag).float()
        f0_raw = SR / lags.clamp_min(1.0)
        f0_b = torch.where(pk_v > 0.25, f0_raw, torch.full_like(f0_raw, fm))
        f0_b = F.avg_pool1d(F.pad(f0_b.view(1, 1, T), (2, 0), mode="replicate"), kernel_size=3, stride=1).view(T)
        f0_out[bi] = f0_b
    freqs = torch.linspace(0.0, SR / 2.0, N_BINS, device=dev).view(1, 1, N_BINS)
    k_pos = freqs / f0_out.unsqueeze(-1).clamp_min(55.0)
    dist = torch.abs(k_pos - torch.round(k_pos))
    comb = torch.exp(-0.5 * (dist / 0.26).pow(2))
    hf_roll = torch.sigmoid((5200.0 - freqs) / 650.0)
    return f0_out, (comb * hf_roll).clamp(0.0, 1.0)


def compute_smooth_cepstral_env(Z_in: torch.Tensor, order: int = 24) -> torch.Tensor:
    lm = torch.log(Z_in.abs() + 1e-5)
    full = torch.cat([lm, lm[:, :, 1:-1].flip(-1)], dim=-1)
    ceps = torch.fft.ifft(full, dim=-1).real
    lifter = torch.zeros(N_FFT, device=lm.device, dtype=lm.dtype)
    lifter[0] = 1.0
    lifter[1 : order + 1] = 1.0
    lifter[N_FFT - order :] = 1.0
    return torch.fft.fft(ceps * lifter.view(1, 1, N_FFT), dim=-1).real[:, :, :N_BINS]


def apply_harmonic_index_filter(f0_hz: torch.Tensor, hg_32: torch.Tensor, hp_32: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k_cont = (freqs.view(1, 1, N_BINS) / f0_hz.unsqueeze(-1).clamp_min(55.0)) - 1.0
    valid = ((k_cont >= -0.5) & (k_cont <= 31.5)).float()
    k_cl = k_cont.clamp(0.0, 31.0 - 1e-4)
    i0 = k_cl.long()
    i1 = (i0 + 1).clamp_max(31)
    frac = k_cl - i0.float()
    g = (hg_32.gather(-1, i0) * (1.0 - frac) + hg_32.gather(-1, i1) * frac) * valid
    p = (hp_32.gather(-1, i0) * (1.0 - frac) + hp_32.gather(-1, i1) * frac) * valid
    return g, p


def apply_monotonic_formant_warp(log_env: torch.Tensor, wp_24: torch.Tensor, B24: torch.Tensor) -> torch.Tensor:
    df_rel = 0.085 * torch.tanh(torch.matmul(wp_24, B24) / 0.085)
    bins = torch.arange(N_BINS, device=log_env.device, dtype=log_env.dtype).view(1, 1, N_BINS)
    end_taper = torch.sigmoid((bins - 6.0) / 3.0) * torch.sigmoid((440.0 - bins) / 24.0)
    w_bins = (bins + df_rel * bins * end_taper).clamp(0.0, float(N_BINS - 1) - 1e-4)
    i0 = w_bins.long()
    i1 = (i0 + 1).clamp_max(N_BINS - 1)
    frac = w_bins - i0.float()
    return ((log_env.gather(-1, i0) * (1.0 - frac) + log_env.gather(-1, i1) * frac) - log_env).clamp(-1.35, 1.35)


class CausalFiLMDwBlock(nn.Module):
    def __init__(self, d: int, spk_d: int, k: int = 5, dil: int = 1, drop: float = 0.04):
        super().__init__()
        self.pad = (k - 1) * dil
        self.dw = nn.Conv1d(d, d, k, dilation=dil, groups=d)
        self.ln = nn.LayerNorm(d)
        self.film = nn.Linear(spk_d, 2 * d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.dw(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2))
        g, b = self.film(c_spk).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.drop(self.pw2(u * torch.sigmoid(v)))


class CausalGlottalWaveNetRefiner(nn.Module):
    def __init__(
        self,
        spk_d: int = 192,
        h_dim: int = 416,
        c: int = 96,
        dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32),
        scale: float = 0.65,
    ):
        super().__init__()
        self.c = c
        self.dils = dils
        self.n_layers = len(dils)
        self.scale = scale
        self.inp = nn.Conv1d(9, c, kernel_size=5, padding=0)
        self.hc_proj = nn.Linear(h_dim, c)
        self.spk_films = nn.ModuleList([nn.Linear(spk_d, 2 * c) for _ in dils])
        self.dws = nn.ModuleList([nn.Conv1d(c, c, kernel_size=5, dilation=d, groups=c, padding=0) for d in dils])
        self.pw_fg = nn.ModuleList([nn.Conv1d(c, 2 * c, kernel_size=1) for _ in dils])
        self.pw_res = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in dils])
        self.pw_skip = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in dils])
        self.out1 = nn.Conv1d(c, c, kernel_size=1)
        self.out2 = nn.Conv1d(c, 1, kernel_size=1)
        nn.init.zeros_(self.out2.weight)
        nn.init.zeros_(self.out2.bias)

    def forward(
        self,
        ws: list[torch.Tensor],
        hc: torch.Tensor,
        c_spk: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        lens: list[int],
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B, L_max = len(ws), max(lens)
        dev = hc.device
        w_bat = torch.zeros((B, 1, L_max), device=dev, dtype=torch.float32)
        for bi, w in enumerate(ws):
            w_bat[bi, 0, : lens[bi]] = w
        w_prev = F.pad(w_bat[:, :, :-1], (1, 0))
        w_pre = w_bat - 0.95 * w_prev
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=L_max, mode="linear", align_corners=False)
        vc_up = F.interpolate(voic_w.transpose(1, 2), size=L_max, mode="linear", align_corners=False).clamp(0.0, 1.0)
        dphi = (2.0 * math.pi / float(SR)) * f0_up.clamp(50.0, 480.0)
        phi = torch.cumsum(dphi, dim=-1)
        harm_feats = torch.cat([
            torch.sin(phi) * vc_up, torch.cos(phi) * vc_up,
            torch.sin(2.0 * phi) * vc_up, torch.cos(2.0 * phi) * vc_up,
            torch.sin(3.0 * phi) * vc_up, torch.cos(3.0 * phi) * vc_up,
        ], dim=1)
        x_in = torch.cat([w_bat, w_pre, harm_feats, vc_up], dim=1)
        local_rms = torch.sqrt(F.avg_pool1d(F.pad(w_bat.pow(2), (255, 0)), kernel_size=256, stride=1) + 1e-10)
        env_gate = (local_rms / 0.012).clamp(0.0, 1.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hc_up = F.interpolate(self.hc_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            h = F.silu(self.inp(F.pad(x_in, (4, 0))) + 0.40 * hc_up)
            skip_sum = torch.zeros_like(h)
            for li, d in enumerate(self.dils):
                u = self.dws[li](F.pad(h, (4 * d, 0)))
                film = self.spk_films[li](c_spk) + (d_wn_film[li] if d_wn_film is not None else 0.0)
                gam, bet = film.chunk(2, dim=-1)
                u = u * (1.0 + 0.50 * torch.tanh(gam).unsqueeze(-1)) + 0.45 * torch.tanh(bet).unsqueeze(-1)
                f_act, g_act = self.pw_fg[li](u).chunk(2, dim=1)
                z = torch.tanh(f_act) * torch.sigmoid(g_act)
                h = h + 0.50 * self.pw_res[li](z)
                skip_sum = skip_sum + self.pw_skip[li](z)
            s_out = F.silu(skip_sum * (1.0 / math.sqrt(self.n_layers)))
            res_raw = self.out2(F.silu(self.out1(s_out))).float()

        res = env_gate * (self.scale * torch.tanh(res_raw))
        return [ws[bi] + res[bi, 0, : lens[bi]] for bi in range(B)], 0.015 * res.pow(2).mean()


class CHCVSpkSmoothV7(nn.Module):
    def __init__(
        self,
        B24: torch.Tensor,
        B32: torch.Tensor,
        B64: torch.Tensor,
        B128: torch.Tensor,
        d: int = 256,
        spk_d: int = 192,
        h_dim: int = 416,
        wn_c: int = 96,
        wn_scale: float = 0.65,
    ):
        super().__init__()
        self.d = d
        self.spk_d = spk_d
        self.h_dim = h_dim
        self.wn_c = wn_c
        self.wn_scale = wn_scale
        self.register_buffer("B24", B24)
        self.register_buffer("B32", B32)
        self.register_buffer("B64", B64)
        self.register_buffer("B128", B128)
        self.register_buffer("I32_128", build_band_interp(32, 128))
        self.register_buffer("I16_64", build_band_interp(16, 64))
        self.register_buffer("I16_32", build_band_interp(16, 32))
        self.register_buffer("I8_24", build_band_interp(8, 24))
        freqs = torch.linspace(0.0, SR / 2.0, N_BINS)
        self.register_buffer("freqs", freqs)
        self.register_buffer("hf_taper", torch.sigmoid((5800.0 - freqs) / 500.0).view(1, 1, N_BINS))
        self.register_buffer("ap_taper", (torch.sigmoid((freqs - 90.0) / 40.0) * torch.sigmoid((6500.0 - freqs) / 450.0)).view(1, 1, N_BINS))
        ang1 = 2.0 * math.pi * torch.arange(N_BINS, dtype=torch.float32) * (HOP / float(N_FFT))
        self.register_buffer("phase_adv1", torch.complex(torch.cos(ang1), torch.sin(ang1)).view(1, 1, N_BINS))
        self.register_buffer("phase_adv2", torch.complex(torch.cos(2.0 * ang1), torch.sin(2.0 * ang1)).view(1, 1, N_BINS))

        self.spk_net = nn.Sequential(
            nn.Linear(256 + 192 + 64 + 3, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(384, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.5))
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(159 + 64, d)
        self.blocks = nn.ModuleList([CausalFiLMDwBlock(d, spk_d, k=5, dil=dil, drop=0.04) for dil in (1, 2, 4, 8, 16)])
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(d)
        self.phon_proj = nn.Linear(d, h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)
        self.out_dim = 632
        self.head_smooth = nn.Linear(h_dim, self.out_dim)
        self.spk_lti = nn.Linear(spk_d, self.out_dim)
        self.wave_refiner = CausalGlottalWaveNetRefiner(spk_d=spk_d, h_dim=h_dim, c=wn_c, scale=wn_scale)

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        if delta_z is not None:
            c = c + delta_z
        return self.spk_scale.clamp(1.5, 9.0) * F.normalize(c, dim=-1)

    def forward_waves(
        self,
        feat_bct: torch.Tensor,
        bases: tuple[torch.Tensor, ...],
        c_spk: torch.Tensor,
        win_t: torch.Tensor,
        lens: list[int],
        f0_hz: torch.Tensor,
        comb_mask: torch.Tensor,
        log_env: torch.Tensor,
        lti_bias: torch.Tensor | None = None,
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        Z_in, Z_prev, Z_even, Z_odd, Z_cub, _ = bases
        Z_prev2 = torch.zeros_like(Z_in)
        Z_prev2[:, 2:] = Z_in[:, :-2]
        Z_prev_al = Z_prev * self.phase_adv1
        Z_prev2_al = Z_prev2 * self.phase_adv2

        B, _, T = feat_bct.shape
        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_bct.transpose(1, 2), c_in], dim=-1)))
        for blk in self.blocks:
            x = blk(x, c_spk)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.gru(x)
        h = F.silu(self.out_ln(x + g_out))
        sg = self.spk_gate(c_spk)
        ss = self.spk_shift(c_spk)
        hc = F.silu(self.phon_proj(h) * (1.0 + torch.tanh(sg).unsqueeze(1)) + 0.5 * ss.unsqueeze(1))

        raw = self.head_smooth(hc) + self.spk_lti(c_spk).unsqueeze(1)
        if lti_bias is not None:
            raw = raw + lti_bias.unsqueeze(1)

        voic_ac = torch.sigmoid((feat_bct[:, 131, :] + 0.10) * 3.2)
        voic_ph = (feat_bct[:, 143, :] + 0.85 * feat_bct[:, 144, :] - 0.9 * feat_bct[:, 145, :]).clamp(0.0, 1.0)
        voic_w = (0.55 * voic_ac + 0.45 * voic_ph).clamp(0.0, 1.0).unsqueeze(-1)

        lg_H = 1.90 * torch.tanh(raw[:, :, :128] / 1.90)
        lg_N = 1.20 * torch.tanh(raw[:, :, 128:192] / 1.20)
        ev_b = 0.54 * torch.tanh(raw[:, :, 192:256] / 0.54)
        od_b = 0.54 * torch.tanh(raw[:, :, 256:320] / 0.54)
        cb_b = 0.38 * torch.tanh(raw[:, :, 320:384] / 0.38)
        t1_b = 0.38 * torch.tanh(raw[:, :, 384:448] / 0.38)
        t2_b = 0.24 * torch.tanh(raw[:, :, 448:512] / 0.24)
        ap_32 = 1.25 * torch.tanh(raw[:, :, 512:544] / 1.25)
        hg_32 = 1.15 * torch.tanh(raw[:, :, 544:576] / 1.15)
        hp_32 = 1.10 * torch.tanh(raw[:, :, 576:608] / 1.10)
        hp_32 = torch.cat([torch.zeros_like(hp_32[:, :, :1]), hp_32[:, :, 1:]], dim=-1)
        wp_24 = raw[:, :, 608:632]

        warp_lm = apply_monotonic_formant_warp(log_env, wp_24, self.B24) * voic_w
        ho_lm, ho_ph = apply_harmonic_index_filter(f0_hz, hg_32, hp_32, self.freqs)
        ap_ph = torch.matmul(ap_32, self.B32) * self.ap_taper * voic_w

        M_H = comb_mask * voic_w
        Z_H = M_H * Z_in
        Z_N = (1.0 - M_H) * Z_in
        lm_H = torch.matmul(lg_H, self.B128) + warp_lm + ho_lm
        lm_N = torch.matmul(lg_N, self.B64)
        H_ph = ap_ph + ho_ph * voic_w
        H_rot = torch.complex(torch.cos(H_ph), torch.sin(H_ph))
        Z_out = Z_H * min_phase_from_log_mag(lm_H) * H_rot + Z_N * min_phase_from_log_mag(lm_N)

        fr_rms = torch.sqrt(Z_in.abs().pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        act_gate = (fr_rms / 0.005).clamp(0.0, 1.0)
        harm_gate = (act_gate * (0.15 + 0.85 * voic_w)) * self.hf_taper
        tap_gate = (act_gate * (0.35 + 0.65 * voic_w)) * self.hf_taper

        Z_out = Z_out + harm_gate * (
            torch.matmul(ev_b, self.B64) * Z_even
            + torch.matmul(od_b, self.B64) * Z_odd
            + torch.matmul(cb_b, self.B64) * Z_cub
        )
        Z_out = Z_out + tap_gate * (
            torch.matmul(t1_b, self.B64) * Z_prev_al
            + torch.matmul(t2_b, self.B64) * Z_prev2_al
        )

        ws = synth_waves(Z_out, win_t, lens)
        ws, res_reg = self.wave_refiner(ws, hc, c_spk, f0_hz, voic_w, lens, d_wn_film=d_wn_film)
        reg = (
            res_reg
            + 0.014 * (lg_H[:, :, 1:] - lg_H[:, :, :-1]).pow(2).mean()
            + 0.018 * (lg_N[:, :, 1:] - lg_N[:, :, :-1]).pow(2).mean()
            + 0.012 * ((lg_H[:, 1:] - lg_H[:, :-1]).pow(2).mean() + (ap_32[:, 1:] - ap_32[:, :-1]).pow(2).mean())
        )
        return Z_out, ws, reg


class _PeriodDisc(nn.Module):
    def __init__(self, p: int):
        super().__init__()
        self.p = p
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(32, 64, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(64, 128, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(256, 256, (3, 1), (1, 1), padding=(1, 0))),
        ])
        self.post = weight_norm(nn.Conv2d(256, 1, (3, 1), (1, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        b, t = x.shape
        if t % self.p != 0:
            x = F.pad(x, (0, self.p - (t % self.p)), "reflect")
        x = x.view(b, 1, x.shape[1] // self.p, self.p)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
        return self.post(x).flatten(1)


class MultiPeriodDisc(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([_PeriodDisc(p) for p in periods])

    def forward(self, y_hat: torch.Tensor) -> list[torch.Tensor]:
        return [d(y_hat) for d in self.discs]


class _SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft; self.hop = hop; self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, 32, (3, 9), (1, 1), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 3), (1, 1), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(32, 1, (3, 3), (1, 1), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        s = torch.stft(x, self.n_fft, self.hop, self.win, window=self.window, return_complex=True).abs().unsqueeze(1)
        for c in self.convs:
            s = F.leaky_relu(c(s), 0.1)
        return self.post(s).flatten(1)


class MultiResSpecDisc(nn.Module):
    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList([_SpecDisc(512, 128, 512), _SpecDisc(1024, 256, 1024), _SpecDisc(2048, 512, 2048)])

    def forward(self, y_hat: torch.Tensor) -> list[torch.Tensor]:
        return [d(y_hat) for d in self.discs]


class SpkFiLMConvBlock(nn.Module):
    def __init__(self, d: int, spk_d: int, k: int = 5, drop: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.film = nn.Linear(spk_d, 2 * d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.ln(x).transpose(1, 2)).transpose(1, 2)
        g, b = self.film(c_spk).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.drop(self.pw2(u * torch.sigmoid(v)))


class CHCF0003FrontEnd(nn.Module):
    def __init__(self, d: int = 192, spk_d: int = 128):
        super().__init__()
        self.d = d; self.spk_d = spk_d
        self.emb_ipa = nn.Embedding(48, 48)
        self.emb_st = nn.Embedding(4, 8)
        self.emb_tn = nn.Embedding(8, 8)
        self.emb_pr = nn.Embedding(6, 8)
        self.spk_net = nn.Sequential(
            nn.Linear(515, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(256, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.0))
        self.spk_in = nn.Linear(spk_d, 48)
        self.inp = nn.Linear(48 + 8 + 8 + 8 + 12 + 48, d)
        self.blocks = nn.ModuleList([SpkFiLMConvBlock(d, spk_d, k=5, drop=0.08) for _ in range(3)])
        self.bigru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.08)
        self.out_ln = nn.LayerNorm(d)
        self.spk_gate = nn.Linear(spk_d, d)
        self.spk_shift = nn.Linear(spk_d, d)
        self.head_dur = nn.Linear(d, 1)
        self.head_f0 = nn.Linear(d, 3)
        self.head_br = nn.Linear(d, 1)
        self.head_src = nn.Linear(d, 3)
        self.head_fmt = nn.Linear(d, 2)

    def encode_spk(self, cond515: torch.Tensor) -> torch.Tensor:
        return self.spk_scale.clamp(1.0, 8.0) * F.normalize(self.spk_net(cond515), dim=-1)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor, c_spk: torch.Tensor) -> dict[str, torch.Tensor]:
        B, N, _ = cat.shape
        e = torch.cat([
            self.emb_ipa(cat[:, :, 0].clamp(0, 47)),
            self.emb_st(cat[:, :, 1].clamp(0, 3)),
            self.emb_tn(cat[:, :, 2].clamp(0, 7)),
            self.emb_pr(cat[:, :, 3].clamp(0, 5)),
            cont,
            F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, N, 48),
        ], dim=-1)
        x = F.silu(self.inp(e))
        for blk in self.blocks:
            x = blk(x, c_spk)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.bigru(x)
        h = F.silu(self.out_ln(x + g_out))
        hc = F.silu(h * (1.0 + torch.tanh(self.spk_gate(c_spk)).unsqueeze(1)) + 0.5 * self.spk_shift(c_spk).unsqueeze(1))
        src_r = self.head_src(hc)
        return {
            "dur": 0.34 * torch.tanh(self.head_dur(hc).squeeze(-1) / 0.34),
            "f0": 4.2 * torch.tanh(self.head_f0(hc) / 4.2),
            "br": 0.30 * torch.tanh(self.head_br(hc).squeeze(-1) / 0.30),
            "src": torch.stack([
                0.095 * torch.tanh(src_r[:, :, 0] / 0.095),
                0.24 * torch.tanh(src_r[:, :, 1] / 0.24),
                0.026 * torch.sigmoid(src_r[:, :, 2] - 2.0),
            ], dim=-1),
            "fmt": 1.25 * torch.tanh(self.head_fmt(hc) / 1.25),
        }


def encode_plan_features_infer(pi: dict[str, Any], sex: str, f0_med: float) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    segs = pi.get("segments", [])
    phrases = pi.get("phrases", [])
    f0_frames = np.asarray(pi.get("f0Frames", []), dtype=np.float32)
    N = len(segs)
    stress_a = np.zeros(N, dtype=np.int64)
    tone_a = np.ones(N, dtype=np.int64)
    word_end_a = np.zeros(N, dtype=np.float32)
    pitch_role_a = np.zeros(N, dtype=np.int64)
    pos_in_ph = np.zeros(N, dtype=np.float32)
    si = 0
    for ph in phrases:
        tn = TONE_MAP.get(str(ph.get("intonation", "Statement")), 1)
        ph_segs = ph.get("segments", [])
        n_ps = max(1, len(ph_segs))
        for k, ps in enumerate(ph_segs):
            if si >= N:
                break
            st = int(ps.get("stress") or 0)
            we = 1.0 if ps.get("wordEnd", False) else 0.0
            pr = int(ps.get("pitchRole") or 0)
            ipa_c = _strip_diac(str(ps.get("ipa", "")))
            is_diph = (si + 1 < N) and (len(ipa_c) >= 2 and ipa_c[:2] in ("aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ"))
            for step_i in ([si, si + 1] if is_diph else [si]):
                stress_a[step_i] = min(3, max(0, st))
                tone_a[step_i] = tn
                word_end_a[step_i] = we if (not is_diph or step_i == si + 1) else 0.0
                pitch_role_a[step_i] = min(4, max(0, pr))
                pos_in_ph[step_i] = float(k) / float(max(1, n_ps - 1))
            si += 2 if is_diph else 1
    ipa_ids = np.zeros(N, dtype=np.int64)
    is_vowel = np.zeros(N, dtype=np.float32)
    base_dur = np.zeros(N, dtype=np.float32)
    base_f0_st = np.zeros((N, 3), dtype=np.float32)
    t0_a = np.zeros(N, dtype=np.float32)
    t1_a = np.zeros(N, dtype=np.float32)
    for i, seg in enumerate(segs):
        t0, t1 = float(seg["t0"]), float(seg["t1"])
        t0_a[i] = t0; t1_a[i] = t1
        base_dur[i] = max(0.015, t1 - t0)
        ipa = _strip_diac(str(seg.get("ipa", "")))
        ipa_ids[i] = BASE_TO_ID.get(ipa, 0)
        is_vowel[i] = 1.0 if (ipa and ipa[0] in VOWEL_CHARS) else 0.0
        for ki, frac in enumerate((0.15, 0.50, 0.85)):
            tm = t0 + frac * (t1 - t0)
            fi = int(np.clip(round(tm * 100.0), 0, max(0, len(f0_frames) - 1)))
            fv = float(f0_frames[fi]) if len(f0_frames) > 0 else f0_med
            base_f0_st[i, ki] = 12.0 * math.log2(max(fv, 50.0) / max(f0_med, 50.0))
    pos_utt = np.linspace(0.0, 1.0, N, dtype=np.float32)
    sex_f = np.full(N, 1.0 if sex == "female" else -1.0, dtype=np.float32)
    cont = np.stack([
        is_vowel, word_end_a, pos_in_ph, pos_utt,
        np.log(np.maximum(base_dur, 0.015) / 0.08),
        base_f0_st[:, 0] / 4.0, base_f0_st[:, 1] / 4.0, base_f0_st[:, 2] / 4.0,
        sex_f,
        (t0_a / max(float(pi.get("end", 1.0)), 0.2)),
        ((t1_a - t0_a) / max(float(pi.get("end", 1.0)), 0.2)),
        np.clip((f0_med - 150.0) / 60.0, -1.5, 2.5) * np.ones(N, dtype=np.float32),
    ], axis=-1).astype(np.float32)
    cat = np.stack([ipa_ids, stress_a, tone_a, pitch_role_a], axis=-1).astype(np.int64)
    return torch.from_numpy(cat).unsqueeze(0), torch.from_numpy(cont).unsqueeze(0), [bool(v > 0.5) for v in is_vowel]


def chcf0003_to_post_override(preds: dict[str, torch.Tensor], pi: dict[str, Any], is_v_list: list[bool]) -> dict[str, Any]:
    segs = pi.get("segments", [])
    N = len(segs)
    if N == 0:
        return {}
    dur_p = preds["dur"][0].detach().cpu().numpy().astype(np.float64)
    br_p = preds["br"][0].detach().cpu().numpy().astype(np.float64)
    src_p = preds["src"][0].detach().cpu().numpy().astype(np.float64)
    fmt_p = preds["fmt"][0].detach().cpu().numpy().astype(np.float64)
    dur_p = dur_p - float(np.mean(dur_p))
    br_p = br_p - float(np.mean(br_p))
    seg_dur_muls = [round(float(np.clip(math.exp(0.65 * dur_p[i]), 0.74, 1.35)), 4) for i in range(N)]
    wt0s, wt1s = [], []
    cur_o, cur_n = 0.0, 0.0
    for i, seg in enumerate(segs):
        t0, t1 = max(float(seg["t0"]), cur_o), max(float(seg["t1"]), float(seg["t0"]))
        if t0 > cur_o:
            cur_n += (t0 - cur_o); cur_o = t0
        nt0 = cur_n
        cur_n += (t1 - cur_o) * seg_dur_muls[i]; cur_o = t1
        wt0s.append(nt0); wt1s.append(cur_n)
    ov: dict[str, Any] = {"segDurMuls": seg_dur_muls}
    breath_mul_spans, src_spans, seg_splines = [], [], []
    for i in range(N):
        wt0, wt1 = wt0s[i], wt1s[i]
        if wt1 <= wt0 + 0.012:
            continue
        if abs(br_p[i]) > 0.02:
            breath_mul_spans.append([round(wt0, 4), round(wt1, 4), round(float(np.clip(math.exp(0.65 * br_p[i]), 0.78, 1.28)), 4)])
        if is_v_list[i]:
            src_spans.append([
                round(wt0, 4), round(wt1, 4),
                round(float(np.clip(0.80 * src_p[i, 0], -0.11, 0.11)), 4),
                round(float(np.clip(0.80 * src_p[i, 1], -0.26, 0.26)), 4),
                round(float(np.clip(0.80 * src_p[i, 2], 0.0, 0.028)), 4),
            ])
            df1, df2 = float(fmt_p[i, 0]), float(fmt_p[i, 1])
            d_tbx = float(np.clip(0.70 * (0.11 * df2 - 0.03 * df1), -0.18, 0.18))
            d_tby = float(np.clip(0.70 * (-0.11 * df1 + 0.05 * df2), -0.18, 0.18))
            d_jaw = float(np.clip(0.70 * (0.11 * df1), -0.16, 0.16))
            if abs(d_tbx) + abs(d_tby) + abs(d_jaw) > 0.015:
                d_mid = [round(d_tbx, 4), round(d_tby, 4), round(d_jaw, 4), 0.0, 0.0, 0.0, 0.0, 0.0]
                d_ed = [round(0.45 * v, 4) for v in d_mid]
                seg_splines.append({"segIdx": i, "dOn": d_ed, "dMid": d_mid, "dOff": d_ed})
    if breath_mul_spans: ov["breathMulSpans"] = breath_mul_spans
    if src_spans: ov["srcSpans"] = src_spans
    if seg_splines: ov["segSplines"] = seg_splines
    return ov


class CHCVv7CloneRuntime:
    """Live Path A CHCV-SpkSmooth v7 + CHCF0003 inference & fast TZ enrollment engine."""

    def __init__(
        self,
        sv_model: Any,
        ec2_model: Any,
        device: str = "cuda",
        chcv_path: Path = DEFAULT_CHCV_V7,
        chcf_path: Path = DEFAULT_CHCF0003,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sv_model = sv_model
        self.ec2_model = ec2_model
        self.chcv_path = Path(chcv_path)
        self.chcf_path = Path(chcf_path)
        self.ready = False
        self.mod: CHCVSpkSmoothV7 | None = None
        self.mpd: MultiPeriodDisc | None = None
        self.mrd: MultiResSpecDisc | None = None
        self.fe_mod: CHCF0003FrontEnd | None = None
        self.speakers: dict[str, dict[str, Any]] = {}

        self.win_np = np.sin(math.pi * (np.arange(WIN, dtype=np.float64) + 0.5) / WIN).astype(np.float32)
        self.win_t = torch.from_numpy(self.win_np).to(self.device)
        freqs_np = np.fft.rfftfreq(N_FFT, 1.0 / SR)
        _, self.W_ana64 = build_basis_gen(NB_FEAT, 55.0, 7700.0, freqs_np)
        SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
        self._load_models()
        self._load_cached_speakers()

    def _load_models(self) -> None:
        if not self.chcv_path.exists():
            print(f"[CHCV-v7] Checkpoint not found at {self.chcv_path}; Path A runtime disabled.", flush=True)
            return
        ck = torch.load(str(self.chcv_path), map_location=self.device, weights_only=False)
        B24 = build_smooth_freq_basis(24).to(self.device)
        B32 = build_smooth_freq_basis(32).to(self.device)
        B64 = build_smooth_freq_basis(64).to(self.device)
        B128 = build_smooth_freq_basis(128).to(self.device)
        self.mod = CHCVSpkSmoothV7(
            B24, B32, B64, B128,
            d=int(ck.get("d", 256)),
            spk_d=int(ck.get("spk_d", 192)),
            h_dim=int(ck.get("h_dim", 416)),
            wn_c=int(ck.get("wn_c", 96)),
            wn_scale=float(ck.get("wn_scale", 0.65)),
        ).to(self.device)
        self.mod.load_state_dict(ck["mod"])
        self.mod.eval()
        for p in self.mod.parameters():
            p.requires_grad_(False)
        if "mpd" in ck and "mrd" in ck:
            self.mpd = MultiPeriodDisc().to(self.device)
            self.mrd = MultiResSpecDisc().to(self.device)
            self.mpd.load_state_dict(ck["mpd"]); self.mpd.eval()
            self.mrd.load_state_dict(ck["mrd"]); self.mrd.eval()
            for m in (self.mpd, self.mrd):
                for p in m.parameters():
                    p.requires_grad_(False)
        if self.chcf_path.exists():
            ckf = torch.load(str(self.chcf_path), map_location=self.device, weights_only=False)
            self.fe_mod = CHCF0003FrontEnd(d=int(ckf.get("d", 192)), spk_d=int(ckf.get("spk_d", 128))).to(self.device)
            self.fe_mod.load_state_dict(ckf["mod"]); self.fe_mod.eval()
            for p in self.fe_mod.parameters():
                p.requires_grad_(False)
        self.ready = True
        print(f"[CHCV-v7] Loaded Path A CHCV-v7 ({self.chcv_path.name}, CHCF0003={self.fe_mod is not None}) on {self.device}", flush=True)

    def _load_cached_speakers(self) -> None:
        if not SPEAKER_DIR.exists():
            return
        for p in sorted(SPEAKER_DIR.glob("*.pt")):
            try:
                sp = torch.load(str(p), map_location="cpu", weights_only=False)
                vid = str(sp.get("voice_id", p.stem))
                self.speakers[vid] = sp
            except Exception:
                continue
        if self.speakers:
            print(f"[CHCV-v7] Loaded {len(self.speakers)} cached speaker packs: {sorted(self.speakers.keys())}", flush=True)

    def _embed_waves(self, waves_16k: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        lens = [int(w.numel()) for w in waves_16k]
        bat = torch.zeros((len(waves_16k), max(lens)), device=self.device)
        for bi, w in enumerate(waves_16k):
            bat[bi, : lens[bi]] = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            sv = self.sv_model(bat, lengths=lens).float()
        ecs = [F.normalize(self.ec2_model(bat[bi : bi + 1, : lens[bi]]).float(), dim=-1) for bi in range(len(waves_16k))]
        return sv, torch.cat(ecs, dim=0)

    def _render_batch_tensors(
        self,
        daemon: PersistentRenderDaemon,
        texts: list[str],
        sex: str,
        f0_hz: float,
        f0_gain: float,
        rate: float,
        enr_sv: torch.Tensor,
        enr_ec: torch.Tensor,
        enr_lt: torch.Tensor,
        syn_lt_override: torch.Tensor | None = None,
        use_chcf0003: bool = False,
        cond515_for_fe: torch.Tensor | None = None,
    ):
        body = {"female": 1.0, "child": 0.0} if sex == "female" else {"female": 0.0, "child": 0.0}
        prof = {"f0Hz": float(f0_hz), "f0Gain": float(f0_gain), "rate": float(rate)}
        with tempfile.TemporaryDirectory(prefix="chcv7_rnd_") as td:
            td_p = Path(td)
            plans = [{"id": f"u{i}", "text": tx, "body": body, "f0_hz": float(f0_hz), "rate": float(rate)} for i, tx in enumerate(texts)]
            daemon.clear()
            daemon.plan(plans)
            jobs = []
            if use_chcf0003 and self.fe_mod is not None and cond515_for_fe is not None:
                pis = daemon._call({"cmd": "plan_info", "plans": plans})["items"]
                for i, pi in enumerate(pis):
                    cat, cont, is_v = encode_plan_features_infer(pi, sex, f0_hz)
                    with torch.no_grad():
                        c_fe = self.fe_mod.encode_spk(cond515_for_fe.to(self.device))
                        pr_out = self.fe_mod(cat.to(self.device), cont.to(self.device), c_fe)
                    ov = chcf0003_to_post_override(pr_out, pi, is_v)
                    jobs.append({"stem": f"u{i}", "plan_id": f"u{i}", "profile": prof, "post_override": ov})
            else:
                jobs = [{"stem": f"u{i}", "plan_id": f"u{i}", "profile": prof} for i in range(len(texts))]
            daemon._call({"cmd": "render", "out_dir": str(td_p), "jobs": jobs, "disable_cavity": False, "save_meta_json": True})
            xs, fts, lens, s_lts = [], [], [], []
            for i in range(len(texts)):
                x, sr = load_mono(td_p / f"u{i}.wav")
                x16 = active_rms_normalize(resample_audio(x, sr, SR), SR).astype(np.float32)
                mp = td_p / f"u{i}.cavmeta.json"
                meta = json.loads(mp.read_text()) if mp.exists() else {}
                vc6 = meta.get("voiceCond", [1.0 if sex == "female" else -1.0, float(f0_hz), 1.0, 1.0, 0.76, 0.08])
                ft = extract_feat_159(x16, self.W_ana64, vc6, 0, meta.get("cavitySpans", []), self.win_np)
                xs.append(torch.from_numpy(x16))
                fts.append(torch.from_numpy(ft))
                lens.append(len(x16))
                s_lts.append(compute_ltas64(x16, self.W_ana64, self.win_np))
        B = len(xs)
        syn_lt = syn_lt_override if syn_lt_override is not None else torch.from_numpy(np.mean(s_lts, axis=0)).to(self.device)
        x_pad = torch.zeros((B, max(lens)), device=self.device)
        for bi, t in enumerate(xs):
            x_pad[bi, : lens[bi]] = t.to(self.device)
        bases = compute_bases(x_pad, self.win_t)
        T = bases[0].shape[1]
        feat_b = torch.zeros((B, 159, T), device=self.device)
        for bi, f in enumerate(fts):
            tm = min(T, f.shape[1])
            feat_b[bi, :, :tm] = f[:, :tm].to(self.device)
        ldiff = (enr_lt - syn_lt) * 5.0
        pvec = torch.tensor(
            [math.log2(max(f0_hz, 50.0) / 150.0), (f0_gain - 0.9) / 0.3, (rate - 1.0) / 0.15],
            dtype=torch.float32, device=self.device,
        )
        cond1 = torch.cat([enr_sv * 16.0, enr_ec * 14.0, ldiff, pvec], dim=0)
        spk_b = cond1.unsqueeze(0).expand(B, -1)
        f0_med_b = torch.full((B,), float(f0_hz), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            f0_hz_t, comb_mask = estimate_causal_f0_and_mask_batch(x_pad, f0_med_b, T)
            log_env = compute_smooth_cepstral_env(bases[0])
        return feat_b, bases, spk_b, f0_hz_t, comb_mask, log_env, lens, syn_lt, cond1

    def enroll_speaker(
        self,
        voice_id: str,
        wav_paths: list[Path],
        daemon: PersistentRenderDaemon,
        sex: str,
        f0_hz: float,
        f0_gain: float = 0.95,
        rate: float = 1.0,
        run_tz: bool = True,
        tz_steps: int = 45,
        anchor_texts: list[str] | None = None,
    ) -> dict[str, Any]:
        assert self.ready and self.mod is not None
        t0 = time.time()
        svs, ecs, lts = [], [], []
        for p in wav_paths[:6]:
            x, sr = load_mono(p)
            x16 = active_rms_normalize(resample_audio(x, sr, SR), SR).astype(np.float32)
            t = torch.from_numpy(x16).to(self.device)
            with torch.no_grad():
                sv1, ec1 = self._embed_waves([t])
            svs.append(sv1.squeeze(0)); ecs.append(ec1.squeeze(0))
            lts.append(compute_ltas64(x16, self.W_ana64, self.win_np))
        enr_sv = F.normalize(torch.stack(svs).mean(0), dim=-1)
        enr_ec = F.normalize(torch.stack(ecs).mean(0), dim=-1)
        enr_lt = torch.from_numpy(np.mean(lts, axis=0)).to(self.device)

        txs = anchor_texts or ANCHOR_TEXTS
        ft_e, bs_e, sp_e, f0_e, cb_e, ev_e, ls_e, syn_lt, cond1 = self._render_batch_tensors(
            daemon, txs, sex, f0_hz, f0_gain, rate, enr_sv, enr_ec, enr_lt,
        )

        dz_out = None
        ltb_out = None
        dwn_out = None
        tz_sim = 0.0
        if run_tz and tz_steps > 0:
            dz = nn.Parameter(torch.zeros(1, self.mod.spk_d, device=self.device))
            ltb = nn.Parameter(torch.zeros(1, self.mod.out_dim, device=self.device))
            d_wn = [nn.Parameter(torch.zeros(1, 2 * self.mod.wn_c, device=self.device)) for _ in range(self.mod.wave_refiner.n_layers)]
            opt = torch.optim.AdamW([dz, ltb] + d_wn, lr=0.026, weight_decay=1e-4)
            rng = np.random.default_rng(202612)
            for _ in range(tz_steps):
                opt.zero_grad(set_to_none=True)
                ce = self.mod.encode_spk(sp_e, dz)
                _, we, reg_e = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, lti_bias=ltb, d_wn_film=d_wn)
                sve, ece = self._embed_waves(we)
                l_sv = (1.0 - (sve @ enr_sv)).mean()
                l_ec = (1.0 - (ece @ enr_ec)).mean()
                l_real = torch.zeros((), device=self.device)
                if self.mpd is not None and self.mrd is not None:
                    L_c = min(min(int(w.numel()) for w in we), 16384)
                    fb = torch.zeros((len(we), L_c), device=self.device)
                    for bi, w in enumerate(we):
                        wn = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
                        off = int(rng.integers(0, max(1, wn.numel() - L_c + 1)))
                        fb[bi] = wn[off : off + L_c]
                    yf = self.mpd(fb) + self.mrd(fb)
                    l_real = 0.65 * sum(F.mse_loss(df, torch.ones_like(df)) for df in yf) / len(yf)
                l_anc = 0.020 * dz.pow(2).mean() + 0.016 * ltb.pow(2).mean() + 0.025 * sum(x.pow(2).mean() for x in d_wn) / len(d_wn)
                (3.2 * l_sv + 1.1 * l_ec + l_real + 1.5 * reg_e + l_anc).backward()
                torch.nn.utils.clip_grad_norm_([dz, ltb] + d_wn, 2.0)
                opt.step()
            with torch.no_grad():
                ce = self.mod.encode_spk(sp_e, dz)
                _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, lti_bias=ltb, d_wn_film=d_wn)
                sve, _ = self._embed_waves(we)
                tz_sim = float((sve @ enr_sv).mean().item())
            dz_out = dz.detach().cpu()
            ltb_out = ltb.detach().cpu()
            dwn_out = [x.detach().cpu() for x in d_wn]
        else:
            with torch.no_grad():
                ce = self.mod.encode_spk(sp_e)
                _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e)
                sve, _ = self._embed_waves(we)
                tz_sim = float((sve @ enr_sv).mean().item())

        pack = {
            "voice_id": voice_id,
            "sex": sex,
            "f0_hz": float(f0_hz),
            "f0_gain": float(f0_gain),
            "rate": float(rate),
            "mode": "tz" if (run_tz and tz_steps > 0) else "zs",
            "sim_anchor": round(tz_sim, 4),
            "enr_sv": enr_sv.detach().cpu(),
            "enr_ec": enr_ec.detach().cpu(),
            "enr_lt": enr_lt.detach().cpu(),
            "syn_lt": syn_lt.detach().cpu(),
            "cond515": cond1.detach().cpu(),
            "dz": dz_out,
            "ltb": ltb_out,
            "d_wn": dwn_out,
        }
        self.speakers[voice_id] = pack
        torch.save(pack, str(SPEAKER_DIR / f"{voice_id}.pt"))
        print(f"[CHCV-v7] Enrolled '{voice_id}' ({pack['mode']}, anchor SIM-o={tz_sim:.4f}, {time.time()-t0:.1f}s)", flush=True)
        return pack

    def synthesize_text(
        self,
        text: str,
        voice_id: str,
        daemon: PersistentRenderDaemon,
        f0_hz: float | None = None,
        rate: float | None = None,
        use_chcf0003: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        assert self.ready and self.mod is not None
        if voice_id not in self.speakers:
            raise KeyError(f"Unknown CHCV-v7 voice_id: {voice_id}")
        t0 = time.time()
        sp = self.speakers[voice_id]
        sex = str(sp["sex"])
        f0 = float(f0_hz) if (f0_hz is not None and f0_hz > 50.0) else float(sp["f0_hz"])
        f0_g = float(sp.get("f0_gain", 0.95))
        rt = float(rate) if (rate is not None and 0.5 <= rate <= 1.8) else float(sp.get("rate", 1.0))

        enr_sv = sp["enr_sv"].to(self.device)
        enr_ec = sp["enr_ec"].to(self.device)
        enr_lt = sp["enr_lt"].to(self.device)
        syn_lt = sp["syn_lt"].to(self.device)
        cond_fe = sp["cond515"].unsqueeze(0) if "cond515" in sp else None

        ft, bs, sp_b, f0_t, cb_t, ev_t, ls, _, _ = self._render_batch_tensors(
            daemon, [text], sex, f0, f0_g, rt, enr_sv, enr_ec, enr_lt,
            syn_lt_override=syn_lt, use_chcf0003=use_chcf0003, cond515_for_fe=cond_fe,
        )
        dz = sp["dz"].to(self.device) if sp.get("dz") is not None else None
        ltb = sp["ltb"].to(self.device) if sp.get("ltb") is not None else None
        d_wn = [x.to(self.device) for x in sp["d_wn"]] if sp.get("d_wn") is not None else None

        with torch.no_grad():
            c_spk = self.mod.encode_spk(sp_b, dz)
            _, ws, _ = self.mod.forward_waves(ft, bs, c_spk, self.win_t, ls, f0_t, cb_t, ev_t, lti_bias=ltb, d_wn_film=d_wn)
        arr = ws[0].detach().cpu().numpy().astype(np.float32)
        arr = arr * (0.080 / max(float(np.sqrt(np.mean(arr * arr))), 1e-6))
        pk = float(np.max(np.abs(arr)))
        if pk > 0.95:
            arr = arr * (0.95 / pk)
        buf = io.BytesIO()
        sf.write(buf, arr, SR, format="WAV", subtype="PCM_16")
        elapsed_ms = round((time.time() - t0) * 1000.0, 1)
        return buf.getvalue(), {
            "voiceId": voice_id,
            "mode": sp.get("mode", "zs"),
            "useChcf0003": bool(use_chcf0003 and self.fe_mod is not None),
            "sampleRate": SR,
            "durationSec": round(len(arr) / float(SR), 3),
            "elapsedMs": elapsed_ms,
        }


def preenroll_builtin_tsp6() -> None:
    """One-time pre-enrollment of the 6 built-in GUI TSP presets strictly from enrollment clips 01..04!"""
    from huggingface_hub import hf_hub_download
    from wavlm_large_sv import WavLMLargeECAPASV

    tsp_root = Path("/root/datasets/tsp/48k")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sv_l = WavLMLargeECAPASV.from_pretrained(dev, local_files_only=True)
    ec2 = torch.jit.load(hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True), map_location=dev).eval()
    rt = CHCVv7CloneRuntime(sv_l, ec2, device=str(dev))
    assert rt.ready, "CHCV-v7 checkpoint missing"

    # Match exact built-in preset IDs in src/ui/voicePresets.ts!
    presets = [
        ("fi", "FI", "FI49", "female", 160.0),
        ("fa", "FA", "FA01", "female", 188.0),
        ("fc", "FC", "FC13", "female", 234.0),
        ("mf", "MF", "MF31", "male", 114.0),
        ("mh", "MH", "MH43", "male", 137.0),
        ("ml", "ML", "ML67", "male", 84.8),
    ]
    chimera_bin = REPO / "target/release/chimera"
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=14, fs=48000, conformer_path=DEFAULT_CONFORMER)
    try:
        for vid, spk, pref, sex, f0_nom in presets:
            if vid in rt.speakers and rt.speakers[vid].get("mode") == "tz":
                print(f"[CHCV-v7] Preset '{vid}' already cached (mode=tz)", flush=True)
                continue
            enr_wavs = [tsp_root / spk / f"{pref}_{i:02d}.wav" for i in range(1, 5)]
            if not all(p.exists() for p in enr_wavs):
                print(f"[CHCV-v7] Skipping '{vid}': TSP enrollment wavs missing", flush=True)
                continue
            rt.enroll_speaker(vid, enr_wavs, daemon, sex=sex, f0_hz=f0_nom, f0_gain=0.95, rate=1.0, run_tz=True, tz_steps=50)
    finally:
        daemon.close()


if __name__ == "__main__":
    preenroll_builtin_tsp6()
