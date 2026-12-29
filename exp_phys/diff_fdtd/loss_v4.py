"""Stage 5 aligned losses, physical trust region and frozen waveform teachers.

Inputs are [batch, samples] at 48 kHz. target_sr is the original recording
rate, even for an already upsampled target. L_phys and CTC are independent
objectives: callers choose their weights at the point of use.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Works in this staging directory and when placed beside loss_v3.
_FDTD = Path(__file__).resolve().parents[2] / "diff_fdtd"
if _FDTD.is_dir() and str(_FDTD) not in sys.path:
    sys.path.append(str(_FDTD))

import loss_v2 as v2
import loss_v3 as v3

FS = 48_000
WEIGHTS_V4 = dict(mrstft=.30, mel=.30, hf_cons=.35, pitch=.50, bce_v=.20,
                  ssl=3., level=.12, grain=0., smooth=.02, prior=0., sub50=.01,
                  voiced_period=0., voiced_tilt=0.)
PHYS_SCALES = dict(area=.12, length=.008, f0=.75, oq=.02, skew=.02,
                   pressure=.10, jet_pos=.75, av=.01, abduction=.01,
                   closure_sharp=.02, burst=.05, voicing=.05)
# Magnitudes at the asymptotes of the v4 physical maps, in transformed units.
PHYS_LIMITS = dict(area=.45, length=.03, f0=3., oq=.06, skew=.05,
                   pressure=.25, jet_pos=2.5, av=.05, abduction=.05,
                   closure_sharp=.10, burst=.35, voicing=.45)


def _rates(target_sr, batch_size, device):
    sr = torch.as_tensor(target_sr, device=device)
    if sr.ndim == 0:
        sr = sr.expand(batch_size)
    if sr.shape != (batch_size,) or not ((sr == 48000) | (sr == 44100) | (sr == 24000)).all():
        raise ValueError("target_sr must be 48000, 44100 or 24000 per clip")
    return torch.where(sr == 24000, 11000, sr.long() // 2)


def _bins(n_fft, cutoffs):
    bins = torch.arange(n_fft // 2 + 1, device=cutoffs.device)
    return bins[None] * FS <= cutoffs[:, None] * n_fft


def bandwidth_mask(n_fft, target_sr, *, device=None):
    """[B, n_fft//2+1] Boolean mask for real spectra, inclusive at 11 kHz."""
    sr = torch.as_tensor(target_sr, device=device).reshape(-1)
    return _bins(n_fft, _rates(sr, len(sr), sr.device))


def _sub50_power(z, n):
    # Parseval mean square on unfiltered PCM. DC occurs only once.
    low = z[..., :math.ceil(50 * n / FS)].abs().square()
    return (low[..., 0] + 2 * low[..., 1:].sum(-1)) / n**2


def _analysis(x, cutoff):
    n = x.size(-1)
    # Use integer bin comparisons for the hard bandwidth limit and DC guard.
    bins = torch.arange(n // 2 + 1, device=x.device) * FS
    z = torch.fft.rfft(x)
    phase = ((bins.to(x.dtype) / n - 70.) / 10.).clamp(0., 1.)
    gain = .5 - .5 * torch.cos(math.pi * phase)
    gain = gain * (bins <= cutoff[..., None] * n)
    clean = torch.fft.irfft(z * gain, n=n)
    return clean, _sub50_power(z, n)


def zero_phase_hpf_48k(x):
    """Real, even FFT response: stop through 70 Hz, raised cosine to 80 Hz.

    Call on complete utterances. There is no time delay or phase rotation.
    """
    return _analysis(x, x.new_tensor(FS // 2, dtype=torch.long))[0]


def raw_sub50_guard(y):
    """Prediction-only low-frequency artifact guard on full, unfiltered PCM."""
    power = _sub50_power(torch.fft.rfft(y), y.size(-1))
    return .5 * torch.log1p(power / 1e-6).mean()


def _groups(sizes):
    groups = {}
    for i, n in enumerate(sizes):
        groups.setdefault(n, []).append(i)
    return groups


def _clean_pair(y, x, sizes, cutoffs):
    # Never convolve/FFT through another utterance's padding. Preprojecting
    # the complete clip also blocks out-of-band leakage into Hann sidelobes.
    if len(set(sizes)) == 1 and sizes[0] == y.size(1):
        clean, power = _analysis(torch.stack((y, x)), cutoffs)
        return clean[0], clean[1].detach(), power[0]
    pair = y.new_zeros(2, *y.shape)
    low = y.new_zeros(len(y))
    for n, rows in _groups(sizes).items():
        clean, power = _analysis(torch.stack((y[rows, :n], x[rows, :n])), cutoffs[rows])
        pair[:, rows, :n] = clean
        low[rows] = power[0]
    return pair[0], pair[1].detach(), low


def _pressure(batch):
    base = batch["base_phys"]
    return (base["Psub"] if isinstance(base, dict) else base[..., 72]).detach()


def _knot_window(batch, valid, n, hop):
    """Inclusive knots contributing to a window, including the right interpolation knot."""
    step = FS // batch.get("control_hz", 100)
    s = torch.arange(valid.size(1), device=valid.device) * hop
    last = batch["frames"][:, None] - 1
    i = torch.minimum(s // step, last)
    j = torch.minimum((s + n + step - 1) // step, last)
    return s, i, j


def _any_knots(mask, begin, end):
    """Test [begin, end) for each window without expanding time by window width."""
    prefix = F.pad(mask.cumsum(1), (1, 0))
    return prefix.gather(1, end) != prefix.gather(1, begin)


def _silence(batch, valid, n, hop, counts, rms, window=None):
    """Stage 4b-v2 Q, including the right interpolation knot at either rate."""
    s, i, j = window if window is not None else _knot_window(batch, valid, n, hop)
    silent = ~_any_knots(_pressure(batch) != 0, i, j + 1)
    near = ((s + n // 2 - 1024 + 256) // 512).clamp_min(0)
    near = torch.minimum(near, counts[:, None] - 1)
    return valid & silent & (rms.gather(1, near) <= 2e-3)


def _mean_bins(values, keep):
    return values.masked_fill(~keep[:, None], 0.).sum(-1) / keep.sum(-1, keepdim=True).clamp_min(1)


@torch.no_grad()
def _consonant_weights(mx, px, keep, act, q, base, window, n, stop_weight, fric_weight):
    """Detect releases and frication using only the immutable target and sidecar."""
    _, k0, k1 = window
    if not isinstance(base, dict):
        base = {}
    flux = _mean_bins(mx.clamp_min(1e-6).log().diff(dim=1).relu(), keep)
    flux = F.pad(flux, (1, 0))
    if "A" in base:
        closed = base["A"].amin(-1) < .15
        stop = (flux > .35) & _any_knots(closed, (k0 - 4).clamp_min(0), k0)
    else:
        stop = flux > .50
    if "art" in base:
        stop |= _any_knots(base["art"][..., 7] > .05, k0, k1 + 1)
    stop &= act

    bins = torch.arange(px.size(-1), device=px.device) * FS
    band = keep & (bins >= 80 * n) & (bins <= 11000 * n)
    energy = px.masked_fill(~band[:, None], 0.)
    hf = energy[..., math.ceil(2500 * n / FS):].sum(-1)
    fric = hf > .25 * energy.sum(-1)
    if "jet_level" in base:
        fric |= _any_knots(base["jet_level"] > .05, k0, k1 + 1)
    fric &= act & ~stop
    raw = act.to(mx.dtype) + (stop_weight - 1.) * stop + (fric_weight - 1.) * fric
    active = raw * (act.sum(1, keepdim=True).clamp_min(1) / raw.sum(1, keepdim=True).clamp_min(1e-6))
    return torch.where(q, 1., torch.where(act, active, 0.))


def _log_error(y, x, act, cmn):
    log_y, log_x = v2._log(y), v2._log(x)
    if cmn:
        # Bandwidth is fixed per clip and already masked before projection.
        log_y, log_x = v3._cmn_pair(log_y, log_x, act)
    return (log_y - log_x).abs()


def _tilt_flatness(p, keep):
    hi, lo = slice(171, 598), slice(13, 129)  # 4–14 kHz and 300–3000 Hz, n=2048
    high = p[..., hi]
    band = keep[:, hi]
    tilt = v2._log(high.sum(-1)) - v2._log(p[..., lo].sum(-1))
    flat = _mean_bins(v2._log(high), band) - v2._log(_mean_bins(high, band))
    return tilt, flat


class LossV4(nn.Module):
    """LossV3 call convention. Pass use_ssl=True for the full WavLM objective.

    The default is the local acoustic part, also used with external teacher
    VJPs. With controls=None only waveform terms are computed. For training
    pass controls and the original 100 Hz pitch tracks. A 200 Hz physical
    trajectory is supervised at the exact coincident 100 Hz knots.
    """

    def __init__(self, device="cpu", *, use_ssl=False, tau_mel=1e-5, weights=None,
                 cmn_mel=False, cmn_mrstft=False, ssl_band_weights=v3.SSL_BAND_WEIGHTS,
                 ssl_cmn="off", consonant_stop_weight: float = 1.0, consonant_fric_weight: float = 1.0):
        super().__init__()
        self.weights = dict(WEIGHTS_V4 if weights is None else weights)
        if not math.isfinite(tau_mel) or tau_mel <= 0:
            raise ValueError("tau_mel must be positive")
        self.tau_mel = tau_mel
        self.cmn_mel = cmn_mel
        self.cmn_mrstft = cmn_mrstft
        self.consonant_stop_weight = consonant_stop_weight
        self.consonant_fric_weight = consonant_fric_weight
        if not all(math.isfinite(x) and x >= 1. for x in (consonant_stop_weight, consonant_fric_weight)):
            raise ValueError("consonant weights must be finite and at least one")
        self.weight_consonants = consonant_stop_weight > 1. or consonant_fric_weight > 1.
        # v5.1 uses three resolutions. Consonant supervision adds the short 256-sample window.
        self.ffts = v2.FFTS if self.weight_consonants else v3.FFTS_V3
        self.ssl = (v3.WavLM12Match(device, band_weights=ssl_band_weights, cmn=ssl_cmn)
                    if use_ssl else None)
        self.register_buffer("mel_bank", torch.as_tensor(v2.mel_matrix(), dtype=torch.float32, device=device))
        for n in self.ffts:
            self.register_buffer(f"hann{n}", torch.hann_window(n, device=device))

    def forward(self, y, batch, controls=None, smooth=None, prior=None, use_cache=True, *, target_sr=None):
        x = batch["pcm"].detach()
        sizes = batch.get("sizes")
        if sizes is None:
            sizes = batch["lengths"].tolist()
        if y.ndim != 2 or x.shape != y.shape or len(sizes) != len(y) or min(sizes) < 2048 or max(sizes) > y.size(1):
            raise ValueError("expected paired [B,T] with at least one complete 2048 window per clip")
        lengths = torch.as_tensor(sizes, device=y.device)
        hz = batch.get("control_hz", 100)
        if hz not in (100, 200) or _pressure(batch).shape[0] != len(y):
            raise ValueError("expected immutable 100 or 200 Hz Psub for every clip")
        frames = batch["frames"]
        if (frames.shape != lengths.shape or (frames > _pressure(batch).size(1)).any()
                or not torch.equal(frames, (lengths + FS // hz - 1) // (FS // hz))):
            raise ValueError("physical knot counts must match the unpadded waveform lengths")
        rates = batch.get("target_sr", FS) if target_sr is None else target_sr
        cutoff = _rates(rates, len(y), y.device)
        clean_y, clean_x, low = _clean_pair(y, x, sizes, cutoff)
        counts = (lengths - 2048) // 512 + 1
        # Keep Q independent of the prediction AND of the new analysis HPF.
        raw = v2._stft(x, self.hann2048, 512).square()
        k150 = math.ceil(150 * 2048 / FS)
        # Periodic Hann squared norm = 3*N/8.
        rms = ((2 * raw[..., k150:-1].sum(-1) + raw[..., -1]) / (2048 * 768)).sqrt()
        terms = dict(sub50=.5 * torch.log1p(low / 1e-6).mean())
        mr = y.new_zeros(())
        for n in self.ffts:
            hop = n // 4
            win = getattr(self, f"hann{n}")
            my, mx = (v2._stft(w, win, hop) for w in (clean_y, clean_x))
            valid = v2._mask((lengths - n) // hop + 1, my.size(1))
            keep = _bins(n, cutoff)
            mask = valid[..., None] & keep[:, None]
            my, mx = my.masked_fill(~mask, 0.), mx.masked_fill(~mask, 0.)
            window = _knot_window(batch, valid, n, hop)
            q = _silence(batch, valid, n, hop, counts, rms, window)
            act = valid & ~q
            if not self.cmn_mrstft:
                # The linear ratio would reintroduce static gain and tilt under CMN.
                ay, ax = my.masked_fill(~act[..., None], 0.), mx.masked_fill(~act[..., None], 0.)
                ratio = (ay - ax).norm(dim=(1, 2)) / (ax.norm(dim=(1, 2)) + 1e-9)
                mr = mr + .25 * ratio.mean()
            py, px = my.square(), mx.square()
            py_clean = (py - 1e-12).clamp_min(0.)
            a = _log_error(my, mx, act, self.cmn_mrstft)
            if self.weight_consonants:
                w_frame = _consonant_weights(mx, px, keep, act, q, batch["base_phys"], window, n,
                                             self.consonant_stop_weight, self.consonant_fric_weight)
                a = a * w_frame[..., None]
            s = .5 * torch.log1p(py_clean / 1e-6)
            mr = mr + v2._mean(_mean_bins(torch.where(q[..., None], s, a), keep), valid)
            if n == 1024:
                terms["hf_cons"] = v3._hf_cons(py, px, valid, q=q, py_clean=py_clean)
            if n == 2048:
                # Mask *before* projection, including triangles crossing the
                # cutoff. Omit empty filters and preserve unit-sum support.
                support = keep.to(py.dtype) @ self.mel_bank.T
                denom = support[:, None].masked_fill(support[:, None] == 0, 1.)
                mel_y, mel_x, mel_clean = (p @ self.mel_bank.T / denom for p in (py, px, py_clean))
                a = _log_error(mel_y, mel_x, act, self.cmn_mel)
                if self.weight_consonants:
                    a = a * w_frame[..., None]
                s = .5 * torch.log1p(mel_clean / self.tau_mel)
                terms["mel"] = v2._mean(_mean_bins(torch.where(q[..., None], s, a), support > 0), valid)
                terms["empty_mel"] = (~valid.any(1)).sum()
                terms["q_mel"] = q.sum()
                grain_inputs = (py, px, keep)
        terms["mrstft"] = mr / len(self.ffts)

        wy, wx = (w.unfold(1, v2.WINDOW, v2.HOP) for w in (clean_y, clean_x))
        centers = slice(2, 2 + wy.size(1))
        complete = v2._mask((lengths - v2.WINDOW) // v2.HOP + 1, wy.size(1))
        if "pitch_valid" in batch:
            complete = complete & batch["pitch_valid"][:, centers]
        quiet = _silence(batch, complete, v2.WINDOW, v2.HOP, counts, rms)
        active = (v2._log(wy.norm(dim=-1) / math.sqrt(v2.WINDOW))
                  - v2._log(wx.norm(dim=-1) / math.sqrt(v2.WINDOW))).abs()
        silent = .5 * torch.log1p(wy.square().mean(-1) / 1e-8)
        terms["level"] = v2._mean(torch.where(quiet, silent, active), complete)
        terms["empty_level"] = (~complete.any(1)).sum()
        if controls is not None:
            valid = batch["pitch_valid"]
            voiced = batch["voiced"] & valid
            stride = hz // 100
            f0 = controls["f0_hz"][:, ::stride]
            pitch_voiced = voiced
            base = batch.get("base_phys")
            if isinstance(base, dict) and "voicing" in base and "f0_hz" in base:
                pitch_voiced = (voiced & (base["voicing"][:, ::stride] > .5)
                                & (base["f0_hz"][:, ::stride] > 10.) & (batch["f0"] > 10.))
            ratio = f0.masked_fill(~pitch_voiced, 1.) / batch["f0"].masked_fill(~pitch_voiced, 1.)
            terms["pitch"] = v2._mean(12 * ratio.log2().abs(), pitch_voiced)
            # BCE and grain retain the original ground-truth voicing labels.
            logits = controls["v_logit"][:, ::stride]
            if not self.weights.get("bce_v", 0.):
                logits = logits.detach()
            terms["bce_v"] = v2._mean(F.binary_cross_entropy_with_logits(
                logits, voiced.float(), reduction="none"), valid)
            py, px, keep = grain_inputs
            dy, fy = _tilt_flatness(py, keep)
            dx, fx = _tilt_flatness(px, keep)
            t = torch.arange(wy.size(1), device=y.device) * v2.HOP + v2.WINDOW // 2
            idx = torch.minimum(((t - 1024 + 256) // 512).clamp_min(0), counts[:, None] - 1)
            rho = batch["rho"][:, centers]
            dr = v2._periodicity(wy, batch["lag"][:, centers]) - rho
            g = v2.grain_penalty((dy - dx).gather(1, idx), (fy - fx).gather(1, idx), dr)
            support = v3._grain_mask(voiced[:, centers], rho, counts) & complete
            terms["grain"] = v2._mean(g, support)

            # Evaluate generated periodicity at its own period, independent of pitch supervision.
            pred_f0 = f0[:, centers].detach()
            pred_lag = (FS / pred_f0.clamp(55., 420.)).round().long().clamp(115, 872)
            r_pred = v2._periodicity(wy, pred_lag)
            v_support = support & (pred_f0 > 55.)
            if isinstance(base, dict) and "voicing" in base:
                v_support &= base["voicing"][:, ::stride][:, centers] > .5
            terms["voiced_period"] = v2._mean(F.relu(rho - r_pred - .05), v_support)
            dy_g, dx_g = dy.gather(1, idx), dx.gather(1, idx)
            count = v_support.sum(1, keepdim=True).clamp_min(1)
            dy_mean, dx_mean = (d.masked_fill(~v_support, 0.).sum(1, keepdim=True) / count
                                for d in (dy_g, dx_g))
            tilt = F.relu(((dy_g - dy_mean) - (dx_g - dx_mean)).abs() - .35)
            tilt = tilt + .25 * F.relu((dy_g - dx_g).abs() - 1.2)
            terms["voiced_tilt"] = v2._mean(tilt, v_support)
            for key, m in (("grain", support), ("bce_v", valid), ("pitch", pitch_voiced)):
                terms["empty_" + key] = (~m.any(1)).sum()
        if self.ssl is not None:
            samples = v2._mask(lengths, y.size(1))
            terms["ssl"] = self.ssl(y.masked_fill(~samples, 0.), x.masked_fill(~samples, 0.),
                                    sizes, batch["ids"], use_cache=use_cache)
        terms["smooth"] = y.new_zeros(()) if smooth is None else smooth
        terms["prior"] = y.new_zeros(()) if prior is None else prior
        terms["loss"] = sum(terms[k] * w for k, w in self.weights.items() if k in terms)
        return terms


def freeze_propagation(prop, profile_prop, *, freeze_prop=True):
    """Use the frozen, sex-matched profile after SpeakerAnatomyEncoderV4.

    Pass the returned value to physical_controls. Detaching the encoder's
    learned prop alone would still allow its forward EQ to drift.
    """
    if not freeze_prop:
        return prop
    return profile_prop.detach().to(prop).expand_as(prop)


def _physical_reference(base):
    if isinstance(base, dict):
        return {k: v.detach() for k, v in base.items() if torch.is_tensor(v)}
    if base.ndim != 3 or base.size(-1) != 94:
        raise ValueError("expected [B,F,94] v4 sidecar or a frozen controls dict")
    b = base.detach()
    keys = dict(Psub=72, f0_hz=74, voicing=75, oq=76, skew=77,
                ph_len=80, or_len=81, jet_pos=82, jet_level=83)
    return dict(A=b[..., :36], **{key: b[..., col] for key, col in keys.items()})


def physical_trust_region_loss(controls, base_phys, frame_lengths=None, *, scales=None,
                               weights=None, hinge=1., is_female=None, return_stats=False):
    """Huber + hinge on realized changes, reduced per utterance then per group.

    For retargeted audio pass the corresponding u=0 controls as base_phys
    (including frozen enrollment F0 and immutable profile lengths). Raw sidecars
    apply only without retargeting. Stats use |log ratio| for multiplicative
    controls, semitones for F0 and native units otherwise. Saturation means
    >=95% of the v4 map's maximum excursion, separate from crossing 1 scale.
    Percentiles are optional to keep sorting off the training hot path.
    """
    if (set(scales or {}) | set(weights or {})) - PHYS_SCALES.keys():
        raise ValueError("unknown physical control group")
    scales = {**PHYS_SCALES, **(scales or {})}
    weights = {**dict.fromkeys(scales, 1.), **(weights or {})}
    if (not all(math.isfinite(s) and s > 0 for s in scales.values())
            or not all(math.isfinite(w) and w >= 0 for w in (*weights.values(), hinge))):
        raise ValueError("expected positive finite scales and nonnegative finite weights/hinge")
    base = _physical_reference(base_phys)
    area = base["A"]
    b, f, cells = area.shape
    if cells != 36 or controls["A"].shape != area.shape:
        raise ValueError("expected matching [B,F,36] padded areas")
    if is_female is None:
        is_female = base.get("is_female", controls.get("is_female"))
    if is_female is None:
        raise ValueError("supply immutable is_female to exclude the five padded cells")
    female = torch.as_tensor(is_female, device=area.device, dtype=torch.bool).reshape(b, 1, 1)
    valid = torch.ones((b, f), device=area.device, dtype=torch.bool)
    if frame_lengths is not None:
        valid = v2._mask(torch.as_tensor(frame_lengths, device=area.device), f)
    idx = torch.arange(36, device=area.device)
    pad = ((idx >= 15) & (idx < 18)) | (idx >= 34)
    native = valid[..., None] & ~(female & pad)
    opened = native & (base.get("A_min", area) >= 2e-4) & (area > 0)
    voiced = valid & (base["f0_hz"] > 0)
    if "voicing" in base:
        voiced &= base["voicing"] > .5
    pressure = valid & (base["Psub"] > 0)
    jet = valid & (base["jet_level"] > 0)

    def log_ratio(key, mask):
        # Mask first: neither log(0) nor 0/0 can poison a masked gradient.
        a = controls[key].masked_fill(~mask, 1.)
        z = base[key].masked_fill(~mask, 1.)
        return a.log() - z.log()

    lengths = torch.stack([log_ratio(k, valid) for k in ("ph_len", "or_len")], -1)
    groups = dict(area=(log_ratio("A", opened), opened),
                  length=(lengths, valid[..., None].expand_as(lengths)),
                  f0=(log_ratio("f0_hz", voiced) * (12 / math.log(2)), voiced),
                  oq=(controls["oq"] - base["oq"], voiced),
                  skew=(controls["skew"] - base["skew"], voiced),
                  pressure=(log_ratio("Psub", pressure), pressure),
                  jet_pos=(controls["jet_pos"] - base["jet_pos"], jet))
    for name, key, mask in (("av", "Av", voiced), ("abduction", "abduction", valid),
                            ("closure_sharp", "closure_sharp", voiced),
                            ("voicing", "voicing", valid)):
        if key in controls and key in base:
            groups[name] = (controls[key] - base[key], mask)
    if "art" in controls and "art" in base:
        groups["burst"] = (controls["art"][..., 7] - base["art"][..., 7], valid)
    loss, stats = area.new_zeros(()), {}
    for key, (d, mask) in groups.items():
        r = d.masked_fill(~mask, 0.) / scales[key]
        cost = F.smooth_l1_loss(r, torch.zeros_like(r), reduction="none")
        cost = cost + hinge * F.relu(r.abs() - 1.).square()
        term = v2._mean(cost.flatten(1), mask.flatten(1))
        loss = loss + weights[key] * term
        if return_stats:
            a = d.detach()[mask].abs().float()
            row = dict(count=a.numel(), loss=term.detach().item(), scale=scales[key])
            if a.numel():
                p50, p95, p99 = torch.quantile(a, a.new_tensor([.5, .95, .99])).tolist()
                row.update(p50=p50, p95=p95, p99=p99, max=a.max().item(),
                           over_scale_frac=(a > scales[key]).float().mean().item(),
                           saturation_frac=(a >= .95 * PHYS_LIMITS[key]).float().mean().item())
            stats[key] = row
    return (loss, stats) if return_stats else loss


def kaiser_sinc_48_to_16():
    """Exact Torch equivalent of the v2 symmetric 255-tap, 7.5 kHz FIR."""
    t = torch.arange(-127, 128, dtype=torch.float64)
    cutoff = 2 * 7500 / FS
    h = cutoff * torch.sinc(cutoff * t) * torch.kaiser_window(
        255, periodic=False, beta=8.6, dtype=t.dtype)
    return (h / h.sum()).float().view(1, 1, -1)


def resample_48_to_16(wav, kernel=None):
    """48 kHz [B,T] to 16 kHz [B,ceil(T/3)] with group delay removed."""
    if kernel is None:
        kernel = kaiser_sinc_48_to_16()
    return F.conv1d(wav[:, None], kernel.to(wav), padding=127, stride=3).squeeze(1)


def sanitize_transcript(text):
    """Canonical English CTC text. Require numbers/symbols to be verbalized."""
    if not isinstance(text, str):
        raise TypeError("transcript must be text")
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("’", "'").replace("‘", "'").replace("*", "")
    text = re.sub(r'[\s.,!?;:"“”()…–—\[\]/_~`|+-]+', " ", text).strip()
    words = [tok for tok in (w.strip("'") for w in text.split()) if tok]
    text = " ".join(words)
    if not re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)*(?: [A-Za-z]+(?:'[A-Za-z]+)*)*", text):
        raise ValueError(f"invalid CTC transcript {text!r}: spell out numbers and check apostrophes")
    return text.upper()


def cnn_output_lengths(lengths, conv_layers):
    """Lengths after each real Conv1d, including dilation and both paddings."""
    out = torch.as_tensor(lengths, dtype=torch.long)
    for layer in conv_layers:
        conv = getattr(layer, "conv", layer)
        width = conv.dilation[0] * (conv.kernel_size[0] - 1) + 1
        out = (out + 2 * conv.padding[0] - width) // conv.stride[0] + 1
    return out


class Wav2Vec2CTCLoss(nn.Module):
    """Frozen character recognizer for whole utterances, loaded on first use."""

    def __init__(self, device=None, model_name="facebook/wav2vec2-base-960h", *,
                 model=None, tokenizer=None):
        super().__init__()
        if (model is None) != (tokenizer is None):
            raise ValueError("supply both model and tokenizer or neither")
        self.model_name = model_name
        self.register_buffer("sinc", kaiser_sinc_48_to_16().to(device))
        self.model, self.tokenizer = model, tokenizer
        if model is not None:
            self.model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.model is not None:
            self.model.eval()
        return self

    def load(self, device):
        """Optional eager initialization before dispatch onto CUDA streams."""
        if self.model is None:
            from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

            self.tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
            self.model.requires_grad_(False).eval()
        parameter = next(self.model.parameters(), self.sinc)
        if parameter.device != device or parameter.dtype != torch.float32:
            self.model.to(device=device, dtype=torch.float32)
        if self.tokenizer.pad_token_id != self.model.config.pad_token_id:
            raise ValueError("CTC tokenizer blank disagrees with recognizer")

    def forward(self, y, transcripts, lengths=None):
        """Return mean per-utterance NLL/token. lengths are 48 kHz samples."""
        texts = [transcripts] if isinstance(transcripts, str) else list(transcripts)
        sizes = [y.size(-1)] * len(y) if lengths is None else torch.as_tensor(lengths).tolist()
        if (y.ndim != 2 or not texts or len(texts) != len(y) or len(sizes) != len(y)
                or any(not isinstance(n, int) or n <= 0 or n > y.size(1) for n in sizes)):
            raise ValueError("expected one full transcript and valid sample count per waveform")
        texts = [sanitize_transcript(t) for t in texts]
        self.load(y.device)
        vocab = self.tokenizer.get_vocab()
        blank = self.model.config.pad_token_id
        delimiter = self.tokenizer.word_delimiter_token
        layers = self.model.wav2vec2.feature_extractor.conv_layers
        counts = cnn_output_lengths([(n + 2) // 3 for n in sizes], layers).tolist()
        targets = []
        for i, (text, count) in enumerate(zip(texts, counts)):
            tokens = [vocab.get(delimiter if c == " " else c) for c in text]
            if any(k in (None, blank, self.tokenizer.unk_token_id) for k in tokens):
                raise ValueError(f"unrepresentable CTC target for clip {i}: {text!r}")
            needed = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
            if count < needed:
                raise ValueError(f"impossible CTC alignment for clip {i}: {count} frames, need {needed}")
            targets.append(tokens)

        # Temporal GroupNorm must not see a padded suffix. Batch equal native
        # lengths; the standardization matches HF's population variance + 1e-7.
        losses = []
        with torch.autocast(device_type=y.device.type, enabled=False):
            for n, rows in _groups(sizes).items():
                wav = resample_48_to_16(y[rows, :n].float(), self.sinc)
                var, mean = torch.var_mean(wav, dim=1, correction=0, keepdim=True)
                z = (wav - mean) * torch.rsqrt(var + 1e-7)
                logits = self.model(input_values=z).logits.float()
                if logits.shape[:2] != (len(rows), counts[rows[0]]):
                    raise ValueError("CNN stride formula disagrees with actual CTC logits")
                ids = torch.tensor([k for i in rows for k in targets[i]], device=y.device, dtype=torch.long)
                tlen = torch.tensor([len(targets[i]) for i in rows], dtype=torch.long)
                ilen = torch.tensor([counts[i] for i in rows], dtype=torch.long)
                logp = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
                nll = F.ctc_loss(logp, ids, ilen, tlen, blank=blank, reduction="none", zero_infinity=False)
                losses.append(nll / tlen.to(nll.device))
        result = torch.cat(losses)
        if not torch.isfinite(result).all():
            raise FloatingPointError("nonfinite CTC loss: check logits, lengths and target alignment")
        return result.mean()


@torch.enable_grad()
def apply_detached_teacher_vjp(y, teacher_losses, *, values=None):
    """Accumulate (weight, loss_fn) pairs one graph at a time.

    Each loss_fn takes a fresh waveform leaf and returns a scalar. Optional
    values receives detached, unweighted loss scalars in order. Inject with
    torch.autograd.backward((y, other_loss), (g_audio, None)) exactly once.
    """
    g_audio = torch.zeros_like(y)
    for weight, loss_fn in teacher_losses:
        y_leaf = y.detach().requires_grad_(True)
        loss = loss_fn(y_leaf)
        if loss.ndim != 0:
            raise ValueError("each teacher must return a reduced scalar")
        if values is not None:
            values.append(loss.detach())
        grad, = torch.autograd.grad(loss, y_leaf)
        g_audio.add_(grad, alpha=float(weight))
        del grad, loss, y_leaf
    if not torch.isfinite(g_audio).all():
        raise FloatingPointError("nonfinite teacher waveform gradient")
    return g_audio
