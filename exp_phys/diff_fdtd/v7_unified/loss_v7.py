"""Paired 48 kHz losses, native physical priors and frozen MRD features.

All event indices are on the immutable 200 Hz clock. Optional release,
stop, vowel and contact_target annotations override the trace-derived
labels. Training never uses a predicted event to define its own support.
"""
from __future__ import annotations

import math
from pathlib import Path
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .brain_v7 import CLOSED, SOURCE_END, EVENT_END, FULL_DIM
from exp_phys.diff_fdtd import loss_v4 as v4

FS = 48_000
HOP = 240
bandwidth_mask = v4.bandwidth_mask
BANDS = ((1000, 4000), (4000, 8000), (8000, 12000), (12000, 16000))
FOUR_BANDS = ((0, 300), (300, 1000), (1000, 4000), (4000, 12000))
ENERGY_KEYS = ("E_lt300", "E_300_1k", "E_1_4k", "E_4_12k")
SILENCE_MAX = 5e-4
WEIGHTS = dict(mrstft=.15, mel=.30, pitch=.05, level=.12, sub50=.01,
               voiced_period=.10, voiced_tilt=.05,
               L_low=.20, L_4band=.50, L_hb=.45, L_event=.15, L_vowel=.08, L_perm=.05)
MRD_WEIGHT = .02


def _mean(x, mask):
    """Per supported element, then per supported clip. Empty support is zero."""
    mask = torch.broadcast_to(mask, x.shape).flatten(1)
    n = mask.sum(1)
    values = x.flatten(1).masked_fill(~mask, 0.).sum(1) / n.clamp_min(1)
    return values.sum() / (n > 0).sum().clamp_min(1)


def _knots(lengths, width):
    return torch.arange(width, device=lengths.device) < lengths[:, None]


def _delta(x, valid):
    return x.diff(dim=1), valid[:, 1:] & valid[:, :-1]


def smoothness_loss_v7(u, frame_lengths, *, is_female=None, controls=None):
    """Equal family weights, independent of the number of output columns.

    Accept a {family: [B,F,C]} mapping or the staged motor tensor. Area and
    volume use all 36 cells. A 5 ms difference is expressed per 10 ms.
    """
    if isinstance(u, dict):
        groups = u
    else:
        if u.size(-1) not in (29, SOURCE_END, FULL_DIM):
            raise ValueError("expected the v5.2, source or full v7 motor schema")
        groups = dict(area=u[..., :16], length=u[..., 16:18], folds=u[..., 18:21],
                      pitch=u[..., 21:22], voice=u[..., 22:23], abduction=u[..., 23:24],
                      velum=u[..., 24:25], pressure=u[..., 25:26], burst=u[..., 28:29])
        if u.size(-1) >= SOURCE_END:
            groups["source"] = u[..., 29:SOURCE_END]
        if u.size(-1) == FULL_DIM:
            groups["jet"] = u[..., 26:28]
            groups["events"] = u[..., SOURCE_END:SOURCE_END + 3]
            groups["local"], groups["contact"], groups["vol"] = u[..., SOURCE_END + 3:EVENT_END].split(36, -1)
            groups["dyn6"] = u[..., EVENT_END:]
    if not groups:
        raise ValueError("at least one smoothness family is required")
    example = next(iter(groups.values()))
    valid = _knots(frame_lengths, example.size(1))[..., None]
    terms = []
    for x in groups.values():
        if x.ndim == 2:
            x = x[..., None]
        support = valid
        d, mask = _delta(x.tanh(), support)
        terms.append(_mean((2 * d).square(), mask))
    if controls is not None:
        length = torch.stack([controls[k].log() for k in ("ph_len", "or_len")], -1)
        a = controls["A"]
        event = controls["A_min"] < 2 * CLOSED
        geometry = {"length": length, "volume": controls["A_vol"],
                    "area": a.clamp_min(2 * CLOSED).log()}
        for name, x in geometry.items():
            mask = valid
            if name == "area":
                mask = mask & ~event
            d, m = _delta(x, mask)
            acc, m2 = _delta(d, m)
            if name != "length" and event.size(1) >= 3:
                m2 = m2 & ~event.unfold(1, 3, 1).any(-1)
            terms.append(_mean((2 * d).square(), m) + _mean((4 * acc).square(), m2))
    return torch.stack(terms).mean()


def static_trust_loss(profiles, rms_budget=.5):
    """Half of each excursion budget is one reference scale."""
    penalties = []
    for profile in profiles:
        drift = profile.drift() / rms_budget
        rms = torch.linalg.vector_norm(drift, dim=1) / math.sqrt(drift.size(1))
        penalties.append((drift.square().mean(1) + F.relu(rms - 1.).square()
                          + F.relu(drift.abs() - .95 / rms_budget).square().mean(1)).mean())
    return torch.stack(penalties).mean()


RELAXED_SCALES = dict(area=.25, length=.02, f0=.75, oq=.10, skew=.08, pressure=.25,
                      jet_pos=1.5, av=.06, abduction=.08, closure_sharp=.12, burst=.20, voicing=.20)
BALANCED_SCALES = dict(area=.18, length=.012, f0=.75, oq=.04, skew=.04, pressure=.15,
                       jet_pos=1., av=.02, abduction=.02, closure_sharp=.04, burst=.10, voicing=.10)


def physical_trust_region_loss(controls, base, frame_lengths, profiles=(), *, phys_mode: str = "legacy",
                               static_biases=()):
    """Extend B1 trust without using log(0) or comparing a seal to an open tube."""
    if phys_mode not in ("legacy", "balanced", "relaxed"):
        raise ValueError("expected legacy, balanced or relaxed physical trust mode")
    relaxed = phys_mode == "relaxed"
    balanced = phys_mode == "balanced"
    scales = BALANCED_SCALES if balanced else RELAXED_SCALES if relaxed else None
    hinge = .25 if balanced else 0. if relaxed else 1.
    valid = _knots(frame_lengths, base["A"].size(1))
    native = valid[..., None].expand_as(base["A"])
    opened = (base["A_min"] >= CLOSED) & (controls["A_min"] >= CLOSED)
    # Exclude changed seal classes from multiplicative trust. Their physical
    # movement is measured below in contact units.
    anchor = dict(base, A_min=base["A_min"].masked_fill(~opened, 0.))
    if "jet_orig_ok" in controls:
        anchor["jet_level"] = base["jet_level"].masked_fill(~controls["jet_orig_ok"], 0.)
    # v4 uses this flag only to exclude wire padding. All 36 sites are live here.
    controls_dyn = controls
    if relaxed or balanced:
        controls_dyn = dict(controls, oq=controls["oq"] - controls.get("static_oq_shift", 0.),
                            closure_sharp=controls["closure_sharp"] - controls.get("static_sharp_shift", 0.))
    total = v4.physical_trust_region_loss(controls_dyn, anchor, frame_lengths,
                                          scales=scales, hinge=hinge,
                                          is_female=torch.zeros_like(base["is_female"]))

    def penalty(d, mask):
        cost = F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none")
        if balanced:
            cost = cost + hinge * F.relu(d.abs() - 1.).square()
        elif not relaxed:
            cost = cost + F.relu(d.abs() - 1.).square()
        return _mean(cost, mask)
    scale = scales["area"] if scales else .12
    for name in ("A_min", "A_vol"):
        v, ref = controls[name], base[name].detach()
        mask = native & (opened if name == "A_min" else True)
        d = (v.clamp_min(CLOSED).log() - ref.clamp_min(CLOSED).log()) / scale
        total = total + penalty(d, mask)
    if "contact_i" in controls:
        target = (base["A"].minimum(base["A_min"]) < CLOSED).float()
        total = total + .10 * penalty(controls["contact_i"] - target, native)
        level = controls["effective_jet_level"]
        jet_mask = valid & controls.get("jet_orig_ok", base["jet_level"] > 0)
        total = total + .10 * penalty((level - base["jet_level"]) / .10, jet_mask)
    if profiles:
        total = total + (.05 if balanced else .02 if relaxed else .10) * static_trust_loss(profiles)
    if balanced:
        if static_biases:
            biases = torch.cat([b.reshape(-1) for b in static_biases])
            total = total + .05 * biases.square().mean()
        # OQ/asymmetry are offsets. Aspiration and gap have live P2 baselines.
        for key, radius in (("s_oq", .08), ("s_asym", .12), ("s_asp", .03), ("d_gap", .06)):
            d = controls[key]
            if key in ("s_asp", "d_gap"):
                d = d - base[key].detach()
            total = total + .25 * penalty(d / radius, valid)
    return total


def _event_labels(batch, base):
    valid = _knots(batch["frames"], base["A"].size(1))
    native = valid[..., None].expand_as(base["A"])
    target = batch.get("contact_target", base["A"].minimum(base["A_min"]) < CLOSED)
    stop = batch.get("stop", ((target > .5) & native).any(-1)) & valid
    released = F.pad(stop[:, :-1] & ~stop[:, 1:], (1, 0))
    ptk = base["art"][..., 7] > .05
    onset = ptk & ~F.pad(ptk[:, :-1], (1, 0))
    release = batch.get("release", released | onset) & valid
    return target, native, stop, release


def _release_window(release, centers):
    # A center t belongs to a release r exactly when t-40ms <= r <= t+20ms.
    begin = ((centers - 1920 + HOP - 1) // HOP).clamp(0, release.size(1))
    end = ((centers + 960) // HOP + 1).clamp(0, release.size(1))
    return v4._any_knots(release, begin.expand(len(release), -1), end.expand(len(release), -1))


def _log_power(p):
    return (p + 1e-8).log()


def _band_weights(freq, keep):
    # The last column measures all supported power, including bins above 12 kHz.
    bands = torch.stack([(freq >= lo) & (freq < hi) for lo, hi in FOUR_BANDS], -1)
    return torch.cat((bands[None] & keep[..., None], keep[..., None]), -1)


def _shares(energy):
    return energy[..., :-1] / energy[..., -1:].clamp_min(1e-12)


def _energy_stats(energy, active, support):
    total = energy.detach().masked_fill(~active[..., None], 0.).sum(1)
    valid = support & active.any(1, keepdim=True)
    mean = (_shares(total) * valid).sum(0) / valid.sum(0).clamp_min(1)
    return dict(zip(ENERGY_KEYS, mean.unbind()))


def _four_band(py, px, keep, active, freq):
    """Absolute, uncentered log-share error per supported active frame."""
    bins = _band_weights(freq, keep)
    support = bins[..., :-1].any(1)
    weights = bins.to(py.dtype)
    ey, ex = py.bmm(weights), px.bmm(weights)
    error = (_log_power(_shares(ey)) - _log_power(_shares(ex))).abs()
    return _mean(error, active[..., None] & support[:, None]), _energy_stats(ey, active, support)


@torch.no_grad()
def ordinary_energy_stats(y):
    """Unpaired renders have no target bandwidth. PlannerV7 zeroes the tails."""
    power = torch.fft.rfft(y).abs().square()
    freq = torch.fft.rfftfreq(y.size(1), 1. / FS, device=y.device)
    bins = _band_weights(freq, torch.ones_like(freq, dtype=torch.bool)[None])[0]
    shares = _shares(power @ bins.to(power.dtype))
    return dict(zip(ENERGY_KEYS, shares.mean(0).unbind()))


def utterance_band_ratio_loss(y, x, sizes, target_sr):
    """Log low/mid and high/mid energy ratios on each complete, unpadded clip."""
    cutoff = v4._rates(target_sr, len(y), y.device)
    errors, supported = [], []
    for n, rows in v4._groups(sizes).items():
        # Compare integer bin positions so a boundary cannot round down.
        bins = torch.arange(n // 2 + 1, device=y.device) * FS
        bands = torch.stack([(bins >= lo * n) & (bins < hi * n) for lo, hi in FOUR_BANDS[:3]], -1)
        bands = bands & v4._bins(n, cutoff[rows])[..., None]
        pair = torch.stack((y[rows, :n], x[rows, :n].detach()))
        power = torch.fft.rfft(pair).abs().square()
        low, mid, high = (power.transpose(0, 1).bmm(bands.to(power.dtype)) + 1e-8).unbind(-1)
        ratios = torch.stack(((low / mid).log(), (high / mid).log()), -1)
        errors.append((ratios[:, 0] - ratios[:, 1]).abs().sum(-1))
        supported.append(bands.any(1).all(1))
    valid = torch.cat(supported)
    return torch.cat(errors).masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def _high_band(py, px, keep, active, freq):
    bands = torch.stack([(freq >= lo) & (freq < hi) for lo, hi in BANDS], -1)
    supported = bands[None] & keep[..., None]
    counts = supported.sum(1)
    weights = supported.to(py.dtype) / counts[:, None].clamp_min(1)
    ey, ex = (_log_power(p.bmm(weights)) for p in (py, px))
    mask = active[..., None] & (counts[:, None] > 0)
    dy, dm = _delta(ey, mask)
    dx = ex.diff(dim=1)
    loss = _mean((ey - ex).abs(), mask) + _mean((dy.relu() - dx.relu()).abs(), dm)
    return loss, counts


def _event_loss(py, px, freq, valid, stop, window):
    """Match the ceiling in closure, burst energy and centroid, and the
    temporal onset of burst and low periodic energy in the release window.
    """
    high = (freq >= 1000) & (freq < 16000)
    low = (freq >= 80) & (freq < 500)
    def features(p):
        e = p[..., high]
        burst = e.sum(-1)
        centroid = (e @ (freq[high] / 16000.)) / (burst + 1e-8)
        periodic = p[..., low].sum(-1)
        return (_log_power(p.sum(-1)), _log_power(burst), centroid, _log_power(periodic))
    y, x = features(py), features(px)
    closure = _mean((y[0] - x[0]).relu(), stop & valid)
    burst = _mean((y[1] - x[1]).abs() + (y[2] - x[2]).abs(), window & valid)
    def onset(e):
        return e.diff(dim=1).relu()
    timing = sum(_mean((onset(y[j]) - onset(x[j])).abs(),
                       window[:, 1:] & valid[:, 1:] & valid[:, :-1]) for j in (1, 3))
    return closure + burst + timing


def _vowel_loss(py, px, freq, support):
    # Twelve overlapping 300–4000 Hz triangles, retaining slow envelope
    # motion rather than harmonic phase. Include CV/VC edges in support.
    centers = torch.linspace(300., 4000., 12, device=py.device)
    bank = (1. - (freq[:, None] - centers).abs() / (3700. / 11)).relu()
    bank = bank * ((freq >= 300.) & (freq <= 4000.))[:, None]
    bank = bank / bank.sum(0).clamp_min(1.)
    diff = _log_power(py @ bank) - _log_power(px @ bank)
    d, mask = _delta(diff, support[..., None])
    return _mean(diff.abs(), support[..., None]) + _mean(d.abs(), mask)


def _source_terms(batch, controls, base):
    """Direct pitch at coincident 100 Hz centers plus 200 Hz slopes.

    When only 100 Hz labels exist, use both 5 ms differences within each
    voiced 10 ms bracket against its measured semitone slope.
    """
    f0 = controls["f0_hz"]
    predicted = 12. * f0.clamp_min(1.).log2()
    valid = batch["pitch_valid"] & _knots((batch["frames"] + 1) // 2, batch["f0"].size(1))
    voiced = batch["voiced"] & valid
    overlap = voiced & (batch["f0"] > 10) & (base["voicing"][:, ::2] > .5)
    target = 12. * batch["f0"].clamp_min(1.).log2()
    pitch = _mean((predicted[:, ::2] - target).abs(), overlap)
    if "f0_200" in batch:
        hz = batch["f0_200"]
        mask = (hz > 10) & _knots(batch["frames"], hz.size(1))
        err = predicted - 12. * hz.clamp_min(1.).log2()
        d, m = _delta(err, mask)
        pitch = pitch + _mean(err.abs(), mask) + _mean(d.abs(), m)
    else:
        slopes, mask = _delta(target, overlap)
        d = predicted.diff(dim=1)[:, :2 * slopes.size(1)].reshape(len(f0), -1, 2)
        pitch = pitch + _mean((d - .5 * slopes[..., None]).abs(), mask[..., None])
    perm = controls["permission_logit"][:, ::2]
    permission = _mean(F.binary_cross_entropy_with_logits(
        perm, voiced.to(perm.dtype), reduction="none"), valid)
    return pitch, permission


def settled_silence(y, pressure, lengths, *, settled=None, target=None, floor=1e-10):
    """Unfiltered 40 ms RMS, 5 ms hop. Include the right pressure knot.
    By default require a full preceding quiet window for decay. Scheduled
    settled masks are independent of predicted pressure. Zero count is N/A.
    """
    win = v4.v2.WINDOW
    windows = y.unfold(1, win, HOP)
    count = windows.size(1)
    valid = _knots((lengths - win) // HOP + 1, count)
    width = win // HOP
    right = torch.cat((pressure, pressure[:, -1:]), 1)
    quiet = right.unfold(1, width + 1, 1)[:, :count].eq(0).all(-1) & valid
    if target is not None:
        # Frozen target silence criterion, never a condition on generated audio.
        ref = target.detach().unfold(1, win, HOP)
        quiet &= ref.square().mean(-1) <= (2e-3)**2
    mask = quiet & F.pad(quiet, (width, 0))[:, :count]
    if settled is not None:
        if settled.shape != valid.shape or settled.dtype != torch.bool:
            raise ValueError("settled must mark 40 ms windows at 5 ms hops")
        mask = mask | (settled & valid)
    power = windows.square().mean(-1)
    penalty = _mean(.5 * torch.log1p(power / floor), mask)
    sample = power.detach()[mask].sqrt()
    p95 = torch.quantile(sample, .95) if sample.numel() else y.new_tensor(float("nan"))
    return dict(loss=penalty, count=sample.numel(), p95=p95,
                peak=sample.max() if sample.numel() else p95)


def silence_guard(stats):
    if stats["count"] == 0:
        return None
    p95 = stats["p95"]
    if not (p95 <= SILENCE_MAX):
        raise FloatingPointError(f"true silence p95={float(p95):g} exceeds {SILENCE_MAX:g}")
    if 1e-5 < p95 <= 5e-5:
        warnings.warn(f"settled silence p95={float(p95):g} exceeds 1e-5", RuntimeWarning)
    return True


class LossV7(v4.LossV4):
    """B1 paired objective with one shared STFT pass for all local terms."""

    def __init__(self, device="cpu", *, weights=None):
        weights = {**WEIGHTS, **(weights or {})}
        if set(weights) != set(WEIGHTS) or not all(math.isfinite(w) and w >= 0 for w in weights.values()):
            raise ValueError("invalid v7 weights")
        super().__init__(device, weights=weights, cmn_mel=True, cmn_mrstft=True,
                         consonant_stop_weight=2.5, consonant_fric_weight=1.8)

    def forward(self, y, batch, controls, *, target_sr=None):
        x = batch["pcm"].detach()
        base = batch["base_phys"]
        lengths = batch["lengths"]
        sizes = batch["sizes"] if "sizes" in batch else lengths.tolist()
        if (x.shape != y.shape or y.ndim != 2 or len(sizes) != len(y)
                or min(sizes) < 2048 or max(sizes) > y.size(1)):
            raise ValueError("paired [B,T] 48 kHz clips require complete 2048-sample windows")
        if not isinstance(base, dict) or batch.get("control_hz", 200) != 200:
            raise ValueError("expected named, immutable 200 Hz controls")
        if not torch.equal(batch["frames"], (lengths + HOP - 1) // HOP):
            raise ValueError("inconsistent acoustic and physical endpoints")
        rates = target_sr if target_sr is not None else batch.get("target_sr")
        if rates is None:
            raise ValueError("original source sample rate required")
        cutoff = v4._rates(rates, len(y), y.device)
        batch = dict(batch, control_hz=200)
        clean_y, clean_x, low = v4._clean_pair(y, x, sizes, cutoff)
        counts = (lengths - 2048) // 512 + 1
        raw = v4.v2._stft(x, self.hann2048, 512).square()
        k150 = math.ceil(150 * 2048 / FS)
        rms = ((2 * raw[..., k150:-1].sum(-1) + raw[..., -1]) / (2048 * 768)).sqrt()
        targets, native, stop, release = _event_labels(batch, base)
        vowel = batch.get("vowel", base["vowel"]) > .5
        vowel = F.max_pool1d(vowel.float()[:, None], 9, stride=1, padding=4).squeeze(1).bool()
        pitch, permission = _source_terms(batch, controls, base)
        terms = dict(sub50=.5 * torch.log1p(low / 1e-6).mean(), pitch=pitch, L_perm=permission)
        contact = y.new_zeros(())
        if "contact_target" in batch and "contact_logit" in controls:
            contact = _mean(F.binary_cross_entropy_with_logits(
                controls["contact_logit"], targets.float(), reduction="none"), native)
        if "jet_target" in batch:
            active = batch["jet_eligible"] & _knots(batch["frames"], stop.size(1))
            contact = contact + _mean(F.binary_cross_entropy_with_logits(
                controls["new_jet_logit"], batch["jet_target"].float(), reduction="none"), active)
        terms["contact_bce"] = contact
        mr, high, events = [], [], []
        for n in self.ffts:
            hop, win = n // 4, getattr(self, f"hann{n}")
            my, mx = (v4.v2._stft(z, win, hop) for z in (clean_y, clean_x))
            valid = _knots((lengths - n) // hop + 1, my.size(1))
            keep = v4._bins(n, cutoff)
            mask = valid[..., None] & keep[:, None]
            my, mx = my.masked_fill(~mask, 0.), mx.masked_fill(~mask, 0.)
            py, px = my.square(), mx.square()
            py_clean = (py - 1e-12).clamp_min(0.)
            window = v4._knot_window(batch, valid, n, hop)
            quiet = v4._silence(batch, valid, n, hop, counts, rms, window)
            active = valid & ~quiet
            centers = window[0] + n // 2
            knots = ((centers + HOP // 2) // HOP).clamp_max(stop.size(1) - 1)
            freq = torch.arange(n // 2 + 1, device=y.device) * (FS / n)

            # All physical band comparisons see uncentered spectra.
            if n in (256, 512):
                hb, coverage = _high_band(py, px, keep, active, freq)
                high.append(hb)
                terms[f"empty_hb_{n}"] = (coverage == 0).sum()
                around = _release_window(release, centers)
                events.append(_event_loss(py, px, freq, valid, stop[:, knots], around))
                terms[f"release_frames_{n}"] = (valid & around).sum()
            if n == 1024:
                terms["L_vowel"] = _vowel_loss(py, px, freq, active & vowel[:, knots])
            if n == 2048:
                terms["L_4band"], energy = _four_band(py, px, keep, active, freq)
                terms.update(energy)
                voiced = batch["voiced"] & batch["pitch_valid"]
                low_support = active & voiced[:, knots // 2]
                def fundamental(p):
                    energy = _log_power(p[..., freq < 300].sum(-1))
                    return energy, energy - _log_power(p.sum(-1))
                ey, ry = fundamental(py)
                ex, rx = fundamental(px)
                terms["L_low"] = _mean((ry - rx).abs() + .25 * (ey - ex).abs(), low_support)
                terms["low_frames"] = low_support.sum()
                tilt_y, tilt_x = (v4._tilt_flatness(p, keep)[0] for p in (py, px))

            weights = v4._consonant_weights(mx, px, keep, active, quiet, base, window, n, 2.5, 1.8)
            a = v4._log_error(my, mx, active, True) * weights[..., None]
            s = .5 * torch.log1p(py_clean / 1e-6)
            mr.append(v4.v2._mean(v4._mean_bins(torch.where(quiet[..., None], s, a), keep), valid))
            if n == 2048:
                support = keep.to(py.dtype) @ self.mel_bank.T
                denom = support[:, None].masked_fill(support[:, None] == 0, 1.)
                mel_y, mel_x, clean = (p @ self.mel_bank.T / denom for p in (py, px, py_clean))
                mel = v4._log_error(mel_y, mel_x, active, True) * weights[..., None]
                s = .5 * torch.log1p(clean / self.tau_mel)
                terms["mel"] = v4.v2._mean(v4._mean_bins(
                    torch.where(quiet[..., None], s, mel), support > 0), valid)
        terms["mrstft"] = torch.stack(mr).mean()
        terms["L_hb"] = torch.stack(high).mean()
        terms["L_event"] = torch.stack(events).mean() + contact

        # Retain the paired level, periodicity and relative tilt guards.
        win, hop = v4.v2.WINDOW, v4.v2.HOP
        wy, wx = (z.unfold(1, win, hop) for z in (clean_y, clean_x))
        span = slice(2, 2 + wy.size(1))
        complete = _knots((lengths - win) // hop + 1, wy.size(1)) & batch["pitch_valid"][:, span]
        quiet = v4._silence(batch, complete, win, hop, counts, rms)
        dy, dx = (v4.v2._log(z.norm(dim=-1) / math.sqrt(win)) for z in (wy, wx))
        silent = .5 * torch.log1p(wy.square().mean(-1) / 1e-8)
        terms["level"] = v4.v2._mean(torch.where(quiet, silent, (dy - dx).abs()), complete)
        rho = batch["rho"][:, span]
        f0 = controls["f0_hz"][:, ::2][:, span].detach()
        voiced = batch["voiced"] & batch["pitch_valid"]
        support = v4.v3._grain_mask(voiced[:, span], rho, counts) & complete & (f0 > 55.)
        support &= base["voicing"][:, ::2][:, span] > .5
        lag = (FS / f0.clamp(55., 420.)).round().long().clamp(115, 872)
        period = v4.v2._periodicity(wy, lag)
        terms["voiced_period"] = v4.v2._mean(F.relu(rho - period - .05), support)
        t = torch.arange(wy.size(1), device=y.device) * hop + win // 2
        idx = torch.minimum(((t - 1024 + 256) // 512).clamp_min(0), counts[:, None] - 1)
        diff = (tilt_y - tilt_x).gather(1, idx)
        mean = diff.masked_fill(~support, 0.).sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)
        terms["voiced_tilt"] = v4.v2._mean(
            F.relu((diff - mean).abs() - .35) + .25 * F.relu(diff.abs() - 1.2), support)
        terms["loss"] = sum(terms[name] * weight for name, weight in self.weights.items())
        return terms


class FrozenMRD(nn.Module):
    """Intermediate disc_v6 complex MRD maps only. No trainable teacher,
    terminal scores, period discriminator, augmentation or gain adjustment.
    """

    def __init__(self, state):
        super().__init__()
        from exp_phys.gan_discriminator import ResSpecDisc
        if state.get("arch") != "v6_native48_11era":
            raise ValueError("unexpected disc_v6 architecture")
        for name in ("mrds24", "mrds48"):
            modules = nn.ModuleList(ResSpecDisc(n, n // 4, complex_ch=True)
                                    for n in (512, 1024, 2048))
            modules.load_state_dict({k[len(name) + 1:]: v for k, v in state["state_dict"].items()
                                     if k.startswith(name + ".")}, strict=True)
            setattr(self, name, modules)
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @staticmethod
    def _features(mrd, x, active):
        z = torch.stft(x, mrd.n_fft, mrd.hop, window=mrd.window, return_complex=True)
        mag = z.abs()
        h = torch.stack((mag.clamp_min(1e-5).log(), mag.clamp_min(1e-8).pow(.3),
                         z.real / (mag + 1e-4), z.imag / (mag + 1e-4)), 1)
        maps = []
        for conv in mrd.convs:
            h = F.leaky_relu(conv(h), .1)
            mask = F.interpolate(active[:, None].float(), size=h.size(-1), mode="nearest")[:, :, None]
            maps.append((h * mask).sum(-1) / mask.sum(-1).clamp_min(1.))
        return maps

    def forward(self, y, batch, base):
        total = y.sum() * 0.
        rates = batch["target_sr"].tolist()
        groups = {}
        for i, (n, rate) in enumerate(zip(batch["sizes"], rates)):
            groups.setdefault((n, rate == FS), []).append(i)
        for (n, full), rows in groups.items():
            active = base["Psub"][rows, :(n + HOP - 1) // HOP].detach() > 0
            a, b = y[rows, :n], batch["pcm"][rows, :n].detach()
            losses = []
            for high, modules in ((False, self.mrds24), (True, self.mrds48)):
                if high and not full:
                    continue
                pred, target = (a, b) if high else tuple(
                    F.avg_pool1d(x[:, None], 2, 2)[:, 0] for x in (a, b))
                for mrd in modules:
                    # Reflection padding requires a complete half window.
                    if pred.size(1) <= mrd.n_fft // 2:
                        continue
                    with torch.no_grad():
                        gold = self._features(mrd, target, active)
                    maps = self._features(mrd, pred, active)
                    for p, r in zip(maps, gold):
                        scale = r.abs().mean(-1).clamp_min(1e-5)
                        losses.append(((p - r).abs().mean(-1) / scale).mean())
            if losses:
                total = total + len(rows) / len(y) * torch.stack(losses).mean()
        return total


def load_frozen_mrd(path=None, device="cpu"):
    if path is None or not Path(path).is_file():
        return None
    return FrozenMRD(torch.load(path, map_location="cpu", weights_only=True, mmap=True)).to(device)

