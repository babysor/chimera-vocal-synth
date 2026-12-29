"""96 kHz spoken V6 aperture (cm²), isolated from the r7.3 tract.

diff_glottis_v6_r73 renders a batch. GlottisLoopRef.forward / reverse run the
same cycle law one tick at a time in FP64. glottis_cuda_source() emits both
directions for the lane owning Ag. Run this file with python -B for CPU checks.

The source command effort_pressure is in cmH2O. Psub (lung boundary), p_sub
(last tracheal node), p_supra and dp are in dyn/cm². Pass dp at audio rate for
feedback replay. The fused step takes the two pre-update nodes directly.
The deterministic path takes f0_now, with optional realized motor sidebands.
seeded=True reconstructs the spoken Route A draws including the jitter floor.
Neither path changes tract geometry, aspiration gains or the acoustic solver.

CPU verification on 2026-12-27 UTC with synthetic controls and the Route A
female profile covered 10 wraps, a pressure drop and an unvoiced stop.
Worst relative VJP error was 3.27e-8. All 17 Torch gradient groups were
finite. Max aperture difference from FP64 was 6.85e-15 cm². Separating
effort removed the fixture's 1.0894 excursion gain and returned peak/RMS
to 1.000000/1.000000. Guarded UV MAE was 3.65e-5 cm² at 100 and 200 Hz.
The 21-word state adds 1008/924 bytes at k=32/24 (FP32, tile 8). No CUDA
execution or Rust clip parity is claimed by these local checks.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch


def _base_module():
    # Do not depend on which copy of waveguide_v4_cuda Worker 1 has on sys.path.
    path = Path(__file__).resolve().with_name("waveguide_v4_cuda.py")

    spec = importlib.util.spec_from_file_location("_glottis_v4_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_w = _base_module()
_X = _w._X
FS, CM_H2O = _w.FS, _w.CM_H2O
GLOT_V6_NAMES = _w.GLOT_V6_NAMES
glot_v6_from_route_a_config = _w.glot_v6_from_route_a_config
zipper_pulse_v6 = _w.zipper_pulse_v6
_DP0 = 6.4 * CM_H2O
_DP_RATE, _VOICE_RATE = math.tau * 30, math.tau * 45
_DP_A, _VOICE_A, _SM_A = (-math.expm1(-r / FS) for r in (_DP_RATE, _VOICE_RATE, 250.))

# Each entry is one real in a replay plane. q == 0 marks an empty cache only
# at reset. phase_err carries the low part through a float32 wrap.
GLOT_STATE_NAMES = tuple("""phase phase_err dp_sm dp_acc dp_cnt dp_cycle
static_sm amp_sm closure_sm gap_sm voicing_sm q sk sh zw ef hz asym
cycle_period_scale cycle_amp alt""".split())
GLOT_STATE_WORDS = len(GLOT_STATE_NAMES)
_FRAME_DEFAULTS = dict(voicing=1., abduction=0., closure=0., d_asym=0., d_gap=0.,
                       tail=0., contact=0., sonorant=0., vowel_gate=1.,
                       s_oq=0., s_asym=0., s_asp=0., period_scale=1.,
                       cycle_amp=1., source_drift=0., return_jitter=0., fry=0., tail_creak=0.)
GLOT_FRAME_NAMES = ("f0_hz", "oq", "skew", "sharp", "effort_pressure", *_FRAME_DEFAULTS)


def shared_bytes_delta(k, tile=8, itemsize=4):
    """Extra bytes in starts + tape. Reuse the Ag slot, keep live state in registers."""
    if min(k, tile, itemsize) <= 0:
        raise ValueError("positive k, tile and itemsize required")
    return GLOT_STATE_WORDS * ((k + tile - 1) // tile + tile) * itemsize


def _pos(x, a, b):
    # _X's pos is strict. Its predicate is a discrete choice in the transpose.
    if isinstance(x, _X):
        return _w._if(x, a, b)
    if not torch.is_tensor(a) and not torch.is_tensor(b):
        a = x.new_tensor(a)
    return torch.where(x > 0, a, b)


def _lo(x, a):
    return _w._max(x, a) if isinstance(x, _X) else x.clamp_min(a)


def _hi(x, a):
    return _w._min(x, a) if isinstance(x, _X) else x.clamp_max(a)


def _clip(x, a, b):
    return _hi(_lo(x, a), b)


def _smooth(a, b, x):
    u = _clip((x - a) / (b - a), 0., 1.)
    return u * u * (3 - 2 * u)


def _exp(x):
    return _w._exp(x) if isinstance(x, _X) else torch.exp(x)


def _octaves(ref, base):
    x = ref / base
    v = _X("log", x) / math.log(2.) if isinstance(x, _X) else torch.log2(x)
    return _lo(v, 0.)


def _anatomy(p):
    # Same discrete body selection as _prepare_controls. Learning openPhase
    # changes contact spread, not the speaker's pressure threshold.
    return _pos(.95 - p["k"], 1., 0.)


def _gate(dp_sm, prior_static, prior_closed, p):
    k2 = p["k"] * p["k"]
    thr = (3. + .4 * _anatomy(p)) * CM_H2O
    adduct = 1. - _smooth(.08 * k2, .22 * k2, prior_static)
    return _smooth(.8 * thr, 1.6 * thr, dp_sm), adduct * (1. - prior_closed)


def _effort(pressure_cm):
    return _clip((abs(pressure_cm) - 2.2) / 10., 0., 1.)


def _tail_rel(tail, p):
    return _clip(1. + 4.5 * (.040 + .005 * _anatomy(p)), 0., 1.8) * tail


def _motor(base, delta, gain, lower, upper):
    # H:3514-18 skips the *outer* clamp for a zero residual. Retain the
    # derivative at zero where base is already inside the legal interval.
    value = base + gain * _clip(delta, -.20, .20)
    return _pos(abs(delta), _clip(value, lower, upper), value)


def _gap_target(x, p, amplitude):
    gap = _clip(p["posteriorGap"] + .015 * _tail_rel(x["tail"], p), 0., .10)
    gap = _clip(gap + _clip(x["s_asp"], 0., .085), 0., .14)
    gap = _motor(gap, x["d_gap"], .08, 0., .12)
    return _lo(gap * amplitude * _w._POST, 0.)


def _cache_values(x, p, dp_cycle, voice, prior_static, traced):
    """H:3348-3433,3514 and G:741-938. Arguments are sampled at cache fill."""
    delta = _effort(x["effort_pressure"]) - .5
    td, bd = p["tension"] - .5, p["brightness"] - .25
    son = .60 * p["sonorantShadeScale"] * x["sonorant"]
    tail, sd = x["tail"], x["source_drift"]
    bias = _clip(p["adductionBias"] - .16 * td + (.08 + .005 * _anatomy(p)) * tail,
                 -.34, .24)
    bias = _clip(bias + _clip(x["s_oq"], -.24, .28), -.38, .34)
    base = _lo(x["oq"] - .18 * delta + bias + sd, .28)
    hr = _clip((.91 - base) / .30, .22, 1.)
    norm = _clip(dp_cycle / _DP0, .30, 1.40)
    drop, lift = _lo(1. - norm, 0.), _lo(norm - 1., 0.)
    obs = 1. - _clip(p["obstruentProtect"], 0., 1.) * (1. - _clip(x["vowel_gate"], 0., 1.))
    dd = drop * obs
    soft = (1. - _smooth(.15, .90, voice)) * obs
    pc, oc = p["dpCouple"], p["onsetCouple"]
    d = _clip(p["oqDyn"], .40, 2.40)
    modern = abs(p["oqDyn"] - 1.)
    down = _pos(modern, _clip((base - .32) / .30, .25, 1.), hr)
    pt = pc * (.24 * dd - _pos(modern, .14, .06) * lift)
    ot = oc * .18 * soft
    q = base + d * (_pos(-pt, down, hr) * pt + _pos(-ot, down, hr) * ot)
    q = _lo(q, _pos(modern, .22, .25)) + .98 * _lo(prior_static, 0.)
    ref = _clip(x["f0_hz"], 55., 420.)
    hi = _octaves(ref, 180.)
    hf = _clip(p["highF0Smooth"], 0., 1.)
    q = q + .36 * hi + hf * (_lo(.855 - q, 0.) * (1. - _exp(-.72 * hi)) - .36 * hi)
    cap = _clip(p["v6OqCap"], .65, .88)
    knee = cap - .14
    q = _pos(q - knee, knee + .14 * (1. - _exp(-(q - knee) / .14)), q)
    q = _hi(_lo(q, .24), cap) * (1. - x["fry"]) + .16 * x["fry"]

    lag = _clip(p["mucosalLag"] + .06 * bd, -.08, .10)
    sk0 = x["skew"] + lag
    sk = _clip(sk0 - .08 * sd - pc * .05 * drop, .45, .80)
    if traced:
        sh = _clip(x["sharp"], .24, .96)  # Already zip_sharp, not closure_sharpness.
    else:
        sh2 = _clip(p["skew2"] + .25 * td + .20 * bd - .18 * son, .30, .95)
        dyn = d * (.12 * delta - pc * (.26 * dd - _pos(modern, .14, .08) * lift)
                   - oc * .22 * soft)
        sh = _clip(sh2 + .35 * (x["sharp"] * (1. - .42 * son) - .35) + dyn - .25 * sd,
                   .24, .96)
    dz = 1. + d * (pc * (.65 * dd - _pos(modern, .28, .15) * lift) + oc * .55 * soft)
    df = 1. + d * (pc * (.50 * dd - _pos(modern, .24, .12) * lift) + oc * .45 * soft)
    rel = _tail_rel(tail, p)
    wedge = _clip(p["zipperWedgeMs"] * (1. - .35 * bd) * (1. + .35 * son + .22 * rel),
                  .05, .55)
    fillet = _clip(p["returnFilletMs"] * (1. - .35 * bd) * (1. + .30 * son + .20 * rel),
                   .02, .28)
    contact = _pos(x["contact"] - 1.e-6, _hi(x["contact"], 1.), 0.)
    extra = p["openPhase"] * contact * _clip(p["femaleContactWiden"], 0., 1.5)
    wedge = _hi(wedge * (1. + extra / (1. - _clip(sk0, .45, .80))), .55)
    high = 1. / (1. + .35 * hf * _octaves(ref, 195.))
    zw = _clip(wedge * high * (1. - .30 * delta + .8 * sd) * _lo(dz, .50), .04, 1.30)
    ef = _clip(fillet * high * (1. - .25 * delta) * _lo(df, .50), .02, .85)
    ef = _clip(ef / (1. + .28 * _clip(p["closureRebound"], 0., 1.) * _octaves(ref, 170.)),
               .02, .85)
    rj = _clip(x["return_jitter"], -.45, .55)
    zw = _clip(zw * (1. + .70 * rj), .04, 1.30)
    ef = _clip(ef * (1. + rj), .02, .85)
    asym = p["glottalReturnAsym"] + _clip(x["s_asym"], -.48, .48)
    asym = _pos(abs(x["s_asym"]), _clip(asym, -.64, .64), asym)
    asym = _motor(asym, x["d_asym"], 1., -.6, .8)
    hz = _clip(x["f0_hz"] / x["period_scale"], 45., 480.)
    return dict(q=q, sk=sk, sh=sh, zw=zw, ef=ef, hz=hz, asym=asym,
                cycle_period_scale=x["period_scale"], cycle_amp=x["cycle_amp"])


def _area(pulse, dp, p, s):
    ac = _clip((dp - s["dp_sm"]) / _DP0, -1.2, 1.2)
    pulse = _clip(pulse * (1. + .25 * p["subglottalCouple"] * ac), 0., 1.35)
    vib = s["amp_sm"] * s["cycle_amp"] * s["voicing_sm"] * pulse
    gap = s["gap_sm"] * s["voicing_sm"] * (1. - _hi(pulse, 1.))
    return _lo(vib + (s["static_sm"] + gap) * (1. - .92 * s["closure_sm"]), 0.)


def phrase_tail(t, start, end):
    """Rust phrase_tail at times t in seconds, using the actual phrase bounds."""
    span = torch.as_tensor(end, device=t.device, dtype=t.dtype) - start
    return _pos(span - .05, _smooth(.72, .90, (t - start) / span.clamp_min(.05)), 0.)


def vowel_source_controls(t, spans, prior_voice):
    """H:3368-3433. t [T] seconds, spans [B,S,5] or [S,5], prior_voice [B,T].

    Columns are t0, t1, d_oq, d_asym, d_asp. Only contact bridges vowels.
    The three returned deltas precede P2. Invalid short spans have no effect.
    """
    spans = torch.as_tensor(spans, dtype=prior_voice.dtype, device=prior_voice.device)
    if spans.ndim == 2:
        spans = spans[None]
    if spans.ndim != 3 or spans.shape[-1] != 5 or spans.shape[0] not in (1, len(prior_voice)):
        raise ValueError("expected [B,S,5] source spans")
    start, end = spans[..., 0:1], spans[..., 1:2]
    dur = end - start
    valid = dur > .006
    r = (.32 * dur).clamp(.012, .036)
    dist = torch.maximum(start - t, t - end)
    u = (1. - dist / r).clamp(0., 1.)
    weight = (.5 - .5 * torch.cos(math.pi * u)) * valid
    mass = weight.sum(1)
    bridge = (valid & (end <= t)).any(1) & (valid & (t <= start)).any(1)
    contact = mass.clamp_max(1.)
    contact = contact + (1. - contact) * prior_voice * bridge
    accum = torch.bmm(weight.transpose(1, 2), spans[..., 2:])
    source = torch.where((mass > 1.e-6)[..., None], accum / mass.clamp_min(1.)[..., None], 0.)
    so, sa, sg = source.unbind(-1)
    return dict(contact=contact, s_oq=so.clamp(-.24, .28),
                s_asym=sa.clamp(-.48, .48), s_asp=sg.clamp(-.02, .085))


def _gauss(seed, n):
    """Rust math.rs Rng::gauss, four mulberry32 uniforms per draw."""
    s = np.arange(1, n * 4 + 1, dtype=np.uint32) * np.uint32(0x6d2b79f5) + np.uint32(seed)
    a = (s ^ (s >> 15)) * (s | 1)
    a ^= a + ((a ^ (a >> 7)) * (a | 61))
    u = (a ^ (a >> 14)).astype(np.float64) / 4294967296.
    return (u.reshape(n, 4).sum(1) - 2.) * 1.7320508


def _drift(n):
    # srcDriftFix=1. The first decimated update occurs on sample zero.
    a = np.exp((-math.tau * 32 / FS) * np.array([.5, 1.5, 4.5]))
    innovations = _gauss(9187, 3 * n).reshape(n, 3) * np.sqrt(1. - a * a)
    y = np.zeros(3)
    values = np.empty(n)
    for i, step in enumerate(innovations):
        y = a * y + step
        values[i] = (y[0] + y[1] / 2. + y[2] / 3.) / 1.4
    return values


def _lag(v, initial=0.):
    return torch.nn.functional.pad(v[:, :-1], (1, 0), value=initial)


def _timing(x, p, ticks, seeded, variable_period, tail_creak):
    """Find discrete refresh samples. Preserve derivatives of the realized phase.

    For seeded cycles the next boundary depends on the previous wrap's roughness.
    Search the monotone F0 integral once per cycle. No sample-by-sample Torch loop.
    """
    f0 = x["f0_hz"]
    integrated = f0.cumsum(1, dtype=torch.float64) / FS
    if not seeded and not variable_period and tail_creak is None:
        turn = integrated.floor()
        wrap = turn != _lag(turn)
        return (integrated - turn).to(f0.dtype), torch.where(wrap, ticks, 0).cummax(1).values

    b, n = f0.shape
    # The Rust clamp on period_scale gives a bound on the number of wraps.
    max_wraps = int((integrated[:, -1].detach().max() / .55).ceil().item())
    one = torch.ones_like(integrated[:, :1])
    period = [one]
    amplitude = [x["cycle_amp"][:, :1].double()]
    wraps = [torch.zeros_like(one, dtype=torch.long)]
    boundary = one
    strength = .06 if seeded and tail_creak is None else x["tail_creak"]
    creak = strength * x["tail"] * _smooth(6.8, 4.4, x["effort_pressure"])
    dip = .28 * creak
    x["fry"] = torch.maximum(x["fry"], .15 * creak)
    if seeded:
        anatomy = _anatomy(p)
        rough = (x["tail"] * (.15 - .10 * anatomy)).clamp_max(.45)
        draws = f0.new_tensor(_gauss(777, 2 * max_wraps).reshape(-1, 2), dtype=torch.float64)
    for j in range(max_wraps):
        idx = torch.searchsorted(integrated.detach(), boundary.detach())
        wraps.append(idx)
        at = idx.clamp_max(n - 1)
        d = dip.gather(1, at).double()
        alt = 1 if j % 2 == 0 else -1
        if seeded:
            r = rough.gather(1, at).double()
            scale = 1. + (.0018 + .0245 * r) * draws[j, 0]
            amp = 1. + .22 * r * draws[j, 1]
        else:
            scale = x["period_scale"].gather(1, at).double()
            amp = x["cycle_amp"].gather(1, at).double()
        amplitude.append((amp - (.35 * d if alt > 0 else 0.)).clamp_min(.12))
        scale = (scale + .08 * d * alt).clamp(.55, 1.8)
        # The crossing sample still belongs to the OLD period.
        hit = integrated.detach().gather(1, at)
        residual = (hit - boundary) / period[-1].detach()
        boundary = hit + (1. - residual) * scale.detach()
        period.append(scale)

    edges = torch.cat(wraps, 1)
    ids = torch.searchsorted(edges, ticks.expand(b, -1).contiguous(), right=True) - 1
    start = edges.gather(1, ids)
    scales = torch.cat(period, 1).gather(1, ids)
    phase = (f0.double() / _lag(scales, 1.)).cumsum(1) / FS - ids
    x["period_scale"] = scales.to(f0.dtype)
    x["cycle_amp"] = torch.cat(amplitude, 1).gather(1, ids).to(f0.dtype)
    if seeded:
        drift = f0.new_tensor(_drift((n + 31) // 32))
        x["source_drift"] = drift[ticks // 32] * (.05 + .03 * anatomy)
        ret = f0.new_tensor(_gauss(0x51a73c11, max_wraps + 1))
        strength = .14 - .02 * anatomy
        asp = x["s_asp"].clamp_min(0.) * (.65 + .35 * anatomy)
        x["return_jitter"] = ret[ids] * (strength + 2. * asp).clamp(0., .35)
    return phase.to(f0.dtype), start


def diff_glottis_v6_r73(f0_hz, voicing, oq, skew, sharp, abduction, Psub, t_len, hop, params,
                        *, effort_pressure=None, dp=None, d_asym=None, d_gap=None,
                        closure=None, tail=None, contact=None, sonorant=None, vowel_gate=None,
                        traced=False, gate_unvoiced=True, feedback=None, src_spans=None,
                        seeded=False, motor=None, tail_creak=None,
                        s_oq=None, s_asym=None, s_asp=None):
    """Differentiable Ag [B,T]. Same positional arguments as diff_glottis_v6.

    Each channel may be [B,T], [B,ceil(T/hop)] or constant. Knots are at
    i*hop, with an optional right endpoint. Commands hold at hop 128 and
    interpolate linearly otherwise. Cycle sidebands hold until the next
    knot. Sample-rate channels pass through unchanged. Use the
    native voicing/abduction when sub-knot transitions must be exact.

    effort_pressure is source.pressure * gate in cmH2O, before the nasal,
    tail and P2 cuts. If absent the legacy estimate Psub / CM_H2O is used.
    dp is the instantaneous differential pressure in CGS. Omitting dp makes
    this an open-loop render driven by Psub. With both channels present
    the glottis derivative w.r.t. the lung boundary alone is exactly zero.

    By default traced=True takes observed voicing and zip_sharp. Its optional
    gate_unvoiced guard suppresses residual vibration and gap during closure
    or abduction. Disable it for already exact voicing. The physical static
    area is always retained. traced=False takes pre-cache closure_sharpness
    and runs the native 45 Hz pole, with voicing=1 for Rust's full command.
    feedback explicitly overrides the pole choice, independent of sharpness.
    oq is the current source OQ including P2, or None for the spoken law.
    Use pre-cache inputs for exact wrap timing. A sparse prior-cache trace
    cannot recover missing cycles. contact defaults to no spans. tail is
    phrase_tail, and d_asym/d_gap are raw P2 d[4]/d[5], before clamping.

    f0_hz is f0_now after pitch glide, drift and any fry pitch pull. seeded
    reproduces Route A v6Perturb=0, srcDriftFix=1, zero base roughness and
    fresh Rust seeds. Alternatively motor supplies period_scale, cycle_amp,
    source_drift, return_jitter and/or fry at refresh. The first two are
    realized factors, the next two are scaled additive draws. The default
    is the deterministic closed-loop reference without random draws.
    Set tail_creak=.06 for Route A's alternating phrase end. Omit it
    when motor already supplies the realized alternating factors.
    """
    if t_len <= 0 or hop <= 0 or f0_hz.ndim != 2 or not f0_hz.is_floating_point():
        raise ValueError("positive t_len and hop and floating [B,F] f0_hz required")
    if seeded and motor:
        raise ValueError("choose seeded draws or explicit motor samples")
    b, device, dtype = len(f0_hz), f0_hz.device, f0_hz.dtype
    ticks = torch.arange(t_len, device=device)
    i, frac = ticks // hop, (ticks % hop).to(dtype) / hop
    frames = (t_len + hop - 1) // hop

    def tensor(a):
        return torch.as_tensor(a, dtype=dtype, device=device)

    def expand(a, held=hop == 128):
        a = tensor(a)
        if a.ndim == 0:
            return a.expand(b, t_len)
        if a.ndim != 2 or len(a) not in (1, b):
            raise ValueError("control must be scalar or [B,F] or [B,T]")
        a = a.expand(b, -1)
        if a.shape[1] in (1, t_len):
            return a.expand(b, t_len)
        if a.shape[1] not in (frames, frames + 1):
            raise ValueError(f"expected {frames} knots (+ optional endpoint) or {t_len} samples")
        if held:
            return a[:, i]
        return torch.lerp(a[:, i], a[:, (i + 1).clamp_max(a.shape[1] - 1)], frac)

    if isinstance(params, dict):
        if set(params) != set(GLOT_V6_NAMES):
            raise ValueError("expected Route A GLOT_V6_NAMES")
        # Route unused columns (e.g. oqDelta with an explicit oq) back to
        # their individual leaves with the same zero VJP as packed params.
        par = torch.cat([tensor(params[k]).reshape(-1, 1).expand(b, 1)
                         for k in GLOT_V6_NAMES], dim=1)
    else:
        par = tensor(params).reshape(-1, len(GLOT_V6_NAMES)).expand(b, -1)
    p = {k: par[:, j:j + 1] for j, k in enumerate(GLOT_V6_NAMES)}

    ps = expand(Psub, False)
    pressure = ps if dp is None else expand(dp, False)
    cm = ps / CM_H2O if effort_pressure is None else expand(effort_pressure)
    effort = _effort(cm)
    x = dict(f0_hz=expand(f0_hz), effort_pressure=cm, skew=expand(skew), sharp=expand(sharp))
    controls = dict(voicing=voicing, abduction=abduction, closure=closure, tail=tail,
                    contact=contact, sonorant=sonorant, vowel_gate=vowel_gate,
                    d_asym=d_asym, d_gap=d_gap, tail_creak=tail_creak,
                    s_oq=s_oq, s_asym=s_asym, s_asp=s_asp)
    if motor:
        if set(motor) - {"period_scale", "cycle_amp", "source_drift", "return_jitter", "fry"}:
            raise ValueError("unknown motor sideband")
        controls.update(motor)
    for k, default in _FRAME_DEFAULTS.items():
        x[k] = expand(default if controls.get(k) is None else controls[k],
                      hop == 128 or k == "tail_creak" or bool(motor and k in motor))
    if oq is None:
        op = (p["openPhase"] + p["foldOpenPhaseBias"]).clamp(-.05, .25)
        off = (p["oqDelta"] - .10 - .02 * _anatomy(p)).clamp(-.26, .26)
        modal = (.78 - .36 * p["tension"] + op + off).clamp(.25, .95)
        cut = (p["foldOpenPhaseBias"].clamp_min(0.) *
               p["obstruentProtect"].clamp(0., 1.) * (1. - x["vowel_gate"].clamp(0., 1.)))
        x["oq"] = ((modal - .07 * (effort - .5)).clamp(.25, .95) - cut).clamp(.25, .95)
    else:
        x["oq"] = expand(oq)
    amplitude = p["amplitude"] * (.45 + .75 * effort)
    dp_sm = _w._smooth_causal(pressure, _DP_RATE)
    static, amp, closed = _w._smooth_causal(
        torch.stack((x["abduction"], amplitude, x["closure"]), 1), 250.).unbind(1)
    prior = _lag(static)
    pg, ag = _gate(dp_sm, prior, _lag(closed), p)
    feedback = not traced if feedback is None else feedback
    voice = x["voicing"]
    if feedback:
        voice = _w._smooth_causal(pg * ag * voice, _VOICE_RATE)
    elif gate_unvoiced:
        voice = voice * ag
    if src_spans is not None:
        if any(v is not None for v in (s_oq, s_asym, s_asp)):
            raise ValueError("supply source deltas or source spans")
        prior_voice = _lag(voice) if feedback else x["voicing"]
        knots = torch.arange(0, t_len, hop, device=device)
        src = vowel_source_controls(knots.to(dtype) / FS, src_spans, prior_voice[:, knots])
        if contact is not None:
            del src["contact"]
        x.update({k: expand(v) for k, v in src.items()})
    gap = _w._smooth_causal(_gap_target(x, p, amplitude), 250.)

    phase, start = _timing(x, p, ticks, seeded, bool(motor and "period_scale" in motor), tail_creak)
    def cache(v):
        return v.expand(b, t_len).gather(1, start)

    # Pressure accumulation includes tick zero and the wrap tick. The first
    # cache fill is not a drain. Prefixes after a wrap begin one tick later.
    prefix = pressure.cumsum(1, dtype=torch.float64)
    previous = _lag(start)
    count = ticks + 1 - torch.where(previous > 0, previous + 1, 0)
    total = prefix - torch.where(previous > 0, prefix.gather(1, previous), 0.)
    cycle = cache(torch.where(ticks == 0, _DP0, total / count)).to(dtype)
    c = _cache_values({k: cache(v) for k, v in x.items()}, p, cycle, cache(voice),
                      cache(prior), traced)
    scale = .001 * c["hz"]
    pulse = zipper_pulse_v6(phase, c["q"], c["sk"], c["sh"],
                            (scale * c["zw"]).clamp(.004, .28),
                            (scale * c["ef"]).clamp(.002, .24), c["asym"],
                            p["closureRebound"], p["openSkew"])
    c.update(amp_sm=amp, gap_sm=gap, static_sm=static, closure_sm=closed,
             dp_sm=dp_sm, voicing_sm=voice)
    area = _area(pulse, pressure, p, c)
    # Keep the mathematically zero partial available to autograd when both
    # physical pressures are explicit and the tract alone depends on Psub.
    return area + 0. * ps if dp is not None and effort_pressure is not None else area


# Scalar lowering. The fourth-order quadrature is unrolled in this graph.
def _zipper_pulse_expr(ph, c, p):
    scale = c["hz"] * .001
    width = _clip(scale * c["zw"], .004, .28)
    eps = _clip(scale * c["ef"], .002, .24)
    centre = _hi(c["q"], .95 - width * (_w.GL_Y[3] - .5))
    reb = _clip(p["closureRebound"], 0., 1.)
    acc = _clip(.58 + c["asym"] + .20 * reb, 0., .98)
    sh = c["sh"]
    slope = .5 * math.pi * sh * (1. + acc)
    exponent = 2. * _clip(p["openSkew"], .55, 1.85)
    total = 0.
    for y, w in zip(_w.GL_Y, _w._WB):
        contact = centre + width * (y - .5)
        tp = contact * c["sk"]
        tc = contact - tp
        eps2 = _lo(slope * eps / tc, .008) ** 2
        end = (1. - tp) / tc

        def rounded(z):
            return .5 * (z + _w._sqrt(z * z + eps2))

        floor = rounded(_lo(-slope * _lo(end - 1., 0.), -2.))
        # sin² avoids cancellation at phase zero. Guard the log in *both*
        # branches, since SSA evaluates the unused opening during closure.
        sine = abs(_X("sin", .5 * math.pi * ph / tp))
        opening = _pos(ph, _exp(exponent * _X("log", _lo(sine, 1.e-20))), 0.)
        u = (ph - tp) / tc
        ua = u * (1. - acc + acc * u)
        raw = _pos(u - 1., _lo(-slope * (u - 1.), -2.),
                   (1. - sh) * (.5 + .5 * _X("cos", math.pi * ua))
                   + sh * _X("cos", .5 * math.pi * ua))
        val = _lo(rounded(raw) - floor, 0.) / (rounded(1.) - floor)
        hi = _hi(end, 1.38)
        rt = _clip((u - .78) / (hi - .78), 0., 1.)
        arrest = .055 * reb * _X("sin", math.pi * rt) ** 2 * _exp(-1.8 * rt)
        inside = _hi(_hi(u - .78, hi - u), hi - .84)
        val = _pos(inside, val + arrest * (1. - val), val)
        taper = _clip(contact + .015, .88, .955)
        total = total + w * _pos(tp - ph, opening, val) * (1. - _smooth(taper, 1., ph))
    return _clip(total / sum(_w._WB), 0., 1.)


def _glottis_step_expr(s, x, p, dp, *, traced=False, gate_unvoiced=True, feedback=None):
    """_X graph of (state, frame, profile, previous p_sub-p_supra) -> (state, Ag).

    Update pressure and voice before phase. Fill the empty cache without
    draining the accumulator. At a wrap use the old period to advance and
    the new period to set the contact spread. Finally advance the four
    4 ms poles. A reverse step consumes the *pre*-tick state and the
    *post*-tick state adjoint. Wrap indices are piecewise constant.
    """
    n = {}
    n["dp_sm"] = s["dp_sm"] + _DP_A * (dp - s["dp_sm"])
    acc, cnt = s["dp_acc"] + dp, s["dp_cnt"] + 1.
    pg, ag = _gate(n["dp_sm"], s["static_sm"], s["closure_sm"], p)
    if feedback is None:
        feedback = not traced
    if feedback:
        target = pg * ag * x["voicing"]
        n["voicing_sm"] = s["voicing_sm"] + _VOICE_A * (target - s["voicing_sm"])
    else:
        n["voicing_sm"] = x["voicing"] * ag if gate_unvoiced else x["voicing"]

    # Accumulate in Hz-samples so integer periods land on FS exactly, even
    # when f0/FS isn't representable. Carry addition and conversion residuals
    # separately from the bounded, normalized phase stored for the zipper.
    previous = s["phase"] * FS
    step = x["f0_hz"] / s["cycle_period_scale"] + s["phase_err"]
    advanced = previous + step
    wrap = _pos(FS - advanced, 0., 1.)  # >=, including an exact crossing
    remainder = advanced - FS * wrap
    n["phase"] = remainder / FS
    n["phase_err"] = ((previous - advanced) + step) + (remainder - n["phase"] * FS)
    n["dp_cycle"] = _pos(wrap, acc / cnt, s["dp_cycle"])
    n["dp_acc"] = _pos(wrap, 0., acc)
    n["dp_cnt"] = _pos(wrap, 0., cnt)
    cycle_start = _pos(s["q"], wrap, 1.)
    next_x, alt = _w._glot_motor(s, x, wrap)
    cache = _cache_values(next_x, p, n["dp_cycle"], n["voicing_sm"], s["static_sm"], traced)
    for k, value in cache.items():
        n[k] = _pos(cycle_start, value, s[k])
    n["alt"] = alt
    amplitude = p["amplitude"] * (.45 + .75 * _effort(x["effort_pressure"]))
    for k, value in (("static_sm", x["abduction"]), ("amp_sm", amplitude),
                     ("closure_sm", x["closure"]), ("gap_sm", _gap_target(x, p, amplitude))):
        n[k] = s[k] + _SM_A * (value - s[k])
    pulse = _zipper_pulse_expr(n["phase"], n, p)
    return {**{k: n[k] for k in GLOT_STATE_NAMES}, "Ag": _area(pulse, dp, p, n)}


def _initial():
    return dict(dict.fromkeys(GLOT_STATE_NAMES, 0.), dp_cycle=_DP0,
                cycle_period_scale=1., cycle_amp=1., alt=-1.)


class _GlottisStage:
    """Like _Stage with scalar branches and log for a variable opening exponent.

    Emit the same _X DAG and analytic transpose to scalar FP64 Python and
    CUDA. No PyTorch, finite differences or per-tick AD tape in the reference.
    """
    def __init__(self, traced, gate_unvoiced, feedback):
        def symbols(names):
            return {k: _X("arg") for k in names}
        s, x, p = map(symbols, (GLOT_STATE_NAMES, GLOT_FRAME_NAMES, GLOT_V6_NAMES))
        dp = _X("arg")
        out = _glottis_step_expr(s, x, p, dp, traced=traced,
                                 gate_unvoiced=gate_unvoiced, feedback=feedback)
        self.x = [*s.values(), *x.values(), *p.values(), dp]
        self.y = list(out.values())
        self.order = _w._order(self.y)
        self.forward = self._program(False)
        self.reverse = self._program(True)

    def _emit(self, inputs, seeds, cuda):
        """Return statements and ordered primal or adjoint result expressions."""
        lines, bars = [], {}
        names = dict(zip(self.x, inputs))
        ids = {x: i for i, x in enumerate(self.order)}
        def ref(x):
            if isinstance(x, _X):
                return names[x]
            v = repr(float(x))
            return f"real({v})" if cuda else v

        def cond(a, b, c):
            return f"({a}>0 ? {b} : {c})" if cuda else f"({b} if {a}>0 else {c})"

        def call(op, a):
            name = ("fabs" if op == "abs" else op) if cuda else "math." + ("fabs" if op == "abs" else op)
            return f"{name}({a})"

        def assign(name, rhs, update=False):
            decl = "real " if cuda and not update else ""
            lines.append(decl + name + (" += " if update else " = ") + rhs + (";" if cuda else ""))

        def add(x, rhs):
            if isinstance(x, _X):
                bar = f"b{ids[x]}"
                assign(bar, rhs, x in bars)
                bars[x] = bar

        for x in self.order:
            op = x.op
            if op == "arg":
                continue
            a, *rest = map(ref, x.args)
            if op == "pos":
                rhs = cond(a, *rest)
            elif op == "neg":
                rhs = f"-({a})"
            elif op in ("+", "-", "*", "/"):
                rhs = f"{a} {op} {rest[0]}"
            else:
                rhs = call(op, a)
            names[x] = f"v{ids[x]}"
            assign(names[x], rhs)

        if seeds is None:
            return lines, list(map(ref, self.y))
        for y, seed in zip(self.y, seeds):
            add(y, seed)
        for x in reversed(self.order):
            if x not in bars or x.op == "arg":
                continue
            op, d, v = x.op, bars[x], names[x]
            a, *args = x.args
            ar = ref(a)
            if op == "pos":
                add(args[0], cond(ar, d, ref(0.)))
                add(args[1], cond(ar, ref(0.), d))
            elif op == "neg":
                add(a, f"-{d}")
            elif op == "abs":
                add(a, cond(ar, d, cond(f"-({ar})", f"-{d}", ref(0.))))
            elif op == "sqrt":
                add(a, f"{ref(.5)}*{d}/{v}")
            elif op == "log":
                add(a, f"{d}/{ar}")
            elif op == "exp":
                add(a, f"{d}*{v}")
            elif op == "sin":
                add(a, f"{d}*{call('cos', ar)}")
            elif op == "cos":
                add(a, f"-{d}*{call('sin', ar)}")
            else:
                b, = args
                if op in ("+", "-"):
                    add(a, d)
                    add(b, d if op == "+" else f"-{d}")
                elif op == "*":
                    add(a, f"{d}*{ref(b)}")
                    add(b, f"{d}*{ar}")
                elif op == "/":
                    add(a, f"{d}/{ref(b)}")
                    add(b, f"-({d}/{ref(b)})*{v}")
                else:
                    raise ValueError(op)
        return lines, [bars.get(x, ref(0.)) for x in self.x]

    def _program(self, reverse):
        inputs = [f"z[{i}]" for i in range(len(self.x))]
        seeds = [f"bar[{i}]" for i in range(len(self.y))] if reverse else None
        lines, result = self._emit(inputs, seeds, False)
        lines.append("return (" + ", ".join(result) + ")")
        ns = {"math": math}
        exec("def run(z, bar=None):\n    " + "\n    ".join(lines), ns)
        return ns["run"]


@lru_cache(None)
def _stage(traced=False, gate_unvoiced=True, feedback=None):
    return _GlottisStage(traced, gate_unvoiced, feedback)


def _struct(name, fields):
    return "struct " + name + " { real " + ", ".join(fields) + "; };"


GLOT_STATE_CUDA = _struct("GlottisState", GLOT_STATE_NAMES)


def glottis_cuda_source(*, traced=False, gate_unvoiced=True, feedback=None):
    """Insert after waveguide_v4_cuda's real and FN definitions.

    One owner saves/restores GLOT_STATE_WORDS at the end of each Plane
    via glottis_save/restore, passing the first word after the tract.
    Initialize s via glottis_init(). Populate a frame from glottis_defaults()
    with the native controls. Call glottis_step before advancing acoustics.
    On replay, call glottis_vjp AFTER the tract transpose gives dAg, passing
    the restored pre-step s. bs is in/out, bx, bp and the node bars accumulate.
    Keep the state and bs in the owner lane. Reuse existing Ag storage.
    """
    stage = _stage(traced, gate_unvoiced, feedback)
    fields = [*(f"s.{k}" for k in GLOT_STATE_NAMES),
              *(f"x.{k}" for k in GLOT_FRAME_NAMES),
              *(f"p.{k}" for k in GLOT_V6_NAMES), "dp"]
    seeds = [*(f"bs.{k}" for k in GLOT_STATE_NAMES), "dAg"]
    fw, out = stage._emit(fields, None, True)
    bw, bars = stage._emit(fields, seeds, True)

    def values(nums):
        return ", ".join(f"real({float(v)!r})" for v in nums)

    init = values(_initial().values())
    defaults = values(_FRAME_DEFAULTS.get(k, 0.) for k in GLOT_FRAME_NAMES)
    packed = ", ".join(f"src[{j}]" for j in range(GLOT_STATE_WORDS))
    head = "const GlottisFrame& x, const GlottisParams& p, real p_sub, real p_supra"
    code = [GLOT_STATE_CUDA, _struct("GlottisFrame", GLOT_FRAME_NAMES),
            _struct("GlottisParams", GLOT_V6_NAMES),
            f"static_assert(sizeof(GlottisState)=={GLOT_STATE_WORDS}*sizeof(real), \"glottis stride\");",
            "FN GlottisState glottis_init() { return {" + init + "}; }",
            "FN GlottisFrame glottis_defaults() { return {" + defaults + "}; }",
            "FN void glottis_save(real* dst, const GlottisState& s) {",
            *(f"dst[{j}] = s.{key};" for j, key in enumerate(GLOT_STATE_NAMES)), "}",
            "FN GlottisState glottis_restore(const real* src) { return {" + packed + "}; }",
            f"FN real glottis_step(GlottisState& s, {head}) {{",
            "const real dp = p_sub - p_supra;", *fw,
            "s = GlottisState{" + ", ".join(out[:-1]) + "};", "return " + out[-1] + ";", "}",
            f"FN void glottis_vjp(const GlottisState& s, {head}, real dAg,",
            "    GlottisState& bs, GlottisFrame& bx, GlottisParams& bp, real& b_sub, real& b_supra) {",
            "const real dp = p_sub - p_supra;", *bw,
            "bs = GlottisState{" + ", ".join(bars[:GLOT_STATE_WORDS]) + "};"]
    for name, bar in zip(fields[GLOT_STATE_WORDS:-1], bars[GLOT_STATE_WORDS:-1]):
        if bar != "real(0.0)":
            code.append(f"b{name} += {bar};")
    code.extend([f"b_sub += {bars[-1]};", f"b_supra -= {bars[-1]};", "}"])
    return "\n".join(code) + "\n"


class GlottisLoopRef:
    """NumPy FP64 reference for one tract lane, including checkpoint adjoints.

    ref = GlottisLoopRef(profile)
    ag = ref.forward(p_sub=trachea, p_supra=supra, f0_hz=f0, oq=q,
                     skew=sk, sharp=sh, effort_pressure=cm, closure=cl)
    bars = ref.reverse(dAg)   # bars["p_sub"], bars["params"], bars["state0"], ...

    forward takes a 1-D dp or two node pressures. Supply scalar or [T] frame
    values. The reference stores pre-tick states for the last call. To stream
    in chunks, pass state0=ref.state and propagate state0 bars backwards.
    step(state, frame, p_sub, p_supra) has no side effects on the tape.
    """
    def __init__(self, params, *, traced=False, gate_unvoiced=True, feedback=None):
        self.stage = _stage(traced, gate_unvoiced, feedback)
        if isinstance(params, dict):
            if set(params) != set(GLOT_V6_NAMES):
                raise ValueError("expected Route A GLOT_V6_NAMES")
            params = [params[k] for k in GLOT_V6_NAMES]
        self.params = tuple(np.asarray(params, np.float64).reshape(len(GLOT_V6_NAMES)).tolist())
        self.state = _initial()
        self.tape = None

    @staticmethod
    def initial_state():
        return _initial()

    @staticmethod
    def _frame(controls):
        missing = set(GLOT_FRAME_NAMES) - controls.keys() - _FRAME_DEFAULTS.keys()
        extra = controls.keys() - set(GLOT_FRAME_NAMES)
        if missing or extra:
            raise ValueError(f"missing frame fields {sorted(missing)}, unknown {sorted(extra)}")
        return {**_FRAME_DEFAULTS, **controls}

    def step(self, state, frame, p_sub, p_supra):
        x = self._frame(frame)
        args = (tuple(float(state[k]) for k in GLOT_STATE_NAMES)
                + tuple(float(x[k]) for k in GLOT_FRAME_NAMES)
                + self.params + (float(p_sub) - float(p_supra),))
        result = self.stage.forward(args)
        return dict(zip(GLOT_STATE_NAMES, result[:-1])), result[-1]

    def forward(self, dp=None, *, p_sub=None, p_supra=None, state0=None, **controls):
        self.nodes = dp is None
        if self.nodes:
            if p_sub is None or p_supra is None:
                raise ValueError("supply dp or both p_sub and p_supra")
            dp = np.asarray(p_sub, np.float64) - np.asarray(p_supra, np.float64)
        elif p_sub is not None or p_supra is not None:
            raise ValueError("provide just one pressure representation")
        dp = np.asarray(dp, np.float64)
        if dp.ndim != 1 or not len(dp):
            raise ValueError("expected a nonempty 1-D pressure trace")
        x = self._frame(controls)
        self.scalar = {k for k, v in x.items() if np.ndim(v) == 0}
        if self.nodes:
            if np.ndim(p_sub) == 0:
                self.scalar.add("p_sub")
            if np.ndim(p_supra) == 0:
                self.scalar.add("p_supra")
        n, ns = len(dp), GLOT_STATE_WORDS
        self.tape = np.empty((n, len(self.stage.x)), np.float64)
        for i, k in enumerate(GLOT_FRAME_NAMES, ns):
            self.tape[:, i] = np.broadcast_to(np.asarray(x[k], np.float64), (n,))
        self.tape[:, ns + len(GLOT_FRAME_NAMES):-1] = self.params
        self.tape[:, -1] = dp
        initial = _initial() if state0 is None else state0
        state = tuple(float(initial[k]) for k in GLOT_STATE_NAMES)
        ag = np.empty(n, np.float64)
        forward = self.stage.forward
        for i, row in enumerate(self.tape):
            row[:ns] = state
            out = forward(row.tolist())
            state, ag[i] = out[:-1], out[-1]
        self.state = dict(zip(GLOT_STATE_NAMES, state))
        return ag

    def reverse(self, dAg, dstate=None):
        if self.tape is None:
            raise RuntimeError("forward must precede reverse")
        dAg = np.asarray(dAg, np.float64)
        if dAg.shape != (len(self.tape),):
            raise ValueError("dAg must match forward output")
        ns, nf = GLOT_STATE_WORDS, len(GLOT_FRAME_NAMES)
        carry = tuple(float((dstate or {}).get(k, 0.)) for k in GLOT_STATE_NAMES)
        gradients = np.empty((len(dAg), self.tape.shape[1] - ns), np.float64)
        reverse = self.stage.reverse
        for i in range(len(dAg) - 1, -1, -1):
            out = reverse(self.tape[i].tolist(), carry + (float(dAg[i]),))
            carry, gradients[i] = out[:ns], out[ns:]

        def reduce(k, v):
            return float(v.sum()) if k in self.scalar else v

        bars = {k: reduce(k, gradients[:, i]) for i, k in enumerate(GLOT_FRAME_NAMES)}
        bars["params"] = dict(zip(GLOT_V6_NAMES, gradients[:, nf:-1].sum(0)))
        bars["state0"] = dict(zip(GLOT_STATE_NAMES, carry))
        bars["dp"] = gradients[:, -1]
        if self.nodes:
            bars["p_sub"] = reduce("p_sub", bars["dp"])
            bars["p_supra"] = reduce("p_supra", -bars["dp"])
        return bars


def _check_loop(p):
    """Synthetic two-node test. No corpus metrics are inferred from this waveform."""
    n = 5189
    i = np.arange(n)
    u = i / n
    stop = (u > .35) & (u < .72)
    controls = dict(f0_hz=188.35 + 27 * u + 3 * np.sin(10 * u),
                    voicing=(.90 + .044 * np.cos(20 * u)) * ~stop,
                    oq=.621 + .021 * np.sin(4 * u), skew=.614 + .016 * np.cos(7 * u),
                    sharp=.46 + .023 * u, abduction=.015 + .21 * stop,
                    closure=np.where(stop, 1., .014), tail=.1 + .81 * u**4,
                    contact=.56 + .16 * np.sin(3 * u), d_asym=.04 * np.cos(9 * u) + .017,
                    d_gap=.04 + .018 * np.sin(9 * u), effort_pressure=6.4 + .7 * np.sin(7 * u),
                    sonorant=.23 + .14 * u, vowel_gate=.84 + .06 * np.cos(3 * u))
    sub = 6900. - 3300 * stop + 320 * np.cos(.19 * i)
    supra = 660. + 270 * np.sin(.067 * i)
    dp = sub - supra
    rng = np.random.default_rng(730)
    seed = rng.normal(size=n)
    ref = GlottisLoopRef(p)
    ag = ref.forward(p_sub=sub, p_supra=supra, **controls)
    bars = ref.reverse(seed)
    assert np.array_equal(bars["p_sub"], -bars["p_supra"])
    track = dict(zip(GLOT_STATE_NAMES, ref.tape.T))
    # tape[i] is the pre-tick state, so diff[i] spans tick i.
    wraps = np.flatnonzero(np.diff(track["phase"]) < 0)
    assert len(wraps) > 3 and track["voicing_sm"][stop].min() < .01
    assert track["closure_sm"].max() > .98
    starts = np.r_[0, wraps[:-1] + 1]
    means = [dp[a:b + 1].mean() for a, b in zip(starts, wraps)]
    np.testing.assert_allclose(track["dp_cycle"][wraps + 1], means, rtol=2.e-14)

    # Four independent central differences. Phase and refresh decisions stay
    # on the same side of their discontinuities at this perturbation size.
    errors = {}
    for group in ("dp", "f0_hz", "controls", "params"):
        dd = 600. * np.cos(24 * u) if group == "dp" else 0.
        dx = {k: rng.normal(size=n) * (.1 if k != "effort_pressure" else 1.)
              for k in controls if group == "controls" and k != "f0_hz"}
        if group == "f0_hz":
            dx["f0_hz"] = 7. + np.sin(3. * u)
        par = {k: .05 * rng.normal() for k in p} if group == "params" else {}
        vjp = (np.sum(bars["dp"] * dd) + sum(bars[k] @ d for k, d in dx.items())
               + sum(bars["params"][k] * d for k, d in par.items()))

        def objective(h):
            changed = {k: p[k] + h * d for k, d in par.items()}
            frame = {k: controls[k] + h * d for k, d in dx.items()}
            trial = GlottisLoopRef({**p, **changed})
            return seed @ trial.forward(dp + h * dd, **{**controls, **frame})

        h = 2.e-6
        fd = (objective(h) - objective(-h)) / (2. * h)
        errors[group] = abs(fd - vjp) / max(abs(fd), abs(vjp), 1.e-14)
    print(f"FP64 VJP ({len(wraps)} wraps) relative errors",
          " ".join(f"{k}={v:.3g}" for k, v in errors.items()))
    assert max(errors.values()) < 1.e-6, errors

    def leaf(v):
        return torch.tensor(v, dtype=torch.float64, requires_grad=True)

    inp = {k: leaf(v[None]) for k, v in controls.items()}
    dp_t, ps = leaf(dp[None]), leaf(sub[None])
    par = leaf([p[k] for k in GLOT_V6_NAMES])
    result = diff_glottis_v6_r73(**inp, dp=dp_t, Psub=ps, params=par, t_len=n, hop=960)
    (result[0] * torch.from_numpy(seed)).sum().backward()
    all_inputs = {**inp, "dp": dp_t, "Psub": ps, "params": par}
    assert torch.isfinite(result).all()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in all_inputs.values())
    assert torch.count_nonzero(ps.grad) == 0
    np.testing.assert_allclose(result.detach().numpy()[0], ag, atol=2.e-12, rtol=0.)
    for k, v in {**inp, "dp": dp_t}.items():
        np.testing.assert_allclose(v.grad.numpy()[0], bars[k], atol=2.e-10, rtol=1.e-9)
    np.testing.assert_allclose(par.grad.numpy(), [bars["params"][k] for k in GLOT_V6_NAMES],
                               atol=2.e-10, rtol=1.e-9)
    print(f"Torch {len(all_inputs)} finite gradient groups, max |Ag - FP64| "
          f"{np.max(np.abs(result.detach().numpy()[0] - ag)):.3g} cm²")


def _check_effort(p):
    # An isolated +8.94% excursion-gain perturbation at the 7.2 cmH2O
    # operating point. Shape also depends on effort, so independently check
    # both full-waveform ratios against scalar replay, without fitting a gain.
    n = 3904
    cm, adjusted = 7.2, 8.1834
    t = np.arange(n)
    dp = 6200. + 580. * np.sin(.031 * t)
    frame = dict(f0_hz=168.7, oq=.711, skew=.629, sharp=.488, contact=.81)
    ref = GlottisLoopRef(p, traced=True)
    correct = ref.forward(dp, effort_pressure=cm, **frame)
    amp = GLOT_STATE_NAMES.index("amp_sm")
    amp_ref = ref.tape[1:, amp]
    conflated = ref.forward(dp, effort_pressure=adjusted, **frame)
    f0 = torch.tensor([[frame["f0_hz"]]], dtype=torch.float64)
    def render(command):
        return diff_glottis_v6_r73(f0, 1., frame["oq"], frame["skew"], frame["sharp"],
                                   0., adjusted * CM_H2O, n, 960, p, traced=True,
                                   dp=dp[None], contact=frame["contact"],
                                   effort_pressure=command)[0].numpy()

    def levels(a):
        return np.array([a.max(), np.sqrt(np.mean(a * a))])

    old, new = render(None), render(cm)
    gain = levels(ref.tape[1:, amp]) / levels(amp_ref)
    np.testing.assert_allclose(gain, 1.0894, rtol=1.e-14)
    old_ratio, new_ratio = levels(old) / levels(correct), levels(new) / levels(correct)
    np.testing.assert_allclose(old_ratio, levels(conflated) / levels(correct), rtol=1.e-11)
    np.testing.assert_allclose(new_ratio, 1., rtol=1.e-11)
    print(f"Synthetic female gain {gain[0]:.4f} -> 1.0000, "
          f"Ag peak/RMS {old_ratio[0]:.6f}/{old_ratio[1]:.6f} -> "
          f"{new_ratio[0]:.6f}/{new_ratio[1]:.6f}")


def _check_uv(p):
    # A stop and an abducted fricative. The observed voicing knots contain
    # residual voice during both. The unvoiced reference is the independent
    # 4 ms static area with closure compression, not zero aperture.
    n = 12 * 960
    t = np.arange(n)
    anchor = np.arange(13) * 960
    modal = np.array([1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1.])
    cl = (1. - modal) * (anchor < 6 * 960)
    abd = .0005 + .24 * (1. - modal) * (anchor > 6 * 960)
    def pole(knots):
        y = 0.
        a = 1. - math.exp(-1. / (FS * .004))
        result = np.empty(n)
        for j, v in enumerate(np.interp(t, anchor, knots)):
            y += a * (v - y)
            result[j] = y
        return result

    static = pole(abd) * (1. - .92 * pole(cl))
    uv = np.interp(t, anchor, modal) == 0.
    for hz in (100, 200):
        hop = FS // hz
        def knots(v):
            return torch.tensor(np.interp(t[::hop], anchor, v)[None], dtype=torch.float64)

        voice = knots(.04 + .96 * modal)
        def render(guard):
            return diff_glottis_v6_r73(
                knots(170.2 + 9 * modal), voice, knots(.64 + .05 * modal), knots(.6 + .03 * modal),
                knots(.46 + .02 * modal), knots(abd), 7100., n, hop, p, closure=knots(cl),
                effort_pressure=knots(5. + 2.2 * modal), traced=True, gate_unvoiced=guard
            )[0].numpy()
        raw, clean = (np.mean(np.abs(render(g)[uv] - static[uv])) for g in (False, True))
        assert clean < .0005 and clean < raw, (hz, raw, clean)
        print(f"Synthetic {hz} Hz uv_mae {raw:.6g} -> {clean:.6g} cm²")


def _self_test():
    import json

    torch.set_num_threads(1)
    config = Path(__file__).resolve().parents[2] / "configs" / "route_a_v6_p3.json"
    p = glot_v6_from_route_a_config(json.loads(config.read_text()), "female")
    _check_loop(p)
    _check_effort(p)
    _check_uv(p)
    src = glottis_cuda_source()
    assert "FN real glottis_step(" in src and "FN void glottis_vjp(" in src
    print(f"GLOT_STATE_WORDS={GLOT_STATE_WORDS}, FP32 shared_bytes delta (tile=8) "
          f"k=32 +{shared_bytes_delta(32)} B, k=24 +{shared_bytes_delta(24)} B")


if __name__ == "__main__":
    _self_test()
