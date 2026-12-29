#!/usr/bin/env python3
"""Component diagnostics for a no-cavity RouteA_v6_p4_P2v3 Step 0 directory.

Reads traces/{id}_{trace.json,ag96k.f32,ctrl.f32,rust.wav} and the four
rung WAV directories. Replays the current analytical glottis on CPU. The
acoustic comparisons always use the supplied WAVs at their stored levels.
All signed differences and lags are candidate minus reference.

Optional traces/{male,female}_propagation_ir48k.f32 should contain 8192
little-endian float32 samples for a unit Q impulse at 96 kHz index 512.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FS = 48000
BANDS = (50, 300, 1000, 2000, 4000, 8000, 12000)
GLOT_BANDS = (50, 300, 1000, 4000, 8000)
REGIMES = ("all", "vowel", "nasal", "fric_sib", "stop_rel")
REGIME_RULES = dict(
    all="All complete windows. Other masks use the nearest 750 Hz control at the center.",
    vowel="Voicing >= .70, oral minimum >= .52 k² and velum <= .04 k²",
    nasal="Voicing >= .35 and velum >= .18 k²",
    fric_sib="Oral minimum in [.008,.35) k² and (abduction > .06 k², voicing < .55 "
             "or active oral noise site), excluding nasal and stop_rel",
    stop_rel="Spoken PTK envelope > .01 and abduction > .06 k²",
)


def _ratio(a, b):
    return float(a/b) if b > 0 else None


def _corr(x, y):
    a, b = x-x.mean(), y-y.mean()
    r = _ratio(np.sum(a*b), np.sqrt(np.sum(a*a)*np.sum(b*b)))
    return None if r is None else float(np.clip(r, -1, 1))


def _pair(ref, test):
    return dict(rms_ratio=_ratio(np.linalg.norm(test), np.linalg.norm(ref)),
                corr=_corr(ref, test))


def _best_lag(ref, test):
    """Overlap-normalized Pearson correlation at every integer lag within 10 ms."""
    from scipy.signal import correlate
    n = len(ref)
    if np.ptp(ref)==0 or np.ptp(test)==0:
        return dict(lag_samples=None, lag_ms=None, corr=None, matches_minus_11=False)
    radius = min(FS//100, n//2)
    lag = np.arange(-radius, radius+1)
    count = n-np.abs(lag)
    cross = correlate(test, ref, mode="full", method="fft")[n-1+lag]

    def moments(x, start):
        # Only the discarded edges change across lags.
        def total(v):
            left = np.r_[0., np.cumsum(v[:radius])]
            right = np.r_[0., np.cumsum(v[-radius:][::-1])]
            return v.sum()-left[start]-right[n-count-start]
        s = total(x)
        return s, np.maximum(0., total(x*x)-s*s/count)

    a, aa = moments(ref, np.maximum(0, -lag))
    b, bb = moments(test, np.maximum(0, lag))
    denom = np.sqrt(aa*bb)
    corr = np.divide(cross-a*b/count, denom, out=np.full_like(cross, -np.inf), where=denom>0)
    best = int(np.argmax(corr))
    if not np.isfinite(corr[best]):
        return dict(lag_samples=None, lag_ms=None, corr=None, matches_minus_11=False)
    shift = int(lag[best])
    return dict(lag_samples=shift, lag_ms=1000*shift/FS,
                corr=float(np.clip(corr[best], -1, 1)), matches_minus_11=shift == -11)


def _windows(x, rate):
    size = rate//50
    if len(x) < size:
        raise ValueError("less than one complete 20 ms analysis window")
    return np.lib.stride_tricks.sliding_window_view(x, size)[::size//2]


def _envelope(frames):
    return np.sqrt(np.mean(frames**2, axis=1))


def _frames(x, rate, edges):
    """One shared 20 ms FFT per window. No padding or signal rescaling."""
    frames = _windows(x,rate)
    size = frames.shape[1]
    env = _envelope(frames)
    power = abs(np.fft.rfft(frames*np.hanning(size), axis=1))**2
    bins = np.searchsorted(np.fft.rfftfreq(size, 1/rate), edges)
    return env, np.stack([power[:,a:b].sum(1) for a,b in zip(bins, bins[1:])], 1)


def _db(ref, test, edges=BANDS):
    return {f"{a}-{b}":float(10*np.log10(y/x)) if x>0 and y>0 else None
            for a,b,x,y in zip(edges, edges[1:], ref, test)}


def _masks(meta, ctrl, k, count, gate):
    n, m = meta["n_ph"], meta["n_or"]
    # Exact nearest-center ties go to the later knot.
    t = np.minimum(((np.arange(count)+1)*750+50)//100, len(ctrl)-1)
    extra = ctrl[:,n+m:]
    minimum = ctrl[:,n:n+m].min(1)/(k*k)
    av, v, abd = extra[t,2]/(k*k), extra[t,6], extra[t,9]/(k*k)
    ptk = gate._ptk_envelope(minimum, extra[:,9], k, 750)[t]
    a = minimum[t]
    oral = (extra[t,11]>=0)&(extra[t,12]>0)
    nasal = (av>=.18)&(v>=.35)
    release = (ptk>.01)&(abd>.06)
    return dict(all=np.ones(count, bool), vowel=(v>=.70)&(a>=.52)&(av<=.04),
                nasal=nasal, fric_sib=(a>=.008)&(a<.35)&((abd>.06)|(v<.55)|oral)
                &~nasal&~release, stop_rel=release)


def _pool(rows):
    out = {}
    for key in REGIMES:
        count = sum(r[key][0] for r in rows)
        ref, test = sum(r[key][1] for r in rows)
        out[key] = dict(n=count, band_db=_db(ref, test))
    return out


def _glottis(meta, ctrl, ag, m, gate, base, plan_art=None):
    w = gate.w
    torch = w.torch
    ref = ag.astype(np.float64)
    rendered = {}
    for hz in (750, 100):
        c = gate._prepare_controls(meta, ctrl, len(ag), hz, m, base, plan_art)
        def tensor(key):
            return torch.as_tensor(np.ascontiguousarray(c[key]), dtype=torch.float32)[None]
        y = w.diff_glottis_v6(*(tensor(key) for key in
                ("f0","voicing","oq","skew","sharp","abduction","Psub")),
                len(ag), w.FS//hz, m["glottis"], dp=tensor("dp"), sonorant=tensor("son"),
                vowel_gate=tensor("vowel"), traced=True)[0].double().numpy()
        if y.shape!=ref.shape or not np.isfinite(y).all() or np.min(y)<0:
            raise ValueError(f"invalid analytical Ag at {hz} Hz")
        rendered[str(hz)] = y
    signals = {"rust":ref, **rendered}
    deriv = {k:np.diff(x)*w.FS for k,x in signals.items()}
    env = {k:_envelope(_windows(x,w.FS)) for k,x in signals.items()}
    bands = {k:_frames(x, w.FS, GLOT_BANDS) for k,x in deriv.items()}
    power = {k:p.sum(0) for k,(_,p) in bands.items()}
    def compare(a, b):
        return dict(Ag=dict(_pair(signals[a],signals[b]),envelope_corr=_corr(env[a],env[b])),
                    dAg_dt=dict(_pair(deriv[a],deriv[b]),envelope_corr=_corr(bands[a][0],bands[b][0]),
                                band_db=_db(power[a],power[b],GLOT_BANDS)))
    return {hz:compare("rust", hz) for hz in rendered}, compare("750", "100")


def _propagation(w, params, trace_dir, sex):
    """Probe away from the FIR boundary. Optional Rust IR uses the same Q and scale."""
    torch = w.torch
    origin = 512
    q = torch.zeros((1,16384), dtype=torch.float64)
    q[0,origin] = 1.
    ir = w.radiate_and_propagate_48k(q, params)[0].numpy()
    if not np.isfinite(ir).all() or not np.any(ir):
        raise ValueError("invalid propagation impulse")
    # For H(w) = sum h[n] exp(-jwn), -d arg H / dw = Re(FFT(n h)/H).
    def response(x):
        n = np.arange(len(x))-origin//2
        freq = np.array([300,1000,2000,4000,8000,12000])
        basis = np.exp((-2j*np.pi/FS)*np.outer(freq,n))
        h = basis@x
        return {str(f):dict(magnitude_db=float(20*np.log10(abs(z))),
                            group_delay_samples=float((u/z).real)) if abs(z)>0 else None
                for f,z,u in zip(freq,h,basis@(n*x))}
    result = dict(input_Q_impulse_index_96k=origin, output_samples_48k=len(ir),
                  v4_peak_offset_samples=int(np.argmax(abs(ir)))-origin//2,
                  v4_response=response(ir))
    path = trace_dir/f"{sex}_propagation_ir48k.f32"
    if path.exists():
        rust = np.fromfile(path, dtype="<f4").astype(np.float64)
        if rust.shape!=ir.shape or not np.isfinite(rust).all() or not np.any(rust):
            raise ValueError(f"expected a finite, nonzero 8192-sample Rust impulse at {path}")
        result.update(rust_trace=str(path), rust_response=response(rust),
                      vs_rust=_best_lag(rust,ir))
    else:
        result["rust_trace"] = None
    return result


def _analyse(args, items, profile, gate):
    import soundfile as sf
    import step0_parity_gate as base
    trace_dir = args.work_dir/"traces"
    rust_ag = next(r[0] for r in gate.RUNGS if r[2] and (len(r) < 4 or r[3]))
    fast = next(r[0] for r in gate.RUNGS if not r[2] and r[1] == 750)
    slow = next(r[0] for r in gate.RUNGS if not r[2] and r[1] == 100)
    report = dict(target="RouteA_v6_p4_P2v3", work_dir=str(args.work_dir),
        config=str(args.config), panel=str(args.panel), clips={}, regimes={},
        method=dict(glottis="Current traced diff_glottis_v6 replay, FP32 CPU, zero-lag vs Rust Ag",
                    acoustics=f"{rust_ag} minus {gate.RUST}, stored level and time",
                    control_delta=f"{slow} minus {fast}, stored WAVs and separate current Ag replay",
                    bands="Hz [lo,hi), 10 log10 of pooled test/reference power, 20 ms Hann, 10 ms hop",
                    frames="Complete windows only, raw RMS envelope, no waveform alignment for spectra",
                    lag="48 kHz test minus reference, overlap Pearson maximum within +/-10 ms",
                    masks=REGIME_RULES, undefined="null for silence, absent bins or empty masks"))
    rows = []
    for item in items:
        iid, sex = item["id"], item["body"]
        meta, ag, ctrl, trace_wav, plan_art, *_ = gate._read(trace_dir, item, base)
        def wav(rung):
            path = args.work_dir/rung/(iid+".wav")
            x, rate = sf.read(path, dtype="float64")
            if rate!=FS or x.shape!=(len(ag)//2,) or not np.isfinite(x).all():
                raise ValueError(f"expected mono finite {FS} Hz WAV matching trace duration at {path}")
            return x
        ref, test = wav(gate.RUST), wav(rust_ag)
        if not np.array_equal(ref, trace_wav):
            raise ValueError(f"{iid} rung0 differs from its trace WAV, check work directory")
        m = profile[sex]
        glot, ag_delta = _glottis(meta, ctrl, ag, m, gate, base, plan_art)
        spec = np.stack([_frames(x, FS, BANDS)[1] for x in (ref,test)])
        masks = _masks(meta,ctrl,m["body"]["k"],spec.shape[1],gate)
        row = {k:(int(mask.sum()),spec[:,mask].sum(1)) for k,mask in masks.items()}
        rows.append((sex,row))
        ef,pf = _frames(wav(fast),FS,BANDS)
        es,ps = _frames(wav(slow),FS,BANDS)
        delta = dict(envelope_corr=_corr(ef,es), band_db=_db(pf.sum(0),ps.sum(0)), **ag_delta)
        report["clips"][iid] = dict(body=sex, samples_48k=len(ref), glottis=glot,
            waveform=_best_lag(ref,test), regimes=_pool([row]), delta_100_vs_750=delta)
    for group in ("male","female","overall"):
        selected = [r for sex,r in rows if group in (sex,"overall")]
        if selected:
            report["regimes"][group] = _pool(selected)
    lags = [x["waveform"]["lag_samples"] for x in report["clips"].values()]
    # decimator.rs:53-77, factor*24+1 symmetric causal taps, output on odd
    # samples. The V4 255-tap FIR is centered on even samples. Other stages
    # (including Rust's 25 Hz DC blocker) can change the integer speech lag.
    report["propagation"] = dict(
        lag_histogram=dict(Counter("undefined" if t is None else str(t) for t in lags)),
        constant_minus_11=all(t==-11 for t in lags), expected_speech_lag_samples=-11,
        fir_delay_v4_minus_rust_samples=-(24-1)/2,
        profiles={sex:_propagation(gate.w,profile[sex]["propagation"],trace_dir,sex)
                  for sex in profile if sex in report["regimes"]})
    return report


def _print(report):
    def fmt(x, spec=".3f"):
        return "n/a" if x is None else format(x,spec)
    def bands(row):
        return " ".join(f"{fmt(x,'+.2f'):>6}" for x in row["band_db"].values())
    print("Ag vs Rust          Hz  rms/ref    corr  dAg/ref    corr     50-300 300-1k   1-4k   4-8k  dAg/dt dB")
    for iid,clip in report["clips"].items():
        for hz,row in clip["glottis"].items():
            a,d = row["Ag"], row["dAg_dt"]
            print(f"{iid:18} {hz}   {fmt(a['rms_ratio']):>6} {fmt(a['corr'],'.4f'):>7}  "
                  f"{fmt(d['rms_ratio']):>6} {fmt(d['corr'],'.4f'):>7}     {bands(d)}")
    header = "50-300 300-1k   1-2k   2-4k   4-8k  8-12k"
    print("\nRust Ag waveform      lag    corr    100-750 Hz WAV  env corr    "+header)
    for iid,clip in report["clips"].items():
        a,d = clip["waveform"],clip["delta_100_vs_750"]
        print(f"{iid:18} {str(a['lag_samples']):>5} {fmt(a['corr'],'.4f'):>7} "
              f"{fmt(d['envelope_corr'],'.4f'):>28}    {bands(d)}")
    print("\nV4 Rust Ag minus rung0 dB   n   "+header)
    for group,regimes in report["regimes"].items():
        for name,row in regimes.items():
            print(f"{group:8} {name:10} {row['n']:8}   {bands(row)}")
    p = report["propagation"]
    print(f"48 kHz lags {p['lag_histogram']}   constant -11 = {p['constant_minus_11']}   "
          f"FIR delay difference {p['fir_delay_v4_minus_rust_samples']:+.1f} samples")
    for sex,v in p["profiles"].items():
        print(f"{sex} V4 impulse peak {v['v4_peak_offset_samples']:+d} samples   "
              f"Rust IR lag {v['vs_rust']['lag_samples'] if v['rust_trace'] else 'unavailable'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=EXP/"configs/route_a_v6_p3.json")
    parser.add_argument("--panel", type=Path, default=EXP/"panel.json")
    parser.add_argument("--out", type=Path, required=True, help="fresh JSON output path")
    parser.add_argument("--clips", nargs="+", help="dev16 IDs separated by spaces or commas")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh --out")
    if not args.work_dir.is_dir():
        parser.error(f"missing Step 0 directory {args.work_dir}")
    if str(HERE) not in sys.path:
        sys.path.insert(0,str(HERE))
    import step0_parity_gate_v4 as gate
    torch = gate.w.torch
    if torch is None:
        env = HERE.parents[1]/".venv/bin/python3"
        if env.is_file() and not os.path.samefile(env,sys.executable):
            os.execv(env,[str(env),"-B",str(Path(__file__).resolve()),*sys.argv[1:]])
        parser.error("glottis replay requires PyTorch")
    panel = json.loads(args.panel.read_text())["dev16"]
    profile = gate._mapping(json.loads(args.config.read_text()),panel)
    wanted = {s for arg in args.clips for s in arg.split(",")} if args.clips else {i["id"] for i in panel}
    items = [i for i in panel if i["id"] in wanted]
    missing = wanted-{i["id"] for i in items}
    if missing or not items:
        parser.error(f"invalid dev16 selection {sorted(missing)}")
    with torch.inference_mode():
        report = _analyse(args,items,profile,gate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as dest:
        json.dump(report,dest,allow_nan=False,indent=2)
        dest.write("\n")
    _print(report)


if __name__ == "__main__":
    main()
