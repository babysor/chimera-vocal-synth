#!/usr/bin/env python3
"""Component-level numerical parity checker for v4 r7.3 vs frozen Rust rung0.

Loads cached RouteA_v6_p4_P2v3 traces (default: dev16 in step0_parity_v4_r72/traces)
and directly measures:
  1. Per-clip sample lag at 48 kHz (xcorr peak, candidate minus Rust rung0).
  2. Regime-masked band dB residuals (50-300, 300-1k, 1-2k, 2-4k, 4-8k, 8-12k)
     for vowel, nasal, stop_rel, fric_sib, and all.
  3. Clean steady-vowel transfer error (err/sig dB, coherence, band mag delta)
     on d_m01_conv, d_f01_conv, d_m07_rhot, d_f07_rhot, d_m04_nas, d_f04_nas,
     plus per-clip nasal 8-12 kHz delta (highlighting d_m04_nas, d_m08_prose, d_f06_exc).
  4. Glottis diff_glottis_v6 vs Rust ag_96k at 750 Hz & 100 Hz:
     voiced RMS ratio, peak ratio, early/late correlation, and unvoiced uv_mae.

Runs with <300 MB VRAM (single-clip inference_mode) or CPU so it is safe while
training runs on the GPUs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

FS = 48000
BANDS = (50, 300, 1000, 2000, 4000, 8000, 12000)
REGIMES = ("all", "vowel", "nasal", "fric_sib", "stop_rel")
CLEAN_VOWEL_CLIPS = ("d_m01_conv", "d_f01_conv", "d_m07_rhot", "d_f07_rhot", "d_m04_nas", "d_f04_nas")
NASAL_FOCUS_CLIPS = ("d_m04_nas", "d_m08_prose", "d_f06_exc")


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    a, b = x - x.mean(), y - y.mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if den <= 0:
        return None
    return float(np.clip(np.sum(a * b) / den, -1.0, 1.0))


def _best_lag(ref: np.ndarray, test: np.ndarray, max_ms: int = 10) -> dict:
    from scipy.signal import correlate
    n = len(ref)
    if np.ptp(ref) == 0 or np.ptp(test) == 0:
        return dict(lag_samples=None, lag_ms=None, corr=None)
    radius = min(int(FS * max_ms / 1000), n // 2)
    lag = np.arange(-radius, radius + 1)
    count = n - np.abs(lag)
    cross = correlate(test, ref, mode="full", method="fft")[n - 1 + lag]

    def moments(x, start):
        left = np.r_[0.0, np.cumsum(x[:radius])]
        right = np.r_[0.0, np.cumsum(x[-radius:][::-1])]
        s = x.sum() - left[start] - right[n - count - start]
        s2 = (x * x).sum() - left[start] - right[n - count - start]
        # Recompute s2 cleanly from x*x cumsums
        return s

    left_r = np.r_[0.0, np.cumsum(ref[:radius])]
    right_r = np.r_[0.0, np.cumsum(ref[-radius:][::-1])]
    left_r2 = np.r_[0.0, np.cumsum((ref * ref)[:radius])]
    right_r2 = np.r_[0.0, np.cumsum((ref * ref)[-radius:][::-1])]
    st_r = np.maximum(0, -lag)
    sr = ref.sum() - left_r[st_r] - right_r[n - count - st_r]
    aa = np.maximum(0.0, (ref * ref).sum() - left_r2[st_r] - right_r2[n - count - st_r] - sr * sr / count)

    left_t = np.r_[0.0, np.cumsum(test[:radius])]
    right_t = np.r_[0.0, np.cumsum(test[-radius:][::-1])]
    left_t2 = np.r_[0.0, np.cumsum((test * test)[:radius])]
    right_t2 = np.r_[0.0, np.cumsum((test * test)[-radius:][::-1])]
    st_t = np.maximum(0, lag)
    st = test.sum() - left_t[st_t] - right_t[n - count - st_t]
    bb = np.maximum(0.0, (test * test).sum() - left_t2[st_t] - right_t2[n - count - st_t] - st * st / count)

    denom = np.sqrt(aa * bb)
    corr = np.divide(cross - sr * st / count, denom, out=np.full_like(cross, -np.inf), where=denom > 0)
    best = int(np.argmax(corr))
    shift = int(lag[best])
    return dict(lag_samples=shift, lag_ms=1000.0 * shift / FS, corr=float(np.clip(corr[best], -1.0, 1.0)))


def _align_pair(ref: np.ndarray, test: np.ndarray, lag_samples: int):
    if lag_samples > 0:
        return ref[:-lag_samples], test[lag_samples:]
    if lag_samples < 0:
        return ref[-lag_samples:], test[:lag_samples]
    return ref, test


def _frames_pow(x: np.ndarray, rate: int = FS, edges=BANDS):
    size = rate // 50  # 20 ms
    hop = size // 2    # 10 ms
    fr = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    pw = np.abs(np.fft.rfft(fr * np.hanning(size), axis=1)) ** 2
    bins = np.searchsorted(np.fft.rfftfreq(size, 1.0 / rate), edges)
    return np.stack([pw[:, a:b].sum(1) for a, b in zip(bins, bins[1:])], 1)


def _band_db(ref: np.ndarray, test: np.ndarray, edges=BANDS) -> dict:
    return {
        f"{a}-{b}": (float(10.0 * np.log10(y / x)) if (x > 0 and y > 0) else None)
        for a, b, x, y in zip(edges, edges[1:], ref, test)
    }


def _masks(meta, ctrl, aux, k, count, v4):
    n, m = meta["n_ph"], meta["n_or"]
    t = np.minimum(((np.arange(count) + 1) * 750 + 50) // 100, len(ctrl) - 1)
    extra = ctrl[:, n + m:]
    oral_min_src = aux["or_min"] if aux is not None else ctrl[:, n:n + m]
    minimum = oral_min_src.min(1) / (k * k)
    av = extra[t, 2] / (k * k)
    v = extra[t, 6]
    abd = extra[t, 9] / (k * k)
    ptk = v4._ptk_envelope(minimum, extra[:, 9], k, 750)[t]
    a = minimum[t]
    if aux is not None and "oral_noise_idx_fixed" in aux:
        oral = (aux["oral_noise_idx_fixed"][t] >= 0) & (aux["noise_level_fixed"][t] > 0)
    else:
        oral = (extra[t, 11] >= 0) & (extra[t, 12] > 0)
    nasal = (av >= 0.18) & (v >= 0.35)
    release = (ptk > 0.01) & (abd > 0.06)
    return dict(
        all=np.ones(count, bool),
        vowel=(v >= 0.70) & (a >= 0.52) & (av <= 0.04),
        nasal=nasal,
        fric_sib=(a >= 0.008) & (a < 0.35) & ((abd > 0.06) | (v < 0.55) | oral) & ~nasal & ~release,
        stop_rel=release,
    )


def _steady_vowel_metrics(ref: np.ndarray, test: np.ndarray, vowel_mask: np.ndarray) -> dict:
    # Find longest contiguous run of vowel windows (trim 1 window on each side)
    best_len, best_s = 0, -1
    cur_len, cur_s = 0, -1
    for i, ok in enumerate(vowel_mask):
        if ok:
            if cur_len == 0:
                cur_s = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_s = cur_len, cur_s
        else:
            cur_len = 0
    if best_len < 3:
        return dict(n_win=best_len, available=False)
    s_win = best_s + 1
    e_win = best_s + best_len - 1
    hop = FS // 100
    s_smp = s_win * hop
    e_smp = min(len(ref), (e_win + 1) * hop)
    r = ref[s_smp:e_smp]
    t = test[s_smp:e_smp]
    if len(r) < 1024:
        return dict(n_win=best_len, available=False)
    win = np.hanning(len(r))
    R = np.fft.rfft(r * win)
    T = np.fft.rfft(t * win)
    E = T - R
    freqs = np.fft.rfftfreq(len(r), 1.0 / FS)
    err_db, mag_db, coh = {}, {}, {}
    sub_bands = ((50, 300), (300, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000))
    for lo, hi in sub_bands:
        sel = (freqs >= lo) & (freqs < hi)
        sr = float(np.sum(np.abs(R[sel]) ** 2))
        st = float(np.sum(np.abs(T[sel]) ** 2))
        se = float(np.sum(np.abs(E[sel]) ** 2))
        key = f"{lo}-{hi}"
        err_db[key] = float(10.0 * np.log10(se / sr)) if (sr > 0 and se > 0) else None
        mag_db[key] = float(10.0 * np.log10(st / sr)) if (sr > 0 and st > 0) else None
        cnum = np.abs(np.sum(np.conj(R[sel]) * T[sel])) ** 2
        coh[key] = float(cnum / (sr * st)) if (sr > 0 and st > 0) else None
    return dict(
        available=True,
        n_win=best_len,
        span_s=[round(s_smp / FS, 4), round(e_smp / FS, 4)],
        err_sig_db=err_db,
        mag_db=mag_db,
        coherence=coh,
    )


def _glottis_stats(ag_ref: np.ndarray, ag_py: np.ndarray, voicing_96k: np.ndarray) -> dict:
    voiced = voicing_96k > 0.85
    unvoiced = voicing_96k < 0.05
    out = {}
    if voiced.sum() > 200:
        r_v, p_v = ag_ref[voiced], ag_py[voiced]
        r_rms = float(np.sqrt(np.mean(r_v ** 2)))
        p_rms = float(np.sqrt(np.mean(p_v ** 2)))
        idx = np.flatnonzero(voiced)
        mid = len(idx) // 2
        out["vo_rms_ratio"] = p_rms / r_rms if r_rms > 0 else None
        out["vo_peak_ratio"] = float(p_v.max() / r_v.max()) if r_v.max() > 0 else None
        out["vo_corr"] = _corr(r_v, p_v)
        out["early_corr"] = _corr(ag_ref[idx[:mid]], ag_py[idx[:mid]]) if mid > 100 else None
        out["late_corr"] = _corr(ag_ref[idx[mid:]], ag_py[idx[mid:]]) if (len(idx) - mid) > 100 else None
    else:
        out.update(vo_rms_ratio=None, vo_peak_ratio=None, vo_corr=None, early_corr=None, late_corr=None)
    if unvoiced.sum() > 100:
        out["uv_mae"] = float(np.mean(np.abs(ag_py[unvoiced] - ag_ref[unvoiced])))
        out["uv_ref_mae"] = float(np.mean(np.abs(ag_ref[unvoiced])))
    else:
        out.update(uv_mae=None, uv_ref_mae=None)
    return out


def _pool_regimes(rows):
    out = {}
    for key in REGIMES:
        cnt = sum(r[key][0] for r in rows)
        ref = sum(r[key][1] for r in rows)
        test = sum(r[key][2] for r in rows)
        out[key] = dict(n=int(cnt), band_db=_band_db(ref, test))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-dir", type=Path, required=True,
                    help="Path containing waveguide_v4_cuda.py and step0_parity_gate_v4.py")
    ap.add_argument("--base-step0", type=Path,
                    default=Path("/workspace/ut-phys/v4_r7_staging/exp_phys/diff_fdtd/step0_parity_gate.py"))
    ap.add_argument("--trace-dir", type=Path,
                    default=Path("/workspace/ut-phys/runs/step0_parity_v4_r72/traces"))
    ap.add_argument("--config", type=Path,
                    default=Path("/workspace/ut-phys/v4_r7_staging/exp_phys/configs/route_a_v6_p3.json"))
    ap.add_argument("--panel", type=Path,
                    default=Path("/workspace/ut-phys/v4_r7_staging/exp_phys/panel.json"))
    ap.add_argument("--hz", type=int, default=750)
    ap.add_argument("--use-aux", action="store_true", default=True)
    ap.add_argument("--no-aux", dest="use_aux", action="store_false")
    ap.add_argument("--use-rust-ag", action="store_true", default=True)
    ap.add_argument("--zipper-ag", dest="use_rust_ag", action="store_false")
    ap.add_argument("--check-glottis", action="store_true", default=True)
    ap.add_argument("--no-glottis", dest="check_glottis", action="store_false")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--absolute-gain", action="store_true", default=False,
                    help="Do not normalize candidate WAVs to Rust rung0 median RMS")
    ap.add_argument("--clips", default="", help="Comma-separated subset of clip IDs")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    t0 = time.monotonic()

    sys.path.insert(0, str(args.staging_dir.resolve()))
    w = _load_mod("waveguide_v4_cuda", args.staging_dir / "waveguide_v4_cuda.py")
    step0 = _load_mod("step0_parity_gate", args.base_step0)
    v4 = _load_mod("step0_parity_gate_v4", args.staging_dir / "step0_parity_gate_v4.py")

    cfg = json.loads(args.config.read_text())
    items = json.loads(args.panel.read_text())["dev16"]
    if args.clips:
        keep = set(x.strip() for x in args.clips.split(",") if x.strip())
        items = [it for it in items if it["id"] in keep]
    mapping = v4._mapping(cfg, json.loads(args.panel.read_text())["dev16"])

    tract = w.DiffMultiOrganTractV4(frame_hz=args.hz)
    prop_t = {
        sex: torch.tensor([mapping[sex]["propagation"][k] for k in w.PROP_NAMES],
                          device=args.device, dtype=torch.float64)
        for sex in ("male", "female")
    }

    rust_wavs, cand_wavs, traces = {}, {}, {}
    glot_rows = {750: {"male": [], "female": []}, 100: {"male": [], "female": []}}

    # Render one clip at a time (<300 MB VRAM)
    with torch.inference_mode():
        for it in items:
            iid, sex = it["id"], it["body"]
            m = mapping[sex]
            res = v4._read(args.trace_dir, it, step0)
            meta, ag_r, ctrl, wav_r, plan_art = res[:5]
            aux = res[5] if len(res) > 5 else None
            traces[iid] = (meta, ag_r, ctrl, wav_r, plan_art, aux)
            rust_wavs[iid] = np.asarray(wav_r, dtype=np.float64)

            c = v4._prepare_controls(meta, ctrl, len(ag_r), args.hz, m, step0, plan_art,
                                     aux=aux, use_aux=(args.use_aux and aux is not None))
            body = np.asarray([m["body"][k] for k in w.BODY_NAMES], np.float32)

            def ten(x):
                return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None].to(args.device)

            inputs = {k: ten(v) for k, v in c.items()}
            if args.use_rust_ag:
                ag_in = ten(ag_r)
            else:
                gl_kw = dict(dp=inputs["dp"], sonorant=inputs["son"], vowel_gate=inputs["vowel"], traced=True)
                if "effort_pressure" in inputs:
                    gl_kw["effort_pressure"] = inputs["effort_pressure"]
                if "closure" in inputs:
                    gl_kw["closure"] = inputs["closure"]
                if "tail" in inputs:
                    gl_kw["tail"] = inputs["tail"]
                ag_in = w.diff_glottis_v6(
                    *(inputs[k] for k in ("f0", "voicing", "oq", "skew", "sharp", "abduction", "Psub")),
                    len(ag_r), w.FS // args.hz, m["glottis"], **gl_kw
                )
            xi = v4._make_noise_v4(iid, len(ag_r), args.device)
            kwargs = dict(A_vol=inputs.get("A_vol"), A_min=inputs.get("A_min"), sheen_ctrl=inputs.get("sheen_ctrl"))
            if "sublingual_area" in inputs:
                kwargs["sublingual_area"] = inputs["sublingual_area"]
            if "noise_legacy" in inputs:
                kwargs["noise_legacy"] = inputs["noise_legacy"]
            q = tract(*(inputs[k] for k in ("A", "open_g", "Av", "Psub")),
                      ag_in, ten(body), inputs["jet"], xi,
                      inputs["ph_len"], inputs["or_len"], inputs["art"], **kwargs)
            import inspect
            prop_kw = {}
            psig = inspect.signature(w.radiate_and_propagate_48k).parameters
            if "causal_fir" in psig:
                prop_kw.update(causal_fir=True, dc_block=True, rust_gain=True,
                               spoken_level=m["spoken_level"], use_limiter=True)
                pcm = w.radiate_and_propagate_48k(q, prop_t[sex], **prop_kw)
            else:
                pcm = w.radiate_and_propagate_48k(q, prop_t[sex]) * m["spoken_level"]
            y = pcm[0].detach().cpu().numpy().astype(np.float64)
            if not np.isfinite(y).all():
                raise FloatingPointError(f"{iid} nonfinite output")
            cand_wavs[iid] = y

            if args.check_glottis:
                for ghz in (750, 100):
                    cg = v4._prepare_controls(meta, ctrl, len(ag_r), ghz, m, step0, plan_art,
                                              aux=aux, use_aux=(args.use_aux and aux is not None))
                    gi = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None] for k, v in cg.items()}
                    gl_kw = dict(dp=gi["dp"], sonorant=gi["son"], vowel_gate=gi["vowel"], traced=True)
                    if "effort_pressure" in gi:
                        gl_kw["effort_pressure"] = gi["effort_pressure"]
                    if "closure" in gi:
                        gl_kw["closure"] = gi["closure"]
                    if "tail" in gi:
                        gl_kw["tail"] = gi["tail"]
                    a_py = w.diff_glottis_v6(
                        *(gi[k] for k in ("f0", "voicing", "oq", "skew", "sharp", "abduction", "Psub")),
                        len(ag_r), w.FS // ghz, m["glottis"], **gl_kw
                    )[0].numpy().astype(np.float64)
                    # Native 750 Hz voicing for mask
                    n_ph, n_or = meta["n_ph"], meta["n_or"]
                    v750 = ctrl[:, n_ph + n_or + 6]
                    v96 = np.repeat(v750, 128)[:len(ag_r)]
                    gs = _glottis_stats(ag_r.astype(np.float64), a_py, v96)
                    gs["id"] = iid
                    glot_rows[ghz][sex].append(gs)

    if args.absolute_gain:
        gain = 1.0
    else:
        med_r = float(np.median([np.sqrt(np.mean(x ** 2)) for x in rust_wavs.values()]))
        med_c = float(np.median([np.sqrt(np.mean(x ** 2)) for x in cand_wavs.values()]))
        gain = med_r / med_c if med_c > 0 else 1.0

    lags = {}
    regime_rows = []
    steady_vowels = {}
    nasal_8_12 = {}

    for it in items:
        iid, sex = it["id"], it["body"]
        meta, ag_r, ctrl, _, _, aux = traces[iid]
        m = mapping[sex]
        ref = rust_wavs[iid]
        test = cand_wavs[iid] * gain
        lag_info = _best_lag(ref, test)
        lags[iid] = lag_info

        # Compute unaligned regime bands (matching diagnose_v4_vs_rust.py)
        pr = _frames_pow(ref)
        pt = _frames_pow(test)
        masks = _masks(meta, ctrl, aux, m["body"]["k"], pr.shape[0], v4)
        row = {k: (int(mask.sum()), pr[mask].sum(0), pt[mask].sum(0)) for k, mask in masks.items()}
        regime_rows.append((sex, row))

        if iid in NASAL_FOCUS_CLIPS:
            nasal_8_12[iid] = dict(
                n=row["nasal"][0],
                band_8_12k_db=_band_db(row["nasal"][1], row["nasal"][2]).get("8000-12000"),
                band_4_8k_db=_band_db(row["nasal"][1], row["nasal"][2]).get("4000-8000"),
            )

        if iid in CLEAN_VOWEL_CLIPS:
            if lag_info["lag_samples"] is not None:
                ra, ta = _align_pair(ref, test, lag_info["lag_samples"])
                # Re-slice mask length safely
                n_w = min(len(masks["vowel"]), len(ra) // (FS // 100) - 1)
                steady_vowels[iid] = _steady_vowel_metrics(ra, ta, masks["vowel"][:n_w])
            else:
                steady_vowels[iid] = dict(available=False)

    pooled = {}
    for grp in ("overall", "male", "female"):
        sel = [r for sex, r in regime_rows if grp in (sex, "overall")]
        if sel:
            pooled[grp] = _pool_regimes(sel)

    lag_hist = dict(Counter(str(x["lag_samples"]) for x in lags.values()))
    glot_summary = {}
    if args.check_glottis:
        for ghz in (750, 100):
            glot_summary[str(ghz)] = {}
            for sex in ("male", "female"):
                rs = glot_rows[ghz][sex]
                if not rs:
                    continue
                def avg(k):
                    vs = [r[k] for r in rs if r[k] is not None]
                    return float(np.mean(vs)) if vs else None
                glot_summary[str(ghz)][sex] = dict(
                    n=len(rs),
                    vo_rms_ratio_mean=avg("vo_rms_ratio"),
                    vo_rms_ratio_min=min((r["vo_rms_ratio"] for r in rs if r["vo_rms_ratio"] is not None), default=None),
                    vo_rms_ratio_max=max((r["vo_rms_ratio"] for r in rs if r["vo_rms_ratio"] is not None), default=None),
                    vo_peak_ratio_mean=avg("vo_peak_ratio"),
                    early_corr_mean=avg("early_corr"),
                    late_corr_mean=avg("late_corr"),
                    uv_mae_mean=avg("uv_mae"),
                    uv_ref_mae_mean=avg("uv_ref_mae"),
                )

    report = dict(
        staging_dir=str(args.staging_dir),
        hz=args.hz,
        use_aux=args.use_aux,
        use_rust_ag=args.use_rust_ag,
        absolute_gain=args.absolute_gain,
        global_gain=gain,
        lag_histogram=lag_hist,
        lags=lags,
        regimes=pooled,
        nasal_focus=nasal_8_12,
        clean_vowels=steady_vowels,
        glottis=glot_summary,
        elapsed_s=round(time.monotonic() - t0, 2),
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    print(f"=== r7.3 NUMERIC PARITY (hz={args.hz}, aux={args.use_aux}, rust_ag={args.use_rust_ag}, gain={gain:.4f}, {report['elapsed_s']:.1f}s) ===")
    print("lag_histogram:", lag_hist)
    for reg in ("vowel", "nasal", "stop_rel", "fric_sib"):
        r = pooled["overall"][reg]
        b = " ".join(f"{k}:{v:+.2f}" if v is not None else f"{k}:n/a" for k, v in r["band_db"].items())
        print(f"  [{reg:8s} n={r['n']:4d}] {b}")
    print("nasal_focus:")
    for iid, d in nasal_8_12.items():
        print(f"  {iid:12s} n={d['n']:3d} 4-8k={d['band_4_8k_db']:+.2f} 8-12k={d['band_8_12k_db']:+.2f}")
    print("clean_vowels (aligned err/sig dB | mag dB | coh):")
    for iid, d in steady_vowels.items():
        if not d.get("available"):
            print(f"  {iid:12s} n/a")
            continue
        es = " ".join(f"{k}:{d['err_sig_db'][k]:+.1f}" for k in ("50-300","300-1000","1000-2000","2000-4000","4000-8000"))
        mg = " ".join(f"{k}:{d['mag_db'][k]:+.2f}" for k in ("1000-2000","2000-4000","4000-8000"))
        ch = " ".join(f"{k}:{d['coherence'][k]:.2f}" for k in ("300-1000","1000-2000","2000-4000","4000-8000"))
        print(f"  {iid:12s} err[{es}] | mag[{mg}] | coh[{ch}]")
    if args.check_glottis:
        print("glottis:")
        for ghz in ("750", "100"):
            for sex, d in glot_summary[ghz].items():
                print(f"  {ghz}Hz {sex:6s}: rms_r={d['vo_rms_ratio_mean']:.4f} [{d['vo_rms_ratio_min']:.4f}..{d['vo_rms_ratio_max']:.4f}] "
                      f"pk_r={d['vo_peak_ratio_mean']:.4f} early_c={d['early_corr_mean']:.3f} late_c={d['late_corr_mean']:.3f} "
                      f"uv_mae={d['uv_mae_mean']:.5f} (ref={d['uv_ref_mae_mean']:.5f})")


if __name__ == "__main__":
    main()
