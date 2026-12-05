#!/usr/bin/env python3
"""White-box prosody benchmark comparing CHIMERA spoken English against real TSP humans.

Measures the four prosody pillars where UTMOS / Whisper / HuBERT / Meta / GOP saturate:
  1. Macro F0 contour: same-sentence normalized F0 correlation vs MA01/FA01, utterance
     declination slope, Q1-Q4 drop, and Q4-Q3 bounce (detects unnatural nuclear bounce).
  2. Micro F0 vitality: F0 p5-p95 range, median |dF0/dt| velocity, median |d2F0/dt2|.
  3. Rhythm, speed & phrasing: speech duration, internal >80 ms pause rate & max pause,
     5.5-10 Hz fast envelope modulation share, and (when --phones sidecars exist)
     nPVI-V, vowel p90/p10 ratio, stressed/unstressed vowel medians, and <45 ms phone %.
  4. Phrase-end fade & voice quality: Q1-Q4 intensity drop (dB), F0-intensity coupling,
     and HNR mean / body / tail / phrase-end drop.

Strictly evaluates white-box prosody targets on train_harvard_00..09 (never held-out).
Optionally runs Whisper medium.en (CUDA) and UTMOS22 (-23 dBFS) as intelligibility /
acoustic quality guards across subset_a, expr, and nlp suites.
"""
import argparse
import glob
import gzip
import json
import math
import os
import re
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import parselmouth
from scipy.signal import butter, filtfilt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TSP_ROOT = os.path.expanduser("~/datasets/tsp/48k")
ALIGN_GZ = os.path.join(REPO, "tools/phone-compare/alignment.tsv.gz")
REF_CACHE = os.path.join(REPO, "out/hill/prosody-tsp-ref.json")
SUBA_TSV = os.path.join(REPO, "tools/asr/sentences.tsv")
EXPR_TSV = os.path.join(REPO, "out/hill/exp228-prosody/expressive_probe.tsv")
NLP_TSV = os.path.join(REPO, "out/hill/exp231-nlp/nlp_probe.tsv")
WER_PY = os.path.expanduser("~/.cache/chimera-asr/.venv/bin/python")
UTMOS_PY = os.path.expanduser("~/.cache/chimera-utmos/.venv/bin/python")
UTMOS_SCRIPT = os.path.expanduser("~/.cache/chimera-utmos/score.py")

VOWELS_IPA_PREFIX = tuple("iɪeɛæaɑɒɔoʊuʌəɚɝɨɐ")
VOWELS_ARPA = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


def strip_stress(p: str) -> str:
    return "".join(c for c in p if not c.isdigit())


def stress_of(p: str) -> int:
    for c in p:
        if c.isdigit():
            return int(c)
    return -1


def npvi(durs) -> float:
    if len(durs) < 2:
        return float("nan")
    vals = [abs(a - b) / (0.5 * (a + b)) for a, b in zip(durs[:-1], durs[1:]) if a + b > 0]
    return float(100.0 * np.mean(vals)) if vals else float("nan")


def analyze_wav(path: str, is_female: bool):
    snd = parselmouth.Sound(path)
    y = snd.values[0]
    sr = int(snd.sampling_frequency)
    env_win = max(1, int(0.02 * sr))
    rms = np.sqrt(np.convolve(y * y, np.ones(env_win) / env_win, mode="same") + 1e-12)
    peak = float(rms.max())
    active = np.where(rms > peak * 0.02)[0]
    if len(active) < 10:
        return None
    t_start = active[0] / sr
    t_end = active[-1] / sr
    dur = t_end - t_start
    snd_t = snd.extract_part(from_time=max(0.0, t_start - 0.02), to_time=min(snd.duration, t_end + 0.02))

    fmin, fmax = (100.0, 450.0) if is_female else (55.0, 280.0)
    pitch = snd_t.to_pitch_ac(time_step=0.005, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    times = pitch.xs()
    v = f0 > 0
    if int(np.sum(v)) < 15:
        return None

    f0_med = float(np.median(f0[v]))
    st_v = 12.0 * np.log2(f0[v] / f0_med)
    vt = times[v]
    vtn = (vt - vt[0]) / max(1e-3, vt[-1] - vt[0])

    # Normalized 50-point F0 curve across voiced span
    grid = np.linspace(0.0, 1.0, 50)
    f0_curve = np.interp(grid, vtn, st_v)
    quintiles = [float(np.mean(f0_curve[k * 10 : (k + 1) * 10])) for k in range(5)]

    slope_utt = float(np.polyfit(vtn, st_v, 1)[0])
    q1 = st_v[vtn < 0.25]
    q4 = st_v[vtn > 0.75]
    f0_end_drop = float(np.median(q1) - np.median(q4)) if len(q1) > 2 and len(q4) > 2 else float("nan")
    f0_q4_bounce = float(quintiles[3] - quintiles[2])
    f0_p5_p95 = float(np.percentile(st_v, 95) - np.percentile(st_v, 5))

    # Velocity & acceleration at 10 ms stride (every 2nd 5 ms frame)
    f0_10 = f0[::2]
    v_10 = f0_10 > 0
    st_10 = np.full_like(f0_10, np.nan)
    st_10[v_10] = 12.0 * np.log2(f0_10[v_10] / f0_med)
    diffs = []
    accels = []
    for i in range(1, len(st_10)):
        if np.isfinite(st_10[i]) and np.isfinite(st_10[i - 1]):
            d = (st_10[i] - st_10[i - 1]) / 0.01
            if abs(d) < 120.0:
                diffs.append(abs(d))
    for i in range(1, len(st_10) - 1):
        if np.isfinite(st_10[i - 1]) and np.isfinite(st_10[i]) and np.isfinite(st_10[i + 1]):
            d1 = (st_10[i] - st_10[i - 1]) / 0.01
            d2 = (st_10[i + 1] - st_10[i]) / 0.01
            if abs(d1) < 120.0 and abs(d2) < 120.0:
                accels.append(abs(d2 - d1) / 0.01)

    # Intensity
    inten = snd_t.to_intensity(minimum_pitch=fmin, time_step=0.01)
    t10 = times[::2]
    iv = np.array([inten.get_value(float(t)) for t in t10])
    ivm = v_10 & np.isfinite(iv)
    iv_v = iv[ivm]
    iv_tn = (t10[ivm] - vt[0]) / max(1e-3, vt[-1] - vt[0])
    iv_med = float(np.median(iv_v))
    iv_std = float(np.std(iv_v))
    iv_end_drop = (
        float(np.median(iv_v[iv_tn < 0.25]) - np.median(iv_v[iv_tn > 0.75]))
        if np.sum(iv_tn < 0.25) > 2 and np.sum(iv_tn > 0.75) > 2
        else float("nan")
    )
    f0_int_corr = (
        float(np.corrcoef(12.0 * np.log2(f0_10[ivm] / f0_med), iv_v)[0, 1])
        if int(np.sum(ivm)) > 10
        else float("nan")
    )

    # Internal pauses (> 80 ms below median voiced intensity - 25 dB)
    sil = iv < (iv_med - 25.0)
    max_pause_ms = 0
    n_pauses_80 = 0
    run = 0
    for idx in range(5, max(5, len(sil) - 5)):
        if sil[idx]:
            run += 1
        else:
            if run * 10 > max_pause_ms:
                max_pause_ms = run * 10
            if run * 10 >= 80:
                n_pauses_80 += 1
            run = 0

    # HNR
    harm = snd_t.to_harmonicity_cc(time_step=0.01, minimum_pitch=fmin)
    hv = np.array([harm.get_value(float(t)) for t in t10])
    hm = v_10 & np.isfinite(hv) & (hv > -100.0)
    h_tn = (t10[hm] - vt[0]) / max(1e-3, vt[-1] - vt[0])
    h_vals = hv[hm]
    hnr_mean = float(np.mean(h_vals)) if len(h_vals) > 5 else float("nan")
    hnr_body = float(np.mean(h_vals[h_tn < 0.75])) if np.sum(h_tn < 0.75) > 5 else float("nan")
    hnr_tail = float(np.mean(h_vals[h_tn > 0.80])) if np.sum(h_tn > 0.80) > 2 else float("nan")
    hnr_drop = float(hnr_body - hnr_tail) if np.isfinite(hnr_body) and np.isfinite(hnr_tail) else float("nan")

    # Fast speech envelope modulation (5.5-10 Hz share of 0.5-12 Hz)
    y_trim = snd_t.values[0]
    b, a = butter(4, 20.0 / (sr / 2.0), btype="low")
    env = filtfilt(b, a, np.abs(y_trim))
    step = max(1, sr // 100)
    env100 = env[::step]
    env100 = env100 - np.mean(env100)
    spec = np.abs(np.fft.rfft(env100)) ** 2
    freqs = np.fft.rfftfreq(len(env100), d=1.0 / (sr / step))
    tot_p = float(np.sum(spec[(freqs >= 0.5) & (freqs <= 12.0)])) + 1e-12
    mod_5_10 = float(np.sum(spec[(freqs >= 5.5) & (freqs <= 10.0)]) / tot_p)

    return {
        "dur_s": dur,
        "f0_med": f0_med,
        "f0_p5_p95": f0_p5_p95,
        "f0_vel_med": float(np.median(diffs)) if diffs else float("nan"),
        "f0_acc_med": float(np.median(accels)) if accels else float("nan"),
        "f0_slope_utt": slope_utt,
        "f0_end_drop": f0_end_drop,
        "f0_q4_bounce": f0_q4_bounce,
        "iv_std": iv_std,
        "iv_end_drop": iv_end_drop,
        "f0_int_corr": f0_int_corr,
        "hnr_mean": hnr_mean,
        "hnr_body": hnr_body,
        "hnr_tail": hnr_tail,
        "hnr_drop": hnr_drop,
        "max_pause_ms": float(max_pause_ms),
        "has_pause_80ms": 1.0 if n_pauses_80 > 0 else 0.0,
        "mod_5_10": mod_5_10,
        "quintiles": quintiles,
        "f0_curve": f0_curve.tolist(),
    }


def analyze_sidecars(json_paths):
    npvis, vs, vu, allp, pauses = [], [], [], [], []
    for p in json_paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            segs = json.load(f)
        if not segs or not isinstance(segs, list) or len(segs) < 6:
            continue
        merged_v = []
        prev_was_v = False
        prev_st = None
        prev_t1 = -1.0
        n_pau = 0
        for idx, (ipa, st, t0, t1) in enumerate(segs):
            if idx > 0 and (t0 - segs[idx - 1][3]) > 0.05:
                n_pau += 1
            d = t1 - t0
            if d <= 0:
                continue
            allp.append(d)
            is_v = any(ipa.startswith(c) for c in VOWELS_IPA_PREFIX)
            if is_v:
                if prev_was_v and st == prev_st and abs(t0 - prev_t1) < 1e-4 and ipa[0] in "iɪuʊ":
                    merged_v[-1] = (merged_v[-1][0] + d, merged_v[-1][1])
                else:
                    merged_v.append((d, st if st is not None else 0))
                prev_was_v = True
                prev_st = st
                prev_t1 = t1
            else:
                prev_was_v = False
        pauses.append(1.0 if n_pau > 0 else 0.0)
        vdurs = [d for d, _ in merged_v]
        if len(vdurs) >= 3:
            npvis.append(npvi(vdurs))
        for d, st in merged_v:
            if st == 1:
                vs.append(d)
            elif st == 0:
                vu.append(d)
    if not vs or not vu:
        return {}
    v_all = vs + vu
    return {
        "npvi_v": float(np.nanmean(npvis)),
        "stressed_v_ms": float(np.median(vs) * 1000.0),
        "unstressed_v_ms": float(np.median(vu) * 1000.0),
        "su_ratio": float(np.median(vs) / np.median(vu)),
        "v_p90_p10": float(np.percentile(v_all, 90) / np.percentile(v_all, 10)),
        "lt45ms_pct": float(100.0 * np.mean(np.array(allp) < 0.045)),
        "plan_pause_rate": float(100.0 * np.mean(pauses)),
    }


def _analyze_worker(args):
    return analyze_wav(*args)


def build_or_load_tsp_ref():
    if os.path.exists(REF_CACHE):
        with open(REF_CACHE) as f:
            return json.load(f)

    os.makedirs(os.path.dirname(REF_CACHE), exist_ok=True)
    m_spks = sorted([d for d in os.listdir(TSP_ROOT) if d.startswith("M") and os.path.isdir(f"{TSP_ROOT}/{d}")])
    f_spks = sorted([d for d in os.listdir(TSP_ROOT) if d.startswith("F") and os.path.isdir(f"{TSP_ROOT}/{d}")])
    m_wavs = [p for s in m_spks for p in sorted(glob.glob(f"{TSP_ROOT}/{s}/*.wav"))[:5]]
    f_wavs = [p for s in f_spks for p in sorted(glob.glob(f"{TSP_ROOT}/{s}/*.wav"))[:5]]
    ma01 = [f"{TSP_ROOT}/MA/MA01_{i:02d}.wav" for i in range(1, 11)]
    fa01 = [f"{TSP_ROOT}/FA/FA01_{i:02d}.wav" for i in range(1, 11)]

    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        m_rows = [r for r in ex.map(_analyze_worker, [(p, False) for p in m_wavs]) if r]
        f_rows = [r for r in ex.map(_analyze_worker, [(p, True) for p in f_wavs]) if r]
        ma_rows = list(ex.map(_analyze_worker, [(p, False) for p in ma01]))
        fa_rows = list(ex.map(_analyze_worker, [(p, True) for p in fa01]))

    def summarize(rows):
        keys = [k for k in rows[0] if k not in ("quintiles", "f0_curve")]
        out = {k: {"mean": float(np.nanmean([r[k] for r in rows])), "std": float(np.nanstd([r[k] for r in rows]))} for k in keys}
        out["quintiles"] = [float(x) for x in np.mean([r["quintiles"] for r in rows], axis=0)]
        return out

    # Human-human F0 correlation on Harvard 01-10
    hh_corrs, hh_rmses = [], []
    for mr, fr in zip(ma_rows, fa_rows):
        mc, fc = np.array(mr["f0_curve"]), np.array(fr["f0_curve"])
        hh_corrs.append(float(np.corrcoef(mc, fc)[0, 1]))
        hh_rmses.append(float(np.sqrt(np.mean((mc - fc) ** 2))))

    # MFA rhythm across 300 TSP utterances
    tsp_align = {}
    with gzip.open(ALIGN_GZ, "rt") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            utt, kind, t0, t1, lab = parts[0], parts[1], float(parts[2]), float(parts[3]), parts[4]
            if kind == "phone" and (utt in tsp_align or len(tsp_align) < 300):
                tsp_align.setdefault(utt, []).append((t0, t1, lab))
    npvis, vs, vu, allp, pauses = [], [], [], [], []
    for phs in tsp_align.values():
        clean = [(t0, t1, lab) for t0, t1, lab in phs if lab not in ("spn", "sil", "")]
        n_pau = sum(1 for i in range(1, len(clean)) if clean[i][0] - clean[i - 1][1] > 0.05)
        pauses.append(1.0 if n_pau > 0 else 0.0)
        vdurs = []
        for t0, t1, lab in clean:
            d = t1 - t0
            allp.append(d)
            if strip_stress(lab) in VOWELS_ARPA:
                vdurs.append(d)
                st = stress_of(lab)
                if st == 1:
                    vs.append(d)
                elif st == 0:
                    vu.append(d)
        if len(vdurs) >= 3:
            npvis.append(npvi(vdurs))
    v_all = vs + vu
    rhythm = {
        "npvi_v": float(np.nanmean(npvis)),
        "stressed_v_ms": float(np.median(vs) * 1000.0),
        "unstressed_v_ms": float(np.median(vu) * 1000.0),
        "su_ratio": float(np.median(vs) / np.median(vu)),
        "v_p90_p10": float(np.percentile(v_all, 90) / np.percentile(v_all, 10)),
        "lt45ms_pct": float(100.0 * np.mean(np.array(allp) < 0.045)),
        "plan_pause_rate": float(100.0 * np.mean(pauses)),
    }

    ref = {
        "male": summarize(m_rows),
        "female": summarize(f_rows),
        "ma01_curves": [r["f0_curve"] for r in ma_rows],
        "fa01_curves": [r["f0_curve"] for r in fa_rows],
        "human_human_f0_corr": float(np.mean(hh_corrs)),
        "human_human_f0_rmse": float(np.mean(hh_rmses)),
        "rhythm": rhythm,
    }
    with open(REF_CACHE, "w") as f:
        json.dump(ref, f, indent=2)
    return ref


def score_prosody(subset_a_dir: str, ref: dict):
    out = {}
    for body, is_f, ref_curves_key in [("male", False, "ma01_curves"), ("female", True, "fa01_curves")]:
        wavs = [os.path.join(subset_a_dir, f"train_harvard_{i:02d}-{body}.wav") for i in range(10)]
        missing = [w for w in wavs if not os.path.exists(w)]
        if missing:
            raise FileNotFoundError(f"Missing wavs in {subset_a_dir}: {missing[:2]}")
        with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
            rows = list(ex.map(_analyze_worker, [(w, is_f) for w in wavs]))

        keys = [k for k in rows[0] if k not in ("quintiles", "f0_curve")]
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
        agg["quintiles"] = [float(x) for x in np.mean([r["quintiles"] for r in rows], axis=0)]

        # Same-sentence F0 contour correlation vs MA01 / FA01
        corrs, rmses = [], []
        for r, hc in zip(rows, ref[ref_curves_key]):
            sc = np.array(r["f0_curve"])
            hc = np.array(hc)
            corrs.append(float(np.corrcoef(sc, hc)[0, 1]))
            rmses.append(float(np.sqrt(np.mean((sc - hc) ** 2))))
        agg["f0_corr_human"] = float(np.mean(corrs))
        agg["f0_rmse_st"] = float(np.mean(rmses))
        out[body] = agg

    # Sidecar rhythm (if --phones json exist for train_harvard_00..09-male.json)
    sidecars = [os.path.join(subset_a_dir, f"train_harvard_{i:02d}-male.json") for i in range(10)]
    rhythm = analyze_sidecars(sidecars)
    out["rhythm"] = rhythm

    # Composite Prosody Gap (mean normalized error across the 4 pillars; 0 = at human mean)
    def norm_err(val, target, scale):
        return abs(val - target) / scale

    pillar_macro = 0.5 * sum(
        (
            norm_err(out[b]["f0_corr_human"], ref["human_human_f0_corr"], 0.25)
            + norm_err(out[b]["f0_slope_utt"], ref[b]["f0_slope_utt"]["mean"], 2.5)
            + norm_err(out[b]["f0_end_drop"], ref[b]["f0_end_drop"]["mean"], 2.2)
            + max(0.0, out[b]["f0_q4_bounce"] - (-0.4)) / 0.8
        )
        / 4.0
        for b in ("male", "female")
    )
    pillar_micro = 0.5 * sum(
        (
            norm_err(out[b]["f0_p5_p95"], ref[b]["f0_p5_p95"]["mean"], 2.5)
            + norm_err(out[b]["f0_vel_med"], ref[b]["f0_vel_med"]["mean"], 5.0)
            + norm_err(out[b]["f0_acc_med"], ref[b]["f0_acc_med"]["mean"], 350.0)
        )
        / 3.0
        for b in ("male", "female")
    )
    r_terms = [
        0.5 * sum(norm_err(out[b]["dur_s"], ref[b]["dur_s"]["mean"], 0.35) for b in ("male", "female")),
        0.5 * sum(norm_err(out[b]["mod_5_10"], ref[b]["mod_5_10"]["mean"], 0.06) for b in ("male", "female")),
        0.5 * sum(norm_err(out[b]["max_pause_ms"], ref[b]["max_pause_ms"]["mean"], 50.0) for b in ("male", "female")),
    ]
    if rhythm:
        r_terms.extend([
            norm_err(rhythm["npvi_v"], ref["rhythm"]["npvi_v"], 6.0),
            norm_err(rhythm["v_p90_p10"], ref["rhythm"]["v_p90_p10"], 1.0),
            norm_err(rhythm["lt45ms_pct"], ref["rhythm"]["lt45ms_pct"], 10.0),
            norm_err(rhythm["plan_pause_rate"], ref["rhythm"]["plan_pause_rate"], 25.0),
        ])
    pillar_rhythm = float(np.mean(r_terms))
    pillar_end_vq = 0.5 * sum(
        (
            norm_err(out[b]["iv_end_drop"], ref[b]["iv_end_drop"]["mean"], 3.0)
            + norm_err(out[b]["hnr_mean"], ref[b]["hnr_mean"]["mean"], 4.0)
            + norm_err(out[b]["hnr_drop"], ref[b]["hnr_drop"]["mean"], 3.5)
            + norm_err(out[b]["f0_int_corr"], ref[b]["f0_int_corr"]["mean"], 0.25)
        )
        / 4.0
        for b in ("male", "female")
    )
    out["pillars"] = {
        "macro_f0": round(pillar_macro, 3),
        "micro_f0": round(pillar_micro, 3),
        "rhythm": round(pillar_rhythm, 3),
        "end_vq": round(pillar_end_vq, 3),
        "total_gap": round(0.25 * (pillar_macro + pillar_micro + pillar_rhythm + pillar_end_vq), 3),
    }
    return out


def load_suite(name: str):
    if name == "subset_a":
        rows = []
        for idx, line in enumerate(open(SUBA_TSV)):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            kind, text, split = parts[0], parts[1], parts[2]
            rows.append((f"{split}_{kind}_{idx:02d}", text, split))
        return rows
    if name == "expr":
        return [
            (tag, text, re.sub(r"\d+$", "", tag))
            for tag, text in (line.rstrip("\n").split("\t") for line in open(EXPR_TSV) if line.strip())
        ]
    if name == "nlp":
        return [
            (tag, text, tag.split("_")[0] if "_" in tag else re.sub(r"\d+$", "", tag))
            for tag, text in (line.rstrip("\n").split("\t") for line in open(NLP_TSV) if line.strip())
        ]
    raise ValueError(name)


def render_suites(chimera_bin: str, outdir: str, suites, env_dict: dict, jobs_n: int = 32):
    os.makedirs(outdir, exist_ok=True)
    env = os.environ.copy()
    for k, v in env_dict.items():
        env[k] = str(v)
    all_meta = []
    for sname in suites:
        sdir = os.path.join(outdir, sname)
        os.makedirs(sdir, exist_ok=True)
        jobs = []
        for tag, text, cat in load_suite(sname):
            for body in ("male", "female"):
                stem = f"{tag}-{body}"
                jobs.append({"stem": stem, "text": text, "body": body})
                all_meta.append((sname, tag, cat, text, body, os.path.join(sdir, stem)))
        jpath = os.path.join(outdir, f"{sname}_jobs.json")
        with open(jpath, "w") as f:
            json.dump(jobs, f)
        subprocess.run(
            [chimera_bin, "render", "texts", jpath, sdir, "--phones", "--jobs", str(jobs_n)],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    return all_meta


def norm_words(text: str):
    text = re.sub(r"[^a-z' ]+", " ", text.lower().replace("\u2019", "'"))
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)]


def run_guards(outdir: str, all_meta):
    lp = os.path.join(outdir, "wavs.txt")
    with open(lp, "w") as f:
        for _, _, _, _, _, stem in all_meta:
            f.write(os.path.abspath(stem + ".wav") + "\n")
    utmos_json = os.path.join(outdir, "utmos.json")
    subprocess.run([UTMOS_PY, UTMOS_SCRIPT, lp, utmos_json], check=True, stdout=subprocess.DEVNULL)
    ut = json.load(open(utmos_json))

    helper = f"""
import json, os, wave, numpy as np
from faster_whisper import WhisperModel
def load16k(path):
    with wave.open(path) as w:
        ch, rate = w.getnchannels(), w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float64)/32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    n = int(round(len(x)*16000/rate))
    return (np.fft.irfft(np.fft.rfft(x)[:n//2+1], n)*(n/len(x))).astype(np.float32)
m = WhisperModel('medium.en', device='cuda', compute_type='float16', download_root=os.path.expanduser('~/.cache/chimera-asr/models'))
jobs = {json.dumps([(f"{s}:{t}-{b}", stem + ".wav") for s, t, _, _, b, stem in all_meta])}
out = {{}}
for key, wav in jobs:
    segs, _ = m.transcribe(load16k(wav), language='en', beam_size=5, temperature=0.0, condition_on_previous_text=False, vad_filter=False)
    out[key] = ' '.join(s.text.strip() for s in segs)
print(json.dumps(out))
"""
    res = subprocess.run([WER_PY, "-c", helper], check=True, capture_output=True, text=True)
    hyps = json.loads(res.stdout)

    guards = {}
    for sname in sorted(set(m[0] for m in all_meta)):
        recs = [m for m in all_meta if m[0] == sname]
        u_vals = [ut[os.path.abspath(m[5] + ".wav")]["norm"] for m in recs]
        err = nref = 0
        by_cat = {}
        for s, tag, cat, text, body, stem in recs:
            key = f"{s}:{tag}-{body}"
            rw = norm_words(text)
            hw = norm_words(hyps[key])
            e = edits(rw, hw)
            err += e
            nref += len(rw)
            bc = by_cat.setdefault(cat, {"u": [], "e": 0, "n": 0})
            bc["u"].append(ut[os.path.abspath(stem + ".wav")]["norm"])
            bc["e"] += e
            bc["n"] += len(rw)
        guards[sname] = {
            "utmos": round(float(np.mean(u_vals)), 4),
            "wer_pct": round(100.0 * err / max(1, nref), 2),
            "errs": f"{err}/{nref}",
            "by_cat": {
                c: {
                    "utmos": round(float(np.mean(v["u"])), 4),
                    "wer_pct": round(100.0 * v["e"] / max(1, v["n"]), 2),
                    "errs": f"{v['e']}/{v['n']}",
                }
                for c, v in sorted(by_cat.items())
            },
        }
    return guards


def print_report(res: dict, ref: dict, base: dict | None = None):
    p = res["prosody"]
    bp = base["prosody"] if base else None
    print("\n================ WHITE-BOX PROSODY SCORECARD (train_harvard 00..09 vs TSP 23-spk) ================")
    pil = p["pillars"]
    if bp:
        bpil = bp["pillars"]
        print(
            f"PILLAR GAPS (lower=closer to human): "
            f"TOTAL {bpil['total_gap']:.3f} -> {pil['total_gap']:.3f} ({pil['total_gap']-bpil['total_gap']:+.3f}) | "
            f"MacroF0 {bpil['macro_f0']:.3f}->{pil['macro_f0']:.3f} | "
            f"MicroF0 {bpil['micro_f0']:.3f}->{pil['micro_f0']:.3f} | "
            f"Rhythm {bpil['rhythm']:.3f}->{pil['rhythm']:.3f} | "
            f"EndVQ {bpil['end_vq']:.3f}->{pil['end_vq']:.3f}"
        )
    else:
        print(
            f"PILLAR GAPS (lower=closer to human): "
            f"TOTAL {pil['total_gap']:.3f} | MacroF0 {pil['macro_f0']:.3f} | "
            f"MicroF0 {pil['micro_f0']:.3f} | Rhythm {pil['rhythm']:.3f} | EndVQ {pil['end_vq']:.3f}"
        )

    rows = [
        ("f0_corr_human", "Macro: F0 corr r", ref["human_human_f0_corr"], ref["human_human_f0_corr"]),
        ("f0_rmse_st", "Macro: F0 RMSE (st)", ref["human_human_f0_rmse"], ref["human_human_f0_rmse"]),
        ("f0_slope_utt", "Macro: F0 slope (st)", ref["male"]["f0_slope_utt"]["mean"], ref["female"]["f0_slope_utt"]["mean"]),
        ("f0_end_drop", "Macro: F0 Q1-Q4 (st)", ref["male"]["f0_end_drop"]["mean"], ref["female"]["f0_end_drop"]["mean"]),
        ("f0_q4_bounce", "Macro: Q4-Q3 bounce", ref["male"]["f0_q4_bounce"]["mean"], ref["female"]["f0_q4_bounce"]["mean"]),
        ("f0_p5_p95", "Micro: F0 p5-p95(st)", ref["male"]["f0_p5_p95"]["mean"], ref["female"]["f0_p5_p95"]["mean"]),
        ("f0_vel_med", "Micro: |dF0/dt| st/s", ref["male"]["f0_vel_med"]["mean"], ref["female"]["f0_vel_med"]["mean"]),
        ("f0_acc_med", "Micro: |d2F0/dt2|", ref["male"]["f0_acc_med"]["mean"], ref["female"]["f0_acc_med"]["mean"]),
        ("dur_s", "Rhythm: Dur (s)", ref["male"]["dur_s"]["mean"], ref["female"]["dur_s"]["mean"]),
        ("max_pause_ms", "Rhythm: MaxPause ms", ref["male"]["max_pause_ms"]["mean"], ref["female"]["max_pause_ms"]["mean"]),
        ("mod_5_10", "Rhythm: Mod 5.5-10Hz", ref["male"]["mod_5_10"]["mean"], ref["female"]["mod_5_10"]["mean"]),
        ("iv_end_drop", "EndVQ: Int Q1-Q4 dB", ref["male"]["iv_end_drop"]["mean"], ref["female"]["iv_end_drop"]["mean"]),
        ("f0_int_corr", "EndVQ: r(F0, Int)", ref["male"]["f0_int_corr"]["mean"], ref["female"]["f0_int_corr"]["mean"]),
        ("hnr_mean", "EndVQ: HNR mean dB", ref["male"]["hnr_mean"]["mean"], ref["female"]["hnr_mean"]["mean"]),
        ("hnr_drop", "EndVQ: HNR drop dB", ref["male"]["hnr_drop"]["mean"], ref["female"]["hnr_drop"]["mean"]),
    ]
    print(f"{'Metric':<22} | {'M Cur':>8} {'M Base':>8} {'TSP M':>8} | {'F Cur':>8} {'F Base':>8} {'TSP F':>8}")
    print("-" * 82)
    for key, label, tm, tf in rows:
        mc, fc = p["male"][key], p["female"][key]
        mb = f"{bp['male'][key]:8.2f}" if bp else f"{'-':>8}"
        fb = f"{bp['female'][key]:8.2f}" if bp else f"{'-':>8}"
        print(f"{label:<22} | {mc:8.2f} {mb} {tm:8.2f} | {fc:8.2f} {fb} {tf:8.2f}")

    print("\n5-Quintile F0 Arc (st rel. median):")
    for tag, q in [
        ("Synth M", p["male"]["quintiles"]),
        ("TSP 11M", ref["male"]["quintiles"]),
        ("Synth F", p["female"]["quintiles"]),
        ("TSP 12F", ref["female"]["quintiles"]),
    ]:
        print(f"  {tag:<9}: " + "  ".join(f"{x:+6.2f}" for x in q))

    if p.get("rhythm"):
        r = p["rhythm"]
        rr = ref["rhythm"]
        br = bp.get("rhythm", {}) if bp else {}
        print("\nSidecar Rhythm (train_harvard 00..09 vs TSP 300 MFA):")
        for k, lab in [
            ("npvi_v", "nPVI-V"),
            ("stressed_v_ms", "Stressed V med (ms)"),
            ("unstressed_v_ms", "Unstressed V med (ms)"),
            ("v_p90_p10", "Vowel p90/p10 ratio"),
            ("lt45ms_pct", "Phones < 45 ms (%)"),
            ("plan_pause_rate", "Plan pause >50ms (%)"),
        ]:
            bstr = f" (base {br[k]:.1f})" if k in br else ""
            print(f"  {lab:<22}: {r[k]:6.2f}{bstr}  |  TSP Human: {rr[k]:6.2f}")

    if "guards" in res:
        print("\nIntelligibility & Quality Guards:")
        bg = base.get("guards", {}) if base else {}
        for sname, g in res["guards"].items():
            binfo = f" (base UTMOS {bg[sname]['utmos']:.4f}, WER {bg[sname]['wer_pct']:.2f}%)" if sname in bg else ""
            print(f"  [{sname}] UTMOS={g['utmos']:.4f}  WER={g['wer_pct']:.2f}% ({g['errs']}){binfo}")
            for cat, cv in g["by_cat"].items():
                print(f"     - {cat:<10}: UTMOS={cv['utmos']:.4f}  WER={cv['wer_pct']:.2f}% ({cv['errs']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", help="Path to chimera binary to render fresh wavs + phone sidecars")
    ap.add_argument("--outdir", required=True, help="Output directory (or existing wav dir when --bin omitted)")
    ap.add_argument("--suites", default="subset_a,expr,nlp", help="Suites to render when --bin is set")
    ap.add_argument("--env-json", default="{}", help="JSON dict of env vars for chimera render")
    ap.add_argument("--with-guards", action="store_true", help="Also run UTMOS22 + Whisper medium.en")
    ap.add_argument("--against", help="Baseline prosody_report.json to compare against")
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()

    ref = build_or_load_tsp_ref()
    all_meta = None
    if args.bin:
        suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        all_meta = render_suites(args.bin, args.outdir, suites, json.loads(args.env_json), args.jobs)
        suba_dir = os.path.join(args.outdir, "subset_a")
    else:
        suba_dir = os.path.join(args.outdir, "subset_a") if os.path.isdir(os.path.join(args.outdir, "subset_a")) else args.outdir

    res = {"prosody": score_prosody(suba_dir, ref)}
    if args.with_guards and all_meta is not None:
        res["guards"] = run_guards(args.outdir, all_meta)

    report_path = os.path.join(args.outdir, "prosody_report.json")
    with open(report_path, "w") as f:
        json.dump(res, f, indent=2)

    base = json.load(open(args.against)) if args.against and os.path.exists(args.against) else None
    print_report(res, ref, base)
    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    main()
