#!/usr/bin/env python3
"""First-principles per-vowel & sonorant `phoneShift` physical inversion for CHIMERA.

Uses offline `facebook/wav2vec2-lv-60-espeak-cv-ft` (language-agnostic 50 Hz IPA CTC)
to locate each vowel/sonorant family in arbitrary real audio and in CHIMERA's own
rendered speech, measures formant residuals (Δlog F1, Δlog F2, Δlog F3), and maps
them via pure-physical CHIMERA vocal-tract Jacobians onto CHIMERA's `phoneShift`
articulators (lowercase `tbX`, `tbY`, `jaw`, `lipProt`, `root` — matching
`crates/chimera/src/anatomy/human.rs::ArticKey::NAMES`).

100% pure-physical calibration (zero real human audio in calibration or training).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
import torch

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon

CALIB_PATH = Path(__file__).resolve().parent / "vowel_jacobian_cal.json"
ESPEAK_MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"

# Canonical vowel/sonorant families:
# (family_name, espeak_ipa_tokens, chimera_ipa_targets, artic_keys)
# Note: CHIMERA planner.rs matches `phone_shift` against exact IPA or `base_of(ipa)`
# for both vowels (lines 1102-1127) and voiced sonorants (lines 1391-1416).
PHONE_FAMILIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "high_front",
        ("i", "iː", "ɪ", "e", "eɪ", "eː", "ᵻ"),
        ("i", "ɪ", "e"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "low_front",
        ("ɛ", "ɛː", "æ", "æː", "a", "aɪ"),
        ("ɛ", "æ", "a"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "low_back",
        ("ɑ", "ɑː", "ɔ", "ɔː", "ɒ", "aʊ"),
        ("ɑ", "ɔ", "ɒ"),
        ("tbX", "tbY", "jaw", "lipProt", "root"),
    ),
    (
        "mid_central",
        ("ʌ", "ə", "ɐ", "ɵ", "ɜ"),
        ("ʌ", "ə", "ɐ"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "high_back",
        ("u", "uː", "ʊ", "o", "oʊ", "oː", "ʉ", "ʉː"),
        ("u", "ʊ", "o"),
        ("tbX", "tbY", "lipProt", "root"),
    ),
    (
        "rhotic_sonorant",
        ("ɝ", "ɜː", "ɚ", "ɹ", "l", "əl", "ɫ"),
        ("ɝ", "ɚ", "ɹ", "l", "ɫ"),
        ("tbX", "tbY", "lipProt", "root"),
    ),
)

# Extra voiced nasal/glide group for real-engine closed-loop phoneShift polish
SONORANT_NASAL_PHONES: tuple[str, ...] = ("m", "n", "ŋ", "w", "j")

# Calibration sentence rich in all 6 families (purely synthetic CHIMERA rendering!)
CAL_SENTENCES: tuple[str, ...] = (
    "Heed hid hayed head had hod hawed hoed hood who'd hud heard.",
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
)

# Per-key safe bounds for phoneShift (conservative to preserve intelligibility / WER)
SHIFT_BOUNDS: dict[str, tuple[float, float]] = {
    "tbX": (-0.42, 0.42),
    "tbY": (-0.38, 0.38),
    "jaw": (-0.28, 0.28),
    "lipProt": (-0.30, 0.30),
    "root": (-0.35, 0.35),
    "larynx": (-0.32, 0.32),
}

_ESPEAK_CACHE: dict[str, Any] = {}


def _get_espeak_aligner(device: str = "cuda") -> tuple[Any, Any, Any, dict[int, str], int]:
    """Load and cache offline `facebook/wav2vec2-lv-60-espeak-cv-ft` on GPU."""
    key = f"espeak:{device}"
    if key not in _ESPEAK_CACHE:
        from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        fe = Wav2Vec2FeatureExtractor.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True)
        model = Wav2Vec2ForCTC.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True).to(device).eval()
        id2tok = {v: k for k, v in tok.get_vocab().items()}
        pad_id = int(tok.pad_token_id)
        _ESPEAK_CACHE[key] = (fe, tok, model, id2tok, pad_id)
    return _ESPEAK_CACHE[key]


def _espeak_token_to_family() -> dict[str, str]:
    mp: dict[str, str] = {}
    for fam, es_toks, _, _ in PHONE_FAMILIES:
        for t in es_toks:
            mp[t] = fam
    return mp


_TOK2FAM = _espeak_token_to_family()


def measure_family_formants(
    x: np.ndarray,
    sr: int,
    sex: str,
    *,
    device: str = "cuda",
    min_prob: float = 0.30,
) -> dict[str, dict[str, Any]]:
    """Detect IPA vowel/sonorant frames via wav2vec2-espeak and measure robust (F1, F2, F3) per family."""
    x_f = np.asarray(x, dtype=np.float32)
    if x_f.ndim > 1:
        x_f = x_f.mean(axis=1)
    if len(x_f) < int(0.35 * sr):
        return {}

    x16 = x_f if sr == 16000 else librosa.resample(x_f, orig_sr=sr, target_sr=16000)
    x24 = x_f if sr == 24000 else librosa.resample(x_f, orig_sr=sr, target_sr=24000)
    # Limit to 20s for fast inference
    if len(x16) > 20 * 16000:
        x16 = x16[: 20 * 16000]
        x24 = x24[: 20 * 24000]

    fe, _, model, id2tok, pad_id = _get_espeak_aligner(device=device)
    inp = fe(x16, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(inp).logits[0], dim=-1)  # [T, V]
    top_p, top_i = probs.max(dim=-1)
    top_p_np = top_p.cpu().numpy()
    top_i_np = top_i.cpu().numpy()
    n_t = len(top_i_np)
    dur_s = len(x16) / 16000.0
    if n_t < 3 or dur_s < 0.2:
        return {}

    # Praat Burg formants + pitch on 24 kHz audio (10 ms step)
    snd = parselmouth.Sound(x24.astype(np.float64), sampling_frequency=24000.0)
    max_fmt = 5000.0 if sex == "male" else 5600.0
    f_lo = 55.0 if sex == "male" else 110.0
    f_hi = 260.0 if sex == "male" else 420.0
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=f_lo, pitch_ceiling=f_hi)
    formant = snd.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=5,
        maximum_formant=max_fmt,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )

    fam_samples: dict[str, list[tuple[float, float, float]]] = {fam: [] for fam, _, _, _ in PHONE_FAMILIES}
    for ti in range(n_t):
        tid = int(top_i_np[ti])
        if tid == pad_id or float(top_p_np[ti]) < min_prob:
            continue
        tok_s = id2tok.get(tid, "")
        fam = _TOK2FAM.get(tok_s)
        if fam is None:
            # Fallback: strip length / diacritic markers
            base_t = tok_s.replace("ː", "").replace("̩", "")
            fam = _TOK2FAM.get(base_t)
        if fam is None:
            continue

        t_center = (ti + 0.5) * (dur_s / n_t)
        # Sample ±20 ms around CTC spike (3 probes) to capture vowel steady-state nucleus
        for dt in (-0.018, 0.0, 0.018):
            tq = t_center + dt
            if tq < 0.02 or tq > dur_s - 0.02:
                continue
            f0 = float(pitch.get_value_at_time(tq))
            if not np.isfinite(f0) or f0 <= 0.0:
                continue
            f1 = float(formant.get_value_at_time(1, tq))
            f2 = float(formant.get_value_at_time(2, tq))
            f3 = float(formant.get_value_at_time(3, tq))
            if (
                np.isfinite(f1) and np.isfinite(f2) and np.isfinite(f3)
                and 180.0 < f1 < 1150.0
                and f1 + 140.0 < f2 < 3100.0
                and f2 + 220.0 < f3 < 4200.0
            ):
                fam_samples[fam].append((f1, f2, f3))

    out: dict[str, dict[str, Any]] = {}
    for fam, pts in fam_samples.items():
        if len(pts) < 2:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        out[fam] = {
            "n": len(pts),
            "f1": float(np.median(arr[:, 0])),
            "f2": float(np.median(arr[:, 1])),
            "f3": float(np.median(arr[:, 2])),
            "log_f": np.log(np.median(arr, axis=0)).tolist(),
        }
    return out


def measure_or_load_vowel_jacobians(
    chimera_bin: Path,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    *,
    force: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    """Calibrate pure-physical ∂(log F1, log F2, log F3) / ∂(tbX, tbY, jaw, lipProt, root) per family.

    100% synthetic CHIMERA renders (zero real human audio). Cached to `vowel_jacobian_cal.json`.
    """
    if CALIB_PATH.exists() and not force:
        try:
            data = json.loads(CALIB_PATH.read_text())
            if data.get("version") == 1 and "male" in data and "female" in data:
                return data
        except Exception:
            pass

    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=14, fs=24000, conformer_path=conf_p)
    cal: dict[str, Any] = {"version": 1}
    eps = 0.16

    try:
        with tempfile.TemporaryDirectory(prefix="chimera_vjac_") as td:
            tdp = Path(td)
            plans = [
                {"id": f"{sex}_{i}", "text": txt, "body": sex, "tail": 0.12}
                for sex in ("male", "female")
                for i, txt in enumerate(CAL_SENTENCES)
            ]
            daemon.plan(plans)

            for sex in ("male", "female"):
                # Build finite-difference jobs: base + (+eps, -eps) on each (family, key)
                variants: list[tuple[str, dict[str, Any]]] = [("base", {"base": sex})]
                for fam, _, ch_phones, akeys in PHONE_FAMILIES:
                    for ak in akeys:
                        for sign, stag in ((+eps, "p"), (-eps, "m")):
                            ps = {ph: {ak: sign} for ph in ch_phones}
                            variants.append((f"{fam}__{ak}__{stag}", {"base": sex, "phoneShift": ps}))

                rdir = tdp / sex
                rdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                for vi, (vtag, prof) in enumerate(variants):
                    for pi in range(len(CAL_SENTENCES)):
                        jobs.append({"stem": f"v{vi:03d}_p{pi}", "plan_id": f"{sex}_{pi}", "profile": prof})
                daemon.render(rdir, jobs)

                # Concatenate the 3 calibration sentences per variant and measure family formants
                def _load_concat(vi: int) -> np.ndarray:
                    parts = []
                    gap = np.zeros(int(0.08 * 24000), dtype=np.float32)
                    for pi in range(len(CAL_SENTENCES)):
                        w, _ = librosa.load(str(rdir / f"v{vi:03d}_p{pi}.wav"), sr=24000, mono=True)
                        parts.append(w.astype(np.float32))
                        parts.append(gap)
                    return np.concatenate(parts, axis=0)

                meas: dict[str, dict[str, Any]] = {}
                for vi, (vtag, _) in enumerate(variants):
                    meas[vtag] = measure_family_formants(_load_concat(vi), 24000, sex, device=device)

                sex_cal: dict[str, Any] = {}
                for fam, _, ch_phones, akeys in PHONE_FAMILIES:
                    base_m = meas["base"].get(fam)
                    if base_m is None:
                        continue
                    J = np.zeros((3, len(akeys)), dtype=np.float64)
                    for ki, ak in enumerate(akeys):
                        mp = meas.get(f"{fam}__{ak}__p", {}).get(fam)
                        mm = meas.get(f"{fam}__{ak}__m", {}).get(fam)
                        if mp is not None and mm is not None:
                            J[:, ki] = (np.asarray(mp["log_f"]) - np.asarray(mm["log_f"])) / (2.0 * eps)
                        elif mp is not None:
                            J[:, ki] = (np.asarray(mp["log_f"]) - np.asarray(base_m["log_f"])) / eps
                    sex_cal[fam] = {
                        "phones": list(ch_phones),
                        "keys": list(akeys),
                        "base_f": [base_m["f1"], base_m["f2"], base_m["f3"]],
                        "J": np.round(J, 5).tolist(),
                    }
                cal[sex] = sex_cal
    finally:
        daemon.close()

    CALIB_PATH.write_text(json.dumps(cal, indent=2))
    return cal


def compute_analytical_phone_shift(
    target_wav: np.ndarray,
    target_sr: int,
    clone_wav: np.ndarray,
    clone_sr: int,
    sex: str,
    cal: dict[str, Any],
    *,
    scale: float = 1.0,
    ridge: float = 0.035,
    max_step: float = 0.30,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, float]] | None, dict[str, Any]]:
    """Compute damped physical Newton `phoneShift` aligning clone's per-family (F1, F2, F3) to target."""
    tgt_f = measure_family_formants(target_wav, target_sr, sex, device=device)
    cln_f = measure_family_formants(clone_wav, clone_sr, sex, device=device)
    sex_cal = cal.get(sex, {})

    out: dict[str, dict[str, float]] = {}
    diag: dict[str, Any] = {}
    # Emphasize F1 & F2 (strongest speaker-identity & vowel quality), moderate F3
    W = np.diag([1.0, 1.35, 0.85])

    for fam, _, ch_phones, akeys in PHONE_FAMILIES:
        tf = tgt_f.get(fam)
        cf = cln_f.get(fam)
        fc = sex_cal.get(fam)
        if tf is None or cf is None or fc is None:
            continue
        # Confidence weight based on observed sample count in target audio
        n_obs = int(tf["n"])
        conf = min(1.0, math.sqrt(n_obs / 6.0))
        dlogf = np.asarray(tf["log_f"], dtype=np.float64) - np.asarray(cf["log_f"], dtype=np.float64)
        # Guard extreme formant tracking outliers (> ±28% shift clipped smoothly)
        dlogf = np.clip(dlogf, -0.25, 0.25)

        J = np.asarray(fc["J"], dtype=np.float64)  # [3, K]
        if float(np.linalg.norm(J)) < 1e-4:
            continue
        A = J.T @ W @ J + (ridge / max(conf, 0.25)) * np.eye(J.shape[1], dtype=np.float64)
        b = J.T @ W @ dlogf
        try:
            dtheta = np.linalg.solve(A, b) * (scale * conf)
        except np.linalg.LinAlgError:
            continue

        patch: dict[str, float] = {}
        for ki, ak in enumerate(akeys):
            lo, hi = SHIFT_BOUNDS.get(ak, (-0.30, 0.30))
            v = float(np.clip(dtheta[ki], max(lo, -max_step), min(hi, max_step)))
            if abs(v) >= 0.012:
                patch[ak] = round(v, 4)

        if patch:
            for ph in ch_phones:
                out[ph] = dict(patch)
            diag[fam] = {
                "n_tgt": n_obs,
                "tgt_f123": [round(tf["f1"], 1), round(tf["f2"], 1), round(tf["f3"], 1)],
                "cln_f123": [round(cf["f1"], 1), round(cf["f2"], 1), round(cf["f3"], 1)],
                "patch": patch,
            }

    return (out or None), diag


def scale_phone_shift(
    ps: dict[str, dict[str, float]] | None,
    alpha: float,
) -> dict[str, dict[str, float]] | None:
    """Scale an existing phoneShift dict by `alpha` within safe physical bounds."""
    if not ps or abs(alpha) < 1e-4:
        return None
    out: dict[str, dict[str, float]] = {}
    for ph, kvs in ps.items():
        p2: dict[str, float] = {}
        for k, v in kvs.items():
            lo, hi = SHIFT_BOUNDS.get(k, (-0.35, 0.35))
            sv = float(np.clip(float(v) * alpha, lo, hi))
            if abs(sv) >= 0.010:
                p2[k] = round(sv, 4)
        if p2:
            out[ph] = p2
    return out or None


def merge_phone_shifts(
    base_ps: dict[str, dict[str, float]] | None,
    delta_ps: dict[str, dict[str, float]] | None,
) -> dict[str, dict[str, float]] | None:
    """Add two phoneShift dictionaries cleanly within safe physical bounds."""
    if not base_ps and not delta_ps:
        return None
    out: dict[str, dict[str, float]] = {}
    all_phones = set((base_ps or {}).keys()) | set((delta_ps or {}).keys())
    for ph in sorted(all_phones):
        a = (base_ps or {}).get(ph, {})
        b = (delta_ps or {}).get(ph, {})
        merged: dict[str, float] = {}
        for k in set(a.keys()) | set(b.keys()):
            lo, hi = SHIFT_BOUNDS.get(k, (-0.35, 0.35))
            sv = float(np.clip(float(a.get(k, 0.0)) + float(b.get(k, 0.0)), lo, hi))
            if abs(sv) >= 0.010:
                merged[k] = round(sv, 4)
        if merged:
            out[ph] = merged
    return out or None


# 14D structured lowercase phoneShift basis for fast real-engine closed-loop polish:
# 6 vowel/sonorant families × (tbX, tbY) + 2 global sonorant/nasal posture axes (lipProt, root)
def decode_14d_phone_shift(w14: np.ndarray, max_shift: float = 0.28) -> dict[str, dict[str, float]] | None:
    """Decode a 14D vector into lowercase CHIMERA `phoneShift` across all 6 vowel families + nasals."""
    w = np.clip(np.asarray(w14, dtype=np.float64), -max_shift, max_shift)
    if float(np.max(np.abs(w))) < 0.012:
        return None
    out: dict[str, dict[str, float]] = {}
    for fi, (_, _, ch_phones, _) in enumerate(PHONE_FAMILIES):
        dx = round(float(w[2 * fi]), 4)
        dy = round(float(w[2 * fi + 1]), 4)
        patch: dict[str, float] = {}
        if abs(dx) >= 0.012:
            patch["tbX"] = dx
        if abs(dy) >= 0.012:
            patch["tbY"] = dy
        if patch:
            for ph in ch_phones:
                out[ph] = dict(patch)
    # Last 2 dims: sonorant/nasal resonance cavity posture (root, tbY on /m n ŋ w j/)
    n_root = round(float(w[12]), 4)
    n_tby = round(float(w[13]), 4)
    if abs(n_root) >= 0.012 or abs(n_tby) >= 0.012:
        npatch: dict[str, float] = {}
        if abs(n_root) >= 0.012:
            npatch["root"] = n_root
        if abs(n_tby) >= 0.012:
            npatch["tbY"] = n_tby
        for ph in SONORANT_NASAL_PHONES:
            out[ph] = dict(npatch)
    return out or None

