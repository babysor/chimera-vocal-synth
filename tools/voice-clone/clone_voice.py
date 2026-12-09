#!/usr/bin/env python3
"""CHIMERA Physical Voice Cloner (Analysis-by-Synthesis + Modern TTS Composite Loss).

Given 1..N reference recordings (5-20 s total) of any real speaker, optimizes a pure-physical
CHIMERA `VoiceProfile` (27+ anatomical, wall, articulatory-setting, and Birkholz-Titze zipper
glottis parameters) using multi-core Rust `chimera render texts` + GPU Modern TTS losses
(`WavLM-SV`, DTW/frame-aligned `80-bin Log-Mel`, `Multi-Resolution STFT`, `LTAS`, `6-Band`).

Usage:
  python3 tools/voice-clone/clone_voice.py \\
    --ref ref1.wav ref2.wav \\
    --text "First sentence." "Second sentence." \\
    --out cloned_speaker.voice.json \\
    --chimera-bin target/release/chimera
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from cmaes import CMAES
from param_space import (
    STAGE1_KEYS,
    TRACT_KEYS,
    all_specs,
    blend_profile,
    default_u,
    profile_to_u,
    u_to_profile,
    u_to_z,
    z_to_profile,
    z_to_u,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, TargetCache, _effective_cpus

# Spoken-English phrase contour median relative to nominal `f0` register input.
DEFAULT_F0_REALIZED_RATIO_MALE = 0.966
DEFAULT_F0_REALIZED_RATIO_FEMALE = 0.958


def auto_transcribe(wav_paths: list[Path]) -> list[str]:
    """Auto-transcribe reference clips using cached faster-whisper medium.en when text is omitted."""
    asr_py = Path.home() / ".cache/chimera-asr/.venv/bin/python"
    py_exe = str(asr_py) if asr_py.exists() else "python3"
    code = (
        "import json, sys, wave, numpy as np\n"
        "from faster_whisper import WhisperModel\n"
        "def load16k(path):\n"
        "    with wave.open(path) as w:\n"
        "        ch, rate = w.getnchannels(), w.getframerate()\n"
        "        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float64) / 32768.0\n"
        "    x = x.reshape(-1, ch).mean(axis=1)\n"
        "    if rate == 16000: return x.astype(np.float32)\n"
        "    n = int(round(len(x) * 16000 / rate))\n"
        "    return (np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))).astype(np.float32)\n"
        "m = WhisperModel('medium.en', device='cuda', compute_type='float16', local_files_only=True)\n"
        "out = []\n"
        "for p in sys.argv[1:]:\n"
        "    segs, _ = m.transcribe(load16k(p), beam_size=5, vad_filter=False)\n"
        "    out.append(' '.join(s.text.strip() for s in segs).strip() or 'Hello.')\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run([py_exe, "-c", code] + [str(p) for p in wav_paths], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Whisper auto_transcribe failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def render_batch(
    chimera_bin: Path,
    jobs: list[dict[str, Any]],
    out_dir: Path,
    num_jobs: int = 32,
) -> None:
    jobs_file = out_dir / "_jobs.json"
    jobs_file.write_text(json.dumps(jobs))
    cmd = [
        str(chimera_bin),
        "render",
        "texts",
        str(jobs_file),
        str(out_dir),
        "--jobs",
        str(num_jobs),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"chimera render texts failed:\n{proc.stderr}\n{proc.stdout}")


class PersistentRenderDaemon:
    """Persistent `chimera render daemon` keeping CMUdict G2P & speech Plans warm across generations."""

    def __init__(self, chimera_bin: Path, num_jobs: int = 48) -> None:
        self.proc: subprocess.Popen[str] | None = subprocess.Popen(
            [str(chimera_bin), "render", "daemon", "--jobs", str(num_jobs)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"chimera render daemon failed to start:\n{err}")
        resp = json.loads(ready_line)
        if not resp.get("ready"):
            raise RuntimeError(f"unexpected daemon banner: {resp}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("chimera render daemon is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"chimera render daemon exited unexpectedly:\n{err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"chimera render daemon error: {resp.get('error')}")
        return resp

    def plan(self, plans: list[dict[str, Any]]) -> None:
        self._call({"cmd": "plan", "plans": plans})

    def render(self, out_dir: Path, jobs: list[dict[str, Any]]) -> None:
        self._call({"cmd": "render", "out_dir": str(out_dir), "jobs": jobs})

    def clear(self) -> None:
        self._call({"cmd": "clear"})

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin and self.proc.poll() is None:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None


def estimate_prosody_anchor(
    targets: list[TargetCache],
    chimera_bin: Path,
    sex: str,
    tmp_dir: Path,
    num_jobs: int = 16,
) -> tuple[float, float, float, dict[str, float]]:
    """Measure target speaker's median F0, pitch excursion (accent), and speaking rate vs stock CHIMERA."""
    f0_meds = [t.praat["f0_median"] for t in targets]
    iqrs = [t.praat["f0_iqr_st"] for t in targets]
    target_f0 = float(np.median(f0_meds))
    target_iqr = float(np.median(iqrs))

    # Render stock CHIMERA on the fit texts once to calibrate exact F0 gain and speaking rate
    base_dir = tmp_dir / "_anchor"
    base_dir.mkdir(parents=True, exist_ok=True)
    stock_f0_in = 168.0 if sex == "female" else 84.5
    jobs = [{"stem": f"a_{i}", "text": t.text, "body": sex} for i, t in enumerate(targets)]
    render_batch(chimera_bin, jobs, base_dir, num_jobs=min(num_jobs, len(jobs)))

    from tts_losses import extract_praat_profile, load_mono

    s_f0s, s_iqrs, dur_ratios = [], [], []
    per_utt_rate: dict[str, float] = {}
    for i, t in enumerate(targets):
        y, sr = load_mono(base_dir / f"a_{i}.wav")
        sp = extract_praat_profile(y, sr, sex_hint=sex)
        s_f0s.append(sp["f0_median"])
        s_iqrs.append(sp["f0_iqr_st"])
        # Rate > 1 makes CHIMERA faster (shorter duration)
        r_utt = float(np.clip(sp["speech_dur"] / max(t.praat["speech_dur"], 0.15), 0.72, 1.30))
        dur_ratios.append(r_utt)
        per_utt_rate[t.utt_id] = r_utt

    realized_ratio = float(np.median(s_f0s)) / stock_f0_in if s_f0s else (
        DEFAULT_F0_REALIZED_RATIO_FEMALE if sex == "female" else DEFAULT_F0_REALIZED_RATIO_MALE
    )
    f0_hz_init = float(np.clip(target_f0 / max(realized_ratio, 0.7), 62.0, 310.0))
    stock_iqr = float(np.median(s_iqrs)) if s_iqrs else 3.5
    accent_est = float(np.clip(0.22 * (target_iqr / max(stock_iqr, 1.0)), 0.10, 0.40))
    rate_est = float(np.clip(np.median(dur_ratios), 0.76, 1.25))
    return f0_hz_init, accent_est, rate_est, per_utt_rate


def clone_speaker(
    targets: list[TargetCache],
    chimera_bin: Path,
    loss_engine: ModernTTSLossEngine,
    *,
    sex: str | None = None,
    name: str | None = None,
    init_profile: dict[str, Any] | None = None,
    iters: int = 28,
    stage1_iters: int = 16,
    two_stage: bool = True,
    popsize: int = 24,
    sigma0: float = 0.65,
    prior_weight: float = 0.010,
    source_prior_mult: float = 2.0,
    source_strength: float = 0.40,
    fit_rate: bool = False,
    copy_synth_fit: bool = True,
    use_rich_loss: bool = True,
    utmos_floor: float = 3.50,
    num_jobs: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Run 1- or 2-stage CMA-ES physical voice cloning on `targets` and return `(best_profile, history)`."""
    if num_jobs is None:
        num_jobs = min(48, _effective_cpus())
    if sex is None:
        sex_votes = [t.praat["sex"] for t in targets]
        sex = "female" if sex_votes.count("female") > len(sex_votes) / 2 else "male"

    if use_rich_loss and any(t.wavlm_l13 is None for t in targets):
        l13_l, _ = loss_engine.wavlm_layer_features([t.wav_16k_cm for t in targets], batch_size=len(targets))
        for t, feat in zip(targets, l13_l):
            t.wavlm_l13 = feat

    utmos_scorer = PersistentUTMOS() if use_rich_loss else None
    render_daemon: PersistentRenderDaemon | None = None
    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    try:
        with tempfile.TemporaryDirectory(prefix="chimera_clone_", dir=tmp_root) as td:
            tmp_dir = Path(td)
            f0_hz_init, accent_est, rate_est, per_utt_rate = estimate_prosody_anchor(
                targets, chimera_bin, sex, tmp_dir, num_jobs=num_jobs
            )
            include_f0 = not copy_synth_fit
            specs = all_specs(sex, include_f0=include_f0)
            u_def = default_u(sex, include_f0=include_f0, f0_hz=f0_hz_init)
            z_def = u_to_z(u_def)
            dim_prior_w = np.array(
                [1.0 if (s.key in TRACT_KEYS or s.key == "f0Hz") else source_prior_mult for s in specs],
                dtype=np.float64,
            )

            if copy_synth_fit:
                render_daemon = PersistentRenderDaemon(chimera_bin, num_jobs=num_jobs)
                plan_items = []
                for ui, tgt in enumerate(targets):
                    item: dict[str, Any] = {
                        "id": f"u{ui:02d}",
                        "text": tgt.text,
                        "body": sex,
                        "f0_hz": round(float(f0_hz_init), 3),
                        "accent": round(float(np.clip(accent_est, 0.08, 0.45)), 4),
                        "t0": round(float(tgt.praat["speech_t0"]), 4),
                        "rate": round(float(0.86 * per_utt_rate[tgt.utt_id]), 4),
                        "tail": 0.12,
                    }
                    if tgt.praat["f0_track"]:
                        item["f0_track"] = tgt.praat["f0_track"]
                    plan_items.append(item)
                render_daemon.plan(plan_items)

            if init_profile is not None:
                u_init = profile_to_u(init_profile, sex, include_f0=include_f0)
                z0 = u_to_z(u_init)
                sigma_start = min(sigma0, 0.45)
            else:
                z0 = z_def.copy()
                sigma_start = sigma0

            history: list[dict[str, float]] = []
            best_z = z0.copy()
            best_prof: dict[str, Any] = z_to_profile(
                z0,
                sex,
                include_f0=include_f0,
                fixed_f0_hz=f0_hz_init,
                accent=accent_est,
                rate=rate_est,
                name=name,
            )
            t_start = time.time()

            def run_stage(
                stage_name: str,
                z_anchor: np.ndarray,
                active_idx: np.ndarray,
                n_iters: int,
                sig: float,
                stage_seed: int,
            ) -> tuple[np.ndarray, dict[str, Any]]:
                nonlocal history
                es = CMAES(z_anchor[active_idx], sigma0=sig, popsize=popsize, seed=stage_seed)
                local_best_z = z_anchor.copy()
                local_best_prof = z_to_profile(
                    local_best_z,
                    sex,
                    include_f0=include_f0,
                    fixed_f0_hz=f0_hz_init,
                    accent=accent_est,
                    rate=rate_est,
                    name=name,
                )
                for gen in range(n_iters):
                    sub_zs = es.ask()
                    zs = np.repeat(z_anchor[None, :], len(sub_zs), axis=0)
                    zs[:, active_idx] = sub_zs
                    gen_dir = tmp_dir / f"{stage_name}_g{gen:02d}"
                    gen_dir.mkdir(parents=True, exist_ok=True)
                    jobs: list[dict[str, Any]] = []
                    flat_targets: list[TargetCache] = []
                    flat_wavs: list[Path] = []
                    cand_profiles: list[dict[str, Any]] = []

                    for ci, z in enumerate(zs):
                        prof = z_to_profile(
                            z,
                            sex,
                            include_f0=include_f0,
                            fixed_f0_hz=f0_hz_init,
                            accent=accent_est,
                            rate=rate_est,
                            name=name,
                        )
                        cand_profiles.append(prof)
                        for ui, tgt in enumerate(targets):
                            stem = f"c{ci:02d}_u{ui:02d}"
                            if render_daemon is not None:
                                jobs.append({"stem": stem, "plan_id": f"u{ui:02d}", "profile": prof})
                            else:
                                job: dict[str, Any] = {
                                    "stem": stem,
                                    "text": tgt.text,
                                    "body": sex,
                                    "profile": prof,
                                    "tail": 0.12,
                                }
                                if copy_synth_fit:
                                    job["t0"] = round(float(tgt.praat["speech_t0"]), 4)
                                    job["rate"] = round(float(0.86 * per_utt_rate[tgt.utt_id]), 4)
                                    if tgt.praat["f0_track"]:
                                        job["f0_track"] = tgt.praat["f0_track"]
                                jobs.append(job)
                            flat_targets.append(tgt)
                            flat_wavs.append(gen_dir / f"{stem}.wav")

                    t_r0 = time.time()
                    if render_daemon is not None:
                        render_daemon.render(gen_dir, jobs)
                    else:
                        render_batch(chimera_bin, jobs, gen_dir, num_jobs=num_jobs)
                    t_ren = time.time() - t_r0
                    t_s0 = time.time()
                    scores = loss_engine.score_batch_fast(
                        flat_wavs,
                        flat_targets,
                        direct_aligned=False,
                        use_wavlm_l13=use_rich_loss,
                        use_praat=use_rich_loss,
                        utmos_scorer=utmos_scorer,
                        utmos_floor=utmos_floor,
                    )
                    t_sco = time.time() - t_s0

                    n_u = len(targets)
                    fitness = np.empty(len(zs), dtype=np.float64)
                    cand_metrics: list[dict[str, float]] = []
                    band_w = np.array([0.85, 1.10, 1.35, 1.00, 1.35, 1.45], dtype=np.float64)
                    for ci in range(len(zs)):
                        chunk = scores[ci * n_u : (ci + 1) * n_u]
                        raw_loss = float(np.mean([s["loss"] for s in chunk]))
                        sys_band = float(np.mean(band_w * np.abs(np.mean([s["band_signed"] for s in chunk], axis=0))))
                        prior = prior_weight * float(np.mean(dim_prior_w * ((zs[ci] - z_def) ** 2)))
                        fitness[ci] = raw_loss + 0.36 * sys_band + prior
                        cand_metrics.append(
                            {
                                "loss": raw_loss,
                                "total": float(fitness[ci]),
                                "sv_cos_cm": float(np.mean([s["sv_cos_cm"] for s in chunk])),
                                "sv_cos_raw": float(np.mean([s["sv_cos_raw"] for s in chunk])),
                                "dtw_mel_l1_db": float(np.mean([s["dtw_mel_l1_db"] for s in chunk])),
                                "mr_stft_loss": float(np.mean([s["mr_stft_loss"] for s in chunk])),
                                "ltas_mean_l1_db": float(np.mean([s["ltas_mean_l1_db"] for s in chunk])),
                                "band_l1_db": float(np.mean([s["band_l1_db"] for s in chunk])),
                                "wavlm_l13_dtw": float(np.mean([s["wavlm_l13_dtw"] for s in chunk])),
                                "f2_abs_err_hz": float(np.mean([s["f2_abs_err_hz"] for s in chunk])),
                                "utmos": float(np.mean([s["utmos"] for s in chunk])),
                            }
                        )

                    best_ci = int(np.argmin(fitness))
                    prev_best = es.best_f
                    es.tell(sub_zs, fitness)
                    if fitness[best_ci] <= prev_best:
                        local_best_z = zs[best_ci].copy()
                        local_best_prof = cand_profiles[best_ci]

                    rec = {
                        "stage": stage_name,
                        "gen": gen,
                        "elapsed_s": round(time.time() - t_start, 1),
                        "render_s": round(t_ren, 2),
                        "score_s": round(t_sco, 2),
                        "sigma": round(es.sigma, 3),
                        **cand_metrics[best_ci],
                    }
                    history.append(rec)
                    if verbose and (gen == 0 or (gen + 1) % 4 == 0 or gen == n_iters - 1):
                        print(
                            f"  [{stage_name} {gen+1:02d}/{n_iters}] loss={rec['loss']:.3f} sv_cm={rec['sv_cos_cm']:.4f} "
                            f"l13={rec['wavlm_l13_dtw']:.4f} mel={rec['dtw_mel_l1_db']:.2f} "
                            f"f2={rec['f2_abs_err_hz']:.0f}Hz utm={rec['utmos']:.3f} "
                            f"r={t_ren:.2f}s s={t_sco:.2f}s sig={rec['sigma']:.2f} ({rec['elapsed_s']:.1f}s)",
                            flush=True,
                        )

                    for wf in flat_wavs:
                        wf.unlink(missing_ok=True)
                    shutil.rmtree(gen_dir, ignore_errors=True)
                return local_best_z, local_best_prof

            all_idx = np.arange(len(specs), dtype=np.int64)
            if two_stage and stage1_iters > 0:
                s1_idx = np.array([i for i, s in enumerate(specs) if s.key in STAGE1_KEYS], dtype=np.int64)
                best_z, best_prof = run_stage("s1", best_z, s1_idx, stage1_iters, sigma_start, seed)
                s2_sigma = 0.36 if init_profile is not None else 0.48
                best_z, best_prof = run_stage("s2", best_z, all_idx, iters, s2_sigma, seed + 1)
            else:
                best_z, best_prof = run_stage("s2", best_z, all_idx, iters, sigma_start, seed)

            if source_strength < 0.999 or not fit_rate:
                best_prof = blend_profile(
                    best_prof,
                    sex,
                    tract_strength=1.0,
                    source_strength=source_strength,
                    keep_rate=fit_rate,
                )

            fin_dir = tmp_dir / "_f0_cal"
            fin_dir.mkdir(parents=True, exist_ok=True)
            cal_jobs = [{"stem": f"f_{i}", "text": t.text, "body": sex, "profile": best_prof} for i, t in enumerate(targets)]
            render_batch(chimera_bin, cal_jobs, fin_dir, num_jobs=min(num_jobs, len(cal_jobs)))
            from tts_losses import extract_praat_profile, load_mono

            syn_f0s, dur_ratios = [], []
            target_f0_med = float(np.median([t.praat["f0_median"] for t in targets]))
            for i, t in enumerate(targets):
                y, sr = load_mono(fin_dir / f"f_{i}.wav")
                sp = extract_praat_profile(y, sr, sex_hint=sex)
                syn_f0s.append(sp["f0_median"])
                dur_ratios.append(sp["speech_dur"] / max(t.praat["speech_dur"], 0.15))
            if syn_f0s:
                syn_med = float(np.median(syn_f0s))
                if syn_med > 40.0:
                    corr = target_f0_med / syn_med
                    best_prof["f0Hz"] = round(float(np.clip(best_prof["f0Hz"] * corr, 62.0, 320.0)), 2)

            return best_prof, history
    finally:
        if render_daemon is not None:
            render_daemon.close()
        if utmos_scorer is not None:
            utmos_scorer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Clone a real speaker into a pure-physical CHIMERA VoiceProfile JSON.")
    ap.add_argument("--ref", nargs="+", type=Path, help="Reference WAV files (1..N clips, ~5-20s total)")
    ap.add_argument("--text", nargs="*", help="Transcripts matching --ref (auto-transcribed via Whisper if omitted)")
    ap.add_argument("--manifest", type=Path, help="JSON list of {id, wav, text} entries (alternative to --ref/--text)")
    ap.add_argument("--out", type=Path, required=True, help="Output VoiceProfile JSON path")
    ap.add_argument("--name", type=str, default=None, help="Display name saved in VoiceProfile")
    ap.add_argument("--sex", choices=["male", "female"], default=None, help="Anchor anatomy (auto-detected if omitted)")
    ap.add_argument("--encoder", type=Path, default=None, help="Optional trained PhysicalVoiceEncoder checkpoint for warm-start")
    ap.add_argument("--chimera-bin", type=Path, default=Path(__file__).resolve().parents[2] / "target/release/chimera")
    ap.add_argument("--iters", type=int, default=28)
    ap.add_argument("--stage1-iters", type=int, default=16)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--utmos-floor", type=float, default=3.50)
    ap.add_argument("--jobs", type=int, default=min(48, _effective_cpus()))
    ap.add_argument("--no-copy-synth", action="store_true", help="Do not lock target F0 contour during fitting")
    ap.add_argument("--source-strength", type=float, default=0.40, help="Glottis/wall/posture blend strength (0.40=balanced/low-WER, 1.0=max-SV)")
    ap.add_argument("--fit-rate", action="store_true", help="Also write target speaking rate into profile (may raise WER on fast speakers)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items: list[tuple[str, Path, str]] = []
    if args.manifest:
        rows = json.loads(args.manifest.read_text())
        for i, r in enumerate(rows):
            items.append((r.get("id", f"u{i:02d}"), Path(r["wav"]), r["text"]))
    elif args.ref:
        texts = args.text if args.text and len(args.text) == len(args.ref) else auto_transcribe(args.ref)
        for i, (p, t) in enumerate(zip(args.ref, texts)):
            items.append((p.stem, p, t))
    else:
        ap.error("provide either --ref or --manifest")

    print(f"Loading ModernTTSLossEngine on CUDA ({len(items)} reference clip(s))...", flush=True)
    engine = ModernTTSLossEngine()
    targets = [engine.prepare_target(uid, wp, txt, sex_hint=args.sex) for uid, wp, txt in items]

    init_prof = None
    if args.encoder and args.encoder.exists():
        from predict_profile import predict_profile_from_targets

        init_prof = predict_profile_from_targets(args.encoder, targets, sex_override=args.sex)
        print(f"Warm-started from PhysicalVoiceEncoder ({args.encoder.name})", flush=True)

    best_prof, hist = clone_speaker(
        targets,
        args.chimera_bin,
        engine,
        sex=args.sex,
        name=args.name or args.out.stem,
        init_profile=init_prof,
        iters=args.iters,
        stage1_iters=args.stage1_iters,
        popsize=args.pop,
        utmos_floor=args.utmos_floor,
        copy_synth_fit=not args.no_copy_synth,
        source_strength=args.source_strength,
        fit_rate=args.fit_rate,
        num_jobs=args.jobs,
        seed=args.seed,
        verbose=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(best_prof, indent=2) + "\n")
    hist_path = args.out.with_suffix(".history.json")
    hist_path.write_text(json.dumps(hist, indent=2) + "\n")
    print(f"Saved cloned VoiceProfile -> {args.out} (history -> {hist_path})")


if __name__ == "__main__":
    main()
