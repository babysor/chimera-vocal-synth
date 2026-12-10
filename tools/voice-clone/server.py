#!/usr/bin/env python3
"""Local GPU Pure-Physical Voice Clone Server for CHIMERA GUI (http://127.0.0.1:8767).

Inverts any uploaded or recorded reference voice clip (WAV/MP3/M4A/FLAC/OGG/WebM, 1–60s)
into a 100% pure-physical 87-slot CHIMERA VoiceProfile JSON — zero audio samples stored,
zero neural vocoders — using PhysicalVoiceEncoder + DifferentiableForwardSurrogate Ensemble
(Fast ~2s) with optional real-engine fast-adaptation refinement (Refine ~20s).

Endpoints:
  GET  /health -> {"ok": true, "ready": bool, "device": ..., "encoder": ..., "surrogate": ...}
  POST /clone  -> JSON {audioBase64, filename, mode, sex, name} or raw audio bytes
                  -> {"ok": true, "id", "label", "body", "f0Hz", "accent", "profile", "diag", ...}
  POST /reload -> hot-reload latest encoder/surrogate checkpoints (e.g. when v9-phys lands)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from param_space import all_specs, profile_to_u, u_to_profile
from predict_profile import predict_profile_from_targets, surrogate_optimize_profile
from tts_losses import ModernTTSLossEngine

DEFAULT_ENCODERS = [
    REPO / "out/hill/voice-clone-v9/encoder_v9.pt",
    REPO / "out/hill/voice-clone-v8/encoder_v8.pt",
]
DEFAULT_SURROGATES = [
    REPO / "out/hill/voice-clone-v9/surrogate_v9.pt",
    REPO / "out/hill/voice-clone-v8/surrogate_v8.pt",
]
CHIMERA_BIN = REPO / "target/release/chimera"
DEFAULT_CONFORMER = REPO / "public/data/prosody-en.chcf.gz"


def pick_existing(explicit: str, candidates: list[Path]) -> Path | None:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    for c in candidates:
        if c.exists():
            return c
    return None


def decode_to_48k_mono_wav(raw_bytes: bytes, filename: str, dst_wav: Path) -> float:
    """Decode arbitrary browser audio (WAV/MP3/M4A/FLAC/OGG/WebM) into 48 kHz mono float WAV."""
    suffix = Path(filename or "clip.wav").suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(raw_bytes)
        in_path = Path(tf.name)
    try:
        x: np.ndarray | None = None
        sr = 48000
        if suffix in (".wav", ".flac", ".ogg"):
            try:
                data, sr0 = sf.read(str(in_path), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                x, sr = data, int(sr0)
            except Exception:
                x = None
        if x is None or sr != 48000:
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_path),
                    "-ac", "1", "-ar", "48000", "-c:a", "pcm_f32le",
                    str(dst_wav),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0 or not dst_wav.exists():
                raise ValueError(f"Unsupported or unreadable audio ({proc.stderr.strip()[:200]})")
            x, sr = sf.read(str(dst_wav), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)

        # Trim leading/trailing near-silence and keep up to 18 s of active speech for fast GPU analysis
        if len(x) < int(0.35 * sr):
            raise ValueError("Audio clip is too short (< 0.35 s); please provide 2–15 s of speech.")
        frame = 480
        n_fr = len(x) // frame
        if n_fr > 4:
            rms = np.sqrt(np.mean(x[: n_fr * frame].reshape(n_fr, frame) ** 2, axis=1) + 1e-12)
            thr = float(np.percentile(rms, 95)) * 0.06
            active = np.where(rms >= thr)[0]
            if len(active) > 2:
                i0 = max(0, (int(active[0]) - 2) * frame)
                i1 = min(len(x), (int(active[-1]) + 3) * frame)
                if i1 - i0 >= int(0.35 * sr):
                    x = x[i0:i1]
        max_n = int(18.0 * sr)
        if len(x) > max_n:
            x = x[:max_n]
        pk = float(np.max(np.abs(x)) + 1e-9)
        if pk < 1e-4:
            raise ValueError("Audio clip appears silent; please check the recording or file.")
        if pk > 0.98:
            x = x * (0.95 / pk)
        sf.write(str(dst_wav), x.astype(np.float32), sr)
        return float(len(x) / sr)
    finally:
        try:
            in_path.unlink(missing_ok=True)
        except OSError:
            pass


def apply_v9_phys_guardrails(prof: dict[str, Any]) -> dict[str, Any]:
    """Preserve Wave 3.2b (75d1088) crisp GCI & natural bandwidths when cloning with v8 surrogate."""
    p = dict(prof)
    p.pop("rate", None)
    # Guard against GCI blunting & HF over-muffling
    if isinstance(p.get("zipperWedgeMs"), (int, float)):
        p["zipperWedgeMs"] = round(float(min(max(p["zipperWedgeMs"], 0.12), 0.28)), 5)
    if isinstance(p.get("returnFilletMs"), (int, float)):
        p["returnFilletMs"] = round(float(min(max(p["returnFilletMs"], 0.045), 0.13)), 5)
    if isinstance(p.get("oralMucosa"), (int, float)):
        p["oralMucosa"] = round(float(min(max(p["oralMucosa"], 0.0), 0.22)), 5)
    if isinstance(p.get("openAspLow"), (int, float)):
        p["openAspLow"] = round(float(min(max(p["openAspLow"], 0.0), 0.30)), 5)
    if isinstance(p.get("openAspiration"), (int, float)):
        p["openAspiration"] = round(float(min(max(p["openAspiration"], 0.0), 1.40)), 5)
    if isinstance(p.get("jitterFloor"), (int, float)):
        p["jitterFloor"] = round(float(min(max(p["jitterFloor"], 0.0), 0.0025)), 5)
    if isinstance(p.get("shimmerFloor"), (int, float)):
        p["shimmerFloor"] = round(float(min(max(p["shimmerFloor"], 0.0), 0.015)), 5)
    # Keep Wave 3.2b 3D finite-head baffle & concave opening in natural range
    if isinstance(p.get("lipBaffle"), (int, float)):
        p["lipBaffle"] = round(float(min(max(p["lipBaffle"], 0.52), 0.88)), 5)
    if isinstance(p.get("openSkew"), (int, float)):
        p["openSkew"] = round(float(min(max(p["openSkew"], 1.15), 1.62)), 5)
    if isinstance(p.get("vowelTbXx"), (int, float)):
        p["vowelTbXx"] = round(float(min(max(p["vowelTbXx"], 0.86), 1.18)), 5)
    if isinstance(p.get("vowelTbYy"), (int, float)):
        p["vowelTbYy"] = round(float(min(max(p["vowelTbYy"], 0.86), 1.18)), 5)
    return p


class VoiceCloneServerEngine:
    def __init__(self, enc_path: str = "", surr_path: str = ""):
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enc_path: Path | None = None
        self.surr_path: Path | None = None
        self.loss_engine: ModernTTSLossEngine | None = None
        self.ready = False
        self.load(enc_path, surr_path)

    def load(self, enc_path: str = "", surr_path: str = "") -> None:
        with self.lock:
            self.enc_path = pick_existing(enc_path, DEFAULT_ENCODERS)
            self.surr_path = pick_existing(surr_path, DEFAULT_SURROGATES)
            if self.loss_engine is None:
                print(f"[VoiceClone Server] Loading acoustic/speaker extractors on {self.device}...", flush=True)
                self.loss_engine = ModernTTSLossEngine()
            self.ready = self.enc_path is not None or self.surr_path is not None
            print(
                f"[VoiceClone Server] Ready={self.ready} device={self.device} "
                f"encoder={self.enc_path} surrogate={self.surr_path}",
                flush=True,
            )

    def _refine_with_engine(self, prof0: dict[str, Any], target: Any, sex: str, work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Lightweight 14-candidate real-engine refinement around the surrogate solution (~12–18 s)."""
        from clone_voice import render_batch

        if not CHIMERA_BIN.exists():
            return prof0, {"refined": False}
        probes = [
            "The birch canoe slid on the smooth planks.",
            "Glue the sheet to the dark blue background.",
        ]
        u0 = profile_to_u(prof0, sex)
        specs = all_specs(sex)
        d = len(specs)
        # Focus micro-refinement on high-impact tract/source dimensions (keeps 14 evals crisp & fast)
        focus_keys = {
            "pharynxScale", "oralScale", "epilarynx", "larynxOffset", "fossaScale", "fossaAreaScale",
            "pharynxAreaScale", "oralAreaScale", "lipAreaScale", "oralAreaTaper",
            "tractCos1", "tractCos2", "tractCos3", "tractCos4", "tractCos5", "tractCos6",
            "oqDelta", "tension", "skew2", "openSkew", "lipBaffle", "pharynxWallR", "oralWallR", "wallMassScale",
        }
        mask = np.array([1.0 if s.key in focus_keys else 0.0 for s in specs], dtype=np.float64)
        rng = np.random.default_rng(1337)
        cands_u = [u0.copy()]
        for _ in range(11):
            step = rng.normal(0.0, 0.085, size=d) * mask
            cands_u.append(np.clip(u0 + step, 0.01, 0.99))

        jobs = []
        cand_profs = []
        for ci, u in enumerate(cands_u):
            p = apply_v9_phys_guardrails(u_to_profile(u, sex, include_f0=True, accent=0.22, name=prof0.get("name", "custom")))
            p["f0Hz"] = prof0["f0Hz"]
            cand_profs.append(p)
            for pi, txt in enumerate(probes):
                jobs.append({"stem": f"c{ci:02d}_p{pi}", "text": txt, "body": sex, "profile": p})

        conformer = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
        render_batch(CHIMERA_BIN, jobs, work_dir, num_jobs=min(12, os.cpu_count() or 8), conformer_path=conformer)

        assert self.loss_engine is not None
        best_i = 0
        best_score = -1e9
        best_sv = 0.0
        best_ec2 = 0.0
        for ci in range(len(cand_profs)):
            wavs = [work_dir / f"c{ci:02d}_p{pi}.wav" for pi in range(len(probes))]
            sv_list, ec2_list = [], []
            for wp in wavs:
                if not wp.exists():
                    continue
                res = self.loss_engine.score_candidate(wp, target)
                sv_list.append(float(res.get("sv_cos", 0.0)))
                ec2_list.append(float(res.get("ec2_cos", 0.0)))
            if not sv_list:
                continue
            sv_m = float(np.mean(sv_list))
            ec2_m = float(np.mean(ec2_list))
            # Mild prior toward surrogate solution + strong EC2/SV similarity
            prior_pen = 0.25 * float(np.mean((cands_u[ci] - u0) ** 2))
            sc = 1.6 * ec2_m + 1.0 * sv_m - prior_pen
            if sc > best_score:
                best_score = sc
                best_i = ci
                best_sv = sv_m
                best_ec2 = ec2_m
        return cand_profs[best_i], {
            "refined": True,
            "best_cand": best_i,
            "meas_sv_cos": round(best_sv, 4),
            "meas_ec2_cos": round(best_ec2, 4),
        }

    def clone(
        self,
        raw_bytes: bytes,
        filename: str = "voice.wav",
        mode: str = "fast",
        sex: str = "auto",
        name: str = "",
    ) -> dict[str, Any]:
        if not self.ready or self.loss_engine is None:
            raise RuntimeError("Voice clone checkpoints not loaded")
        t0 = time.time()
        clean_stem = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff ]+", "", (name or Path(filename).stem)).strip()[:28] or "Custom"
        sex_hint = sex if sex in ("male", "female") else None

        with tempfile.TemporaryDirectory(prefix="chimera_gui_clone_") as td:
            td_p = Path(td)
            wav_p = td_p / "ref_48k.wav"
            dur_sec = decode_to_48k_mono_wav(raw_bytes, filename, wav_p)

            with self.lock:
                target = self.loss_engine.prepare_target(clean_stem, wav_p, "", sex_hint=sex_hint)
                # Auto-detect sex from Praat acoustic analysis when not explicitly specified
                praat = getattr(target, "praat", None) or {}
                f0_med = float(praat.get("f0_med", praat.get("f0_median", 0.0)) or 0.0)
                if sex_hint:
                    det_sex = sex_hint
                elif praat.get("sex") in ("male", "female"):
                    det_sex = str(praat["sex"])
                elif f0_med > 0:
                    det_sex = "male" if f0_med < 155.0 else "female"
                else:
                    det_sex = "female"

                diag: dict[str, Any] = {}
                if self.surr_path is not None and self.surr_path.exists():
                    prof, diag = surrogate_optimize_profile(
                        self.surr_path,
                        [target],
                        enc_ckpt_path=self.enc_path,
                        sex_override=det_sex,
                        name=clean_stem,
                        steps=220,
                        n_restarts=10,
                    )
                elif self.enc_path is not None and self.enc_path.exists():
                    prof = predict_profile_from_targets(
                        self.enc_path, [target], sex_override=det_sex, name=clean_stem
                    )
                else:
                    raise RuntimeError("No encoder or surrogate checkpoint available")

                prof = apply_v9_phys_guardrails(prof)
                if mode == "refine":
                    prof, rdiag = self._refine_with_engine(prof, target, det_sex, td_p / "ref")
                    diag.update(rdiag)

        f0_out = float(prof.get("f0Hz", f0_med if f0_med > 50 else (118.0 if det_sex == "male" else 195.0)))
        accent_out = float(prof.get("accent", 0.22))
        elapsed = round(time.time() - t0, 2)
        slug = re.sub(r"[^a-z0-9]+", "_", clean_stem.lower()).strip("_") or "voice"
        cid = f"custom_{slug}_{int(time.time()) % 100000}"
        label = f"{clean_stem} · {det_sex[0].upper()} ~{round(f0_out)} Hz"
        return {
            "ok": True,
            "id": cid,
            "label": label,
            "body": det_sex,
            "f0Hz": round(f0_out, 2),
            "accent": round(accent_out, 3),
            "durationSec": round(dur_sec, 2),
            "elapsedSec": elapsed,
            "mode": mode,
            "diag": diag,
            "profile": prof,
        }


def make_handler(engine: VoiceCloneServerEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, obj: dict[str, Any]):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.rstrip("/") in ("", "/health"):
                self._send(200, {
                    "ok": True,
                    "ready": engine.ready,
                    "device": engine.device,
                    "encoder": engine.enc_path.name if engine.enc_path else None,
                    "surrogate": engine.surr_path.name if engine.surr_path else None,
                    "hasRefine": CHIMERA_BIN.exists(),
                })
            else:
                self._send(404, {"error": f"not found: {parsed.path}"})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 40 * 1024 * 1024:
                    self._send(413, {"ok": False, "error": "Audio payload too large (>40 MB)"})
                    return
                raw = self.rfile.read(n) if n > 0 else b""
                if path == "/reload":
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    engine.load(req.get("encoder", ""), req.get("surrogate", ""))
                    self._send(200, {"ok": True, "ready": engine.ready})
                    return
                if path != "/clone":
                    self._send(404, {"ok": False, "error": f"unknown endpoint: {path}"})
                    return

                ctype = (self.headers.get("Content-Type") or "").lower()
                qs = urllib.parse.parse_qs(parsed.query)
                if "application/json" in ctype:
                    req = json.loads(raw.decode("utf-8"))
                    b64 = req.get("audioBase64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    audio_bytes = base64.b64decode(b64)
                    filename = str(req.get("filename", "voice.wav"))
                    mode = str(req.get("mode", "fast"))
                    sex = str(req.get("sex", "auto"))
                    name = str(req.get("name", ""))
                else:
                    audio_bytes = raw
                    filename = qs.get("filename", ["voice.wav"])[0]
                    mode = qs.get("mode", ["fast"])[0]
                    sex = qs.get("sex", ["auto"])[0]
                    name = qs.get("name", [""])[0]

                if not audio_bytes:
                    self._send(400, {"ok": False, "error": "Empty audio payload"})
                    return
                res = engine.clone(audio_bytes, filename=filename, mode=mode, sex=sex, name=name)
                self._send(200, res)
            except ValueError as e:
                self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send(500, {"ok": False, "error": str(e)})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="CHIMERA Local GPU Pure-Physical Voice Clone Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--encoder", default="")
    ap.add_argument("--surrogate", default="")
    args = ap.parse_args()
    eng = VoiceCloneServerEngine(args.encoder, args.surrogate)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng))
    print(f"[VoiceClone Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
