#!/usr/bin/env python3
"""Score a panel of <id>.wav files with the Route A metrics and optional quality judges."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import step0_parity_gate as step0
from eval_harness import Scorer
from p2_motor_model import compute_true_voiced_flutter_stats

CORE = ("utmosv2", "wer", "flutter", "bands")
JUDGES = {
    "scoreq": ("scoreq", "Scoreq(data_domain='synthetic', mode='nr')"),
    "nisqa": ("torchmetrics", "NISQA v2 multidimensional (nisqa.tar)"),
    "audiobox": ("audiobox-aesthetics", "facebook/audiobox-aesthetics PQ"),
}
DEFAULT_METRICS = ",".join((*CORE, *JUDGES))
NISQA_KEYS = ("nisqa", "nisqa_noisiness", "nisqa_discontinuity", "nisqa_coloration", "nisqa_loudness")


def _provenance(package, model):
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        version = None
    return dict(package=package, version=version, model=model)


def _optional_scores(name, paths, waves):
    if name == "scoreq":
        from scoreq import Scoreq
        judge = Scoreq(data_domain="synthetic", mode="nr")
        return [dict(scoreq=float(judge.predict(test_path=str(path), ref_path=None))) for path in paths]
    if name == "nisqa":
        from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment
        values = []
        for audio, sr in waves:
            scores = non_intrusive_speech_quality_assessment(torch.from_numpy(audio), fs=sr)
            values.append(dict(zip(NISQA_KEYS, scores.reshape(-1).tolist(), strict=True)))
        return values
    if name == "audiobox":
        from audiobox_aesthetics.infer import initialize_predictor
        rows = initialize_predictor().forward([{"path": str(path)} for path in paths])
        return [dict(audiobox_pq=float(row["PQ"])) for row in rows]
    raise ValueError(f"unknown judge {name}")


def _aggregate(clips):
    result = dict(n=len(clips))
    if not clips:
        return result
    for key in ("utmosv2", "scoreq", *NISQA_KEYS, "audiobox_pq"):
        if key in clips[0]:
            result[key] = float(np.mean([c[key] for c in clips]))
    if "wer" in clips[0]:
        errors = sum(c["errors"] for c in clips)
        words = sum(c["ref_words"] for c in clips)
        result.update(errors=errors, ref_words=words, wer=errors / max(1, words))
    if "true_flutter" in clips[0]:
        valid = [c["true_flutter"] for c in clips if c["true_flutter"] is not None]
        result.update(true_flutter=float(np.mean(valid)) if valid else None, n_flutter=len(valid))
    if "band" in clips[0]:
        for key in ("rms", "crest", "E_lt300", "E_300_1k", "E_1_4k", "E_4_12k"):
            result[key] = float(np.mean([c["band"][key] for c in clips]))
        result["peak_max"] = max(c["band"]["peak"] for c in clips)
        result["n_over_1"] = sum(c["band"]["n_over_1"] for c in clips)
    return result


@torch.inference_mode()
def evaluate(wav_dir, items, metrics):
    clips = [{k: it[k] for k in ("id", "body", "cat", "text")} for it in items]
    if not clips or len({c["id"] for c in clips}) != len(clips):
        raise ValueError("panel requires distinct clip IDs")
    paths = [wav_dir / f"{c['id']}.wav" for c in clips]
    for clip, path in zip(clips, paths):
        if path.name != f"{clip['id']}.wav" or clip["body"] not in ("male", "female"):
            raise ValueError(f"invalid panel item {clip['id']!r}")
        if not path.is_file():
            raise FileNotFoundError(path)
    scorers = {}
    if "utmosv2" in metrics or "wer" in metrics:
        scorer = Scorer(need_whisper="wer" in metrics, num_workers=0)
        if "utmosv2" in metrics:
            scorers["utmosv2"] = dict(_provenance("utmosv2", "pretrained, deterministic center crop"),
                                       device=str(scorer.device))
            mos = scorer.score_utmos_dir(wav_dir, items)
            for c in clips:
                c["utmosv2"] = float(mos[c["id"]])
        if "wer" in metrics:
            scorers["wer"] = dict(_provenance("faster-whisper", "small.en, beam=1, no VAD"),
                                  device=str(scorer.whisper_device))
            for c, path in zip(clips, paths):
                wh = scorer.score_whisper(path, c["text"])
                c.update(wer=float(wh["wer"]), hyp=wh["hyp"], errors=int(wh["errs"]),
                         ref_words=int(wh["n_words"]))
        del scorer
    waves = []
    if "flutter" in metrics or "bands" in metrics or "nisqa" in metrics:
        if "flutter" in metrics:
            scorers["flutter"] = dict(method="p2_motor_model.compute_true_voiced_flutter_stats")
        if "bands" in metrics:
            scorers["bands"] = dict(method="step0_parity_gate._band_stats")
        for c, path in zip(clips, paths):
            # Match the flutter wrapper's float64 read and the parity gate's float32 PCM.
            audio, sr = sf.read(path, dtype="float64" if "flutter" in metrics else "float32")
            if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                raise ValueError(f"{path}: expected nonempty finite mono PCM")
            c["sample_rate"] = sr
            if "flutter" in metrics:
                value = float(compute_true_voiced_flutter_stats(audio, sr)["ratio"])
                c["true_flutter"] = value if math.isfinite(value) else None
            audio = audio.astype(np.float32, copy=False)
            if "bands" in metrics:
                c["band"] = step0._band_stats(audio, sr)
            if "nisqa" in metrics:
                waves.append((audio, sr))
    for name, info in JUDGES.items():
        if name not in metrics:
            continue
        scorers[name] = _provenance(*info)
        try:
            rows = _optional_scores(name, paths, waves)
            if len(rows) != len(clips) or not all(math.isfinite(v) for r in rows for v in r.values()):
                raise ValueError("incomplete or nonfinite scores")
        except Exception as exc:
            # Never report a partial panel mean or make another judge depend on this one.
            scorers[name]["unavailable"] = f"{type(exc).__name__}: {exc}"
            continue
        for c, row in zip(clips, rows):
            c.update(row)
    return dict(overall=_aggregate(clips),
                male=_aggregate([c for c in clips if c["body"] == "male"]),
                female=_aggregate([c for c in clips if c["body"] == "female"]),
                categories={cat: _aggregate([c for c in clips if c["cat"] == cat])
                            for cat in sorted({c["cat"] for c in clips})},
                clips=clips, scorers=scorers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav-dir", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--panel-key", default="dev16")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--metrics", default=DEFAULT_METRICS)
    args = p.parse_args(argv)
    metrics = [name.strip() for name in args.metrics.split(",")]
    if set(metrics).difference(CORE, JUDGES):
        p.error(f"--metrics must be a comma-separated subset of {DEFAULT_METRICS}")
    if args.out.exists():
        raise FileExistsError(args.out)
    items = json.loads(args.panel.read_text())[args.panel_key]
    result = evaluate(args.wav_dir, items, metrics)
    result.update(panel=str(args.panel), panel_key=args.panel_key, wav_dir=str(args.wav_dir), metrics=metrics)
    data = json.dumps(result, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(data + "\n")


if __name__ == "__main__":
    main()
