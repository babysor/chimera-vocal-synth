"""Speech intelligibility of the engine, scored by Whisper: render each sentence with
`chimera render text` in the male and female voices, transcribe it with faster-whisper
and count word errors.

usage: speech_wer.py <outdir> [--against earlier/wer.json] [--model NAME] [--beam N] [--device cpu|cuda|auto]

Defaults to `small.en`, beam 1 on CPU (legacy baseline). For faster and sharper English
evaluation on a GPU box, pass `--model medium.en --beam 5 --device auto` (uses CUDA float16
when available, else CPU int8). Writes <outdir>/wer.json and the renders. With --against it
compares the training sentences' word error rate: BETTER if it fell by at least MARGIN points,
WORSE if it rose by more than SLACK, and NO CLEAR CHANGE between. The held-out sentences are
reported but never decide.

Set up once with tools/asr/setup.sh (a Python env and the model in ~/.cache/chimera-asr).
The sentences are in sentences.tsv (kind, text, set): Harvard sentences (IEEE 1969) and
semantically unpredictable ones, which Whisper can't guess from context. "train" sentences are
the ones a tuning loop may listen to; "held" ones (Harvard list 2, and unpredictable sentences
dense in sh, ch and j) only check that gains carry over.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.expanduser("~/.cache/chimera-asr/models")
BODIES = ("male", "female")
# word error rate (points) a change may add before it counts as a speech regression
SLACK = 3.0
# fall in word error rate (points) that counts as an improvement: about 4 of the ~290 training words
MARGIN = 1.5


def words(text):
    text = re.sub(r"[^a-z' ]+", " ", text.lower().replace("’", "'"))
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)]


def load16k(path):
    """Mono float32 at 16 kHz from a 16-bit PCM WAV (band-limited FFT resampling)."""
    with wave.open(path) as w:
        ch, rate = w.getnchannels(), w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    n = int(round(len(x) * 16000 / rate))
    return (np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Score CHIMERA speech with faster-whisper.")
    ap.add_argument("out", help="Output directory for renders and wer.json")
    ap.add_argument("--against", help="Earlier wer.json to compare against")
    ap.add_argument("--model", default="small.en", help="Whisper model name (default: small.en)")
    ap.add_argument("--beam", type=int, default=None, help="Beam size (default: 1 for small.en, 5 otherwise)")
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None,
                    help="Inference device (default: cpu for small.en, auto otherwise)")
    args = ap.parse_args()

    beam = args.beam if args.beam is not None else (1 if args.model == "small.en" else 5)
    dev_req = args.device if args.device is not None else ("cpu" if args.model == "small.en" else "auto")
    device = ("cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu") if dev_req == "auto" else dev_req
    compute = "float16" if device == "cuda" else "int8"

    out = args.out
    os.makedirs(out, exist_ok=True)
    sentences = [(line.rstrip("\n").split("\t") + ["train"])[:3] for line in open(os.path.join(HERE, "sentences.tsv"))]
    chimera = os.path.join(REPO, "target/release/chimera")
    jobs = [(kind, text, body, os.path.join(out, f"{kind}-{body}-{i + 1:02d}"), part)
            for i, (kind, text, part) in enumerate(sentences) for body in BODIES]

    def render(job):
        _, text, body, stem, _ = job
        subprocess.run([chimera, "render", "text", stem, text, body], check=True, capture_output=True)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(render, jobs))

    kwargs = {"device": device, "compute_type": compute, "download_root": CACHE}
    if device == "cpu":
        kwargs["cpu_threads"] = os.cpu_count()
    model = WhisperModel(args.model, **kwargs)
    rows, totals = [], {}
    for kind, text, body, stem, part in jobs:
        segs, _ = model.transcribe(load16k(stem + ".wav"), language="en", beam_size=beam, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
        heard = " ".join(s.text.strip() for s in segs)
        ref = words(text)
        e = edits(ref, words(heard))
        rows.append({"kind": kind, "body": body, "set": part, "text": text, "heard": heard, "errors": e, "words": len(ref)})
        # "all" is the training sentences (as before held-out ones existed); "held" the others
        keys = (f"{kind}-{body}", "all") if part == "train" else (f"held-{kind}-{body}", "held")
        for key in keys:
            t = totals.setdefault(key, [0, 0])
            t[0] += e
            t[1] += len(ref)
    wer = {k: round(100.0 * e / n, 2) for k, (e, n) in totals.items()}
    report = {"model": args.model, "beam_size": beam, "device": device, "wer": wer, "sentences": rows}
    with open(os.path.join(out, "wer.json"), "w") as f:
        json.dump(report, f, indent=1)
    # only the training sentences' transcripts: a tuning loop must not read the held-out ones
    for r in rows:
        if r["errors"] and r["set"] == "train":
            print(f"  {r['set']:5s} {r['kind']:8s} {r['body']:6s} {r['errors']}/{r['words']}  {r['text']}  →  {r['heard']}")
    print(f"model: {args.model} (beam={beam}, device={device})")
    print("word error rate (%): " + ", ".join(f"{k} {v}" for k, v in sorted(wer.items())))
    if args.against:
        prev = json.load(open(args.against))
        pm, pb = prev.get("model", "small.en"), prev.get("beam_size", 1)
        if pm != args.model or pb != beam:
            print(f"WARNING: comparing {args.model} (beam={beam}) against {pm} (beam={pb})!", file=sys.stderr)
        before = prev["wer"]
        old, new = before["all"], wer["all"]
        verdict = "WORSE" if new > old + SLACK else "BETTER" if new <= old - MARGIN else "NO CLEAR CHANGE"
        held = f"; held-out {before['held']} → {wer['held']} %, not used to decide" if "held" in before else ""
        print(f"speech verdict against {args.against}: {verdict} (training word error rate {old} → {new} %, "
              f"better from -{MARGIN}, worse past +{SLACK}{held})")


main()
