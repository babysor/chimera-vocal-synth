#!/usr/bin/env python3
"""Select balanced, speaker-disjoint 48 kHz VCTK-0.92 recordings for cache_v3."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

if __package__:
    from .physical_speaker_encoder import recording_keys, text_key
    from .train_diff_brain import FS, ROOT, blocked_texts, torch
else:
    from physical_speaker_encoder import recording_keys, text_key
    from train_diff_brain import FS, ROOT, blocked_texts, torch


SEXES = ("male", "female")
PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                            "‐": "-", "‑": "-", "–": "-", "—": "-", "…": "..."})
WORD = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)*")


def words(text):
    """Use the same apostrophe and word boundaries for filtering and CTC."""
    return WORD.findall(text.translate(PUNCTUATION).lower())


def speaker_info(root):
    result = {}
    for line in (root / "speaker-info.txt").read_text(encoding="utf-8-sig").splitlines():
        cols = line.split()
        if not cols or cols[0].upper() == "ID" or cols[0].startswith("#"):
            continue
        if len(cols) < 3 or cols[2].upper() not in ("M", "F"):
            raise ValueError(f"invalid speaker-info line {line!r}")
        speaker = cols[0]
        # Older lists use 225 for p225. Keep non-p IDs such as s5 intact.
        if speaker.isdecimal() and not (root / "txt" / speaker).is_dir():
            speaker = "p" + speaker
        if speaker in result:
            raise ValueError(f"repeated speaker {speaker}")
        result[speaker] = {"M": "male", "F": "female"}[cols[2].upper()]
    return result


def _scan(item, args, panels):
    speaker, body, txt = item
    try:
        text = txt.read_text(encoding="utf-8-sig").strip()
    except (UnicodeError, OSError):
        return "unreadable_text"
    if not text:
        return "empty_text"
    if text_key(text) in panels:
        return "blocked_panel"
    clean = text.translate(PUNCTUATION)
    if any(c.isdigit() for c in clean):
        return "digits"
    if not re.fullmatch(r"""[a-zA-Z\s.,'":;!?()\-]+""", clean):
        return "non_ascii_or_symbol"
    if len(words(text)) < args.min_words:
        return "short_text"

    uid = txt.stem
    parent = args.vctk_dir / "wav48_silence_trimmed" / speaker
    for suffix in ("_mic1.flac", "_mic1.wav", ".wav"):
        path = parent / (uid + suffix)
        if path.is_file():
            break
    else:
        return "missing_audio"
    try:
        with sf.SoundFile(str(path)) as stream:
            if stream.samplerate != FS:
                return "sample_rate"
            if stream.channels != 1:
                return "channels"
            if not args.min_dur <= stream.frames / FS <= args.max_dur:
                return "duration"
            x = stream.read(dtype="float32")
            if not len(x) or len(x) != stream.frames:
                return "incomplete_audio"
    except (OSError, RuntimeError):
        return "unreadable_audio"
    if not np.isfinite(x).all():
        return "non_finite"
    if np.abs(x).max() > args.max_peak:
        return "peak"
    if math.sqrt(np.mean(x * x, dtype=np.float64)) < args.min_rms:
        return "rms"
    return dict(id=uid, speaker=speaker, gender=body, text=text, path=str(path), sr=FS)


def _holdout(groups, genders, args, rng):
    if args.prev_meta:
        if torch is None:
            raise RuntimeError("--prev-meta requires PyTorch")
        previous = torch.load(args.prev_meta, map_location="cpu", weights_only=True)
        held = {str(row["speaker"]) for row in previous.get("index", {}).get("val", [])}
        if held:
            missing = held.difference(groups)
            if missing:
                raise ValueError(f"previous validation speakers without clean audio: {sorted(missing)}")
            return held
    # Pick five of each sex, leaving training speakers in smaller corpora.
    held = set()
    for sex in SEXES:
        pool = sorted(s for s in groups if genders[s] == sex)
        rng.shuffle(pool)
        held.update(pool[:min(5, len(pool) - 1, args.target_val // 2)])
    if not held and len(groups) > 1:
        held.add(rng.choice(sorted(groups)))
    return held


def _select(groups, speakers, genders, target, rng, used, rejected, forbidden):
    """Alternate sexes and take one clip per speaker per round within each sex."""
    def rounds(sex):
        active = sorted(s for s in speakers if genders[s] == sex)
        while active:
            rng.shuffle(active)
            for speaker in active:
                pool = groups[speaker]
                while pool:
                    row = pool.pop()
                    if text_key(row["text"]) in forbidden:
                        rejected["validation_text"] += 1
                        continue
                    keys = recording_keys(row)
                    if keys & used:
                        rejected["sibling_recording"] += 1
                        continue
                    used.update(keys)
                    yield row
                    break
            active = [s for s in active if groups[s]]

    pools = [rounds(sex) for sex in SEXES]
    selected = []
    while len(selected) < target:
        before = len(selected)
        for pool in pools:
            row = next(pool, None)
            if row is not None:
                selected.append(row)
                if len(selected) == target:
                    break
        if len(selected) == before:
            break
    return selected


def prepare(args):
    if not args.dry_run and args.out.exists():
        raise FileExistsError(args.out)
    started = time.monotonic()
    args.vctk_dir = args.vctk_dir.resolve()
    panels = blocked_texts()
    genders = speaker_info(args.vctk_dir)
    jobs = [(s, body, path) for s, body in sorted(genders.items())
            for path in sorted((args.vctk_dir / "txt" / s).glob("*.txt"))]
    if not jobs:
        raise ValueError(f"no VCTK transcripts matched speaker-info in {args.vctk_dir}")
    groups, seen, rejected = defaultdict(list), defaultdict(set), Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        # Bound queued scans and consume in sorted order, independent of I/O timing.
        for start in range(0, len(jobs), 2048):
            batch = jobs[start:start + 2048]
            for result in pool.map(lambda item: _scan(item, args, panels), batch):
                if isinstance(result, str):
                    rejected[result] += 1
                    continue
                spk, key = result["speaker"], text_key(result["text"])
                if key in seen[spk]:
                    rejected["duplicate_text"] += 1
                    continue
                seen[spk].add(key)
                groups[spk].append(result)
            n = start + len(batch)
            rate = n / max(time.monotonic() - started, 1e-9)
            print(f"scanned {n}/{len(jobs)}  {rate:.1f} clips/s  ETA {(len(jobs)-n)/rate:.1f}s",
                  flush=True)

    rng = random.Random(args.seed)
    held = _holdout(groups, genders, args, rng)
    for pool in groups.values():
        rng.shuffle(pool)
    used = set()
    val = _select(groups, held, genders, args.target_val, rng, used, rejected, set())
    train = _select(groups, groups.keys() - held, genders, args.target_train, rng, used,
                    rejected, {text_key(r["text"]) for r in val})
    manifest = dict(train=train, val=val)
    summary = dict(scanned=len(jobs), blocked_panel_texts=len(panels),
                   blocked_clips=rejected["blocked_panel"], rejected=dict(rejected),
                   dry_run=args.dry_run)
    for split, rows in manifest.items():
        counts = Counter(r["speaker"] for r in rows)
        summary[split] = dict(clips=len(rows), speakers=len(counts),
                              clips_by_sex=dict(Counter(r["gender"] for r in rows)),
                              speakers_by_sex=dict(Counter(genders[s] for s in counts)),
                              max_per_speaker=max(counts.values(), default=0),
                              shortfall=getattr(args, "target_" + split) - len(rows))
    print(json.dumps(summary, sort_keys=True), flush=True)
    if not train or not val:
        raise ValueError("need usable speakers in both splits")
    if held != {row["speaker"] for row in val}:
        raise ValueError("cannot cover the requested validation speakers with this target")
    if not args.dry_run:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vctk-dir", type=Path, default=ROOT / "data_vctk092/corpus")
    p.add_argument("--prev-meta", type=Path)
    p.add_argument("--target-train", type=int, default=10000)
    p.add_argument("--target-val", type=int, default=600)
    p.add_argument("--min-dur", type=float, default=1.5)
    p.add_argument("--max-dur", type=float, default=6.5)
    p.add_argument("--min-rms", type=float, default=.005)
    p.add_argument("--max-peak", type=float, default=.995)
    p.add_argument("--min-words", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=min(32, len(os.sched_getaffinity(0))))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if (min(args.target_train, args.target_val, args.min_words, args.workers) < 1
            or not 0 <= args.min_dur <= args.max_dur or not 0 <= args.min_rms <= args.max_peak):
        p.error("invalid targets, worker count or filter bounds")
    prepare(args)


if __name__ == "__main__":
    main()
