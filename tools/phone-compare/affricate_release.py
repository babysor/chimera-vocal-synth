"""Compare affricate spectra in matched human and synthetic readings, using MFA JSON tiers."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


RATE = 16000
FREQUENCIES = np.fft.rfftfreq(512, 1 / RATE)
PHONES = {"JH", "CH", "SH", "S", "Z"}


def band_ratio(power, frames):
    """High/mid power ratio in dB. An unresolved window has no measurement."""
    if not frames.any():
        return None
    spectrum = power[frames].mean(axis=0)
    mid = spectrum[(FREQUENCIES >= 1000) & (FREQUENCIES < 3000)].sum()
    high = spectrum[(FREQUENCIES >= 3000) & (FREQUENCIES < 7500)].sum()
    if min(mid, high) <= 0:
        return None
    return 10 * np.log10(high / mid)


def measure(samples, affricate):
    if len(samples) < 384:
        return {}
    frames = np.lib.stride_tricks.sliding_window_view(samples, 240)[::48]
    time = (120 + np.arange(len(frames)) * 48) / RATE
    duration = len(samples) / RATE
    fraction = time / duration
    power = np.abs(np.fft.rfft(frames * np.hanning(240), 512)) ** 2
    if not affricate:
        return {"middle": band_ratio(power, (fraction >= 0.30) & (fraction <= 0.70))}

    result = {"late": band_ratio(power, (fraction >= 0.65) & (fraction <= 0.90))}
    early = fraction <= 0.25
    if not early.any():
        return result
    friction = power[:, (FREQUENCIES >= 1500) & (FREQUENCIES < 7500)].sum(axis=1)
    level = 10 * np.log10(friction + 1e-15)
    threshold = max(np.median(level[early]) + 6, level.max() - 12)
    above = level >= threshold
    crossings = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
    if not len(crossings):
        return result
    first = crossings[0]
    start = time[first]
    before = (time >= start - 0.030) & (time < start)
    release = (time >= start) & (time <= min(duration - 0.006, start + 0.045))
    if not 0.12 < fraction[first] < 0.80 or release.sum() < 4 or not before.any():
        return result
    rise = (friction[release].mean() + 1e-15) / (friction[before].mean() + 1e-15)
    if 10 * np.log10(rise) >= 6:
        result["release"] = band_ratio(power, release)
    return result


def read_utterance(wav, alignment):
    samples, rate = sf.read(wav, always_2d=True)
    samples = samples.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)

    tiers = json.loads(alignment.read_text())["tiers"]
    words = [(a, b, word) for a, b, word in tiers["words"]["entries"] if word]
    counts = Counter()
    phones = {}
    word_index = 0
    for position, (a, b, phone) in enumerate(tiers["phones"]["entries"]):
        if phone not in PHONES:
            continue
        midpoint = (a + b) / 2
        while word_index < len(words) and words[word_index][1] <= midpoint:
            word_index += 1
        if word_index == len(words) or midpoint < words[word_index][0]:
            continue
        key = (word_index, phone, counts[word_index, phone])
        counts[word_index, phone] += 1
        segment = samples[max(0, round(a * RATE)):round(b * RATE)]
        phones[key] = (position, measure(segment, phone in {"JH", "CH"}))
    return [word for _, _, word in words], phones


def compare(manifest_row, directory):
    def read(side):
        return read_utterance(directory / manifest_row[side + "_wav"],
                              directory / manifest_row[side + "_alignment"])

    words, human = read("human")
    synth_words, synth = read("synth")
    if words != synth_words:
        raise ValueError(f"{manifest_row['stem']}: human and synth word tiers disagree")

    shared = sorted(human.keys() & synth.keys())
    for target in shared:
        word_index, phone, occurrence = target
        if phone in {"S", "Z"}:
            continue
        for reference in ("S", "Z"):
            controls = [key for key in shared if key[1] == reference]
            # Pick the same occurrence on both sides before looking at the spectrum.
            control = min(controls, key=lambda k: (abs(human[k][0] - human[target][0]),
                                                   human[k][0]), default=None)
            for window in (("release", "late") if phone in {"CH", "JH"} else ("middle",)):
                row = {k: manifest_row[k] for k in ("panel", "body", "reader", "stem")}
                row.update(phone=phone, word=words[word_index], word_index=word_index,
                           occurrence=occurrence, window=window, control=reference)
                if control is not None:
                    row.update(control_word_index=control[0], control_occurrence=control[2])
                for side, values in (("human", human), ("synth", synth)):
                    row[side + "_target_db"] = values[target][1].get(window)
                    if control is not None:
                        row[side + "_control_db"] = values[control][1].get("middle")
                if all(row.get(field) is not None for field in
                       ("human_target_db", "human_control_db", "synth_target_db", "synth_control_db")):
                    human_contrast = row["human_target_db"] - row["human_control_db"]
                    synth_contrast = row["synth_target_db"] - row["synth_control_db"]
                    row["relative_gap_db"] = synth_contrast - human_contrast
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="paired TSV, see README.md")
    args = parser.parse_args()
    fields = ("panel body reader stem phone word word_index occurrence window control "
              "control_word_index control_occurrence human_target_db synth_target_db "
              "human_control_db synth_control_db relative_gap_db").split()
    out = csv.DictWriter(sys.stdout, fields, delimiter="\t", lineterminator="\n")
    out.writeheader()
    with args.manifest.open() as source:
        for row in csv.DictReader(source, delimiter="\t"):
            out.writerows(compare(row, args.manifest.parent))


if __name__ == "__main__":
    main()
