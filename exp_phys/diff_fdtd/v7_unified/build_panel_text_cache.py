#!/usr/bin/env python3
"""Cache frozen word embeddings and Rust plan-clock spans for the two V7 dev panels."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from exp_phys.eval_harness import ChimeraDaemon, DEFAULT_PANEL
from exp_phys.diff_fdtd.build_base_phys_sidecar_v5 import BIN
from exp_phys.prosody_v6.dataset_prosody import fetch_frontends
from exp_phys.prosody_v6.text_encoder_v2 import FrozenTextEncoder, lexical_words
from .pack_d1_teacher_bundle import atomic_save
from .text_features import TEXT_DIM, _word_spans


def build_cache(daemon, encoder):
    paired = DEFAULT_PANEL.with_name("paired_modern_32.json")
    if not paired.exists():
        paired = DEFAULT_PANEL.parent / "diff_fdtd" / paired.name
    panels = {"dev16": json.loads(DEFAULT_PANEL.read_text())["dev16"],
              "paired_modern_32": json.loads(paired.read_text())["paired_modern_32"]}
    rows = [row for items in panels.values() for row in items]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(rows) or any(r["split"] != key for key, items in panels.items() for r in items):
        raise ValueError("duplicate ID or unexpected panel split")

    fronts = fetch_frontends(daemon, rows)
    plans = daemon.get_cached_plan_info(rows)
    embeddings = encoder.encode_batch([row["text"] for row in rows],
                                      [lexical_words(fronts[uid]) for uid in ids])
    features, timings = {}, {}
    for uid, words in zip(ids, embeddings, strict=True):
        # cached_plan_info supplies expanded phone boundaries in seconds.
        # The paired-span path preserves gaps and groups diphthong children.
        segments = plans[uid]["segments"]
        timeline = dict(segments=segments, aligned_phones=[(s["t0"], s["t1"]) for s in segments])
        spans = _word_spans(timeline, fronts[uid], ordinary=False)
        if words.shape != (len(spans), TEXT_DIM) or not words.any():
            raise ValueError(f"{uid}: empty or mismatched word embeddings")
        features[uid] = words.contiguous()
        # Match the D1 packer's half-open 200 Hz boundary convention.
        seconds = torch.tensor(spans, dtype=torch.float64)
        knot = (seconds * 200).round() * (1 / 200)
        times = seconds.float()
        crossed = (seconds <= knot) != (times.double() <= knot)
        direction = torch.where(seconds <= knot, -torch.inf, torch.inf)
        times[crossed] = torch.nextafter(times[crossed], direction[crossed])
        timings[uid] = times
    return dict(version="panel_text_v2", features=features, plan_word_timings=timings,
                panels={key: [r["id"] for r in items] for key, items in panels.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=BIN, help="V7 trace daemon with cached_plan_info")
    p.add_argument("--device", default="cpu")
    p.add_argument("--hf-home", type=Path, default=os.environ.get("HF_HOME"))
    args = p.parse_args(argv)
    encoder = FrozenTextEncoder(device=args.device, hf_home=args.hf_home)
    with closing(ChimeraDaemon(bin_path=args.bin.resolve(), no_cavity=True)) as daemon:
        cache = build_cache(daemon, encoder)
    atomic_save(cache, args.out)
    print(f"Saved {len(cache['features'])} panel clips to {args.out}")


if __name__ == "__main__":
    main()
