"""Stage 5 query labels and text-only ProsodyBrain v2 conditioning."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import re

import torch
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from . import dataset_prosody as base
    from .text_encoder_v2 import TEXT_DIM, TextCache, align_to_phones, lexical_words
else:
    import dataset_prosody as base
    from text_encoder_v2 import TEXT_DIM, TextCache, align_to_phones, lexical_words

STYLE_VOCAB = ("neutral", "default", "happy", "sad", "angry", "confused", "enunciated",
               "emphasis", "laughing", "whisper", "essentials", "audiobook_clean",
               "studio_read", "other")
STYLE_IDS = {name: i for i, name in enumerate(STYLE_VOCAB)}
NULL_STYLE = len(STYLE_VOCAB)
MIN_VOICED = 3


def corpus_name(row):
    name = str(row.get("dataset", "")).lower()
    root = Path(row.get("root", "")).name
    if name == "expresso" or re.match(r"^ex\d+_", row["id"], re.I):
        return "expresso"
    if "libritts" in name or "cache_v5_clean" in (name, root):
        return "libritts_r_clean"
    if "hifitts" in re.sub("[^a-z]", "", name) or root == "cache_a2_hifitts":
        return "cache_a2_hifitts"
    if "vctk" in name or "cache_v3" in (name, root):
        return "cache_v3"
    raise ValueError(f"{row['id']}: unknown corpus {name!r}")


def parse_style(uid, corpus="expresso"):
    if corpus == "expresso":
        parts = uid.lower().split("_")
        return parts[1] if len(parts) >= 3 and parts[1] in STYLE_IDS else "other"
    if corpus in ("libritts_r_clean", "cache_v5_clean"):
        return "audiobook_clean"
    return "studio_read"


class _VctkRoot:
    """Source label for native VCTK rows whose v3 manifest reader discarded 'sr'.

    The v1 root validator uses .name as fallback *dataset*, and / and str for I/O.
    """
    name = "vctk"

    def __init__(self, path):
        self.path = path

    def __truediv__(self, filename):
        return self.path / filename

    def __str__(self):
        return str(self.path)


def load_catalog(roots, *, unseen="train_body", panels=None, allow_relaxed=False):
    """Keep every Stage 5 query. Use the v1 enrollment, gate and profile contracts."""
    if unseen not in ("train_body", "require_speaker"):
        raise ValueError("unknown profile policy")
    panels = base.blocked_texts() if panels is None else panels
    rows = {"train": [], "val": []}
    caches, prompts, sources = [], set(), set()
    speakers, bodies = defaultdict(list), defaultdict(list)
    for path in roots:
        path = Path(path).resolve()
        root = _VctkRoot(path) if path.name == "cache_v3" else path
        part, audit = base._catalog_root(root, panels, allow_relaxed)
        caches.append(audit)
        for split, entries in part.items():
            for r in entries:
                name = corpus_name(r)
                if name == "cache_v3" and r["source_sr"] != 48000:
                    raise ValueError("VCTK cache_v3 expects native 48 kHz")
                key = (name, r["speaker"], base.text_key(r["text"]))
                keys = base._recording_keys(r)
                if key in prompts or sources & keys:
                    raise ValueError(f"{r['id']}: duplicate prompt or sibling recording")
                prompts.add(key)
                sources.update(keys)
                r["corpus_name"] = name
                rows[split].append(r)
                if split == "train" and "median_log2" in r:
                    pair = (r.pop("median_log2"), r["id"])
                    speakers[key[:2]].append(pair)
                    bodies[r["body"]].append(pair)
    index = {}
    for pool in speakers.values():
        pool.sort()
        index.update({uid: i for i, (_, uid) in enumerate(pool)})
    profiles = {k: base._profile(sorted(v)) for k, v in bodies.items()}
    seen = {base.text_key(r["text"]) for r in rows["train"]}
    for split, entries in rows.items():
        if not entries:
            raise ValueError(f"no {split} queries")
        for row in entries:
            pool = speakers.get((row["corpus_name"], row["speaker"]))
            if pool:
                center, spread = base._profile(pool, index.get(row["id"]))
                source = "train_speaker"
            elif split == "val" and unseen == "train_body" and row["body"] in profiles:
                center, spread = profiles[row["body"]]
                source = "unseen_train_body"
            else:
                raise ValueError(f"{row['id']}: missing disjoint train profile")
            row.update(f_ref=center, spread_st=spread, profile_source=source,
                       shared_text=split == "val" and base.text_key(row["text"]) in seen)
    return rows, dict(caches=caches, body_profiles=profiles, unseen=unseen, panels=sorted(panels),
                      profiles="train log2 clip medians, disjoint P50 and P90-P10")


def add_conditioning(inputs, style, word_features=None):
    aligned = (torch.zeros(len(inputs["word"]), TEXT_DIM) if word_features is None else
               align_to_phones(word_features, inputs["word"]))
    return dict(inputs, text=aligned, has_text=torch.tensor(word_features is not None),
                style_id=torch.tensor(STYLE_IDS[style], dtype=torch.long))


def lexical_inputs(text, body, frontend, f_ref, spread_st, *, style="studio_read",
                   word_features=None, encoder=None):
    inputs = base.lexical_inputs(text, body, frontend, f_ref, spread_st)
    if encoder is not None:
        if word_features is not None:
            raise ValueError("choose one text feature source")
        word_features = encoder.encode(text, lexical_words(frontend))
    return add_conditioning(inputs, style, word_features)


def center_pitch(frames, f_ref):
    """The utterance anchor belongs only to the targets, never to the profile."""
    voiced = frames["voiced"]
    f = frames["f0"][voiced].float()
    if len(f) >= MIN_VOICED:
        # Midpoint of the two central log pitches for even counts.
        anchor = torch.exp2(torch.quantile(torch.log2(f), .5))
    else:
        anchor = torch.as_tensor(f_ref, dtype=torch.float32)
    st = torch.zeros_like(frames["f0"], dtype=torch.float32)
    st[voiced] = 12 * torch.log2(f / anchor)
    frames["semitone"] = st
    return float(anchor)


def _condition_record(record, row, word_features):
    corpus = corpus_name(row)
    style = parse_style(row["id"], corpus)
    inputs = add_conditioning(record["inputs"], style, word_features)
    anchor = center_pitch(record["frames"], inputs["f_ref"])
    record["metadata"].update(corpus_name=corpus, style=style, f0_voiced_median=anchor,
                              anchor_fallback=int(record["frames"]["voiced"].sum()) < MIN_VOICED)
    record.update(inputs=inputs, corpus_name=corpus)
    return record


def extract_record(row, shard, frontend, *, word_features=None, **kwargs):
    record = base.extract_record(row, shard, frontend, **kwargs)
    return _condition_record(record, row, word_features)


class Stage5ProsodyDataset(base.Stage5ProsodyDataset):
    """Reuse the bounded v1 shard LRU. A requested cache must cover every query."""
    def __init__(self, rows, frontends=None, *, text_cache=None, max_open=8):
        if isinstance(text_cache, (str, Path)):
            text_cache = TextCache(text_cache)
        self.text_cache = text_cache
        if frontends is None:
            if not isinstance(text_cache, TextCache) or not text_cache.frontends:
                raise ValueError("provide lexical frontends or a complete text bundle")
            frontends = _BundleFrontends(text_cache)
        super().__init__(rows, frontends, max_open=max_open)

    def __getitem__(self, index):
        row = self.rows[index]
        features = None if self.text_cache is None else self.text_cache[row["id"]]
        return _condition_record(super().__getitem__(index), row, features)


class _BundleFrontends:
    def __init__(self, cache):
        self.cache = cache

    def __getitem__(self, uid):
        return self.cache.frontend(uid)


def _collate_extra(inputs, items):
    inputs["text"] = pad_sequence([r["text"] for r in items], batch_first=True)
    for k in ("style_id", "has_text"):
        inputs[k] = torch.stack([r[k] for r in items])
    return inputs


def collate_inputs(items):
    return _collate_extra(base.collate_inputs(items), items)


def collate_prosody(records):
    batch = base.collate_prosody(records)
    _collate_extra(batch["inputs"], [r["inputs"] for r in records])
    batch["corpus_name"] = [r["corpus_name"] for r in records]
    return batch


def balanced_weights(rows, corpus_weights=None, expresso_weight=.18):
    """Total Expresso mass, then relative masses among the other present corpora."""
    names = [corpus_name(row) for row in rows]
    counts = Counter(names)
    if not counts or not 0 < expresso_weight < 1:
        raise ValueError("need rows and an Expresso share strictly between 0 and 1")
    other = {k: n for k, n in counts.items() if k != "expresso"}
    ratios = other if corpus_weights is None else corpus_weights
    if set(ratios) != set(other) or not all(math.isfinite(w) and w > 0 for w in ratios.values()):
        raise ValueError(f"positive relative weights required for {sorted(other)}")
    fraction = expresso_weight if "expresso" in counts else 0.
    masses = {k: (1-fraction)*w/sum(ratios.values()) for k, w in ratios.items()}
    masses["expresso"] = fraction if other else 1.
    return torch.tensor([masses[k]/counts[k] for k in names], dtype=torch.double)
