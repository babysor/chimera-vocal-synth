"""Frozen raw-text BPE features. No Transformers import on the training path."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import zlib

import torch

if __package__:
    from . import dataset_prosody as base
    from .daemon_prosody_adapter import JsonDaemon
else:
    import dataset_prosody as base
    from daemon_prosody_adapter import JsonDaemon

MODEL = "distilroberta-base"
TEXT_DIM = 768
CACHE_VERSION = "prosody_v2/word_bpe_1"
HERE = Path(__file__).resolve().parent


def lexical_words(frontend):
    return [w for phrase in frontend["phrases"] for w in phrase["words"]]


def _key(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def word_spans(text, words):
    """Find complete tokens in order, retaining raw offsets through case and punctuation.

    A lexical word can consume several joined parts (don't, state-of, 1,200).
    A failed normalization never advances the cursor past the next exact match.
    """
    tokens = [(m.start(), m.end(), _key(m.group())) for m in re.finditer(r"[^\W_]+", text)]
    # Maximize ordered exact matches. A normalized "two" in "42 cats, then
    # two dogs" must not steal the second "two" and displace "cats".
    keys = [_key(w) for w in words]
    n = len(tokens)
    score = [[0]*(n+1) for _ in range(len(words)+1)]
    matches = {}
    for i in reversed(range(len(words))):
        key = keys[i]
        for j in reversed(range(n)):
            best = max(score[i+1][j], score[i][j+1])
            _, b, part = tokens[j]
            end = j + 1
            while len(part) < len(key) and key.startswith(part) and end < n:
                if not re.fullmatch(r"[-‐‑–'’.,/]+", text[b:tokens[end][0]]):
                    break
                part += tokens[end][2]
                b = tokens[end][1]
                end += 1
            if key and part == key and 1 + score[i+1][end] >= best:
                best = 1 + score[i+1][end]
                matches[i, j] = end
            score[i][j] = best
    spans = [None] * len(keys)
    j = 0
    for i in range(len(keys)):
        while j < n and (i, j) not in matches and score[i][j] > score[i+1][j]:
            j += 1
        if (i, j) in matches:
            end = matches[i, j]
            spans[i] = (tokens[j][0], tokens[end-1][1])
            j = end
    return spans


def pooling_weights(text, words, offsets):
    """Special tokens and padding have empty offsets and never contribute."""
    offsets = torch.as_tensor(offsets, dtype=torch.long)
    if offsets.numel() == 0 or not words:
        raise ValueError("empty utterance or lexical inventory")
    left, right = offsets.unbind(-1)
    valid = right > left
    if not valid.any():
        raise ValueError("no BPE content")
    ranges = torch.tensor([s or (0, 0) for s in word_spans(text, words)])
    selected = (left < ranges[:, 1:]) & (right > ranges[:, :1]) & valid
    selected = torch.where(selected.any(1, keepdim=True), selected, valid)
    return selected.float() / selected.sum(1, keepdim=True)


def align_to_phones(features, word):
    if (features.ndim != 2 or features.shape[1] != TEXT_DIM or word.ndim != 1
            or not len(word) or word.min() < 0 or word.max() + 1 != len(features)
            or not torch.isfinite(features).all()):
        raise ValueError("invalid word embeddings or phone owners")
    return features.float().index_select(0, word)


class FrozenTextEncoder:
    """Extract a list of CPU float32 [words,768] matrices from intact raw strings."""
    def __init__(self, device="cpu", *, local_files_only=True, hf_home=None):
        if hf_home:
            os.environ["HF_HOME"] = str(hf_home)
        from transformers import AutoModel, AutoTokenizer

        opts = dict(local_files_only=local_files_only)
        if hf_home:
            opts["cache_dir"] = str(Path(hf_home) / "hub")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, **opts)
        self.model = AutoModel.from_pretrained(MODEL, **opts).requires_grad_(False).eval().to(device)
        if not self.tokenizer.is_fast or self.model.config.hidden_size != TEXT_DIM:
            raise ValueError("need fast distilroberta-base BPE with character offsets and width 768")
        self.device = device

    def encode(self, text, words):
        return self.encode_batch([text], [words])[0]

    @torch.no_grad()
    def encode_batch(self, texts, words):
        if not texts or len(texts) != len(words):
            raise ValueError("one word list per utterance required")
        tokens = self.tokenizer(list(texts), padding=True, truncation=False, return_tensors="pt",
                                return_offsets_mapping=True, return_token_type_ids=False)
        offsets = tokens.pop("offset_mapping")
        if offsets.shape[1] > self.tokenizer.model_max_length:
            raise ValueError("utterance exceeds BPE context, refusing to truncate")
        hidden = self.model(**{k: v.to(self.device) for k, v in tokens.items()}).last_hidden_state
        weights = [pooling_weights(t, w, off) for t, w, off in zip(texts, words, offsets)]
        pooling = torch.nn.utils.rnn.pad_sequence(weights, batch_first=True).to(self.device)
        result = torch.bmm(pooling, hidden.float()).cpu()
        if not result.isfinite().all():
            raise FloatingPointError("nonfinite text embeddings")
        return [row[:len(w)] for row, w in zip(result, words)]


class StubTextEncoder:
    """Offline fixture. Use the same alignment and fallback as the frozen encoder."""
    def encode(self, text, words):
        offsets = [(i, i+1) for i, c in enumerate(text) if not c.isspace()]
        weights = pooling_weights(text, words, offsets)
        dim = torch.arange(1, TEXT_DIM + 1).float()
        codes = torch.tensor([ord(text[i]) + i * .17 for i, _ in offsets])
        return weights @ torch.sin(codes[:, None] * dim[None] / 511.)

    def encode_batch(self, texts, words):
        return [self.encode(t, w) for t, w in zip(texts, words, strict=True)]


def atomic_save(obj, path):
    """Publish one complete immutable file. A concurrent writer cannot be overwritten."""
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError("v2 output must stay under prosody_v6")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".prosody_v2_") as temp:
        torch.save(obj, temp)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cache_path(path):
    path = Path(path)
    return path if path.suffix == ".pt" else path / "text_v2.pt"


class TextCache:
    """One mmap for a file or directory bundle. Bare {uid: tensor} is also supported."""
    def __init__(self, path):
        obj = torch.load(cache_path(path), map_location="cpu", weights_only=True, mmap=True)
        self.catalog = self.frontends = None
        self.source = None
        if "version" in obj:
            if obj["version"] != CACHE_VERSION:
                raise ValueError("unknown text cache version")
            self.catalog = obj["catalog"]
            self.frontends = obj["frontends"]
            self.source = obj["source"]
            self.features = obj["features"]
        else:
            self.features = obj

    def __getitem__(self, uid):
        return self.features[uid]

    def frontend(self, uid):
        return json.loads(zlib.decompress(self.frontends[uid]))


def read_catalog(path):
    obj = json.loads(Path(path).read_text())
    if isinstance(obj, dict) and "rows" in obj:
        if isinstance(obj["rows"], dict):
            return obj
        obj = obj["rows"]
    if isinstance(obj, dict) and "train" in obj:
        return dict(rows=obj)
    if isinstance(obj, dict):
        obj = [dict(row, id=uid) for uid, row in obj.items()]
    return dict(rows={"items": obj})


def _frontend_reader(frontends, daemon):
    """Reuse v1 lexical shards. Only whole missing corpora go to the daemon."""
    @lru_cache(maxsize=4)
    def shard(path):
        return json.loads(path.read_text())

    @lru_cache(maxsize=None)
    def corpus(path):
        return path.is_dir()

    def read(batch):
        if frontends is None and daemon is None:
            return [r.get("frontend", r) for r in batch]
        entries, requests = {}, []
        for row in batch:
            folder = Path(frontends) / Path(row["root"]).name if frontends is not None else None
            if folder is not None and (daemon is None or corpus(folder)):
                if Path(row["shard"]).name != row["shard"]:
                    raise ValueError("expected a Stage 5 shard basename")
                entries[row["id"]] = shard(folder / (row["shard"]+".json"))[row["id"]]
            else:
                requests.append(row)
        if requests:
            entries.update(base.fetch_frontends(daemon, requests))
        return [entries[row["id"]] for row in batch]
    return read


def _batches(rows, size, reader):
    """One lexical reader owns the daemon and overlaps exactly one batch with BPE."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        batch = rows[:size]
        pending = pool.submit(reader, batch)
        for start in range(size, len(rows)+size, size):
            fronts = pending.result()
            following = rows[start:start+size]
            if following:
                pending = pool.submit(reader, following)
            yield batch, fronts
            batch = following


def extract_cache(catalog, encoder, path, *, batch_size=64, daemon=None, frontends=None,
                  source=MODEL):
    """Embed train and validation queries once. Bundle the exact G2P and catalog for DDP."""
    rows = [row for split in catalog["rows"].values() for row in split]
    if not rows or batch_size <= 0 or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("empty catalog, duplicate IDs or invalid batch size")
    if cache_path(path).exists():
        raise FileExistsError(cache_path(path))
    features, lexical = {}, {}
    reader = _frontend_reader(frontends, daemon)
    started = reported = time.monotonic()
    # Use a single flat storage per batch. Slices remain mmap views at training time.
    for batch, fronts in _batches(rows, batch_size, reader):
        texts = [r["text"] for r in batch]
        words = []
        for row, front in zip(batch, fronts):
            if (front.get("text", row["text"]) != row["text"]
                    or front.get("body", row.get("body")) != row.get("body")):
                raise ValueError(f"{row['id']}: stale frontend")
            words.append(lexical_words(front) if "phrases" in front else front["words"])
            if "flat" in front:
                raw = json.dumps(front, separators=(",", ":"), allow_nan=False).encode()
                lexical[row["id"]] = zlib.compress(raw, level=1)
        matrices = encoder.encode_batch(texts, words)
        packed = torch.cat(matrices)
        for r, matrix in zip(batch, packed.split([len(w) for w in words]), strict=True):
            features[r["id"]] = matrix
        now = time.monotonic()
        if now - reported >= 60:
            rate = len(features)/(now-started)
            print(f"{len(features)}/{len(rows)} text vectors, {rate:.1f} clips/s, "
                  f"ETA {(len(rows)-len(features))/rate:.0f}s", flush=True)
            reported = now
    atomic_save(dict(version=CACHE_VERSION, source=source, features=features,
                     frontends=lexical, catalog=catalog), cache_path(path))
    return len(features)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract-cache", type=Path, required=True, metavar="DIR_OR_PT")
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--cache", type=Path, nargs="+")
    data.add_argument("--catalog", "--json", type=Path)
    p.add_argument("--daemon", type=Path)
    p.add_argument("--frontends", type=Path)
    p.add_argument("--conformer", type=Path)
    p.add_argument("--semantic", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hf-home", type=Path)
    p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unseen", choices=("train_body", "require_speaker"), default="train_body")
    p.add_argument("--allow-relaxed", action="store_true")
    a = p.parse_args(argv)
    if cache_path(a.extract_cache).exists():
        raise FileExistsError(cache_path(a.extract_cache))
    if a.frontends and not a.frontends.is_dir():
        raise NotADirectoryError(a.frontends)
    if a.cache:
        if not (a.daemon or a.frontends):
            p.error("Stage 5 extraction needs --daemon or --frontends")
        if __package__:
            from .dataset_prosody_v2 import load_catalog
        else:
            from dataset_prosody_v2 import load_catalog
        rows, audit = load_catalog(a.cache, unseen=a.unseen, allow_relaxed=a.allow_relaxed)
        catalog = dict(rows=rows, audit=audit)
    else:
        catalog = read_catalog(a.catalog)
        if not a.frontends and not a.daemon and (a.catalog.parent / "lexical").is_dir():
            a.frontends = a.catalog.parent / "lexical"
    client = nullcontext()
    if a.daemon:
        cmd = [str(a.daemon), "render", "daemon", "--jobs", str(a.jobs), "--fs", "48000",
               "--no-cavity"]
        for key in ("conformer", "semantic"):
            if getattr(a, key):
                cmd.extend(["--" + key, str(getattr(a, key))])
        client = JsonDaemon(cmd)
    with client as daemon:
        encoder = FrozenTextEncoder(a.device, local_files_only=a.local_files_only, hf_home=a.hf_home)
        count = extract_cache(catalog, encoder, a.extract_cache, batch_size=a.batch_size,
                              daemon=daemon, frontends=a.frontends)
    print(f"Extracted {count} utterances to {cache_path(a.extract_cache)}")


if __name__ == "__main__":
    main()
