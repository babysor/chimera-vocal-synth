#!/usr/bin/env python3
"""Train the character segmenters in public/data/nlp-zh.bin.gz and nlp-ja.bin.gz.

Both are 4-tag (B I E S) averaged perceptrons in the LTAG table `linear_tagger.rs` reads.
Chinese words come from UD Chinese-GSDSimp. Japanese words come from UD Japanese-GSD,
each token turned into hiragana so the model sees the kana the speaker types.

  SEQ_UD_DIR=... python3 tools/train_seq_tagger.py zh
  SEQ_UD_DIR=... python3 tools/train_seq_tagger.py ja

UD treebanks are CC BY-SA 4.0. They are not committed; only the pruned weight table is.
"""

import gzip
import os
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UD = os.environ.get("SEQ_UD_DIR", "")
TAGS = ["B", "I", "E", "S"]
T = len(TAGS)
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def fnv(s: str) -> int:
    h = FNV_OFFSET
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def ctype(ch: str) -> str:
    o = ord(ch)
    if 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF:
        return "C"
    if 0x3040 <= o <= 0x309F:
        return "H"
    if 0x30A0 <= o <= 0x30FF or 0xFF66 <= o <= 0xFF9D:
        return "K"
    if ch.isascii() and ch.isdigit():
        return "D"
    if ch.isascii() and ch.isalpha():
        return "A"
    return "O"


def static_hashes(chars, i):
    def at(j, end):
        return chars[j] if 0 <= j < len(chars) else end

    c = at(i, "</s>")
    p1 = chars[i - 1] if i > 0 else "<s>"
    p2 = chars[i - 2] if i > 1 else "<s>"
    n1 = at(i + 1, "</s>")
    n2 = at(i + 2, "</s>")
    ty = ctype(chars[i]) if i < len(chars) else "X"
    pty = ctype(chars[i - 1]) if i > 0 else "X"
    nty = ctype(chars[i + 1]) if i + 1 < len(chars) else "X"
    return [
        fnv("bias"),
        fnv("c=" + c),
        fnv("p1=" + p1),
        fnv("p2=" + p2),
        fnv("n1=" + n1),
        fnv("n2=" + n2),
        fnv("pp=" + p1 + "|" + c),
        fnv("nn=" + c + "|" + n1),
        fnv("ty=" + ty),
        fnv("pty=" + pty),
        fnv("nty=" + nty),
    ]


def label_word(word):
    n = len(word)
    if n <= 0:
        return []
    if n == 1:
        return [3]
    return [0] + [1] * (n - 2) + [2]


def read_conllu(path):
    sent = []
    sents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                if not line and sent:
                    sents.append(sent)
                    sent = []
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            sent.append((cols[1], cols[3]))
        if sent:
            sents.append(sent)
    return sents


def words_of(sent, hira):
    out = []
    for form, _upos in sent:
        if not form or form.isspace():
            continue
        text = hira(form) if hira else form
        if text:
            out.append(text)
    return out


def examples(sents, hira=None):
    rows = []
    for sent in sents:
        chars = []
        gold = []
        for word in words_of(sent, hira):
            chars.extend(word)
            gold.extend(label_word(word))
        if chars:
            rows.append((chars, gold, [static_hashes(chars, i) for i in range(len(chars))]))
    return rows


class Perceptron:
    def __init__(self):
        self.w = {}
        self.acc = {}
        self.last = {}
        self.step = 0

    def score(self, feats):
        s = [0.0] * T
        for f in feats:
            row = self.w.get(f)
            if row:
                for t in range(T):
                    s[t] += row[t]
        return s

    def add(self, f, t, delta):
        row = self.w.get(f)
        if row is None:
            row = [0.0] * T
            self.w[f] = row
            self.acc[f] = [0.0] * T
            self.last[f] = [0] * T
        self.acc[f][t] += row[t] * (self.step - self.last[f][t])
        row[t] += delta
        self.last[f][t] = self.step

    def train(self, rows, epochs, allow=None):
        for ep in range(epochs):
            correct = total = 0
            for chars, gold, static in rows:
                prev, prev2 = "NONE", "NONE"
                for i, g in enumerate(gold):
                    feats = static[i] + [fnv("pt=" + prev), fnv("pt2=" + prev2)]
                    if allow is not None:
                        feats = [f for f in feats if f in allow]
                    scores = self.score(feats)
                    pred = max(range(T), key=lambda t: scores[t])
                    self.step += 1
                    total += 1
                    correct += pred == g
                    if pred != g:
                        for f in feats:
                            self.add(f, g, 1.0)
                            self.add(f, pred, -1.0)
                    prev2 = prev
                    prev = TAGS[pred]
            print(f"  epoch {ep + 1}: {correct / max(1, total):.4f} ({correct}/{total})", flush=True)

    def averaged(self):
        step = max(1, self.step)
        out = {}
        for f, row in self.w.items():
            avg = []
            for t in range(T):
                tot = self.acc[f][t] + row[t] * (step - self.last[f][t])
                avg.append(tot / step)
            if any(abs(x) > 1e-8 for x in avg):
                out[f] = avg
        return out


def quantize(weights):
    mx = max((abs(w) for row in weights.values() for w in row), default=1.0)
    scale = mx / 127.0 if mx else 1.0
    q = {}
    for f, row in weights.items():
        qi = [max(-127, min(127, int(round(w / scale)))) for w in row]
        if any(qi):
            q[f] = qi
    return q, scale


def pack(q, scale):
    records = sorted((h, w) for h, w in q.items())
    uniq = []
    seen = set()
    for h, w in records:
        if h in seen:
            continue
        seen.add(h)
        uniq.append((h, w))
    blob = bytearray()
    blob += b"LTAG"
    blob += struct.pack("<BBHf", 1, T, len(uniq), float(scale))
    assert len(blob) == 12
    for h, w in uniq:
        blob += struct.pack("<Q", h)
        blob += struct.pack("<" + "b" * T, *w)
    return bytes(blob)


def boundaries(tags, n):
    """Internal word ends, excluding the final character (always a boundary)."""
    ends = set()
    i = 0
    while i < n:
        t = tags[i]
        if t == 3:
            ends.add(i)
            i += 1
            continue
        if t == 0:
            j = i
            while j + 1 < n and tags[j + 1] not in (0, 3):
                j += 1
                if tags[j] == 2:
                    break
            ends.add(j)
            i = j + 1
            continue
        ends.add(i)
        i += 1
    ends.discard(n - 1)
    return ends


def predict_row(q, chars, static):
    prev, prev2 = "NONE", "NONE"
    tags = []
    for i in range(len(chars)):
        feats = static[i] + [fnv("pt=" + prev), fnv("pt2=" + prev2)]
        scores = [0] * T
        for f in feats:
            row = q.get(f)
            if row:
                for t in range(T):
                    scores[t] += row[t]
        pred = max(range(T), key=lambda t: scores[t])
        tags.append(pred)
        prev2 = prev
        prev = TAGS[pred]
    return tags


def f1(q, rows):
    tp = fp = fn = 0
    for chars, gold, static in rows:
        pred = predict_row(q, chars, static)
        g = boundaries(gold, len(chars))
        p = boundaries(pred, len(chars))
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec), prec, rec, tp, fp, fn


def fit(train, dev, test):
    # a first pass finds which hashes matter; the second pass trains only those
    m = Perceptron()
    m.train(train, 4)
    avg = m.averaged()
    ranked = sorted(avg.items(), key=lambda kv: -max(abs(w) for w in kv[1]))
    best = None
    for keep in (12000, 8000, 5000, 3500):
        allow = {h for h, _ in ranked[:keep]}
        m2 = Perceptron()
        m2.train(train, 4, allow)
        q, scale = quantize(m2.averaged())
        q = {h: w for h, w in q.items() if h in allow}
        blob = pack(q, scale)
        gz = len(gzip.compress(blob, compresslevel=9))
        score = f1(q, dev)
        print(f"  keep {keep}: gzip {gz} F1 {score[0]:.4f} P {score[1]:.4f} R {score[2]:.4f}", flush=True)
        if gz <= 100 * 1024 and (best is None or score[0] > best[0]):
            best = (score[0], blob, q, gz, keep)
        if best and gz <= 100 * 1024 and score[0] >= (best[0] - 1e-9) and keep <= best[4]:
            # prefer the smaller table once we are inside the budget and not worse
            if gz < best[3] and score[0] >= best[0] - 0.005:
                best = (score[0], blob, q, gz, keep)
    if best is None:
        sys.exit("no model fit under 100 KB gzipped")
    _dev, blob, q, gz, keep = best
    te = f1(q, test)
    print(f"chose keep {keep}, gzip {gz}, test F1 {te[0]:.4f} P {te[1]:.4f} R {te[2]:.4f} tp {te[3]} fp {te[4]} fn {te[5]}")
    return blob, q


def hira_fn():
    import pykakasi

    kks = pykakasi.kakasi()
    cache = {}

    def hira(form):
        hit = cache.get(form)
        if hit is None:
            parts = kks.convert(form)
            hit = "".join(p["hira"] for p in parts) or form
            cache[form] = hit
        return hit

    return hira


def main():
    lang = sys.argv[1] if len(sys.argv) > 1 else "zh"
    if not UD:
        sys.exit("set SEQ_UD_DIR to the directory with the UD conllu files")
    t0 = time.time()
    if lang == "zh":
        names = ("zh-train.conllu", "zh-dev.conllu", "zh-test.conllu")
        hira = None
        out = os.path.join(ROOT, "public/data/nlp-zh.bin.gz")
    elif lang == "ja":
        names = ("ja-train.conllu", "ja-dev.conllu", "ja-test.conllu")
        print("building hiragana cache", flush=True)
        hira = hira_fn()
        out = os.path.join(ROOT, "public/data/nlp-ja.bin.gz")
    else:
        sys.exit("lang is zh or ja")
    train = examples(read_conllu(os.path.join(UD, names[0])), hira)
    dev = examples(read_conllu(os.path.join(UD, names[1])), hira)
    test = examples(read_conllu(os.path.join(UD, names[2])), hira)
    print(f"{lang}: {len(train)} train sents, {sum(len(c) for c, _, _ in train)} chars, loaded in {time.time() - t0:.1f}s", flush=True)
    blob, _q = fit(train, dev, test)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with gzip.open(out, "wb", compresslevel=9) as f:
        f.write(blob)
    print("wrote", out, "raw", len(blob))


if __name__ == "__main__":
    main()
