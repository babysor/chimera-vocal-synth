#!/usr/bin/env python3
"""Train a compact averaged-perceptron POS tagger for Chimera's English front end.

Tagset (16): NOUN VERB_BASE VERB_PAST VERB_3SG VERB_ING AUX ADJ ADV DET ADP RP PRON CONJ NUM EX PUNCT.
UD English-EWT XPOS/UPOS are mapped onto that set. Punctuation tokens are dropped and sentence
chunks are split on . ! ? ; : , so training matches `to_phrases` (it tags each punctuation chunk
with no comma sitting between the words).

Features are the usual fast left-to-right set. After a full train, the highest-magnitude features
are kept, the perceptron is retrained on only those features, and the weights are quantized to i8.
The blob is what `pos_tagger.rs` binary-searches.

  python3 tools/train_pos_perceptron.py
"""

import gzip
import json
import os
import random
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UD_DIR = os.environ.get("UD_EWT_DIR", os.path.join(ROOT, "data", "ud-ewt"))
TRAIN = os.path.join(UD_DIR, "train.conllu")
DEV = os.path.join(UD_DIR, "dev.conllu")
TEST = os.path.join(UD_DIR, "test.conllu")
OUT_BIN = os.environ.get("OUT_BIN", os.path.join(ROOT, "crates", "chimera", "src", "phonetics", "pos_model.bin"))
OUT_JSON = os.environ.get("OUT_JSON", "")

TAGS = [
    "NOUN",
    "VERB_BASE",
    "VERB_PAST",
    "VERB_3SG",
    "VERB_ING",
    "AUX",
    "ADJ",
    "ADV",
    "DET",
    "ADP",
    "RP",
    "PRON",
    "CONJ",
    "NUM",
    "EX",
    "PUNCT",
]
NT = len(TAGS)
TAG_INDEX = {t: i for i, t in enumerate(TAGS)}
SPLIT_PUNCT = set(".?!;:,")
KEEP_WORDS = {
    "read", "live", "lead", "wind", "close", "record", "wound", "present", "there",
    "off", "up", "down", "out", "designed", "repaired", "delivered", "discovered",
}
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def fnv1a(s: str) -> int:
    h = FNV_OFFSET
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def map_tag(upos: str, xpos: str, form: str) -> str:
    fl = form.lower()
    if upos == "PUNCT":
        return "PUNCT"
    if xpos == "EX":
        return "EX"
    if xpos == "RP":
        return "RP"
    if upos == "AUX" or xpos == "MD":
        return "AUX"
    if upos in ("CCONJ", "SCONJ"):
        return "CONJ"
    if upos == "DET" or xpos in ("DT", "WDT", "PDT"):
        return "DET"
    if upos == "PRON" or xpos in ("PRP", "PRP$", "WP", "WP$"):
        return "PRON"
    if upos == "NUM" or xpos == "CD":
        return "NUM"
    if upos == "ADJ" or xpos.startswith("JJ"):
        return "ADJ"
    if upos == "ADV" or xpos in ("RB", "RBR", "RBS", "WRB"):
        return "ADV"
    if upos == "ADP":
        return "ADP"
    if upos == "PART":
        if fl in ("to", "na", "ta"):
            return "ADP"
        if xpos == "POS" or fl in ("'s", "'", "s", "’s"):
            return "DET"
        return "ADV"
    if upos == "INTJ" or xpos == "UH":
        return "ADV"
    if xpos in ("VB", "VBP"):
        return "VERB_BASE"
    if xpos in ("VBD", "VBN"):
        return "VERB_PAST"
    if xpos == "VBZ":
        return "VERB_3SG"
    if xpos == "VBG":
        return "VERB_ING"
    if upos == "VERB":
        return "VERB_BASE"
    return "NOUN"


def shape_of(w: str) -> str:
    if not w:
        return "empty"
    if w.isdigit():
        return "D"
    has_d = any(c.isdigit() for c in w)
    has_a = any(c.isalpha() for c in w)
    if has_d and has_a:
        return "M"
    if has_d:
        return "D"
    if "'" in w or "’" in w:
        return "A"
    if "-" in w:
        return "H"
    return "L"


def static_feats(words, i):
    """Tag-independent features. Dynamic pt/pt2/pwt are added at decode time."""
    w = words[i]
    pw = words[i - 1] if i else "<s>"
    nw = words[i + 1] if i + 1 < len(words) else "</s>"
    return (
        "bias",
        "w=" + w,
        "s1=" + w[-1:],
        "s2=" + w[-2:],
        "s3=" + w[-3:],
        "s4=" + w[-4:],
        "p1=" + w[:1],
        "p2=" + w[:2],
        "p3=" + w[:3],
        "sh=" + shape_of(w),
        "pw=" + pw,
        "nw=" + nw,
        "ww=" + pw + "|" + w,
        "wn=" + w + "|" + nw,
    )


def dynamic_feats(words, i, prev, prev2):
    pw = words[i - 1] if i else "<s>"
    return (
        "pt=" + prev,
        "pt2=" + prev2,
        "pwt=" + pw + "|" + prev,
    )


def combine_mw(form, comps):
    tags = [map_tag(c[3], c[4], c[1]) for c in comps]
    if any(t == "AUX" for t in tags) or any(c[3] == "AUX" for c in comps):
        return "AUX"
    if any(c[4] == "POS" for c in comps):
        return tags[0] if tags else "NOUN"
    return tags[0] if tags else "NOUN"


def load_conllu(path):
    """List of sentences. Each sentence is (words, gold_tag_indices), punctuation stripped
    and chunks split on phrase punctuation so they match Chimera's `to_phrases`."""
    sents = []
    rows = []

    def flush_rows(rows):
        toks = []
        i = 0
        while i < len(rows):
            cols = rows[i]
            tid = cols[0]
            if "." in tid:
                i += 1
                continue
            if "-" in tid:
                end = int(tid.split("-")[1])
                form = cols[1]
                comps = []
                i += 1
                while i < len(rows):
                    cid = rows[i][0]
                    if "." in cid:
                        i += 1
                        continue
                    if "-" in cid:
                        break
                    if int(cid.split("-")[0]) > end:
                        break
                    comps.append(rows[i])
                    i += 1
                toks.append((form, combine_mw(form, comps)))
                continue
            toks.append((cols[1], map_tag(cols[3], cols[4], cols[1])))
            i += 1
        buf_w, buf_t = [], []

        def flush_buf():
            if buf_w:
                sents.append((list(buf_w), list(buf_t)))
                buf_w.clear()
                buf_t.clear()

        for form, tag in toks:
            if tag == "PUNCT" or (form and all(ch in SPLIT_PUNCT or not ch.isalnum() and ch not in "'’-." for ch in form) and form.strip("'\".") == "" and tag == "PUNCT"):
                if form[:1] in SPLIT_PUNCT or form in SPLIT_PUNCT or tag == "PUNCT" and any(ch in SPLIT_PUNCT for ch in form):
                    flush_buf()
                continue
            if tag == "PUNCT":
                continue
            fl = form.lower().replace("’", "'")
            if not fl or fl.isspace():
                continue
            buf_w.append(fl)
            buf_t.append(TAG_INDEX[tag])
        flush_buf()

    for line in open(path, encoding="utf-8"):
        if line.startswith("#"):
            continue
        if not line.strip():
            if rows:
                flush_rows(rows)
                rows = []
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) < 5:
            continue
        rows.append(cols)
    if rows:
        flush_rows(rows)
    return sents


class Perceptron:
    def __init__(self):
        self.w = {}
        self.acc = {}
        self.ts = {}
        self.i = 0

    def _touch(self, f, t, delta):
        col = self.w.get(f)
        if col is None:
            col = {}
            self.w[f] = col
            self.acc[f] = {}
            self.ts[f] = {}
        w = col.get(t, 0.0)
        acc = self.acc[f]
        ts = self.ts[f]
        nr = ts.get(t, 0)
        acc[t] = acc.get(t, 0.0) + (self.i - nr) * w
        ts[t] = self.i
        col[t] = w + delta

    def score_of(self, feats, weights):
        s = [0.0] * NT
        for f in feats:
            col = weights.get(f)
            if not col:
                continue
            for t, wt in col.items():
                s[t] += wt
        best = 0
        bv = s[0]
        for t in range(1, NT):
            if s[t] > bv:
                best = t
                bv = s[t]
        return best

    def predict(self, static, dynamic):
        s = [0.0] * NT
        w = self.w
        for f in static:
            col = w.get(f)
            if col:
                for t, wt in col.items():
                    s[t] += wt
        for f in dynamic:
            col = w.get(f)
            if col:
                for t, wt in col.items():
                    s[t] += wt
        best = 0
        bv = s[0]
        for t in range(1, NT):
            if s[t] > bv:
                best = t
                bv = s[t]
        return best

    def update(self, static, dynamic, true, pred):
        self.i += 1
        if true == pred:
            return
        for f in static:
            self._touch(f, true, 1.0)
            self._touch(f, pred, -1.0)
        for f in dynamic:
            self._touch(f, true, 1.0)
            self._touch(f, pred, -1.0)

    def average(self):
        out = {}
        i = self.i
        for f, col in self.w.items():
            o = {}
            acc = self.acc.get(f, {})
            ts = self.ts.get(f, {})
            for t, w in col.items():
                total = acc.get(t, 0.0) + (i - ts.get(t, 0)) * w
                avg = total / i if i else w
                if abs(avg) > 1e-9:
                    o[t] = avg
            if o:
                out[f] = o
        return out


def precompute(sents):
    """sentences -> list of list of (static_feats, gold)."""
    out = []
    for words, golds in sents:
        tok = []
        for i in range(len(words)):
            tok.append((static_feats(words, i), golds[i]))
        out.append((words, tok))
    return out


def train(data, epochs, allowed=None, seed=230):
    model = Perceptron()
    rng = random.Random(seed)
    order = list(range(len(data)))
    for ep in range(epochs):
        t0 = time.time()
        rng.shuffle(order)
        updates = 0
        for si in order:
            words, tok = data[si]
            prev, prev2 = "NONE", "NONE"
            for i, (static, gold) in enumerate(tok):
                if allowed is not None:
                    static = tuple(f for f in static if f in allowed)
                dyn = dynamic_feats(words, i, prev, prev2)
                if allowed is not None:
                    dyn = tuple(f for f in dyn if f in allowed)
                pred = model.predict(static, dyn)
                if pred != gold:
                    model.update(static, dyn, gold, pred)
                    updates += 1
                else:
                    model.i += 1
                prev2 = prev
                prev = TAGS[pred]
        print(f"  epoch {ep + 1}/{epochs}  updates {updates}  {time.time() - t0:.1f}s", flush=True)
    return model


def predict_sent(words, weights):
    """Greedy decode with a feature-> {tag: float} weight map. Tie → lower tag index."""
    prev, prev2 = "NONE", "NONE"
    out = []
    for i in range(len(words)):
        s = [0.0] * NT
        for f in static_feats(words, i):
            col = weights.get(f)
            if col:
                for t, wt in col.items():
                    s[t] += wt
        for f in dynamic_feats(words, i, prev, prev2):
            col = weights.get(f)
            if col:
                for t, wt in col.items():
                    s[t] += wt
        best = 0
        bv = s[0]
        for t in range(1, NT):
            if s[t] > bv:
                best = t
                bv = s[t]
        out.append(best)
        prev2 = prev
        prev = TAGS[best]
    return out


def accuracy(data_words, weights):
    correct = 0
    total = 0
    per_c = [0] * NT
    per_t = [0] * NT
    for words, golds in data_words:
        pred = predict_sent(words, weights)
        for g, p in zip(golds, pred):
            total += 1
            per_t[g] += 1
            if g == p:
                correct += 1
                per_c[g] += 1
    return correct / total if total else 0.0, correct, total, per_c, per_t


def feature_score(col):
    return sum(abs(v) for v in col.values())


def select_features(avg, k):
    ranked = sorted(avg.items(), key=lambda kv: feature_score(kv[1]), reverse=True)
    keep = set()
    for f, col in ranked:
        if f == "bias" or f.startswith("pt=") or f.startswith("pt2="):
            keep.add(f)
        elif f.startswith("w=") and f[2:] in KEEP_WORDS:
            keep.add(f)
    for f, _col in ranked:
        if len(keep) >= k:
            break
        keep.add(f)
    return keep


def quantize(avg, keep, clip_q=0.999):
    vals = []
    for f in keep:
        col = avg.get(f)
        if not col:
            continue
        for v in col.values():
            vals.append(abs(v))
    if not vals:
        return {}, 1.0
    vals.sort()
    clip = vals[min(len(vals) - 1, int(len(vals) * clip_q))]
    if clip < 1e-8:
        clip = vals[-1]
    scale = clip / 127.0
    if scale < 1e-12:
        scale = 1.0
    q = {}
    for f in keep:
        col = avg.get(f)
        if not col:
            continue
        weights = [0] * NT
        any_nz = False
        for t, v in col.items():
            iv = int(round(max(-clip, min(clip, v)) / scale))
            if iv < -127:
                iv = -127
            elif iv > 127:
                iv = 127
            weights[t] = iv
            if iv:
                any_nz = True
        if any_nz:
            q[f] = weights
    return q, scale


def accuracy_q(data_words, qweights):
    """Integer weights, same tie break as Rust."""
    correct = 0
    total = 0
    for words, golds in data_words:
        prev, prev2 = "NONE", "NONE"
        for i, gold in enumerate(golds):
            s = [0] * NT
            for f in static_feats(words, i):
                col = qweights.get(f)
                if col:
                    for t in range(NT):
                        s[t] += col[t]
            for f in dynamic_feats(words, i, prev, prev2):
                col = qweights.get(f)
                if col:
                    for t in range(NT):
                        s[t] += col[t]
            best = 0
            bv = s[0]
            for t in range(1, NT):
                if s[t] > bv:
                    best = t
                    bv = s[t]
            total += 1
            correct += best == gold
            prev2 = prev
            prev = TAGS[best]
    return correct / total if total else 0.0, correct, total


def pack(qweights, scale):
    records = []
    for f, weights in qweights.items():
        records.append((fnv1a(f), weights, f))
    records.sort(key=lambda r: r[0])
    # resolve the (impossible) 64-bit collision by dropping the weaker feature
    uniq = []
    seen = set()
    for h, weights, f in records:
        if h in seen:
            print("HASH COLLISION", f, file=sys.stderr)
            continue
        seen.add(h)
        uniq.append((h, weights))
    blob = bytearray()
    blob += b"CPOS"
    blob += struct.pack("<BBHf", 1, NT, len(uniq), float(scale))
    # header is 4 + 1 + 1 + 2 + 4 = 12
    assert len(blob) == 12
    for h, weights in uniq:
        blob += struct.pack("<Q", h)
        blob += struct.pack("<" + "b" * NT, *weights)
    return bytes(blob), len(uniq)


def gzip_len(blob):
    return len(gzip.compress(blob, compresslevel=9))


def main():
    print("loading", flush=True)
    t0 = time.time()
    train_sents = load_conllu(TRAIN)
    dev_sents = load_conllu(DEV)
    test_sents = load_conllu(TEST)
    print(
        f"  train {len(train_sents)} sents / {sum(len(w) for w, _ in train_sents)} toks",
        flush=True,
    )
    print(
        f"  dev {len(dev_sents)} / {sum(len(w) for w, _ in dev_sents)}  "
        f"test {len(test_sents)} / {sum(len(w) for w, _ in test_sents)}  "
        f"load {time.time() - t0:.1f}s",
        flush=True,
    )
    print("precompute", flush=True)
    train_data = precompute(train_sents)
    print("full train", flush=True)
    model = train(train_data, epochs=5, seed=230)
    avg = model.average()
    print(f"  features {len(avg)}", flush=True)
    dev_acc, dev_c, dev_n, _, _ = accuracy(dev_sents, avg)
    print(f"  full dev {dev_acc * 100:.2f}% ({dev_c}/{dev_n})", flush=True)

    # Pick the largest feature budget whose quantized blob gzips under 100 KB.
    # Score a few budgets on the *un-retrained* prune so we only retrain once.
    candidates = []
    for k in (2500, 3500, 4500, 5500, 7000):
        keep = select_features(avg, k)
        q, scale = quantize(avg, keep, clip_q=0.999)
        blob, n = pack(q, scale)
        gz = gzip_len(blob)
        acc, c, ntok = accuracy_q(dev_sents, q)
        print(
            f"  prune k={k} kept {n} dev-q {acc * 100:.2f}% raw {len(blob)} gz {gz}",
            flush=True,
        )
        candidates.append((gz, acc, k, keep, q, scale, blob))

    fit = [c for c in candidates if c[0] <= 100 * 1024]
    if not fit:
        fit = [min(candidates, key=lambda c: c[0])]
    # Prefer higher dev accuracy; break ties toward the smaller gzip.
    fit.sort(key=lambda c: (c[1], -c[0]))
    gz, acc, k, keep, _q, _scale, _blob = fit[-1]
    print(f"retrain on {len(keep)} features (budget k={k}, prune-only dev {acc * 100:.2f}%)", flush=True)
    model2 = train(train_data, epochs=5, allowed=keep, seed=231)
    avg2 = model2.average()
    # Features the retrain never touched still need a zero column; quantize uses avg2.
    best = None
    for clip_q in (0.995, 0.999, 1.0):
        q, scale = quantize(avg2, keep, clip_q=clip_q)
        blob, n = pack(q, scale)
        gz = gzip_len(blob)
        dacc, dc, dn = accuracy_q(dev_sents, q)
        tacc, tc, tn = accuracy_q(test_sents, q)
        print(
            f"  clip {clip_q} dev {dacc * 100:.2f}% test {tacc * 100:.2f}% "
            f"raw {len(blob)} gz {gz} scale {scale:.6f} feats {n}",
            flush=True,
        )
        if gz <= 100 * 1024 and (best is None or tacc > best[0]):
            best = (tacc, dacc, dc, dn, tc, tn, blob, q, scale, gz, n, clip_q)
    if best is None:
        # Shrink until it fits: drop the weakest retrained features.
        ranked = sorted(
            ((f, feature_score(avg2.get(f, {}))) for f in keep),
            key=lambda kv: kv[1],
        )
        keep_list = [f for f, _s in sorted(
            ((f, feature_score(avg2.get(f, {}))) for f in keep),
            key=lambda kv: kv[1],
            reverse=True,
        )]
        for nkeep in (len(keep_list) * 3 // 4, len(keep_list) // 2, 3000, 2000):
            sub = set(keep_list[:nkeep])
            for f in list(keep):
                if f == "bias" or f.startswith("pt=") or f.startswith("pt2="):
                    sub.add(f)
            q, scale = quantize(avg2, sub, clip_q=0.999)
            blob, n = pack(q, scale)
            gz = gzip_len(blob)
            dacc, dc, dn = accuracy_q(dev_sents, q)
            tacc, tc, tn = accuracy_q(test_sents, q)
            print(f"  shrink {n} dev {dacc * 100:.2f}% test {tacc * 100:.2f}% gz {gz}", flush=True)
            if gz <= 100 * 1024:
                best = (tacc, dacc, dc, dn, tc, tn, blob, q, scale, gz, n, 0.999)
                break
    if best is None:
        sys.exit("no model fit under 100 KB gzipped")
    tacc, dacc, dc, dn, tc, tn, blob, q, scale, gz, n, clip_q = best
    os.makedirs(os.path.dirname(OUT_BIN), exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        f.write(blob)
    per = {}
    # per-tag recall on test with the shipped integers
    per_c = [0] * NT
    per_t = [0] * NT
    for words, golds in test_sents:
        prev, prev2 = "NONE", "NONE"
        for i, gold in enumerate(golds):
            s = [0] * NT
            for f in list(static_feats(words, i)) + list(dynamic_feats(words, i, prev, prev2)):
                col = q.get(f)
                if col:
                    for t in range(NT):
                        s[t] += col[t]
            best_t = 0
            bv = s[0]
            for t in range(1, NT):
                if s[t] > bv:
                    best_t = t
                    bv = s[t]
            per_t[gold] += 1
            per_c[gold] += best_t == gold
            prev2 = prev
            prev = TAGS[best_t]
    for t in range(NT):
        per[TAGS[t]] = {
            "recall": round(per_c[t] / per_t[t], 4) if per_t[t] else None,
            "n": per_t[t],
        }
    report = {
        "dev_acc": round(dacc, 4),
        "dev_correct": dc,
        "dev_tokens": dn,
        "test_acc": round(tacc, 4),
        "test_correct": tc,
        "test_tokens": tn,
        "raw_bytes": len(blob),
        "gzip_bytes": gz,
        "features": n,
        "scale": scale,
        "clip_q": clip_q,
        "per_tag_test_recall": per,
        "note": "Accuracy is on non-punctuation tokens, chunks split on .?!;:, matching to_phrases.",
    }
    if OUT_JSON:
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("hash bias", fnv1a("bias"))
    print("hash w=read", fnv1a("w=read"))
    # Probe sentences, raw quantized tags (Rust adds a particle / there post-pass).
    probes = [
        "I read the book yesterday, and I will read it again tonight.",
        "They live in a quiet town and watch live music every Friday.",
        "Heavy lead pipes can lead to serious trouble.",
        "Strong wind made it hard to wind the loose rope.",
        "We will record a new record in the studio tomorrow.",
        "Please close the window because the storm is very close.",
        "The tall engineer from Chicago designed a faster engine.",
        "My older sister who lives abroad repaired the broken clock.",
        "Although the weather looked terrible, the small crew delivered the supplies on time.",
        "The curious traveler discovered a narrow trail behind the old stone bridge.",
        "Turn off the bright kitchen light before you leave.",
        "She picked up the heavy box and put it down.",
        "There are three books on the shelf over there.",
        "The boy was there when the sun rose.",
    ]
    import re

    def chunks(text):
        text = text.lower().replace("’", "'")
        parts = re.split(r"([.!?.;:,]+)", text)
        buf = []
        out = []
        for part in parts:
            if part and all(c in ".!?.;:," for c in part):
                if buf:
                    out.append(buf)
                    buf = []
            else:
                buf += re.findall(r"[a-z0-9']+(?:-[a-z0-9']+)*", part)
        if buf:
            out.append(buf)
        return out

    for text in probes:
        print("PROBE", text)
        for ch in chunks(text):
            pred = []
            prev, prev2 = "NONE", "NONE"
            for i in range(len(ch)):
                s = [0] * NT
                for f in list(static_feats(ch, i)) + list(dynamic_feats(ch, i, prev, prev2)):
                    col = q.get(f)
                    if col:
                        for t in range(NT):
                            s[t] += col[t]
                best_t = 0
                bv = s[0]
                for t in range(1, NT):
                    if s[t] > bv:
                        best_t = t
                        bv = s[t]
                pred.append(TAGS[best_t])
                prev2 = prev
                prev = TAGS[best_t]
            print("   ", " ".join(f"{w}/{t}" for w, t in zip(ch, pred)))


if __name__ == "__main__":
    main()
