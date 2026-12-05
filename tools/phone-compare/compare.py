"""Second phoneme recogniser screen: frame outputs kept, specific questions asked.

Experiment 166 (docs/hill-climb/recognizer-166.zh.md). Not a judge yet.
This tool never decides a hill-climb step. It does three separate things:

  frames  run one CTC backend over wavs and KEEP the per-frame log-probs
          (<stem>.npz: logp[T,V] float32, vocab, blank id, 20 ms hop), so a
          later question can be answered without re-running the model.
  ask     answer the pre-registered forced-choice questions in
          questions.json from saved frames: on the synth audio, does the
          model's full CTC score prefer the phone the ear heard, a rival
          (l / u / deletion), on a template taken from the model's own
          decode of the paired real recording?
  per     the old score, kept for reporting only: edit distance between the
          model's greedy string on a synth wav and on a reference real wav,
          pooled over a pairs file (synth_stem<TAB>real_stem per line).

Backends: meta-int8 / meta-fp32 (the current judge's ONNX weights, read-only
from ~/.cache/chimera-phone), hubert (HuBERT-base phoneme CTC, int8 ONNX,
Apache-2.0, the fixed second recogniser), koel (KoelLabs/xlsr-english-01,
gated AGPL-3.0, needs the setup in setup.sh), hf:<model-id> for any other
wav2vec2 CTC model.

usage:
  compare.py frames --backend meta-int8 --out DIR wav...
  compare.py frames --backend hubert --out DIR wav...
  compare.py ask --frames DIR [--frames DIR ...] --questions questions.json --out report.json
  compare.py per --frames DIR --pairs pairs.tsv
  compare.py gate --bars gate.json [--real-dir TSP/48k] [--synth-dir DIR]
"""

import argparse
import json
import os
import sys
import wave

import numpy as np

PHONE_CACHE = os.path.expanduser("~/.cache/chimera-phone")
COMPARE_CACHE = os.path.expanduser("~/.cache/chimera-phone-compare")
HUBERT_DIR = os.path.join(COMPARE_CACHE, "hubert")
KOEL_ID = "KoelLabs/xlsr-english-01"
HOP_S = 0.02  # wav2vec2 frame hop at 16 kHz

# Rivals a question asks about, by target phone. "DEL" deletes the token.
RIVALS = {"w": ["l", "DEL", "u"], "k": ["DEL"]}


def load16k(path):
    """Same resampling as tools/phone-post/post.py (kept in step on purpose)."""
    with wave.open(path) as w:
        ch, rate = w.getnchannels(), w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    if rate == 16000:
        return x
    n = int(round(len(x) * 16000 / rate))
    return (np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))).astype(np.float32)


def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return (z - np.log(np.exp(z).sum(axis=-1, keepdims=True))).astype(np.float32)


class OnnxBackend:
    def __init__(self, model_path, vocab_path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.vocab = json.load(open(vocab_path))
        self.blank = 0  # tools/phone-post has always treated id 0 as blank
        self.name = os.path.basename(model_path).removesuffix(".onnx")

    def logp(self, audio):
        name = self.sess.get_inputs()[0].name
        logits = self.sess.run(None, {name: audio.reshape(1, -1)})[0][0]
        return log_softmax(logits)


class HubertBackend(OnnxBackend):
    """HuBERT-base phoneme CTC (ARPAbet). Per-utterance mean/variance, blank is [PAD]."""

    def __init__(self):
        model = os.path.join(HUBERT_DIR, "hubert_phoneme_int8.onnx")
        vocab = os.path.join(HUBERT_DIR, "vocab.json")
        if not os.path.isfile(model):
            sys.exit(f"hubert weights missing at {model}; run tools/phone-compare/setup.sh")
        super().__init__(model, vocab)
        pad = self.vocab.get("[PAD]")
        if pad is None:
            sys.exit("hubert vocab has no [PAD] blank")
        self.blank = pad
        self.name = "hubert-phoneme-en-int8"

    def logp(self, audio):
        a = audio.astype(np.float64)
        a = ((a - a.mean()) / (a.std() + 1e-9)).astype(np.float32)
        name = self.sess.get_inputs()[0].name
        logits = self.sess.run(None, {name: a.reshape(1, -1)})[0][0]
        return log_softmax(logits)


class HfBackend:
    """Any wav2vec2-for-CTC phoneme model on Hugging Face (Koel included)."""

    def __init__(self, model_id):
        try:
            import torch
            from transformers import AutoProcessor, Wav2Vec2ForCTC
        except ImportError as e:
            sys.exit(f"hf backend needs torch+transformers ({e}); run tools/phone-compare/setup.sh")
        try:
            self.proc = AutoProcessor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
        except Exception as e:  # gated repo without a login lands here
            sys.exit(
                f"cannot load {model_id}: {type(e).__name__}: {e}\n"
                "If this is the Koel gate: accept the AGPL-3.0 terms at "
                f"https://huggingface.co/{model_id}, log in "
                "(`hf auth login` or set HF_TOKEN), then rerun. "
                "Do not substitute another model under this name."
            )
        self.model.eval()
        self.torch = torch
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.proc.tokenizer.pad_token_id
        if self.blank is None:
            self.blank = self.model.config.pad_token_id
        self.name = model_id.replace("/", "--")

    def logp(self, audio):
        inputs = self.proc(audio, sampling_rate=16000, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(inputs.input_values).logits[0].numpy()
        return log_softmax(logits)


def make_backend(spec):
    if spec == "meta-int8":
        return OnnxBackend(os.path.join(PHONE_CACHE, "phonemes_int8.onnx"),
                           os.path.join(PHONE_CACHE, "vocab.json"))
    if spec == "meta-fp32":
        return OnnxBackend(os.path.join(PHONE_CACHE, "phonemes_fp32.onnx"),
                           os.path.join(PHONE_CACHE, "vocab.json"))
    if spec == "hubert":
        return HubertBackend()
    if spec == "koel":
        return HfBackend(KOEL_ID)
    if spec.startswith("hf:"):
        return HfBackend(spec[3:])
    sys.exit(f"unknown backend {spec!r} (meta-int8 | meta-fp32 | hubert | koel | hf:<model-id>)")


def collapse(ids, blank):
    out, prev = [], None
    for p in ids:
        p = int(p)
        if p == blank or p == prev:
            prev = p
            continue
        out.append(p)
        prev = p
    return out


def greedy_tokens(logp, blank):
    return collapse(logp.argmax(axis=-1), blank)


def ctc_logp(lp, target, blank):
    """Full CTC forward log P(target | lp); target is a token-id list."""
    neg = -1e30
    ext = [blank]
    for c in target:
        ext += [int(c), blank]
    ext = np.array(ext)
    alpha = np.full(len(ext), neg)
    alpha[0] = lp[0, blank]
    if len(ext) > 1:
        alpha[1] = lp[0, ext[1]]
    for t in range(1, lp.shape[0]):
        prev = alpha.copy()
        nxt = prev.copy()
        nxt[1:] = np.logaddexp(nxt[1:], prev[:-1])
        if len(ext) > 2:
            can_skip = (ext[2:] != blank) & (ext[2:] != ext[:-2])
            nxt[2:] = np.where(can_skip, np.logaddexp(nxt[2:], prev[:-2]), nxt[2:])
        alpha = nxt + lp[t, ext]
    if len(ext) == 1:
        return float(alpha[0])
    return float(np.logaddexp(alpha[-1], alpha[-2]))


# ARPAbet -> the token this model's vocab prefers for it (Meta: espeak IPA,
# HuBERT: the ARPAbet label itself, which resolve() finds first).
_ARPA_TOKEN = {
    "AA": "ɑ", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ",
    "ER": "ɝ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ",
    "UW": "u", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "DX": "t", "F": "f",
    "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n",
    "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
    "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}


# Fallbacks when the preferred token is not in a model's vocab (the Meta
# model has ɚ/ɜ but no standalone ɝ, so ER needs the list, not one token).
_ARPA_FALLBACKS = {"ER": ["ɝ", "ɚ", "ɜ", "ər"], "AH": ["ə", "ʌ", "ɐ", "ɨ"],
                   "R": ["ɹ", "ɻ", "r"], "UH": ["ʊ", "u"], "UW": ["u", "ʊ"]}


def resolve_arpa(vocab, phone):
    """An ARPAbet phone -> a token id in this model's vocab, or None."""
    cands = [phone, _ARPA_TOKEN.get(phone)] + _ARPA_FALLBACKS.get(phone, [])
    for cand in cands:
        if cand is None:
            continue
        tid = resolve(vocab, cand)
        if tid is not None:
            return tid
    return None


def ctc_support(lp, target, blank, rival=None, phone_lp=None):
    """CTC forward-backward on the target sequence.

    Returns (logP(target), support, occupancy, gop). support[i] is the highest
    posterior probability, over all frames, of the alignment passing through
    phone i, and occupancy[i] its expected length in frames; both are
    conditioned on the target, so they saturate. gop[i] is unconditional, over
    the phone's core frames: the mean of logp(the phone) minus logp(the
    strongest rival). phone_lp[t, i] is that phone logp when the caller has
    folded every vocab token for the phone into one score; otherwise the
    aligned token's own logp is used. Negative means the model prefers
    something else on the frames where this phone should be.
    """
    neg = -1e30
    ext = [blank]
    for c in target:
        ext += [int(c), blank]
    ext = np.array(ext)
    S = len(ext)
    T = lp.shape[0]
    emit = lp[:, ext]  # [T, S]
    can_skip = np.zeros(S, dtype=bool)
    if S > 2:
        can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    alpha = np.full((T, S), neg)
    alpha[0, 0] = emit[0, 0]
    if S > 1:
        alpha[0, 1] = emit[0, 1]
    for t in range(1, T):
        prev = alpha[t - 1]
        cur = prev.copy()
        cur[1:] = np.logaddexp(cur[1:], prev[:-1])
        cur[2:] = np.where(can_skip[2:], np.logaddexp(cur[2:], prev[:-2]), cur[2:])
        alpha[t] = cur + emit[t]
    total = float(np.logaddexp(alpha[T - 1, S - 1], alpha[T - 1, S - 2])) if S > 1 else float(alpha[T - 1, 0])
    beta = np.full(S, neg)
    beta[S - 1] = 0.0
    if S > 1:
        beta[S - 2] = 0.0
    support = np.zeros(len(target))
    occupancy = np.zeros(len(target))
    gammas = np.zeros((T, len(target)))
    # Strongest rival per frame, per phone. The caller passes rival (tokens of
    # this phone already removed); otherwise it is the top non-blank token,
    # or the runner-up where that token is the aligned phone.
    if rival is None:
        work = lp.copy()
        work[:, blank] = neg
        top1v = work.max(axis=1)
        top1i = work.argmax(axis=1)
        top2v = np.partition(work, -2, axis=1)[:, -2]
        rival = np.where(top1i[:, None] == np.array(target)[None, :],
                         top2v[:, None], top1v[:, None])
    states = np.arange(1, S - 1, 2)  # state index of phone i is 2i+1
    for t in range(T - 1, -1, -1):
        gamma = np.exp(alpha[t] + beta - total)
        if len(target):
            g = gamma[states]
            support = np.maximum(support, g)
            occupancy += g
            gammas[t] = g
        if t == 0:
            break
        # beta for t-1: from state s the alignment may stay, advance one, or
        # skip one (where allowed); each path pays the next frame's emission.
        nxt = emit[t] + beta  # value of arriving at each state at frame t
        nb = nxt.copy()
        nb[:-1] = np.logaddexp(nb[:-1], nxt[1:])
        skip = np.full(S, neg)
        skip[:-2] = np.where(can_skip[2:], nxt[2:], neg)
        beta = np.logaddexp(nb, skip)
    # GOP over the phone's core frames only (posterior at least half its
    # peak): the posterior also spreads into the neighbours, where the
    # neighbour rightly wins and would drown the phone's own frames.
    # The alignment stays on the resolved token (so the total matches
    # ctc_logp); the score itself uses phone_lp when one phone is several
    # vocab tokens. See cmd_gop.
    if len(target):
        num = emit[:, states] if phone_lp is None else phone_lp
        odds = num - rival
        core = gammas >= 0.5 * np.maximum(gammas.max(axis=0), 1e-30)
        gop = np.where(core, odds, 0.0).sum(axis=0) / np.maximum(core.sum(axis=0), 1)
    else:
        gop = np.zeros(0)
    return total, support, occupancy, gop


def _refs_from_alignments(path):
    import gzip

    refs = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            utt, tier, _t0, _t1, lab = line.rstrip("\n").split("\t")
            if tier == "phone" and lab != "spn":
                refs.setdefault(utt, []).append(lab.rstrip("012"))
    return refs


# The planner segments a diphthong as vowel + offglide with matching stress;
# as a recogniser target it is one phone (exact base-IPA pairs from planner.rs).
_DIPHTHONG_IPA = {
    ("e", "i"): "EY",
    ("a", "i"): "AY",
    ("o", "u"): "OW",
    ("a", "ʊ"): "AW",
    ("ɔ", "ɪ"): "OY",
}


def sidecar_to_arpa(segs):
    """Planner sidecar [[ipa, stress, t0, t1], ...] -> ARPAbet phone list."""
    import unicodedata

    norm = []
    for entry in segs:
        ipa = entry[0]
        stress = entry[1] if len(entry) > 1 else None
        base = "".join(c for c in ipa if unicodedata.category(c) != "Mn").replace("ː", "")
        if base == "ʔ":
            continue
        norm.append((base, stress))
    merged, i = [], 0
    while i < len(norm):
        b1, s1 = norm[i]
        if i + 1 < len(norm):
            b2, s2 = norm[i + 1]
            if (b1, b2) in _DIPHTHONG_IPA and s1 is not None and s1 == s2:
                merged.append(_DIPHTHONG_IPA[(b1, b2)])
                i += 2
                continue
        if b1 == "ɾ":
            merged.append("DX")
        else:
            merged += to_arpa(b1)
        i += 1
    return merged


def _refs_from_sidecars(directory):
    refs = {}
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith(".json"):
            continue
        refs[fn[:-5]] = sidecar_to_arpa(json.load(open(os.path.join(directory, fn))))
    return refs


def cmd_gop(args):
    """Per-phone CTC support (GOP-style) for a known phone sequence.

    The text is known in every use here (TSP sentences, the synth's intended
    phones), so this asks the forced question -- how much posterior mass does
    each intended phone get -- instead of free-decoding and aligning strings.
    With --against <real gop.json>, each phone also reports the share of
    tokens under the real recordings' 10th-percentile support.
    """
    frames, vocab, blank = {}, None, None
    for frame_dir in args.frames:
        meta, part = load_frames(frame_dir)
        vocab, blank = meta["vocab"], meta["blank"]
        frames.update(part)
    if args.alignments:
        refs = _refs_from_alignments(args.alignments)
    elif args.sidecars:
        refs = _refs_from_sidecars(args.sidecars)
    else:
        refs = {}
        for line in open(args.refs):
            line = line.rstrip("\n")
            if line:
                stem, phones = line.split("\t")
                refs[stem] = phones.split()
    rows, skipped = {}, 0
    per_phone = {}
    inv = {i: t for t, i in vocab.items()}
    # One ARPAbet phone is every vocab token whose to_arpa contains it, not
    # the single id resolve_arpa returns. Meta puts the mass on a variant
    # (n, not the dead token N that shares the letter; ɑː, not ɑ) and writes
    # a rhotic vowel as one token (ɑːɹ -> AA R, ɔːɹ -> AO R), which to_arpa
    # already splits for greedy. Scoring the resolved id, and treating every
    # other id as a rival, reads those hits as substitutions: real-speech N
    # and S came out entirely negative while greedy recall stayed ~1.
    # Numerator = strongest token that contains the phone; rival = strongest
    # token that does not. Blank is neither. The alignment target is unchanged.
    width = next(iter(frames.values())).shape[1] if frames else 0
    cls = [tuple(to_arpa(inv.get(i, "<unk>"))) for i in range(width)]
    masks = {}
    for stem, phones in sorted(refs.items()):
        if stem not in frames:
            continue
        ids, kept = [], []
        for p in phones:
            tid = resolve_arpa(vocab, p)
            if tid is None:
                skipped += 1
                continue
            ids.append(tid)
            kept.append(p)
        if not ids:
            continue
        lp = frames[stem]
        cache = {}
        rival = np.empty((lp.shape[0], len(ids)))
        phone_lp = np.empty((lp.shape[0], len(ids)))
        for i, p in enumerate(kept):
            if p not in cache:
                if p not in masks:
                    support_m = np.array([p in c for c in cls])
                    support_m[blank] = False
                    if not support_m.any():
                        support_m[ids[i]] = True
                    ban = support_m.copy()
                    ban[blank] = True
                    masks[p] = (support_m, ban)
                support_m, ban = masks[p]
                cache[p] = (
                    np.where(support_m[None, :], lp, -1e30).max(axis=1),
                    np.where(ban[None, :], -1e30, lp).max(axis=1),
                )
            phone_lp[:, i], rival[:, i] = cache[p]
        _total, support, occupancy, gop = ctc_support(lp, ids, blank, rival, phone_lp)
        toks = []
        for p, s, o, gv in zip(kept, support, occupancy, gop):
            toks.append({"p": p, "s": round(float(s), 4), "f": round(float(o), 2),
                         "g": round(float(gv), 3)})
            per_phone.setdefault(p, []).append((float(s), float(gv)))
        rows[stem] = toks
    real = {}
    if args.against:
        real = json.load(open(args.against))["phones"]
    summary = {}
    for p, vals in sorted(per_phone.items()):
        v = np.array([s for s, _g in vals])
        g = np.array([gv for _s, gv in vals])
        row = {"n": len(v), "median": round(float(np.median(v)), 3),
               "p10": round(float(np.percentile(v, 10)), 3),
               "frac_lt_0.5": round(float((v < 0.5).mean()), 3),
               "gop_median": round(float(np.median(g)), 3),
               "gop_p10": round(float(np.percentile(g, 10)), 3),
               "frac_gop_lt_0": round(float((g < 0).mean()), 3)}
        if p in real:
            row["real_gop_p10"] = real[p]["gop_p10"]
            row["real_gop_median"] = real[p]["gop_median"]
            row["frac_below_real_gop_p10"] = round(float((g < real[p]["gop_p10"]).mean()), 3)
            row["real_p10"] = real[p]["p10"]
            row["frac_below_real_p10"] = round(float((v < real[p]["p10"]).mean()), 3)
        summary[p] = row
    out = {"phones": summary, "utterances": rows, "skipped_phones": skipped}
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    key = "frac_below_real_gop_p10" if real else "frac_gop_lt_0"
    print(f"{'phone':5} {'n':>6} {'gopMed':>7} {'gopP10':>7} {key:>22}")
    for p, r in sorted(summary.items(), key=lambda kv: -kv[1].get(key, 0)):
        if r["n"] >= 20:
            print(f"{p:5} {r['n']:>6} {r['gop_median']:>7.3f} {r['gop_p10']:>7.3f} {r.get(key, 0):>22.3f}")
    print(f"utterances {len(rows)}, skipped phones {skipped}"
          + (f", report {args.out}" if args.out else ""))


def cmd_frames(args):
    backend = make_backend(args.backend)
    os.makedirs(args.out, exist_ok=True)
    inv = {i: t for t, i in backend.vocab.items()}
    meta = {"backend": args.backend, "model": backend.name, "blank": backend.blank,
            "hop_s": HOP_S, "vocab": backend.vocab, "files": {}}
    for wav in args.wavs:
        stem = os.path.splitext(os.path.basename(wav))[0]
        lp = backend.logp(load16k(wav))
        np.savez_compressed(os.path.join(args.out, stem + ".npz"), logp=lp)
        toks = [inv[i] for i in greedy_tokens(lp, backend.blank)]
        meta["files"][stem] = {"wav": wav, "frames": int(lp.shape[0]), "greedy": toks}
        print(f"{stem}: {lp.shape[0]} frames, greedy: {' '.join(toks)}")
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(f"frames kept in {args.out} (model {backend.name})")


def resolve(vocab, label):
    """A rival label -> token id in this model's vocab, or None."""
    if label in vocab:
        return vocab[label]
    for cand in (label + "ː", label.removesuffix("ː")):
        if cand in vocab:
            return vocab[cand]
    return None


def load_frames(frame_dir):
    meta = json.load(open(os.path.join(frame_dir, "meta.json")))
    frames = {}
    for stem in meta["files"]:
        frames[stem] = np.load(os.path.join(frame_dir, stem + ".npz"))["logp"]
    return meta, frames


def ask_one(meta, frames, pair, slot):
    """One forced-choice slot. Returns a row dict; deltas > 0 prefer the template phone."""
    vocab, blank = meta["vocab"], meta["blank"]
    inv = {i: t for t, i in vocab.items()}
    synth_stem = os.path.splitext(pair["synth"])[0]
    real_stem = os.path.splitext(pair["real"])[0]
    row = {"pair": pair["id"], "word": slot["word"], "phone": slot["phone"], "ear": slot["ear"]}
    if synth_stem not in frames or real_stem not in frames:
        return {**row, "verdict": "missing-frames"}
    template = greedy_tokens(frames[real_stem], blank)
    target_id = resolve(vocab, slot["phone"])
    if target_id is None:
        return {**row, "verdict": "phone-not-in-vocab"}
    hits = [i for i, t in enumerate(template) if t == target_id]
    if slot["occurrence"] > len(hits):
        return {**row, "verdict": "no-template",
                "real_greedy": " ".join(inv[i] for i in template)}
    pos = hits[slot["occurrence"] - 1]
    row["real_greedy"] = " ".join(inv[i] for i in template)
    row["synth_greedy"] = " ".join(inv[i] for i in greedy_tokens(frames[synth_stem], blank))
    for split, stem in (("synth", synth_stem), ("real", real_stem)):
        lp = frames[stem]
        base = ctc_logp(lp, template, blank)
        deltas = {}
        for rival in RIVALS.get(slot["phone"], ["DEL"]):
            if rival == "DEL":
                mutated = template[:pos] + template[pos + 1:]
                label = "DEL"
            else:
                rid = resolve(vocab, rival)
                if rid is None or rid == target_id:
                    continue
                mutated = template[:pos] + [rid] + template[pos + 1:]
                label = inv[rid]
            deltas[f"vs_{label}"] = round(base - ctc_logp(lp, mutated, blank), 3)
        row[split] = deltas
    # Ear scoring, fixed before any second model was run (recognizer-166.zh.md).
    s = row.get("synth", {})
    if slot["ear"] == "present":
        row["ear_correct"] = all(v > 0 for v in s.values()) if s else False
    elif slot["ear"] == "absent":
        row["ear_correct"] = s.get("vs_DEL", 0) < 0  # deletion beats the phone on synth
    else:  # weak: reported, never counted
        row["ear_correct"] = None
    return row


def cmd_ask(args):
    questions = json.load(open(args.questions))
    report = {}
    for frame_dir in args.frames:
        meta, frames = load_frames(frame_dir)
        rows = [ask_one(meta, frames, pair, slot)
                for pair in questions["pairs"] for slot in pair["slots"]]
        scored = [r for r in rows if r.get("ear_correct") is not None]
        present = [r for r in scored if r["ear"] == "present"]
        summary = {
            "model": meta["model"],
            "present_slots": f"{sum(r['ear_correct'] for r in present)}/{len(present)}",
            "absent_slots": f"{sum(r['ear_correct'] for r in scored if r['ear'] == 'absent')}"
                            f"/{sum(1 for r in scored if r['ear'] == 'absent')}",
            "real_control_present": sum(
                1 for r in present if r.get("real") and all(v > 0 for v in r["real"].values())),
            "real_control_n": len(present),
            "unscored": [f"{r['pair']}/{r['word']}:{r.get('verdict', 'weak')}"
                         for r in rows if r.get("ear_correct") is None],
        }
        report[meta["model"]] = {"summary": summary, "rows": rows}
        print(f"== {meta['model']}: present {summary['present_slots']}, "
              f"absent {summary['absent_slots']}, real control "
              f"{summary['real_control_present']}/{summary['real_control_n']}")
        for r in rows:
            print(f"  {r['pair']} {r['word']:9s} /{r['phone']}/ ear={r['ear']:7s} "
                  f"synth={r.get('synth')} real={r.get('real')} "
                  f"{'' if r.get('ear_correct') is None else ('OK' if r['ear_correct'] else 'WRONG')}"
                  f"{r.get('verdict', '')}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)
        print(f"report: {args.out}")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# espeak IPA (the Meta model) -> ARPAbet, stress-free. HuBERT already emits ARPAbet.
_IPA1 = {
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "g": "G", "ɡ": "G", "f": "F", "v": "V",
    "θ": "TH", "ð": "DH", "s": "S", "z": "Z", "ʃ": "SH", "ʒ": "ZH", "h": "HH", "m": "M",
    "n": "N", "ŋ": "NG", "l": "L", "ɹ": "R", "r": "R", "ɾ": "R", "ɻ": "R", "w": "W", "j": "Y",
    "i": "IY", "ɪ": "IH", "e": "EH", "ɛ": "EH", "æ": "AE", "a": "AA", "ɑ": "AA", "ɒ": "AA", "ɐ": "AH",
    "ɔ": "AO", "o": "OW", "ʊ": "UH", "u": "UW", "ʌ": "AH", "ə": "AH", "ɨ": "AH", "ɜ": "ER",
    "ɚ": "ER", "ɝ": "ER", "ɫ": "L",
}
_IPA2 = {"tʃ": "CH", "dʒ": "JH", "tɕ": "CH", "dʑ": "JH", "aɪ": "AY", "eɪ": "EY", "oʊ": "OW", "aʊ": "AW", "ɔɪ": "OY", "oɪ": "OY", "ai": "AY", "ei": "EY", "au": "AW", "ou": "OW", "əl": "AH L"}
# Syllabic consonants (the combining mark is part of the token, so these are
# looked up before diacritics are stripped): r̩ is a vowel, n̩/l̩/m̩ are not.
_SYLLABIC = {"r̩": "ER", "n̩": "N", "l̩": "L", "m̩": "M"}


def to_arpa(token):
    if token.isupper() or (len(token) > 1 and token.replace("H", "").isalpha() and token[0].isupper()):
        return [token]  # already ARPAbet (HuBERT)
    t = token.replace("ː", "")
    if t in _SYLLABIC:
        return [_SYLLABIC[t]]
    if t in _IPA2:
        return _IPA2[t].split()
    if t in _IPA1:
        return [_IPA1[t]]
    # English variants the table above does not name: aspiration and
    # palatalisation marks, syllable dots and other combining diacritics do
    # not change the ARPAbet phone (kʰ -> K, ɪɹ -> IH R, aɪɚ -> AY ER).
    # Strip them and retry, first as a whole token, then phone by phone.
    import unicodedata

    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("ʰ", "").replace("ʲ", "").replace(".", "")
    if t in _IPA2:
        return _IPA2[t].split()
    if t in _IPA1:
        return [_IPA1[t]]
    out, i = [], 0
    while i < len(t):
        if t[i : i + 2] in _IPA2:
            out += _IPA2[t[i : i + 2]].split()
            i += 2
        elif t[i] in _IPA1:
            out.append(_IPA1[t[i]])
            i += 1
        else:
            return ["UNK"]
    return out or ["UNK"]


def greedy_arpa(logp, blank, vocab):
    inv = {i: t for t, i in vocab.items()}
    out = []
    for i in greedy_tokens(logp, blank):
        out += to_arpa(inv.get(i, "UNK"))
    return out


def _align_ops(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((ref[i - 1], hyp[j - 1] if ref[i - 1] == hyp[j - 1] else hyp[j - 1], ref[i - 1] == hyp[j - 1]))
            i -= 1
            j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append((ref[i - 1], None, False))
            i -= 1
        else:
            ops.append((None, hyp[j - 1], False))
            j -= 1
    return ops[::-1]


def cmd_gate(args):
    """The bars in gate.json were written before this backend's first run."""
    bars = json.load(open(args.bars))
    backend = make_backend(args.backend)
    real_root = os.path.expanduser(args.real_dir)
    import gzip
    refs = {}
    with gzip.open(os.path.join(os.path.dirname(__file__), "alignment.tsv.gz"), "rt") as f:
        for line in f:
            utt, tier, _t0, _t1, lab = line.rstrip("\n").split("\t")
            if tier == "phone":
                refs.setdefault(utt, []).append(lab.rstrip("012"))
    err = n = 0
    recall = {"W": [0, 0], "L": [0, 0]}
    utts = sorted(refs)
    if args.limit:
        utts = utts[: args.limit]
    for k, utt in enumerate(utts):
        wav = os.path.join(real_root, utt[:2], utt + ".wav")
        if not os.path.isfile(wav):
            continue
        hyp = greedy_arpa(backend.logp(load16k(wav)), backend.blank, backend.vocab)
        for ref_p, hyp_p, eq in _align_ops(refs[utt], hyp):
            if ref_p is None:  # insertion: an edit, not a reference phone
                err += 1
                continue
            n += 1
            err += not eq
            if ref_p in recall:
                recall[ref_p][1] += 1
                recall[ref_p][0] += eq
        if k % 200 == 0:
            print(f"  real {k}/{len(utts)}", flush=True)
    per = err / max(1, n)
    wrec = recall["W"][0] / max(1, recall["W"][1])
    lrec = recall["L"][0] / max(1, recall["L"][1])
    print(f"real PER {err}/{n}={per:.4f} (bar <={bars['real_per_max']}) "
          f"W {recall['W'][0]}/{recall['W'][1]}={wrec:.3f} L {recall['L'][0]}/{recall['L'][1]}={lrec:.3f} "
          f"(bar >={bars['real_recall_min']})")
    w_to_l = None
    if args.synth_dir:
        w_to_l = _synth_w_to_l(backend, args.synth_dir, args.limit)
        print(f"synth W->L {w_to_l} (bar <={bars['synth_w_to_l_max']})")
    passed = per <= bars["real_per_max"] and wrec >= bars["real_recall_min"] and lrec >= bars["real_recall_min"]
    if w_to_l is not None:
        passed = passed and w_to_l <= bars["synth_w_to_l_max"]
    report = {"model": backend.name, "real_per": round(per, 4), "real_n": n,
              "w_recall": round(wrec, 4), "l_recall": round(lrec, 4),
              "w_n": recall["W"][1], "l_n": recall["L"][1],
              "synth_w_to_l": w_to_l, "passed": passed, "bars": bars}
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    print("GATE", "PASS" if passed else "FAIL")
    if not passed:
        sys.exit(1)


def _synth_w_to_l(backend, synth_dir, limit):
    """Intended W read as L. Reference is the planner phones beside each wav."""
    stems = sorted(f[:-4] for f in os.listdir(synth_dir) if f.endswith(".wav"))
    if limit:
        stems = stems[:limit]
    w_to_l = 0
    for k, stem in enumerate(stems):
        segs = json.load(open(os.path.join(synth_dir, stem + ".json")))
        ref = []
        for ipa, *_rest in segs:
            import unicodedata
            base = "".join(c for c in ipa if not unicodedata.combining(c)).replace("ː", "")
            if base == "ɾ":
                ref.append("DX")
                continue
            ref += to_arpa(base)
        hyp = ["DX" if p in ("T", "D") else p
               for p in greedy_arpa(backend.logp(load16k(os.path.join(synth_dir, stem + ".wav"))),
                                    backend.blank, backend.vocab)]
        ref = ["DX" if p in ("T", "D") else p for p in ref]
        for ref_p, hyp_p, _eq in _align_ops(ref, hyp):
            if ref_p == "W" and hyp_p == "L":
                w_to_l += 1
        if k % 200 == 0:
            print(f"  synth {k}/{len(stems)}", flush=True)
    return w_to_l


def cmd_per(args):
    meta, frames = load_frames(args.frames)
    blank = meta["blank"]
    errs = ref = 0
    for line in open(args.pairs):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        synth_stem, real_stem = line.split("\t")
        hyp = greedy_tokens(frames[synth_stem], blank)
        ref_toks = greedy_tokens(frames[real_stem], blank)
        errs += edit_distance(hyp, ref_toks)
        ref += len(ref_toks)
    print(f"{meta['model']}: phone error {errs}/{ref} = {errs / ref:.4f} "
          f"(REPORT ONLY in experiment 166; this number eliminates nothing)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--backend", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("wavs", nargs="+")
    f.set_defaults(fn=cmd_frames)
    a = sub.add_parser("ask")
    a.add_argument("--frames", action="append", required=True)
    a.add_argument("--questions", required=True)
    a.add_argument("--out")
    a.set_defaults(fn=cmd_ask)
    p = sub.add_parser("per")
    p.add_argument("--frames", required=True)
    p.add_argument("--pairs", required=True)
    p.set_defaults(fn=cmd_per)
    gp = sub.add_parser("gop")
    gp.add_argument("--frames", action="append", required=True)
    gp.add_argument("--refs")
    gp.add_argument("--alignments")
    gp.add_argument("--sidecars")
    gp.add_argument("--against")
    gp.add_argument("--out")
    gp.set_defaults(fn=cmd_gop)
    g = sub.add_parser("gate")
    g.add_argument("--backend", default="hubert")
    g.add_argument("--bars", required=True)
    g.add_argument("--real-dir", default=os.path.expanduser("~/datasets/tsp/48k"))
    g.add_argument("--synth-dir")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--out")
    g.set_defaults(fn=cmd_gate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
