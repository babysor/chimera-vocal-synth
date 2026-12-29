"""Read-only Stage 5 labels on the original sample clock.

An alignment shard deliberately lacks lexical owners. Pair it with the same
English plan_info + encode_features responses (live or saved by utterance ID).
Only text-side categories and disjoint voice statistics enter model inputs.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

if __package__:
    from .daemon_prosody_adapter import BASE, FS, HOP, INTONATIONS, call
else:
    from daemon_prosody_adapter import BASE, FS, HOP, INTONATIONS, call

WINDOW = 1920
PITCH = ("f0", "voiced", "pitch_valid", "lag", "rho")
PHASES = ("silence", "closure", "release", "frication", "vowel", "sonorant")
# First two columns use Chimera's BASES and infer_manner_id directly.
TOKEN_SIZES = dict(ipa=48, manner=11, place=12, stress=4, word_pos=4,
                   syllable_pos=4, punctuation=9, clause=7, word_end=2, diph=2)
_PUNCT = ",;:.?!—…"
_PLACES = ("p b m", "f v", "θ ð", "t d s z n l ɫ ɹ ɾ", "ʃ ʒ tʃ dʒ", "j",
           "k g ɡ ŋ", "w", "h ʔ", "i ɪ eɪ ɛ æ", "ɑ ɔ oʊ ʊ u ʌ ə ɚ ɝ aɪ aʊ ɔɪ ɐ")
_PLACE = {ipa: i for i, group in enumerate(_PLACES, 1) for ipa in group.split()}
_DIACRITICS = str.maketrans("", "", "̘̙̝̞̟̠")


def text_key(text):
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not key:
        raise ValueError("empty transcript")
    return key


def blocked_texts(directory=Path(__file__).resolve().parents[1]):
    result = set()
    for name, splits in (("panel.json", ("dev16", "held16")),
                         ("panel_v2.json", ("dev48", "held64"))):
        panel = json.loads((Path(directory) / name).read_text())
        for split in splits:
            if not panel[split]:
                raise ValueError(f"empty {name} {split}")
            result.update(text_key(r["text"]) for r in panel[split])
    return result


def source_rate(row, source=None, cache_name=""):
    """Source bandwidth metadata only. PCM, alignment, hops and offsets always use 48 kHz."""
    source = source or {}
    dataset = source.get("dataset") or row.get("dataset") or cache_name
    name = re.sub("[^a-z0-9]", "", dataset.casefold())
    hifi = "hifitts" in name or cache_name == "cache_a2_hifitts"
    explicit = {d[k] for d in (source, row) for k in ("source_sr", "original_sr", "orig_sr")
                if d.get(k) is not None}
    if hifi:
        explicit.add(44100)  # A2's target_sr can denote the resampled cache rate.
    if len(explicit) > 1:
        raise ValueError(f"conflicting original rates for {row['id']}")
    sr = next(iter(explicit), source.get("target_sr", row.get("target_sr")))
    if sr is None and "libritts" in name:
        sr = 24000
    if sr is None and name in ("expresso", "vctk"):
        sr = 48000
    if sr not in (24000, 44100, 48000):
        raise ValueError(f"{row['id']}: unknown source rate {sr!r}")
    return int(sr)


def fetch_frontends(daemon, rows):
    items = [{k: r[k] for k in ("text", "body")} for r in rows]
    encoded = call(daemon, dict(cmd="encode_features", items=items))["items"]
    plans = call(daemon, dict(cmd="plan_info", plans=items))["items"]
    if len(encoded) != len(rows) or len(plans) != len(rows):
        raise ValueError("incomplete lexical responses")
    result = {}
    for row, e, p in zip(rows, encoded, plans):
        if [ph["words"] for ph in p["phrases"]] != [ph["words"] for ph in e["phrasesMeta"]]:
            raise ValueError(f"{row['id']}: G2P phrase inventories disagree")
        result[row["id"]] = dict(phrases=p["phrases"], cat=e["cat"], text=row["text"],
                                 body=row["body"], expanded=[s["ipa"] for s in p["segments"]],
                                 flat=[{k: s[k] for k in ("isDiph", "wordEnd", "isVowel",
                                                           "stress", "intonation")} for s in e["flat"]])
    return result


def _punctuation(text, words):
    # Match lexical tokens without assuming that normalized numbers or hyphens
    # have a one-to-one whitespace tokenization. Clause type is independently given.
    marks = [0] * len(words)
    pos = 0
    for i, word in enumerate(words):
        match = re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text[pos:], re.I)
        if match:
            pos += match.end()
            suffix = text[pos:].lstrip("\"'”’)] ")
            if suffix and suffix[0] in _PUNCT:
                marks[i] = 1 + _PUNCT.index(suffix[0])
    return marks


def lexical_inputs(text, body, frontend, f_ref, spread_st):
    """Construct inference features. No cache row, acoustic data or timing is accepted."""
    if (frontend["text"] != text or frontend["body"] != body or body not in BASE or
            not math.isfinite(f_ref) or f_ref <= 0 or not math.isfinite(spread_st) or spread_st < 0):
        raise ValueError("mismatched frontend or invalid speaker profile")
    phrases, flat, cats = frontend["phrases"], frontend["flat"], frontend["cat"]
    words = [word for ph in phrases for word in ph["words"]]
    punct = _punctuation(text, words)
    if not flat or len(flat) != len(cats) or sum(len(p["segments"]) for p in phrases) != len(flat):
        raise ValueError("unexpanded frontend counts disagree")
    tokens, phrase, word, syllable = [], [], [], []
    wi = si = 0
    for pi, ph in enumerate(phrases):
        first_word = wi
        if not ph["segments"] or not ph["segments"][-1].get("wordEnd"):
            raise ValueError("phrase must end a lexical word")
        for seg in ph["segments"]:
            i = len(tokens)
            f, cat = flat[i], cats[i]
            end = f["wordEnd"]
            if (type(end) is not bool or type(f["isDiph"]) is not bool or wi >= len(words)
                    or end != seg.get("wordEnd", False) or f["stress"] != (seg.get("stress") or 0)
                    or f["intonation"] != 1 + INTONATIONS.index(ph["intonation"])
                    or (f["isDiph"] and not f["isVowel"])):
                raise ValueError(f"inconsistent lexical metadata at parent {i}")
            base = seg["ipa"].translate(_DIACRITICS)
            tokens.append([cat[0], cat[1], _PLACE.get(base, 0), f["stress"], 0, 0,
                           punct[wi] if end else 0, f["intonation"], int(end), int(f["isDiph"])])
            word.append(wi)
            phrase.append(pi)
            if end:
                first = len(syllable)
                nuclei = [j for j in range(first, i + 1) if flat[j]["isVowel"]]
                # Nearest vowel nucleus within a word. A vowelless word has one group.
                for j in range(first, i + 1):
                    owner = min(range(len(nuclei)), key=lambda k: abs(nuclei[k] - j)) if nuclei else 0
                    syllable.append(si + owner)
                si += max(1, len(nuclei))
                wi += 1
        if wi - first_word != len(ph["words"]):
            raise ValueError("wordEnd does not match phrase words")
    for j, groups in ((4, word), (5, syllable)):
        for i, group in enumerate(groups):
            tokens[i][j] = int(i == 0 or groups[i-1] != group) + 2 * int(
                i + 1 == len(groups) or groups[i+1] != group)
    tokens = torch.tensor(tokens, dtype=torch.long)
    if (tokens < 0).any() or (tokens >= torch.tensor(list(TOKEN_SIZES.values()))).any():
        raise ValueError("invalid lexical category")
    boundary = tokens[:, 8].bool()
    boundary[-1] = False
    return dict(tokens=tokens, phrase=torch.tensor(phrase), boundary=boundary,
                word=torch.tensor(word), syllable=torch.tensor(syllable),
                profile=torch.tensor([float(body == "female"), math.log2(f_ref / 100), spread_st / 12]),
                f_ref=torch.tensor(f_ref, dtype=torch.float32))


def _silent(seg):
    return seg["kind"] in ("silence", "pause", "sil") or seg["ipa"] in ("", "_")


def _alignment(tl, frontend, samples, inputs):
    """Map each unexpanded parent to its exact children and keep original phase indices."""
    segs, flat = tl["segments"], frontend["flat"]
    active = [i for i, s in enumerate(segs) if not _silent(s)]
    if "expanded" in frontend and frontend["expanded"] != [s["ipa"] for s in segs]:
        raise ValueError("cached and lexical expanded IPA inventories disagree")
    if len(active) != sum(1 + int(f["isDiph"]) for f in flat):
        raise ValueError("isDiph expansion does not match active segments")
    dst = np.asarray(tl["audio_samples"])
    src = np.asarray(tl["plan_seconds"], dtype=np.float64)
    phase, phone = tl["phase"], np.asarray(tl["phone"])
    aligned = np.asarray(tl["aligned_phones"])
    if (dst.dtype.kind not in "iu" or phone.dtype.kind not in "iu" or aligned.dtype.kind not in "iu"
            or aligned.shape != (len(segs), 2) or dst.shape != (len(phase) + 1,)
            or src.shape != dst.shape or phone.shape != (len(phase),)
            or not np.isfinite(src).all() or src[0] != 0 or dst[0] != 0 or dst[-1] != samples
            or (np.diff(src) < 0).any() or (np.diff(dst) < 0).any()):
        raise ValueError("invalid Stage 5 timeline geometry")
    phase_ids = [[] for _ in segs]
    for j, (kind, idx) in enumerate(zip(phase, phone)):
        if (kind not in PHASES or idx < -1 or idx >= len(segs)
                or (kind == "silence") != (idx == -1 or _silent(segs[idx]))
                or (kind != "silence" and dst[j+1] <= dst[j])):
            raise ValueError(f"bad phone/phase at {j}")
        if idx >= 0:
            phase_ids[idx].append(j)
    for idx in active:
        ids = phase_ids[idx]
        if (not ids or ids[-1] - ids[0] + 1 != len(ids)
                or tuple(aligned[idx]) != (dst[ids[0]], dst[ids[-1]+1])):
            raise ValueError("phase/phone endpoints disagree")
    children, durations, splits, starts, stops, gaps = [], [], [], [], [], []
    k = 0
    for f in flat:
        ids = active[k:k + 1 + int(f["isDiph"])]
        k += len(ids)
        a, b = aligned[ids[0], 0], aligned[ids[-1], 1]
        parts = aligned[ids, 1] - aligned[ids, 0]
        if (parts <= 0).any() or parts.sum() != b - a or (stops and a < stops[-1]):
            raise ValueError("nonmonotone or disconnected parent")
        starts.append(a)
        stops.append(b)
        children.append(ids)
        durations.append(b - a)
        splits.append([parts[0] / (b - a), parts[-1] / (b - a) if len(ids) == 2 else 0.])
    for i in range(len(children)):
        gap = 0
        if inputs["boundary"][i]:
            left = phase_ids[children[i][-1]][-1] + 1
            right = phase_ids[children[i+1][0]][0]
            gap = sum(dst[j+1] - dst[j] for j in range(left, right)
                      if phase[j] == "silence" and phone[j] == -1)
        gaps.append(gap)
    # [lead, phone0, gap0, phone1, ..., gapLast=0, recording tail].
    # Keep actual gaps for contour coordinates independently of pause labels.
    intervals = [starts[0]]
    for i, d in enumerate(durations):
        intervals.extend([d, starts[i+1] - stops[i] if i+1 < len(starts) else 0])
    intervals.append(samples - stops[-1])
    timing = torch.tensor(intervals, dtype=torch.long)
    if (timing < 0).any() or timing.sum() != samples:
        raise ValueError("timeline does not cover complete recording")
    info = dict(children=children, phase_indices=phase_ids, phase=phase, phone=tl["phone"],
                audio_samples=tl["audio_samples"], plan_seconds=tl["plan_seconds"],
                aligned_phones=tl["aligned_phones"], mms_aligned=tl["mms_aligned"],
                recording_lead=starts[0] / FS, recording_tail=(samples - stops[-1]) / FS,
                planner_lead=float(src[phase_ids[active[0]][0]]),
                renderer_tail=float(src[-1] - src[phase_ids[active[-1]][-1]+1]))
    return timing, torch.tensor(gaps).float() / FS, torch.tensor(splits).float(), info


def _acoustics(pcm, pitch, timing, f_ref):
    n, frames = len(pcm), len(pitch["f0"])
    if (n < WINDOW or frames != (n + HOP - 1) // HOP or pcm.ndim != 1
            or any(v.shape != (frames,) for v in pitch.values()) or not torch.isfinite(pcm).all()
            or any(not torch.isfinite(pitch[k]).all() for k in ("f0", "rho", "lag"))):
        raise ValueError("invalid PCM/pitch geometry or nonfinite data")
    knots = torch.arange(frames) * HOP
    window_ok = (knots >= WINDOW // 2) & (knots + WINDOW // 2 <= n)
    valid, voiced = pitch["pitch_valid"], pitch["voiced"]
    if (valid.dtype != torch.bool or voiced.dtype != torch.bool or (valid & ~window_ok).any()
            or (voiced & ~valid).any() or (pitch["f0"][voiced] <= 0).any()):
        raise ValueError("invalid centered pitch mask or voiced Hz")
    # loss_v2.pitch_targets already pads exactly two left knots. Never shift it again.
    st = torch.zeros(frames)
    st[voiced] = 12 * torch.log2(pitch["f0"][voiced] / f_ref)
    log_rms = torch.zeros(frames)
    rms = pcm.unfold(0, WINDOW, HOP).norm(dim=-1) / math.sqrt(WINDOW)
    log_rms[window_ok] = rms.clamp_min(torch.finfo(rms.dtype).tiny).log()
    segment = torch.searchsorted(timing.cumsum(0), knots, right=True)
    speech = (segment % 2 == 1) & (segment < len(timing)-1)
    owner = torch.where(speech, (segment-1)//2, -1)
    energy_mask = speech & window_ok & (log_rms > math.log(torch.finfo(rms.dtype).tiny))
    energy = torch.zeros_like(log_rms)
    if energy_mask.any():
        energy[energy_mask] = log_rms[energy_mask] - log_rms[energy_mask].median()
    # A non-voiced knot or a silence interval always breaks a reliable delta.
    adjacent = voiced[1:] & voiced[:-1] & speech[1:] & speech[:-1]
    gap_count = (timing[2:-1:2] > 0).long().cumsum(0)
    before = torch.cat((gap_count.new_zeros(1), gap_count[:-1]))[owner.clamp_min(0)]
    adjacent &= before[1:] == before[:-1]
    return dict(**pitch, semitone=st, log_rms=log_rms, energy=energy, energy_mask=energy_mask,
                frame_owner=owner, delta_mask=torch.cat((torch.zeros(1, dtype=torch.bool), adjacent)))


def _prominence(inputs, duration, vowels, frames):
    """Vowel-nucleus proxy relative to the phrase, with all cues on shared support.

    Use the same IPA's typical duration when repeated, otherwise the local
    vowel median. Express pitch excursion in octaves and duration/RMS as log ratios.
    """
    owner = frames["frame_owner"]
    active = frames["energy_mask"]
    phrase, ipa = inputs["phrase"], inputs["tokens"][:, 0]
    frame_phrase = phrase[owner.clamp_min(0)]
    value, valid = torch.zeros_like(duration), torch.zeros_like(vowels)
    for p in phrase.unique():
        group = (phrase == p) & vowels
        local = active & (frame_phrase == p)
        reliable = local & frames["voiced"]
        if not reliable.any():
            continue
        baseline = frames["semitone"][reliable].median()
        level = frames["log_rms"][local].median()
        for j in torch.where(group)[0].tolist():
            support = reliable & (owner == j)
            if not support.any():
                continue
            peers = group & (ipa == ipa[j])
            reference = duration[peers if peers.sum() > 1 else group].median()
            excursion = (frames["semitone"][support] - baseline).abs().mean()
            value[j] = ((duration[j] / reference).log() + excursion / 12
                        + frames["log_rms"][support].mean() - level)
            valid[j] = True
    return value, valid


def extract_record(row, shard, frontend, *, f_ref, spread_st, cache_name="", source=None):
    """Extract one query by its original local index and packed offsets."""
    i, uid = row["local"], row["id"]
    if i < 0 or shard["ids"][i] != uid or shard["offsets"][i] != row["offsets"]:
        raise ValueError(f"{uid}: stale index or offsets")
    off = row["offsets"]
    a, b = off["pcm"], off["plan"]
    n, t = row["samples"], row["frames"]
    if min(a, b) < 0 or t != (n + HOP - 1) // HOP:
        raise ValueError(f"{uid}: bad sample/frame count")
    inputs = lexical_inputs(row["text"], row["body"], frontend, f_ref, spread_st)
    timing, gap, ratios, info = _alignment(shard["timelines"][i], frontend, n, inputs)
    pitch = {k: shard[k][b:b+t] for k in PITCH}
    pcm = shard["pcm"][a:a+n]
    if len(pcm) != n or len(pitch["f0"]) != t:
        raise ValueError(f"{uid}: short packed row")
    frames = _acoustics(pcm, pitch, timing, f_ref)
    duration = timing[1:-1:2].float() / FS
    vowels = torch.tensor([f["isVowel"] for f in frontend["flat"]], dtype=torch.bool)
    prominence, support = _prominence(inputs, duration, vowels, frames)
    phones = dict(duration=duration, pause=gap, pause_occurs=gap > 0,
                  log_pause=torch.where(gap > 0, gap, 1.).log(), child_proportions=ratios,
                  prominence=prominence, prominence_mask=support)
    tags = dict(source or {})
    for key in ("dataset", "target_sr", "source_sr"):
        if key in shard and key not in tags:
            tags[key] = shard[key][i]
    sr = source_rate(row, tags, cache_name)
    info.update(id=uid, split=row["split"], speaker=row["speaker"], body=row["body"],
                dataset=tags.get("dataset") or row.get("dataset") or cache_name,
                samples=n, source_sr=sr, profile_source=row.get("profile_source", "train_speaker"))
    return dict(inputs=inputs, phones=phones, frames=frames, timing=timing, metadata=info)


def _recording_keys(row):
    return {re.sub(r"(?:[._-](?:mic|crop|chunk|seg)[_-]?\d+)+$", "", Path(str(row[k])).stem.casefold())
            for k in ("id", "recording_id", "parent_id", "source_id", "path", "real_flac") if row.get(k)}


def _catalog_root(root, panels, allow_relaxed):
    meta = torch.load(root / "meta.pt", map_location="cpu", mmap=True, weights_only=True)
    config = meta["config"]
    if (meta["version"] not in (3, 5) or (meta["fs"], meta["hop"]) != (FS, HOP)
            or not config["disable_cavity"] or not config["no_cavity"]):
        raise ValueError(f"{root}: incompatible Stage 5 cache")
    if not (allow_relaxed or meta["gate_passed"]):
        raise ValueError(f"{root}: Stage 5 gate did not pass, requires explicit --allow-relaxed")
    path = root / "source_meta.json"
    source = json.loads(path.read_text()) if path.is_file() else {}
    audit = dict(root=str(root), version=meta["version"], manifest=meta.get("manifest"),
                 fs=FS, hop=HOP, config=config, gate_passed=meta["gate_passed"],
                 panel_excluded=meta.get("panel_excluded"), splits={})
    result = {}
    for split in ("train", "val"):
        rows = meta["index"][split]
        queries = list(meta["queries"][split])
        selected = set(queries)
        if len(selected) != len(queries) or any(i < 0 or i >= len(rows) for i in queries):
            raise ValueError(f"{root}: invalid {split} query indices")
        stats = meta["reference_stats"]["train"] if split == "train" else None
        refs = meta["references"][split]
        if stats is not None and stats.shape != (len(rows), 162):
            raise ValueError("need original Stage 5 training reference stats")
        entries, split_conflicts = [], []
        counts, mass = Counter(), Counter()
        for i in queries:
            r = rows[i]
            uid = r["id"]
            tag = source.get(uid, {})
            # The source manifest predates Stage 5 reassignment. Only cache
            # index/queries own the split; retain source disagreements for audit.
            if tag.get("split", split) != split:
                split_conflicts.append(uid)
            if (r["split"] != split or r["body"] not in BASE or text_key(r["text"]) in panels):
                raise ValueError(f"{uid}: split, body or panel conflict")
            if i not in refs or len(refs[i]) < 3:
                raise ValueError(f"{uid}: missing Stage 5 disjoint reference pool")
            if split == "val":
                for j in refs[i]:
                    if (j in selected or not 0 <= j < len(rows) or rows[j]["speaker"] != r["speaker"]
                            or text_key(rows[j]["text"]) in panels | {text_key(r["text"])}
                            or _recording_keys(r) & _recording_keys(rows[j])):
                        raise ValueError(f"{uid}: invalid validation enrollment")
            dataset = tag.get("dataset") or r.get("dataset") or root.name
            unit = dict(r, root=str(root), dataset=dataset, query_index=i,
                        source_sr=source_rate(r, tag, root.name))
            if stats is not None and stats[i, 161] > 0:
                unit["median_log2"] = float(stats[i, 160])
                if not math.isfinite(unit["median_log2"]):
                    raise ValueError(f"{uid}: invalid speaker statistics")
            entries.append(unit)
            counts[dataset] += 1
            mass[dataset] += r["samples"]
        result[split] = entries
        audit["splits"][split] = dict(index=len(rows), queries=dict(counts), samples=dict(mass),
                                      non_queries=len(rows)-len(queries),
                                      source_split_conflicts=split_conflicts)
    return result, audit


def _profile(ordered, omit=None):
    """Linear sample quantiles of clip log2 medians, without copying large leave-one-out pools."""
    size = len(ordered) - int(omit is not None)
    if size <= 0:
        raise ValueError("no disjoint training pitch support")
    def at(i):
        return ordered[i + int(omit is not None and i >= omit)][0]
    def q(p):
        x = p * (size-1)
        return at(int(x)) + (x % 1) * (at(math.ceil(x)) - at(int(x)))
    return 2 ** q(.5), 12 * (q(.9)-q(.1))


def load_catalog(roots, *, unseen, panels=None, allow_relaxed=False):
    """Keep original Stage 5 queries. Never estimate a profile from validation audio.

    'train_body' uses the corresponding train-only body pool for unseen voices.
    'require_speaker' fails if no train speaker is available. No F0 selection cuts.
    """
    if unseen not in ("train_body", "require_speaker"):
        raise ValueError("choose an explicit unseen-speaker policy")
    if panels is None:
        panels = blocked_texts()
    records = {"train": [], "val": []}
    receipts, sources, speaker_texts = [], set(), set()
    for root in roots:
        part, audit = _catalog_root(Path(root).resolve(), panels, allow_relaxed)
        receipts.append(audit)
        for split, entries in part.items():
            for r in entries:
                key = (r["dataset"], r["speaker"], text_key(r["text"]))
                keys = _recording_keys(r)
                if key in speaker_texts or keys & sources:
                    raise ValueError(f"{r['id']}: duplicate speaker prompt or sibling recording")
                speaker_texts.add(key)
                sources.update(keys)
                records[split].append(r)
    by_speaker, by_body = defaultdict(list), defaultdict(list)
    prompts = set()
    for r in records["train"]:
        prompts.add(text_key(r["text"]))
        if "median_log2" in r:
            pair = r.pop("median_log2"), r["id"]
            by_speaker[r["dataset"], r["speaker"]].append(pair)
            by_body[r["body"]].append(pair)
    index = {}
    for pool in by_speaker.values():
        pool.sort()
        index.update({uid: i for i, (_, uid) in enumerate(pool)})
    bodies = {b: _profile(sorted(pool)) for b, pool in by_body.items()}
    for split, rows in records.items():
        if not rows:
            raise ValueError(f"no {split} queries")
        for r in rows:
            key = (r["dataset"], r["speaker"])
            pool = by_speaker.get(key)
            if pool:
                center, spread = _profile(pool, index.get(r["id"]))
                source = "train_speaker"
            elif split == "val" and unseen == "train_body" and r["body"] in bodies:
                center, spread = bodies[r["body"]]
                source = "unseen_train_body"
            else:
                raise ValueError(f"{r['id']}: no train-only pitch center for {key}")
            r.update(f_ref=center, spread_st=spread, profile_source=source,
                     shared_text=split == "val" and text_key(r["text"]) in prompts)
    audit = dict(caches=receipts, unseen=unseen, body_profiles=bodies,
                 shared_val_texts=sum(r["shared_text"] for r in records["val"]),
                 profiles="disjoint train log2 clip medians, P50 and P90-P10",
                 panels=sorted(panels))
    return records, audit


class Stage5ProsodyDataset(Dataset):
    """Rows remain in query order. Workers retain only a bounded LRU of read-only mappings."""
    def __init__(self, rows, frontends, max_open=4):
        self.rows, self.frontends = rows, frontends
        self.max_open = max_open
        self._files = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["root"]) / row["shard"]
        if path not in self._files:
            self._files[path] = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
            if len(self._files) > self.max_open:
                self._files.popitem(last=False)
        self._files.move_to_end(path)
        record = extract_record(row, self._files[path], self.frontends[row["id"]],
                                f_ref=row["f_ref"], spread_st=row["spread_st"],
                                cache_name=Path(row["root"]).name)
        record["metadata"]["shared_text"] = row["shared_text"]
        return record


def collate_inputs(items):
    """Collate text-only model inputs. Safe to use directly with predict()."""
    result = {k: pad_sequence([r[k] for r in items], batch_first=True)
              for k in ("tokens", "phrase", "word", "syllable", "boundary")}
    for k in ("profile", "f_ref"):
        result[k] = torch.stack([r[k] for r in items])
    lengths = torch.tensor([len(r["tokens"]) for r in items])
    result["mask"] = torch.arange(int(lengths.max())) < lengths[:, None]
    return result


def collate_prosody(records):
    inputs = collate_inputs([r["inputs"] for r in records])
    targets = {k: pad_sequence([r[group][k] for r in records], batch_first=True,
                               padding_value=-1 if k == "frame_owner" else 0)
               for group in ("phones", "frames") for k in records[0][group]}
    # Keep the recording tail in the last slot even for padded utterances.
    timing = torch.zeros(len(records), 2 * inputs["mask"].size(1) + 2, dtype=torch.long)
    for i, r in enumerate(records):
        timing[i, :len(r["timing"])-1] = r["timing"][:-1]
        timing[i, -1] = r["timing"][-1]
    targets["timing"] = timing
    return dict(inputs=inputs, targets=targets, metadata=[r["metadata"] for r in records])


def synthetic_example(variant=0):
    """A packed Stage 5 fixture, including a stop, a diphthong and a zero gap."""
    long = variant % 2 == 0
    uid, body = f"smoke_{variant}", "male" if long else "female"
    words = ["pie", "tea", "go"] if long else ["pie", "tea"]
    text = " ".join(words) + ("?" if long else ".")
    ipa = ["p", "aɪ", "t", "i", "g", "oʊ"][:len(words)*2]
    ids = [19, 15, 21, 1, 24, 8]
    clause = 4 if long else 1
    segs, cats, flat, expanded, aligned = [], [], [], [], []
    phases, phones, edges = [], [], [0]
    def add(kind, idx, length):
        phases.append(kind)
        phones.append(idx)
        edges.append(edges[-1]+length)
    add("silence", -1, 1440)
    for i, name in enumerate(ipa):
        vowel, diph = bool(i % 2), len(name) == 2
        stress = int(vowel)
        segs.append(dict(ipa=name, wordEnd=vowel, stress=stress))
        flat.append(dict(isVowel=vowel, wordEnd=vowel, isDiph=diph, intonation=clause, stress=stress))
        cats.append([ids[i], 1 if vowel else 2, clause, stress, 0, 1])
        for j, child in enumerate(name):
            idx, a = len(expanded), edges[-1]
            if vowel:
                add("vowel", idx, [2400, 3600][j] if diph else 4560)
            else:
                add("closure", idx, 1440)
                add("release", idx, 720)
            aligned.append([a, edges[-1]])
            expanded.append(dict(ipa=child, kind="vowel" if vowel else "stop",
                                 t0=a/FS, t1=edges[-1]/FS))
        if vowel and i+1 < len(ipa):
            add("silence", -1, 3840 if i == 1 and long else 0)
    add("silence", -1, 1587)
    n = edges[-1]
    t = (n + HOP - 1)//HOP
    timeline = dict(segments=expanded, phase=phases, phone=phones, audio_samples=edges,
                    aligned_phones=aligned, mms_aligned=long,
                    plan_seconds=[x/FS for x in edges[:-1]] + [edges[-2]/FS + .3])
    offsets = dict(pcm=0, plan=0, ordinary=0, mel=0)
    dataset = "hifitts" if long else "libritts_r_clean"
    row = dict(id=uid, local=0, text=text, speaker=f"speaker_{variant}", body=body, split="train",
               samples=n, frames=t, offsets=offsets, dataset=dataset)
    front = dict(text=text, body=body, flat=flat, cat=cats, expanded=[s["ipa"] for s in expanded],
                 phrases=[dict(words=words, intonation=INTONATIONS[clause-1], segments=segs, pause=0.)])
    knots = torch.arange(t) * HOP
    valid = (knots >= 960) & (knots+960 <= n)
    voiced = torch.zeros(t, dtype=torch.bool)
    for j, kind in enumerate(phases):
        if kind == "vowel":
            voiced |= (knots >= edges[j]) & (knots < edges[j+1])
    voiced &= valid
    f = (155 if long else 215) + 16 * torch.sin(knots.float()/2400)
    lag = torch.round(FS/f).long()
    pcm = .05 * torch.sin(torch.arange(n) * (.02 + .001 * variant))
    shard = dict(ids=[uid], offsets=[offsets], timelines=[timeline], pcm=pcm,
                 pitch_valid=valid, voiced=voiced, f0=torch.where(valid, FS/lag, 0.),
                 lag=lag * valid, rho=voiced.float() * .9)
    return row, shard, front


def synthetic_batch(batch_size=2):
    if batch_size < 1:
        raise ValueError("empty batch")
    return collate_prosody([extract_record(*synthetic_example(i), f_ref=150. if i%2 == 0 else 210.,
                                           spread_st=5.) for i in range(batch_size)])
