"""Frozen lexical features on 5 ms motor knots, including inverse-DP crops."""
import json
import zlib

import torch

from exp_phys.prosody_v6.text_encoder_v2 import TextCache, TEXT_DIM


def align_words(features, spans, frames, *, start=0, clock=48000):
    """Half-open word spans in 'clock' units. No token is extended into a pause."""
    result = torch.zeros(frames, TEXT_DIM)
    if features is None:
        return result
    spans = torch.as_tensor(spans, dtype=torch.float64)
    if (features.shape != (len(spans), TEXT_DIM) or not len(spans) or spans.shape[1:]!=(2,)
            or not torch.isfinite(features).all() or not torch.isfinite(spans).all()
            or (spans[:,1]<spans[:,0]).any() or (spans[1:,0]<spans[:-1,1]).any()):
        raise ValueError("invalid or mismatched word features and timing")
    t = (torch.arange(frames, dtype=torch.float64)+start)*(clock/200)
    idx = torch.searchsorted(spans[:,1].contiguous(),t,right=True).clamp_max(len(spans)-1)
    live = (spans[idx,0]<=t)&(t<spans[idx,1])
    result[live] = features.detach().float()[idx[live]]
    return result


def _word_spans(timeline, frontend, ordinary):
    # Same unexpanded parents and one/two-child rule as dataset_prosody._alignment.
    active = [i for i,s in enumerate(timeline["segments"])
              if s["kind"] not in ("silence","pause","sil") and s["ipa"] not in ("","_")]
    if ordinary:
        starts, ends = {}, {}
        for j,i in enumerate(timeline["phone"]):
            starts.setdefault(i,timeline["plan_seconds"][j])
            ends[i] = timeline["plan_seconds"][j+1]
    else:
        starts, ends = zip(*timeline["aligned_phones"])
    spans, first, cursor = [], None, 0
    for phone in frontend["flat"]:
        if first is None:
            first = starts[active[cursor]]
        cursor += 1+int(phone["isDiph"])
        if phone["wordEnd"]:
            spans.append((first,ends[active[cursor-1]]))
            first = None
    if first is not None or cursor!=len(active):
        raise ValueError("frontend and timeline phone inventories disagree")
    return spans


def clip_text(cache, row, data, index, frames, *, start=0, ordinary=False):
    uid = row["id"]
    if cache is None or uid not in cache.features:
        return align_words(None,None,frames)
    key = "plan_word_timings" if ordinary else "word_timings"
    if key in row:  # Explicit word start/end in seconds.
        spans, clock = row[key], 1
    else:
        tl = data["timelines"][index]
        if key in tl:
            spans, clock = tl[key], 1
        else:
            front = (cache.frontends or {}).get(uid)
            if isinstance(front, bytes):
                front = json.loads(zlib.decompress(front))
            if not front:
                raise ValueError(f"{uid} has features but lacks lexical timing or frontend")
            spans, clock = _word_spans(tl,front,ordinary), 1 if ordinary else 48000
    return align_words(cache[uid],spans,frames,start=start,clock=clock)

