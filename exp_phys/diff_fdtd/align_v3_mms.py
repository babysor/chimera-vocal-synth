#!/usr/bin/env python3
"""Build a no-cavity cache_v3 using batched CUDA MMS_FA and word-bounded phone DP.

One CUDA thread per visible device owns the model and resampler. CPU processes
own their daemons, waveforms, acoustic targets, DP and exclusive shard writes.
Only the 48 kHz batch and compact CTC results cross the CPU/GPU worker boundary.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np

if __package__:
    from . import align_v2 as v2
    from .prepare_vctk092_manifest import words
else:
    import align_v2 as v2
    from prepare_vctk092_manifest import words

FS, HOP, STEP, ROOT, torch = v2.FS, v2.HOP, v2.STEP, v2.ROOT, v2.torch
CACHE_VERSION = 3
SEXES = ("male", "female")


class AlignmentFailure(ValueError):
    """A recording-specific failure for which ordinary v2 alignment is valid."""


def word_spans(path, tokens, samples, blank=0):
    """Collapse CTC runs, checking each token, and return half-open word times in seconds."""
    path = np.asarray(path)
    if path.ndim != 1 or not len(path) or samples <= 0 or not tokens or not all(tokens):
        raise AlignmentFailure("empty CTC path or word")
    edges = np.r_[0, 1 + np.flatnonzero(path[1:] != path[:-1]), len(path)]
    active = path[edges[:-1]] != blank
    starts, ends = edges[:-1][active], edges[1:][active]
    expected = [t for word in tokens for t in word]
    if not np.array_equal(path[starts], expected):
        raise AlignmentFailure(f"CTC path differs from target ({len(starts)} vs {len(expected)} tokens)")
    scale = samples / (FS * len(path))
    offsets = np.cumsum([0] + list(map(len, tokens)))
    return [(float(starts[i] * scale), float(ends[j - 1] * scale))
            for i, j in zip(offsets, offsets[1:])]


def _transcript(text, encoded):
    """Preserve contractions. Reconcile hyphen/quote boundaries using the Rust words."""
    transcript = words(text)
    rust = [w for phrase in encoded["phrasesMeta"] for w in phrase["words"]]
    if len(rust) == len(transcript):
        return transcript
    lexical = ["".join(words(w)) for w in rust]
    if (all(lexical) and "".join(lexical).replace("'", "") ==
            "".join(transcript).replace("'", "")):
        return lexical
    raise AlignmentFailure(f"transcript has {len(transcript)} words, Rust has {len(rust)}")


def segment_words(segments, flat, n_words):
    """Map cached phones to lexical words. FlatSegMeta precedes diphthong expansion."""
    active = [i for i, seg in enumerate(segments) if not v2._silent(seg)]
    ends = []
    for phone in flat:
        if phone.get("isDiph"):
            ends.append(False)
        ends.append(phone["wordEnd"])
    if len(ends) == len(segments):
        ends = [ends[i] for i in active]
    if len(ends) != len(active) or not ends:
        raise AlignmentFailure(f"Rust expanded {len(ends)} phones for {len(active)} active segments")
    if sum(ends) != n_words or not ends[-1]:
        raise AlignmentFailure(f"Rust wordEnd count {sum(ends)} for {n_words} words, last={ends[-1]}")
    mapping = np.full(len(segments), -1, dtype=np.int64)
    mapping[active] = np.cumsum(ends) - ends
    return mapping


def _word_phases(segments, end, uid, mapping):
    kinds, phones, src = v2._phases(segments, end, uid)
    owners = np.where(phones < 0, -1, mapping[phones])
    # A CTC gap can occur even with adjacent planned phones. A zero-duration
    # source knot permits a pause there without stretching either word over it.
    gaps = 1 + np.flatnonzero((owners[1:] >= 0) & (owners[:-1] >= 0)
                              & (owners[1:] != owners[:-1]))
    if len(gaps):
        kinds = np.insert(np.asarray(kinds), gaps, "silence").tolist()
        phones = np.insert(phones, gaps, -1)
        src = np.insert(src, gaps, src[gaps])
        owners = np.insert(owners, gaps, -1)
    return kinds, phones, src, owners


def constrained_align_dp(energy, kinds, nominal_hops, owners, spans, word_slack_ms=30):
    """Banded form of v2.align_dp. Both outer edges must match each word ± slack.

    A single backtrack joins all words and free silences, so overlapping slack
    windows cannot assign audio twice. All interior phones use v2's 5 ms costs,
    log-duration penalty and bounds. Silence can consume zero or more hops.
    """
    e = np.asarray(energy, dtype=np.float64)
    nominal = np.asarray(nominal_hops, dtype=np.float64)
    owners = np.asarray(owners)
    n, count = len(e), len(kinds)
    if (e.shape != (n, 2) or not n or not np.isfinite(e).all()
            or nominal.shape != (count,) or not np.isfinite(nominal).all()
            or owners.shape != (count,) or np.any(nominal < 0)
            or np.any(nominal[np.array(kinds) != "silence"] <= 0)):
        raise ValueError("invalid acoustic DP input")
    lo = np.zeros(count + 1, dtype=int)
    hi = np.full(count + 1, n, dtype=int)
    hi[0], lo[-1] = 0, n
    if not len(spans) or not np.array_equal(np.unique(owners[owners >= 0]), np.arange(len(spans))):
        raise AlignmentFailure("word/phase coverage mismatch")
    slack = word_slack_ms / 1000.
    previous = 0.
    for w, (start, stop) in enumerate(spans):
        if not previous <= start < stop <= n * STEP / FS + 1e-8:
            raise AlignmentFailure(f"invalid CTC span at word {w}: {start}..{stop}")
        previous = stop
        idx = np.flatnonzero(owners == w)
        a, b = idx[0], idx[-1] + 1
        # Bound all interior knots too, keeping each DP row local to this word.
        lo[a:b+1] = np.maximum(lo[a:b+1], math.ceil((start - slack) * FS / STEP - 1e-8))
        hi[a:b+1] = np.minimum(hi[a:b+1], math.floor((stop + slack) * FS / STEP + 1e-8))
        hi[a] = min(hi[a], math.floor((start + slack) * FS / STEP + 1e-8))
        lo[b] = max(lo[b], math.ceil((stop - slack) * FS / STEP - 1e-8))
    prefix = {k: np.r_[0., ((e - center) ** 2).sum(1).cumsum()]
              for k, center in v2.CENTROIDS.items()}
    back = []
    prev = np.zeros(1)
    for j, (kind, d0) in enumerate(zip(kinds, nominal)):
        c = prefix[kind]
        base = prev - c[lo[j]:hi[j]+1]
        times = np.arange(lo[j + 1], hi[j + 1] + 1)
        if kind == "silence":
            best = np.minimum.accumulate(base)
            arg = np.maximum.accumulate(np.where(base == best, np.arange(len(base)), 0))
            limit = np.minimum(times - lo[j], len(base) - 1)
            pos = arg[limit.clip(min=0)]
            prev = np.where(limit >= 0, c[times] + base[pos], np.inf)
        else:
            lower = max(1, math.floor(.25 * d0))
            upper = min(n, math.ceil(4 * d0))
            d = np.arange(upper, lower - 1, -1)
            if not len(d):
                raise AlignmentFailure(f"infeasible duration at phase {j}")
            candidates = (times - lo[j])[:, None] - d
            costs = base[candidates.clip(0, len(base) - 1)] + np.log(d / d0) ** 2
            costs[(candidates < 0) | (candidates >= len(base))] = np.inf
            choice = costs.argmin(1)
            pos = times - d[choice] - lo[j]
            prev = c[times] + costs[np.arange(len(times)), choice]
        if not np.isfinite(prev).any():
            raise AlignmentFailure(f"no path at phase {j} ({kind}, word {owners[j]})")
        back.append(pos + lo[j])
    ends = np.empty(count + 1, np.int64)
    ends[-1] = n
    for j in reversed(range(count)):
        ends[j] = back[j][ends[j+1] - lo[j+1]]
    return ends


def warp_plan(plan, info, energy, samples, uid, flat, spans, word_slack_ms=30, failure=None):
    """Use one cached plan for constrained warping and the ordinary v2 fallback."""
    segments, end, raw = info["segments"], plan["end"], plan["features"]
    if (info["id"] != uid or plan["stem"] != uid or not math.isfinite(end)
            or not math.isclose(end, info["end"], abs_tol=1e-8, rel_tol=0.)
            or not math.isclose(plan["dt"], .01, abs_tol=1e-8)
            or raw.shape != (plan["n_frames"], 31) or len(raw) != math.ceil((end + v2.TAIL) / .01)
            or not np.isfinite(raw).all() or not np.all(raw[:, 30] == raw[0, 30])
            or len(energy) != (samples + STEP - 1) // STEP):
        raise ValueError(f"{uid}: inconsistent plan ID, geometry, rate or end")
    cats, final = v2._phone_data(segments, raw, uid)
    try:
        if failure or spans is None:
            raise AlignmentFailure(failure or "missing CTC spans")
        mapping = segment_words(segments, flat, len(spans))
        kinds, phones, src, owners = _word_phases(segments, end, uid, mapping)
        hops = constrained_align_dp(energy, kinds, np.diff(src) * (FS / STEP),
                                    owners, spans, word_slack_ms)
    except AlignmentFailure as exc:
        failure = str(exc)
        kinds, phones, src = v2._phases(segments, end, uid)
        hops = v2.align_dp(energy, kinds, np.diff(src) * (FS / STEP), uid)

    # Same inverse time map and recomputed categorical knots as v2.warp_plan.
    # v2 has no external-boundaries argument. Never interpolate phone labels.
    dst = np.minimum(hops * STEP, samples)
    if dst[0] or dst[-1] != samples or np.any(np.diff(dst) < (np.array(kinds) != "silence")):
        raise ValueError(f"{uid}: incomplete or collapsed phone")
    first = np.full(len(segments), samples, np.int64)
    last = np.zeros(len(segments), np.int64)
    use = phones >= 0
    np.minimum.at(first, phones[use], dst[:-1][use])
    np.maximum.at(last, phones[use], dst[1:][use])
    knots = np.arange(0, samples, HOP)
    j = np.searchsorted(dst, knots, side="right") - 1
    alpha = (knots - dst[j]) / (dst[j + 1] - dst[j])
    original = (src[j] + alpha * (src[j + 1] - src[j])) * 100
    lo = np.minimum(original.astype(int), len(raw) - 1)
    hi = np.minimum(lo + 1, len(raw) - 1)
    warped = np.zeros((len(knots), 31), np.float32)
    warped[:, :21] = raw[lo, :21] + (original - lo)[:, None] * (raw[hi, :21] - raw[lo, :21])
    on = np.array(kinds)[j] != "silence"
    i = phones[j[on]]
    dur = last[i] - first[i]
    warped[on, 21:26] = cats[i]
    warped[on, 26] = (knots[on] - first[i]) / dur
    warped[on, 27] = np.minimum(dur / FS, .5)
    warped[:, 28] = np.clip((knots - first[0]) / max(1, last[-1] - first[0]), 0., 1.)
    warped[on, 29] = (i == final[i]) | (knots[on] >= last[final[i]] - .15 * FS)
    warped[:, 30] = raw[0, 30]
    timeline = dict(segments=segments, phase=kinds, phone=phones.tolist(),
                    planned_voicing=[not v2._silent(s) and bool(cats[i, 2] == 0)
                                     for i, s in enumerate(segments)],
                    plan_seconds=src.tolist(), audio_samples=dst.tolist(),
                    aligned_phones=np.stack((first, last), 1).tolist(),
                    mms_aligned=failure is None)
    return warped, timeline, failure


def _ctc_batch(emission, lengths, samples, transcripts, tokenizer, forced_align):
    """One batched emission. torchaudio's CTC kernel requires B=1 per path."""
    results = [None] * len(samples)
    jobs, labels = [], []
    for i, (size, transcript) in enumerate(zip(lengths, transcripts)):
        if not transcript:
            results[i] = (None, "empty transcript")
            continue
        try:
            tokens = tokenizer(transcript)
        except KeyError as exc:
            results[i] = (None, f"unsupported MMS token {exc}")
            continue
        target = [t for word in tokens for t in word]
        required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if not target or required > size:
            results[i] = (None, f"CTC needs {required} frames, got {size}")
            continue
        jobs.append((i, size, tokens, len(labels), len(target)))
        labels.extend(target)

    targets = torch.tensor(labels, device=emission.device, dtype=torch.int32)
    paths, aligned = [], []
    for i, size, tokens, offset, width in jobs:
        try:
            path, _ = forced_align(emission[i:i+1, :size].contiguous(),
                                   targets[None, offset:offset+width], blank=0)
        except ValueError as exc:
            results[i] = (None, f"forced_align: {exc}")
            continue
        except RuntimeError as exc:
            # Only path infeasibility is recoverable. Missing CUDA kernels,
            # OOM and other operational failures must stop the build.
            if not any(s in str(exc).lower() for s in
                       ("targets length is too long", "no valid path", "no valid alignment")):
                raise
            results[i] = (None, f"forced_align: {exc}")
            continue
        if path.device != emission.device:
            raise RuntimeError("forced_align changed device")
        paths.append(path[0])
        aligned.append((i, size, tokens))
    if paths:
        packed = torch.cat(paths).cpu().numpy()
        offset = 0
        for i, size, tokens in aligned:
            try:
                results[i] = (word_spans(packed[offset:offset+size], tokens, samples[i]), None)
            except AlignmentFailure as exc:
                results[i] = (None, str(exc))
            offset += size
    return results


class MMSWorker:
    def __init__(self, rank, model, bundle):
        import torchaudio

        self.device = torch.device("cuda", rank)
        self.model = model.eval()
        self.resample = torchaudio.transforms.Resample(FS, 16000).to(self.device)
        self.tokenizer = bundle.get_tokenizer()
        self.align = torchaudio.functional.forced_align

    def __call__(self, audio, samples, transcripts):
        with torch.cuda.device(self.device), torch.inference_mode():
            x = audio.to(self.device, non_blocking=True)
            lengths = torch.tensor([(s + 2) // 3 for s in samples], device=self.device)
            x16 = self.resample(x)
            x16.masked_fill_(torch.arange(x16.size(1), device=self.device) >= lengths[:, None], 0.)
            emission, frames = self.model(x16, lengths)
            if emission.device != self.device or not torch.isfinite(emission).all():
                raise RuntimeError(f"bad MMS emission on {self.device}")
            return _ctc_batch(emission.float(), frames.tolist(), samples, transcripts,
                              self.tokenizer, self.align)


def _load_mms(gpus):
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    if bundle.sample_rate != 16000 or not hasattr(torchaudio.functional, "forced_align"):
        raise RuntimeError("need torchaudio MMS_FA at 16 kHz with CUDA forced_align")
    # MMS_FA uses torch.hub. Also recognize v2's eval_harness cache without
    # overriding a configured TORCH_HOME or HF_XET_HIGH_PERFORMANCE.
    legacy = Path(__file__).resolve().parents[2] / ".cache/torch/hub/checkpoints"
    options = {}
    if ("TORCH_HOME" not in os.environ and (legacy / "model.pt").is_file()
            and not (Path(torch.hub.get_dir()) / "checkpoints/model.pt").is_file()):
        options["dl_kwargs"] = {"model_dir": str(legacy)}
    model = bundle.get_model(with_star=False, **options).eval().to("cuda:0")
    models = (torch.nn.parallel.replicate(model, list(range(gpus)), detach=True)
              if gpus > 1 else [model])
    return [MMSWorker(rank, replica, bundle) for rank, replica in enumerate(models)]


def _init_cpu(binary, jobs):
    from eval_harness import ChimeraDaemon

    class NoCavityDaemon(ChimeraDaemon):
        def _call(self, payload):
            if payload["cmd"] == "plan_features":
                if any(set(job) != {"plan_id", "stem"} for job in payload["jobs"]):
                    raise ValueError("cached phone times require plans without replanning options")
                payload = dict(payload, disable_cavity=True)
            return super()._call(payload)

    global _daemon
    torch.set_num_threads(1)
    _daemon = NoCavityDaemon(bin_path=binary, jobs=jobs, no_cavity=True)
    Finalize(None, _daemon.close, exitpriority=10)


def _acoustics(x, lengths):
    """v2 features. Bound FFT scratch per process while preserving bucket geometry."""
    window = torch.hann_window(2048)
    bank = torch.as_tensor(v2.mel_matrix(), dtype=x.dtype)
    energies, mels, summaries = [], [], []
    tracks = defaultdict(list)
    for audio, size in zip(x.split(4), lengths.split(4)):
        energies.append(v2._envelopes(audio, size))
        targets = v2.pitch_targets(audio, size)
        power = torch.stft(audio, 2048, HOP, window=window, center=False,
                           return_complex=True).abs().square()
        mel = (power.transpose(1, 2) @ bank.T + 1e-5).log()
        valid = torch.arange(mel.size(1)) * HOP + 2048 <= size[:, None]
        summaries.append(v2.reference_stats(mel, valid, targets["f0"], targets["voiced"],
                                            targets["pitch_valid"]))
        mels.append(mel)
        for key, track in targets.items():
            tracks[key].append(track)
    return (torch.cat(energies).numpy(), {k: torch.cat(v) for k, v in tracks.items()},
            torch.cat(mels), torch.cat(summaries))


def _write_shard(dest, name, split, rows, pcm, samples, plans, infos, encoded, alignments,
                 features, gate_ids, slack_ms):
    started = time.monotonic()
    energy, targets, mel, stats = features
    packed = defaultdict(list)
    offsets = dict(pcm=0, plan=0, ordinary=0, mel=0)
    index, timelines, failures = [], [], {}
    for i, row in enumerate(rows):
        uid, s = row["id"], samples[i]
        raw = plans[uid]
        if raw["is_female"] != (row["body"] == "female"):
            raise ValueError(f"{uid}: gender does not match daemon plan")
        spans, error = alignments[i]
        plan, timeline, failure = warp_plan(
            raw, infos[uid], energy[i, :(s + STEP - 1) // STEP], s, uid,
            encoded[uid]["flat"], spans, slack_ms, error)
        if failure is not None:
            failures[uid] = failure
        f, r = len(plan), 1 + (s - 2048) // HOP
        timelines.append(timeline)
        entry = dict(row, path=str(row["path"]), shard=name, split=split, local=i,
                     samples=s, frames=f, ordinary_frames=len(raw["features"]), mel_frames=r,
                     offsets=offsets.copy(), voiced_support=bool(stats[i, -1] > 0))
        parts = dict(pcm=pcm[i, :s], plan=torch.from_numpy(plan),
                     ordinary=torch.from_numpy(raw["features"]), mel=mel[i, :r])
        for key, tensor in parts.items():
            packed[key].append(tensor)
            offsets[key] += len(tensor)
        for key, tensor in targets.items():
            packed[key].append(tensor[i, :f])
        if uid in gate_ids:
            entry["gate"] = v2._gate_clip(plan, timeline, s, packed["voiced"][-1].numpy(),
                                          packed["pitch_valid"][-1].numpy())
        index.append(entry)
    data = {k: torch.cat(v) for k, v in packed.items()}
    for key in ("plan", "mel", "f0", "rho"):
        if not torch.isfinite(data[key]).all():
            raise ValueError(f"non-finite {key} in {name}")
    if not torch.isfinite(stats).all():
        raise ValueError(f"non-finite reference stats in {name}")
    totals = None
    if split == "train":
        z = data["plan"].double()
        totals = torch.stack((z.sum(0), z.square().sum(0)))
    writing = time.monotonic()
    v2._save_new(dict(data, ids=[r["id"] for r in index],
                      offsets=[r["offsets"] for r in index], timelines=timelines), dest / name)
    timings = dict(dp_s=writing - started, write_s=time.monotonic() - writing,
                   mms_ok=len(index) - len(failures), mms_total=len(index))
    return index, stats, totals, failures, timings


def _cpu_batch(connection, args, split, batch, shards, gate_ids):
    """Prefetch up to two length buckets. The parent serves the other pipe end."""
    from p2_motor_model import extract_plan_features_daemon

    with torch.inference_mode():
        before = time.monotonic()
        audio = {r["id"]: torch.from_numpy(v2._read_audio(r)) for r in batch}
        if min(map(len, audio.values())) < 2048:
            raise ValueError("incomplete reference Mel window")
        batch.sort(key=lambda row: len(audio[row["id"]]))
        decoded = time.monotonic()
        # cached_plan_info has timings but no word IDs. Get lexical boundaries
        # from the same G2P frontend, never use its independent timings.
        items = [dict(text=r["text"], body=r["body"]) for r in batch]
        details = _daemon._call({"cmd": "encode_features", "items": items})["items"]
        if len(details) != len(batch):
            raise ValueError("incomplete daemon encode_features response")
        encoded = {r["id"]: item for r, item in zip(batch, details)}
        encoded_at = time.monotonic()
        buckets, errors = [], {}
        for j, (_, name) in enumerate(shards):
            rows = batch[j*args.mms_batch:(j+1)*args.mms_batch]
            wav = [audio[row["id"]] for row in rows]
            pcm = torch.nn.utils.rnn.pad_sequence(wav, batch_first=True)
            samples = list(map(len, wav))
            transcripts = []
            for row in rows:
                try:
                    transcripts.append(_transcript(row["text"], encoded[row["id"]]))
                except AlignmentFailure as exc:
                    errors[row["id"]] = str(exc)
                    transcripts.append([])
            connection.send((samples, transcripts))
            connection.send_bytes(pcm.numpy())
            buckets.append((name, rows, pcm, samples))
        queued = time.monotonic()
        plans = extract_plan_features_daemon(_daemon, batch, {})
        infos = _daemon.get_cached_plan_info(batch)
        if set(plans) != audio.keys() or set(infos) != audio.keys():
            raise ValueError("daemon plan ID coverage mismatch")
        planned = time.monotonic()
        results = []
        for name, rows, pcm, samples in buckets:
            start = time.monotonic()
            features = _acoustics(pcm, torch.tensor(samples))
            ready = time.monotonic()
            alignments, gpu_s = connection.recv()
            wait_s = time.monotonic() - ready
            for i, row in enumerate(rows):
                if row["id"] in errors:
                    alignments[i] = None, errors[row["id"]]
            result = _write_shard(args.cache_dir, name, split, rows, pcm, samples, plans, infos,
                                  encoded, alignments, features, gate_ids, args.word_slack_ms)
            result[-1].update(fft_s=ready - start, mms_s=gpu_s, mms_wait_s=wait_s)
            results.append(result)
        results[0][-1].update(decode_s=decoded - before, queue_s=queued - encoded_at,
                              daemon_s=(encoded_at - decoded) + (planned - queued))
        return results


def _cpu_loop(pipe, args, gate_ids):
    """Reuse one private pipe and daemon. Never pass CUDA state or tensor handles."""
    with pipe:
        try:
            _init_cpu(args.bin.resolve(), args.jobs)
            while True:
                try:
                    split, batch, shards = pipe.recv()
                except EOFError:
                    return
                results = _cpu_batch(pipe, args, split, batch, shards, gate_ids)
                pipe.send([(rows, stats.numpy(), None if sums is None else sums.numpy(), errors, times)
                           for rows, stats, sums, errors, times in results])
        except Exception:
            try:
                pipe.send(traceback.format_exc())
            except (BrokenPipeError, ConnectionResetError):
                pass  # Parent already failed and closed the pipe.


@contextmanager
def _cpu_process(args, gate_ids):
    # Spawn independent CPU workers without inheriting the parent's CUDA context.
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_cpu_loop, args=(child, args, gate_ids))
    with child:
        process.start()
    try:
        yield parent
    finally:
        parent.close()
        process.join()
        process.close()


def _timed_gpu(worker, inputs):
    started = time.monotonic()
    aligned = worker(*inputs)
    return aligned, time.monotonic() - started


def _dispatch(pipe, gpu, models, split, batch, shards):
    def receive():
        result = pipe.recv()
        if isinstance(result, str):
            raise RuntimeError(f"CPU worker failed in {shards}:\n{result}")
        return result

    pipe.send((split, batch, shards))
    pending = []
    for rank, _ in shards:
        samples, transcripts = receive()
        # Receive PCM directly into the transfer buffer, off the CUDA thread.
        audio = torch.empty((len(samples), max(samples)), dtype=torch.float32,
                            pin_memory=torch.cuda.is_available())
        if pipe.recv_bytes_into(audio.view(-1).numpy()) != audio.nbytes:
            raise ValueError("incomplete audio transfer from CPU worker")
        pending.append(gpu[rank].submit(_timed_gpu, models[rank], (audio, samples, transcripts)))
    for future in pending:
        pipe.send(future.result())
    return [(rows, torch.from_numpy(stats), None if sums is None else torch.from_numpy(sums),
             errors, times) for rows, stats, sums, errors, times in receive()]


def _smoke_rows(rows, count):
    """Keep same-speaker groups together for K=3 and interleave both sexes."""
    if not 0 <= count <= len(rows):
        raise ValueError(f"cannot select {count} smoke clips from {len(rows)} recordings")
    pools = []
    for sex in SEXES:
        group = defaultdict(list)
        for row in rows:
            if row["body"] == sex:
                group[row["speaker"]].append(row)
        pools.append(iter(r for speaker in group.values() for r in speaker))
    result = []
    while len(result) < count:
        for pool in pools:
            row = next(pool, None)
            if row is not None:
                result.append(row)
                if len(result) == count:
                    break
    return result


def _select(args):
    splits, excluded = v2.read_manifest(args.manifest, max_train=sys.maxsize, max_val=sys.maxsize,
                                        seed=args.seed)
    panels = v2.blocked_texts()
    if {r["speaker"] for r in splits["train"]} & {r["speaker"] for r in splits["val"]}:
        raise ValueError("train/validation speaker overlap")
    seen, sources = set(), set()
    for rows in splits.values():
        for row in rows:
            prompt = row["speaker"], v2.text_key(row["text"])
            keys = v2.recording_keys(row)
            if prompt[1] in panels or prompt in seen or keys & sources:
                raise ValueError(f"{row['id']}: panel, repeated speaker prompt or sibling recording")
            seen.add(prompt)
            sources.update(keys)
    smoke = args.max_clips is not None and args.max_clips < sum(map(len, splits.values()))
    if smoke:
        n = args.max_clips
        nv = max(n - len(splits["train"]), min(n // 2, 64, len(splits["val"])))
        splits = dict(train=_smoke_rows(splits["train"], n - nv),
                      val=_smoke_rows(splits["val"], nv))
    rng = random.Random(args.seed)
    gate_ids = set()
    for sex in SEXES:
        candidates = [r["id"] for r in splits["val"] if r["body"] == sex]
        if len(candidates) < 32:
            if smoke:
                gate_ids.clear()
                break
            raise ValueError(f"need 32 {sex} validation clips for the onset gate")
        gate_ids.update(rng.sample(candidates, 32))
    return splits, excluded, panels, gate_ids, smoke


def _references(meta, panels, smoke):
    """v2 enrollment order, using the source/prompt uniqueness checked once in _select."""
    rng = random.Random(meta["seed"])
    meta["speakers"], meta["references"], meta["queries"] = {}, {}, {}
    missing = []
    enrolled = 0
    for split, rows in meta["index"].items():
        groups = defaultdict(list)
        texts = [v2.text_key(row["text"]) for row in rows]
        freq = Counter(texts)
        for i, row in enumerate(rows):
            groups[row["speaker"]].append(i)
        refs = {}
        for speaker, indices in groups.items():
            possible = [i for i in indices if rows[i]["voiced_support"]]
            rng.shuffle(possible)
            if split == "train":
                # Every eligible clip is its own prompt group. Avoid re-parsing
                # paths and normalizing the same text for every ordered pair.
                choices = [[j] for j in possible]
                for i in indices:
                    pool = [group for group in choices if group[0] != i]
                    if len(pool) < 3:
                        missing.append(rows[i]["id"])
                    else:
                        refs[i] = pool
            else:
                enrollment = [i for i in possible if freq[texts[i]] == 1][:3]
                if len(enrollment) != 3 or len(indices) <= 3:
                    missing.append(speaker)
                    continue
                enrolled += 3
                for i in indices:
                    if i not in enrollment:
                        v2.assert_disjoint_refs(rows[i], [rows[j] for j in enrollment], panels)
                        refs[i] = enrollment
        meta["speakers"][split] = dict(groups)
        meta["references"][split] = refs
        meta["queries"][split] = sorted(refs)
    if missing and not smoke:
        raise ValueError(f"missing disjoint K=3 enrollment for {len(missing)} entries: {missing[:10]}")
    return enrolled, missing


def _metadata(args, counts, excluded, gpus, smoke):
    return dict(version=CACHE_VERSION, fs=FS, hop=HOP, seed=args.seed,
                manifest=str(args.manifest), binary=str(args.bin.resolve()),
                panel_excluded=excluded, counts=counts, index={}, reference_stats={},
                config=dict(no_cavity=True, disable_cavity=True, plan_config={}, tail=v2.TAIL,
                            step=STEP, daemon_batch=2 * args.mms_batch, bucket=args.mms_batch,
                            gpus=gpus, jobs=args.jobs, workers=args.workers,
                            pitch_mask="complete 1920 centered at 480*f", k=3,
                            mms_batch=args.mms_batch, word_slack_ms=args.word_slack_ms,
                            min_mms_rate=args.min_mms_rate, allow_low_mms=args.allow_low_mms,
                            smoke=smoke, max_clips=args.max_clips))


def _finalize(meta, splits, panels, results, started):
    by_id, failures, timings = {}, {}, Counter()
    totals = torch.zeros(2, 31, dtype=torch.float64)
    for index, stats, sums, errors, times in results:
        for row, stat in zip(index, stats):
            if row["id"] in by_id:
                raise ValueError(f"duplicate output {row['id']}")
            by_id[row["id"]] = row, stat
        if sums is not None:
            totals.add_(sums)
        failures.update(errors)
        timings.update(times)
    if set(by_id) != {r["id"] for rows in splits.values() for r in rows}:
        raise ValueError("incomplete cache ID coverage")
    for split, rows in splits.items():
        meta["index"][split] = [by_id[r["id"]][0] for r in rows]
        stats = [by_id[r["id"]][1] for r in rows]
        meta["reference_stats"][split] = torch.stack(stats) if stats else torch.empty(0, 162)
    frames = sum(r["frames"] for r in meta["index"]["train"])
    mean = totals[0] / frames
    meta["feat_mean"] = mean.float()
    meta["feat_std"] = (totals[1] / frames - mean.square()).clamp_min(0.).sqrt().float()
    refs = meta["reference_stats"]["train"].double()
    refs = refs[refs[:, -1] > 0]
    if not len(refs):
        raise ValueError("no voiced training reference support")
    meta["ref_mean"] = refs.mean(0).float()
    meta["ref_std"] = refs.std(0, unbiased=False).float()
    cfg = meta["config"]
    enrolled, missing = _references(meta, panels, cfg["smoke"])
    val = meta["index"]["val"]
    if cfg["smoke"] and not any("gate" in r for r in val):
        meta["gate"] = {sex: dict(scores={}, improvement=None, passed=False, ids=[]) for sex in SEXES}
    else:
        meta["gate"] = v2.gate_summary(val)
    rate = (len(by_id) - len(failures)) / len(by_id)
    mms_passed = rate >= cfg["min_mms_rate"]
    meta["gate_passed"] = (not cfg["smoke"] and (mms_passed or cfg["allow_low_mms"])
                           and all(v["passed"] for v in meta["gate"].values()))
    meta["audit"] = dict(worker_seconds=dict(timings), elapsed_s=time.monotonic() - started,
                         enrolled_val=enrolled, val_queries=len(meta["queries"]["val"]),
                         panel_overlap=0, mms_aligned_rate=rate, mms_gate_passed=mms_passed,
                         mms_fallbacks=failures, missing_enrollment=missing)
    return meta


def _publish(meta, dest, enforce_gate):
    tmp = dest / "meta.pt.tmp"
    v2._save_new(meta, tmp)
    tmp.replace(dest / "meta.pt")
    audit, cfg = meta["audit"], meta["config"]
    print(json.dumps(dict(cache=str(dest), counts=meta["counts"], smoke=cfg["smoke"],
                          gate_passed=meta["gate_passed"], mms_fallbacks=len(audit["mms_fallbacks"]),
                          missing_enrollment=len(audit["missing_enrollment"]),
                          mms_aligned_rate=audit["mms_aligned_rate"], elapsed_s=audit["elapsed_s"],
                          worker_seconds=audit["worker_seconds"])), flush=True)
    if not cfg["smoke"] and not audit["mms_gate_passed"] and not cfg["allow_low_mms"]:
        raise SystemExit(f"MMS rate {audit['mms_aligned_rate']:.2%} below {cfg['min_mms_rate']:.2%}. "
                         "Cache marked ineligible. See audit.mms_fallbacks in meta.pt")
    if enforce_gate and not meta["gate_passed"]:
        raise SystemExit("alignment gate failed or incomplete, cache marked ineligible")


def _batches(splits, width, gpus):
    seq = 0
    for split, rows in splits.items():
        for start in range(0, len(rows), 2 * width):
            batch = rows[start:start + 2 * width]
            shards = []
            for _ in range(0, len(batch), width):
                shard, slot = divmod(seq, gpus)
                rank = (slot + shard) % gpus
                shards.append((rank, f"{split}_{rank}_{shard:04d}.pt"))
                seq += 1
            yield split, batch, shards


def _stream(args, batches, models, gate_ids, total):
    started = time.monotonic()
    complete = aligned = 0
    results = [None] * len(batches)
    # Only one daemon batch per CPU worker can be in flight. The next idle
    # process takes the next batch, independent of clip lengths on other ranks.
    with ExitStack() as stack:
        pipes = [stack.enter_context(_cpu_process(args, gate_ids)) for _ in range(args.workers)]
        gpu = [stack.enter_context(ThreadPoolExecutor(1)) for _ in models]
        bridge = stack.enter_context(ThreadPoolExecutor(args.workers))
        jobs = {}
        queue = iter(enumerate(batches))

        def submit(pipe):
            task = next(queue, None)
            if task is not None:
                i, batch = task
                jobs[bridge.submit(_dispatch, pipe, gpu, models, *batch)] = i, pipe

        for pipe in pipes:
            submit(pipe)
        while jobs:
            for future in wait(jobs, return_when=FIRST_COMPLETED).done:
                i, pipe = jobs.pop(future)
                results[i] = future.result()
                submit(pipe)
                for rows, _, _, errors, times in results[i]:
                    complete += len(rows)
                    aligned += len(rows) - len(errors)
                    rate = complete / (time.monotonic() - started)
                    print(f"{rows[0]['shard']} {complete}/{total}  {rate:.1f} clips/s  "
                          f"ETA {(total-complete)/rate:.1f}s  mms_ok={aligned/complete:.2%}  "
                          f"gpu={times['mms_s']:.2f}s fft={times['fft_s']:.2f}s "
                          f"dp={times['dp_s']:.2f}s write={times['write_s']:.2f}s", flush=True)
    # Aggregate in stable shard order regardless of scheduling.
    return [result for pair in results for result in pair]


def build_cache(args):
    import fcntl

    started = time.monotonic()
    if torch is None or not torch.cuda.is_available() or not torch.cuda.device_count():
        raise RuntimeError("MMS_FA alignment requires CUDA PyTorch and visible GPUs")
    if not args.bin.is_file():
        raise FileNotFoundError(args.bin)
    torch.set_num_threads(1)
    gpus = torch.cuda.device_count()
    splits, excluded, panels, gate_ids, smoke = _select(args)
    counts = {k: len(v) for k, v in splits.items()}
    total = sum(counts.values())
    if smoke:
        # Exercise every visible device even with fewer than one full batch each.
        args.mms_batch = min(args.mms_batch, max(1, total // gpus))
    batches = list(_batches(splits, args.mms_batch, gpus))
    if args.workers is None:
        cpus = len(os.sched_getaffinity(0))
        args.workers = max(1, min(8 * gpus, (cpus - gpus) // (args.jobs + 1)))
    args.workers = min(args.workers, len(batches))
    meta = _metadata(args, counts, excluded, gpus, smoke)
    print(json.dumps(dict(selected=counts, panel_excluded=excluded, **meta["config"])), flush=True)
    dest = args.cache_dir
    dest.mkdir(exist_ok=True, parents=True)
    directory = os.open(dest, os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if next(dest.glob("*.pt"), None) is not None or (dest / "meta.pt.tmp").exists():
            raise FileExistsError(f"use a fresh cache directory, found existing data in {dest}")
        print(f"loading MMS_FA on {gpus} visible GPUs", flush=True)
        models = _load_mms(gpus)
        print(f"MMS_FA ready in {time.monotonic()-started:.1f}s, starting CPU workers", flush=True)
        results = _stream(args, batches, models, gate_ids, total)
        print("building enrollment index and alignment gate", flush=True)
        _finalize(meta, splits, panels, results, started)
        _publish(meta, dest, args.enforce_gate)
    finally:
        os.close(directory)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "data_vctk092/manifest.json")
    p.add_argument("--bin", type=Path, default=ROOT / "target/release/chimera_v8_trace")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, help="CPU processes, each with a persistent daemon")
    p.add_argument("--jobs", type=int, default=4, help="Rust jobs per daemon")
    p.add_argument("--mms-batch", type=int, default=32)
    p.add_argument("--word-slack-ms", type=float, default=30.)
    p.add_argument("--min-mms-rate", type=float, default=.95)
    p.add_argument("--allow-low-mms", action="store_true")
    p.add_argument("--enforce-gate", action="store_true", help="also exit nonzero on a failed v2 onset gate")
    p.add_argument("--max-clips", type=int, help="limit total clips for a separate, ineligible smoke cache")
    args = p.parse_args(argv)
    if (min(args.mms_batch, args.jobs) < 1 or (args.max_clips is not None and args.max_clips < 1)
            or (args.workers is not None and args.workers < 1)
            or not 0 <= args.min_mms_rate <= 1 or not math.isfinite(args.word_slack_ms)
            or args.word_slack_ms < 0):
        p.error("invalid process count, batch size, clip count, slack or minimum MMS rate")
    build_cache(args)


if __name__ == "__main__":
    main()
