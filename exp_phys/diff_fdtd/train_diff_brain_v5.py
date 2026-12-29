#!/usr/bin/env python3
"""Stage 5. Run with --smoke-test or torchrun --standalone --nproc_per_node=4 ... --train."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
if sys.path[0] != str(HERE):
    sys.path.insert(0, str(HERE))
import loss_v4 as loss
from build_base_phys_sidecar_v5 import (BIN, CONFIG, DIAG, HOP_OUT, HZ, PANEL, ROOT, SCHEMA, SIDECAR,
    cache_meta, cache_roots, gate, step0, unpack_controls_v5, validate_sidecar, w)
from diff_motor_brain_v5 import (BRAIN_SCHEMA_V51, BRAIN_SCHEMA_V52, Planner, make_noise_v4,
    migrate_v51_to_v52_state, parity_test, propagate, smoothness_loss_v5, upsample_plan,
    validate_retarget_f0_clamp)
from eval_brain_v5_dev16 import Dev16, Scorer, TRACE_DIR, pad_mels, ref_mel, score
from physical_speaker_encoder import assert_disjoint_refs, text_key
from train_diff_brain import _Run, _learning_rate, blocked_texts

PITCH = ("f0", "voiced", "pitch_valid", "lag", "rho")
PAIRED_KEY = "paired_modern_32"


def _source_meta(root):
    path = root / "source_meta.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _filter_train(root, meta, exclude_datasets=(), rank=0, *, male_f0_min=0., male_f0_max=0.,
                  female_f0_min=0., female_f0_max=0.):
    """Keep original row indices. Both domain samplers start from these queries."""
    excluded = {name.casefold() for name in exclude_datasets}
    rows = meta["index"]["train"]
    source = meta["source_meta"]
    default = "VCTK" if root.name == "cache_v3" else root.name
    blocked = {i for i, row in enumerate(rows)
               if (source.get(row["id"], {}).get("dataset") or row.get("dataset")
                   or default).casefold() in excluded}
    bounds = dict(male=(male_f0_min, male_f0_max), female=(female_f0_min, female_f0_max))
    outliers = Counter()
    if any(lo or hi for lo, hi in bounds.values()):
        stats = meta["reference_stats"]["train"]
        for i, row in enumerate(rows):
            sex = row["body"]
            lo, hi = bounds[sex]
            if not (lo or hi):
                continue
            hz = float(2.0 ** float(stats[i, 160]))
            if not math.isfinite(hz) or (lo and hz < lo) or (hi and hz > hi):
                blocked.add(i)
                outliers[sex] += 1
    queries = meta["queries"]["train"]
    pools = meta["references"]["train"]
    kept, short, removed = [], 0, 0
    if blocked:
        for i in blocked:
            pools.pop(i, None)
        for i, pool in pools.items():
            # Each group represents one distinct enrollment prompt.
            groups = []
            for group in pool:
                refs = [j for j in group if j not in blocked]
                removed += len(group) - len(refs)
                if refs:
                    groups.append(refs)
            pools[i] = groups
    for i in queries:
        if i in blocked:
            continue
        if len(pools[i]) < 3:
            short += 1
            del pools[i]
            continue
        kept.append(i)
    meta["queries"]["train"] = kept
    if rank == 0:
        total = Counter(rows[i]["body"] for i in queries)
        counts = Counter(rows[i]["body"] for i in kept)
        summary = " ".join(f"{sex}:kept={counts[sex]},excluded={total[sex]-counts[sex]},"
                           f"f0_outliers={outliers[sex]}" for sex in bounds)
        print(f"[train_filter] {root}: kept {len(kept)}/{len(queries)}, "
              f"excluded={len(queries) - len(kept) - short} refs_removed={removed} "
              f"insufficient_refs={short} {summary}", flush=True)
    if not kept:
        raise ValueError(f"{root}: no eligible train queries after dataset and F0 filtering")


def _metadata(root, panels, allow_relaxed=False, *, exclude_datasets=(), rank=0,
              male_f0_min=0., male_f0_max=0., female_f0_min=0., female_f0_max=0.):
    meta = cache_meta(root)
    cfg = meta["config"]
    if not (cfg["disable_cavity"] and cfg["no_cavity"] and (meta["gate_passed"] or allow_relaxed)):
        raise ValueError(f"{root}: require gated no-cavity cache")
    train, val = (meta["index"][s] for s in ("train", "val"))
    if ({r["speaker"] for r in train} & {r["speaker"] for r in val}
            or any(text_key(r["text"]) in panels for rows in (train, val) for r in rows)):
        raise ValueError(f"{root}: speaker or panel leakage")
    meta["source_meta"] = _source_meta(root)
    if exclude_datasets or max(male_f0_min, male_f0_max, female_f0_min, female_f0_max) > 0:
        _filter_train(root, meta, exclude_datasets, rank, male_f0_min=male_f0_min, male_f0_max=male_f0_max,
                      female_f0_min=female_f0_min, female_f0_max=female_f0_max)
    return meta


class Clips:
    """Per-worker mmap views. References and query indices are local to one corpus."""

    def __init__(self, roots, metas, split, cfg, panels, crop_frames=0):
        self.roots, self.split, self.cfg = roots, split, cfg
        self.panels, self.crop = panels, crop_frames
        self.rows = [m["index"][split] for m in metas]
        self.refs = [m["references"][split] for m in metas]
        self.stats = [m["reference_stats"][split] for m in metas]
        self.shards, self.sidecars = {}, {}
        self.source_meta = [m["source_meta"] if "source_meta" in m else _source_meta(r)
                            for r, m in zip(roots, metas)]

    def _data(self, corpus, row):
        name = row["shard"]
        key = corpus, name
        if key not in self.shards:
            self.shards[key] = torch.load(self.roots[corpus] / name, map_location="cpu",
                                           mmap=True, weights_only=True)
        data = self.shards[key]
        if data["ids"][row["local"]] != row["id"]:
            raise ValueError(f"wrong cache offset for {row['id']}")
        return data

    def __getitem__(self, request):
        ci, idx, ordinary, seed = request
        rng = random.Random(seed)
        rows = self.rows[ci]
        row = rows[idx]
        data = self._data(ci, row)
        key = ci, row["shard"]
        if key not in self.sidecars:
            sc = torch.load(self.roots[ci] / SIDECAR / row["shard"], map_location="cpu",
                            weights_only=True, mmap=True)
            validate_sidecar(sc, data["ids"], self.cfg)
            self.sidecars[key] = sc
        sc, j = self.sidecars[key], row["local"]
        if row["body"] != sc["sex"][j]:
            raise ValueError(f"sidecar voice mismatch for {row['id']}")
        pool = self.refs[ci][idx]
        refs = [rng.choice(g) for g in rng.sample(pool, 3)] if self.split == "train" else pool
        assert_disjoint_refs(row, [rows[i] for i in refs], self.panels)
        src_row = self.source_meta[ci].get(row["id"], {})
        def tag(key, default):
            if key in src_row:
                return src_row[key]
            if key in row:
                return row[key]
            return data[key][j] if key in data else default
        rate = int(tag("target_sr", 48000))
        if rate not in (24000, 48000):
            raise ValueError(f"{row['id']}: unsupported target_sr {rate}")
        dataset = tag("dataset", "VCTK" if self.roots[ci].name == "cache_v3" else self.roots[ci].name)
        item = dict(id=row["id"], text=row["text"], is_female=row["body"] == "female",
                    dataset=dataset, target_sr=rate,
                    refs=self.stats[ci][list(refs)],
                    mels=[ref_mel(rows[i], self._data(ci, rows[i])) for i in refs])
        off = row["offsets"]
        a, mid, end = sc["offsets"][j]
        if ordinary:
            # CTC always consumes the entire transcript and the whole native trace.
            bp = sc["base_phys"][mid:end]
            n = sc["ordinary_samples"][j]
            start = off["ordinary"]
            plan = data["ordinary"][start:start + row["ordinary_frames"]]
        else:
            bp = sc["base_phys"][a:mid]
            bp_full = unpack_controls_v5(bp)
            full_f0, full_v = bp_full["f0"], bp_full["voicing"] > .5
            item["base_f0_ref"] = full_f0[full_v].mean().item() if full_v.any() else 150.
            n = row["samples"]
            left = 0
            if 0 < self.crop < len(bp):
                # Same 40 ms candidate spacing as Stage 4, on 100 Hz pitch knots.
                active = (bp_full["voicing"] > .1) | (bp_full["Psub"] > 100.)
                counts = active.unfold(0, self.crop, 8).sum(-1)
                starts = (8 * torch.where(counts * 4 >= self.crop)[0]).tolist()
                left = rng.choice(starts) if starts else 2 * rng.randint(0, (len(bp) - self.crop) // 2)
                bp = bp[left:left + self.crop]
                n = min(n - left * HOP_OUT, self.crop * HOP_OUT)
            start = off["pcm"] + left * HOP_OUT
            item["pcm"] = data["pcm"][start:start + n]
            start = off["plan"] + left // 2
            stop = start + (len(bp) + 1) // 2
            plan = data["plan"][start:stop]
            item.update({k: data[k][start:stop] for k in PITCH})
        # Rust rounds to samples whereas plan_features takes ceil on seconds.
        # A final plan knot can fall exactly on the rounded exclusive endpoint.
        expected = (n + 479) // 480
        extra = ordinary and n % 480 == 0 and len(plan) == expected + 1
        if len(bp) != (n + HOP_OUT - 1) // HOP_OUT or (len(plan) != expected and not extra):
            raise ValueError(f"{row['id']}: 100 Hz plan and 200 Hz trace endpoints disagree")
        item.update(base_phys=bp, plan=plan[:, :30], samples=n)
        return item


def collate(items):
    sizes = [r["samples"] for r in items]
    lengths = torch.tensor(sizes)
    mel, mask = pad_mels([r["mels"] for r in items])
    batch = dict(ids=[r["id"] for r in items], texts=[r["text"] for r in items],
                 dataset=[r["dataset"] for r in items], sizes=sizes, lengths=lengths,
                 plan_lengths=torch.tensor([len(r["plan"]) for r in items]),
                 frames=(lengths + HOP_OUT - 1) // HOP_OUT, control_hz=HZ,
                 is_female=torch.tensor([r["is_female"] for r in items]),
                 refs=torch.stack([r["refs"] for r in items]), ref_mel=mel, mel_mask=mask,
                 target_sr=torch.tensor([r["target_sr"] for r in items]))
    if "base_f0_ref" in items[0]:
        batch["base_f0_ref"] = torch.tensor([r["base_f0_ref"] for r in items])
    keys = ("plan", "base_phys") + (("pcm", *PITCH) if "pcm" in items[0] else ())
    for k in keys:
        batch[k] = pad_sequence([r[k] for r in items], batch_first=True)
    return batch


def to_device(batch, device, seed):
    b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
    b["noise"] = make_noise_v4(b["ids"], b["sizes"], seed, device)
    return b


class Batches:
    """One domain per step on all ranks. Independent corpus quotas in each domain."""

    def __init__(self, metas, ordinary_ids, args, rank, world, start_step=0):
        self.ids = [list(m["queries"]["train"]) for m in metas]
        self.ordinary_ids = [list(q) for q in ordinary_ids]
        for ci, q in enumerate(self.ordinary_ids):
            if not q:
                raise ValueError(f"corpus {ci}: no valid ordinary train queries")
        self.rows = [m["index"]["train"] for m in metas]
        self.args, self.rank, self.world = args, rank, world
        self.start_step = start_step
        self.ord_batch_size = args.ordinary_batch_size or args.batch_size
        n_al = args.batch_size * world
        n_ord = self.ord_batch_size * world
        avg_global = (1. - args.ordinary_frac) * n_al + args.ordinary_frac * n_ord
        self.epoch_steps = math.ceil(sum(map(len, self.ids)) / avg_global)
        self.steps = args.steps or self.epoch_steps * args.epochs

    def __iter__(self):
        args = self.args
        n_al = args.batch_size * self.world
        n_ord = self.ord_batch_size * self.world
        rng = random.Random(args.seed)
        def queries(ci, source_ids, stride):
            # Shuffle within duration buckets, then shuffle global batches.
            ids = list(source_ids)
            while True:
                rng.shuffle(ids)
                ids.sort(key=lambda i: self.rows[ci][i]["ordinary_frames"] // 20)
                starts = list(range(0, len(ids), stride))
                rng.shuffle(starts)
                for j in starts:
                    yield from ids[j:j+stride]
        aligned_pools = [queries(i, self.ids[i], n_al) for i in range(len(self.ids))]
        ordinary_pools = [queries(i, self.ordinary_ids[i], n_ord) for i in range(len(self.ids))]
        credit = [[0.] * len(self.ids) for _ in range(2)]
        for step in range(1, self.steps + 1):
            ordinary = int(step * args.ordinary_frac) > int((step - 1) * args.ordinary_frac)
            quota = credit[ordinary]
            for i, weight in enumerate(args.corpus_weights):
                quota[i] += weight
            ci = max(range(len(self.ids)), key=quota.__getitem__)
            quota[ci] -= 1
            pool = ordinary_pools[ci] if ordinary else aligned_pools[ci]
            n = n_ord if ordinary else n_al
            group = [(ci, next(pool), ordinary, rng.getrandbits(63)) for _ in range(n)]
            if step > self.start_step:
                yield group[self.rank::self.world]

    def __len__(self):
        return max(0, self.steps - self.start_step)


def _ordinary_valid_queries(roots, metas, max_ordinary_frames, rank, world):
    """Filter ordinary CTC queries to exact 100 Hz/200 Hz endpoint agreement, valid text, and max frame cap."""
    result = None
    if rank == 0:
        result = []
        for root, meta in zip(roots, metas):
            cache_file = root / SIDECAR / "ordinary_lengths_v1.json"
            if cache_file.is_file():
                lengths = json.loads(cache_file.read_text())
            else:
                lengths = {}
                shards = sorted({r["shard"] for s in ("train", "val") for r in meta["index"][s]})
                for sh in shards:
                    sc = torch.load(root / SIDECAR / sh, map_location="cpu",
                                    weights_only=True, mmap=True)
                    for uid, n_ord in zip(sc["ids"], sc["ordinary_samples"]):
                        lengths[uid] = int(n_ord)
                with tempfile.NamedTemporaryFile(dir=cache_file.parent, mode="w",
                                                 suffix=".tmp", delete=False) as f:
                    tmp_path = Path(f.name)
                    json.dump(lengths, f)
                os.replace(tmp_path, cache_file)
            entry = {}
            for split in ("train", "val"):
                rows = meta["index"][split]
                raw_q = list(meta["queries"][split])
                kept = []
                for i in raw_q:
                    r = rows[i]
                    n_ord = lengths[r["id"]]
                    exp = (n_ord + 479) // 480
                    pl = r["ordinary_frames"]
                    ok_len = (pl == exp or (n_ord % 480 == 0 and pl == exp + 1))
                    ok_cap = (max_ordinary_frames <= 0 or pl <= max_ordinary_frames)
                    if not (ok_len and ok_cap):
                        continue
                    try:
                        loss.sanitize_transcript(r["text"])
                    except (ValueError, TypeError):
                        continue
                    kept.append(i)
                entry[split] = kept
            print(f"[ordinary_filter] {root}: train {len(entry['train'])}/{len(meta['queries']['train'])}, "
                  f"val {len(entry['val'])}/{len(meta['queries']['val'])} "
                  f"(max_frames={max_ordinary_frames})", flush=True)
            result.append(entry)
    if world > 1:
        obj = [result]
        dist.broadcast_object_list(obj, src=0)
        result = obj[0]
    return result


def val_ordinary_64(metas, ordinary_val_ids):
    """Fixed, sex- and cache-stratified validation queries, independent of train seed."""
    rng = random.Random(42)
    groups = defaultdict(list)
    for ci, (meta, val_ids) in enumerate(zip(metas, ordinary_val_ids)):
        rows = meta["index"]["val"]
        for i in val_ids:
            groups[ci, rows[i]["body"]].append((ci, i, True, 42))
    for group in groups.values():
        rng.shuffle(group)
    if sum(map(len, groups.values())) < 64:
        raise ValueError("val_ordinary_64 requires 64 distinct validation queries")
    result = []
    while len(result) < 64:
        result.extend(group.pop() for group in groups.values() if group)
    result = result[:64]
    result.sort(key=lambda r: (metas[r[0]]["index"]["val"][r[1]]["ordinary_frames"], r[0], r[1]))
    return result


def render(model, planner, tract, batch, *, detach_f0_waveform=False, retarget_f0=True,
           retarget_f0_clamp=(.65, 1.55)):
    u, body, prop, glot, f0, scale, level = model(batch)
    xs, aux, c, base = planner.brain.physical_controls(
        u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
        batch["frames"], f0_target=f0 if retarget_f0 else None, l_scale=scale, is_female=batch["is_female"],
        retarget_f0=retarget_f0, retarget_f0_clamp=retarget_f0_clamp,
        base_f0_ref=batch.get("base_f0_ref"), enrolled_f0=planner.encoder.enrolled_f0,
        detach_f0_waveform=detach_f0_waveform)
    q = tract(*xs, **aux)
    y = propagate(q, prop, level)
    valid = torch.arange(y.size(1), device=y.device) < batch["lengths"][:, None]
    return y.masked_fill(~valid, 0.), c, base, u


def free_guards(y, base, sizes):
    """Intended voicing, pressure and F0 from the unperturbed trajectory."""
    width = loss.v2.WINDOW // HOP_OUT
    windows = y.unfold(1, loss.v2.WINDOW, HOP_OUT)
    count = windows.size(1)
    center = slice(width // 2, width // 2 + count)
    stops = torch.arange(count, device=y.device) * HOP_OUT + loss.v2.WINDOW
    valid = stops <= torch.as_tensor(sizes, device=y.device)[:, None]
    f0 = base["f0_hz"][:, center].detach()
    ps = base["Psub"]
    voiced = valid & (base["voicing"][:, center] > .5) & (ps[:, center] > 0) & (f0 > 0)
    lag = (loss.FS / f0.masked_fill(~voiced, loss.FS)).round().long()
    period = loss.v2._mean(F.relu(.6 - loss.v2._periodicity(windows, lag)).square(), voiced)
    quiet = torch.cat((ps, ps[:, -1:]), 1).unfold(1, width + 1, 1)[:, :count].eq(0).all(-1)
    silence = loss.v2._mean(.5 * torch.log1p(windows.square().mean(-1) / 1e-8), quiet & valid)
    sub50 = sum(len(rows) * loss.raw_sub50_guard(y[rows, :n])
                for n, rows in loss._groups(sizes).items()) / len(y)
    return dict(period=period, silence=silence, sub50=sub50)


def objective(args, batch, output, criterion, ssl, ctc):
    y, controls, base, u = output
    sizes = batch["sizes"]
    if "pcm" in batch:
        # LossV4's tensor fallback uses the old 94-column layout. Pass named Psub.
        terms = criterion(y, dict(batch, base_phys=base), controls)
        local = terms.pop("loss")
        key, weight = "ssl", args.ssl_weight
        def teach(leaf):
            # A clip ID does not identify a random crop.
            return ssl(leaf, batch["pcm"], sizes, batch["ids"], use_cache=False)
    else:
        terms = free_guards(y, base, sizes)
        local = (args.silence_weight * terms["silence"] + args.period_weight * terms["period"]
                 + args.sub50_weight * terms["sub50"])
        key, weight = "ctc", args.ctc_weight
        def teach(leaf):
            return ctc(leaf, batch["texts"], sizes)
    values = []
    dy = loss.apply_detached_teacher_vjp(y, [(weight, teach)], values=values)
    terms[key] = values[0]
    terms["phys"] = loss.physical_trust_region_loss(controls, base, batch["frames"])
    terms["smooth"] = smoothness_loss_v5(u, batch["frames"])
    local = local + args.phys_weight * terms["phys"] + args.smooth_weight * terms["smooth"]
    terms["loss"] = local.detach() + weight * terms[key]
    return local, dy, terms


def _optimizer(planner, args):
    groups = [dict(name="brain", params=planner.brain.parameters(), lr_scale=1.),
              dict(name="encoder", params=planner.encoder.parameters(), lr_scale=args.encoder_lr_scale)]
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-2)


def _restore_optimizer(opt, state, planner):
    # Original v5 used one AdamW group in Planner.parameters() order (encoder first).
    if len(state["param_groups"]) == 1:
        old, = state["param_groups"]
        ids = dict(zip(planner.parameters(), old["params"], strict=True))
        groups = [dict(old, params=[ids[p] for p in g["params"]], name=g["name"],
                       lr_scale=g["lr_scale"]) for g in opt.param_groups]
        state = dict(state, param_groups=groups)
    scales = {g["name"]: g["lr_scale"] for g in opt.param_groups}
    opt.load_state_dict(state)
    for group in opt.param_groups:
        group["lr_scale"] = scales[group["name"]]


def _set_step(args, planner, opt, step, total):
    lr = _learning_rate(args, step, total)
    frozen = step <= args.freeze_encoder_steps
    planner.set_encoder_frozen(frozen)
    for group in opt.param_groups:
        group["lr"] = lr * (0.0 if frozen and group["name"] == "encoder" else group.get("lr_scale", 1.0))
    return lr


def update(args, model, planner, tract, batch, teachers, opt):
    opt.zero_grad(set_to_none=True)
    output = render(model, planner, tract, batch,
                    retarget_f0="pcm" in batch or not args.fixed_body_native_f0,
                    retarget_f0_clamp=args.retarget_f0_clamp,
                    detach_f0_waveform=getattr(args, "detach_f0_waveform", False))
    local, dy, terms = objective(args, batch, output, *teachers)
    terms["enc_l2"] = local.new_zeros(())
    if not planner.freeze_deltas and args.encoder_l2_weight > 0:
        terms["enc_l2"] = planner.last_z.square().mean() + planner.last_l_cm_penalty
        penalty = args.encoder_l2_weight * terms["enc_l2"]
        local = local + penalty
        terms["loss"] = terms["loss"] + penalty.detach()
    torch.autograd.backward((output[0], local), (dy, None))
    cap = args.aligned_grad_clip if "pcm" in batch else args.ordinary_grad_clip
    params = list(planner.parameters())
    terms["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, cap, error_if_nonfinite=True)
    before = [p.detach().clone() for p in params]
    opt.step()
    with torch.no_grad():
        torch._foreach_sub_(before, params)
        terms["param_delta"] = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(before)))
    return {k: v.detach() for k, v in terms.items()}


@torch.no_grad()
def score_ordinary(planner, tract, validation, requests, scorer, device, batch_size, rank, world, tmp_dir,
                   *, native_f0=False, retarget_f0_clamp=(.65, 1.55)):
    t_render0 = time.monotonic()
    mb = min(batch_size, 8)
    my_reqs = requests[rank::world]
    local_meta = []
    for j in range(0, len(my_reqs), mb):
        chunk = my_reqs[j:j+mb]
        examples = [validation[r] for r in chunk]
        batch = to_device(collate(examples), device, 42)
        y = render(planner, planner, tract, batch, retarget_f0=not native_f0,
                   retarget_f0_clamp=retarget_f0_clamp)[0].cpu().numpy()
        for i, ex in enumerate(examples):
            audio = y[i, :ex["samples"]].astype(np.float32, copy=False)
            if not (np.isfinite(audio).all() and np.any(audio)):
                raise FloatingPointError(f"val_ordinary_64: silent or nonfinite waveform for {ex['id']}")
            uid = f"{chunk[i][0]}_{ex['id']}"
            sf.write(str(tmp_dir / f"{uid}.wav"), audio, 48000, subtype="FLOAT")
            orig_idx = rank + (j + i) * world
            local_meta.append((
                orig_idx,
                dict(id=uid, body="female" if ex["is_female"] else "male",
                     cat=ex["dataset"], text=ex["text"]),
                step0._band_stats(audio),
            ))
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_meta)
        dist.barrier(device_ids=[device.index])
    else:
        gathered = [local_meta]
    t_render = time.monotonic() - t_render0
    if rank != 0:
        return None, t_render, 0.0
    t_score0 = time.monotonic()
    merged = sorted((rec for part in gathered for rec in part), key=lambda x: x[0])
    items = [rec[1] for rec in merged]
    stats = {rec[1]["id"]: rec[2] for rec in merged}
    try:
        result = gate._score("val_ordinary_64", (tmp_dir, stats, 1.0, None), items, scorer, step0)
        result.update(absolute_gain=True, control_hz=HZ, closed_loop=True, native_f0=bool(native_f0))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    t_score = time.monotonic() - t_score0
    return result, t_render, t_score


def _aligned_weights(args):
    return dict(loss.WEIGHTS_V4, ssl=args.ssl_weight, mel=args.mel_weight, mrstft=args.mrstft_weight,
                hf_cons=args.hf_cons_weight, pitch=args.pitch_weight, bce_v=args.bce_v_weight,
                level=args.level_weight, sub50=args.sub50_weight, smooth=args.smooth_weight,
                voiced_period=args.voiced_period_weight, voiced_tilt=args.voiced_tilt_weight)


def _aligned_loss(device, args):
    return loss.LossV4(device, weights=_aligned_weights(args),
                       consonant_stop_weight=args.consonant_stop_weight,
                       consonant_fric_weight=args.consonant_fric_weight,
                       cmn_mel=args.cmn_mel, cmn_mrstft=args.cmn_mrstft)


def _teachers(device, args):
    return (_aligned_loss(device, args),
            loss.v3.WavLM12Match(device, band_weights=args.ssl_band_weights, cmn=args.ssl_cmn).eval(),
            loss.Wav2Vec2CTCLoss(device).eval())


def _guard(args, current, baseline):
    return (baseline["utmosv2"] - current["utmosv2"] > args.early_stop_uv2_drop
            or (args.early_stop_max_wer_rise > 0
                and current["wer"] - baseline["wer"] > args.early_stop_max_wer_rise)
            or current["true_flutter"] is None or current["true_flutter"] > args.early_stop_max_tfl)


def _open_run(dest, resume):
    if not resume:
        return _Run(dest)
    run = object.__new__(_Run)
    run.dest = dest
    dest.mkdir(parents=True, exist_ok=True)
    run.log = (dest / "train_log.jsonl").open("a", buffering=1)
    run.writer = None
    return run


def _training_data(args, rank, world):
    roots, panels = cache_roots(args), blocked_texts()
    if getattr(args, "paired_eval_panel", None):
        panels.update(text_key(it["text"]) for it in json.loads(args.paired_eval_panel.read_text())[PAIRED_KEY])
    excluded = {s.strip() for s in args.exclude_datasets.split(",") if s.strip()}
    metas = [_metadata(root, panels, allow_relaxed=args.allow_relaxed_gate,
                       exclude_datasets=excluded, rank=rank,
                       male_f0_min=args.male_f0_min, male_f0_max=args.male_f0_max,
                       female_f0_min=args.female_f0_min, female_f0_max=args.female_f0_max) for root in roots]
    cfg = json.loads(args.config.read_text())
    ordinary_queries = _ordinary_valid_queries(roots, metas, args.max_ordinary_frames, rank, world)
    if rank == 0:
        print(f"[train_kept] aligned={sum(len(m['queries']['train']) for m in metas)} "
              f"ordinary={sum(len(q['train']) for q in ordinary_queries)}", flush=True)
    training = Clips(roots, metas, "train", cfg, panels, args.crop_frames)
    return training, metas, ordinary_queries


def _load_planner_checkpoint(planner, ck, *, initialize=False):
    if ck["schema"] != SCHEMA:
        raise ValueError("incompatible Stage 5 checkpoint schema")
    source = ck.get("brain_schema", BRAIN_SCHEMA_V51)
    target = planner.brain.brain_schema
    if initialize and source == BRAIN_SCHEMA_V51 and target == BRAIN_SCHEMA_V52:
        # Weight initialization always starts a fresh optimizer and step counter.
        ck = migrate_v51_to_v52_state(dict(planner=ck["planner"]))
    elif source != target:
        raise ValueError(f"incompatible brain schema {source}, expected {target}")
    planner.load_state_dict(ck["planner"])


def train(args, rank, world, device):
    training, metas, ordinary_queries = _training_data(args, rank, world)
    cfg = training.cfg
    validation = Clips(training.roots, metas, "val", cfg, training.panels)
    requests = val_ordinary_64(metas, [q["val"] for q in ordinary_queries])
    # A single coordinate system for both corpora and the dev16 planner.
    planner = Planner(metas[0], cfg, z_bound=args.encoder_z_bound, brain_schema=args.brain_schema)
    if args.init_from_ckpt:
        ck = torch.load(args.init_from_ckpt, map_location="cpu", weights_only=True, mmap=True)
        if ck["config"] != cfg:
            raise ValueError("incompatible initialization checkpoint config")
        _load_planner_checkpoint(planner, ck, initialize=True)
        del ck
    planner.to(device)
    model = (torch.nn.parallel.DistributedDataParallel(planner, device_ids=[device.index],
             broadcast_buffers=False) if world > 1 else planner)
    opt = _optimizer(planner, args)
    start_step = 0
    latest_path = args.out_dir / "latest.pt"
    if args.resume and latest_path.is_file():
        ck = torch.load(latest_path, map_location="cpu", weights_only=True)
        _load_planner_checkpoint(planner, ck)
        _restore_optimizer(opt, ck["optimizer"], planner)
        start_step = int(ck["step"])
        del ck
        if rank == 0:
            print(f"[resume] loaded {latest_path} at step {start_step}", flush=True)
    planner.set_encoder_frozen(start_step <= args.freeze_encoder_steps)
    batches = Batches(metas, [q["train"] for q in ordinary_queries], args, rank, world, start_step=start_step)
    loader = torch.utils.data.DataLoader(training, batch_sampler=batches, collate_fn=collate,
        pin_memory=True, num_workers=args.workers, multiprocessing_context="spawn" if args.workers else None)
    tract_al = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=args.ckpt_every)
    tract_ord = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=args.ordinary_ckpt_every or args.ckpt_every)
    if rank == 0:
        run = _open_run(args.out_dir, start_step > 0)
        panels = {"dev16": Dev16(args, cfg, device, metas[0])}
        if args.paired_eval_panel:
            paired_args = argparse.Namespace(**vars(args))
            paired_args.panel = args.paired_eval_panel
            paired_args.trace_dir = args.paired_eval_trace_dir or args.trace_dir
            panels[PAIRED_KEY] = Dev16(paired_args, cfg, device, metas[0], panel_key=PAIRED_KEY)
        baseline = {}
        if start_step > 0:
            for name in (*panels, "val_ordinary_64"):
                p0 = run.dest / f"{name}_step0.json"
                if p0.is_file():
                    baseline[name] = json.loads(p0.read_text())["overall"]
        w._extension()
    if world > 1:
        dist.barrier(device_ids=[device.index])
    teachers = _teachers(device, args)

    def _save_latest(step):
        epoch = math.ceil(step / batches.epoch_steps)
        state = dict(schema=SCHEMA, brain_schema=planner.brain.brain_schema, config=cfg, step=step, epoch=epoch,
                     planner=planner.state_dict(), optimizer=opt.state_dict(),
                     total_steps=batches.steps, args={k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()})
        run.save("latest.pt", state)
        return epoch

    def milestone(step):
        stop = torch.zeros((), device=device, dtype=torch.int32)
        planner.eval()
        tmp_dir_str = ""
        scorer = None
        try:
            if rank == 0:
                epoch = _save_latest(step)
                ms_path = run.dest / f"milestone_{step:07d}.pt"
                if ms_path.exists():
                    ms_path.unlink()
                os.link(run.dest / "latest.pt", ms_path)
                scorer = Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
                results, timings = {}, []
                for name, panel in panels.items():
                    t_dev0 = time.monotonic()
                    results[name] = panel.evaluate(planner, scorer, native_f0=args.fixed_body_native_f0)
                    timings.append(f"{name}={time.monotonic() - t_dev0:.1f}s")
                tmp_dir = run.dest / f"_val_ord_tmp_{step}"
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir_str = str(tmp_dir)
            if world > 1:
                obj = [tmp_dir_str]
                dist.broadcast_object_list(obj, src=0)
                tmp_dir_str = obj[0]
                dist.barrier(device_ids=[device.index])
            ord_res, t_ord_render, t_ord_score = score_ordinary(
                planner, tract_ord, validation, requests, scorer, device,
                args.batch_size, rank, world, Path(tmp_dir_str), native_f0=args.fixed_body_native_f0,
                retarget_f0_clamp=args.retarget_f0_clamp)
            if rank == 0:
                print(f"[milestone step={step}] {' '.join(timings)} "
                      f"val_ord_render={t_ord_render:.1f}s val_ord_score={t_ord_score:.1f}s", flush=True)
                results["val_ordinary_64"] = ord_res
                for name, result in results.items():
                    result["step"] = step
                    with (run.dest / f"{name}_step{step}.json").open("w") as f:
                        json.dump(result, f, indent=2, allow_nan=False)
                    metrics = result["overall"]
                    initial = baseline.setdefault(name, metrics)
                    run.record(name, epoch, step, uv2_drop=initial["utmosv2"] - metrics["utmosv2"],
                               **{k: v for k, v in metrics.items() if v is not None})
                    if name != PAIRED_KEY and _guard(args, metrics, initial):
                        print(f"early stop at step {step}: {name} UV2/WER/tfl guard", flush=True)
                        stop.fill_(1)
        finally:
            if rank == 0 and scorer is not None:
                del scorer
                gc.collect()
                torch.cuda.empty_cache()
        if world > 1:
            dist.broadcast(stop, src=0)
        planner.train()
        return bool(stop.item())

    try:
        if start_step == 0 and not args.skip_step0_eval and milestone(0):
            return
        start, last, totals = time.monotonic(), start_step, {}
        torch.cuda.reset_peak_memory_stats(device)
        for step, host in enumerate(loader, start_step + 1):
            lr = _set_step(args, planner, opt, step, batches.steps)
            batch = to_device(host, device, args.seed)
            domain = "aligned" if "pcm" in batch else "ordinary"
            tract = tract_al if domain == "aligned" else tract_ord
            terms = update(args, model, planner, tract, batch, teachers, opt)
            if domain == "ordinary" or torch.cuda.memory_reserved(device) > 22 * 2**30:
                torch.backends.cuda.cufft_plan_cache.clear()
                torch.cuda.empty_cache()
            if domain not in totals:
                totals[domain] = [0, {k: torch.zeros((), device=device) for k in terms}]
            totals[domain][0] += 1
            for key, val in terms.items():
                totals[domain][1][key] += val
            due = step % args.val_every == 0 or step == batches.steps
            if rank == 0 and args.save_every > 0 and step % args.save_every == 0 and not due:
                _save_latest(step)
            if step == start_step + 1 or step % args.log_every == 0 or due:
                for name, (count, values) in totals.items():
                    stats = torch.stack(list(values.values())) / (count * world)
                    if world > 1:
                        dist.all_reduce(stats)
                    metrics = dict(zip(values, stats.tolist()))
                    if rank == 0:
                        rate = (step - last) / (time.monotonic() - start)
                        dom_bs = batches.ord_batch_size if name == "ordinary" else args.batch_size
                        run.record(name, math.ceil(step / batches.epoch_steps), step, lr=lr,
                                   steps_s=rate, clips_s=rate * dom_bs * world,
                                   eta_min=(batches.steps-step) / rate / 60,
                                   peak_mb=torch.cuda.max_memory_allocated() / 2**20,
                                   reserved_mb=torch.cuda.memory_reserved(device) / 2**20, **metrics)
                if due and milestone(step):
                    break
                start, last, totals = time.monotonic(), step, {}
    finally:
        if rank == 0:
            run.close()


def _smoke_batch(cases, full=False):
    """Real physics and PCM, synthetic plan/enrollment features. No training-cache writes."""
    panel = {it["id"]: it for it in json.loads(PANEL.read_text())["dev16"]}
    items = []
    for i, (row, bp, wav) in enumerate(cases):
        n = len(wav) if full else (65 - i * 5) * HOP_OUT - 17
        offset = 0 if full else 40
        pcm = torch.from_numpy(wav[offset * HOP_OUT:offset * HOP_OUT + n])
        bp = bp[offset:offset + (n + HOP_OUT - 1) // HOP_OUT]
        refs = torch.zeros(3, 162)
        refs[:, 160] = math.log2(168. if i else 84.5)
        items.append(dict(id=row["id"], text=panel[row["id"]]["text"], dataset="smoke",
                          target_sr=24000 if i else 48000, samples=n, is_female=bool(i),
                          plan=torch.zeros((len(bp) + 1) // 2, 30), base_phys=bp, pcm=pcm,
                          refs=refs, mels=[torch.zeros(10, 80)] * 3))
    batch = collate([{k: v for k, v in it.items() if k != "pcm"} for it in items])
    batch["pcm"] = pad_sequence([it["pcm"] for it in items], batch_first=True)
    batch.update(loss.v2.pitch_targets(batch["pcm"], batch["lengths"]))
    return batch


def smoke_test(args):
    torch.set_num_threads(2)
    assert loss.WEIGHTS_V4["grain"] == loss.WEIGHTS_V4["prior"] == 0
    cases = parity_test(args.trace_dir, brain_schema=args.brain_schema)
    planner = Planner(z_bound=args.encoder_z_bound, brain_schema=args.brain_schema)
    planner.set_encoder_frozen(args.freeze_encoder_steps > 0)
    batch = _smoke_batch(cases)
    u, body, prop, glot, f0, scale, level = planner(batch)
    assert u.shape == (2, 65, planner.brain.out_dim) and not u.any() and not prop.requires_grad
    plan = torch.arange(33.).repeat(2, 1).unsqueeze(-1)
    x = upsample_plan(plan, 65, batch["frames"])
    assert torch.equal(x[0, :, 0], torch.arange(65) / 2) and x[1, 59:, 0].eq(29).all()
    n = max(batch["sizes"])
    xs, aux, c, base = planner.brain.physical_controls(
        u, batch["base_phys"], body, prop, glot, n, torch.zeros(2, n * 2, 5),
        batch["frames"], f0_target=f0, l_scale=scale, retarget_f0_clamp=args.retarget_f0_clamp)
    assert xs[4] is None and "voicing" not in aux["glot_ctrl"]
    assert loss.physical_trust_region_loss(c, base, batch["frames"]).item() == 0
    # Exercise the real reductions and teacher gradient injection without downloading models.
    def test_teacher(leaf, *unused, **kwargs):
        return leaf.square().mean()
    y = (.9 * batch["pcm"]).requires_grad_()
    output = y, c, base, u
    criterion = _aligned_loss("cpu", args)
    local, dy, terms = objective(args, batch, output, criterion, test_teacher, test_teacher)
    free = {k: v for k, v in batch.items() if k != "pcm"}
    ordinary, g, guards = objective(args, free, output, criterion, test_teacher, test_teacher)
    torch.testing.assert_close(g, 2 * args.ctc_weight * y.detach() / y.numel(), rtol=1e-5, atol=1e-12)
    torch.autograd.backward((y, local + ordinary), (dy + g, None))
    norm = torch.nn.utils.clip_grad_norm_(planner.parameters(), args.aligned_grad_clip, error_if_nonfinite=True)
    assert norm > 0 and torch.isfinite(y.grad).all() and torch.isfinite(terms["loss"] + guards["loss"])
    print(f"CPU PASS aligned={terms['loss']:.6f} ordinary={guards['loss']:.6f} grad={norm:.6f} "
          f"phys={terms['phys']:.1f} smooth={terms['smooth']:.1f} (test teacher VJPs)")
    if not torch.cuda.is_available():
        print("CUDA unavailable: 3-step check skipped")
        return
    device = torch.device("cuda:0")
    planner.to(device)
    teachers = _teachers(device, args)
    opt = _optimizer(planner, args)
    tract = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=args.ckpt_every)
    for step in range(3):
        _set_step(args, planner, opt, step + 1, 3)
        smoke = _smoke_batch(cases, full=step == 1)
        if step == 1:
            del smoke["pcm"]
        terms = update(args, planner, planner, tract, to_device(smoke, device, 42), teachers, opt)
        assert terms["grad_norm"] > 0 and torch.isfinite(terms["loss"])
        print(f"CUDA step {step+1}/3 loss={terms['loss']:.6f} grad={terms['grad_norm']:.6f}")


def _add_batch_args(p):
    """Shared by the trainer and the two-batch CUDA gradient diagnostic."""
    p.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    p.add_argument("--cache-dirs", help="e.g. cache_v3,cache_v5_clean")
    p.add_argument("--corpus-weights", help="e.g. 0.4,0.6")
    p.add_argument("--exclude-datasets", default="", help="comma-separated train exclusions, e.g. expresso")
    for sex in ("male", "female"):
        p.add_argument(f"--{sex}-f0-min", type=float, default=0., help="minimum train reference Hz (0 disables)")
        p.add_argument(f"--{sex}-f0-max", type=float, default=0., help="maximum train reference Hz (0 disables)")
    p.add_argument("--retarget-f0-clamp", default="0.65,1.55", metavar="LO,HI")
    p.add_argument("--fixed-body-native-f0", action="store_true",
                   help="retain native F0 for panel and ordinary clips, retarget aligned PCM")
    p.add_argument("--brain-schema", choices=(BRAIN_SCHEMA_V51, BRAIN_SCHEMA_V52), default=BRAIN_SCHEMA_V51)
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--ordinary-batch-size", type=int, default=0,
                   help="per-GPU batch size for uncropped ordinary CTC steps (0 uses --batch-size)")
    p.add_argument("--crop-frames", type=int, default=500, help="200 Hz aligned frames, 0 for full clips")
    p.add_argument("--max-ordinary-frames", type=int, default=1000,
                   help="100 Hz cap for uncropped ordinary CTC clips (0 disables)")
    p.add_argument("--ckpt-every", type=int, default=8, help="solver adjoint replay interval")
    p.add_argument("--ordinary-ckpt-every", type=int, default=0,
                   help="solver adjoint replay interval for ordinary CTC steps (0 uses --ckpt-every)")
    p.add_argument("--encoder-z-bound", type=float, default=.10)
    p.add_argument("--encoder-l2-weight", type=float, default=.05)
    p.add_argument("--ssl-weight", type=float, default=4.)
    p.add_argument("--ssl-band-weights", default="0.25,0.35,0.40", metavar="LO,MID,HI",
                   help="relative WavLM weights for layers 1–3, 5–7 and 9–11")
    p.add_argument("--ssl-cmn", choices=("off", "mid", "all"), default="off",
                   help="center WavLM features over valid frames before cosine similarity")
    p.add_argument("--mel-weight", type=float, default=.30)
    p.add_argument("--mrstft-weight", type=float, default=.15)
    p.add_argument("--consonant-stop-weight", type=float, default=1.)
    p.add_argument("--consonant-fric-weight", type=float, default=1.)
    p.add_argument("--voiced-period-weight", type=float, default=0.)
    p.add_argument("--voiced-tilt-weight", type=float, default=0.)
    p.add_argument("--cmn-mel", action="store_true", help="center log mel on active frames")
    p.add_argument("--cmn-mrstft", action="store_true",
                   help="center active log magnitudes at each resolution and omit the linear ratio")
    p.add_argument("--detach-f0-waveform", action="store_true",
                   help="detach f0_hz entering the 96 kHz glottal phase accumulator; keep L_pitch/L_phys grads")
    p.add_argument("--hf-cons-weight", type=float, default=.10)
    p.add_argument("--pitch-weight", type=float, default=.05)
    p.add_argument("--bce-v-weight", type=float, default=0.)
    p.add_argument("--level-weight", type=float, default=.12)
    p.add_argument("--ctc-weight", type=float, default=.15)
    p.add_argument("--silence-weight", type=float, default=1.)
    p.add_argument("--period-weight", type=float, default=.5)
    p.add_argument("--sub50-weight", type=float, default=.01)
    p.add_argument("--phys-weight", type=float, default=1.)
    p.add_argument("--smooth-weight", type=float, default=.05)
    p.add_argument("--allow-relaxed-gate", action="store_true")


def _validate_batch_args(p, args):
    try:
        args.retarget_f0_clamp = validate_retarget_f0_clamp(map(float, args.retarget_f0_clamp.split(",")))
    except ValueError as exc:
        p.error(f"--retarget-f0-clamp: {exc}")
    for sex in ("male", "female"):
        lo, hi = getattr(args, f"{sex}_f0_min"), getattr(args, f"{sex}_f0_max")
        if not all(math.isfinite(v) and v >= 0 for v in (lo, hi)) or (hi and lo > hi):
            p.error(f"{sex} F0 bounds must be finite, nonnegative and ordered (0 disables a bound)")
    if not all(math.isfinite(v) and v >= 1 for v in (args.consonant_stop_weight, args.consonant_fric_weight)):
        p.error("consonant weights must be finite and at least one")
    try:
        args.ssl_band_weights = loss.v3.normalize_band_weights(args.ssl_band_weights.split(","))
    except ValueError as exc:
        p.error(f"--ssl-band-weights: {exc}")
    roots = cache_roots(args)
    args.cache_dir = roots[0]
    weights = ([float(x) for x in args.corpus_weights.split(",")] if args.corpus_weights
               else ([.4, .6] if len(roots) == 2 else [1.] * len(roots)))
    if len(weights) != len(roots) or not all(math.isfinite(x) and x > 0 for x in weights):
        p.error("each cache needs one positive corpus weight")
    args.corpus_weights = [x / sum(weights) for x in weights]
    if not 0 < args.ctc_weight < 1:
        p.error("require anchored CTC in (0,1)")
    if not all(math.isfinite(x) and x > 0 for x in (args.silence_weight, args.period_weight,
            args.sub50_weight, args.phys_weight, args.smooth_weight)):
        p.error("loss anchors must be finite and positive")
    if not all(math.isfinite(x) and x >= 0 for x in (*_aligned_weights(args).values(),
            args.encoder_z_bound, args.encoder_l2_weight)):
        p.error("aligned weights, encoder bound and L2 weight must be finite and nonnegative")
    if (min(args.batch_size, args.ckpt_every) < 1
            or min(args.crop_frames, args.max_ordinary_frames, args.ordinary_batch_size,
                   args.ordinary_ckpt_every) < 0
            or 0 < args.crop_frames * HOP_OUT < 2048):
        p.error("invalid batch dimensions or incomplete loss window")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    _add_batch_args(p)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs/diff_brain_v5")
    p.add_argument("--bin", type=Path, default=BIN)
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--paired-eval-panel", type=Path, help="also evaluate paired_modern_32 at milestones")
    p.add_argument("--paired-eval-trace-dir", type=Path, help="defaults to --trace-dir")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, help="override total optimizer steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", "--milestone-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=20,
                   help="periodic latest.pt crash-recovery save cadence (0 disables)")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true", help="resume from out_dir/latest.pt if present")
    start.add_argument("--init-from-ckpt", type=Path, help="initialize weights only, migrating v5.1 to v5.2 if needed")
    p.add_argument("--skip-step0-eval", action="store_true",
                   help="skip milestone(0) evaluation (for quick bench runs only)")
    p.add_argument("--ordinary-frac", type=float, default=.25)
    p.add_argument("--aligned-grad-clip", type=float, default=1.)
    p.add_argument("--ordinary-grad-clip", type=float, default=.25)
    p.add_argument("--freeze-encoder-steps", type=int, default=65)
    p.add_argument("--encoder-lr-scale", type=float, default=.05)
    p.add_argument("--early-stop-uv2-drop", type=float, default=.15)
    p.add_argument("--early-stop-max-tfl", type=float, default=.28)
    p.add_argument("--early-stop-max-wer-rise", type=float, default=0.,
                   help="absolute WER increase from the panel baseline (0 disables)")
    args = p.parse_args(argv)
    _validate_batch_args(p, args)
    if args.paired_eval_trace_dir and not args.paired_eval_panel:
        p.error("--paired-eval-trace-dir requires --paired-eval-panel")
    if args.trace_dir is None:
        args.trace_dir = DIAG if args.smoke_test and DIAG.is_dir() else TRACE_DIR
    if not 0 <= args.ordinary_frac <= 1:
        p.error("require ordinary-frac in [0,1]")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.aligned_grad_clip, args.ordinary_grad_clip)):
        p.error("learning rate and gradient caps must be finite and positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.encoder_lr_scale, args.early_stop_max_wer_rise)):
        p.error("encoder LR scale and WER rise must be finite and nonnegative")
    if (min(args.epochs, args.log_every, args.val_every) < 1
            or min(args.workers, args.warmup_steps, args.save_every, args.freeze_encoder_steps) < 0
            or (args.steps is not None and args.steps < 1)):
        p.error("invalid loop dimensions")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    if args.smoke_test:
        return smoke_test(args)
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 5 training requires CUDA")
    world, rank, local = (int(os.getenv(k, default)) for k, default in
                          (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.backends.cuda.cufft_plan_cache.max_size = 16
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(minutes=30))
    try:
        train(args, rank, world, device)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        if world > 1:
            os._exit(1)
        raise
    else:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
