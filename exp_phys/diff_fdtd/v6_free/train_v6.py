"""Staged FP32 Plan B trainer. Run from the repository root, for example

torchrun --standalone --nproc_per_node=4 -m exp_phys.diff_fdtd.v6_free.train_v6 \
  --stage 1 --init-from-ckpt B1.pt --cache-dirs CACHE --out-dir RUN \
  --trace-dir TRACES --bin CHIMERA --steps 200

RUN must be inside v6_free. Input caches, sidecars and panel traces are
read-only. Stage 0 runs migration and evaluation only. A stage change is
a new initialization. --resume restores exactly the saved stage and clock.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v6_free"

from .brain_v6 import (BOUNDS, BRAIN_SCHEMA, CFL, HZ, PlannerV6, max_nu, propagate,
                       v5, verify_v52_identity, w)
from . import loss_v6 as loss
from exp_phys.diff_fdtd import train_diff_brain_v5 as t
from exp_phys.prosody_v6.dataset_prosody import source_rate

HERE = Path(__file__).resolve().parent
VERSION = 1
GUARDS = dict(disable_cavity=True, detach_f0_waveform=True, n_over_1=0,
              nu_lt=CFL, true_flutter_max=.28, silence_p95_max=loss.SILENCE_MAX)
RETARGET = (.72, 1.35)
WEIGHT_DEFAULTS = dict(phys_weight=.10, smooth_weight=.01, low_weight=loss.WEIGHTS["L_low"],
                       fourband_weight=loss.WEIGHTS["L_4band"], hb_weight=loss.WEIGHTS["L_hb"],
                       profile_lr_scale=20.0)


def _inside(path):
    dest = Path(path).resolve()
    if HERE not in dest.parents:
        raise ValueError(f"training outputs must be within {HERE}")
    return dest


def resolve_source_rate(row, source=None, cache_name="", shard=None, index=0):
    """Resolve original bandwidth separately from the 48 kHz storage clock."""
    source, shard = source or {}, shard or {}
    info = dict(row)
    for key in ("dataset", "source_sr", "original_sr", "orig_sr", "target_sr"):
        if key in shard:
            value = shard[key][index]
            value = value.item() if torch.is_tensor(value) else value
            if key in ("source_sr", "original_sr", "orig_sr"):
                if any(s.get(key) not in (None, value) for s in (row, source)):
                    raise ValueError(f"conflicting original rates for {row['id']}")
            info.setdefault(key, value)
    if cache_name == "cache_v3" and not info.get("dataset"):
        info["dataset"] = "VCTK"
    return source_rate(info, source, cache_name)


class ClipsV6(t.Clips):
    """Keep the B1 mmap, enrollment, crop RNG, pitch and endpoint contract."""

    def __getitem__(self, request):
        ci, idx, ordinary, seed = request
        rng = random.Random(seed)
        rows, root = self.rows[ci], self.roots[ci]
        row = rows[idx]
        data = self._data(ci, row)
        key = ci, row["shard"]
        if key not in self.sidecars:
            sc = torch.load(root / t.SIDECAR / row["shard"], map_location="cpu",
                            weights_only=True, mmap=True)
            t.validate_sidecar(sc, data["ids"], self.cfg)
            self.sidecars[key] = sc
        sc, j = self.sidecars[key], row["local"]
        if row["body"] != sc["sex"][j]:
            raise ValueError(f"sidecar voice mismatch for {row['id']}")
        pool = self.refs[ci][idx]
        refs = [rng.choice(g) for g in rng.sample(pool, 3)] if self.split == "train" else pool
        t.assert_disjoint_refs(row, [rows[i] for i in refs], self.panels)
        source = self.source_meta[ci].get(row["id"], {})
        rate = resolve_source_rate(row, source, root.name, data, j)
        dataset = source.get("dataset") or row.get("dataset")
        if not dataset:
            dataset = data["dataset"][j] if "dataset" in data else ("VCTK" if root.name == "cache_v3" else root.name)
        item = dict(id=row["id"], text=row["text"], is_female=row["body"] == "female",
                    dataset=dataset, target_sr=rate, refs=self.stats[ci][list(refs)],
                    mels=[t.ref_mel(rows[i], self._data(ci, rows[i])) for i in refs])
        off = row["offsets"]
        a, mid, end = sc["offsets"][j]
        if ordinary:
            bp, n = sc["base_phys"][mid:end], int(sc["ordinary_samples"][j])
            start = off["ordinary"]
            plan = data["ordinary"][start:start + row["ordinary_frames"]]
        else:
            bp, n = sc["base_phys"][a:mid], row["samples"]
            full = v5.unpack_controls_v5(bp)
            voiced = full["voicing"] > .5
            item["base_f0_ref"] = full["f0"][voiced].mean().item() if voiced.any() else 150.
            left = 0
            if 0 < self.crop < len(bp):
                active = (full["voicing"] > .1) | (full["Psub"] > 100.)
                counts = active.unfold(0, self.crop, 8).sum(-1)
                starts = (8 * torch.where(counts * 4 >= self.crop)[0]).tolist()
                left = rng.choice(starts) if starts else 2 * rng.randint(0, (len(bp) - self.crop) // 2)
                bp = bp[left:left + self.crop]
                n = min(n - left * t.HOP_OUT, self.crop * t.HOP_OUT)
            start = off["pcm"] + left * t.HOP_OUT
            item["pcm"] = data["pcm"][start:start + n]
            start = off["plan"] + left // 2
            stop = start + (len(bp) + 1) // 2
            plan = data["plan"][start:stop]
            item.update({k: data[k][start:stop] for k in t.PITCH})
        expected = (n + 479) // 480
        extra = ordinary and n % 480 == 0 and len(plan) == expected + 1
        if len(bp) != (n + 239) // 240 or (len(plan) != expected and not extra):
            raise ValueError(f"{row['id']}: 100 Hz plan and 200 Hz endpoints disagree")
        return dict(item, base_phys=bp, plan=plan[:, :30], samples=n)


def _ordinary_ids(root, meta, cap):
    """Same query filter as v5. Never create ordinary_lengths_v1.json."""
    side = root / t.SIDECAR
    path = side / "ordinary_lengths_v1.json"
    if path.is_file():
        lengths = json.loads(path.read_text())
    else:
        lengths = {}
        shards = {r["shard"] for split in ("train", "val") for r in meta["index"][split]}
        for name in sorted(shards):
            sc = torch.load(side / name, map_location="cpu", weights_only=True, mmap=True)
            lengths.update((uid, int(n)) for uid, n in zip(sc["ids"], sc["ordinary_samples"], strict=True))
    result = {}
    for split in ("train", "val"):
        ids = []
        for i in meta["queries"][split]:
            row = meta["index"][split][i]
            n, pl = lengths[row["id"]], row["ordinary_frames"]
            expected = (n + 479) // 480
            if (cap and pl > cap) or not (pl == expected or (n % 480 == 0 and pl == expected + 1)):
                continue
            try:
                loss.v4.sanitize_transcript(row["text"])
            except (ValueError, TypeError):
                continue
            ids.append(i)
        result[split] = ids
    return result


def _data(args, cfg, rank, world):
    roots = t.cache_roots(args)
    panels = t.blocked_texts(v5.CONFIG.parents[1])
    if args.paired_eval_panel:
        rows = json.loads(args.paired_eval_panel.read_text())[t.PAIRED_KEY]
        panels.update(t.text_key(r["text"]) for r in rows)
    metas = [t._metadata(root, panels, allow_relaxed=args.allow_relaxed_gate,
                         exclude_datasets=("expresso",), rank=rank,
                         male_f0_min=75., male_f0_max=155., female_f0_min=135., female_f0_max=280.)
             for root in roots]
    ids = [[_ordinary_ids(r, m, args.max_ordinary_frames) for r, m in zip(roots, metas)] if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(ids, src=0)
    train = ClipsV6(roots, metas, "train", cfg, panels, args.crop_frames)
    val = ClipsV6(roots, metas, "val", cfg, panels)
    return train, val, metas, ids[0]


def _profiles(brain):
    return dict(glot=brain.glot_profile, body=brain.body_profile, prop=brain.prop_profile)


def optimizer_for(planner, lr, profile_lr_scale=.50):
    if planner.stage == 0:
        raise ValueError("identity stage has no optimizer updates")
    brain = planner.brain
    profiles = _profiles(brain)
    # Keep all stage-2 parameters in their original group throughout the freeze.
    static = {m.raw for m in profiles.values()}
    motor = [p for p in brain.parameters() if p not in static and (planner.stage == 2 or p.requires_grad)]
    groups = [dict(name="motor", params=motor, lr_scale=1., lr=lr,
                   weight_decay=0. if planner.stage == 1 else .01)]
    for name, profile in profiles.items():
        groups.append(dict(name=name, params=[profile.raw], lr_scale=profile_lr_scale,
                           lr=profile_lr_scale * lr, weight_decay=0.))
    return torch.optim.AdamW(groups, lr=lr)


def _set_backbone_step(planner, step, freeze_backbone_steps):
    if planner.stage == 2:
        backbone = planner.brain.backbone
        trainable = step > freeze_backbone_steps
        if next(backbone.parameters()).requires_grad != trainable:
            backbone.requires_grad_(trainable)


@torch.no_grad()
def _prop_drift(planner):
    d = planner.brain.prop_profile.drift()
    rms, peak = torch.stack((d.square().mean().sqrt(), d.abs().amax())).tolist()
    return dict(prop_drift_rms=rms, prop_drift_max=peak)


class Throughput:
    """Sum actual global clip and valid audio counts, including partial cycles."""

    def __init__(self):
        self.counts = {"aligned": [0, 0], "ordinary": [0, 0]}
        self.updates = 0

    def add(self, domain, clips, samples):
        self.counts[domain][0] += clips
        self.counts[domain][1] += samples
        self.updates += 1

    def metrics(self, elapsed, device=None):
        counts = self.counts
        if device is not None and dist.is_initialized():
            totals = torch.tensor(list(counts.values()), device=device, dtype=torch.long)
            duration = torch.tensor(elapsed, device=device, dtype=torch.float64)
            dist.all_reduce(totals)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            counts = dict(zip(counts, totals.tolist()))
            elapsed = duration.item()
        if self.updates <= 0 or elapsed <= 0:
            raise ValueError("empty throughput interval")
        clips, samples = (sum(x) for x in zip(*counts.values()))
        return dict(actual_clips_per_update=clips / self.updates, clips_s=clips / elapsed,
                    audio_s_per_s=samples / loss.FS / elapsed, steps_s=self.updates / elapsed,
                    clips=clips, aligned_clips=counts["aligned"][0], ordinary_clips=counts["ordinary"][0])


def check_panel(current, baseline=None):
    """Panel-only gates. Hard-fail only on nonfinite/clipping/catastrophic regression;
    moderate drift emits a warning and holds promotion without killing 4xH800 runs.
    """
    flutter = current.get("true_flutter")
    if (flutter is None or not math.isfinite(flutter) or not 0 <= flutter <= .35
            or current.get("n_over_1") != 0):
        raise FloatingPointError(f"panel failed clipping or true_flutter gate: {flutter}")
    if not all(math.isfinite(current[k]) for k in ("utmosv2", "wer")):
        raise FloatingPointError("nonfinite evaluation metric")
    if flutter > .28:
        warnings.warn(f"true_flutter={flutter:.4f} exceeds 0.28: hold promotion for review", RuntimeWarning)
        return False
    if baseline is not None:
        duv = baseline["utmosv2"] - current["utmosv2"]
        dwer = current["wer"] - baseline["wer"]
        if duv > .35 or dwer > .08:
            raise FloatingPointError(f"panel catastrophic regression (duv={duv:+.4f}, dwer={dwer:+.4f})")
        if duv > .10 or dwer > .015:
            warnings.warn(f"panel moderate drift (duv={duv:+.4f}, dwer={dwer:+.4f}): hold promotion for review",
                          RuntimeWarning)
            return False
        if all(k in current and k in baseline for k in ("scoreq", "pq")):
            if (current["scoreq"] <= baseline["scoreq"] - .03
                    and current["pq"] <= baseline["pq"] - .05):
                warnings.warn("SCOREQ and Audiobox-PQ drift: hold promotion for review", RuntimeWarning)
                return False
    return True


def _coherent_failure(flags, message):
    flags = torch.stack(flags).int()
    if dist.is_initialized():
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if flags.any().item():
        raise FloatingPointError(f"{message}: {flags.tolist()}")


def check_waveform(y, controls, silence, *, defer_sync=False):
    nu = max_nu(controls["ph_len"], controls["or_len"], controls["is_female"])
    over = (y.abs() > 1.).sum()
    bad_quiet = ~(silence["p95"] <= loss.SILENCE_MAX) if silence["count"] else nu.new_tensor(False, dtype=torch.bool)
    flags = [~torch.isfinite(y).all(), over != 0, ~(nu < CFL), bad_quiet,
             ~(controls["f0_hz"] > 0.).all()]
    if defer_sync:
        return nu, over, flags
    _coherent_failure(flags, "nonfinite, n_over_1, CFL, settled silence, F0")
    loss.silence_guard(silence)
    return nu, over


def _update(args, model, planner, batch, tract, teachers, opt):
    criterion, ssl, ctc, mrd = teachers
    opt.zero_grad(set_to_none=True)
    y, c, base, u = model(batch, tract)
    quiet = loss.settled_silence(y, base["Psub"], batch["lengths"],
                                 target=batch.get("pcm"), settled=batch.get("settled"))
    nu, over, wf_flags = check_waveform(y, c, quiet, defer_sync=True)
    aligned = "pcm" in batch
    if aligned:
        terms = criterion(y, dict(batch, base_phys=base), c)
        local = terms["loss"]
        teacher_vjps = [(4., lambda z: ssl(z, batch["pcm"], batch["sizes"], batch["ids"], use_cache=False))]
        if mrd is not None:
            teacher_vjps.append((loss.MRD_WEIGHT, lambda z: mrd(z, batch, base)))
    else:
        terms = t.free_guards(y, base, batch["sizes"])
        terms.update(loss.ordinary_energy_stats(y))
        local = terms["silence"] + .5 * terms["period"] + .01 * terms["sub50"]
        teacher_vjps = [(args.ctc_weight, lambda z: ctc(z, batch["texts"], batch["sizes"]))]
    profiles = _profiles(planner.brain).values()
    terms["phys"] = loss.physical_trust_region_loss(c, base, batch["frames"], profiles)
    terms["smooth"] = loss.smoothness_loss_v6(u, batch["frames"], is_female=batch["is_female"], controls=c)
    local = local + args.phys_weight * terms["phys"] + args.smooth_weight * terms["smooth"] + quiet["loss"]
    values = []
    dy = loss.v4.apply_detached_teacher_vjp(y, teacher_vjps, values=values)
    for name, value in zip(("ssl" if aligned else "ctc", "mrd"), values):
        terms[name] = value
    terms["loss"] = local.detach() + sum(wt * v for (wt, _), v in zip(teacher_vjps, values))
    # Single coherent all-reduce per step (covers nonfinite, clipping, CFL, silence, F0, objective).
    _coherent_failure([*wf_flags, ~torch.isfinite(terms["loss"])],
                      "nonfinite, n_over_1, CFL, settled silence, F0, objective")
    loss.silence_guard(quiet)
    torch.autograd.backward((y, local), (dy, None))
    norms = []
    for group in opt.param_groups:
        cap = 1. if (aligned or group["name"] != "motor") else .25
        norm = torch.nn.utils.clip_grad_norm_(group["params"], cap)
        terms[group["name"] + "_grad"] = norm
        norms.append(norm)
    _coherent_failure([~torch.isfinite(n) for n in norms], "nonfinite motor, glot, body, prop gradients")
    opt.step()
    terms.update(nu=nu, n_over_1=over, quiet_windows=y.new_tensor(quiet["count"]),
                 quiet_p95=quiet["p95"] if quiet["count"] else y.new_zeros(()))
    return {k: val.detach() for k, val in terms.items()}


def _rng(device):
    kind, state, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, state.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(rng, device):
    random.setstate(rng["python"])
    kind, state, pos, has_gauss, cached = rng["numpy"]
    np.random.set_state((kind, np.array(state, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def _loss_weights(args):
    return dict(loss.WEIGHTS, L_low=args.low_weight, L_4band=args.fourband_weight, L_hb=args.hb_weight)


def _contract(args, world):
    keys = ("steps", "seed", "lr", "warmup_steps", "batch_size", "ordinary_batch_size",
            "crop_frames", "max_ordinary_frames", "corpus_weights", "ordinary_frac", "ctc_weight",
            "ckpt_every", "val_every", "cache_dirs", "allow_relaxed_gate", "panel", "paired_eval_panel",
            "trace_dir", "paired_eval_trace_dir", "bin", "mrd",
            "freeze_backbone_steps", *WEIGHT_DEFAULTS)
    return dict(world=world, guards=GUARDS, bounds=BOUNDS, weights=_loss_weights(args),
                sidecar=t.SCHEMA, retarget=RETARGET,
                **{k: str(getattr(args, k)) if isinstance(getattr(args, k), Path)
                   else getattr(args, k) for k in keys})


def atomic_checkpoint(path, state):
    """Publish complete immutable versions first, then replace the latest link."""
    path = _inside(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        tmp = Path(file.name)
        try:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
            tmp_latest = path.parent / f".latest_{os.getpid()}.pt"
            os.link(tmp, tmp_latest)
            os.replace(tmp, path)
            os.replace(tmp_latest, path.parent / "latest.pt")
        finally:
            tmp.unlink(missing_ok=True)
            (path.parent / f".latest_{os.getpid()}.pt").unlink(missing_ok=True)


@torch.no_grad()
def _save(args, planner, optimizer, step, baseline, rank, world, device, parent, milestone):
    states = [None] * world if rank == 0 else None
    local = dict(rank=rank, cursor=step, rng=_rng(device))
    if world > 1:
        dist.gather_object(local, states, dst=0)
    else:
        states = [local]
    if rank == 0:
        b = planner.brain
        static = {name: dict(anchor=m.anchors.cpu(), realized=m.profiles().cpu(),
                             normalized_drift=m.drift().cpu(), names=m.names)
                  for name, m in _profiles(b).items()}
        checkpoint = dict(version=VERSION, brain_schema=BRAIN_SCHEMA, config=planner.cfg,
                          stage=planner.stage, enabled_heads=b.enabled_heads, bounds=BOUNDS,
                          static=static, parent=parent, cursor=step, ranks=states,
                          baseline=baseline, contract=_contract(args, world),
                          planner=planner.state_dict(), optimizer=optimizer.state_dict() if optimizer else None)
        name = "milestone" if milestone else "recovery"
        atomic_checkpoint(args.out_dir / f"{name}_{step:07d}.pt", checkpoint)
    if world > 1:
        dist.barrier()


def _load(args, planner, world):
    path = args.out_dir / "latest.pt" if args.resume else args.init_from_ckpt
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("config") != planner.cfg:
        raise ValueError("checkpoint and immutable profile config disagree")
    if state.get("brain_schema") == v5.BRAIN_SCHEMA_V52:
        if args.resume or state.get("schema") != t.SCHEMA:
            raise ValueError("v5.2 weights require explicit warm start and matching no-cavity schema")
        planner.load_from_v52_state_dict(state)
    else:
        if (state.get("version") != VERSION or state.get("brain_schema") != BRAIN_SCHEMA
                or state.get("bounds") != BOUNDS or args.stage == 0):
            raise ValueError("incompatible checkpoint version, head schema or physical bounds")
        planner.load_state_dict(state["planner"], strict=True)
        if args.resume:
            if (state["stage"] != args.stage or state["contract"] != _contract(args, world)
                    or state["enabled_heads"] != planner.brain.enabled_heads
                    or state["optimizer"] is None or len(state["ranks"]) != world
                    or any(r["rank"] != i or r["cursor"] != state["cursor"]
                           for i, r in enumerate(state["ranks"]))):
                raise ValueError("incomplete checkpoint or changed resume contract")
        elif args.stage < state["stage"]:
            raise ValueError("cannot silently discard enabled heads")
    planner.set_stage(args.stage)
    return state


@torch.no_grad()
def render_panel(clips, refs, planner, tract, device):
    """Render resolved ordinary plans on the same per-clip streams as dev16."""
    encoder = planner.encoder
    if refs is None:
        # Frozen enrollment has z=0, unit scale and no ordinary F0 retargeting.
        body, prop, gp, level = encoder.body, encoder.prop, encoder.glot, encoder.level
        scale, z = body.new_ones(2), body.new_zeros(2, v5.SPK_DIM)
    else:
        body, prop, gp, _, scale, level, z = encoder(
            *refs, is_female=torch.tensor([False, True], device=device))[:7]
    pending = {}
    for uid, sex, n, bp, x, stream in clips:
        i = int(sex == "female")
        row = slice(i, i + 1)
        u = planner.brain(x, bp, z[row])
        stream.wait_stream(torch.cuda.current_stream(device))
        u.record_stream(stream)
        with torch.cuda.stream(stream):
            xi = t.gate._make_noise_v4(uid, n * 2, device)
            xs, aux, c, ref = planner.brain.physical_controls(
                u, bp, body[row], prop[row], gp[row], n, xi, l_scale=scale[row], retarget_f0=False)
            y = propagate(tract(*xs, **aux), c["prop"] if planner.stage else prop[row].detach(), level[row])
            pending[uid] = stream, y, ref["Psub"]
    raw = {}
    for uid, (stream, y, ps) in pending.items():
        stream.synchronize()
        if not torch.isfinite(y).all() or not y.any():
            raise FloatingPointError(f"invalid evaluation waveform {uid}")
        loss.silence_guard(loss.settled_silence(y, ps, torch.tensor([y.size(1)], device=device)))
        raw[uid] = y[0].cpu().numpy()
    return raw


def _panels(panel, planner, tract, scorer, device):
    raw = render_panel(panel.clips, panel.refs, planner, tract, device)
    return t.score(panel.panel_key, panel.items, raw, scorer)


@torch.no_grad()
def _evaluate(args, planner, tract, panels, val, requests, device, rank, world, step, baseline):
    planner.eval()
    # Whole transcripts, the same global 64 queries, and exact native endpoints.
    local = []
    indices = list(range(rank, len(requests), world))
    mb = min(8, args.ordinary_batch_size)
    for j in range(0, len(indices), mb):
        idx = indices[j:j + mb]
        examples = [val[requests[i]] for i in idx]
        batch = t.to_device(t.collate(examples), device, 42)
        y, _, base, _ = planner(batch, tract)
        loss.silence_guard(loss.settled_silence(y, base["Psub"], batch["lengths"]))
        for i, row, wav in zip(idx, examples, y):
            uid = f"{requests[i][0]}_{row['id']}"
            item = dict(id=uid, text=row["text"], cat=row["dataset"],
                        body="female" if row["is_female"] else "male")
            local.append((i, item, wav[:row["samples"]].cpu().numpy()))
    gathered = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(local, gathered, dst=0)
    else:
        gathered = [local]
    failure = [None]
    if rank == 0:
        try:
            records = sorted(record for group in gathered for record in group)
            items = [item for _, item, _ in records]
            raw = {item["id"]: wav for _, item, wav in records}
            if any(Path(it["id"]).name != it["id"] for it in items):
                raise ValueError("unsafe panel filename")
            if not all(np.isfinite(wav).all() and np.any(wav) for wav in raw.values()):
                raise FloatingPointError("nonfinite or silent ordinary validation waveform")
            scorer = t.Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
            results = {p.panel_key: _panels(p, planner, tract, scorer, device) for p in panels}
            results["val_ordinary_64"] = t.score("val_ordinary_64", items, raw, scorer)
            del scorer
            drift = _prop_drift(planner)
            for name, result in results.items():
                metrics = result["overall"]
                # t.score already reports the four full-waveform energy shares.
                metrics.update(drift)
                # Optional read-only paired judge results. No scorer gradients.
                if args.judge_dir:
                    path = args.judge_dir / f"{name}_step{step}.json"
                    if path.is_file():
                        scores = json.loads(path.read_text())
                        for k in ("scoreq", "pq"):
                            if not math.isfinite(scores[k]):
                                raise ValueError(f"invalid judge result: {path}")
                            metrics[k] = scores[k]
                result["step"] = step
                result["promotion_ok"] = check_panel(metrics, baseline.get(name))
                reference = baseline.setdefault(name, metrics.copy())
                # Keep UV2/WER pinned to step 0. Compare both independent
                # judge deltas with the same previously accepted checkpoint.
                if result["promotion_ok"] and "scoreq" in metrics and "pq" in metrics:
                    reference.update(scoreq=metrics["scoreq"], pq=metrics["pq"])
                dest = args.out_dir / f"{name}_step{step}.json"
                tmp_json = args.out_dir / f".{name}_step{step}.json.tmp"
                with tmp_json.open("w") as f:
                    json.dump(result, f, allow_nan=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_json, dest)
        except Exception as exc:
            failure[0] = repr(exc)
    if world > 1:
        dist.broadcast_object_list(failure, src=0)
    if failure[0]:
        raise RuntimeError(f"milestone {step} failed: {failure[0]}")
    planner.train()


def _make_panels(args, cfg, device, meta):
    panels = [t.Dev16(args, cfg, device, meta)]
    if args.paired_eval_panel:
        other = argparse.Namespace(**vars(args))
        other.panel = args.paired_eval_panel
        other.trace_dir = args.paired_eval_trace_dir or args.trace_dir
        panels.append(t.Dev16(other, cfg, device, meta, panel_key=t.PAIRED_KEY))
    return panels


def _report(totals, counter, start, args, step, lr, rank, world, device, writer, planner):
    report = {}
    for domain, (count, values) in totals.items():
        peaks = torch.stack([values[k] for k in ("nu", "quiet_p95")])
        sums = {k: v for k, v in values.items() if k not in ("nu", "quiet_p95")}
        summary = torch.stack([x.float() for x in sums.values()])
        if world > 1:
            dist.all_reduce(summary)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        stats = {k: val if k == "quiet_windows" else val / (world * count)
                 for k, val in zip(sums, summary.tolist())}
        nu, worst_quiet = peaks.tolist()
        stats.update(nu=nu, quiet_p95=worst_quiet if stats["quiet_windows"] else None)
        report[domain] = stats
    seconds = time.monotonic() - start
    rates = counter.metrics(seconds, device)
    if rank == 0:
        report["prop_profile"] = _prop_drift(planner)
        metrics = dict(step=step, lr=lr, eta_s=(args.steps - step) / rates["steps_s"], **rates, **report)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        with (args.out_dir / "train.jsonl").open("a") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        if writer is not None:
            for domain, entries in {**report, "speed": rates}.items():
                for key, value in entries.items():
                    if value is not None:
                        writer.add_scalar(f"{domain}/{key}", value, step)
            writer.flush()


def train(args, device, rank, world):
    cfg = json.loads(args.config.read_text())
    dataset, val, metas, ids = _data(args, cfg, rank, world)
    use_gc = (device.type != "cuda") or (torch.cuda.get_device_properties(device).total_memory < 60 * 2**30)
    planner = PlannerV6(metas[0], cfg, stage=args.stage, grad_checkpoint=use_gc)
    ck = None if args.from_rust else _load(args, planner, world)
    if args.from_rust:
        planner.set_stage(args.stage)
    planner.to(device)
    opt = optimizer_for(planner, args.lr, args.profile_lr_scale) if args.stage else None
    cursor, baseline = 0, {}
    parent = "rust_init" if args.from_rust else str(args.init_from_ckpt)
    if args.resume:
        opt.load_state_dict(ck["optimizer"])
        cursor, baseline, parent = ck["cursor"], ck["baseline"], ck["parent"]
    if rank == 0:
        w._extension()
    if world > 1:
        dist.barrier()
    tract = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=args.ckpt_every)
    if not args.stage:
        legacy = v5.Planner(metas[0], cfg, z_bound=0., brain_schema=v5.BRAIN_SCHEMA_V52)
        legacy.load_state_dict(ck["planner"])
        legacy.set_encoder_frozen(True)
        examples = []
        for sex in v5.SEXES:
            ci, i = next((ci, j) for ci, meta in enumerate(metas) for j in meta["queries"]["train"]
                         if meta["index"]["train"][j]["body"] == sex)
            examples.append(dataset[ci, i, False, args.seed])
        batch = t.to_device(t.collate(examples), device, args.seed)
        error = verify_v52_identity(planner.eval(), legacy.to(device).eval(), batch, tract)
        if rank == 0:
            print(f"v5.2 identity max_abs={error}", flush=True)
        del legacy
    requests = t.val_ordinary_64(metas, [q["val"] for q in ids])
    panels = _make_panels(args, cfg, device, metas[0]) if rank == 0 else []
    # Register the whole backbone before freezing so DDP can reduce it on thaw.
    starts_frozen = args.stage == 2 and cursor < args.freeze_backbone_steps
    model = (DistributedDataParallel(planner, device_ids=[device.index], broadcast_buffers=False,
                                     find_unused_parameters=starts_frozen)
             if world > 1 and args.stage else planner)
    writer = None
    if rank == 0 and args.stage:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ModuleNotFoundError as exc:
            if exc.name != "tensorboard":
                raise
            warnings.warn("TensorBoard unavailable. Recording metrics in train.jsonl.", RuntimeWarning)
        else:
            writer = SummaryWriter(str(args.out_dir / "tensorboard"),
                                   purge_step=cursor + 1 if args.resume else None)
    try:
        if not args.resume:
            _evaluate(args, planner, tract, panels, val, requests, device, rank, world, 0, baseline)
            _save(args, planner, opt, 0, baseline, rank, world, device, parent, True)
        if not args.stage or cursor == args.steps:
            return
        batches = t.Batches(metas, [q["train"] for q in ids], args, rank, world, start_step=cursor)
        loader_kw = dict(prefetch_factor=4) if args.workers else {}
        loader = torch.utils.data.DataLoader(
            dataset, batch_sampler=batches, collate_fn=t.collate, pin_memory=True, num_workers=args.workers,
            generator=torch.Generator().manual_seed(args.seed + rank),
            multiprocessing_context="spawn" if args.workers else None, **loader_kw)
        mem_limit = int(.85 * torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 0
        teachers = (loss.LossV6(device, weights=_loss_weights(args)), loss.v4.v3.WavLM12Match(
            device, band_weights=(0., .4, .6), cmn="mid").eval(),
            loss.v4.Wav2Vec2CTCLoss(device).eval(), loss.load_frozen_mrd(args.mrd, device))
        teachers[2].load(device)
        if rank == 0:
            print(f"MRD feature matching weight={loss.MRD_WEIGHT if teachers[3] else 0.}", flush=True)
        if args.resume:
            _restore_rng(ck["ranks"][rank]["rng"], device)
        if ck is not None:
            del ck
        start, counter, totals = time.monotonic(), Throughput(), {}
        for step, host in enumerate(loader, cursor + 1):
            _set_backbone_step(planner, step, args.freeze_backbone_steps)
            lr = t._learning_rate(args, step, args.steps)
            for group in opt.param_groups:
                group["lr"] = lr * group["lr_scale"]
            batch = t.to_device(host, device, args.seed)
            domain = "aligned" if "pcm" in batch else "ordinary"
            terms = _update(args, model, planner, batch, tract, teachers, opt)
            counter.add(domain, len(host["sizes"]), sum(host["sizes"]))
            if domain not in totals:
                totals[domain] = [0, {k: torch.zeros((), device=device) for k in terms}]
            totals[domain][0] += 1
            accum = totals[domain][1]
            for k, v in terms.items():
                if k in ("nu", "quiet_p95"):
                    torch.maximum(accum[k], v, out=accum[k])
                else:
                    accum[k] += v
            if mem_limit and torch.cuda.memory_reserved(device) > mem_limit:
                torch.backends.cuda.cufft_plan_cache.clear()
                torch.cuda.empty_cache()
            due = step % args.val_every == 0 or step == args.steps
            report = due or step == cursor + 1 or step % args.log_every == 0
            if report:
                _report(totals, counter, start, args, step, lr, rank, world, device, writer, planner)
            if due:
                _evaluate(args, planner, tract, panels, val, requests, device, rank, world, step, baseline)
            if due or (args.save_every and step % args.save_every == 0):
                _save(args, planner, opt, step, baseline, rank, world, device, parent, due)
            if report:
                start, counter, totals = time.monotonic(), Throughput(), {}
    finally:
        if writer:
            writer.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=(0, 1, 2), type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dirs", required=True, help="comma-separated gated no-cavity v5 sidecars")
    p.add_argument("--allow-relaxed-gate", action="store_true")
    p.add_argument("--corpus-weights")
    p.add_argument("--config", type=Path, default=v5.CONFIG)
    p.add_argument("--panel", type=Path, default=t.PANEL)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=t.BIN)
    p.add_argument("--paired-eval-panel", type=Path)
    p.add_argument("--paired-eval-trace-dir", type=Path)
    p.add_argument("--mrd", type=Path, help="optional, panel-disjoint disc_v6.pt")
    p.add_argument("--judge-dir", type=Path, help="optional {panel}_step{step}.json with scoreq and pq")
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument("--init-from-ckpt", type=Path)
    start.add_argument("--from-rust", action="store_true")
    start.add_argument("--resume", action="store_true")
    p.add_argument("--ctc-weight", type=float, default=.15)
    p.add_argument("--lr", type=float, default=3e-4)
    for key, default in WEIGHT_DEFAULTS.items():
        p.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    for key, default in dict(batch_size=96, ordinary_batch_size=24, steps=200, seed=42,
                             warmup_steps=25, freeze_backbone_steps=15, workers=1, val_every=40, log_every=10,
                             save_every=20, crop_frames=400, max_ordinary_frames=750).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.set_defaults(ordinary_frac=.25, ckpt_every=16, build_traces=False)
    args = p.parse_args(argv)
    if not .15 <= args.ctc_weight <= .25:
        p.error("CTC must be in [0.15, 0.25]")
    if args.resume and not args.stage:
        p.error("stage 0 requires a v5.2 warm start")
    if args.from_rust and not args.stage:
        p.error("stage 0 requires a v5.2 warm start")
    if args.freeze_backbone_steps < 0 or any(
            not math.isfinite(getattr(args, k)) or getattr(args, k) < 0 for k in WEIGHT_DEFAULTS):
        p.error("expected nonnegative freeze steps, weights and profile learning rate scale")
    if (not math.isfinite(args.lr) or args.lr <= 0
            or min(args.steps, args.batch_size, args.ordinary_batch_size, args.log_every, args.val_every) < 1
            or min(args.warmup_steps, args.workers, args.save_every, args.max_ordinary_frames, args.seed) < 0
            or (args.crop_frames and (args.crop_frames < 9 or args.crop_frames % 2))):
        p.error("invalid training dimensions, learning rate or cadence")
    args.out_dir = _inside(args.out_dir)
    if any(not r.strip() for r in args.cache_dirs.split(",")):
        p.error("empty cache directory")
    roots = t.cache_roots(args)
    args.cache_dir = roots[0]
    weights = ([float(x) for x in args.corpus_weights.split(",")] if args.corpus_weights
               else ([.4, .6] if len(roots) == 2 else [1.] * len(roots)))
    if len(weights) != len(roots) or not all(math.isfinite(v) and v > 0 for v in weights):
        p.error("expected one positive finite weight per cache")
    args.corpus_weights = [v / sum(weights) for v in weights]
    if args.mrd and not args.mrd.is_file():
        warnings.warn("MRD checkpoint absent, feature matching disabled", RuntimeWarning)
        args.mrd = None
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Plan B training requires CUDA")
    world, rank, local = (int(os.getenv(k, default)) for k, default in
                          (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.cufft_plan_cache.max_size = 128
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(minutes=30))
    clean = False
    try:
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=args.resume)
        if world > 1:
            dist.barrier()
        # Keep multiprocessing sockets short (<107 bytes AF_UNIX limit) and reuse
        # pre-configured shared caches for heavy weights/extensions.
        env_tmp = os.environ.get("TMPDIR", "")
        tmp_root = env_tmp if (env_tmp and len(env_tmp) <= 60) else "/tmp"
        tempfile.tempdir = tmp_root
        os.environ["TMPDIR"] = tmp_root
        for env in ("TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                    "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "CUDA_CACHE_PATH"):
            os.environ.setdefault(env, str(args.out_dir / env.lower()))
        train(args, device, rank, world)
        clean = True
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if dist.is_initialized() and clean:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

