"""Unified 200 Hz Route A trainer. Use --from-rust for a new run.
Only v7 checkpoints are accepted for warm starts or exact optimizer resume.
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
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from .brain_v7 import (BOUNDS, BRAIN_SCHEMA, CFL, HZ, OQ_BIAS_SCALE, SHARP_BIAS_SCALE,
                       PlannerV7, UnifiedTract, v5, wave)
from .text_features import TextCache, align_words, clip_text
from . import loss_v7 as loss
from exp_phys.diff_fdtd import train_diff_brain_v5 as t
from exp_phys.diff_fdtd.eval_brain_v5_dev16 import ensure_panel_traces
from exp_phys.diff_fdtd.build_base_phys_sidecar_v5 import profiles, read_trace_v5
from exp_phys.prosody_v6.dataset_prosody import source_rate

HERE = Path(__file__).resolve().parent
VERSION = 1
GUARDS = dict(disable_cavity=True, detach_f0_waveform=True, n_over_1=0,
              nu_lt=CFL, true_flutter_max=.28, silence_p95_max=loss.SILENCE_MAX)
RETARGET = False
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


@torch.no_grad()
def guard_plan(x, mean, std, valid, ids, panel, *, mean_z_max=5.0, p99_z_max=25.0):
    """Check the distribution of native 100 Hz knots, excluding all padding."""
    if x.ndim != 3 or x.size(-1) != 30 or len(ids) != len(x):
        raise ValueError(f"{panel}: expected [B,T,30] planner features and B clip IDs")
    if (not torch.is_tensor(valid) or valid.dtype != torch.bool or valid.shape != x.shape[:2]
            or valid.device != x.device or not len(x) or not valid.any(1).all()):
        raise ValueError(f"{panel}: expected a nonempty boolean valid mask per clip")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    mean, std = (torch.as_tensor(v, device=x.device, dtype=dtype) for v in (mean, std))
    if mean.ndim != 1 or std.ndim != 1:
        raise ValueError(f"{panel}: expected planner mean and std vectors")
    mean, std = mean[:30], std[:30]
    if mean.shape != (30,) or not torch.isfinite(mean).all():
        raise ValueError(f"{panel}: invalid planner mean")
    if std.shape != (30,) or not (torch.isfinite(std) & (std >= 0)).all():
        raise ValueError(f"{panel}: expected nonnegative finite planner std")
    z = (x[valid].to(dtype) - mean) / std.clamp_min(1e-4)
    mean_z = z.mean(0)
    p99_z = torch.quantile(z.abs(), .99, dim=0)
    bad = ~((mean_z.abs() <= mean_z_max) & (p99_z <= p99_z_max))
    if bad.any():
        j = int(bad.nonzero()[0, 0])
        a = z[:, j].abs()
        limit = mean_z_max if mean_z[j].abs() > mean_z_max else p99_z_max
        rows = valid.nonzero()[(a > limit) | ~torch.isfinite(a), 0].unique().tolist()
        raise ValueError(f"{panel} col={j} mean_z={mean_z[j]:.6g} p99_z={p99_z[j]:.6g} "
                         f"max_z={a.max():.6g} ids={[ids[i] for i in rows]}")


def gather_to_root(local, rank, world):
    if world == 1:
        return [local]
    results = [None] * world if rank == 0 else None
    dist.gather_object(local, results, dst=0)
    return results


def rank_zero(action, rank, world):
    """Return a small result or report the same failure to all waiting ranks."""
    if world == 1:
        return action()
    reply = [None, None]
    if rank == 0:
        try:
            reply[0] = action()
        except Exception as exc:
            reply[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(reply, src=0)
    if reply[1]:
        raise RuntimeError(reply[1])
    return reply[0]


def guard_panel(plans, meta, panel, *, rank=0, world=1):
    """Check one distribution, independent of shard assignment and padding."""
    if world > 1:
        # Serialize just the native slices, never an entire mmap or padded batch.
        shards = gather_to_root([(uid, x.detach().cpu().numpy()) for uid, x in plans], rank, world)
        return rank_zero(lambda: guard_panel(
            [(uid, torch.from_numpy(x)) for shard in shards for uid, x in shard], meta, panel), rank, world)
    if not plans:
        raise ValueError(f"{panel}: empty planner panel")
    ids, tensors = zip(*plans)
    x = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    lengths = torch.tensor(list(map(len, tensors)), device=x.device)
    guard_plan(x, meta["feat_mean"], meta["feat_std"], loss._knots(lengths, x.size(1)), ids, panel)


class ClipsV7(t.Clips):
    """Keep the B1 mmap, disjoint reference selection, crop RNG and endpoints."""

    text_path = None
    text_cache = None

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
                    dataset=dataset, target_sr=rate)
        off = row["offsets"]
        a, mid, end = sc["offsets"][j]
        if ordinary:
            bp, n = sc["base_phys"][mid:end], int(sc["ordinary_samples"][j])
            start = off["ordinary"]
            plan = data["ordinary"][start:start + row["ordinary_frames"]]
        else:
            bp, n = sc["base_phys"][a:mid], row["samples"]
            full = v5.unpack_controls_v5(bp)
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
            # align_v3_mms calls the aligned 100 Hz count "frames".
            plan_frames = row["plan_frames"] if "plan_frames" in row else row["frames"]
            end_plan = off["plan"] + plan_frames
            stop_pitch = start + (len(bp) + 1) // 2
            stop_plan = min(end_plan, start + len(bp) // 2 + 1)
            if (stop_pitch > end_plan or stop_plan > len(data["plan"])
                    or any(stop_pitch > len(data[k]) for k in t.PITCH)):
                raise ValueError(f"{row['id']}: truncated aligned plan or pitch")
            plan = data["plan"][start:stop_plan]
            item.update({k: data[k][start:stop_pitch] for k in t.PITCH})
        expected = (n + 479) // 480
        extra = n % 480 == 0 and len(plan) == expected + 1
        if len(bp) != (n + 239) // 240 or (len(plan) != expected and not extra):
            raise ValueError(f"{row['id']}: 100 Hz plan and 200 Hz endpoints disagree")
        if self.text_path is not None:
            if self.text_cache is None:
                self.text_cache = TextCache(self.text_path)
            item["text_features"] = clip_text(self.text_cache,row,data,j,len(bp),
                                                start=0 if ordinary else left,ordinary=ordinary)
        return dict(item, base_phys=bp, plan=plan[:, :30], samples=n)


def collate(items):
    # No enrollment deltas in this schema. Avoid loading and transferring
    # three reference mel tensors per clip for a guaranteed zero code.
    sizes = [r["samples"] for r in items]
    lengths = torch.tensor(sizes)
    batch = dict(ids=[r["id"] for r in items], texts=[r["text"] for r in items],
                 dataset=[r["dataset"] for r in items], sizes=sizes, lengths=lengths,
                 plan_lengths=torch.tensor([len(r["plan"]) for r in items]),
                 frames=(lengths+239)//240, control_hz=HZ,
                 is_female=torch.tensor([r["is_female"] for r in items]),
                 target_sr=torch.tensor([r["target_sr"] for r in items]))
    for key in ("base_phys","plan")+(("pcm",*t.PITCH) if "pcm" in items[0] else ()):
        batch[key] = torch.nn.utils.rnn.pad_sequence([r[key] for r in items],batch_first=True)
    if "text_features" in items[0]:
        batch["text_features"] = torch.nn.utils.rnn.pad_sequence(
            [r["text_features"] for r in items],batch_first=True)
    return batch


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
    train = ClipsV7(roots, metas, "train", cfg, panels, args.crop_frames)
    val = ClipsV7(roots, metas, "val", cfg, panels)
    train.text_path = val.text_path = args.text_cache
    return train, val, metas, ids[0]


def _profiles(brain):
    return dict(glot=brain.glot_profile, body=brain.body_profile, prop=brain.prop_profile)


def optimizer_for(planner, lr, profile_lr_scale=20., weight_decay=None):
    if planner.stage == 0:
        raise ValueError("identity stage has no optimizer updates")
    brain = planner.brain
    profiles = {name: [m.raw] for name, m in _profiles(brain).items()}
    for name in ("oq_offset_bias", "sharp_offset_bias"):
        bias = getattr(brain, name, None)
        if bias is not None and bias.requires_grad:
            profiles["glot"].append(bias)
    # Keep all stage-2 parameters in their original group throughout the freeze.
    static = {p for params in profiles.values() for p in params}
    motor = [p for p in brain.parameters() if p not in static and p.requires_grad]
    if weight_decay is None:
        weight_decay = 0. if planner.stage == 1 else .01
    groups = [dict(name="motor", params=motor, lr_scale=1., lr=lr, weight_decay=weight_decay)]
    for name, params in profiles.items():
        groups.append(dict(name=name, params=params, lr_scale=profile_lr_scale,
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


@torch.no_grad()
def _profile_telemetry(planner):
    out = {}
    for key, mod in _profiles(planner.brain).items():
        d = mod.drift()
        p = mod.profiles().index_select(1, mod.cols)
        at_lo = (p <= mod.lo + 1e-4)
        at_hi = (p >= mod.hi - 1e-4)
        a = mod.anchors.index_select(1, mod.cols)
        # Only count clamp hits when the parameter actually moved off an anchor that wasn't already at bound.
        hits = ((at_lo & (a > mod.lo + 1e-4)) | (at_hi & (a < mod.hi - 1e-4))).sum().item()
        rms, peak = torch.stack((d.square().mean().sqrt(), d.abs().amax())).tolist()
        info = dict(drift_rms=rms, drift_max=peak, clamp_hits=int(hits))
        if key == "prop":
            info.update(prop_drift_rms=rms, prop_drift_max=peak)
        if key == "glot" and getattr(planner.brain, "profile_mode", "legacy") == "full":
            oq_b = (OQ_BIAS_SCALE * planner.brain.oq_offset_bias).tolist()
            sh_b = (SHARP_BIAS_SCALE * planner.brain.sharp_offset_bias).tolist()
            info["oq_bias_m"], info["oq_bias_f"] = round(float(oq_b[0]), 4), round(float(oq_b[1]), 4)
            info["sharp_bias_m"], info["sharp_bias_f"] = round(float(sh_b[0]), 4), round(float(sh_b[1]), 4)
        out[f"{key}_profile"] = info
    return out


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
    if baseline is not None:
        duv = baseline["utmosv2"] - current["utmosv2"]
        dwer = current["wer"] - baseline["wer"]
        if duv > .35 or dwer > .08:
            raise FloatingPointError(f"panel catastrophic regression (duv={duv:+.4f}, dwer={dwer:+.4f})")
    if flutter > .28:
        warnings.warn(f"true_flutter={flutter:.4f} exceeds 0.28: hold promotion for review", RuntimeWarning)
        return False
    if baseline is not None:
        duv = baseline["utmosv2"] - current["utmosv2"]
        dwer = current["wer"] - baseline["wer"]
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
    stats = controls["stats"]
    nu = stats[:,7].amax()
    over = (y.abs() > 1.).sum()
    bad_quiet = ~(silence["p95"] <= loss.SILENCE_MAX) if silence["count"] else nu.new_tensor(False, dtype=torch.bool)
    flags = [(stats[:,3:5]!=0).any(), ~torch.isfinite(y).all(), over != 0, ~(nu < CFL), bad_quiet,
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
    terms["smooth"] = loss.smoothness_loss_v7(u, batch["frames"], is_female=batch["is_female"], controls=c)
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
            "trace_dir", "paired_eval_trace_dir", "bin", "mrd", "text_cache",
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
def render_panel(clips, planner, tract, device, panel_text=None):
    """Render resolved ordinary plans on the same per-clip streams as dev16."""
    pending = {}
    for uid, sex, n, bp, x, stream in clips:
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            batch = dict(plan=x,base_phys=bp,sizes=[n],lengths=torch.tensor([n],device=device),
                         frames=None,plan_lengths=None,is_female=torch.tensor([sex=="female"],device=device),
                         noise=t.gate._make_noise_v4(uid,n*2,device))
            if panel_text is not None:
                batch["text_features"] = panel_text[uid]
            y,c,ref,_ = planner(batch,tract)
            pending[uid] = stream,y,ref["Psub"],c["stats"]
    raw = {}
    for uid, (stream,y,ps,stats) in pending.items():
        stream.synchronize()
        if (stats[:,3:5]!=0).any() or not (stats[:,7]<CFL).all():
            raise FloatingPointError(f"invalid physical replay {uid}")
        if not torch.isfinite(y).all() or not y.any():
            raise FloatingPointError(f"invalid evaluation waveform {uid}")
        loss.silence_guard(loss.settled_silence(y, ps, torch.tensor([y.size(1)], device=device)))
        raw[uid] = y[0].cpu().numpy()
    return raw


def _panels(panel, planner, tract, scorer, device):
    raw = render_panel(panel.clips, planner, tract, device, panel.text_features)
    return t.score(panel.panel_key, panel.items, raw, scorer)


@torch.no_grad()
def _evaluate(args, planner, tract, panels, val, requests, device, rank, world, step, baseline):
    planner.eval()
    # Whole transcripts, the same global 64 queries, and exact native endpoints.
    local = []
    indices = list(range(rank, len(requests), world))
    mb = min(8, args.ordinary_batch_size)
    if step == 0:
        examples_local = [val[requests[i]] for i in indices]
        guard_panel([(r["id"], r["plan"]) for r in examples_local],
                    dict(feat_mean=planner.brain.feat_mean, feat_std=planner.brain.feat_std),
                    "val_ordinary_64", rank=rank, world=world)
    for j in range(0, len(indices), mb):
        idx = indices[j:j + mb]
        examples = examples_local[j:j + mb] if step == 0 else [val[requests[i]] for i in idx]
        batch = t.to_device(collate(examples), device, 42)
        y, c, base, _ = planner(batch, tract)
        if (c["stats"][:,3:5]!=0).any() or not (c["stats"][:,7]<CFL).all():
            raise FloatingPointError("invalid validation solve")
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


def panel_words(panel_text, name, uid, frames):
    try:
        words = align_words(panel_text["features"][uid], panel_text["plan_word_timings"][uid],
                            frames, clock=1)
    except KeyError as exc:
        raise ValueError(f"{name}/{uid}: missing --panel-text-cache entry") from exc
    if not words.any():
        raise AssertionError(f"{name}/{uid}: panel text aligned to all zeros")
    return words


class UnifiedPanel:
    """Read existing diagnostic traces without constructing a legacy solver."""
    def __init__(self,args,cfg,device,panel_key,panel_text=None,*,rank=0,world=1,items=None):
        self.panel_key = panel_key
        self.items = items if items is not None else json.loads(args.panel.read_text())[panel_key]
        self.text_features = {} if panel_text is not None else None
        self.clips = []
        items = self.items[rank::world]
        if not items:
            return
        mapping = t.gate._mapping(cfg,self.items) if panel_key=="dev16" else profiles(cfg)
        plans = ensure_panel_traces(args.trace_dir,items,cfg,binary=args.bin,
                                    build_traces=False,need_plans=True,plan_cfg={})
        for row in items:
            uid,sex = row["id"],row["body"]
            trace = read_trace_v5(args.trace_dir,row)
            plan = plans[uid]
            if (plan["dt"]!=.01 or plan["base_f0"]!=t.gate.BASE_F0[sex]
                    or plan["n_frames"]!=len(trace[6])):
                raise ValueError(f"incompatible panel plan for {uid}")
            bp = torch.from_numpy(v5.pack_controls_v5(v5.prepare_controls(trace,mapping[sex])))[None]
            x = torch.from_numpy(plan["features"][:,:30])[None]
            if panel_text is not None:
                self.text_features[uid] = panel_words(panel_text, panel_key, uid, bp.size(1))[None].to(device)
            stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
            self.clips.append((uid,sex,len(trace[3]),bp.to(device),x.to(device),stream))


def _make_panels(args, cfg, device):
    text = (torch.load(args.panel_text_cache, map_location="cpu", weights_only=True)
            if args.panel_text_cache else None)
    panels = [UnifiedPanel(args,cfg,device,"dev16",text)]
    if args.paired_eval_panel:
        other = argparse.Namespace(**vars(args))
        other.panel = args.paired_eval_panel
        other.trace_dir = args.paired_eval_trace_dir or args.trace_dir
        panels.append(UnifiedPanel(other,cfg,device,t.PAIRED_KEY,text))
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
        report.update(_profile_telemetry(planner))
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
    planner = PlannerV7(metas[0], cfg, stage=args.stage, grad_checkpoint=use_gc)
    ck = None if args.from_rust else _load(args, planner, world)
    if args.from_rust:
        planner.set_stage(args.stage)
    planner.to(device)
    if args.text_cache is None:
        planner.brain.text_proj.requires_grad_(False)
        planner.brain.text_norm.requires_grad_(False)
    opt = optimizer_for(planner, args.lr, args.profile_lr_scale) if args.stage else None
    cursor, baseline = 0, {}
    parent = "rust_init" if args.from_rust else str(args.init_from_ckpt)
    if args.resume:
        opt.load_state_dict(ck["optimizer"])
        cursor, baseline, parent = ck["cursor"], ck["baseline"], ck["parent"]
    wave._torch_lib(planner.level)
    tract = UnifiedTract(args.ckpt_every)
    requests = t.val_ordinary_64(metas, [q["val"] for q in ids])
    panels = _make_panels(args, cfg, device) if rank == 0 else []
    for panel in panels:
        guard_panel([(uid, x[0]) for uid, _, _, _, x, _ in panel.clips], metas[0], panel.panel_key)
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
            dataset, batch_sampler=batches, collate_fn=collate, pin_memory=True, num_workers=args.workers,
            generator=torch.Generator().manual_seed(args.seed + rank),
            multiprocessing_context="spawn" if args.workers else None, **loader_kw)
        mem_limit = int(.85 * torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 0
        teachers = (loss.LossV7(device, weights=_loss_weights(args)), loss.v4.v3.WavLM12Match(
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
    p.add_argument("--text-cache", type=Path, help="optional frozen words_v2.pt")
    p.add_argument("--panel-text-cache", type=Path, help="aligned lexical inputs for diagnostic panels")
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
                             save_every=20, crop_frames=400, max_ordinary_frames=750, ckpt_every=16).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.set_defaults(ordinary_frac=.25, build_traces=False)
    args = p.parse_args(argv)
    if args.text_cache and not args.panel_text_cache:
        p.error("--text-cache requires --panel-text-cache")
    if args.stage == 2 and args.freeze_backbone_steps >= args.steps:
        p.error("stage 2 needs trainable backbone steps after warmup")
    if not .15 <= args.ctc_weight <= .25:
        p.error("CTC must be in [0.15, 0.25]")
    if not args.stage and not args.from_rust:
        p.error("stage 0 is a Rust replay")
    if args.freeze_backbone_steps < 0 or any(
            not math.isfinite(getattr(args, k)) or getattr(args, k) < 0 for k in WEIGHT_DEFAULTS):
        p.error("expected nonnegative freeze steps, weights and profile learning rate scale")
    if (not math.isfinite(args.lr) or args.lr <= 0
            or min(args.steps, args.batch_size, args.ordinary_batch_size, args.log_every, args.val_every, args.ckpt_every) < 1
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
        raise RuntimeError("Unified training requires CUDA")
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
        tmp_root = "/tmp"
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

