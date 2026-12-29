#!/usr/bin/env python3
"""Distill CHCV0008 (0.00 ms) into the deployable, text-only V7 Route A planner.

Launch with torchrun --standalone --nproc_per_node=4 distill_d1_v7.py
--from-rust --bundle d1_bundle_5000.pt --text-cache words_v2.pt
--trace-dir TRACES --dev16-teacher-wav-dir B_ref_chcv0008/dev16 --out-dir RUN.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import warnings

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from . import loss_v7 as guards
from . import teacher_enc_v7 as teacher
from . import text_features
from . import train_v7 as train
from .brain_v7 import BOUNDS_FULL, PlannerV7, UnifiedTract
from .teacher_enc_v7 import HOP, SR, LossTeacherD1, batch_indices, scheduler_for

WEIGHTS = dict(teacher.WEIGHTS, phys=.05, smooth=.01)
WEIGHT_NAMES = dict(abs_mel="mel", abs_mrstft="mrstft", abs_wavlm="wavlm",
                    L_4band="fourband", L_hb="hb", L_low="low")
R3_DEFAULTS = dict(profile_mode="legacy", phys_mode="legacy", dropout=0., text_dropout=0.,
                   weight_decay=.01, utt_band_weight=0., panel_text_cache=None)
R4_DEFAULTS = dict(dyn6_mode="legacy", shortcut_gain=1., allow_partial_text=False)
TEACHER_KEYS = ("teacher_ckpt", "teacher_ckpt_size", "teacher_step", "u_loss_weight",
                "u_only_steps", "u_loss_decay_steps", "init_profiles_from_teacher")


def loss_weights(args):
    weights = {key: getattr(args, WEIGHT_NAMES.get(key, key) + "_weight") for key in WEIGHTS}
    if args.utt_band_weight:
        weights["L_utt_band"] = args.utt_band_weight
    for name, key in teacher.EXTRA_LOSSES.items():
        val = getattr(args, key, 0.)
        if val:
            weights[name] = val
    return weights


def check_leakage(data, panels):
    ids = set(data["ids"])
    texts = {train.t.text_key(text) for text in data["texts"]}
    for name, rows in panels.items():
        for row in rows:
            if row["id"] in ids:
                raise ValueError(f"{name}: ID overlap with D1 bundle: {row['id']}")
            if train.t.text_key(row["text"]) in texts:
                raise ValueError(f"{name}: normalized transcript overlap with D1 bundle: {row['id']}")


def load_inputs(args):
    data = teacher.training_bundle(args)
    cache = text_features.TextCache(args.text_cache)
    # Both readers mmap. Own the selected tensors in RAM before starting the
    # crop worker so a cache miss cannot fault training data back in from NFS.
    if "plan_word_timings" not in data:
        raise ValueError("Bundle lacks plan_word_timings; pack with --text-cache")
    if len(data["plan_word_timings"]) != len(data["ids"]):
        raise ValueError("inconsistent plan_word_timings count")
    usable = 0
    for uid, spans in zip(data["ids"], data["plan_word_timings"]):
        if spans is None or uid not in cache.features:
            continue
        features = cache[uid]
        if (not len(spans) or features.shape != (len(spans), text_features.TEXT_DIM)
                or not torch.isfinite(features).all() or not features.any()):
            raise ValueError(f"{uid}: invalid lexical features or timing count")
        cache.features[uid] = features.detach().clone()
        usable += 1
    if usable == 0:
        raise ValueError("Zero usable text coverage between bundle plan_word_timings and --text-cache")
    if usable != len(data["ids"]) and not getattr(args, "allow_partial_text", False):
        raise ValueError(f"lexical coverage {usable}/{len(data['ids'])} requires --allow-partial-text")
    for key in ("plan", "base_phys", "wav", "plan_word_timings", "ref_mel",
                "f0_100hz", "voiced_100hz", "pitch_valid_100hz"):
        for i, x in enumerate(data.get(key, ())):
            if x is not None:
                data[key][i] = x.clone()
    pside = getattr(args, "pitch_sidecar", None)
    if pside is not None:
        ps = torch.load(pside, map_location="cpu", weights_only=True)
        assert ps["ids"] == data["ids"], "pitch_sidecar IDs mismatch bundle"
        for k in ("f0_100hz", "voiced_100hz", "pitch_valid_100hz"):
            data[k] = [x.clone() for x in ps[k]]
    f0_sm = float(getattr(args, "f0_scale_male", 1.0))
    f0_sf = float(getattr(args, "f0_scale_female", 1.0))
    if f0_sm != 1.0 or f0_sf != 1.0:
        f0_i = train.v5.BASE_PHYS_V5_SLICES["f0"][0]
        for i, is_f in enumerate(data["is_female"]):
            sc = f0_sf if is_f else f0_sm
            if sc != 1.0:
                bp = data["base_phys"][i].float()
                bp[:, f0_i] *= sc
                data["base_phys"][i] = bp.to(data["base_phys"][i].dtype)
    return data, cache


def crop_batch(data, indices, crop_frames, rng, text_cache=None, *, ref_seed=None):
    return teacher.crop_batch(data, indices, crop_frames, rng, with_text=True,
                              text_cache=text_cache, ref_seed=ref_seed)


def _host_batch(data, cache, indices, args, step, rank, world, device):
    rng = random.Random(args.seed + step * world + rank)
    host = crop_batch(data, indices, args.crop_frames, rng, cache)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        host = {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in host.items()}
    return host


def _static_parameters(brain):
    return [m.raw for m in train._profiles(brain).values()] + list(brain.static_biases)


def _teacher_checkpoint(args):
    state = torch.load(args.teacher_ckpt, weights_only=True, map_location="cpu", mmap=True)
    args.teacher_ckpt_size = args.teacher_ckpt.stat().st_size
    args.teacher_step = state["step"]
    return state


@torch.no_grad()
def _load_teacher(args, planner):
    state = _teacher_checkpoint(args)
    saved, brain = state["args"], planner.brain
    profile = saved.get("profile_mode", "legacy")
    # Match teacher_enc_v7.resume_checkpoint for pre-r4 full profiles.
    dyn6 = saved.get("dyn6_mode", "wide" if profile == "full" else "legacy")
    gain = saved.get("shortcut_gain", 1.)
    for key, actual, expected in (
            ("brain_schema", state.get("brain_schema"), brain.brain_schema),
            ("config", state.get("config"), planner.cfg),
            ("profile_mode", profile, brain.profile_mode),
            ("dyn6_mode", dyn6, brain.dyn6_mode),
            ("enabled_heads", state.get("enabled_heads", brain.enabled_heads), brain.enabled_heads)):
        if actual != expected:
            raise ValueError(f"teacher {key} mismatch")
    if not math.isclose(gain, planner.shortcut_gain, abs_tol=1e-6, rel_tol=0.):
        raise ValueError("teacher shortcut_gain mismatch")
    options = teacher.motor_options(args)
    for key, default in teacher.MOTOR_DEFAULTS.items():
        if saved.get(key, default) != options[key] or getattr(brain, key) != options[key]:
            raise ValueError(f"teacher {key} mismatch")
    if "bounds" in state and state["bounds"] != teacher.motor_bounds(options, profile):
        raise ValueError("teacher physical bounds mismatch")
    if brain.enable_ref_encoder and (saved.get("enrollment") != getattr(args, "enrollment", None)
                                     or saved.get("seed", args.seed) != args.seed):
        raise ValueError("teacher enrollment seed, bundle or query/reference IDs changed")

    # set_norm selects the first 30 features and applies the V5 std floor.
    # Reject malformed metadata before copy_ can broadcast a short vector.
    meta = state["meta"]
    for key in ("feat_mean", "feat_std"):
        vector = torch.as_tensor(meta.get(key, ()))
        if vector.ndim != 1 or len(vector) < getattr(brain, key).numel():
            raise ValueError(f"invalid teacher {key} shape")
    model = teacher.AudioTeacherPlannerV7(
        meta, **options, profile_mode=profile, dyn6_mode=dyn6, shortcut_gain=gain,
        include_energy=saved.get("include_energy", False),
        native_wavlm_interp=saved.get("native_wavlm_interp", False))
    if model.planner.cfg != planner.cfg or model.brain.enabled_heads != brain.enabled_heads:
        raise ValueError("reconstructed teacher config or enabled_heads mismatch")
    # Check the effective normalization and the buffers that will overwrite it.
    for key in ("feat_mean", "feat_std"):
        expected = getattr(brain, key).cpu()
        for value in (getattr(model.brain, key), state["model"].get(f"planner.brain.{key}")):
            if (value is None or value.shape != expected.shape or value.dtype != expected.dtype
                    or not torch.allclose(value, expected, atol=1e-6, rtol=0.)):
                raise ValueError(f"teacher {key} mismatch")
    teacher.check_ref_norm(brain, state["model"], "planner.brain.")
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False).to(planner.level.device)
    if brain.enable_ref_encoder or (args.from_rust and args.init_profiles_from_teacher):
        for dst, src in zip(_static_parameters(brain), _static_parameters(model.brain), strict=True):
            dst.copy_(src)
            if brain.enable_ref_encoder:
                dst.requires_grad_(False)
    if brain.enable_ref_encoder:
        for key in ("ref_encoder", "ref_static_head"):
            if hasattr(brain, key):
                module = getattr(brain, key)
                module.load_state_dict(getattr(model.brain, key).state_dict())
                module.eval().requires_grad_(False)
    return model


def _u_weight(args, step):
    """The first joint update uses the full weight, then decay over N steps."""
    elapsed = step - args.u_only_steps - 1
    if elapsed <= 0 or not args.u_loss_decay_steps:
        return args.u_loss_weight
    progress = min(1., elapsed / args.u_loss_decay_steps)
    return args.u_loss_weight * (.1 + .45 * (1. + math.cos(math.pi * progress)))


def train_step(model, criterion, batch, tract, optimizer, weights=WEIGHTS, *, first=False,
               phys_mode="legacy", teacher_model=None, u_w=0., u_only=False):
    planner = model.module if isinstance(model, DistributedDataParallel) else model
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        target = criterion.target_features(batch["pcm"], batch["sizes"])
        if teacher_model is not None:
            u_star = teacher_model.motor(batch, batch["pcm"], target.conditioning())
    # Shallow copy preserves the exact enrollment tensors passed to the teacher.
    inputs = {k: v for k, v in batch.items() if k != "pcm"}
    if u_only:
        _, _, _, u = model(inputs, tract=None)
        nu, over, failures = u.new_zeros(()), u.new_zeros((), dtype=torch.long), []
        terms = {}
    else:
        y, controls, base, u = model(inputs, tract)
        profiles = train._profiles(planner.brain)
        terms, quiet = criterion(y, batch, controls, base, u, target, profiles.values(), weights=weights,
                                 static_biases=planner.brain.static_biases,
                                 phys_mode=phys_mode, utt_band_weight=weights.get("L_utt_band", 0.))
        nu, over, failures = train.check_waveform(y, controls, quiet, defer_sync=True)
    if teacher_model is not None:
        failures.append(~torch.isfinite(u_star).all())
        valid = guards._knots(batch["frames"], u.size(1)).unsqueeze(-1)
        count = valid.sum() * u.size(-1)
        huber = F.smooth_l1_loss(u, u_star, beta=.5, reduction="none")
        u_loss = (huber * valid).sum() / count
        u_l1 = ((u.detach() - u_star).abs() * valid).sum() / count
        weighted = u_w * u_loss
        terms.update(loss=weighted if u_only else terms["loss"] + weighted, u_loss=u_loss, u_l1=u_l1,
                     u_w=u.new_full((), u_w), u_only=u.new_full((), float(u_only)))
    failures.append(~torch.isfinite(terms["loss"]))
    if first:
        failures.append(u.detach().ne(0).any())
    checks = "" if u_only else "physical flags, PCM, clipping, CFL, silence, F0, "
    if teacher_model is not None:
        checks += "teacher u_star, "
    train._coherent_failure(failures, checks + "loss, Rust identity")
    if not u_only:
        train.loss.silence_guard(quiet)
    terms["loss"].backward()
    text_norm = torch.stack([p.grad.norm() for p in planner.brain.text_proj.parameters()]).norm()
    terms.update(text_proj_grad=text_norm, nu=nu, n_over_1=over)
    norms = [text_norm] if teacher_model is not None else []
    for group in optimizer.param_groups:
        if u_only and group["name"] != "motor":
            continue
        norm = teacher.clip_group(group, u)
        terms[group["name"] + "_grad"] = norm
        norms.append(norm)
    train._coherent_failure([~torch.isfinite(n) for n in norms], "nonfinite motor, glot, body, prop gradients")
    optimizer.step()
    if not u_only:
        planner.brain.project_profiles()
    return {k: value.detach() for k, value in terms.items()}


def _contract(args, world):
    keys = ("steps", "seed", "lr", "warmup_steps", "min_lr_ratio", "profile_lr_scale",
            "freeze_backbone_steps", "batch_size", "crop_frames", "ckpt_every", *R3_DEFAULTS, *R4_DEFAULTS)
    b_stat = args.bundle.stat() if getattr(args, "bundle", None) and Path(args.bundle).exists() else None
    t_stat = args.text_cache.stat() if getattr(args, "text_cache", None) and Path(args.text_cache).exists() else None
    options = teacher.motor_options(args)
    bounds = teacher.motor_bounds(options, args.profile_mode)
    extra = {}
    # Omit an entirely default extension so older r4/r5 contracts compare exactly.
    if options != teacher.MOTOR_DEFAULTS:
        extra.update(options)
    if options["enable_ref_encoder"]:
        keys += ("enrollment", "eval_ref_bundle")
    if hasattr(args, "bundle_schema"):
        keys += ("bundle_schema", "bundle_id")
    if args.profile_mode == "full":
        extra["bias_scale_v"] = 2
    if args.phys_mode == "relaxed":
        extra["relaxed_static_trust"] = .02
    if getattr(args, "teacher_ckpt", None) is not None:
        if not hasattr(args, "teacher_step"):
            _teacher_checkpoint(args)
        keys += TEACHER_KEYS
    return dict(world=world, guards=train.GUARDS, bounds=bounds, weights=loss_weights(args),
                sidecar=train.t.SCHEMA, retarget=False, teacher=getattr(args, "bundle_schema", "CHCV0008 0.00 ms"),
                bundle_size=b_stat.st_size if b_stat else None,
                text_cache_size=t_stat.st_size if t_stat else None,
                **extra,
                **{k: str(v) if isinstance(v, Path) else v
                   for k, v in {**R3_DEFAULTS, **R4_DEFAULTS, **vars(args)}.items() if k in keys})


def _atomic_checkpoint(path, state):
    # Publish both names from one serialization on the destination filesystem.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".d1-") as directory:
        tmp = Path(directory) / path.name
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        latest = tmp.with_name("latest.pt")
        os.link(tmp, latest)
        os.replace(tmp, path)
        os.replace(latest, path.parent / "latest.pt")


@torch.no_grad()
def save_checkpoint(args, planner, optimizer, scheduler, step, meta, baseline, rank=0, world=1):
    local = dict(rank=rank, cursor=step, rng=train._rng(planner.level.device))
    if world > 1:
        ranks = [None] * world if rank == 0 else None
        dist.gather_object(local, ranks, dst=0)
    else:
        ranks = [local]
    if rank == 0:
        static = {name: dict(anchor=m.anchors.cpu(), realized=m.profiles().cpu(),
                             normalized_drift=m.drift().cpu(), names=m.names)
                  for name, m in train._profiles(planner.brain).items()}
        params = planner.state_dict()
        contract = _contract(args, world)
        options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                   if k not in TEACHER_KEYS or args.teacher_ckpt is not None}
        state = dict(version=train.VERSION, brain_schema=train.BRAIN_SCHEMA, config=planner.cfg,
                     stage=planner.stage, enabled_heads=planner.brain.enabled_heads, bounds=contract["bounds"],
                     static=static, parent=str(args.resume_from or "rust_init"),
                     cursor=step, step=step, ranks=ranks, rng=[r["rng"] for r in ranks],
                     contract=contract, baseline=baseline, meta=meta, args=options,
                     weights=loss_weights(args), model=params, planner=params,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        _atomic_checkpoint(args.out_dir / f"milestone_{step:07d}.pt", state)
    if world > 1:
        dist.barrier()


def resume_checkpoint(args, planner, optimizer, scheduler, rank=0, world=1):
    path = args.resume_from or args.out_dir / "latest.pt"
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    step = state["step"]
    contract = _contract(args, world)
    saved = state["contract"]
    # Before r4, full profiles always used the wider source ranges.
    if "dyn6_mode" not in saved and saved.get("profile_mode") == "full":
        if contract["dyn6_mode"] != "wide":
            raise ValueError("pre-r4 full checkpoint requires --dyn6-mode wide")
        saved = dict(saved, dyn6_mode="wide")
    saved = {**R3_DEFAULTS, **R4_DEFAULTS, **saved}
    if (state.get("version") != train.VERSION or state.get("brain_schema") != train.BRAIN_SCHEMA
            or state.get("bounds") != contract["bounds"] or state["config"] != planner.cfg
            or state["stage"] != 2 or state["enabled_heads"] != planner.brain.enabled_heads
            or saved != contract or state["cursor"] != step
            or state["scheduler"]["last_epoch"] != step or len(state["ranks"]) != world
            or any(r["rank"] != i or r["cursor"] != step for i, r in enumerate(state["ranks"]))):
        raise ValueError("incompatible V7 D1 checkpoint or changed training contract")
    for key in ("feat_mean", "feat_std"):
        if not torch.equal(getattr(planner.brain, key).cpu(), state["planner"][f"brain.{key}"]):
            raise ValueError(f"checkpoint would change guarded D1 normalization: {key}")
    teacher.check_ref_norm(planner.brain, state["planner"], "brain.")
    planner.load_state_dict(state["planner"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    train._restore_rng(state["ranks"][rank]["rng"], planner.level.device)
    return step, state["baseline"]


def _report(args, planner, step, lr, window, start, rank, world, writer):
    device = planner.level.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    n = len(window)
    means = [key for key in window[0] if key not in ("nu", "n_over_1")]
    sums = torch.stack([torch.stack([rec[k] for k in means]) for rec in window]).sum(0)
    over = torch.stack([rec["n_over_1"] for rec in window]).sum()
    peaks = torch.stack((torch.stack([rec["nu"] for rec in window]).max(),
                         sums.new_tensor(time.monotonic() - start)))
    if world > 1:
        dist.reduce(sums, dst=0)
        dist.reduce(over, dst=0)
        dist.reduce(peaks, dst=0, op=dist.ReduceOp.MAX)
    if rank:
        return
    nu, elapsed = peaks.tolist()
    record = dict(zip(means, (sums / (world * n)).tolist()))
    record.update(step=step, clips_s=n * args.batch_size / elapsed, s_step=elapsed / n,
                  eta_m=(args.steps - step) * elapsed / (60 * n), lr=lr, nu=nu,
                  n_over_1=int(over), **train._profile_telemetry(planner))
    if not record.get("u_only"):
        record["E_<300"], record["E_4-12k"] = record["E_lt300"], record["E_4_12k"]
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (args.out_dir / "train.jsonl").open("a") as log:
        print(line, file=log)
    if writer:
        for key, value in record.items():
            if isinstance(value, dict):
                for sub, number in value.items():
                    writer.add_scalar(f"{key}/{sub}", number, step)
            else:
                writer.add_scalar(f"train/{key}", value, step)
        writer.flush()


def _trace_clips(args, cfg, device, name, items, rank=0, world=1):
    opts = argparse.Namespace(panel=args.panel, trace_dir=args.trace_dir, bin=args.bin)
    if name == train.t.PAIRED_KEY:
        opts.panel, opts.trace_dir = args.paired_eval_panel, args.paired_eval_trace_dir
    # CPU and CUDA use the same bare planner stream and configured trace.
    return train.UnifiedPanel(opts, cfg, device, name, items=items, rank=rank, world=world).clips


def _panel_text(args):
    path = getattr(args, "panel_text_cache", None)
    if path is not None:
        return torch.load(path, map_location="cpu", weights_only=True)


def _trace_batches(args, cfg, device, name, rows, cache, panel_text=None, rank=0, world=1, batch_size=8):
    if panel_text is None:
        panel_text = _panel_text(args)
    if panel_text is None:
        for row in rows:
            timing = row.get("plan_word_timings", row.get("timeline", {}).get("plan_word_timings"))
            if timing is None or not len(timing):
                raise ValueError(f"{name}/{row['id']}: missing plan_word_timings, supply --panel-text-cache")
    clips = _trace_clips(args, cfg, device, name, rows, rank=rank, world=world)
    entries = []
    for idx, clip in zip(range(rank, len(rows), world), clips, strict=True):
        row = rows[idx]
        uid, sex, n, bp, plan, _ = clip
        if uid != row["id"] or bp.size(1) != (n + HOP - 1) // HOP:
            raise ValueError(f"{uid}: inconsistent evaluation trace")
        if panel_text is not None:
            words = train.panel_words(panel_text, name, uid, bp.size(1))
        else:
            tl = row.get("timeline", row)
            words = text_features.clip_text(cache, row, {"timelines": [tl]}, 0, bp.size(1), ordinary=True)
            if not words.any():
                raise ValueError(f"{name}/{uid}: no aligned lexical input, supply --panel-text-cache")
        ref = None
        if name == "dev16":
            path = args.dev16_teacher_wav_dir / f"{uid}.wav"
            wav, rate = sf.read(path, dtype="float32")
            if rate != SR or wav.shape != (n,) or not np.isfinite(wav).all() or not wav.any():
                raise ValueError(f"{path}: expected {n} finite mono CHCV0008 samples at 48 kHz")
            ref = dict(pcm=torch.from_numpy(wav)[None].to(device), sizes=[n],
                       lengths=torch.tensor([n], device=device),
                       frames=torch.tensor([bp.size(1)], device=device))
        bp0 = bp[0].to(device)
        f0_sc = float(getattr(args, "f0_scale_female", 1.0)) if sex == "female" else float(getattr(args, "f0_scale_male", 1.0))
        if f0_sc != 1.0:
            bp0 = bp0.clone()
            bp0[:, train.v5.BASE_PHYS_V5_SLICES["f0"][0]] *= f0_sc
        entries.append((idx, uid, sex, n, bp0, plan[0].to(device),
                        words.detach().to(device=device, dtype=torch.float32), ref))
    batches = []
    for start in range(0, len(entries), batch_size):
        chunk = entries[start:start + batch_size]
        item_indices = [e[0] for e in chunk]
        uids = [e[1] for e in chunk]
        sizes = [e[3] for e in chunk]
        lengths = torch.tensor(sizes, device=device)
        noises = [train.t.gate._make_noise_v4(uid, n * 2, device)[0] for uid, n in zip(uids, sizes)]
        batch = dict(ids=uids, sizes=sizes, lengths=lengths,
                     frames=(lengths + HOP - 1) // HOP,
                     plan_lengths=torch.tensor([e[5].size(0) for e in chunk], device=device),
                     base_phys=pad_sequence([e[4] for e in chunk], batch_first=True),
                     plan=pad_sequence([e[5] for e in chunk], batch_first=True),
                     text_features=pad_sequence([e[6] for e in chunk], batch_first=True),
                     is_female=torch.tensor([e[2] == "female" for e in chunk], device=device),
                     noise=pad_sequence(noises, batch_first=True))
        refs = [e[7] for e in chunk] if name == "dev16" else None
        batches.append((item_indices, batch, refs))
    return batches


def _ordinary_panel(args, cfg, data, cache, rank=0, world=1):
    opts = argparse.Namespace(**vars(args), cache_dirs=",".join(args.val_cache_dirs))
    _, val, metas, ids = train._data(opts, cfg, 0, 1)
    requests = train.t.val_ordinary_64(metas, [d["val"] for d in ids])
    check_leakage(data, {"val_ordinary_64": [val.rows[ci][idx] for ci, idx, _, _ in requests]})
    val.text_cache = cache
    items, batches = [], []
    for start in range(0, len(requests), 8):
        batch_idx = start // 8
        examples = []
        item_indices = []
        for offset, request in enumerate(requests[start:start + 8]):
            example = val[request]
            uid = f"{request[0]}_{example['id']}"
            row = dict(id=uid, text=example["text"], cat=example["dataset"],
                       body="female" if example["is_female"] else "male")
            if getattr(args, "enable_ref_encoder", False):
                source = val.rows[request[0]][request[1]]
                row.update(speaker=source["speaker"], recording_id=example["id"])
            items.append(row)
            item_indices.append(start + offset)
            if batch_idx % world == rank:
                if not example["text_features"].any():
                    raise ValueError(f"val_ordinary_64/{uid}: no aligned lexical input in --text-cache")
                examples.append(example)
        if batch_idx % world == rank:
            # Noise is keyed by the original ID in train._evaluate.
            batches.append((item_indices, train.collate(examples), None))
    return items, batches


def prepare_eval(args, cfg, device, data, cache, rank=0, world=1):
    if args.paired_eval_panel and not args.paired_eval_trace_dir:
        raise ValueError("--paired-eval-panel requires --paired-eval-trace-dir")
    rows = {"dev16": json.loads(args.panel.read_text())["dev16"]}
    if args.paired_eval_panel:
        key = train.t.PAIRED_KEY
        rows[key] = json.loads(args.paired_eval_panel.read_text())[key]
    check_leakage(data, rows)
    panels = {}
    panel_text = _panel_text(args)
    if args.val_cache_dirs:
        panels["val_ordinary_64"] = _ordinary_panel(args, cfg, data, cache, rank=rank, world=world)
    queries = [r for items in rows.values() for r in items]
    if "val_ordinary_64" in panels:
        queries.extend(panels["val_ordinary_64"][0])
    enrollment = teacher.eval_enrollment(args, data, queries)
    for name, items in rows.items():
        panels[name] = (items, _trace_batches(args, cfg, device, name, items, cache, panel_text,
                                             rank=rank, world=world))
    for name, (items, batches) in panels.items():
        if enrollment is not None:
            for indices, batch, _ in batches:
                ids = [items[j]["id"] for j in indices]
                batch.update(teacher.eval_ref_batch(enrollment, ids, batch["plan"].device))
        plans = [(uid, x[:n]) for _, batch, _ in batches
                 for uid, x, n in zip(batch["ids"], batch["plan"], batch["plan_lengths"].tolist())]
        train.guard_panel(plans, data["meta"], name, rank=rank, world=world)
    return panels


def _render(planner, tract, criterion, items, batches):
    planner = planner.module if isinstance(planner, DistributedDataParallel) else planner
    device = planner.level.device
    waves, scores = {}, {}
    for item_indices, inputs, refs in batches:
        if "noise" in inputs:
            batch = inputs
        else:
            batch = train.t.to_device(inputs, device, 42)
        y, controls, base, _ = planner(dict(batch, report_peak=True), tract)
        ref_pcm = None
        if refs is not None:
            ref_pcm = pad_sequence([r["pcm"][0] for r in refs], batch_first=True)
        quiet = train.loss.settled_silence(y, base["Psub"], batch["lengths"], target=ref_pcm)
        nu, _, flags = train.check_waveform(y, controls, quiet, defer_sync=True)
        if torch.stack(flags).any():
            raise FloatingPointError(f"invalid evaluation render for {items[item_indices[0]]['id']}")
        train.loss.silence_guard(quiet)
        for j, (idx, n) in enumerate(zip(item_indices, batch["sizes"], strict=True)):
            uid = items[idx]["id"]
            if uid in waves:
                raise ValueError(f"duplicate rendered clip id: {uid}")
            pcm = y[j:j + 1, :n]
            if not torch.isfinite(pcm).all() or not pcm.any():
                raise FloatingPointError(f"nonfinite or silent evaluation render for {uid}")
            waves[uid] = pcm[0].cpu().numpy()
            scores[uid] = dict(pre_peak_max=float(controls["pre_peak"][j]))
            if refs is not None:
                ref = refs[j]
                if "target" not in ref:
                    ref["target"] = criterion.target_features(ref["pcm"], ref["sizes"])
                f_j = int(batch["frames"][j].item())
                base_j = {k: v[j:j + 1, :f_j] if torch.is_tensor(v) and v.ndim >= 2 and v.size(1) == base["Psub"].size(1)
                          else (v[j:j + 1] if torch.is_tensor(v) else v)
                          for k, v in base.items()}
                mel = criterion._spectral(pcm, ref, base_j, mel_only=True)["abs_mel"]
                ssl = criterion.abs_wavlm(pcm, ref["sizes"], ref["target"])
                vals = torch.stack((mel, ssl))
                if not torch.isfinite(vals).all():
                    raise FloatingPointError(f"nonfinite evaluation D1 score for {uid}")
                mel_v, ssl_v = vals.tolist()
                scores[uid].update(abs_mel=mel_v, abs_wavlm=ssl_v, nu=float(nu))
    return waves, scores


def _score_panel(name, items, waves, scores, scorer, dest, step):
    from exp_phys.diff_fdtd import eval_multi_metrics as metrics

    if any(Path(uid).name != uid or not np.any(wav) for uid, wav in waves.items()):
        raise ValueError(f"{name}: invalid filename or silent waveform")
    _, audio = train.t.gate._write(dest, f"{name}_step{step}_wavs", waves, None, train.t.step0)
    result = train.t.gate._score(name, audio, items, scorer, train.t.step0)
    clips = result["clips"]
    for clip in clips:
        clip.update(scores.get(clip["id"], {}))
    paths = [audio[0] / (c["id"] + ".wav") for c in clips]
    samples = [(waves[c["id"]], SR) for c in clips]
    result["judges"] = {}
    for key, info in metrics.JUDGES.items():
        status = result["judges"][key] = metrics._provenance(*info)
        try:
            rows = metrics._optional_scores(key, paths, samples)
            if len(rows) != len(clips) or not all(math.isfinite(v) for r in rows for v in r.values()):
                raise ValueError("incomplete or nonfinite panel")
        except Exception as exc:
            status["unavailable"] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"{name} {key} unavailable: {exc}")
            continue
        for clip, row in zip(clips, rows, strict=True):
            clip.update(row)
    for group in ("overall", "male", "female"):
        rows = [r for r in clips if group == "overall" or r["body"] == group]
        result[group].update(metrics._aggregate(rows))
        if rows:
            result[group]["pre_peak_max"] = max(r["pre_peak_max"] for r in rows)
        if rows and "abs_mel" in rows[0]:
            for k in ("abs_mel", "abs_wavlm"):
                result[group][k] = sum(r[k] for r in rows) / len(rows)
            result[group]["nu"] = max(r["nu"] for r in rows)
    result.update(step=step, absolute_gain=True, control_hz=200, closed_loop=True,
                  disable_cavity=True, core_alloc=0, blind_audit="pending AB+BA")
    return result


@torch.no_grad()
def evaluate(args, planner, tract, criterion, panels, baseline, step, rank, world, writer=None):
    unwrapped = planner.module if isinstance(planner, DistributedDataParallel) else planner
    device = unwrapped.level.device
    rng = train._rng(device)
    training = unwrapped.training
    unwrapped.eval()
    try:
        local_payload, local_err = {}, None
        try:
            for name, (items, batches) in panels.items():
                local_payload[name] = _render(unwrapped, tract, criterion, items, batches)
        except Exception as exc:
            local_err = f"rank{rank}: {type(exc).__name__}: {exc}"
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, (local_err, local_payload))
        else:
            gathered = [(local_err, local_payload)]
        errors = [err for err, _ in gathered if err]
        if errors:
            raise RuntimeError("parallel eval render failed: " + "; ".join(errors))
        rank0_err = None
        if rank == 0:
            scorer = None
            try:
                scorer = train.t.Scorer(need_whisper=True, device=str(device),
                                        whisper_device=device.type, num_workers=0)
                for name, (items, _) in panels.items():
                    waves, scores = {}, {}
                    for _, payload in gathered:
                        pw, ps = payload[name]
                        for uid, wav in pw.items():
                            if uid in waves:
                                raise ValueError(f"{name}: duplicate gathered clip id {uid}")
                            waves[uid] = wav
                        scores.update(ps)
                    expected = {it["id"] for it in items}
                    if set(waves) != expected:
                        missing = sorted(expected - set(waves))[:5]
                        extra_ids = sorted(set(waves) - expected)[:5]
                        raise ValueError(f"{name}: gathered ID mismatch missing={missing} extra={extra_ids}")
                    if name == "dev16":
                        final_wavs = args.out_dir / f"{name}_step{step}_wavs"
                        with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=f".{name}_step{step}_") as tmp:
                            tmp_path = Path(tmp)
                            result = _score_panel(name, items, waves, scores, scorer, tmp_path, step)
                            staged = tmp_path / f"{name}_step{step}_wavs"
                            if final_wavs.exists():
                                import shutil
                                shutil.rmtree(final_wavs)
                            if staged.exists():
                                os.replace(staged, final_wavs)
                    else:
                        with tempfile.TemporaryDirectory() as tmp:
                            result = _score_panel(name, items, waves, scores, scorer, Path(tmp), step)
                    if name == "dev16":
                        result["teacher_dir"] = str(args.dev16_teacher_wav_dir)
                    overall = result["overall"]
                    overall.update(train._prop_drift(unwrapped))
                    if "audiobox_pq" in overall:
                        overall["pq"] = overall["audiobox_pq"]
                    result["promotion_ok"] = train.check_panel(overall, baseline.get(name))
                    reference = baseline.setdefault(name, overall.copy())
                    if result["promotion_ok"] and "scoreq" in overall and "pq" in overall:
                        reference.update(scoreq=overall["scoreq"], pq=overall["pq"])
                    path = args.out_dir / f"{name}_step{step}.json"
                    tmp_path = path.with_suffix(".json.tmp")
                    tmp_path.write_text(json.dumps(result, allow_nan=False, indent=2))
                    os.replace(tmp_path, path)
                    print(json.dumps(dict(step=step, panel=name, promotion_ok=result["promotion_ok"],
                                          **overall)), flush=True)
                    if writer:
                        for k, value in overall.items():
                            if isinstance(value, (float, int)):
                                writer.add_scalar(f"{name}/{k}", value, step)
            except Exception as exc:
                rank0_err = f"rank0 scoring: {type(exc).__name__}: {exc}"
            finally:
                del scorer
                del gathered
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.backends.cuda.cufft_plan_cache.clear()
        else:
            del gathered
        if world > 1:
            sync = [rank0_err, baseline if rank == 0 else None]
            dist.broadcast_object_list(sync, src=0)
            if sync[0]:
                raise RuntimeError(sync[0])
            if rank != 0:
                baseline.clear()
                baseline.update(sync[1])
        elif rank0_err:
            raise RuntimeError(rank0_err)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.cufft_plan_cache.clear()
        train._restore_rng(rng, device)
        unwrapped.train(training)


def _model_for_step(planner, step, freeze_steps, world, u_only_steps=0):
    train._set_backbone_step(planner, step, freeze_steps)
    if u_only_steps and not planner.brain.enable_ref_encoder:
        for param in _static_parameters(planner.brain):
            param.requires_grad_(step > u_only_steps)
    if world == 1:
        return planner
    device = planner.level.device
    return DistributedDataParallel(planner, device_ids=[device.index] if device.type == "cuda" else None,
                                   broadcast_buffers=False, find_unused_parameters=False)


def _motor_batch(host, device):
    # Keep the D1 input conversions, skipping 96 kHz noise for the unused tract.
    batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in host.items()}
    return teacher.float_inputs(batch)


def _writer(args, cursor):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as exc:
        warnings.warn(f"TensorBoard unavailable ({exc}). Logging to train.jsonl.")
        return None
    return SummaryWriter(str(args.out_dir / "tb"), purge_step=cursor + 1 if cursor else None)


def run(args, device, rank=0, world=1):
    if args.batch_size % world:
        raise ValueError("global --batch-size must be divisible by WORLD_SIZE")
    cfg = json.loads(args.config.read_text())
    if cfg.get("disable_cavity") is not True:
        raise ValueError("Route A requires disable_cavity=true")
    data, cache = load_inputs(args)
    # Preserve r4 initialization order, but reject a bad teacher before panel tracing.
    teacher_model = None
    if args.teacher_ckpt is None:
        panels = prepare_eval(args, cfg, device, data, cache, rank=rank, world=world)
    planner = PlannerV7(data["meta"], cfg, stage=2, grad_checkpoint=False, profile_mode=args.profile_mode,
                        **teacher.motor_options(args),
                        dyn6_mode=args.dyn6_mode, shortcut_gain=args.shortcut_gain,
                        dropout=args.dropout, text_dropout=args.text_dropout).to(device)
    if args.teacher_ckpt is not None:
        teacher_model = _load_teacher(args, planner)
        panels = prepare_eval(args, cfg, device, data, cache, rank=rank, world=world)
    tract = UnifiedTract(tile=args.ckpt_every, noise_scale=1.732)
    criterion = LossTeacherD1().eval().to(device)
    # Build all optimizer groups (including full-mode biases) before either freeze.
    optimizer = train.optimizer_for(planner, args.lr, args.profile_lr_scale, args.weight_decay)
    scheduler = scheduler_for(optimizer, args)
    weights = loss_weights(args)
    cursor, baseline = 0, {}
    if not args.from_rust:
        cursor, baseline = resume_checkpoint(args, planner, optimizer, scheduler, rank, world)
    elif getattr(args, "init_planner_from", None):
        st = torch.load(args.init_planner_from, map_location="cpu", weights_only=True)
        planner.load_state_dict(st["planner"], strict=True)
        if rank == 0:
            print(f"[warm-start] Loaded planner weights from {args.init_planner_from} (step={st.get('step')})", flush=True)
    if cursor == args.steps:
        return
    model = _model_for_step(planner, cursor + 1, args.freeze_backbone_steps, world, args.u_only_steps)
    writer = _writer(args, cursor) if rank == 0 else None
    try:
        if args.from_rust and not args.skip_step0_eval:
            evaluate(args, planner, tract, criterion, panels, baseline, 0, rank, world, writer)
        batches = batch_indices(data, args, rank, world, cursor)
        window = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            def prefetch(step):
                return pool.submit(_host_batch, data, cache, next(batches), args, step, rank, world, device)

            pending = prefetch(cursor + 1)
            start = time.monotonic()
            for step in range(cursor + 1, args.steps + 1):
                if step > cursor + 1 and step - 1 in (args.freeze_backbone_steps, args.u_only_steps):
                    # Rebuild once at thaw so the reducer registers exactly
                    # the active parameters on both sides of the transition.
                    del model
                    model = _model_for_step(planner, step, args.freeze_backbone_steps, world, args.u_only_steps)
                u_only = step <= args.u_only_steps
                host = pending.result()
                batch = _motor_batch(host, device) if u_only else teacher.to_device(host, device, args.seed)
                if step < args.steps:
                    pending = prefetch(step + 1)
                lr = optimizer.param_groups[0]["lr"]
                window.append(train_step(model, criterion, batch, tract, optimizer, weights,
                                         first=(step == 1 and args.from_rust and not getattr(args, "init_planner_from", None)),
                                         phys_mode=args.phys_mode,
                                         teacher_model=teacher_model, u_w=_u_weight(args, step), u_only=u_only))
                scheduler.step()
                milestone = step in (args.u_only_steps, args.steps)
                due = step % args.val_every == 0 or milestone
                save = step % args.save_every == 0 or milestone
                report = step == cursor + 1 or step % args.log_every == 0 or due
                if report:
                    _report(args, planner, step, lr, window, start, rank, world, writer)
                    window.clear()
                if due:
                    evaluate(args, planner, tract, criterion, panels, baseline, step, rank, world, writer)
                if save:
                    save_checkpoint(args, planner, optimizer, scheduler, step, data["meta"],
                                    baseline, rank, world)
                if report:
                    start = time.monotonic()
    finally:
        if writer:
            writer.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    teacher.add_motor_args(p)
    for key in ("bundle", "text-cache", "trace-dir", "dev16-teacher-wav-dir", "out-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--panel", type=Path, default=train.t.PANEL)
    p.add_argument("--panel-text-cache", type=Path)
    p.add_argument("--profile-mode", choices=("legacy", "full"))
    p.add_argument("--dyn6-mode", choices=("legacy", "wide"))
    p.add_argument("--phys-mode", choices=("legacy", "balanced", "relaxed"))
    p.add_argument("--shortcut-gain", type=float)
    p.add_argument("--teacher-ckpt", type=Path, help="frozen AudioTeacherPlannerV7 teacher_step*.pt")
    p.add_argument("--u-loss-weight", type=float, default=0., help="masked 200 Hz motor Huber weight")
    p.add_argument("--u-only-steps", type=int, default=0, help="initial motor-only updates without FDTD")
    p.add_argument("--u-loss-decay-steps", type=int, default=0, help="cosine decay to 10%% after motor-only training")
    p.add_argument("--init-profiles-from-teacher", action="store_true")
    p.add_argument("--allow-partial-text", action="store_true")
    p.add_argument("--dropout", type=float)
    p.add_argument("--text-dropout", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--utt-band-weight", type=float)
    p.set_defaults(**R3_DEFAULTS, **R4_DEFAULTS)
    p.add_argument("--bin", type=Path, default=train.t.BIN)
    p.add_argument("--config", type=Path, default=train.v5.CONFIG)
    p.add_argument("--paired-eval-panel", type=Path)
    p.add_argument("--paired-eval-trace-dir", type=Path)
    p.add_argument("--val-cache-dirs", nargs="+", help="space or comma-separated V7 validation caches")
    p.add_argument("--allow-relaxed-gate", action="store_true")
    p.add_argument("--skip-step0-eval", action="store_true")
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument("--from-rust", action="store_true")
    start.add_argument("--resume", action="store_true")
    start.add_argument("--resume-from", type=Path)
    for key, value in dict(batch_size=64, steps=300, crop_frames=400, seed=42, ckpt_every=64,
                           warmup_steps=25, freeze_backbone_steps=0, log_every=10, val_every=50,
                           save_every=50, max_ordinary_frames=750).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=.05)
    p.add_argument("--profile-lr-scale", type=float, default=10.)
    p.add_argument("--init-planner-from", type=Path, default=None,
                   help="warm-start PlannerV7 weights from an existing milestone_*.pt with fresh optimizer/losses")
    p.add_argument("--f0-scale-male", type=float, default=1.0,
                   help="optional speaking-register F0 multiplier for male base_phys (1.0 = legacy)")
    p.add_argument("--f0-scale-female", type=float, default=1.0,
                   help="optional speaking-register F0 multiplier for female base_phys (1.0 = legacy)")
    p.add_argument("--pitch-sidecar", type=Path, default=None,
                   help="optional 100 Hz pitch sidecar (.pt with f0_100hz/voiced_100hz/pitch_valid_100hz)")
    for key in teacher.EXTRA_LOSSES.values():
        p.add_argument("--" + key.replace("_", "-"), type=float, default=0.)
    for key, default in WEIGHTS.items():
        p.add_argument("--" + WEIGHT_NAMES.get(key, key) + "-weight", type=float, default=default)
    args = p.parse_args(argv)
    if args.paired_eval_panel and not args.paired_eval_trace_dir:
        p.error("--paired-eval-panel requires --paired-eval-trace-dir")
    if not math.isfinite(args.shortcut_gain) or args.shortcut_gain < 0:
        p.error("--shortcut-gain must be finite and nonnegative")
    if not 0 <= args.u_only_steps <= args.steps or args.u_loss_decay_steps < 0:
        p.error("expected 0 <= --u-only-steps <= --steps and --u-loss-decay-steps >= 0")
    if not math.isfinite(args.u_loss_weight) or args.u_loss_weight < 0:
        p.error("--u-loss-weight must be finite and nonnegative")
    if args.teacher_ckpt is not None:
        if args.u_loss_weight <= 0:
            p.error("--teacher-ckpt requires a positive --u-loss-weight")
    elif args.u_loss_weight or args.u_only_steps or args.u_loss_decay_steps or args.init_profiles_from_teacher:
        p.error("motor distillation options require --teacher-ckpt")
    if (min(args.steps, args.batch_size, args.ckpt_every, args.log_every, args.val_every, args.save_every) < 1
            or min(args.seed, args.warmup_steps, args.freeze_backbone_steps, args.max_ordinary_frames) < 0
            or args.crop_frames * HOP < 2048 or args.freeze_backbone_steps >= args.steps):
        p.error("invalid training dimensions, freeze duration or cadence")
    if (not 0 <= args.min_lr_ratio <= 1
            or not (0 <= args.dropout <= 1 and 0 <= args.text_dropout <= 1)
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.profile_lr_scale))
            or not all(math.isfinite(v) and v >= 0 for v in loss_weights(args).values())):
        p.error("invalid learning rate, schedule or loss weight")
    return args


def main(argv=None):
    args = parse_args(argv)
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    if world > 1 or torch.cuda.is_available():
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
        torch.backends.cuda.cufft_plan_cache.max_size = 16
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(minutes=30))
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    random.seed(args.seed + rank)
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"D1 CHCV0008 0.00 ms, stage 2, {world} x {device.type}, global batch {args.batch_size}",
              flush=True)
    run(args, device, rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
