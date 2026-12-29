#!/usr/bin/env python3
"""Train the 100 Hz Stage 4 planner on cache_v3 with Route A R5 sidecars.

python3 exp_phys/diff_fdtd/train_diff_brain_v4.py --smoke-test
torchrun --standalone --nproc_per_node=4 exp_phys/diff_fdtd/train_diff_brain_v4.py --train
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
EXP_PHYS = HERE.parent
for path in (EXP_PHYS, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from diff_motor_brain_v4 import (BASE_PHYS_V4_DIM, TARGET, TRACT_KEYS, DiffMotorBrainV4,
                                 SpeakerAnatomyEncoderV4, make_noise_v4, smoothness_loss_v4)
from loss_v2 import LossV2, OnlineMultiScaleDisc, discriminator_loss, generator_gan_loss
from loss_v3 import LossV3, OnlineMultiScaleDiscV3, discriminator_loss_v3, generator_gan_loss_v3
from physical_speaker_encoder import prior_loss
from train_diff_brain_v2 import (COUNTERS, FS, HOP, KNOT_KEYS, METRICS as METRICS_V2, ROOT,
                                 _Batches, _Clips as _AlignedClips, _Run, _clip,
                                 _collate as _collate_aligned, _contract, _ddp, _gain,
                                 _learning_rate, _metadata, _norm, _optimizer, _save_previews,
                                 _score_previews, _smoke_requests)
from waveguide_v4_cuda import DiffMultiOrganTractV4, _extension, radiate_and_propagate_48k

TRACE_DIR = ROOT / "runs" / "step0_parity_v4_r72" / "traces"
SIDECAR = "base_phys_v4_r72"
SCHEMA_KEY = "v4_r72_schema"
GRAD_KEYS = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet", "ph_len", "or_len", "art", "prop")
METRICS = (*METRICS_V2, "hf_cons", "l_cm")


class _Totals:
    """Reduce both loss versions in one device buffer, leaving v2's metrics untouched."""

    def __init__(self, device):
        self.values = torch.zeros(len(METRICS) + len(COUNTERS) + 2, device=device)
        self.started = time.perf_counter()

    def add(self, terms, batch):
        n = len(batch["ids"])
        zero = self.values.new_zeros(())
        self.values[:len(METRICS)] += n * torch.stack([terms.get(k, zero).detach() for k in METRICS])
        self.values[len(METRICS):-2] += torch.stack([terms[k].detach() for k in COUNTERS])
        self.values[-2] += n
        self.values[-1] += sum(batch["sizes"]) / FS

    def report(self, world):
        if world > 1:
            torch.distributed.all_reduce(self.values)
        if self.values.is_cuda:
            torch.cuda.synchronize()
        cost = self.values.new_tensor([time.perf_counter() - self.started,
                                       torch.cuda.max_memory_allocated() / 2**20 if self.values.is_cuda else 0.])
        if world > 1:
            torch.distributed.all_reduce(cost, op=torch.distributed.ReduceOp.MAX)
        elapsed, peak = cost.tolist()
        a = self.values.tolist()
        n = a[-2]
        if n == 0 or not all(map(math.isfinite, a)):
            raise FloatingPointError("empty or non-finite reporting interval")
        return dict(zip(METRICS, (v / n for v in a)), **dict(zip(COUNTERS, a[len(METRICS):-2])),
                    clips=int(n), clips_s=n / elapsed, audio_sec_s=a[-1] / elapsed, peak_mem_mb=peak)


class _Clips(_AlignedClips):
    """Share mmap data between queries and references, opening physics only for queries."""

    def __init__(self, root, meta, split, *, crop_frames=0):
        super().__init__(root, meta, split, residual=True, crop_frames=crop_frames)

    def _shard(self, row):
        name = row["shard"]
        if name not in self.shards:
            if not name or Path(name).name != name or name == "..":
                raise ValueError(f"invalid cache shard name {name}")
            self.shards[name] = torch.load(self.root / name, mmap=True, map_location="cpu",
                                           weights_only=True)
        data = self.shards[name]
        if data["ids"][row["local"]] != row["id"]:
            raise ValueError(f"shard membership mismatch for {row['id']}")
        return data

    def ref_mel(self, j):
        row = self.rows[j]
        data = self._shard(row)
        off, n = row["offsets"]["mel"], row["mel_frames"]
        mel = data["mel"][off:off + n]
        if off < 0 or n <= 0 or mel.shape != (n, 80):
            raise ValueError(f"incomplete reference mel for {row['id']}")
        return mel

    def _load_sidecar(self, row):
        name = row["shard"]
        if name not in self.sidecars:
            data = self._shard(row)
            path = self.root / SIDECAR / name
            sc = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
            if (sc.get("target") != TARGET or sc.get("av_scaled") is not True
                    or sc.get("abd_unit") != "cm²" or sc.get(SCHEMA_KEY) is not True
                    or sc.get("dim", BASE_PHYS_V4_DIM) != BASE_PHYS_V4_DIM
                    or sc["ids"] != data["ids"] or len(sc["sex"]) != len(data["ids"])
                    or sc["base_phys"].shape != (len(data["plan"]), BASE_PHYS_V4_DIM)
                    or sc["ord_base_phys"].shape != (len(data["ordinary"]), BASE_PHYS_V4_DIM)
                    or sc["base_phys"].dtype != torch.float32 or sc["ord_base_phys"].dtype != torch.float32):
                raise ValueError(f"wrong v4 r7.2 sidecar for {path}")
            self.sidecars[name] = sc
        if self.sidecars[name]["sex"][row["local"]] != row["body"]:
            raise ValueError(f"wrong v4 voice for {row['id']}")

    def __getitem__(self, request):
        i, refs, ordinary = request[:3]
        crop_seed = request[3] if len(request) == 4 else None
        self._load_sidecar(self.rows[i])
        # Request uncropped views. The v2 sampler's activity indices belong to
        # the 72-column layout. Bound the PCM slice to this recording, including
        # when the crop reaches its partial last frame in a packed shard.
        item = super().__getitem__((i, list(refs), ordinary))
        item["ref_mel"] = [self.ref_mel(j) for j in refs]
        item["is_female"] = self.rows[i]["body"] == "female"
        frames = self.crop_frames
        if not ordinary and crop_seed is not None and 0 < frames < len(item["plan"]):
            bp = item["base_phys"]
            active = (bp[:, 75] > .1) | (bp[:, 72] > 100.)
            counts = active.unfold(0, frames, 4).sum(-1)
            starts = (4 * torch.where(counts * 4 >= frames)[0]).tolist()
            rng = random.Random(crop_seed)
            start = rng.choice(starts) if starts else rng.randint(0, len(bp) - frames)
            for key in (*KNOT_KEYS, "base_phys"):
                item[key] = item[key][start:start + frames]
            item["pcm"] = item["pcm"][start * HOP:(start + frames) * HOP]
            item["samples"] = len(item["pcm"])
        return item


def _pad_ref_mels(groups):
    """Keep each of the K enrollment clips on its original mel time grid."""
    b, k = len(groups), len(groups[0])
    if not k or any(len(group) != k for group in groups):
        raise ValueError("expected the same positive number of references per query")
    clips = [mel for group in groups for mel in group]
    lengths = torch.tensor([len(mel) for mel in clips]).view(b, k, 1)
    padded = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
    mask = torch.arange(padded.size(1)) < lengths
    return padded.view(b, k, -1, 80), mask


def _collate(items):
    batch = _collate_aligned(items)
    mel, mask = _pad_ref_mels([r["ref_mel"] for r in items])
    if batch["refs"].shape != (*mel.shape[:2], 162):
        raise ValueError("expected one 162-vector per reference mel")
    batch.update(ref_mel=mel, ref_mel_mask=mask,
                 is_female=torch.tensor([bool(r["is_female"]) for r in items], dtype=torch.bool))
    return batch


def _loader(args, dataset, batches):
    return torch.utils.data.DataLoader(
        dataset, batch_sampler=batches, collate_fn=_collate, pin_memory=True,
        num_workers=args.workers, persistent_workers=args.workers > 0,
        multiprocessing_context="spawn" if args.workers else None)


def _to_device(host, device, seed):
    batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
             for k, v in host.items()}
    batch["noise"] = make_noise_v4(batch["ids"], batch["sizes"], seed, device)
    return batch


class Planner(torch.nn.Module):
    def __init__(self, meta, cfg=None, *, grad_checkpoint=False):
        super().__init__()
        self.encoder = SpeakerAnatomyEncoderV4(meta["ref_mean"], meta["ref_std"], cfg)
        self.brain = DiffMotorBrainV4(grad_checkpoint=grad_checkpoint)
        self.brain.set_norm(meta["feat_mean"], meta["feat_std"])

    def forward(self, plan, references, ref_mel, ref_mel_mask, frame_lengths, base_phys,
                is_female=None):
        body, prop, glot, f0_target, scale, level, z, codes, l_cm = self.encoder(
            ref_mel, ref_mel_mask, references, is_female=is_female)
        u = self.brain(plan, base_phys, z, frame_lengths)
        return u, body, prop, glot, f0_target, scale, level, prior_loss(codes, z), l_cm


def _render(model, planner, tract, batch, *, inspect=False):
    u, body, prop, glot, f0_target, scale, level, prior, l_cm = model(
        batch["plan"], batch["refs"], batch["ref_mel"], batch["ref_mel_mask"],
        batch["frames"], batch["base_phys"], batch["is_female"])
    controls = planner.brain.physical_controls(
        u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
        batch["frames"], f0_target=f0_target, l_scale=scale, is_female=batch["is_female"])
    q = tract(*(controls[k] for k in TRACT_KEYS))
    if inspect:
        q.retain_grad()
        for key in GRAD_KEYS:
            controls[key].retain_grad()
    # The centered radiation FIR needs zero pressure beyond the real endpoint.
    end = 2 * batch["lengths"][:, None]
    valid = torch.arange(q.size(1), device=q.device) < end
    held = torch.where(valid, q, q.gather(1, end - 1))
    pcm = radiate_and_propagate_48k(held, controls["prop"]) * level[:, None]
    return pcm.masked_fill(~valid[:, ::2], 0.), controls, q, prior, u, l_cm


def _loss(args, criterion, y, batch, controls, prior, u, l_cm, *, use_cache):
    smooth = smoothness_loss_v4(controls, batch["frames"]) + args.u_reg * u.square().mean()
    terms = criterion(y, batch, controls, smooth, prior, use_cache=use_cache)
    terms["l_cm"] = l_cm
    terms["loss"] = terms["loss"] + args.l_cm_weight * l_cm
    return terms


def _smoke(args, run, planner, tract, criterion, batch, contract, gain=None):
    opt = _optimizer(planner, args.lr)
    minimum, losses = {}, []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 11):
        opt.zero_grad(set_to_none=True)
        raw, controls, q, prior, u, l_cm = _render(planner, planner, tract, batch, inspect=True)
        if gain is None:
            gain = _gain(raw, batch["lengths"])
        y = gain * raw
        # This one fixed smoke crop has the same target on every step.
        terms = _loss(args, criterion, y, batch, controls, prior, u, l_cm, use_cache=True)
        ssl_dy = torch.autograd.grad(terms["ssl"], y, retain_graph=True)[0].norm()
        terms["loss"].backward()
        norms = dict(grad_encoder=_norm(planner.encoder.parameters()),
                     grad_brain=_norm(planner.brain.parameters()), ssl_dy=ssl_dy)
        for key, x in [("q", q)] + [(k, controls[k]) for k in GRAD_KEYS]:
            if x.grad is None:
                raise FloatingPointError(f"step {step} missing gradient for {key}")
            # The square-root drive can give tiny jet weights very large
            # adjoints. Scale the norm to avoid overflow when squaring them.
            grad = x.grad
            if key == "jet":
                scale = grad.abs().amax().clamp_min(1.)
                norms["grad_jet"] = scale * (grad / scale).norm()
            else:
                norms["grad_" + key] = grad.norm()
        report = dict(zip(norms, torch.stack(list(norms.values())).detach().tolist()))
        for key, value in report.items():
            if value == 0 and key in ("grad_jet", "grad_art", "grad_ph_len", "grad_or_len"):
                active = (batch["base_phys"][..., 75] > .1) | (batch["base_phys"][..., 72] > 100.)
                raise FloatingPointError(
                    f"step {step} zero {key} across the smoke batch ({int(active.sum())} active frames). "
                    "Cannot certify this gradient without speech exciting the control.")
            if not math.isfinite(value) or value <= 0:
                raise FloatingPointError(f"step {step} invalid {key}={value}")
            minimum[key] = min(minimum.get(key, value), value)
        # Some articulation columns switch discrete branches. Inspect them
        # individually, but require a positive norm for the whole art tensor.
        art_norms = controls["art"].grad.flatten(0, 1).norm(dim=0).tolist()
        art_keys = ("teeth", "lat", "labio", "voice", "abd", "son", "onset", "ptk", "gap")
        report.update({"grad_art_" + k: v for k, v in zip(art_keys, art_norms)})
        _clip(planner)
        metrics = {k: float(v.detach()) for k, v in terms.items()}
        metrics.setdefault("hf_cons", 0.)
        if not all(math.isfinite(x) for x in metrics.values()):
            raise FloatingPointError(f"non-finite smoke loss {metrics}")
        losses.append(metrics["loss"])
        opt.step()
        elapsed = time.perf_counter() - started
        run.record("smoke", 0, step, **metrics, **report, gain=float(gain),
                   clips_s=step * len(y) / elapsed, audio_sec_s=step * sum(batch["sizes"]) / FS / elapsed,
                   peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20)
    _save_previews(run.dest, batch, y)
    if not losses[-1] < losses[0]:
        raise RuntimeError(f"smoke did not decrease over 10 steps {losses}")
    run.save("smoke.pt", dict(contract=contract, gain=float(gain), losses=losses,
                              min_grad_norm=minimum, planner=planner.state_dict(), step=10))
    print(json.dumps(dict(smoke="passed", first=losses[0], last=losses[-1],
                          min_grad_norm=minimum, nonfinite=0)), flush=True)


@torch.no_grad()
def _validation(args, run, epoch, step, planner, tract, criterion, loader, gain, device, world):
    planner.eval()
    totals = _Totals(device)
    for i, host in enumerate(loader):
        batch = _to_device(host, device, args.seed)
        raw, controls, _, prior, u, l_cm = _render(planner, planner, tract, batch)
        y = gain * raw
        terms = _loss(args, criterion, y, batch, controls, prior, u, l_cm, use_cache=True)
        terms["objective"] = terms["loss"]
        totals.add(terms, batch)
        if run and i == 0:
            _save_previews(run.dest, batch, y)
    values = totals.report(world)
    if run:
        run.record("val_aligned", epoch, step, **values)
        sampler = loader.batch_sampler
        items = [loader.dataset[sampler.request(i, None, ordinary=True)] for i in sampler.preview]
        ordinary = _to_device(_collate(items), device, args.seed)
        pred = gain * _render(planner, planner, tract, ordinary)[0]
        _save_previews(run.dest, ordinary, pred, ordinary=True)
        run.record("val_ordinary_preview", epoch, step, clips=len(items),
                   audio_sec=sum(ordinary["sizes"]) / FS,
                   rms=float((pred.norm(dim=1) / ordinary["lengths"].float().sqrt()).mean()))
    planner.train()
    return values["loss"]


def _launch_mid_dev16(args, run, step, pool):
    """Queue every requested evaluation, with one child at a time on rank zero."""
    out = run.dest / f"dev16_step{step}.json"
    log = out.with_suffix(".log")
    cmd = [sys.executable, str(HERE / "eval_brain_v4_dev16.py"), "--cache-dir", str(args.cache_dir),
           "--trace-dir", str(args.trace_dir), "--bin", str(args.bin), "--seed", str(args.seed),
           "--out", str(out), "--no-cavity"]
    snap = None
    if step == 0 and args.init_ckpt is None:
        cmd.append("--step0")
    else:
        # _Run.save atomically replaces latest.pt. A hard link pins this exact
        # version, even if the worker starts after subsequent validations.
        snap = out.with_suffix(".pt")
        os.link(run.dest / "latest.pt", snap)
        cmd.extend(["--ckpt", str(snap)])

    def evaluate():
        with log.open("x") as stream:
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
            print(f"[mid_eval_dev16] step={step} pid={proc.pid} log={log}", flush=True)
            code = proc.wait()
        if code or not out.is_file():
            msg = f"dev16 failed at step {step} (exit {code}), see {log}"
            print(msg, file=sys.stderr, flush=True)
            raise RuntimeError(msg)
        if snap is not None:
            snap.unlink()

    return pool.submit(evaluate)


def _train(args, run, rank, world, device, meta, panels, planner, tract, criterion, gain):
    model = _ddp(planner, device, world)
    opt = _optimizer(planner, args.lr)
    loaders = {}
    for split in ("train", "val"):
        sampler = _Batches(meta, panels, split, args, rank, world)
        if split == "val":
            sampler.batch_size = min(args.batch_size, 12)
        dataset = _Clips(args.cache_dir, meta, split, crop_frames=sampler.crop_frames)
        loaders[split] = _loader(args, dataset, sampler)
    total = len(loaders["train"]) * args.epochs
    if args.online_gan:
        if args.gan_warmup_steps >= total:
            raise ValueError("GAN warmup spans the run")
        if args.loss_version == "v3":
            disc = OnlineMultiScaleDiscV3().to(device)
            d_loss_fn, g_loss_fn = discriminator_loss_v3, generator_gan_loss_v3
        else:
            disc = OnlineMultiScaleDisc().to(device)
            d_loss_fn, g_loss_fn = discriminator_loss, generator_gan_loss
        d_model = _ddp(disc, device, world)
        d_opt = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(.8, .99))

    val_loader = loaders["val"]
    texts = [meta["index"]["val"][i]["text"] for i in val_loader.batch_sampler.preview]
    scorer = baseline = None
    best, best_uv2 = math.inf, -math.inf
    pool = ThreadPoolExecutor(max_workers=1) if run and args.mid_eval_dev16 else None
    evaluations = []

    @torch.no_grad()
    def validate(epoch, step):
        nonlocal scorer, baseline, best, best_uv2
        loss = _validation(args, run, epoch, step, planner, tract, criterion,
                           val_loader, gain, device, world)
        stop = torch.zeros((), device=device, dtype=torch.int32)
        if run:
            improved = loss < best
            best = min(best, loss)
            state = dict(planner=planner.state_dict(), optimizer=opt.state_dict(),
                         epoch=epoch, step=step, gain=float(gain), best_loss=best,
                         val_loss=loss, cache_version=meta["version"], target=TARGET,
                         config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
            if args.online_gan:
                state.update(online_disc=disc.state_dict(), d_optimizer=d_opt.state_dict())
            if args.score_previews:
                roles = ("pred", "ordinary", "target") if step == 0 else ("pred", "ordinary")
                scorer, scores = _score_previews(run, texts, epoch, step, device,
                                                 scorer=scorer, roles=roles)
                uv2 = scores["ordinary"]["utmosv2"]
                wer = scores["ordinary"]["whisper_wer"]
                if step == 0:
                    baseline = uv2
                drop = baseline - uv2
                state.update(step0_ord_uv2=baseline, ord_uv2=uv2, ord_wer=wer)
                if uv2 > best_uv2:
                    best_uv2 = uv2
                    run.save("best_uv2.pt", state)
                if step and (drop > .35 or wer > .70):
                    run.record("mid_eval_regression", epoch, step, step0_ord_uv2=baseline,
                               ord_uv2=uv2, ord_wer=wer, drop=drop)
                    print(f"[MID_EVAL_REGRESSION] step={step} ord_uv2={uv2:.3f} "
                          f"(step0={baseline:.3f}) ord_wer={wer:.1%}", flush=True)
                if args.early_stop_uv2_drop > 0 and drop > args.early_stop_uv2_drop:
                    print(f"[mid_eval] stopping at step={step} UV2 drop={drop:.4f}", flush=True)
                    stop.fill_(1)
            run.save("latest.pt", state)
            if improved:
                run.save("best.pt", state)
            if pool is not None:
                evaluations.append(_launch_mid_dev16(args, run, step, pool))
        if world > 1:
            torch.distributed.broadcast(stop, src=0)
            torch.distributed.barrier(device_ids=[device.index])
        return bool(stop.item())

    step = 0
    try:
        validate(0, 0)
        torch.cuda.reset_peak_memory_stats()
        totals = _Totals(device)
        for epoch in range(1, args.epochs + 1):
            loaders["train"].batch_sampler.epoch = epoch - 1
            for host in loaders["train"]:
                step += 1
                batch = _to_device(host, device, args.seed)
                opt.param_groups[0]["lr"] = lr = _learning_rate(args, step, total)
                opt.zero_grad(set_to_none=True)
                raw, controls, _, prior, u, l_cm = _render(model, planner, tract, batch)
                y = gain * raw
                gan_active = args.online_gan and step > args.gan_warmup_steps
                if gan_active:
                    d_opt.zero_grad(set_to_none=True)
                    d_loss = d_loss_fn(d_model(batch["pcm"], y.detach(), batch["lengths"]))
                    d_loss.backward()
                    _clip(disc)
                    d_opt.step()
                    d_opt.zero_grad(set_to_none=True)
                terms = _loss(args, criterion, y, batch, controls, prior, u, l_cm,
                              use_cache=args.crop_frames == 0)
                objective = terms["loss"]
                if gan_active:
                    disc.requires_grad_(False)
                    adv, fm = g_loss_fn(disc(batch["pcm"], y, batch["lengths"]))
                    terms.update(d_loss=d_loss, gan=adv, fm=fm)
                    objective = objective + args.gan_weight * adv + args.fm_weight * fm
                objective.backward()
                if gan_active:
                    disc.requires_grad_(True)
                terms.update(grad_norm=_clip(planner), objective=objective)
                opt.step()
                totals.add(terms, batch)
                due = step == total or step % args.val_every == 0
                if due or step == 1 or step % args.log_every == 0:
                    metrics = totals.report(world)
                    if run:
                        run.record("train", epoch, step, lr=lr, gain=float(gain),
                                   online_gan=int(gan_active), **metrics)
                    if due and validate(epoch, step):
                        return step
                    totals = _Totals(device)
        return step
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
            for future in evaluations:
                future.result()


def load_planner(planner, path):
    """Stage 4 initializes the planner and optional gain, with a fresh optimizer."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("target", TARGET) != TARGET:
        raise ValueError(f"wrong physics target in {path}")
    planner.load_state_dict(state["planner"])
    gain = state.get("gain")
    if gain is not None:
        gain = float(gain)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError(f"invalid checkpoint gain in {path}")
    return gain, int(state.get("step", 0))


def _run(args, rank, world, device, run):
    meta, panels = _metadata(args.cache_dir, args.allow_relaxed_gate)
    if meta["version"] != 3:
        raise ValueError("Stage 4 requires the cache_v3 enrollment and alignment schema")
    torch.manual_seed(args.seed)
    planner = Planner(meta, grad_checkpoint=args.grad_checkpoint)
    init_gain = None
    if args.init_ckpt is not None:
        init_gain, source_step = load_planner(planner, args.init_ckpt)
        if run:
            print(f"Initialized planner at source step {source_step} gain={init_gain}", flush=True)
    planner.to(device)
    tract = DiffMultiOrganTractV4(fs=96000, frame_hz=100).to(device)
    # Rank zero builds the extension and acquires WavLM before other ranks.
    if rank:
        torch.distributed.barrier(device_ids=[device.index])
    _extension()
    criterion = LossV3(device).eval() if args.loss_version == "v3" else LossV2(device).eval()
    if rank == 0 and world > 1:
        torch.distributed.barrier(device_ids=[device.index])

    gain = torch.empty((), device=device)
    if run:
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in planner.named_children()}
        print(json.dumps(dict(parameters=counts, world_size=world, no_cavity=True, target=TARGET,
                              train=len(meta["queries"]["train"]), val=len(meta["queries"]["val"]))),
              flush=True)
        requests = _smoke_requests(meta, panels, args)
        contract = dict(_contract(meta, args, requests), target=TARGET, sidecar=SIDECAR,
                        v4_r72_schema=True, loss_v3_silence_v2=True, smooth_v4_residual=True,
                        crop_frames=args.crop_frames, u_reg=args.u_reg,
                        loss_version=args.loss_version, pitch_weight=0.50,
                        l_cm_weight=args.l_cm_weight, lr=args.lr,
                        grad_checkpoint=args.grad_checkpoint,
                        init_ckpt=str(args.init_ckpt.resolve()) if args.init_ckpt else None)
        if args.smoke_receipt:
            receipt = torch.load(args.smoke_receipt, weights_only=True, map_location="cpu")
            required = ["grad_" + k for k in (*GRAD_KEYS, "q", "encoder", "brain")] + ["ssl_dy"]
            if (receipt["contract"] != contract or len(receipt["losses"]) != 10
                    or not all(map(math.isfinite, receipt["losses"]))
                    or not receipt["losses"][-1] < receipt["losses"][0]
                    or not math.isfinite(receipt["gain"]) or receipt["gain"] <= 0
                    or not all(0 < receipt["min_grad_norm"][k] < math.inf for k in required)
                    or (init_gain is not None and init_gain != receipt["gain"])):
                raise ValueError("mismatched or incomplete v4 smoke receipt")
            gain.fill_(receipt["gain"])
        elif init_gain is not None and not args.smoke_test:
            gain.fill_(init_gain)
        else:
            cf = args.crop_frames
            dataset = _Clips(args.cache_dir, meta, "train", crop_frames=cf)
            if cf:
                requests = [(*r, args.seed + 10000 + idx) for idx, r in enumerate(requests)]
            batch = _to_device(_collate([dataset[r] for r in requests]), device, args.seed)
            if args.smoke_test:
                _smoke(args, run, planner, tract, criterion, batch, contract, init_gain)
                return
            with torch.no_grad():
                raw = _render(planner, planner, tract, batch)[0]
                gain.copy_(_gain(raw, batch["lengths"]))
            del raw, dataset, batch
        run.record("calibration", 0, 0, gain=float(gain), reused_smoke=int(bool(args.smoke_receipt)))
    if world > 1:
        torch.distributed.broadcast(gain, src=0)
    _train(args, run, rank, world, device, meta, panels, planner, tract, criterion, gain)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--loss-version", choices=("v2", "v3"), default="v3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v3")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--smoke-receipt", type=Path, help="reuse smoke.pt calibration")
    parser.add_argument("--init-ckpt", type=Path, help="initialize planner and optional gain for a new stage")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8, help="clips per GPU")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--u-reg", type=float, default=.02)
    parser.add_argument("--l-cm-weight", type=float, default=.02)
    parser.add_argument("--grad-checkpoint", action="store_true")
    crop = parser.add_mutually_exclusive_group()
    crop.add_argument("--crop-frames", type=int, help="active-speech crop at 100 Hz, 0 for full clips")
    crop.add_argument("--crop-sec", type=float, default=2., help="same crop in seconds (default 2)")
    parser.add_argument("--allow-relaxed-gate", action="store_true")
    parser.add_argument("--score-previews", action="store_true")
    parser.add_argument("--mid-eval-dev16", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    parser.add_argument("--bin", type=Path, default=ROOT / "v4_r7_staging/chimera_v8_trace_v2")
    parser.add_argument("--early-stop-uv2-drop", type=float, default=0.,
                        help="positive threshold also enables ordinary preview scoring")
    parser.add_argument("--online-gan", action="store_true")
    parser.add_argument("--gan-warmup-steps", type=int, default=400)
    parser.add_argument("--d-lr", type=float, default=2e-4)
    parser.add_argument("--gan-weight", type=float, default=.05)
    parser.add_argument("--fm-weight", type=float, default=1.)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = ROOT / "runs" / ("diff_brain_v4_smoke" if args.smoke_test else "diff_brain_v4")
    if min(args.batch_size, args.log_every, args.val_every, args.epochs) < 1:
        parser.error("require positive batch size, intervals and epochs")
    if min(args.workers, args.warmup_steps, args.gan_warmup_steps, args.seed) < 0:
        parser.error("workers, warmups and seed must be nonnegative")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.d_lr, args.gan_weight, args.fm_weight)):
        parser.error("require finite positive learning rates and GAN weights")
    if any(not math.isfinite(x) or x < 0 for x in
           (args.u_reg, args.l_cm_weight, args.crop_sec, args.early_stop_uv2_drop)):
        parser.error("regularization, crop and early-stop settings must be finite and nonnegative")
    if args.crop_frames is None:
        args.crop_frames = round(100 * args.crop_sec)
        if args.crop_sec > 0 and args.crop_frames == 0:
            parser.error("positive crop duration rounds to zero frames")
    if args.crop_frames and args.crop_frames * HOP < 2048:
        parser.error("training crops must contain at least one 2048-sample loss window")
    # _Batches and _smoke_requests both consume seconds. Normalize once so
    # sampling, random crop seeds and SSL cache reuse agree on the same frames.
    args.crop_sec = args.crop_frames / 100.
    if args.early_stop_uv2_drop > 0:
        args.score_previews = True
    if args.smoke_test and (args.smoke_receipt or args.online_gan or args.score_previews or args.mid_eval_dev16):
        parser.error("receipt reuse, GAN and validation scoring are --train options")
    return args


def main():
    args = parse_args()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if args.smoke_test and world != 1:
        raise ValueError("run the ten-step smoke test on one GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("training and smoke tests require CUDA PyTorch")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", args.local_rank)))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    run = None
    try:
        if rank == 0:
            run = _Run(args.out_dir)
        _run(args, rank, world, device, run)
    finally:
        if run is not None:
            run.close()
        if world > 1:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
