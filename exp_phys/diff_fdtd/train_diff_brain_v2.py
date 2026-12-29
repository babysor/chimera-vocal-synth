#!/usr/bin/env python3
"""Smoke-test or train the pre-phonation planner on the gated v2 cache.

Example: torchrun --standalone --nproc_per_node=4 train_diff_brain_v2.py --train
Only fixed transforms, the CGS tract and microphone DSP run during synthesis.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .align_v2 import CACHE_VERSION, ROOT, FS, HOP, blocked_texts, torch
    from .physical_speaker_encoder import (PhysicalSpeakerEncoder, assert_disjoint_refs,
                                           few_shot_invert_z, prior_loss, text_key)
    from .diff_motor_brain_v2 import (DiffMotorBrainV2, DiffMotorBrainV25,
                                        band_noise, band_noise_v25, smoothness_loss)
    from .waveguide_v2_cuda import DiffMultiOrganTract, radiate_and_decimate_48k, _extension
    from .loss_v2 import WEIGHTS, LossV2, OnlineMultiScaleDisc, discriminator_loss, generator_gan_loss
    from .train_diff_brain import _Run, _learning_rate, _optimizer, _clip
else:
    from align_v2 import CACHE_VERSION, ROOT, FS, HOP, blocked_texts, torch
    from physical_speaker_encoder import (PhysicalSpeakerEncoder, assert_disjoint_refs,
                                          few_shot_invert_z, prior_loss, text_key)
    from diff_motor_brain_v2 import (DiffMotorBrainV2, DiffMotorBrainV25,
                                       band_noise, band_noise_v25, smoothness_loss)
    from waveguide_v2_cuda import DiffMultiOrganTract, radiate_and_decimate_48k, _extension
    from loss_v2 import WEIGHTS, LossV2, OnlineMultiScaleDisc, discriminator_loss, generator_gan_loss
    from train_diff_brain import _Run, _learning_rate, _optimizer, _clip

_Module = torch.nn.Module if torch is not None else object
KNOT_KEYS = ("plan", "f0", "voiced", "pitch_valid", "lag", "rho")
TRACT_KEYS = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet", "xi")
METRICS = ("loss", *WEIGHTS, "grad_norm", "d_loss", "gan", "fm", "objective")
COUNTERS = ("empty_pitch", "empty_grain", "empty_level", "empty_bce_v", "empty_mel")


def _metadata(root, allow_relaxed_gate=False):
    meta = torch.load(root / "meta.pt", weights_only=True, map_location="cpu")
    if meta["version"] not in (CACHE_VERSION, 3) or (meta["fs"], meta["hop"]) != (FS, HOP):
        raise ValueError("incompatible aligned cache")
    if allow_relaxed_gate:
        for sex in ("male", "female"):
            g = meta["gate"][sex]
            f1 = g["scores"]["dp"]["f1"]
            imp = g["improvement"]
            if not (f1 >= 0.60 and imp >= 0.30):
                raise ValueError(
                    f"alignment relaxed gate failed for {sex}: f1={f1:.4f} (need >=0.60), imp={imp:.4f} (need >=0.30)"
                )
    elif not meta["gate_passed"] or not all(meta["gate"][sex]["passed"] for sex in ("male", "female")):
        raise ValueError("alignment onset gate did not pass for both sexes")
    if not meta["config"]["disable_cavity"] or not meta["config"]["no_cavity"]:
        raise ValueError("require strictly no-cavity daemon plans")
    panels = blocked_texts()
    train, val = (meta["index"][key] for key in ("train", "val"))
    if ({r["speaker"] for r in train} & {r["speaker"] for r in val}
            or any(text_key(r["text"]) in panels for r in train + val)):
        raise ValueError("cache contains speaker or panel leakage")
    return meta, panels


class _Clips:
    """Memory-map each local shard once. References come from pooled summaries."""
    def __init__(self, root, meta, split, *, residual=False, crop_frames=0):
        self.root = root
        self.rows = meta["index"][split]
        self.stats = meta["reference_stats"][split]
        self.residual = bool(residual)
        self.crop_frames = int(crop_frames)
        self.shards = {}
        self.sidecars = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, request):
        if len(request) == 4:
            i, refs, ordinary, crop_seed = request
        else:
            i, refs, ordinary = request
            crop_seed = None
        row = self.rows[i]
        name, offsets = row["shard"], row["offsets"]
        if name not in self.shards:
            self.shards[name] = torch.load(self.root / name, mmap=True, map_location="cpu",
                                           weights_only=True)
            if self.residual:
                sc_path = self.root / "base_phys" / name
                if not sc_path.is_file():
                    raise FileNotFoundError(f"missing base_phys sidecar {sc_path}")
                self.sidecars[name] = torch.load(sc_path, mmap=True, map_location="cpu",
                                                 weights_only=True)
        data = self.shards[name]
        if data["ids"][row["local"]] != row["id"]:
            raise ValueError(f"shard membership mismatch for {row['id']}")
        item = dict(id=row["id"], text=row["text"], refs=self.stats[refs])
        if ordinary:
            start = offsets["ordinary"]
            item["plan"] = data["ordinary"][start:start + row["ordinary_frames"]]
            end = data["timelines"][row["local"]]["plan_seconds"][-1]
            item["samples"] = math.floor(end * FS + .5)
            if (item["samples"] + HOP - 1) // HOP != len(item["plan"]):
                raise ValueError(f"daemon sample/frame endpoint mismatch for {row['id']}")
            if self.residual:
                sc = self.sidecars[name]
                if sc["ids"] != data["ids"]:
                    raise ValueError(f"sidecar id mismatch for {name}")
                item["base_phys"] = sc["ord_base_phys"][start:start + row["ordinary_frames"]]
        else:
            item["samples"] = s = row["samples"]
            pcm_off = offsets["pcm"]
            start = offsets["plan"]
            f_len = row["frames"]
            if self.residual:
                sc = self.sidecars[name]
                if sc["ids"] != data["ids"]:
                    raise ValueError(f"sidecar id mismatch for {name}")
                bp = sc["base_phys"][start:start + f_len]
            else:
                bp = None

            if crop_seed is not None and self.crop_frames > 0 and f_len > self.crop_frames:
                rng = random.Random(crop_seed)
                c_f = self.crop_frames
                max_s = f_len - c_f
                if bp is not None:
                    active = (bp[:, 66] > 0.1) | (bp[:, 64] > 100.0)
                    # Check candidate starts with stride 4 for speed
                    cands = [s0 for s0 in range(0, max_s + 1, 4) if float(active[s0:s0 + c_f].float().mean()) >= 0.25]
                    s0 = rng.choice(cands) if cands else rng.randint(0, max_s)
                else:
                    s0 = rng.randint(0, max_s)
                s_end = s0 + c_f
                item["samples"] = c_f * HOP
                item["pcm"] = data["pcm"][pcm_off + s0 * HOP:pcm_off + s_end * HOP]
                for key in KNOT_KEYS:
                    item[key] = data[key][start + s0:start + s_end]
                if bp is not None:
                    item["base_phys"] = bp[s0:s_end]
            else:
                item["pcm"] = data["pcm"][pcm_off:pcm_off + s]
                for key in KNOT_KEYS:
                    item[key] = data[key][start:start + f_len]
                if bp is not None:
                    item["base_phys"] = bp
                if len(item["pcm"]) != s or len(item["plan"]) != (s + HOP - 1) // HOP:
                    raise ValueError(f"incomplete recording in {name} for {row['id']}")
        return item


def _collate(items):
    batch = dict(ids=[r["id"] for r in items], texts=[r["text"] for r in items],
                 sizes=[r["samples"] for r in items], refs=torch.stack([r["refs"] for r in items]))
    batch["lengths"] = torch.tensor(batch["sizes"])
    batch["frames"] = (batch["lengths"] + HOP - 1) // HOP
    keys = ("pcm", *KNOT_KEYS) if "pcm" in items[0] else ("plan",)
    if "base_phys" in items[0]:
        keys = (*keys, "base_phys")
    for key in keys:
        batch[key] = torch.nn.utils.rnn.pad_sequence([r[key] for r in items], batch_first=True)
    return batch


def _to_device(batch, device, seed, *, residual=False):
    data = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
    fn = band_noise_v25 if residual else band_noise
    data["noise"] = fn(data["ids"], data["sizes"], seed, device)
    return data


class _Batches:
    """Equal train steps on every rank, no repeated indices or dropped tails."""
    def __init__(self, meta, panels, split, args, rank, world):
        self.rows = meta["index"][split]
        self.refs = meta["references"][split]
        self.panels, self.split = panels, split
        self.seed, self.epoch = args.seed, 0
        self.rank = rank
        self.batch_size = args.batch_size
        self.crop_frames = int(round(args.crop_sec * 100)) if (split == "train" and args.crop_sec > 0) else 0
        ids = meta["queries"][split]
        ordered = sorted(ids, key=lambda i: self.rows[i]["frames"])
        self.preview = []
        if split == "train":
            if len(ids) % world:
                raise ValueError("world size must divide query count for exact equal-rank means")
            # A fixed balanced partition also keeps each target SSL cache local.
            self.ids = ordered[rank::world]
        else:
            selected = [i for sex in ("male", "female")
                        for i in [j for j in ids if self.rows[j]["body"] == sex][:2]]
            if len(selected) != 4:
                raise ValueError("missing balanced validation previews")
            if rank == 0:
                self.preview = selected
            self.ids = [i for i in ordered if i not in selected][rank::world]

    def request(self, i, rng, ordinary=False):
        pool = self.refs[i]
        refs = [rng.choice(g) for g in rng.sample(pool, 3)] if self.split == "train" else pool
        assert_disjoint_refs(self.rows[i], [self.rows[j] for j in refs], self.panels)
        return i, refs, ordinary

    def __len__(self):
        return math.ceil(len(self.ids) / self.batch_size) + bool(self.preview)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1000 + self.rank)
        ids = self.ids.copy()
        n = self.batch_size
        if self.split == "train":
            if self.crop_frames > 0:
                rng.shuffle(ids)
            else:
                # Randomize membership within 200 ms length buckets.
                rng.shuffle(ids)
                ids.sort(key=lambda i: self.rows[i]["frames"] // 20)
        groups = [ids[j:j + n] for j in range(0, len(ids), n)]
        if self.split == "train":
            rng.shuffle(groups)
        elif self.preview:
            groups.insert(0, self.preview)
        for group in groups:
            if self.crop_frames > 0:
                yield [(*self.request(i, rng), rng.randrange(2**31)) for i in group]
            else:
                yield [self.request(i, rng) for i in group]


def _loader(args, dataset, batches):
    return torch.utils.data.DataLoader(
        dataset, batch_sampler=batches, collate_fn=_collate, pin_memory=True,
        num_workers=args.workers, persistent_workers=args.workers > 0,
        multiprocessing_context="spawn" if args.workers else None)


class Planner(_Module):
    def __init__(self, meta, *, residual=False):
        super().__init__()
        self.residual = bool(residual)
        self.encoder = PhysicalSpeakerEncoder(meta["ref_mean"], meta["ref_std"], anchored=self.residual)
        self.brain = DiffMotorBrainV25() if self.residual else DiffMotorBrainV2()
        self.brain.set_norm(meta["feat_mean"], meta["feat_std"])

    def forward(self, plan, references, frame_lengths, base_phys=None):
        body, z, codes = self.encoder.encode_stats(references)
        if self.residual:
            if base_phys is None:
                raise ValueError("residual planner requires base_phys")
            u = self.brain(plan, base_phys, z, frame_lengths)
        else:
            u = self.brain(plan, z, frame_lengths)
        return u, body, prior_loss(codes, z)


def _render(model, planner, tract, batch, *, inspect=False, return_u=False, retarget_f0=True):
    # All learned predictions are complete before the first physical sample.
    base_phys = batch.get("base_phys") if planner.residual else None
    u, body, prior = model(batch["plan"], batch["refs"], batch["frames"], base_phys)
    pcm, controls, q = _synthesize(planner.brain, tract, u, body, batch, inspect, retarget_f0=retarget_f0)
    if return_u:
        return pcm, controls, q, prior, u
    return pcm, controls, q, prior


def _synthesize(brain, tract, u, body, batch, inspect=False, *, retarget_f0=True):
    if isinstance(brain, DiffMotorBrainV25):
        controls = brain.physical_controls(
            u, batch["base_phys"], body, max(batch["sizes"]), batch["noise"],
            frame_lengths=batch["frames"], retarget_f0=retarget_f0,
        )
    else:
        controls = brain.physical_controls(u, body, max(batch["sizes"]), batch["noise"])
    q = tract(*(controls[key] for key in TRACT_KEYS))
    if inspect:
        q.retain_grad()
        for key in TRACT_KEYS:
            if controls[key].requires_grad:
                controls[key].retain_grad()
    # Hold each last valid Q before differencing. This gives zero pressure
    # outside each clip, including the right context of the centered FIR.
    lengths = batch["lengths"]
    last = q.gather(1, (2 * lengths - 1)[:, None])
    valid = torch.arange(q.size(1), device=q.device) < (2 * lengths)[:, None]
    pcm = radiate_and_decimate_48k(torch.where(valid, q, last), fs=96000)
    pcm = pcm.masked_fill(~valid[:, ::2], 0.)
    return pcm, controls, q


def invert_enrollment(planner, tract, criterion, gain, dataset, sampler, query_index):
    """Optional inference-only fit. Query audio is never loaded or scored."""
    if sampler.split != "val" or query_index not in sampler.refs:
        raise ValueError("need a validation query with fixed unseen enrollment")
    _, refs, _ = sampler.request(query_index, None)
    device = planner.brain.basis.device
    # Materialize the support waveforms and noise exactly once for all 30 steps.
    support = [_to_device(_collate([dataset[i, [], False]]), device, sampler.seed) for i in refs]

    def support_loss(brain, batch, z, body):
        u = brain(batch["plan"], z, batch["frames"])
        pcm, controls, _ = _synthesize(brain, tract, u, body, batch)
        return criterion(gain * pcm, batch, controls,
                         smoothness_loss(controls, batch["frames"]), pcm.new_zeros(()))["loss"]

    return few_shot_invert_z(planner.encoder, planner.brain, dataset.stats[refs].to(device),
                             support, support_loss)


def _gain(pcm, lengths):
    with torch.no_grad():
        rms = pcm.detach().norm(dim=1) / lengths.float().sqrt()
        if not torch.isfinite(rms).all() or not (rms > 0).all():
            raise FloatingPointError("initial physical renders are silent or non-finite")
        return .079 / rms.quantile(.5)


def _save_previews(dest, batch, pred, *, ordinary=False):
    import soundfile as sf
    def write(path, data):
        if not torch.isfinite(data).all():
            raise FloatingPointError(f"non-finite preview {path}")
        sf.write(str(path), data.detach().cpu().numpy(), FS, subtype="FLOAT")

    for i, n in enumerate(batch["sizes"][:4]):
        if ordinary:
            write(dest / f"ordinary_{i}.wav", pred[i, :n])
        else:
            write(dest / f"pred_{i}.wav", pred[i, :n])
            write(dest / f"target_{i}.wav", batch["pcm"][i, :n])


def _score_previews(run, texts, epoch, step, device, *, scorer=None,
                    roles=("pred", "ordinary", "target")):
    exp_phys_dir = str(Path(__file__).resolve().parent.parent)
    if exp_phys_dir not in sys.path:
        sys.path.insert(0, exp_phys_dir)
    from eval_harness import Scorer
    from p2_motor_model import compute_true_voiced_flutter
    if scorer is None:
        scorer = Scorer(need_whisper=True, device=str(device), whisper_device="cuda", num_workers=0)
    summary = {}
    parts = []
    for role in roles:
        items = [dict(id=f"{role}_{i}", text=t) for i, t in enumerate(texts[:4])]
        mos = scorer.score_utmos_dir(run.dest, items)
        errors = words = 0
        flutter = 0.
        for item in items:
            path = run.dest / (item["id"] + ".wav")
            result = scorer.score_whisper(path, item["text"])
            errors += result.get("errs", int(round(result["wer"] * result["n_words"])))
            words += result["n_words"]
            flutter += compute_true_voiced_flutter(path)
        uv2 = sum(mos.values()) / len(items)
        wer = errors / max(words, 1)
        tfl = flutter / len(items)
        run.record(f"preview_{role}", epoch, step, utmosv2=uv2,
                   whisper_wer=wer, true_flutter=tfl, clips=len(items))
        summary[role] = dict(utmosv2=uv2, whisper_wer=wer, true_flutter=tfl)
        parts.append(f"{role} UV2={uv2:.3f} WER={wer * 100:.1f}% tfl={tfl:.3f}")
    print(f"[mid_eval] step={step} | " + " | ".join(parts), flush=True)
    return scorer, summary


def _launch_mid_dev16(args, run, step, prev_proc):
    if prev_proc is not None and prev_proc.poll() is None:
        print(f"[mid_eval_dev16] step={step} skipped (previous eval pid={prev_proc.pid} still running)",
              flush=True)
        return prev_proc
    script = Path(__file__).resolve().parent / "eval_brain_v25_dev16.py"
    cmd = [sys.executable, str(script), "--cache-dir", str(args.cache_dir)]
    if step == 0:
        cmd.append("--step0")
    else:
        snap = run.dest / "mid_eval_snapshot.pt"
        shutil.copy2(run.dest / "latest.pt", snap)
        cmd.extend(["--ckpt", str(snap)])
    out_json = run.dest / f"dev16_step{step}.json"
    out_log = run.dest / f"dev16_step{step}.log"
    cmd.extend(["--out", str(out_json)])
    with open(out_log, "w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    print(f"[mid_eval_dev16] step={step} launched pid={proc.pid} -> {out_json}", flush=True)
    return proc


def _norm(parameters):
    return torch.stack([p.grad.norm() for p in parameters if p.grad is not None]).norm()


def _smoke_requests(meta, panels, args):
    sampler = _Batches(meta, panels, "train", args, 0, 1)
    rng = random.Random(args.seed)
    ids = rng.sample(sampler.ids, args.batch_size)
    return [sampler.request(i, rng) for i in ids]


def _contract(meta, args, requests):
    rows = meta["index"]["train"]
    return dict(seed=args.seed, cache=str(args.cache_dir.resolve()), version=meta["version"],
                ids=[rows[i]["id"] for i, _, _ in requests],
                references=[[rows[j]["id"] for j in refs] for _, refs, _ in requests])


def _smoke(args, run, planner, tract, criterion, batch, contract):
    opt = _optimizer(planner, args.lr)
    minimum, losses = {}, []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 11):
        opt.zero_grad(set_to_none=True)
        raw, controls, q, prior, u = _render(planner, planner, tract, batch, inspect=True, return_u=True)
        if step == 1:
            gain = _gain(raw, batch["lengths"])
        y = gain * raw
        smooth = smoothness_loss(controls, batch["frames"])
        if args.residual:
            smooth = smooth + 0.002 * u.square().mean()
        terms = criterion(y, batch, controls, smooth, prior, use_cache=(args.crop_sec <= 0))
        if step == 1:
            ssl_grad = torch.autograd.grad(terms["ssl"], y, retain_graph=True)[0].norm()
            if not torch.isfinite(ssl_grad) or ssl_grad <= 0:
                raise FloatingPointError("missing live dSSL/dy")
        terms["loss"].backward()
        norms = dict(encoder=_norm(planner.encoder.parameters()), brain=_norm(planner.brain.parameters()),
                     q=q.grad.norm(), solver=controls["Ag"].grad.norm())
        for key in TRACT_KEYS:
            g = controls[key].grad
            if g is not None:
                norms[key] = g.norm()
        report = {f"grad_{k}": float(v) for k, v in norms.items()}
        for k, value in report.items():
            if not math.isfinite(value) or (k in ("grad_encoder", "grad_brain", "grad_q", "grad_solver")
                                            and value <= 0):
                raise FloatingPointError(f"step {step}: invalid {k}={value}")
            minimum[k] = min(minimum.get(k, value), value)
        _clip(planner)
        metrics = {name: float(t.detach()) for name, t in terms.items()}
        losses.append(metrics["loss"])
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f"non-finite smoke loss {metrics}")
        opt.step()
        elapsed = time.perf_counter() - started
        run.record("smoke", 0, step, **metrics, **report, gain=float(gain), ssl_dy=float(ssl_grad),
                   clips_s=step * len(y) / elapsed, audio_sec_s=step * sum(batch["sizes"]) / FS / elapsed,
                   peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20)
    _save_previews(run.dest, batch, y)
    if not losses[-1] < losses[0]:
        raise RuntimeError(f"smoke did not decrease over 10 steps: {losses}")
    print(json.dumps(dict(smoke="passed", first=losses[0], last=losses[-1], min_grad_norm=minimum,
                          xi_vjp="grad_xi" in minimum, nonfinite=0)), flush=True)
    run.save("smoke.pt", dict(contract=contract, gain=float(gain), losses=losses,
                              min_grad_norm=minimum))


class _Totals:
    """Accumulate on device, reduce means and counts only at reporting time."""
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
        torch.cuda.synchronize()
        cost = self.values.new_tensor([time.perf_counter() - self.started,
                                       torch.cuda.max_memory_allocated() / 2**20])
        if world > 1:
            torch.distributed.all_reduce(cost, op=torch.distributed.ReduceOp.MAX)
        elapsed, peak = cost.tolist()
        a = self.values.tolist()
        n = a[-2]
        if n == 0 or not all(map(math.isfinite, a)):
            raise FloatingPointError("empty or non-finite reporting interval")
        return dict(zip(METRICS, (v / n for v in a)), **dict(zip(COUNTERS, a[len(METRICS):-2])),
                    clips=int(n), clips_s=n / elapsed, audio_sec_s=a[-1] / elapsed, peak_mem_mb=peak)


def _validation(args, run, epoch, step, planner, tract, criterion, loader, gain, device, world):
    planner.eval()
    totals = _Totals(device)
    for i, host in enumerate(loader):
        batch = _to_device(host, device, args.seed, residual=args.residual)
        raw, controls, _, prior, u = _render(planner, planner, tract, batch, return_u=True)
        y = gain * raw
        smooth = smoothness_loss(controls, batch["frames"])
        if args.residual:
            smooth = smooth + 0.002 * u.square().mean()
        terms = criterion(y, batch, controls, smooth, prior, use_cache=True)
        terms["objective"] = terms["loss"]
        totals.add(terms, batch)
        if run and i == 0:
            _save_previews(run.dest, batch, y)
    values = totals.report(world)
    if run:
        run.record("val_aligned", epoch, step, **values)
        # The ordinary, no-DP plans have their own durations. Do not fit them
        # to the targets or score unmatched time grids with a framewise loss.
        sampler = loader.batch_sampler
        items = [loader.dataset[sampler.request(i, None, ordinary=True)] for i in sampler.preview]
        ordinary = _to_device(_collate(items), device, args.seed, residual=args.residual)
        pred = gain * _render(planner, planner, tract, ordinary)[0]
        _save_previews(run.dest, ordinary, pred, ordinary=True)
        run.record("val_ordinary_preview", epoch, step, clips=len(items),
                   audio_sec=sum(ordinary["sizes"]) / FS,
                   rms=float((pred.norm(dim=1) / ordinary["lengths"].float().sqrt()).mean()))
    planner.train()
    return values["loss"]


def _ddp(module, device, world):
    if world == 1:
        return module
    return torch.nn.parallel.DistributedDataParallel(
        module, device_ids=[device.index], output_device=device.index, broadcast_buffers=False)


def _train(args, run, rank, world, device, meta, panels, planner, tract, criterion, gain):
    model = _ddp(planner, device, world)
    opt = _optimizer(planner, args.lr)
    loaders = {}
    for split in ("train", "val"):
        cf = int(round(args.crop_sec * 100)) if (split == "train" and args.crop_sec > 0) else 0
        dataset = _Clips(args.cache_dir, meta, split, residual=args.residual, crop_frames=cf)
        sampler = _Batches(meta, panels, split, args, rank, world)
        loaders[split] = _loader(args, dataset, sampler)
    total = len(loaders["train"]) * args.epochs
    if args.online_gan:
        if args.gan_warmup_steps >= total:
            raise ValueError("GAN warmup spans the run; specify a shorter positive --gan-warmup-steps")
        disc = OnlineMultiScaleDisc().to(device)
        d_model = _ddp(disc, device, world)
        d_opt = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(.8, .99))
        if run:
            print(f"Online discriminator parameters {sum(p.numel() for p in disc.parameters()):,}",
                  flush=True)
    preview_texts = [meta["index"]["val"][i]["text"] for i in loaders["val"].batch_sampler.preview]
    scorer = None
    step0_ord_uv2 = None
    best_ord_uv2 = float("-inf")
    dev16_proc = None
    stopped = False
    step, best = 0, float("inf")
    # Record exact Step-0 validation baseline before the first optimizer update.
    with torch.no_grad():
        val0 = _validation(args, run, 0, 0, planner, tract, criterion,
                           loaders["val"], gain, device, world)
        if run and args.score_previews:
            scorer, s0 = _score_previews(run, preview_texts, 0, 0, device,
                                         scorer=scorer, roles=("pred", "ordinary", "target"))
            step0_ord_uv2 = best_ord_uv2 = s0["ordinary"]["utmosv2"]
        if run and args.mid_eval_dev16:
            dev16_proc = _launch_mid_dev16(args, run, 0, dev16_proc)
    if world > 1:
        torch.distributed.barrier(device_ids=[device.index])
    best = val0
    torch.cuda.reset_peak_memory_stats()
    totals = _Totals(device)
    use_cache = args.crop_sec <= 0
    for epoch in range(1, args.epochs + 1):
        loaders["train"].batch_sampler.epoch = epoch - 1
        for host in loaders["train"]:
            step += 1
            batch = _to_device(host, device, args.seed, residual=args.residual)
            opt.param_groups[0]["lr"] = lr = _learning_rate(args, step, total)
            opt.zero_grad(set_to_none=True)
            raw, controls, _, prior, u = _render(model, planner, tract, batch, return_u=True)
            y = gain * raw
            gan_active = args.online_gan and step > args.gan_warmup_steps
            if gan_active:
                # First update only D with the current generator detached.
                d_opt.zero_grad(set_to_none=True)
                d_loss = discriminator_loss(d_model(batch["pcm"], y.detach(), batch["lengths"]))
                d_loss.backward()
                _clip(disc)
                d_opt.step()
                d_opt.zero_grad(set_to_none=True)
            smooth = smoothness_loss(controls, batch["frames"])
            if args.residual:
                smooth = smooth + 0.002 * u.square().mean()
            terms = criterion(y, batch, controls, smooth, prior, use_cache=use_cache)
            objective = terms["loss"]
            if gan_active:
                # Re-evaluate the updated D with a live input Jacobian for G.
                disc.requires_grad_(False)
                adv, fm = generator_gan_loss(disc(batch["pcm"], y, batch["lengths"]))
                terms.update(d_loss=d_loss, gan=adv, fm=fm)
                objective = objective + args.gan_weight * adv + args.fm_weight * fm
            objective.backward()
            if gan_active:
                disc.requires_grad_(True)
            terms.update(grad_norm=_clip(planner), objective=objective)
            opt.step()
            totals.add(terms, batch)
            validate = step == total or step % args.val_every == 0
            if validate or step == 1 or step % args.log_every == 0:
                metrics = totals.report(world)
                if run:
                    run.record("train", epoch, step, lr=lr, gain=float(gain), online_gan=int(gan_active),
                               **metrics)
                if validate:
                    stop_early = torch.zeros((), dtype=torch.int32, device=device)
                    with torch.no_grad():
                        val = _validation(args, run, epoch, step, planner, tract, criterion,
                                          loaders["val"], gain, device, world)
                    improved = val < best
                    best = min(best, val)
                    state = None
                    if run:
                        state = dict(planner=planner.state_dict(), optimizer=opt.state_dict(),
                                     epoch=epoch, step=step, gain=float(gain), best_loss=best,
                                     val_loss=val, cache_version=meta["version"],
                                     config={k: str(v) if isinstance(v, Path) else v
                                             for k, v in vars(args).items()})
                        if args.online_gan:
                            state.update(online_disc=disc.state_dict(), d_optimizer=d_opt.state_dict())
                        run.save("latest.pt", state)
                        if improved:
                            run.save("best.pt", state)
                        if args.score_previews:
                            with torch.no_grad():
                                scorer, summ = _score_previews(
                                    run, preview_texts, epoch, step, device,
                                    scorer=scorer, roles=("pred", "ordinary"),
                                )
                            ord_uv2 = summ["ordinary"]["utmosv2"]
                            ord_wer = summ["ordinary"]["whisper_wer"]
                            if ord_uv2 > best_ord_uv2:
                                best_ord_uv2 = ord_uv2
                                run.save("best_uv2.pt", state)
                            if step0_ord_uv2 is not None and (ord_uv2 < step0_ord_uv2 - 0.35 or ord_wer > 0.70):
                                run.record("mid_eval_regression", epoch, step,
                                           step0_ord_uv2=step0_ord_uv2, ord_uv2=ord_uv2,
                                           ord_wer=ord_wer, drop=step0_ord_uv2 - ord_uv2)
                                print(f"[MID_EVAL_REGRESSION] step={step} ord_uv2={ord_uv2:.3f} "
                                      f"(step0={step0_ord_uv2:.3f}) ord_wer={ord_wer * 100:.1f}%",
                                      flush=True)
                            if (args.early_stop_uv2_drop > 0 and step0_ord_uv2 is not None
                                    and ord_uv2 < step0_ord_uv2 - args.early_stop_uv2_drop):
                                stop_early.fill_(1)
                        if args.mid_eval_dev16:
                            dev16_proc = _launch_mid_dev16(args, run, step, dev16_proc)
                    if world > 1:
                        torch.distributed.broadcast(stop_early, src=0)
                        torch.distributed.barrier(device_ids=[device.index])
                    if int(stop_early.item()):
                        if run:
                            print(f"[mid_eval] early stopping at step={step} "
                                  f"(ord_uv2 drop > {args.early_stop_uv2_drop})", flush=True)
                        stopped = True
                        break
                totals = _Totals(device)
        if stopped:
            break
    if dev16_proc is not None:
        dev16_proc.wait()
    return step, preview_texts


def _run(args, rank, world, device, run):
    meta, panels = _metadata(args.cache_dir, args.allow_relaxed_gate)
    torch.manual_seed(args.seed)
    planner = Planner(meta, residual=args.residual).to(device)
    tract = DiffMultiOrganTract().to(device)
    # Serialize first build and pretrained model acquisition on a cold host.
    if rank == 0:
        _extension()
        criterion = LossV2(device).eval()
    if world > 1:
        torch.distributed.barrier(device_ids=[device.index])
        if rank:
            _extension()
            criterion = LossV2(device).eval()

    gain = torch.empty((), device=device)
    if run:
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in planner.named_children()}
        print(json.dumps(dict(parameters=counts, world_size=world, no_cavity=True,
                              train=len(meta["queries"]["train"]), val=len(meta["queries"]["val"]))),
              flush=True)
        requests = _smoke_requests(meta, panels, args)
        contract = _contract(meta, args, requests)
        if args.smoke_receipt:
            receipt = torch.load(args.smoke_receipt, weights_only=True, map_location="cpu")
            if (receipt["contract"] != contract or len(receipt["losses"]) != 10
                    or not receipt["losses"][-1] < receipt["losses"][0]
                    or not math.isfinite(receipt["gain"]) or receipt["gain"] <= 0):
                raise ValueError("mismatched or incomplete smoke receipt")
            gain.fill_(receipt["gain"])
        else:
            cf = int(round(args.crop_sec * 100)) if args.crop_sec > 0 else 0
            dataset = _Clips(args.cache_dir, meta, "train", residual=args.residual, crop_frames=cf)
            if cf > 0:
                requests = [(*r, args.seed + 10000 + idx) for idx, r in enumerate(requests)]
            batch = _to_device(_collate([dataset[r] for r in requests]), device, args.seed,
                               residual=args.residual)
            if args.smoke_test:
                _smoke(args, run, planner, tract, criterion, batch, contract)
                return
            with torch.no_grad():
                raw = _render(planner, planner, tract, batch)[0]
                gain.copy_(_gain(raw, batch["lengths"]))
            del raw, dataset, batch
        run.record("calibration", 0, 0, gain=float(gain), reused_smoke=int(bool(args.smoke_receipt)))
    if world > 1:
        torch.distributed.broadcast(gain, src=0)
    step, texts = _train(args, run, rank, world, device, meta, panels, planner, tract, criterion, gain)
    del texts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache_v2")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--smoke-receipt", type=Path, help="reuse the fixed step-zero gain from smoke.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8, help="whole utterances per GPU")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--score-previews", action="store_true",
                        help="score val previews (UTMOSv2, Whisper WER, true flutter) at step 0 and every val_every")
    parser.add_argument("--mid-eval-dev16", action="store_true",
                        help="launch non-blocking background dev16 eval at step 0 and every val_every")
    parser.add_argument("--early-stop-uv2-drop", type=float, default=0.0,
                        help="stop early if ordinary preview UV2 drops more than this below step 0 (0=disabled)")
    parser.add_argument("--allow-relaxed-gate", action="store_true",
                        help="accept aligned cache with both sexes F1>=0.60 and gain>=0.30")
    parser.add_argument("--residual", action="store_true",
                        help="use Step-0 anchored DiffMotorBrainV25 + F0-anchored PhysicalSpeakerEncoder")
    parser.add_argument("--crop-sec", type=float, default=0.0,
                        help="random active-speech crop duration in seconds during training (0=full)")
    parser.add_argument("--online-gan", action="store_true")
    parser.add_argument("--gan-warmup-steps", type=int, default=400)
    parser.add_argument("--d-lr", type=float, default=2e-4)
    parser.add_argument("--gan-weight", type=float, default=.05)
    parser.add_argument("--fm-weight", type=float, default=1.)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    args = parser.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = ROOT / "runs" / ("diff_brain_v2_smoke" if args.smoke_test else "diff_brain_v2")
    if min(args.batch_size, args.log_every, args.val_every, args.epochs, args.gan_warmup_steps) < 1:
        parser.error("require positive batch size, intervals, epochs and GAN warmup")
    if min(args.workers, args.warmup_steps, args.seed) < 0:
        parser.error("workers, scheduler warmup and seed must be nonnegative")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.d_lr, args.gan_weight, args.fm_weight)):
        parser.error("require finite positive learning rates and GAN weights")
    if not math.isfinite(args.early_stop_uv2_drop) or args.early_stop_uv2_drop < 0:
        parser.error("--early-stop-uv2-drop must be finite and nonnegative")
    if args.smoke_test and (args.smoke_receipt or args.online_gan or args.score_previews
                            or args.mid_eval_dev16 or args.early_stop_uv2_drop > 0):
        parser.error("receipt reuse, GAN and validation scoring are --train options")
    return args


def main():
    args = parse_args()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if args.smoke_test and world != 1:
        raise ValueError("run the ten-step smoke test on one GPU")
    if torch is None or not torch.cuda.is_available():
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
