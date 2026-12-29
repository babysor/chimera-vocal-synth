#!/usr/bin/env python3
"""Cache Chimera plans, smoke-test the physical VJP, or train the motor planner.

The only learned synthesis component is DiffMotorBrain, upstream of phonation.
Real audio and the optional frozen V6 judge are loss-side data only. Run from
the repository root. No CUDA or torch import is required for manifest checks.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PHYS = Path(__file__).resolve().parents[1]
ROOT = Path("/workspace/ut-phys")
if str(PHYS) not in sys.path:
    sys.path.insert(0, str(PHYS))

if __package__:
    from .diff_glottis import DiffGlottis, FRAME_HZ, FS, HOP
    from .diff_motor_brain import FEAT_DIM, DiffMotorBrain, smoothness_loss
    from .waveguide_cuda import DiffFDTDTract, WALL_CHEEK, _extension, torch
else:
    from diff_glottis import DiffGlottis, FRAME_HZ, FS, HOP
    from diff_motor_brain import FEAT_DIM, DiffMotorBrain, smoothness_loss
    from waveguide_cuda import DiffFDTDTract, WALL_CHEEK, _extension, torch

FFTS = (256, 512, 1024, 2048)
MIN_FRAMES = math.ceil(max(FFTS) / HOP)
CACHE_VERSION = 1


def _text_key(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty or missing transcript")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def blocked_texts(panel_dir=PHYS):
    """Load both panels unconditionally. Missing or malformed panels are fatal."""
    blocked = set()
    for name, splits in (("panel.json", ("dev16", "held16")),
                         ("panel_v2.json", ("dev48", "held64"))):
        panel = json.loads((panel_dir / name).read_text())
        for split in splits:
            if not panel[split]:
                raise ValueError(f"empty {name} {split}")
            blocked.update(_text_key(row["text"]) for row in panel[split])
    return blocked


def read_manifest(path, *, max_train=4000, max_val=200, seed=42, panel_dir=PHYS):
    """Filter before limiting either split. Do not touch excluded recordings."""
    path = Path(path)
    rows = json.loads(path.read_text())
    if isinstance(rows, dict):
        if "train" in rows:
            rows = [dict(row, split=split) for split in ("train", "val", "validation")
                    for row in rows.get(split, ())]
        else:
            rows = rows.get("rows", rows.get("items", rows.get("utterances")))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a nonempty VCTK manifest")
    blocked = blocked_texts(panel_dir)
    selected = {"train": [], "val": []}
    excluded = dict.fromkeys(selected, 0)
    seen = set()
    for row in rows:
        split = str(row["split"]).strip().lower()
        if split in ("valid", "validation"):
            split = "val"
        if split not in selected:
            continue
        text = row.get("text", row.get("transcript"))
        if _text_key(text) in blocked:
            excluded[split] += 1
            continue
        source = row.get("real_flac") or row.get("wav") or row.get("path")
        speaker = row.get("speaker", row.get("speaker_id"))
        gender = str(row.get("gender", row.get("body"))).strip().lower()
        body = {"m": "male", "male": "male", "f": "female", "female": "female"}.get(gender)
        if not source or speaker is None or not str(speaker).strip() or body is None:
            raise ValueError(f"missing path, speaker or gender on {row.get('id', source)}")
        if int(row.get("sr", FS)) != FS:
            raise ValueError(f"non-native sample rate for {source}")
        audio_path = path.parent / source
        uid = str(row.get("id") or audio_path.stem)
        if uid in seen:
            raise ValueError(f"duplicate Chimera plan ID {uid}")
        seen.add(uid)
        selected[split].append(dict(id=uid, text=text, speaker=str(speaker),
                                    body=body, path=audio_path))
    rng = random.Random(seed)
    for split, limit in (("train", max_train), ("val", max_val)):
        if limit < 1 or not selected[split]:
            raise ValueError(f"no usable {split} rows after panel exclusion")
        if len(selected[split]) > limit:
            rng.shuffle(selected[split])
            del selected[split][limit:]
    return selected, excluded


def _read_audio(row):
    import soundfile as sf

    x, sr = sf.read(str(row["path"]), dtype="float32")
    if sr != FS or x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError(f"{row['path']}: expected finite, mono, native 48 kHz")
    # Same recording-level gain convention as train_disc_v5.load_48k_norm,
    # with a strict native-rate check before any conversion could take place.
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    if rms <= 1e-4:
        raise ValueError(f"silent recording {row['path']}")
    return np.clip(x * (.079 / rms), -1., 1.).astype(np.float32, copy=False)


def _chunks(frames, max_frames):
    """Keep every shared full hop, dividing evenly to avoid tiny end fragments."""
    count = math.ceil(frames / max_frames)
    if not count or frames < count * MIN_FRAMES:
        raise ValueError(f"cannot form complete {max(FFTS)}-sample STFTs from {frames} hops")
    for i in range(count):
        start = frames * i // count
        yield start, frames * (i + 1) // count - start


def _save_new(data, path):
    # Exclusive creation also prevents simultaneous cache builders sharing shards.
    with path.open("xb") as stream:
        torch.save(data, stream)


def prepare_cache(args):
    from eval_harness import ChimeraDaemon
    from p2_motor_model import extract_plan_features_daemon

    splits, excluded = read_manifest(args.manifest, max_train=args.max_train,
                                     max_val=args.max_val, seed=args.seed)
    speakers = sorted({row["speaker"] for row in splits["train"]})
    speaker_map = {name: i + 1 for i, name in enumerate(speakers)}
    max_frames = round(args.max_sec * FRAME_HZ)
    dest = args.cache_dir
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "meta.pt").exists() or (dest / "train_00000.pt").exists():
        raise FileExistsError(f"cache already present in {dest}, use a fresh --cache-dir")
    print("Panel exclusions", excluded, "selected", {k: len(v) for k, v in splits.items()},
          flush=True)
    index = {"train": [], "val": []}
    total = np.zeros(FEAT_DIM, np.float64)
    total_sq = np.zeros_like(total)
    train_frames = 0
    alignment = {}
    started = time.monotonic()
    # ChimeraDaemon's no_cavity=True is its --no-cavity / disable_cavity switch.
    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    try:
        with ThreadPoolExecutor(max_workers=min(4, args.jobs)) as readers:
            for split, rows in splits.items():
                stats = alignment[split] = dict(utterances=len(rows), paired_frames=0,
                                                extra_plan_frames=0, extra_audio_samples=0)
                for start in range(0, len(rows), args.shard_size):
                    batch = rows[start:start + args.shard_size]
                    pending = [readers.submit(_read_audio, row) for row in batch]
                    plans = extract_plan_features_daemon(daemon, batch, {})
                    name = f"{split}_{start // args.shard_size:05d}.pt"
                    feats, audio = [], []
                    offset = 0
                    for row, future in zip(batch, pending):
                        x, plan = future.result(), plans[row["id"]]
                        z, f0, female = plan["features"], plan["base_f0"], plan["is_female"]
                        if (not math.isclose(plan["dt"], .01, abs_tol=1e-8)
                                or z.shape != (plan["n_frames"], FEAT_DIM)
                                or not (math.isfinite(f0) and f0 > 0)
                                or female != (row["body"] == "female")
                                or not np.all(z[:, -1] == float(female))):
                            raise ValueError(f"bad 100 Hz plan or conditioning on {row['id']}")
                        # The transcript and recording have no forced alignment.
                        # Pair from t=0 on their common native time axis, no warp.
                        n = min(len(z), len(x) // HOP)
                        stats["extra_plan_frames"] += len(z) - n
                        stats["extra_audio_samples"] += len(x) - n * HOP
                        stats["paired_frames"] += n
                        for pos, size in _chunks(n, max_frames):
                            index[split].append(dict(shard=name, offset=offset + pos, frames=size,
                                id=row["id"], start=pos, base_f0=f0, is_female=float(female),
                                spk_id=speaker_map.get(row["speaker"], 0)))
                        feats.append(z[:n])
                        audio.append(x[:n * HOP])
                        offset += n
                    z = np.concatenate(feats)
                    if split == "train":
                        total += z.sum(0, dtype=np.float64)
                        total_sq += np.einsum("ij,ij->j", z, z, dtype=np.float64)
                        train_frames += len(z)
                    _save_new({"features": torch.from_numpy(z),
                               "audio": torch.from_numpy(np.concatenate(audio))}, dest / name)
                    print(f"{name} {start + len(batch)}/{len(rows)} utterances, "
                          f"{len(index[split])} clips, {time.monotonic()-started:.1f}s", flush=True)
    finally:
        daemon.close()
    mean = total / train_frames
    std = np.sqrt(np.maximum(total_sq / train_frames - mean ** 2, 0.))
    meta = dict(version=CACHE_VERSION, fs=FS, hop=HOP, max_frames=max_frames,
                manifest=str(args.manifest), binary=str(args.bin), seed=args.seed,
                panel_excluded=excluded, alignment=alignment, speaker_map=speaker_map,
                feat_mean=torch.from_numpy(mean.astype(np.float32)),
                feat_std=torch.from_numpy(std.astype(np.float32)), index=index)
    _save_new(meta, dest / "meta.pt.tmp")
    (dest / "meta.pt.tmp").replace(dest / "meta.pt")
    print("Cache ready", dest, json.dumps(alignment), flush=True)


def _load_meta(dest):
    meta = torch.load(dest / "meta.pt", map_location="cpu", weights_only=True)
    if (meta["version"], meta["fs"], meta["hop"]) != (CACHE_VERSION, FS, HOP):
        raise ValueError(f"incompatible cache in {dest}")
    if not all(meta["index"][s] for s in ("train", "val")):
        raise ValueError("empty train or val index")
    return meta


class _Clips:
    """Lazy memory-mapped shards. Workers share the OS page cache across ranks."""

    def __init__(self, dest, index):
        self.dest, self.index = dest, index
        self.shards = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, request):
        i, start, width = request
        row = self.index[i]
        name = row["shard"]
        if name not in self.shards:
            self.shards[name] = torch.load(self.dest / name, map_location="cpu",
                                           weights_only=True, mmap=True)
        shard = self.shards[name]
        offset = row["offset"] + start
        n = min(width, row["frames"] - start)
        z = shard["features"][offset:offset + n]
        x = shard["audio"][offset * HOP:(offset + n) * HOP]
        if len(z) != n or len(x) != n * HOP:
            raise ValueError(f"truncated shard {name} on {row['id']}")
        if n < width:  # Only validation pads. Mask the tail out of RMS and STFT.
            z = torch.cat((z, z[-1:].expand(width - n, -1)))
            x = torch.nn.functional.pad(x, (0, (width - n) * HOP))
        return z, row["base_f0"], row["is_female"], row["spk_id"], x, n


class _TrainBatches:
    """Bucket a shuffled rank-local epoch, then draw aligned, unpadded crops."""

    def __init__(self, sampler, index, args):
        self.sampler, self.index = sampler, index
        self.batch_size, self.cap = args.batch_size, args.chunk_frames

    def __len__(self):
        return math.ceil(len(self.sampler) / self.batch_size)

    def __iter__(self):
        s = self.sampler
        rng = random.Random(s.seed + s.epoch * s.num_replicas + s.rank)
        lengths = [row["frames"] for row in self.index]
        order = sorted(s, key=lambda i: min(self.cap, lengths[i]) // 8)
        batches = [order[j:j + self.batch_size] for j in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        for ids in batches:
            width = min(self.cap, min(lengths[i] for i in ids))
            yield [(i, rng.randint(0, lengths[i] - width), width) for i in ids]


def _loaders(meta, args, rank, world):
    from torch.utils.data import DataLoader, DistributedSampler

    train = _Clips(args.cache_dir, meta["index"]["train"])
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=args.seed,
                                 shuffle=True, drop_last=False)
    batches = _TrainBatches(sampler, train.index, args)
    train_loader = DataLoader(train, batch_sampler=batches, num_workers=args.workers,
                              pin_memory=True, persistent_workers=args.workers > 0,
                              multiprocessing_context="spawn" if args.workers else None)
    # Partition whole sorted batches, without DistributedSampler's repeated
    # tail examples. The first four WAVs always belong to rank zero.
    val = _Clips(args.cache_dir, meta["index"]["val"])
    size = max(4, args.batch_size)
    order = sorted(range(len(val)), key=lambda i: -val.index[i]["frames"])
    val_batches = []
    for j in range(rank * size, len(order), world * size):
        width = val.index[order[j]]["frames"]
        val_batches.append([(i, 0, width) for i in order[j:j + size]])
    val_loader = DataLoader(val, batch_sampler=val_batches, pin_memory=True)
    return train_loader, sampler, val_loader


def _device_batch(batch, device):
    z, base, female, speaker, target, frames = batch
    inputs = (z.to(device, non_blocking=True),
              base.to(device, dtype=torch.float32, non_blocking=True),
              female.to(device, dtype=torch.float32, non_blocking=True),
              speaker.to(device, dtype=torch.long, non_blocking=True))
    return inputs, target.to(device, non_blocking=True), frames.to(device, non_blocking=True)


def _brain(meta, device):
    model = DiffMotorBrain(n_speakers=len(meta["speaker_map"]) if meta else 0)
    if meta:
        model.set_norm(meta["feat_mean"], meta["feat_std"])
    return model.to(device=device, dtype=torch.float32)


class _Physics:
    """Render in float32 from motor outputs alone. Return the drive for VJP checks."""

    def __init__(self, device):
        self.glottis = DiffGlottis().to(device)
        self.tract = DiffFDTDTract(fs=FS, frame_hz=FRAME_HZ, ckpt_every=128).to(device)

    def __call__(self, out, seed):
        area = out["area_frames"]
        flow, anterior = self.glottis(out["glottal_ctrl"], area, seed=seed)
        y = self.tract(area, flow, out["wall_params"], out["rad_params"])
        return y + anterior, flow


def _match_rms(raw, target, frames=None):
    """Differentiable per-clip microphone gain, applied only on the loss side."""
    if frames is not None:
        mask = torch.arange(raw.size(1), device=raw.device) < (frames * HOP)[:, None]
        raw = raw * mask
    target_norm = torch.linalg.vector_norm(target, dim=1, keepdim=True)
    pred_norm = torch.linalg.vector_norm(raw, dim=1, keepdim=True)
    return raw * (target_norm / pred_norm.clamp_min(1e-8))


class _MRSTFT:
    """Per-clip spectral convergence plus log L1 on complete Hann windows."""

    def __init__(self, device):
        self.windows = [torch.hann_window(n, device=device, dtype=torch.float32) for n in FFTS]

    def _magnitudes(self, x):
        return [torch.stft(x, n, hop_length=n // 4, center=False, window=w,
                           return_complex=True).abs() for n, w in zip(FFTS, self.windows)]

    def reference(self, target):
        return [(m, (m + 1e-5).log()) for m in self._magnitudes(target)]

    def __call__(self, pred, reference, frames=None):
        terms = []
        for n, p, (r, log_r) in zip(FFTS, self._magnitudes(pred), reference):
            delta = p - r
            log_delta = ((p + 1e-5).log() - log_r).abs()
            if frames is None:
                log_l1 = log_delta.mean(dim=(1, 2))
            else:
                counts = (frames * HOP - n) // (n // 4) + 1
                valid = torch.arange(p.size(2), device=p.device) < counts[:, None, None]
                delta, r = delta * valid, r * valid
                log_l1 = (log_delta * valid).sum((1, 2)) / (counts * p.size(1))
            sc = torch.linalg.vector_norm(delta, dim=(1, 2)) / (
                torch.linalg.vector_norm(r, dim=(1, 2)).clamp_min(1e-9))
            terms.append(sc + log_l1)
        return torch.stack(terms).mean(0)


class _FrozenV6:
    """Four calibrated V6 heads for the loss only, never part of synthesis."""

    def __init__(self, path, device):
        from train_disc_v5 import (DiscV5, _downsample_48_to_24, _extract_ssl_feat_from_24k,
                                   _load_frozen_wavlm7)

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("arch") != "v6_native48_11era":
            raise ValueError(f"{path} is not the expected native-48k disc_v6 checkpoint")
        self.disc = DiscV5()
        self.disc.load_state_dict(ckpt["state_dict"], strict=True)
        self.disc.to(device).eval().requires_grad_(False)
        self.wavlm = _load_frozen_wavlm7(device).eval().requires_grad_(False)
        self.downsample = _downsample_48_to_24
        # The scoring helper is @torch.no_grad(). Run its exact wrapped body
        # (including its WavLM autocast) with the waveform graph intact.
        self.extract = inspect.unwrap(_extract_ssl_feat_from_24k)
        stats = [ckpt["cal_stats"][k] for k in ("mpd", "mrd24", "mrd48", "ssl")]
        if not all(math.isfinite(s["mean"]) and math.isfinite(s["std"]) and s["std"] > 0
                   for s in stats):
            raise ValueError("invalid V6 head calibration")
        self.mean = torch.tensor([s["mean"] for s in stats], device=device)
        self.std = torch.tensor([s["std"] for s in stats], device=device)

    def __call__(self, pred):
        wav24 = self.downsample(pred)
        ssl = self.extract(self.wavlm, wav24)
        if not ssl.requires_grad:
            raise RuntimeError("WavLM detached the guidance input")
        heads = self.disc.forward_heads(pred, wav24, ssl)
        if not all(h.requires_grad for h in heads):
            raise RuntimeError("detached V6 head")
        scores = (torch.stack(heads, dim=1) - self.mean) / self.std
        return torch.relu(1. - scores).mean()


def _disc_weight(args, step):
    if args.disc_v6 is None:
        return 0.
    warmup = args.disc_warmup_steps
    return args.disc_weight * min(1., max(0., (step - warmup) / max(1, warmup)))


def _synthetic_batch(physics, device, frames, seed):
    """Eight synthetic plans and independent, purely physical teacher clips."""
    b = 8
    female = (torch.arange(b, device=device) % 2).float()
    base = 104. + 100. * female
    speaker = torch.zeros(b, dtype=torch.long, device=device)
    t = torch.linspace(0., 1., frames, device=device)[None, :]
    slow = torch.sin(math.pi * t + torch.arange(b, device=device)[:, None] * .45)
    z = torch.randn(b, frames, FEAT_DIM, device=device) * .1
    z[..., 0] = .01 * slow
    z[..., 4] = slow
    z[..., -1] = female[:, None]
    section = torch.linspace(0., 1., 22, device=device)
    area = 2.1 + .85 * torch.cos(math.pi * section) + .3 * slow[..., None]
    ctrl = torch.stack((base[:, None] * torch.exp2(z[..., 0]), 175. + 45. * slow,
                        .62 + .02 * slow, .68 - .02 * slow, .05 + .01 * slow), dim=-1)
    teacher = dict(area_frames=area, glottal_ctrl=ctrl,
                   wall_params=torch.tensor(WALL_CHEEK, device=device),
                   rad_params=torch.ones(2, device=device))
    y, _ = physics(teacher, seed)
    target = .079 * y / y.square().mean(1, keepdim=True).clamp_min(1e-12).sqrt()
    return (z, base, female, speaker), target


def _smoke_data(args, physics, device):
    width = min(40, args.chunk_frames)
    if not (args.cache_dir / "meta.pt").is_file():
        if (args.cache_dir / "train_00000.pt").exists():
            raise RuntimeError("incomplete cache, missing meta.pt")
        print("Smoke data: synthetic physical targets (cache absent)", flush=True)
        with torch.no_grad():
            inputs, target = _synthetic_batch(physics, device, width, args.seed)
        return None, inputs, target
    meta = _load_meta(args.cache_dir)
    data = _Clips(args.cache_dir, meta["index"]["train"])
    if len(data) < 8:
        raise ValueError("smoke test needs at least eight cached train clips")
    ids = random.Random(args.seed).sample(range(len(data)), 8)
    width = min(width, min(data.index[i]["frames"] for i in ids))
    clips = [data[i, (data.index[i]["frames"] - width) // 2, width] for i in ids]
    inputs, target, _ = _device_batch(torch.utils.data.default_collate(clips), device)
    print(f"Smoke data: eight cached train clips, {width} frames each", flush=True)
    return meta, inputs, target


def _optimizer(brain, lr):
    return torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-2)


def _clip(brain):
    return torch.nn.utils.clip_grad_norm_(brain.parameters(), max_norm=1., error_if_nonfinite=True)


def smoke_test(args, device):
    physics, spectral = _Physics(device), _MRSTFT(device)
    meta, inputs, target = _smoke_data(args, physics, device)
    brain = _brain(meta, device)
    opt = _optimizer(brain, args.lr)
    ref = spectral.reference(target)
    judge = _FrozenV6(args.disc_v6, device) if args.disc_v6 else None
    torch.cuda.reset_peak_memory_stats(device)
    losses, norms = [], []
    for i in range(10):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr * .5 * (1. + math.cos(math.pi * i / 10))
        out = brain(*inputs)
        raw, flow = physics(out, args.seed)
        flow.retain_grad()
        ctrl = out["glottal_ctrl"]
        ctrl.retain_grad()
        pred = _match_rms(raw, target)
        if judge is not None and i == 0:
            # A separate input VJP preserves a pure MR-STFT overfit test.
            (guide_grad,) = torch.autograd.grad(judge(pred), pred)
            guide_norm = float(guide_grad.norm())
            if not math.isfinite(guide_norm) or guide_norm <= 0:
                raise FloatingPointError("missing or invalid V6 waveform gradient")
            print(f"Frozen V6 input gradient norm {guide_norm:.6g}", flush=True)
        loss = spectral(pred, ref).mean()
        loss.backward()
        missing = [name for name, p in brain.named_parameters() if p.grad is None]
        if missing or flow.grad is None or ctrl.grad is None:
            raise RuntimeError(f"disconnected motor/physics gradient {missing}")
        # This checks every parameter gradient for non-finites before the step.
        # Pitch affects only the injected flow, never the anterior branch.
        norm = _clip(brain)
        checks = torch.stack((norm, flow.grad.norm(), ctrl.grad[..., 0].norm(),
                              brain.motor.weight.grad[-5].norm()))
        ok = (torch.isfinite(raw).all() & torch.isfinite(flow).all()
              & torch.isfinite(pred).all() & torch.isfinite(loss)
              & torch.isfinite(checks).all() & (checks > 0).all())
        if not ok.item():
            raise FloatingPointError(f"smoke step {i + 1} invalid audio, loss or VJP {checks}")
        losses.append(float(loss.detach()))
        norms.append(checks.tolist())
        opt.step()
        if i == 0:
            torch.cuda.synchronize(device)  # exclude JIT, first kernels and Adam allocations
            start = time.perf_counter()
    torch.cuda.synchronize(device)
    ms = 1000 * (time.perf_counter() - start) / 9
    with torch.no_grad():
        raw, _ = physics(brain(*inputs), args.seed)
        final = spectral(_match_rms(raw, target), ref).mean()
        losses.append(float(final))
    print(json.dumps(dict(data="cache" if meta else "synthetic", steps=10, clips=8,
                          params=brain.count_params(), mrstft=losses,
                          min_grad_norm=dict(zip(("brain", "drive", "f0", "pitch_head"),
                                                 np.min(norms, axis=0).tolist())),
                          ms_per_step=ms, peak_mem_mb=torch.cuda.max_memory_allocated(device) / 2**20),
                     allow_nan=False), flush=True)
    if not torch.isfinite(raw).all() or not math.isfinite(losses[-1]) or losses[-1] >= losses[0]:
        raise RuntimeError("MR-STFT did not decrease on the fixed smoke batch")


def _learning_rate(args, step, total):
    if step <= args.warmup_steps:
        return args.lr * step / args.warmup_steps
    progress = (step - args.warmup_steps - 1) / (total - args.warmup_steps)
    return args.lr * .5 * (1. + math.cos(math.pi * progress))


class _Run:
    """Rank-zero log and checkpoint owner. Start each run in a fresh directory."""

    def __init__(self, dest):
        self.dest = dest
        dest.mkdir(parents=True, exist_ok=True)
        files = ["best.pt", "latest.pt"] + [
            f"{role}_{i}.wav" for role in ("pred", "target") for i in range(4)]
        if any((dest / name).exists() for name in files):
            raise FileExistsError(f"existing run in {dest}, use a fresh --out-dir")
        self.log = (dest / "train_log.jsonl").open("x", buffering=1)
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ModuleNotFoundError as exc:
            if exc.name != "tensorboard":
                raise
            self.writer = None
            print("TensorBoard unavailable, logging metrics to train_log.jsonl only", flush=True)
        else:
            self.writer = SummaryWriter(str(dest / "tb"))

    def record(self, split, epoch, step, **values):
        row = dict(split=split, epoch=epoch, step=step, **values)
        line = json.dumps(row, allow_nan=False, separators=(",", ":"))
        print(line, file=self.log)
        print(line, flush=True)
        if self.writer is not None:
            for key, value in values.items():
                self.writer.add_scalar(f"{split}/{key}", value, step)

    def save(self, name, state):
        tmp = self.dest / (name + ".tmp")
        _save_new(state, tmp)
        tmp.replace(self.dest / name)

    def close(self):
        self.log.close()
        if self.writer is not None:
            self.writer.close()


def _validation(brain, physics, spectral, loader, device, rank, world, args):
    # Unwrapped model, since different ranks can have different batch counts.
    brain.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    preview = None
    with torch.no_grad():
        for j, batch in enumerate(loader):
            inputs, target, frames = _device_batch(batch, device)
            raw, _ = physics(brain(*inputs), args.seed + rank + world * j)
            pred = _match_rms(raw, target, frames)
            values = spectral(pred, spectral.reference(target), frames)
            totals[0] += values.double().sum()
            totals[1] += len(target)
            if rank == 0 and j == 0:
                preview = pred[:4], batch[4][:4], batch[-1][:4]
    if world > 1:
        torch.distributed.all_reduce(totals)
    loss, count = totals.tolist()
    if not math.isfinite(loss) or count != len(loader.dataset):
        raise RuntimeError(f"invalid validation total {loss} over {count} clips")
    if preview is not None:
        import soundfile as sf

        pred, target, lengths = preview
        for role, waves in (("pred", pred), ("target", target)):
            for i, (wav, n) in enumerate(zip(waves.cpu().numpy(), lengths)):
                path = args.out_dir / f"{role}_{i}.wav"
                if role == "target" and path.exists():
                    continue  # fixed validation order, already written on the first pass
                tmp = path.with_suffix(".tmp.wav")
                with tmp.open("xb") as f:
                    sf.write(f, wav[:int(n) * HOP], FS, format="WAV", subtype="FLOAT")
                tmp.replace(path)
    brain.train()
    return loss / count


def _train_metrics(totals, started, device, world):
    torch.cuda.synchronize(device)
    timing = torch.tensor([time.perf_counter() - started,
                           torch.cuda.max_memory_allocated(device) / 2**20], device=device)
    if world > 1:
        torch.distributed.all_reduce(totals)
        torch.distributed.all_reduce(timing, op=torch.distributed.ReduceOp.MAX)
    loss, mr, smooth, guide, norm, clips, seconds = totals.tolist()
    elapsed, peak = timing.tolist()
    return dict(loss=loss / clips, mrstft=mr / clips, smooth=smooth / clips,
                guidance=guide / clips, grad_norm=norm / clips, clips_s=clips / elapsed,
                audio_sec_s=seconds / elapsed, peak_mem_mb=peak)


def train(args, device, rank, world):
    meta = _load_meta(args.cache_dir)
    train_loader, sampler, val_loader = _loaders(meta, args, rank, world)
    # On a cold single-node torchrun, let only rank zero build the inline
    # extension. Load it on every rank before timing the first training step.
    if rank == 0:
        _extension()
    if world > 1:
        torch.distributed.barrier(device_ids=[device.index])
        if rank != 0:
            _extension()
    brain = _brain(meta, device)
    model = brain
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            brain, device_ids=[device.index], output_device=device.index,
            broadcast_buffers=False, find_unused_parameters=False)
    physics, spectral = _Physics(device), _MRSTFT(device)
    total_steps = args.epochs * len(train_loader)
    judge = _FrozenV6(args.disc_v6, device) if _disc_weight(args, total_steps) else None
    opt = _optimizer(brain, args.lr)
    best = float("inf")
    run = _Run(args.out_dir) if rank == 0 else None
    if run:
        if args.disc_v6 and args.disc_weight and not judge:
            print("V6 warmup spans the entire run, no guided steps", flush=True)
        print(f"Training {brain.count_params():,} parameters, {world} GPU(s), "
              f"{len(train_loader.dataset)} clips, {total_steps} steps, "
              f"V6 guidance {'enabled' if judge else 'off'}", flush=True)
    totals = torch.zeros(7, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    step = 0
    try:
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch - 1)
            for batch in train_loader:
                step += 1
                inputs, target, _ = _device_batch(batch, device)
                lr = _learning_rate(args, step, total_steps)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                out = model(*inputs)
                raw, _ = physics(out, args.seed + step * world + rank)
                pred = _match_rms(raw, target)
                mr = spectral(pred, spectral.reference(target)).mean()
                smooth = smoothness_loss(out)
                weight = _disc_weight(args, step)
                guide = judge(pred) if weight else mr.new_zeros(())
                loss = mr + args.smooth_weight * smooth + weight * guide
                loss.backward()
                norm = _clip(brain)
                opt.step()

                totals[:5] += torch.stack((loss.detach(), mr.detach(), smooth.detach(),
                                           guide.detach(), norm)) * len(target)
                totals[5] += len(target)
                totals[6] += target.numel() / FS
                validate = step % args.val_every == 0 or step == total_steps
                report = validate or step == 1 or step % args.log_every == 0
                if report:
                    metrics = _train_metrics(totals, started, device, world)
                    if run:
                        run.record("train", epoch, step, lr=lr, disc_weight=weight, **metrics)
                    totals.zero_()
                if validate:
                    val = _validation(brain, physics, spectral, val_loader, device, rank, world, args)
                    improved = val < best
                    best = min(best, val)
                    if run:
                        state = dict(state_dict=brain.state_dict(), optimizer=opt.state_dict(),
                                     epoch=epoch, step=step, val_mrstft=val, best_mrstft=best,
                                     model_config=dict(n_speakers=len(meta["speaker_map"])),
                                     speaker_map=meta["speaker_map"], cache_version=meta["version"],
                                     args={k: str(v) if isinstance(v, Path) else v
                                           for k, v in vars(args).items()})
                        run.save("latest.pt", state)
                        if improved:
                            run.save("best.pt", state)
                        run.record("val", epoch, step, mrstft=val, best_mrstft=best,
                                   clips=len(val_loader.dataset))
                    if world > 1:
                        torch.distributed.barrier()
                if report:
                    started = time.perf_counter()
    finally:
        if run:
            run.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-cache", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--manifest", type=Path, default=ROOT / "vctk48/manifest.json")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "diff_brain_cache")
    parser.add_argument("--bin", type=Path, default=ROOT / "target/release/chimera_v7_p2")
    parser.add_argument("--jobs", type=int, default=8, help="Chimera daemon parallelism")
    parser.add_argument("--shard-size", type=int, default=64, help="utterances per daemon batch and shard")
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--max-val", type=int, default=200)
    parser.add_argument("--max-sec", type=float, default=2.)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/diff_motor_brain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8, help="clips per GPU")
    parser.add_argument("--chunk-frames", type=int, default=160, help="training crop cap, in 10 ms hops")
    parser.add_argument("--workers", type=int, default=1, help="loader workers per GPU")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--smooth-weight", type=float, default=.02)
    parser.add_argument("--disc-v6", type=Path, help="opt in to the read-only native-48k V6 judge")
    parser.add_argument("--disc-weight", type=float, default=.05)
    parser.add_argument("--disc-warmup-steps", type=int, default=400,
                        help="wait this many steps, then ramp for the same number")
    parser.add_argument("--val-every", type=int, default=250, help="validate every N optimizer steps")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.jobs, args.shard_size, args.max_train, args.max_val, args.batch_size,
           args.epochs, args.log_every, args.val_every) < 1:
        parser.error("jobs, sizes, limits, epochs and intervals must be positive")
    if min(args.workers, args.warmup_steps, args.disc_warmup_steps) < 0:
        parser.error("workers and warmup steps must be nonnegative")
    if (not all(math.isfinite(x) for x in (args.lr, args.smooth_weight, args.disc_weight))
            or args.lr <= 0 or min(args.smooth_weight, args.disc_weight) < 0):
        parser.error("require positive lr and nonnegative finite loss weights")
    frames = args.max_sec * FRAME_HZ
    if (not math.isfinite(frames) or not math.isclose(frames, round(frames), abs_tol=1e-8)
            or min(round(frames), args.chunk_frames) < MIN_FRAMES):
        parser.error(f"durations must be whole 100 Hz hops, at least {MIN_FRAMES} frames")
    return args


def main():
    args = parse_args()
    if torch is None:
        raise RuntimeError("PyTorch is required for cache serialization and GPU execution")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1 and not args.train:
        raise ValueError("use a single process for cache preparation and smoke testing")
    torch.set_num_threads(1)
    if args.prepare_cache:
        prepare_cache(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the differentiable FDTD training pipeline")
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    if world > 1:
        torch.distributed.init_process_group(backend="nccl")
    try:
        if args.smoke_test:
            smoke_test(args, device)
        else:
            rank = torch.distributed.get_rank() if world > 1 else 0
            train(args, device, rank, world)
    finally:
        if world > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
