"""Single-node DDP trainer for pre-phonation ProsodyBrain v2."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import random
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

if __package__:
    from . import dataset_prosody_v2 as data
    from .model_prosody_v2_cfm import ProsodyBrainV2, matched_contours
    from .text_encoder_v2 import HERE, TextCache, atomic_save, cache_path, read_catalog
    from .train_prosody_v1 import _Frontends, _corr, _f1, _mean, _quantiles, mixing_probability
else:
    import dataset_prosody_v2 as data
    from model_prosody_v2_cfm import ProsodyBrainV2, matched_contours
    from text_encoder_v2 import HERE, TextCache, atomic_save, cache_path, read_catalog
    from train_prosody_v1 import _Frontends, _corr, _f1, _mean, _quantiles, mixing_probability

REVISION = "prosody_v6/v2_ot_cfm_1"
INPUTS = ("tokens", "boundary", "mask", "profile", "text", "has_text", "style_id")
TARGETS = ("duration", "pause", "pause_occurs", "timing", "semitone", "voiced",
           "pitch_valid", "energy", "energy_mask", "delta_mask")


class BalancedBatches:
    """Stratified global batches, shuffled shards and cyclic draws within each corpus."""
    def __init__(self, rows, batch_size, rank, world, seed, ratios, expresso):
        self.size, self.rank, self.world, self.seed = batch_size, rank, world, seed
        self.epoch = 0
        self.steps = math.ceil(len(rows)/(batch_size * world))
        self.shards = defaultdict(lambda: defaultdict(list))
        weights = data.balanced_weights(rows, ratios, expresso).tolist()
        masses = Counter()
        for i, row in enumerate(rows):
            name = data.corpus_name(row)
            masses[name] += weights[i]
            self.shards[name][row["root"], row["shard"]].append(i)
        self.masses = dict(masses)

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        def stream(shards):
            groups = list(shards.values())
            while True:
                rng.shuffle(groups)
                for indices in groups:
                    yield from rng.sample(indices, len(indices))
        streams = {k: stream(v) for k, v in self.shards.items()}
        # All ranks advance the same global streams. Stratify before rank slicing
        # to bound batch-to-batch fluctuation, even for small corpora.
        batch = self.size * self.world
        for _ in range(len(self)):
            offset = rng.random()
            group = []
            total = 0.
            for name, mass in self.masses.items():
                total += mass
                end = math.floor(total*batch + offset)
                group.extend(next(streams[name]) for _ in range(end - len(group)))
            rng.shuffle(group)
            yield group[self.rank::self.world]


def _collate(records):
    batch = data.collate_prosody(records)
    return dict(inputs={k: batch["inputs"][k] for k in INPUTS},
                targets={k: batch["targets"][k] for k in TARGETS},
                metadata=[(m["corpus_name"], m["style"]) for m in batch["metadata"]])


def _move(batch, device):
    return [{k: v.to(device, non_blocking=True) for k, v in batch[group].items()}
            for group in ("inputs", "targets")]


def _summary(items):
    def join(key):
        return np.concatenate([r[key] for r in items]) if items else np.empty(0)
    d, ref_d = join("duration"), join("ref_duration")
    p, ref_p = join("pause"), join("ref_pause")
    f, ref_f = join("pitch"), join("ref_pitch")
    uv, ref_uv = join("uv") > 0, join("ref_uv") > 0
    pred, target = _quantiles(f), _quantiles(ref_f)
    ps, ts = (float(f.std()), float(ref_f.std())) if len(f) else (None, None)
    return dict(utterances=len(items), phones=len(d), boundaries=len(p), voiced_frames=len(f),
                uv_frames=len(uv), unmatched_valid=sum(r["unmatched"] for r in items),
                duration_mae_s=_mean(abs(d-ref_d)), duration_corr=_corr(d, ref_d),
                pause_f1=_f1(p > 0, ref_p > 0), pause_mae_s=_mean(abs(p-ref_p)),
                pause_rate_pred=_mean(p > 0), pause_rate_ref=_mean(ref_p > 0),
                vuv_f1=_f1(uv, ref_uv), f0_corr=_corr(f, ref_f),
                f0_rmse_st=float(np.sqrt(np.mean((f-ref_f)**2))) if len(f) else None,
                pred_f0_std_st=ps, target_f0_std_st=ts, f0_std_ratio=ps/ts if ts else None,
                pred_f0_p10_p50_p90=pred, target_f0_p10_p50_p90=target,
                pred_f0_median_bias_st=pred[1]-target[1] if pred else None)


@torch.no_grad()
def evaluate(model, loader, device, *, seed, distributed=False, train_styles=()):
    """No timing oracle at validation. Only scoring uses target coordinates."""
    rank = dist.get_rank() if distributed else 0
    gen = torch.Generator(device=device).manual_seed(seed + rank)
    rows = []
    for batch in loader:
        inp, y = _move(batch, device)
        with _autocast(device):
            pred = model.predict(inp, generator=gen, ode_steps=12)
        curves, shared = matched_contours(pred, y)
        valid = shared & y["pitch_valid"]
        a = dict(phone=inp["mask"], boundary=inp["boundary"], uv_mask=valid,
                 voiced=valid & y["voiced"], duration=pred["duration"], ref_duration=y["duration"],
                 pause=pred["pause"], ref_pause=y["pause"], pitch=curves["semitone"],
                 ref_pitch=y["semitone"], uv=curves["voicing_logit"] >= 0, ref_uv=y["voiced"],
                 unmatched=(y["pitch_valid"] & ~shared).sum(1))
        finite = torch.stack([pred[k].isfinite().all() for k in
                              ("duration", "pause", "pause_logit", "f0_hz", "pressure",
                               "semitone", "voicing_logit")])
        if not finite.all():
            raise FloatingPointError("nonfinite ODE prediction")
        a = {k: v.cpu().numpy() for k, v in a.items()}
        for i, (name, style) in enumerate(batch["metadata"]):
            row = dict(corpus=name, style=style, unmatched=int(a["unmatched"][i]))
            for k, mask in (("duration", "phone"), ("pause", "boundary"),
                            ("pitch", "voiced"), ("uv", "uv_mask")):
                for key in (k, "ref_" + k):
                    row[key] = a[key][i, a[mask][i]]
            rows.append(row)
    if distributed:
        parts = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(rows, parts, dst=0)
        if rank:
            return None
        rows = [row for part in parts for row in part]
    if not rows:
        raise ValueError("empty validation")
    groups = defaultdict(list)
    groups["all"] = rows
    for row in rows:
        groups["corpus/" + row["corpus"]].append(row)
        if row["corpus"] == "expresso":
            groups["expresso/" + row["style"]].append(row)
    if train_styles:
        groups.setdefault("corpus/expresso", [])
        for style in sorted(train_styles):
            groups.setdefault("expresso/" + style, [])
    return {key: _summary(values) for key, values in groups.items()}


def _autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _writer(output, enabled):
    if enabled:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ModuleNotFoundError as exc:
            if exc.name != "tensorboard":
                raise
            warnings.warn("TensorBoard unavailable, retaining JSON metrics in logs and checkpoints.")
        else:
            return SummaryWriter(str(output / "tensorboard_v2"))
    return None


def _data(a, device, rank, world):
    cache = TextCache(a.text_cache) if a.text_cache else None
    if a.catalog:
        catalog = read_catalog(a.catalog)
    elif a.cache:
        rows, audit = data.load_catalog(a.cache, unseen=a.unseen, allow_relaxed=a.allow_relaxed)
        catalog = dict(rows=rows, audit=audit)
    else:
        catalog = cache.catalog if cache else None
    if not catalog or not catalog.get("audit", {}).get("caches"):
        raise ValueError("supply the audited Stage 5 catalog via --text-cache, --catalog or --cache")
    audit = catalog["audit"]
    if not a.allow_relaxed and not all(c["gate_passed"] for c in audit["caches"]):
        raise ValueError("Stage 5 gate did not pass, requires explicit --allow-relaxed")
    rows = catalog["rows"]
    train, val = rows["train"], rows["val"]
    if not train or not val:
        raise ValueError("empty train or validation queries")
    if cache and cache.catalog and catalog is not cache.catalog:
        def signatures(doc):
            return {r["id"]: r["text"] for split in doc["rows"].values() for r in split}
        if signatures(catalog) != signatures(cache.catalog):
            raise ValueError("text features belong to a different catalog")
        if cache.frontends and any(
                [(r["id"], r["body"]) for r in catalog["rows"][s]] !=
                [(r["id"], r["body"]) for r in cache.catalog["rows"].get(s, [])]
                for s in ("train", "val")):
            raise ValueError("bundled frontend order or body disagrees with catalog")
    if cache and (missing := next((r["id"] for items in (train, val) for r in items
                                  if r["id"] not in cache.features), None)):
        raise ValueError(f"missing text features for {missing}")
    excluded = {s.strip().lower() for s in (getattr(a, "exclude_styles", "") or "").split(",") if s.strip()}
    if excluded:
        train = [r for r in train if not (data.corpus_name(r) == "expresso" and data.parse_style(r["id"]) in excluded)]
        if not train:
            raise ValueError("--exclude-styles removed all training rows")
    sampler = BalancedBatches(train, a.batch_size, rank, world, a.seed, a.corpus_weights,
                              a.expresso_weight)
    def loader(items, batches=None):
        front = _Frontends(a.frontends, items) if a.frontends else None
        ds = data.Stage5ProsodyDataset(items, front, text_cache=cache)
        options = dict(batch_sampler=batches) if batches is not None else dict(batch_size=a.batch_size)
        return DataLoader(ds, collate_fn=_collate, num_workers=a.workers, **options,
                          pin_memory=device.type == "cuda", persistent_workers=a.workers > 0,
                          generator=torch.Generator().manual_seed(a.seed + rank))
    styles = Counter(data.parse_style(r["id"]) for r in train if data.corpus_name(r) == "expresso")
    counts = {"train": dict(Counter(data.corpus_name(r) for r in train)),
              "val": dict(Counter(data.corpus_name(r) for r in val))}
    provenance = dict(audit=audit, counts=counts, styles=dict(styles), masses=sampler.masses,
                      text_source=cache.source if cache else None, world=world,
                      args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
                            if k not in ("epochs", "output", "resume", "workers", "no_tensorboard",
                                         "log_every", "cache")})
    if cache:
        stat = cache_path(a.text_cache).stat()
        provenance.update(text_bytes=stat.st_size, text_mtime_ns=stat.st_mtime_ns)
    return loader(train, sampler), loader(val[rank::world]), sampler, provenance


def _metric_log(writer, metrics, step):
    print(json.dumps(dict(step=step, validation=metrics), allow_nan=False), flush=True)
    if writer:
        for group, values in metrics.items():
            for key, value in values.items():
                tag = f"val/{group}/{key}"
                if isinstance(value, list):
                    for q, v in zip((10, 50, 90), value):
                        writer.add_scalar(f"{tag}/p{q}", v, step)
                elif value is not None:
                    writer.add_scalar(tag, value, step)
        writer.flush()


def _resume(path, model, optimizer, provenance):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (ck["revision"] != REVISION or ck["model_config"] != model.config or
            ck["provenance"] != provenance or ck["epoch"] < 1 or ck["step"] < 1):
        raise ValueError("incompatible resume contract")
    model.load_state_dict(ck["state_dict"])
    optimizer.load_state_dict(ck["optimizer"])
    return ck["epoch"], ck["step"]


def _checkpoint(output, model, optimizer, provenance, epoch, step, metrics):
    path = output / f"epoch_v2_{epoch:04d}.pt"
    atomic_save(dict(revision=REVISION, utc=datetime.now(timezone.utc).isoformat(),
                     model_config=model.config, state_dict=model.state_dict(),
                     optimizer=optimizer.state_dict(), provenance=provenance,
                     epoch=epoch, step=step, metrics=metrics), path)
    return path


def train(a):
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = a.device == "cuda"
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA training requested on an unsupported device")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if HERE not in a.output.parents:
        raise ValueError("checkpoints must be under prosody_v6")
    clean = False
    writer = last = None
    try:
        train_loader, val_loader, batches, provenance = _data(a, device, rank, world)
        raw = ProsodyBrainV2(width=a.width, heads=a.heads, encoder_layers=a.encoder_layers,
                             duration_layers=a.duration_layers, contour_layers=a.contour_layers,
                             pause_pos_weight=a.pause_pos_weight, smooth_weight=a.smooth_weight).to(device)
        optimizer = torch.optim.AdamW(raw.parameters(), lr=a.lr, weight_decay=a.weight_decay,
                                      fused=cuda)
        start, step = _resume(a.resume, raw, optimizer, provenance) if a.resume else (0, 0)
        if start >= a.epochs:
            raise ValueError("--epochs is the total, must exceed the resumed epoch")
        if rank == 0:
            same_run = a.resume and a.resume.parent == a.output
            a.output.mkdir(parents=True, exist_ok=bool(same_run))
            if (a.output / f"epoch_v2_{start+1:04d}.pt").exists():
                raise FileExistsError("the next epoch has already been published")
            writer = _writer(a.output, not a.no_tensorboard)
            print(json.dumps(dict(revision=REVISION, counts=provenance["counts"],
                                  train_styles=provenance["styles"], masses=batches.masses,
                                  start_epoch=start, world=world)), flush=True)
        model = raw
        if world > 1:
            dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
            model = DistributedDataParallel(raw, device_ids=[local] if cuda else None,
                                            broadcast_buffers=False)
        for epoch in range(start, a.epochs):
            batches.epoch = epoch
            # Epoch-local generators make resume independent of prefetch and validation RNG.
            rng = torch.Generator(device=device).manual_seed(a.seed + epoch*world + rank)
            mix = mixing_probability(epoch, a.teacher_epochs, a.mix_epochs)
            model.train()
            started = time.monotonic()
            for i, batch in enumerate(train_loader, 1):
                x, y = _move(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with _autocast(device):
                    out = model(x, y, predicted_mix=mix, generator=rng, distributed=world > 1)
                loss = out["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at step {step} rank {rank}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), a.grad_norm,
                                                       error_if_nonfinite=True)
                optimizer.step()
                step += 1
                if rank == 0 and (i == 1 or i % a.log_every == 0 or i == len(batches)):
                    terms = {k: v.item() for k, v in out["terms"].items()}
                    rate = i / (time.monotonic() - started)
                    log = dict(epoch=epoch+1, step=step, predicted_mix=mix, loss=sum(terms.values()),
                               grad_norm=norm.item(), clips_s=rate * a.batch_size * world,
                               eta_epoch_s=(len(batches)-i)/rate, **terms)
                    print(json.dumps(log, allow_nan=False), flush=True)
                    if writer:
                        for name, value in log.items():
                            writer.add_scalar("train/" + name, value, step)
            raw.eval()
            metrics = evaluate(raw, val_loader, device, seed=a.seed, distributed=world > 1,
                               train_styles=provenance["styles"])
            if rank == 0:
                _metric_log(writer, metrics, step)
                last = _checkpoint(a.output, raw, optimizer, provenance, epoch+1, step, metrics)
                print(f"Published {last}", flush=True)
        if writer:
            writer.close()
            writer = None
        if world > 1:
            dist.barrier()
        clean = True
        return last
    finally:
        # torchrun terminates peers on a rank failure. Never enter collective
        # teardown when a peer may still be inside a different collective.
        if clean and world > 1:
            dist.destroy_process_group()
        if writer:
            writer.close()


def _ratios(value):
    try:
        return {k: float(v) for k, v in (field.split("=") for field in value.split(","))}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected corpus=weight,corpus=weight") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    text = p.add_mutually_exclusive_group(required=True)
    text.add_argument("--text-cache", type=Path)
    text.add_argument("--no-text", action="store_true")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--catalog", type=Path)
    source.add_argument("--cache", type=Path, nargs="+")
    p.add_argument("--frontends", type=Path)
    p.add_argument("--allow-relaxed", action="store_true")
    p.add_argument("--unseen", choices=("train_body", "require_speaker"), default="train_body")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--corpus-weights", type=_ratios)
    p.add_argument("--exclude-styles", default="", help="comma-separated Expresso styles to drop from train")
    p.add_argument("--workers", type=int, default=4)
    for key, default in dict(epochs=40, teacher_epochs=5, mix_epochs=20, batch_size=32,
                             seed=42, log_every=25, width=192, heads=4, encoder_layers=4,
                             duration_layers=4, contour_layers=6).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key, default in dict(expresso_weight=.18, pause_pos_weight=1., smooth_weight=.05,
                             lr=3e-4, weight_decay=.01, grad_norm=1.).items():
        p.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    a = p.parse_args(argv)
    if (min(a.epochs, a.batch_size, a.log_every, a.teacher_epochs, a.mix_epochs) < 1
            or a.workers < 0 or not 0 < a.lr < math.inf or not 0 < a.grad_norm < math.inf
            or not 0 <= a.weight_decay < math.inf):
        p.error("invalid optimizer, schedule or loader settings")
    for key in ("output", "resume", "catalog", "frontends", "text_cache"):
        if getattr(a, key):
            setattr(a, key, getattr(a, key).resolve())
    return train(a)


if __name__ == "__main__":
    main()
