"""Train ProsodyBrainV1 on one CUDA device or via torchrun --nproc-per-node=4.

Pass the Stage 5 directories to --cache, an unused path inside this directory
to --output, and the same lexical frontend as cache preparation. A saved
--frontends directory contains one JSON mapping (ID -> fetch_frontends value)
per shard at <cache basename>/<shard filename>.json. No existing cache is written.
"""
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
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

if __package__:
    from .daemon_prosody_adapter import BASE, JsonDaemon, SCHEMA
    from .dataset_prosody import (Stage5ProsodyDataset, collate_prosody, fetch_frontends,
                                  load_catalog, TOKEN_SIZES)
    from .model_prosody_v1 import ProsodyBrainV1, matched_contours, prosody_loss
else:
    from daemon_prosody_adapter import BASE, JsonDaemon, SCHEMA
    from dataset_prosody import (Stage5ProsodyDataset, collate_prosody, fetch_frontends,
                                 load_catalog, TOKEN_SIZES)
    from model_prosody_v1 import ProsodyBrainV1, matched_contours, prosody_loss

HERE = Path(__file__).resolve().parent
REVISION = "prosody_v6/v1"
SOURCES = ("daemon_prosody_adapter.py", "dataset_prosody.py", "model_prosody_v1.py",
           "train_prosody_v1.py")


def _local(path):
    path = Path(path).resolve()
    if HERE not in path.parents:
        raise ValueError(f"outputs must be inside {HERE}")
    return path


def save_checkpoint(path, *, model, optimizer, epoch, step, metrics, provenance, rng_states):
    """Publish atomically, without overwriting an earlier complete checkpoint."""
    dest = _local(path)
    state = dict(revision=REVISION, utc=datetime.now(timezone.utc).isoformat(),
                 model_config=model.config, state_dict=model.state_dict(),
                 optimizer=optimizer.state_dict(), epoch=epoch, step=step, metrics=metrics,
                 provenance=provenance, rng_states=rng_states)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, dest)


def _corr(pred, target):
    if len(pred) < 2 or np.ptp(pred) == 0 or np.ptp(target) == 0:
        return None
    return float(np.corrcoef(pred, target)[0, 1])


def _f1(pred, target):
    denom = int(pred.sum()+target.sum())
    return float(2*(pred & target).sum()/denom) if denom else None


def _quantiles(x):
    return np.percentile(x, [10, 50, 90]).tolist() if len(x) else None


def _mean(x):
    return float(x.mean()) if len(x) else None


def _summary(items):
    """Micro metrics over valid observations. Undefined metrics are JSON null."""
    def join(k):
        return np.concatenate([r[k] for r in items])
    dur, ref = join("duration"), join("ref_duration")
    pause, gap = join("pause"), join("ref_pause")
    pitch, f0 = join("pitch"), join("ref_pitch")
    uv, voiced = join("uv"), join("ref_uv")
    error = pitch - f0
    return dict(utterances=len(items), phones=len(ref), boundaries=len(gap),
                positive_pauses=int((gap > 0).sum()), voiced_frames=len(f0), uv_frames=len(uv),
                unmatched_valid=sum(r["unmatched"] for r in items),
                duration_mae_s=_mean(abs(dur-ref)), duration_corr=_corr(dur, ref),
                pause_f1=_f1(pause > 0, gap > 0), pause_mae_s=_mean(abs(pause-gap)),
                pause_positive_mae_s=_mean(abs(pause-gap)[gap > 0]),
                f0_rmse_hz=float(np.sqrt(np.mean(error**2))) if len(f0) else None,
                f0_rmse_st=float(np.sqrt(np.mean(join("pitch_error_st")**2))) if len(f0) else None,
                f0_corr=_corr(pitch, f0), f0_p10_p50_p90_hz=_quantiles(pitch),
                target_p10_p50_p90_hz=_quantiles(f0), vuv_f1=_f1(uv, voiced),
                labels_outside_wire=int(((f0 < 50) | (f0 > 450)).sum()),
                predicted_outside_wire=sum(r["outside"] for r in items))


def _to_device(batch, device):
    return {**batch, **{group: {k: v.to(device, non_blocking=True) for k, v in batch[group].items()}
                        for group in ("inputs", "targets")}}


@torch.no_grad()
def evaluate(model, loader, device, *, distributed=False):
    """Run text-only predictions first. Align for scoring afterward on shared support."""
    groups = defaultdict(list)
    for batch in loader:
        batch = _to_device(batch, device)
        inp = batch["inputs"]
        out = model.predict(inp)
        target = batch["targets"]
        curves, matched = matched_contours(out, target)
        uv = matched & target["pitch_valid"]
        voiced = uv & target["voiced"]
        hz = torch.exp2(curves["semitone"]/12) * inp["f_ref"][:, None]
        outside = ((out["f0_hz"] < 50) | (out["f0_hz"] > 450)) & out["clock"]["frame_mask"]
        arrays = dict(duration=out["duration"], ref_duration=target["duration"],
                      pause=out["pause"], ref_pause=target["pause"],
                      pitch=hz, ref_pitch=target["f0"], pitch_error_st=curves["semitone"]-target["semitone"],
                      uv=curves["voicing_logit"] >= 0, ref_uv=target["voiced"],
                      phone=inp["mask"], boundary=inp["boundary"], uv_mask=uv, voiced_mask=voiced,
                      unmatched=(target["pitch_valid"] & ~matched).sum(1), outside=outside.sum(1))
        if any(not x.isfinite().all() for x in (out["f0_hz"], curves["voicing_logit"], hz)):
            raise FloatingPointError("nonfinite validation output")
        a = {k: v.cpu().numpy() for k, v in arrays.items()}
        for i, m in enumerate(batch["metadata"]):
            row = dict(unmatched=int(a["unmatched"][i]), outside=int(a["outside"][i]))
            for mask, fields in (("phone", ("duration", "ref_duration")),
                                 ("boundary", ("pause", "ref_pause")),
                                 ("voiced_mask", ("pitch", "ref_pitch", "pitch_error_st")),
                                 ("uv_mask", ("uv", "ref_uv"))):
                for k in fields:
                    row[k] = a[k][i, a[mask][i]]
            for key in ("all", "corpus/"+m["dataset"], "speaker/"+m["dataset"]+"/"+str(m["speaker"]),
                        "profile/"+m["profile_source"], "text/shared" if m.get("shared_text") else "text/disjoint"):
                groups[key].append(row)
    if distributed:
        gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(groups, gathered, dst=0)
        if gathered is None:
            return None
        groups = defaultdict(list)
        for part in gathered:
            for key, items in part.items():
                groups[key].extend(items)
    if not groups:
        raise ValueError("empty validation set")
    return {key: _summary(rows) for key, rows in groups.items()}


def mixing_probability(epoch, teacher_epochs, mix_epochs):
    """Zero-based epochs. Ramp per-utterance use of the predicted clock to one."""
    if teacher_epochs < 1 or mix_epochs < 1 or epoch < 0:
        raise ValueError("invalid teacher/mixing schedule")
    return min(1., max(0., (epoch + 1 - teacher_epochs) / mix_epochs))


def epoch_batches(rows, batch_size, world, rank, seed):
    """Shuffle shard order and rows within each shard. Use each query exactly once.

    A final group smaller than world size joins the preceding group so every
    rank participates, with no DistributedSampler repetitions or dropped labels.
    """
    if not 0 <= rank < world or len(rows) < world or batch_size < 1:
        raise ValueError("insufficient training queries or invalid batch topology")
    rng = random.Random(seed)
    by_shard = defaultdict(list)
    for i, row in enumerate(rows):
        by_shard[row["root"], row["shard"]].append(i)
    shards = list(by_shard.values())
    rng.shuffle(shards)
    order = []
    for shard in shards:
        rng.shuffle(shard)
        order.extend(shard)
    size = world * batch_size
    groups = [order[i:i+size] for i in range(0, len(order), size)]
    if len(groups[-1]) < world:
        groups[-2].extend(groups.pop())
    return [g[rank::world] for g in groups]


def _prepare(args):
    records, audit = load_catalog(args.cache, unseen=args.unseen, allow_relaxed=args.allow_relaxed)
    by_shard = defaultdict(list)
    for rows in records.values():
        for r in rows:
            key = Path(r["root"]).name, r["shard"]
            if Path(r["shard"]).name != r["shard"]:
                raise ValueError("expected a Stage 5 shard basename")
            by_shard[key].append(r)
    if len({p.name for p in args.cache}) != len(args.cache):
        raise ValueError("cache basenames must be unique")
    if args.daemon:
        cmd = [str(args.daemon), "render", "daemon", "--jobs", str(args.jobs), "--fs", "48000",
               "--no-cavity"]
        for flag in ("conformer", "semantic"):
            if getattr(args, flag):
                cmd.extend(["--"+flag, str(getattr(args, flag))])
        client = JsonDaemon(cmd)
    else:
        client = nullcontext()
    with client as daemon:
        for (cache, name), rows in by_shard.items():
            if daemon is not None:
                values = fetch_frontends(daemon, rows)
            else:
                path = args.frontends / cache / (name+".json")
                values = json.loads(path.read_text())
            # Bind exact lexical records to the run. Future epochs never rerun G2P.
            dest = _local(args.output / "lexical" / cache / (name+".json"))
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("x") as f:
                json.dump({r["id"]: values[r["id"]] for r in rows}, f, allow_nan=False)
    document = dict(rows=records, audit=audit)
    with (args.output / "catalog.json").open("x") as f:
        json.dump(document, f, allow_nan=False)
    print(json.dumps(dict(eligibility=audit["caches"], shared_val_texts=audit["shared_val_texts"])),
          flush=True)
    return document


class _Frontends:
    def __init__(self, directory, rows):
        self.directory = directory
        self.paths = {r["id"]: (Path(r["root"]).name, r["shard"]) for r in rows}
        self.key = self.data = None

    def __getitem__(self, uid):
        key = self.paths[uid]
        if key != self.key:
            self.data = json.loads((self.directory / key[0] / (key[1]+".json")).read_text())
            self.key = key
        return self.data[uid]


def _loader(rows, args, *, batches=None):
    front = _Frontends(args.output / "lexical", rows)
    dataset = Stage5ProsodyDataset(rows, front)
    opts = dict(batch_sampler=batches) if batches is not None else dict(batch_size=args.batch_size)
    return DataLoader(dataset, collate_fn=collate_prosody, num_workers=args.workers,
                      pin_memory=True, **opts)


def _rng_state():
    # Tensor and primitive containers keep checkpoints weights_only compatible.
    return dict(python=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def _provenance(args, catalog, model, world):
    return dict(revision=REVISION, created_utc=datetime.now(timezone.utc).isoformat(),
                config={k: ([str(p) for p in v] if isinstance(v, list) else
                            str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                sources={f: (HERE/f).read_text() for f in SOURCES},
                model_config=model.config, tokens=TOKEN_SIZES, precision="float32",
                optimizer="AdamW", python=sys.version, torch=str(torch.__version__),
                numpy=np.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                world_size=world, frontend=str(args.output/"lexical"),
                data=catalog, anchors=BASE, sidecar=SCHEMA, pitch_owner="absolute track + retained P2",
                measurement="100 Hz, 40 ms centers, observed support, phone-relative predicted clock")


def _check_finite(value, world, name):
    failed = (~torch.isfinite(value)).any().int()
    if world > 1:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise FloatingPointError(f"nonfinite {name} on at least one rank")


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for training. CPU tests use the module APIs.")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.set_num_threads(1)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    writer = None
    clean = False
    try:
        if rank == 0:
            if not args.no_tensorboard:
                try:
                    from torch.utils.tensorboard import SummaryWriter
                except ModuleNotFoundError as exc:
                    if exc.name != "tensorboard":
                        raise
                    warnings.warn("TensorBoard unavailable; continuing without TensorBoard logs.", RuntimeWarning)
                else:
                    args.output.mkdir(parents=True, exist_ok=False)
                    writer = SummaryWriter(str(args.output/"tensorboard"))
            if not args.output.exists():
                args.output.mkdir(parents=True, exist_ok=False)
            catalog = _prepare(args)
        if world > 1:
            dist.barrier()
        if rank:
            catalog = json.loads((args.output/"catalog.json").read_text())
        train_rows, val_rows = (catalog["rows"][s] for s in ("train", "val"))
        raw = ProsodyBrainV1().to(device)
        model = DistributedDataParallel(raw, device_ids=[local]) if world > 1 else raw
        optimizer = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if rank == 0:
            provenance = _provenance(args, catalog, raw, world)
        # Exclusive, contiguous partitions. No tail duplication in held-out reports.
        ordered = sorted(val_rows, key=lambda r: (r["root"], r["shard"], r["local"]))
        val = _loader(ordered[len(ordered)*rank//world:len(ordered)*(rank+1)//world], args)
        step = 0
        for epoch in range(args.epochs):
            model.train()
            mix = mixing_probability(epoch, args.teacher_epochs, args.mix_epochs)
            batches = epoch_batches(train_rows, args.batch_size, world, rank, args.seed + epoch)
            loader = _loader(train_rows, args, batches=batches)
            started, done = time.monotonic(), 0
            totals = defaultdict(Counter)
            for batch in loader:
                batch = _to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                out = model(batch["inputs"], teacher=batch["targets"]["timing"], predicted_mix=mix)
                loss, stats = prosody_loss(out, batch, distributed=world > 1)
                _check_finite(loss, world, "loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), args.grad_norm)
                _check_finite(norm, world, "gradient norm")
                optimizer.step()
                step += 1
                for row in batch["metadata"]:
                    label = "mms" if row["mms_aligned"] else "dp_fallback"
                    counts = totals[row["dataset"]]
                    counts[label] += 1
                    counts[label+"_samples"] += row["samples"]
                if rank == 0:
                    done += int(stats["utterances"]["duration"])
                    elapsed = time.monotonic()-started
                    speed = done/elapsed
                    log = dict(step=step, epoch=epoch, mix=mix, clips_s=speed,
                               eta_epoch_s=(len(train_rows)-done)/speed, grad_norm=norm.item(),
                               loss=sum(v.item() for v in stats["terms"].values()))
                    for group, values in stats.items():
                        log.update({f"{group}/{k}": v.item() for k, v in values.items()})
                    if writer:
                        for k, value in log.items():
                            writer.add_scalar("train/"+k, value, step)
                    print(json.dumps(log, allow_nan=False), flush=True)
            metrics = evaluate(raw, val, device, distributed=world > 1)
            state = dict(rng=_rng_state(), coverage={k: dict(v) for k, v in totals.items()})
            gathered = [None] * world if rank == 0 else None
            if world > 1:
                dist.gather_object(state, gathered, dst=0)
            else:
                gathered = [state]
            if rank == 0:
                metrics["train_alignment_by_rank"] = [s["coverage"] for s in gathered]
                if writer:
                    for k, v in metrics["all"].items():
                        if isinstance(v, (float, int)):
                            writer.add_scalar("val/"+k, v, step)
                    writer.flush()
                save_checkpoint(args.output / f"epoch_{epoch+1:04d}.pt", model=raw, optimizer=optimizer,
                                epoch=epoch+1, step=step, metrics=metrics, provenance=provenance,
                                rng_states=[s["rng"] for s in gathered])
                print(json.dumps(dict(step=step, val=metrics), allow_nan=False), flush=True)
            if world > 1:
                dist.barrier()
        clean = True
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if writer:
            writer.close()
        if world > 1 and clean:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=_local, required=True)
    parser.add_argument("--frontend-revision", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--daemon", type=Path)
    group.add_argument("--frontends", type=Path)
    parser.add_argument("--conformer", type=Path)
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--unseen", choices=("train_body", "require_speaker"), required=True)
    parser.add_argument("--allow-relaxed", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-tensorboard", action="store_true")
    for option in ("epochs", "teacher-epochs", "mix-epochs", "batch-size", "seed"):
        parser.add_argument("--"+option, type=int, required=True)
    for option in ("lr", "weight-decay", "grad-norm"):
        parser.add_argument("--"+option, type=float, required=True)
    args = parser.parse_args()
    if (min(args.jobs, args.epochs, args.teacher_epochs, args.mix_epochs, args.batch_size) < 1
            or args.workers < 0 or min(args.lr, args.grad_norm) <= 0 or args.weight_decay < 0
            or not all(map(math.isfinite, [args.lr, args.grad_norm, args.weight_decay]))):
        parser.error("invalid training schedule, optimizer or loader settings")
    train(args)


if __name__ == "__main__":
    main()
