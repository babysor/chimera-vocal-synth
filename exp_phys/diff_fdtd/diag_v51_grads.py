#!/usr/bin/env python3
"""Measure weighted, pre-clip gradients at initialization on two real Stage 5 batches."""
from __future__ import annotations

import argparse
import math

import torch

import train_diff_brain_v5 as train


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    train._add_batch_args(parser)
    parser.add_argument("--unfrozen", action="store_true", help="enable and report speaker gradients")
    # Use the first batch in each domain of the normal 3:1 schedule.
    parser.set_defaults(ordinary_batch_size=4, ordinary_frac=.25, steps=4)
    args = parser.parse_args(argv)
    train._validate_batch_args(parser, args)
    return args


def _report(domain, name, gradients, reference):
    # A zero gradient (e.g. the backbone behind zero-initialized heads) has no direction.
    stats = torch.stack([torch.stack((g.norm(), ref.norm(), g.dot(ref)))
                         for g, ref in zip(gradients.values(), reference.values())]).tolist()
    if not all(math.isfinite(v) for row in stats for v in row):
        raise FloatingPointError(f"nonfinite gradient for {domain}/{name}")
    stats.append((math.hypot(*(a for a, _, _ in stats)), math.hypot(*(b for _, b, _ in stats)),
                  sum(dot for _, _, dot in stats)))
    fields = []
    for group, (norm, ssl_norm, dot) in zip((*gradients, "total"), stats):
        cosine = f"{dot / (norm * ssl_norm):+.5f}" if norm and ssl_norm else "n/a"
        fields.append(f"{group}={norm:.6g} cos(ssl,{name})={cosine}")
    print(f"{domain:8} {name:9} " + "  ".join(fields), flush=True)


def measure(args, planner, batch, output, teachers, ssl_grad=None):
    """Reuse the trainer's weighted teacher VJP and one solver graph per batch."""
    _, dy, terms = train.objective(args, batch, output, *teachers)
    groups = dict(backbone=planner.brain.backbone, slow_head=planner.brain.slow_head,
                  fast_head=planner.brain.fast_head)
    if args.unfrozen:
        groups["encoder"] = planner.encoder
    params = [p for module in groups.values() for p in module.parameters()]
    widths = [sum(p.numel() for p in module.parameters()) for module in groups.values()]
    if "pcm" in batch:
        domain = "aligned"
        voiced = tuple(k for k in ("voiced_period", "voiced_tilt") if getattr(args, k + "_weight"))
        names = ("ssl", "mel", "mrstft", "hf_cons", "pitch", "level", *voiced, "phys", "smooth")
    else:
        domain = "ordinary"
        names = ("ctc", "silence", "period", "phys", "smooth")
    for name in names:
        if name in ("ssl", "ctc"):
            # Teacher scalars are detached for logging. dy already includes the weight.
            target, seed = output[0], dy
        else:
            target, seed = terms[name] * getattr(args, name + "_weight"), None
        grads = torch.autograd.grad(target, params, grad_outputs=seed, retain_graph=name != names[-1])
        flat = torch.cat([g.reshape(-1) for g in grads])
        by_group = dict(zip(groups, flat.split(widths)))
        if name == "ssl":
            ssl_grad = by_group
        _report(domain, name, by_group, ssl_grad)
        del grads, flat, by_group
    return ssl_grad


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Stage 5 gradient diagnostics require CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.cufft_plan_cache.max_size = 16
    clips, metas, queries = train._training_data(args, rank=0, world=1)
    batches = iter(train.Batches(metas, [q["train"] for q in queries], args, rank=0, world=1))
    planner = train.Planner(metas[0], clips.cfg, z_bound=args.encoder_z_bound, brain_schema=args.brain_schema).to(device)
    planner.set_encoder_frozen(not args.unfrozen)
    teachers = train._teachers(device, args)
    print(f"cmn_mel={args.cmn_mel} cmn_mrstft={args.cmn_mrstft} "
          f"ssl_band_weights={args.ssl_band_weights} ssl_cmn={args.ssl_cmn} "
          f"hf_cons={args.hf_cons_weight} detach_f0={args.detach_f0_waveform} "
          f"frozen={not args.unfrozen}", flush=True)
    print("Weighted gradient L2 by group. All cosines use the aligned SSL gradient.", flush=True)
    ssl_grad = None
    for ordinary in (False, True):
        requests = next(group for group in batches if group[0][2] == ordinary)
        batch = train.to_device(train.collate([clips[r] for r in requests]), device, args.seed)
        interval = (args.ordinary_ckpt_every or args.ckpt_every) if ordinary else args.ckpt_every
        tract = train.w.DiffMultiOrganTractV4(frame_hz=train.HZ, ckpt_every=interval)
        output = train.render(planner, planner, tract, batch,
                              retarget_f0=not ordinary or not args.fixed_body_native_f0,
                              retarget_f0_clamp=args.retarget_f0_clamp,
                              detach_f0_waveform=args.detach_f0_waveform)
        ssl_grad = measure(args, planner, batch, output, teachers, ssl_grad)
        del output, batch


if __name__ == "__main__":
    main()
