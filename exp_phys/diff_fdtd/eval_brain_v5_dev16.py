#!/usr/bin/env python3
"""Absolute-gain panel evaluation with rung2c anchors or a Stage 5 checkpoint."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if sys.path[0] != str(HERE):
    sys.path.insert(0, str(HERE))
from build_base_phys_sidecar_v5 import (BIN, CONFIG, HZ, MOTOR, PANEL, ROOT, SCHEMA, cache_meta, gate,
    pack_controls_v5, prepare_controls, profiles, read_trace_v5, step0, w)
from diff_motor_brain_v5 import BRAIN_SCHEMA_V51, SPK_DIM, Planner, propagate
from eval_harness import ChimeraDaemon, Scorer
from p2_motor_model import extract_plan_features_daemon
from physical_speaker_encoder import text_key

TRACE_DIR = ROOT / "runs/step0_parity_v4_r73b/traces"


def ensure_panel_traces(trace_dir, items, cfg, *, binary=BIN, motor=MOTOR, build_traces=True,
                        need_plans=False, plan_cfg=None):
    """Reuse one daemon for planner inputs and any missing RouteA_v6_p4_P2v3 traces."""
    ids = [it["id"] for it in items]
    if (not ids or len(set(ids)) != len(ids)
            or any(not uid or Path(uid).name != uid for uid in ids)):
        raise ValueError("panel requires unique nonempty trace stems")
    missing = [it for it in items if not (trace_dir / f"{it['id']}_trace.json").exists()] if build_traces else []
    if not missing and not need_plans:
        return {}
    daemon = ChimeraDaemon(bin_path=binary.resolve(), jobs=8, no_cavity=True)
    try:
        separate = need_plans and plan_cfg is not None and plan_cfg != cfg
        if separate and not missing:
            return extract_plan_features_daemon(daemon, items, plan_cfg)
        # Only configured features can feed P2, the source sidecar and trace.
        plans = extract_plan_features_daemon(daemon, items if need_plans and not separate else missing, cfg)
        if not missing:
            return plans
        import build_base_phys_sidecar_v3 as v3
        net, alphas = v3._motor(motor)
        tracks = v3._predict(net, {it["id"]: plans[it["id"]] for it in missing}, alphas)
        trace_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=trace_dir) as td:
            dest, jobs = Path(td), []
            for it in missing:
                uid = it["id"]
                plan, track = plans[uid], tracks[uid]
                if (plan["dt"] != .01 or plan["base_f0"] != gate.BASE_F0[it["body"]]
                        or track.shape != (plan["n_frames"], v3.MOTOR_DIM) or not np.isfinite(track).all()):
                    raise ValueError(f"invalid Route A motor plan for {uid}")
                job = v3._job(it, track, cfg)
                jobs.append(job)
                np.save(dest / f"{uid}_motor.npy", np.asarray(job["motor_track_100hz"]))
                np.savez(dest / f"{uid}_source.npz", end=plan["end"],
                         features=plan["features"][:, [3, -10, -7, -5, -4]])
            daemon._call(dict(cmd="trace_physics", out_dir=str(dest.resolve()), jobs=jobs,
                              disable_cavity=True, float=True))
            # Publish the metadata last. Hard links cannot overwrite even a partial trace.
            files = sorted(dest.iterdir(), key=lambda f: f.name.endswith("_trace.json"))
            for f in files:
                if (trace_dir / f.name).exists():
                    raise FileExistsError(trace_dir / f.name)
            for f in files:
                os.link(f, trace_dir / f.name)
        if separate:
            return extract_plan_features_daemon(daemon, items, plan_cfg)
        return plans
    finally:
        daemon.close()


def pad_mels(groups):
    clips = [mel for group in groups for mel in group]
    lengths = torch.tensor([len(mel) for mel in clips]).reshape(len(groups), -1, 1)
    mel = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
    return mel.view(*lengths.shape[:2], -1, 80), torch.arange(mel.size(1)) < lengths


def ref_mel(row, data):
    start = row["offsets"]["mel"]
    mel = data["mel"][start:start + row["mel_frames"]]
    if len(mel) != row["mel_frames"] or data["ids"][row["local"]] != row["id"]:
        raise ValueError(f"incomplete enrollment clip {row['id']}")
    return mel


def _enrollment(root, meta, items, device):
    rows = meta["index"]["val"]
    train = {r["speaker"] for r in meta["index"]["train"]}
    panel = {text_key(r["text"]) for r in items}
    speakers, refs, shards = {}, [], {}
    for sex in gate.BASE_F0:
        groups = {}
        for i, r in enumerate(rows):
            if (r["body"] == sex and r["voiced_support"] and r["speaker"] not in train
                    and text_key(r["text"]) not in panel):
                groups.setdefault(r["speaker"], []).append(i)
        spk = next((s for s in sorted(groups) if len(groups[s]) >= 3), None)
        if spk is None:
            raise ValueError(f"no {sex} validation speaker with three voiced references")
        refs.append(groups[spk][:3])
        speakers[sex] = dict(speaker=spk, ref_ids=[rows[i]["id"] for i in refs[-1]])

    def load(r):
        name = r["shard"]
        if name not in shards:
            shards[name] = torch.load(root / name, map_location="cpu", weights_only=True, mmap=True)
        return ref_mel(r, shards[name])
    mel, mask = pad_mels([[load(rows[j]) for j in group] for group in refs])
    stats = meta["reference_stats"]["val"][torch.tensor(refs)]
    return speakers, tuple(t.to(device) for t in (mel, mask, stats))


@torch.inference_mode()
def score(name, items, pcms, scorer):
    if not all(np.isfinite(y).all() and np.any(y) for y in pcms.values()):
        raise FloatingPointError(f"{name}: silent or nonfinite waveform")
    with tempfile.TemporaryDirectory(prefix="ut_stage5_") as td:
        _, data = gate._write(Path(td), name, pcms, None, step0, target=None)
        result = gate._score(name, data, items, scorer, step0)
    result.update(absolute_gain=True, control_hz=HZ, closed_loop=True)
    return result


class Dev16:
    """Prepare immutable inputs once. Every utterance retains its native terminal knot."""

    def __init__(self, args, cfg, device, meta=None, panel_key="dev16"):
        self.panel_key = panel_key
        self.items = json.loads(args.panel.read_text())[panel_key]
        # The parity gate checks dev16 cardinality. Its physical profiles depend only on cfg.
        mapping = gate._mapping(cfg, self.items) if panel_key == "dev16" else profiles(cfg)
        self.speakers, self.refs = {}, None
        self.device = device
        self.tract = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=args.ckpt_every)
        if meta is not None:
            self.speakers, self.refs = _enrollment(args.cache_dir, meta, self.items, device)
        need_plans = meta is not None or getattr(args, "ckpt", None) is not None
        plans = ensure_panel_traces(args.trace_dir, self.items, cfg, binary=args.bin,
                                    build_traces=getattr(args, "build_traces", False), need_plans=need_plans)
        self.clips = []
        for it in self.items:
            uid, sex = it["id"], it["body"]
            trace = read_trace_v5(args.trace_dir, it)
            n = len(trace[3])
            c = prepare_controls(trace, mapping[sex])
            bp = torch.from_numpy(pack_controls_v5(c))[None].to(device)
            x = None
            if need_plans:
                plan = plans[uid]
                if (plan["dt"] != .01 or plan["base_f0"] != gate.BASE_F0[sex]
                        or plan["n_frames"] != len(trace[6])):
                    raise ValueError(f"mismatched Route A plan for {uid}")
                x = torch.from_numpy(plan["features"][:, :30])[None].to(device)
            self.clips.append((uid, sex, n, bp, x, torch.cuda.Stream(device=device)))

    @torch.no_grad()
    def evaluate(self, planner, scorer, native_f0: bool = False):
        enc, brain = planner.encoder, planner.brain
        if self.refs is not None:
            voice = enc(*self.refs, is_female=torch.tensor([False, True], device=self.device))
        pending = {}
        for uid, sex, n, bp, x, stream in self.clips:
            # Grow the shared RoPE table on one stream, then fan out the tracts.
            if self.refs is None:
                body, prop, glot, level = (v[None] for v in enc.profile_anchors(sex))
                f0 = scale = None
                z = bp.new_zeros(1, SPK_DIM)
            else:
                i = int(sex == "female")
                body, prop, glot, f0, scale, level, z = (v[i:i+1] for v in voice[:7])
            u = brain(x, bp, z) if x is not None else bp.new_zeros(1, bp.size(1), brain.out_dim)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            u.record_stream(stream)
            with torch.cuda.stream(stream):
                xi = gate._make_noise_v4(uid, n * 2, self.device)
                xs, aux, _, _ = brain.physical_controls(u, bp, body, prop, glot, n, xi,
                                                         f0_target=None if native_f0 else f0, l_scale=scale)
                q = self.tract(*xs, **aux)
                pending[uid] = stream, propagate(q, prop, level)[0]
        raw = {}
        for uid, (stream, y) in pending.items():
            stream.synchronize()
            raw[uid] = y.cpu().numpy()
        name = "rung2c_v4_zipper_200" if self.clips[0][4] is None else self.panel_key
        res = score(name, self.items, raw, scorer)
        res.update(speakers=self.speakers, target=SCHEMA["target"], native_f0=bool(native_f0),
                   panel_key=self.panel_key)
        return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--step0", "--zero-u", action="store_true")
    mode.add_argument("--ckpt", type=Path)
    p.add_argument("--cache-dir", type=Path, help="defaults to the checkpoint's enrollment cache")
    p.add_argument("--absolute-gain", action="store_true", default=True, help="always enabled")
    p.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    p.add_argument("--build-traces", action="store_true", help="generate only missing P2v3 traces")
    p.add_argument("--fixed-body-native-f0", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--bin", type=Path, default=BIN)
    p.add_argument("--panel", type=Path, default=PANEL)
    p.add_argument("--panel-key", default="dev16")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--ckpt-every", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    cfg = json.loads(args.config.read_text())
    step, meta = 0, None
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
        if state["schema"] != SCHEMA or state["config"] != cfg:
            raise ValueError("incompatible Stage 5 checkpoint")
        saved = state.get("args", {})
        step = int(state.get("step", 0))
        planner = Planner(cfg=cfg, z_bound=float(saved.get("encoder_z_bound", .10)),
                          brain_schema=state.get("brain_schema", BRAIN_SCHEMA_V51))
        planner.set_encoder_frozen(step <= int(saved.get("freeze_encoder_steps", 65)))
        planner.load_state_dict(state["planner"])
        if args.fixed_body_native_f0 is None:
            args.fixed_body_native_f0 = saved.get("fixed_body_native_f0", False)
        if args.cache_dir is None and saved.get("cache_dir"):
            args.cache_dir = Path(saved["cache_dir"])
        if args.cache_dir is not None:
            meta = cache_meta(args.cache_dir)
        elif not args.fixed_body_native_f0:
            p.error("checkpoint enrollment requires --cache-dir or a saved cache_dir")
    else:
        planner = Planner(cfg=cfg)
    dev = Dev16(args, cfg, device, meta, panel_key=args.panel_key)
    scorer = Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
    result = dev.evaluate(planner.to(device).eval(), scorer, native_f0=bool(args.fixed_body_native_f0))
    result.update(step=step, zero_u=args.step0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
