"""Evaluate text-only ProsodyBrainV1 schedules through Route A and PlannerV6.

Use --panel with panel.json (dev16), panel_v2.json (dev48), a paired panel
or an explicit JSON list of items. --cache-root enables the normal dev16
enrollment. Fixed-body ordinary inference also works without a cache.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v6_free"

from . import train_v6 as train
from .brain_v6 import BOUNDS, BRAIN_SCHEMA, HZ, PlannerV6, v5, w
from .loss_v6 import ENERGY_KEYS
from exp_phys.diff_fdtd import build_base_phys_sidecar_v3 as p2
from exp_phys.diff_fdtd import eval_brain_v5_dev16 as dev
from exp_phys.prosody_v6 import daemon_prosody_adapter as wire
from exp_phys.prosody_v6.dataset_prosody import collate_inputs, fetch_frontends, lexical_inputs
from exp_phys.prosody_v6.model_prosody_v1 import ProsodyBrainV1, prediction_payload

LEAD, TAIL = .05, .30
MOTOR = v5.CONFIG.parents[1] / "runs/p2_motor_v3/best_p2_motor_v3.pt"


@torch.inference_mode()
def predict_traces(daemon, items, prosody, body_profiles, cfg, predict_motor, trace_dir,
                   *, model_revision, frontend_revision):
    """Resolve clocks on one daemon. The P2 callback sees the new 100 Hz plans."""
    trace_dir = train._inside(trace_dir)
    fronts = fetch_frontends(daemon, items)
    inputs = collate_inputs([lexical_inputs(r["text"], r["body"], fronts[r["id"]],
                                            *body_profiles[r["body"]]) for r in items])
    device = next(prosody.parameters()).device
    prediction = prosody.predict({k: v.to(device) for k, v in inputs.items()}, t0=LEAD, tail=TAIL)
    adapter = wire.ProsodyAdapter(daemon, daemon)
    plans, features = {}, {}
    for i, row in enumerate(items):
        uid, sex = row["id"], row["body"]
        payload = prediction_payload(prediction, i, utterance_id=uid, text=row["text"], body=sex,
                                     phrases=fronts[uid]["phrases"], t0=LEAD, tail=TAIL)
        plan = adapter.register(payload, profile=cfg["profile_" + sex], v2=cfg["v2_" + sex],
                                model_revision=model_revision, frontend_revision=frontend_revision)
        feature = adapter.plan_features(plan)
        feature["features"] = np.asarray(feature["features"], dtype=np.float32)
        plans[uid], features[uid] = plan, feature

    # ProsodyAdapter.trace_physics owns a prosody_v6-only output directory.
    # Use its registered jobs and wire protocol with a v6_free trace destination.
    tracks = predict_motor(features)
    jobs, motors = [], {}
    limit = np.asarray(wire.MOTOR_LIMIT)
    for uid, plan in plans.items():
        track = np.asarray(tracks[uid], dtype=np.float64)
        if track.shape != (features[uid]["n_frames"], 12) or not np.isfinite(track).all():
            raise ValueError(f"{uid}: invalid P2 motor track on the resolved plan")
        motor = [[round(v, 4) for v in row] for row in np.clip(track, -limit, limit).tolist()]
        jobs.append(dict(plan.job(), motor_track_100hz=motor))
        motors[uid] = np.asarray(motor)
    reply = wire.call(daemon, dict(cmd="trace_physics", jobs=jobs, out_dir=str(trace_dir),
                                   disable_cavity=True, float=True))
    if reply.get("n") != len(jobs):
        raise RuntimeError("incomplete prosody physics traces")
    return features, motors


def _clips(items, features, motors, trace_dir, cfg, device):
    mapping = dev.profiles(cfg)
    clips = []
    for row in items:
        uid, sex = row["id"], row["body"]
        feature = features[uid]
        x = feature["features"]
        # Keep the exact transmitted motor and v5 source columns in memory.
        trace = dev.gate._read(trace_dir, row, dev.step0)
        if trace[5] is None:
            raise ValueError(f"{uid}: a Trace v2 binary with auxiliary controls is required")
        source = dict(end=feature["end"], features=x[:, [3, -10, -7, -5, -4]])
        controls = v5.prepare_controls((*trace[:6], motors[uid], source), mapping[sex])
        bp = v5.pack_controls_v5(controls)
        wire.validate_matched(feature, trace[0], bp, tail=TAIL, schema=train.t.SCHEMA)
        clips.append((uid, sex, len(trace[3]), torch.from_numpy(bp)[None].to(device),
                      torch.from_numpy(x[:, :30])[None].to(device), torch.cuda.Stream(device=device)))
    return clips


def _items(path):
    panel = json.loads(path.read_text())
    if isinstance(panel, dict):
        key = next((k for k in ("dev16", "dev48", train.t.PAIRED_KEY, "items") if k in panel), None)
        if key is None:
            raise ValueError("expected a dev16, dev48, paired_modern_32 or explicit items panel")
        panel = panel[key]
    if not panel or len({r["id"] for r in panel}) != len(panel):
        raise ValueError("expected a nonempty panel with unique utterance IDs")
    return panel


def write_results(out_dir, items, raw, scorer):
    """Score the same absolute-gain float WAVs that remain in the output directory."""
    _, (dest, bands, _, _) = dev.gate._write(out_dir, "wavs", raw, None, dev.step0, target=None)
    mos = scorer.score_utmos_dir(dest, items)
    clips = []
    for row in items:
        uid = row["id"]
        path = dest / (uid + ".wav")
        wh = scorer.score_whisper(path, row["text"])
        flutter = dev.step0.compute_true_voiced_flutter(path)
        clips.append(dict(id=uid, body=row["body"], text=row["text"], utmosv2=float(mos[uid]),
                          wer=float(wh["wer"]), errors=int(wh["errs"]), ref_words=int(wh["n_words"]),
                          hyp=wh["hyp"],
                          true_flutter=float(flutter) if math.isfinite(flutter) else None,
                          **bands[uid]))
    fl = [r["true_flutter"] for r in clips if r["true_flutter"] is not None]
    errors = sum(r["errors"] for r in clips)
    overall = {k: float(np.mean([r[k] for r in clips])) for k in ("utmosv2", *ENERGY_KEYS)}
    overall.update(n=len(clips), wer=errors / sum(r["ref_words"] for r in clips),
                   true_flutter=float(np.mean(fl)) if fl else None,
                   n_over_1=sum(r["n_over_1"] for r in clips))
    return dict(overall=overall, clips=clips)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v6-ckpt", "prosody-ckpt", "panel", "bin", "out-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--motor-ckpt", type=Path, default=MOTOR)
    args = parser.parse_args(argv)
    args.out_dir = train._inside(args.out_dir)
    return args


def main(argv=None):
    args = parse_args(argv)
    items = _items(args.panel)
    state = torch.load(args.v6_ckpt, map_location="cpu", weights_only=True, mmap=True)
    if state["brain_schema"] != BRAIN_SCHEMA or state["bounds"] != BOUNDS:
        raise ValueError("incompatible v6 checkpoint")
    cfg = state["config"]
    ck = torch.load(args.prosody_ckpt, map_location="cpu", weights_only=True, mmap=True)
    profiles = ck["provenance"]["data"]["audit"]["body_profiles"]
    prosody = ProsodyBrainV1(**ck["model_config"])
    prosody.load_state_dict(ck["state_dict"])
    meta = dev.cache_meta(args.cache_root) if args.cache_root else None
    planner = PlannerV6(meta, cfg, stage=state["stage"])
    planner.load_state_dict(state["planner"], strict=True)

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    planner.eval().to(device)
    prosody.eval().to(device)
    speakers, refs = dev._enrollment(args.cache_root, meta, items, device) if meta else ({}, None)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(args.out_dir)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(args.out_dir / "torch_extensions"))
    net, alphas = p2._motor(args.motor_ckpt)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        daemon = dev.ChimeraDaemon(bin_path=args.bin.resolve(), no_cavity=True)
        with closing(daemon):
            features, motors = predict_traces(
                daemon, items, prosody, profiles, cfg, lambda x: p2._predict(net, x, alphas), tmp,
                model_revision=f"{ck['revision']}:{ck['step']}", frontend_revision=str(args.bin.resolve()))
        clips = _clips(items, features, motors, Path(tmp), cfg, device)
    tract = w.DiffMultiOrganTractV4(frame_hz=HZ, ckpt_every=16)
    raw = train.render_panel(clips, refs, planner, tract, device)
    scorer = dev.Scorer(need_whisper=True, device="cuda", whisper_device="cuda", num_workers=0)
    result = write_results(args.out_dir, items, raw, scorer)
    result["overall"].update(train._prop_drift(planner))
    result.update(v6_step=state["cursor"], stage=state["stage"], prosody_step=ck["step"],
                  speakers=speakers, body_profiles=profiles)
    with (args.out_dir / "metrics.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["overall"], allow_nan=False))


if __name__ == "__main__":
    main()
