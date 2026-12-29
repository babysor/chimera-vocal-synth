"""CPU dev16 rendering with CHCF0002 and the resolved Rust phone_teacher clock."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

if __package__:
    from . import render_prosody_rust_ab as rust
    from . import dataset_prosody_v2 as data
    from .model_prosody_v2_cfm import ProsodyBrainV2
    from .text_encoder_v2 import HERE, FrozenTextEncoder, lexical_words
else:
    import render_prosody_rust_ab as rust
    import dataset_prosody_v2 as data
    from model_prosody_v2_cfm import ProsodyBrainV2
    from text_encoder_v2 import HERE, FrozenTextEncoder, lexical_words

wire = rust.wire
_rust_parent_timing = rust._rust_parent_timing


def _load_motor(path):
    # The same trusted P2 checkpoint format as the verified Rust A/B renderer.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected P2MotorNetV3")
    net = rust.p2.P2MotorNetV3(feat_dim=int(ck.get("feat_dim", rust.p2.FEAT_DIM)),
                               motor_dim=int(ck.get("motor_dim", rust.p2.MOTOR_DIM)),
                               ch=int(ck.get("ch", 128)), sigma=float(ck.get("sigma", 4.5)))
    net.load_state_dict(ck["state_dict"])
    alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
    if not all(math.isfinite(v) for v in alphas.values()):
        raise ValueError("nonfinite motor gains")
    return net.cpu().eval(), alphas


@torch.no_grad()
def plan_one(daemon, model, row, frontend, inputs, cfg, *, seed=42, temp=1.,
             guidance_scale=1., ode_steps=12, f0_only=False, dur_floor_ratio=0.,
             anchor_override=None):
    """One batch-of-one. Probe the post-CHCF clock, then register the dense contour."""
    uid, body = wire._stem(row["id"]), row["body"]
    if not 0 <= dur_floor_ratio < math.inf or (f0_only and dur_floor_ratio):
        raise ValueError("duration floor requires duration prediction and a nonnegative ratio")
    # The daemon derives speaker sex from this base, even with a dense track.
    wire_base = wire.BASE[body]
    anchor = float(anchor_override) if anchor_override is not None else wire_base
    if not math.isfinite(anchor) or anchor <= 0:
        raise ValueError("acoustic anchor must be finite and positive")
    params = dict(generator=torch.Generator(device="cpu").manual_seed(seed), temp=temp,
                  guidance_scale=guidance_scale, ode_steps=ode_steps)
    flat = frontend["flat"]
    if inputs["mask"].shape != (1, len(flat)) or not inputs["mask"].all():
        raise ValueError("expected one unpadded frontend")
    if bool(inputs["profile"][0, 0]) != (body == "female"):
        raise ValueError("speaker profile and wire body disagree")

    def register(phrases, durs, track, tag):
        item = rust._make_keep_chcf_item(uid, row["text"], body, phrases, durs, track,
                                         rust.LEAD, rust.TAIL)
        pid = rust._register_keep_chcf(daemon, item, tag)
        return dict(plan_id=pid, stem=uid, f0_hz=wire_base,
                    profile=cfg["profile_" + body], v2=cfg["v2_" + body])

    def plan_features(job):
        feat, = wire.call(daemon, dict(cmd="plan_features", jobs=[job],
                                       disable_cavity=True, float=True))["items"]
        if "is_female" in feat and bool(feat["is_female"]) != (body == "female"):
            raise ValueError(f"{uid}: Rust changed speaker sex")
        return feat

    def probe(phrases, durs, tag):
        job = register(phrases, durs, [[0., wire_base]], tag)
        info, = wire.call(daemon, dict(cmd="cached_plan_info", plan_ids=[job["plan_id"]]))["items"]
        feat = plan_features(job)
        end = float(feat["end"])
        segs = rust._scale_segs(info["segments"], float(info["end"]), end)
        return segs, end

    stock, _ = rust._build_filtered_phrases(frontend["phrases"], [0.]*len(flat), "f0dur_only", 0.)
    if f0_only:
        phrases, durs = stock, None
    else:
        timing = model.predict_timing(inputs, **params)
        durs = timing["duration"][0].tolist()
        phrases = wire.schedule_phrases(frontend["phrases"], timing["pause"][0].tolist())
        if dur_floor_ratio:
            native, _ = probe(stock, None, "v2-stock")
            floors = rust._rust_parent_durs_s(native, flat)
            durs = [max(d, dur_floor_ratio*f) for d, f in zip(durs, floors, strict=True)]
        if not all(math.isfinite(d) and d > .005 for d in durs):
            raise ValueError("invalid predicted duration")

    segs, end = probe(phrases, durs, "v2-probe")
    teacher = _rust_parent_timing(segs, flat, end, rust.TAIL)
    output = model.predict_on_timing(inputs, teacher, anchor_hz=anchor, **params)
    hz = output["f0_hz"][0, output["clock"]["frame_mask"][0]]
    track = wire.pitch_track(hz.tolist())
    job = register(phrases, durs, track, "v2-final")
    feat = plan_features(job)
    delta = float(feat["end"]) - end
    if not math.isfinite(delta) or abs(delta) > .001:
        raise RuntimeError(f"{uid}: final plan drifted from probe by {delta} seconds")
    feat["features"] = np.asarray(feat["features"], dtype=np.float32)
    if (feat["features"].shape != (feat["n_frames"], rust.p2.FEAT_DIM)
            or feat["n_frames"] < 1 or not np.isfinite(feat["features"]).all()):
        raise ValueError(f"{uid}: bad plan features")
    # P2 selects its sex-specific head from the raw final feature, before normalization.
    if bool(feat["features"][0, -1] > .5) != (body == "female"):
        raise ValueError(f"{uid}: P2 body feature disagrees with wire anchor")
    diag = dict(id=uid, body=body, anchor_hz=anchor, align_kind="phone_teacher", n_phones=len(flat),
                n_pauses=sum(ph["pause"] > 0 for ph in phrases), f0_only=f0_only, seed=seed,
                n_knots=len(track), pass2_clock_delta_ms=1000*delta, end_s=end,
                f0_p10_p50_p90_hz=rust._quantiles([v for _, v in track]))
    return job, feat, diag


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prosody-ckpt", "motor-ckpt", "bin", "out-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--panel", type=Path, default=HERE.parent / "panel.json")
    p.add_argument("--config", type=Path, default=HERE.parent / "configs/route_a_v6_p3.json")
    p.add_argument("--style", choices=data.STYLE_VOCAB, default="studio_read")
    p.add_argument("--guidance-scale", type=float, default=1.)
    p.add_argument("--temp", type=float, default=1.)
    p.add_argument("--ode-steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--f0-only", action="store_true")
    p.add_argument("--dur-floor-ratio", type=float, default=0.)
    p.add_argument("--anchor-hz-male", "--male-anchor-hz", dest="male_anchor_hz", type=float)
    p.add_argument("--anchor-hz-female", "--female-anchor-hz", dest="female_anchor_hz", type=float)
    p.add_argument("--hf-home", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    rows = json.loads(a.panel.read_text())["dev16"]
    if (cfg.get("disable_cavity") is not True or len(rows) != 16 or
            any(r.get("split", "dev16") != "dev16" for r in rows)
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("expected no-cavity Route A configuration and a dev16 panel")
    out = a.out_dir.resolve()
    if HERE not in out.parents:
        raise ValueError("render output must be under prosody_v6")
    ck = torch.load(a.prosody_ckpt, map_location="cpu", weights_only=True, mmap=True)
    profiles = ck["provenance"]["audit"]["body_profiles"]
    model = ProsodyBrainV2(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    net, gains = _load_motor(a.motor_ckpt)
    encoder = None if ck["provenance"]["args"]["no_text"] else FrozenTextEncoder(
        "cpu", hf_home=a.hf_home, local_files_only=True)
    features, jobs, diagnostics = {}, [], []
    wav_dir = out / "wavs"
    out.mkdir(parents=True, exist_ok=False)
    wav_dir.mkdir()
    with closing(rust.ChimeraDaemon(bin_path=a.bin.resolve(), jobs=a.jobs, no_cavity=True)) as daemon:
        frontends = data.base.fetch_frontends(daemon, rows)
        matrices = ([None] * len(rows) if encoder is None else encoder.encode_batch(
            [r["text"] for r in rows], [lexical_words(frontends[r["id"]]) for r in rows]))
        for i, row in enumerate(rows):
            uid, body = row["id"], row["body"]
            front = frontends[uid]
            inputs = data.collate_inputs([data.lexical_inputs(
                row["text"], body, front, *profiles[body], style=a.style, word_features=matrices[i])])
            anchor_override = a.female_anchor_hz if body == "female" else a.male_anchor_hz
            job, features[uid], diag = plan_one(
                daemon, model, row, front, inputs, cfg, seed=a.seed+i, temp=a.temp,
                guidance_scale=a.guidance_scale, ode_steps=a.ode_steps,
                f0_only=a.f0_only, dur_floor_ratio=a.dur_floor_ratio,
                anchor_override=anchor_override)
            jobs.append(job)
            diagnostics.append(diag)

        tracks = rust.p2.predict_motor_tracks(net, features, device="cpu", alpha=1., **gains)
        limit = np.asarray(wire.MOTOR_LIMIT)
        for job in jobs:
            uid = job["stem"]
            track = np.asarray(tracks[uid], dtype=np.float64)
            if track.shape != (features[uid]["n_frames"], 12) or not np.isfinite(track).all():
                raise ValueError(f"{uid}: invalid P2 motor track")
            job["motor_track_100hz"] = [[round(v, 4) for v in r]
                                        for r in np.clip(track, -limit, limit).tolist()]
        reply = wire.call(daemon, dict(cmd="render", jobs=jobs, out_dir=str(wav_dir),
                                       disable_cavity=True, float=True))
        if reply.get("n") != len(jobs):
            raise RuntimeError("incomplete render")
    for item in diagnostics:
        audio, rate = sf.read(wav_dir / (item["id"] + ".wav"))
        if rate != wire.FS or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"{item['id']}: invalid WAV")
        item.update(wav_duration=len(audio)/rate, n_over_1=int((abs(audio) > 1).sum()))
    summary = dict(style=a.style, guidance_scale=a.guidance_scale, temp=a.temp,
                   ode_steps=a.ode_steps, dur_floor_ratio=a.dur_floor_ratio,
                   clips=len(rows), n_over_1=sum(d["n_over_1"] for d in diagnostics))
    (out / "prosody_v2_diag.json").write_text(json.dumps(
        dict(summary=summary, clips=diagnostics), indent=2, allow_nan=False))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
