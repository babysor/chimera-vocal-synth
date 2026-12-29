#!/usr/bin/env python3
"""Render dev16 with ProsodyBrainV1 + frozen Rust RouteA_v6_p4_P2v3 on CPU.

Supports:
  --mode raw         : original direct wire (all predicted micro-pauses split phrases, unaligned clock)
  --mode fixed_p120  : filter predicted pauses < --min-pause-s (default 0.12s) + 2-pass cached_plan_info clock align
  --mode f0dur_only  : keep original phrase/pause structure + predicted seg_durs + 2-pass cached_plan_info clock align

  --mode keep_chcf_f0dur   : OMIT override (keeps CHCF0002!) + filtered pauses >= --min-pause-s + seg_durs + clock-aligned f0_track
  --mode keep_chcf_plus_breath : same as keep_chcf_f0dur + post_override breathMulSpans (AFTER CHCF0002!)
  --mode keep_chcf_f0only  : keep stock Rust phrases & durations + OMIT override + ONLY clock-aligned f0_track

Never modifies crates/, v6_free/, or running GPU jobs.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, REPO / "exp_phys" / "diff_fdtd", REPO / "exp_phys"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp_phys.prosody_v6 import daemon_prosody_adapter as wire
from exp_phys.prosody_v6.dataset_prosody import collate_inputs, fetch_frontends, lexical_inputs
from exp_phys.prosody_v6.model_prosody_v1 import ProsodyBrainV1, prediction_payload
import build_base_phys_sidecar_v3 as p2
from eval_harness import ChimeraDaemon

LEAD, TAIL = 0.05, 0.30
HOP = wire.HOP
FS = wire.FS
# Rust native body pitch anchors (measured dev16 rust_ref pyin medians: M~86-91, F~185-187 Hz).
RUST_ANCHOR_HZ = {"male": 88.0, "female": 185.0}


def _quantiles(vals):
    if not len(vals):
        return [None, None, None]
    return [float(x) for x in np.percentile(vals, [10, 50, 90])]


def _is_silence_seg(seg: dict) -> bool:
    kind = str(seg.get("kind", "")).lower()
    ipa = str(seg.get("ipa", ""))
    return kind in ("silence", "pause", "sil") or ipa in ("", "_")


def _speech_spans_from_rust_segs(segs: list[dict]) -> list[tuple[float, float]]:
    """Merge contiguous non-silence planned segments into [t0, t1] speech spans."""
    spans: list[tuple[float, float]] = []
    for s in segs:
        if _is_silence_seg(s):
            continue
        t0, t1 = float(s["t0"]), float(s["t1"])
        if t1 <= t0:
            continue
        if spans and t0 <= spans[-1][1] + 0.005:
            spans[-1] = (spans[-1][0], max(spans[-1][1], t1))
        else:
            spans.append((t0, t1))
    return spans


def _pred_speech_knots(pred, index: int, pauses_used: list[float], durs: list[float], t0: float):
    """Return predicted (t_start, t_end) per phone AND contiguous speech spans on predicted clock."""
    t_cur = t0
    phone_bounds = []
    spans = []
    for d, gap in zip(durs, pauses_used):
        ps, pe = t_cur, t_cur + d
        phone_bounds.append((ps, pe))
        if spans and ps <= spans[-1][1] + 1e-6:
            spans[-1] = (spans[-1][0], pe)
        else:
            spans.append((ps, pe))
        t_cur = pe + gap
    return phone_bounds, spans, t_cur


def _align_to_resolved_clock(
    pred, index: int, *, durs: list[float], pauses_used: list[float],
    rust_segs: list[dict], resolved_end: float, t0: float, tail: float, base_f0: float,
):
    """Build exact 10 ms f0_track and breathMulSpans mapped onto Rust's resolved timeline."""
    clock = pred["clock"]
    valid = clock["frame_mask"][index]
    f0_pred = pred["f0_hz"][index, valid].detach().cpu().numpy().astype(np.float64)
    pres_pred = pred["pressure"][index, valid].detach().cpu().numpy().astype(np.float64)
    t_pred_grid = np.arange(len(f0_pred), dtype=np.float64) * 0.01

    phone_bounds, pred_spans, pred_end = _pred_speech_knots(pred, index, pauses_used, durs, t0)
    rust_speech = [s for s in rust_segs if not _is_silence_seg(s) and float(s["t1"]) > float(s["t0"])]
    rust_spans = _speech_spans_from_rust_segs(rust_segs)

    # Prefer exact segment-by-segment knots when counts match; otherwise map speech spans piecewise-linearly.
    rx_pts: list[float] = [0.0]
    px_pts: list[float] = [0.0]
    if len(rust_speech) == len(phone_bounds) and len(rust_speech) > 0:
        for rs, (ps, pe) in zip(rust_speech, phone_bounds):
            rt0, rt1 = float(rs["t0"]), float(rs["t1"])
            if rt0 > rx_pts[-1] + 1e-6:
                rx_pts.append(rt0)
                px_pts.append(max(px_pts[-1], ps))
            if rt1 > rx_pts[-1] + 1e-6:
                rx_pts.append(rt1)
                px_pts.append(max(px_pts[-1], pe))
        align_kind = "phone"
    elif len(rust_spans) == len(pred_spans) and len(rust_spans) > 0:
        for (rt0, rt1), (pt0, pt1) in zip(rust_spans, pred_spans):
            if rt0 > rx_pts[-1] + 1e-6:
                rx_pts.append(rt0)
                px_pts.append(max(px_pts[-1], pt0))
            if rt1 > rx_pts[-1] + 1e-6:
                rx_pts.append(rt1)
                px_pts.append(max(px_pts[-1], pt1))
        align_kind = "span"
    else:
        r0 = rust_spans[0][0] if rust_spans else t0
        r1 = rust_spans[-1][1] if rust_spans else max(t0 + 0.01, resolved_end)
        p0 = pred_spans[0][0] if pred_spans else t0
        p1 = pred_spans[-1][1] if pred_spans else max(t0 + 0.01, pred_end)
        if r0 > rx_pts[-1] + 1e-6:
            rx_pts.append(r0)
            px_pts.append(max(px_pts[-1], p0))
        if r1 > rx_pts[-1] + 1e-6:
            rx_pts.append(r1)
            px_pts.append(max(px_pts[-1], p1))
        align_kind = "global"

    end_rust = max(rx_pts[-1] + 0.01, resolved_end + tail)
    rx_pts.append(end_rust)
    px_pts.append(max(px_pts[-1], t_pred_grid[-1] if len(t_pred_grid) else pred_end + tail))

    n_knots = max(1, int(math.ceil((resolved_end + tail) / 0.01)))
    t_rust = np.arange(n_knots, dtype=np.float64) * 0.01
    t_mapped = np.interp(t_rust, rx_pts, px_pts)

    if len(f0_pred):
        f0_aligned = np.interp(t_mapped, t_pred_grid, f0_pred)
        pres_aligned = np.interp(t_mapped, t_pred_grid, pres_pred)
    else:
        f0_aligned = np.full(n_knots, base_f0, dtype=np.float64)
        pres_aligned = np.ones(n_knots, dtype=np.float64)

    track = wire.pitch_track(f0_aligned.tolist())

    # Emit breathMulSpans ONLY for full 10 ms frames strictly inside resolved Rust speech spans.
    spans_out = []
    for k in range(n_knots):
        b, e = k * 0.01, (k + 1) * 0.01
        in_speech = any(st <= b + 1e-9 and e <= en + 1e-9 for st, en in rust_spans)
        if in_speech and math.isfinite(pres_aligned[k]) and pres_aligned[k] > 0:
            m = min(1.52, max(0.50, float(pres_aligned[k])))
            spans_out.append([round(b, 4), round(e, 4), m])

    return track, spans_out, align_kind, pred_end


def _build_filtered_phrases(orig_phrases, pauses_pred: list[float], mode: str, min_pause_s: float):
    """Return (split_phrases, pauses_used_per_phone)."""
    count = sum(len(p["segments"]) for p in orig_phrases)
    assert len(pauses_pred) == count
    if mode == "f0dur_only":
        # Keep original phrase/pause boundaries untouched (no mid-clause splitting!).
        phrases_copy = copy.deepcopy(orig_phrases)
        pauses_used = [0.0] * count
        k = 0
        for idx_p, ph in enumerate(phrases_copy):
            k += len(ph["segments"])
            if idx_p == len(phrases_copy) - 1:
                ph["pause"] = 0.0
                pauses_used[k - 1] = 0.0
            else:
                pauses_used[k - 1] = float(ph.get("pause", 0.0))
        return phrases_copy, pauses_used

    if mode == "raw":
        pauses_used = [float(p) for p in pauses_pred]
        return wire.schedule_phrases(orig_phrases, pauses_used), pauses_used

    if mode == "fixed_p120":
        # Keep predicted pauses >= min_pause_s AND original punctuation pauses.
        pauses_used = []
        k = 0
        for ph in orig_phrases:
            n = len(ph["segments"])
            for j in range(n):
                is_end = (j == n - 1)
                gp = float(pauses_pred[k])
                orig_gap = float(ph.get("pause", 0.0)) if is_end else 0.0
                if k == count - 1:
                    val = 0.0
                elif is_end and orig_gap > 0:
                    val = max(orig_gap, gp if gp >= min_pause_s else 0.0)
                else:
                    val = gp if gp >= min_pause_s else 0.0
                pauses_used.append(val)
                k += 1
        return wire.schedule_phrases(orig_phrases, pauses_used), pauses_used

    raise ValueError(f"unknown mode {mode}")


def _register_keep_chcf(daemon, item: dict, tag: str) -> str:
    """Register a plan WITHOUT 'override' so Rust keeps CHCF0002 active."""
    wire_str = json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    pid = f"{item['id']}-{tag}-" + hashlib.blake2b(wire_str.encode(), digest_size=12).hexdigest()
    reg = copy.deepcopy(item)
    reg["id"] = pid
    reply = wire.call(daemon, {"cmd": "plan", "plans": [reg]})
    if reply.get("n") != 1:
        raise RuntimeError(f"plan failed: {reply}")
    return pid


def _scale_segs(segs: list[dict], old_end: float, new_end: float) -> list[dict]:
    if old_end <= 0 or new_end <= 0 or abs(new_end - old_end) <= 1e-3:
        return segs
    r = new_end / old_end
    return [dict(s, t0=float(s["t0"]) * r, t1=float(s["t1"]) * r) for s in segs]


def _make_keep_chcf_item(uid, text, sex, phrases, durs, f0_track, t0, tail):
    """Build cmd='plan' item with NO 'override' key (keeps CHCF0002!)."""
    item = dict(
        id=uid, text=text, body=sex, english_speech=True,
        phrases=phrases, rate=1.0, t0=t0, tail=tail,
        f0_hz=wire.BASE[sex], f0_track=wire._track(f0_track),
    )
    if durs is not None:
        item["seg_durs"] = [float(d) for d in durs]
    return item


def _rust_parent_timing(rust_segs: list[dict], flat: list[dict], resolved_end_s: float, tail_s: float) -> torch.Tensor:
    """Build exact 48 kHz [lead, d0, g0, ..., d_{L-1}, 0, tail] intervals using isDiph grouping."""
    active = [s for s in rust_segs if not _is_silence_seg(s) and float(s["t1"]) > float(s["t0"])]
    expected = sum(1 + int(f["isDiph"]) for f in flat)
    if len(active) != expected:
        raise ValueError(
            f"isDiph expansion mismatch: active_rust_segs={len(active)} != expected_expanded={expected} "
            f"(unexpanded={len(flat)})"
        )
    total_samples = max(1, int(round((resolved_end_s + tail_s) * FS)))
    starts: list[int] = []
    stops: list[int] = []
    k = 0
    for f in flat:
        n_child = 1 + int(f["isDiph"])
        group = active[k:k + n_child]
        k += n_child
        st = int(round(float(group[0]["t0"]) * FS))
        en = int(round(float(group[-1]["t1"]) * FS))
        if stops and st < stops[-1]:
            st = stops[-1]
        if en <= st:
            en = st + 1
        starts.append(st)
        stops.append(en)
    if stops[-1] > total_samples:
        total_samples = stops[-1]
    intervals = [starts[0]]
    for i in range(len(starts)):
        dur_i = stops[i] - starts[i]
        gap_i = (starts[i + 1] - stops[i]) if i + 1 < len(starts) else 0
        intervals.extend([dur_i, gap_i])
    intervals.append(max(0, total_samples - stops[-1]))
    timing = torch.tensor([intervals], dtype=torch.long)
    if (timing < 0).any() or (timing[:, 1:-1:2] <= 0).any():
        raise ValueError("invalid constructed rust_timing intervals")
    return timing


def _rust_parent_durs_s(rust_segs: list[dict], flat: list[dict]) -> list[float]:
    """Extract each parent phone's resolved duration in seconds using exact isDiph grouping."""
    active = [s for s in rust_segs if not _is_silence_seg(s) and float(s["t1"]) > float(s["t0"])]
    expected = sum(1 + int(f["isDiph"]) for f in flat)
    if len(active) != expected:
        raise ValueError(
            f"isDiph expansion mismatch: active_rust_segs={len(active)} != expected_expanded={expected} "
            f"(unexpanded={len(flat)})"
        )
    out: list[float] = []
    k = 0
    for f in flat:
        n_child = 1 + int(f["isDiph"])
        group = active[k:k + n_child]
        k += n_child
        out.append(max(0.006, float(group[-1]["t1"]) - float(group[0]["t0"])))
    return out


def _predict_phone_aligned_f0(prosody, single_input: dict, rust_timing: torch.Tensor,
                              sex: str, f0_scale: float = 1.0, anchor_hz: float | None = None):
    """Run ProsodyBrainV1 on exact Rust phone timing and re-anchor semitone contour to anchor_hz."""
    out = prosody(single_input, teacher=rust_timing)
    valid = out["clock"]["frame_mask"][0]
    st = out["semitone"][0, valid].detach().cpu().numpy().astype(np.float64)
    if anchor_hz is None:
        anchor_hz = RUST_ANCHOR_HZ[sex]
    f0_hz = anchor_hz * np.exp2((st * f0_scale) / 12.0)
    track = wire.pitch_track(f0_hz.tolist())
    return track, f0_hz, float(anchor_hz)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prosody-ckpt", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--motor-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("raw", "fixed_p120", "f0dur_only",
                                           "keep_chcf_f0dur", "keep_chcf_plus_breath", "keep_chcf_f0only",
                                           "reanchored_f0only", "reanchored_f0dur", "reanchored_f0dur_x135",
                                           "base_f0only", "base_f0dur", "base_f0dur_floor"),
                        default="raw")
    parser.add_argument("--min-pause-s", type=float, default=0.12)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    panel_raw = json.loads(args.panel.read_text())
    items = panel_raw["dev16"] if isinstance(panel_raw, dict) else panel_raw
    cfg = json.loads(args.config.read_text())

    ck = torch.load(args.prosody_ckpt, map_location="cpu", weights_only=True, mmap=True)
    profiles = ck["provenance"]["data"]["audit"]["body_profiles"]
    prosody = ProsodyBrainV1(**ck["model_config"])
    prosody.load_state_dict(ck["state_dict"])
    prosody.eval()

    # Load P2 motor network strictly on CPU (avoids p2._motor hardcoding cuda:0).
    ck_m = torch.load(args.motor_ckpt, map_location="cpu", weights_only=False)
    if ck_m["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected a p2_v3_phys_lp motor checkpoint")
    net = p2.P2MotorNetV3(
        feat_dim=int(ck_m.get("feat_dim", p2.FEAT_DIM)),
        motor_dim=int(ck_m.get("motor_dim", p2.MOTOR_DIM)),
        ch=int(ck_m.get("ch", 128)),
        sigma=float(ck_m.get("sigma", 4.5)),
    )
    net.load_state_dict(ck_m["state_dict"])
    net = net.eval().cpu()
    alphas = dict(alpha_m=float(ck_m["best_alpha_m"]), alpha_f=float(ck_m["best_alpha_f"]))
    if not all(map(math.isfinite, alphas.values())):
        raise ValueError("non-finite P2 alpha")

    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    plans = {}
    features = {}
    diag_clips = []
    with closing(daemon):
        fronts = fetch_frontends(daemon, items)
        inputs = collate_inputs([
            lexical_inputs(r["text"], r["body"], fronts[r["id"]], *profiles[r["body"]])
            for r in items
        ])
        pred = prosody.predict(inputs, t0=LEAD, tail=TAIL)
        adapter = wire.ProsodyAdapter(daemon, daemon)
        model_rev = f"{ck['revision']}:{ck['step']}:{args.mode}"
        fe_rev = str(args.bin.resolve())
        job_specs = {}

        for i, row in enumerate(items):
            uid, sex = row["id"], row["body"]
            orig_phrases = fronts[uid]["phrases"]
            count = sum(len(p["segments"]) for p in orig_phrases)
            durs = pred["duration"][i, :count].tolist()
            pauses_pred = pred["pause"][i, :count].tolist()
            post_override = None

            if args.mode.startswith("keep_chcf_") or args.mode.startswith("reanchored_") or args.mode.startswith("base_"):
                is_base = args.mode.startswith("base_")
                is_reanchored = args.mode.startswith("reanchored_") or is_base
                f0_scale = 1.35 if args.mode.endswith("_x135") else 1.0
                target_anchor = wire.BASE[sex] if is_base else RUST_ANCHOR_HZ[sex]
                if args.mode in ("keep_chcf_f0only", "reanchored_f0only", "base_f0only"):
                    split_phrases, pauses_used = _build_filtered_phrases(orig_phrases, pauses_pred, "f0dur_only", args.min_pause_s)
                    use_durs = None
                elif args.mode == "base_f0dur_floor":
                    stock_phrases, _ = _build_filtered_phrases(orig_phrases, pauses_pred, "f0dur_only", args.min_pause_s)
                    stock_item = _make_keep_chcf_item(uid, row["text"], sex, stock_phrases, None,
                                                      [[0.0, wire.BASE[sex]]], LEAD, TAIL)
                    stock_pid = _register_keep_chcf(daemon, stock_item, f"{args.mode}-stock")
                    s_info = wire.call(daemon, {"cmd": "cached_plan_info", "plan_ids": [stock_pid]})["items"][0]
                    s_pf, = wire.call(daemon, dict(
                        cmd="plan_features",
                        jobs=[dict(plan_id=stock_pid, stem=uid, f0_hz=wire.BASE[sex],
                                   profile=cfg["profile_" + sex], v2=cfg["v2_" + sex])],
                        disable_cavity=True, float=True,
                    ))["items"]
                    s_segs = _scale_segs(s_info["segments"], float(s_info["end"]), float(s_pf["end"]))
                    stock_durs = _rust_parent_durs_s(s_segs, fronts[uid]["flat"])
                    split_phrases, pauses_used = _build_filtered_phrases(orig_phrases, pauses_pred, "fixed_p120", args.min_pause_s)
                    use_durs = [max(dp, 0.80 * ds) for dp, ds in zip(durs, stock_durs)]
                else:
                    split_phrases, pauses_used = _build_filtered_phrases(orig_phrases, pauses_pred, "fixed_p120", args.min_pause_s)
                    use_durs = durs
                # Pass 1: register WITHOUT override -> probe BOTH cached_plan_info and post-replan plan_features!
                probe_item = _make_keep_chcf_item(uid, row["text"], sex, split_phrases, use_durs,
                                                  [[0.0, wire.BASE[sex]]], LEAD, TAIL)
                probe_pid = _register_keep_chcf(daemon, probe_item, f"{args.mode}-p1")
                info = wire.call(daemon, {"cmd": "cached_plan_info", "plan_ids": [probe_pid]})["items"][0]
                pf_probe, = wire.call(daemon, dict(
                    cmd="plan_features",
                    jobs=[dict(plan_id=probe_pid, stem=uid, f0_hz=wire.BASE[sex],
                               profile=cfg["profile_" + sex], v2=cfg["v2_" + sex])],
                    disable_cavity=True, float=True,
                ))["items"]
                probe_end_s = float(pf_probe["end"])
                rust_segs = _scale_segs(info["segments"], float(info["end"]), probe_end_s)
                f0_anchor_hz = None
                if is_reanchored:
                    rust_timing = _rust_parent_timing(rust_segs, fronts[uid]["flat"], probe_end_s, TAIL)
                    single_in = collate_inputs([
                        lexical_inputs(row["text"], sex, fronts[uid], *profiles[sex])
                    ])
                    track, f0_arr, f0_anchor_hz = _predict_phone_aligned_f0(
                        prosody, single_in, rust_timing, sex, f0_scale=f0_scale, anchor_hz=target_anchor
                    )
                    align_kind = "phone_teacher"
                    pred_end_s = probe_end_s
                    spans_out = []
                else:
                    track, spans_out, align_kind, pred_end_s = _align_to_resolved_clock(
                        pred, i, durs=durs, pauses_used=pauses_used,
                        rust_segs=rust_segs, resolved_end=probe_end_s,
                        t0=LEAD, tail=TAIL, base_f0=wire.BASE[sex],
                    )
                if args.mode == "keep_chcf_plus_breath":
                    post_override = {"breathMulSpans": spans_out}
                item_wire = _make_keep_chcf_item(uid, row["text"], sex, split_phrases, use_durs,
                                                 track, LEAD, TAIL)
                pid = _register_keep_chcf(daemon, item_wire, f"{args.mode}-p2")
                job_dict = dict(plan_id=pid, stem=uid, f0_hz=wire.BASE[sex],
                                profile=cfg["profile_" + sex], v2=cfg["v2_" + sex])
                if post_override is not None:
                    job_dict["post_override"] = post_override
                feat, = wire.call(daemon, dict(cmd="plan_features", jobs=[job_dict],
                                               disable_cavity=True, float=True))["items"]
                feat["features"] = np.asarray(feat["features"], dtype=np.float32)
                features[uid] = feat
                job_specs[uid] = job_dict
                n_breath_spans = len(spans_out) if post_override is not None else 0
                pauses_list = [float(p["pause"]) for p in item_wire["phrases"][:-1] if p["pause"] > 0]
                f0_vals = [float(f) for _, f in item_wire["f0_track"]]
                seg_durs_log = durs
                resolved_end_s = float(feat["end"])
                if abs(resolved_end_s - probe_end_s) > 1e-3:
                    raise RuntimeError(f"{uid}: pass2 end {resolved_end_s} != probe end {probe_end_s}")
                diag_clips.append(dict(
                    id=uid, body=sex, cat=row.get("cat"), mode=args.mode, align_kind=align_kind,
                    f0_anchor_hz=f0_anchor_hz, f0_scale=f0_scale,
                    n_phones=len(seg_durs_log), sum_seg_durs_s=float(sum(seg_durs_log)),
                    n_pauses=len(pauses_list), total_pause_s=float(sum(pauses_list)),
                    n_breath_spans=n_breath_spans, pred_end_s=pred_end_s, probe_end_s=probe_end_s,
                    resolved_end_s=resolved_end_s,
                    pass2_clock_delta_ms=(resolved_end_s - probe_end_s) * 1000.0,
                    raw_clock_delta_ms=(resolved_end_s - pred_end_s) * 1000.0,
                    pred_f0_p10_p50_p90=_quantiles(f0_vals),
                ))
                continue

            if args.mode == "raw":
                payload = prediction_payload(
                    pred, i, utterance_id=uid, text=row["text"], body=sex,
                    phrases=orig_phrases, t0=LEAD, tail=TAIL,
                )
                pauses_used = pauses_pred
                align_kind = "none_raw"
                probe_end_s = None
                pred_end_s = float(pred["clock"]["samples"][i].item() / FS - TAIL)
            else:
                split_phrases, pauses_used = _build_filtered_phrases(
                    orig_phrases, pauses_pred, args.mode, args.min_pause_s
                )
                # Pass 1: probe plan with flat F0 and empty breath spans -> query resolved segment clock.
                probe_payload = wire.build_plan_payload(
                    uid, row["text"], sex, split_phrases, durs,
                    [[0.0, wire.BASE[sex]]], t0=LEAD, tail=TAIL, breath_mul_spans=[],
                )
                probe_plan = adapter.register(
                    probe_payload, profile=cfg["profile_" + sex], v2=cfg["v2_" + sex],
                    model_revision=model_rev + ":probe", frontend_revision=fe_rev,
                )
                info = wire.call(daemon, {"cmd": "cached_plan_info", "plan_ids": [probe_plan.plan_id]})["items"][0]
                probe_end_s = float(info["end"])
                rust_segs = info["segments"]

                track, spans_out, align_kind, pred_end_s = _align_to_resolved_clock(
                    pred, i, durs=durs, pauses_used=pauses_used,
                    rust_segs=rust_segs, resolved_end=probe_end_s,
                    t0=LEAD, tail=TAIL, base_f0=wire.BASE[sex],
                )
                # Pass 2: final plan on exact resolved Rust timeline.
                payload = wire.build_plan_payload(
                    uid, row["text"], sex, split_phrases, durs,
                    track, t0=LEAD, tail=TAIL, breath_mul_spans=spans_out,
                )

            item_wire = payload["plans"][0]
            plan = adapter.register(
                payload, profile=cfg["profile_" + sex], v2=cfg["v2_" + sex],
                model_revision=model_rev, frontend_revision=fe_rev,
            )
            feat = adapter.plan_features(plan)
            feat["features"] = np.asarray(feat["features"], dtype=np.float32)
            plans[uid] = plan
            features[uid] = feat
            job_specs[uid] = plan.job()

            resolved_end_s = float(feat["end"])
            if probe_end_s is not None and abs(resolved_end_s - probe_end_s) > 1e-3:
                raise RuntimeError(f"{uid}: pass2 end {resolved_end_s} != probe end {probe_end_s}")

            pauses_list = [float(p["pause"]) for p in item_wire["phrases"][:-1] if p["pause"] > 0]
            f0_vals = [float(f) for _, f in item_wire["f0_track"]]
            seg_durs = [float(d) for d in item_wire["seg_durs"]]
            diag_clips.append(dict(
                id=uid,
                body=sex,
                cat=row.get("cat"),
                mode=args.mode,
                align_kind=align_kind,
                n_phones=len(seg_durs),
                sum_seg_durs_s=float(sum(seg_durs)),
                n_pauses=len(pauses_list),
                total_pause_s=float(sum(pauses_list)),
                n_breath_spans=len(item_wire["override"]["breathMulSpans"]),
                pred_end_s=pred_end_s,
                probe_end_s=probe_end_s,
                resolved_end_s=resolved_end_s,
                pass2_clock_delta_ms=0.0 if probe_end_s is None else (resolved_end_s - probe_end_s) * 1000.0,
                raw_clock_delta_ms=(resolved_end_s - pred_end_s) * 1000.0,
                pred_f0_p10_p50_p90=_quantiles(f0_vals),
            ))

        tracks = p2.predict_motor_tracks(net, features, device="cpu", alpha=1.0, **alphas)
        jobs = []
        limit = np.asarray(wire.MOTOR_LIMIT, dtype=np.float64)
        for row in items:
            uid = row["id"]
            track = np.asarray(tracks[uid], dtype=np.float64)
            if track.shape != (features[uid]["n_frames"], 12) or not np.isfinite(track).all():
                raise ValueError(f"{uid}: invalid motor track shape {track.shape}")
            motor = [[round(v, 4) for v in r] for r in np.clip(track, -limit, limit).tolist()]
            jobs.append(dict(job_specs[uid], motor_track_100hz=motor))

        reply = wire.call(daemon, dict(
            cmd="render",
            jobs=jobs,
            out_dir=str(wav_dir),
            disable_cavity=True,
            float=True,
        ))
        if reply.get("n") != len(jobs):
            raise RuntimeError(f"incomplete render: {reply}")

    n_over_1 = 0
    for c in diag_clips:
        wpath = wav_dir / f"{c['id']}.wav"
        audio, sr = sf.read(wpath, dtype="float64")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 48000 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"bad wav {wpath}: sr={sr} len={len(audio)}")
        over = int(np.sum(np.abs(audio) > 1.0))
        n_over_1 += over
        c.update(sr=sr, wav_dur_s=len(audio) / sr, wav_peak=float(np.abs(audio).max()),
                 wav_rms=float(np.sqrt(np.mean(audio * audio))), n_over_1=over)

    p2_deltas = [abs(c["pass2_clock_delta_ms"]) for c in diag_clips]
    raw_deltas = [c["raw_clock_delta_ms"] for c in diag_clips]
    summary = dict(
        mode=args.mode,
        min_pause_s=args.min_pause_s,
        n=len(diag_clips),
        prosody_step=int(ck["step"]),
        n_over_1=n_over_1,
        total_pauses=sum(c["n_pauses"] for c in diag_clips),
        align_kinds={k: sum(c["align_kind"] == k for c in diag_clips) for k in sorted({c["align_kind"] for c in diag_clips})},
        pass2_clock_delta_ms_max=float(max(p2_deltas)),
        raw_clock_delta_ms_med=float(np.median(raw_deltas)),
        wav_dur_mean_s=float(np.mean([c["wav_dur_s"] for c in diag_clips])),
    )
    (out_dir / "prosody_diag.json").write_text(json.dumps(dict(summary=summary, clips=diag_clips), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
