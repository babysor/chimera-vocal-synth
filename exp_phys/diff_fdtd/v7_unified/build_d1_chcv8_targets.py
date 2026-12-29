#!/usr/bin/env python3
"""Build 0.00 ms frame-locked CHCV0008 teacher targets (Arm D1) on CPU.

Strictly isolated under exp_phys/diff_fdtd/v7_unified/.
Uses ChimeraDaemon with disable_cavity=False and NO profile/v2/two_mass overrides
so crates/chimera-cli/src/render.rs enables CHCV0008 cavity synthesis
(matching exp_phys/runs/B_ref_chcv0008/metrics.json: config={}).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "exp_phys.diff_fdtd.v7_unified"

from exp_phys.diff_fdtd import train_diff_brain_v5 as t
from exp_phys.diff_fdtd.build_base_phys_sidecar_v5 import CONFIG
from exp_phys.diff_fdtd.v7_unified import loss_v7 as loss
from exp_phys.eval_harness import (
    DEFAULT_BIN,
    DEFAULT_CONFORMER,
    DEFAULT_SEMANTIC,
    ChimeraDaemon,
)

EXPECTED_SR = 48000


def _parse_cache_dirs(raw_list: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in raw_list:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(Path(part))
    if not out:
        raise ValueError("at least one --cache-dirs path is required")
    return out


def _ordinary_train_rows(root: Path, meta: dict[str, Any], cap: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Mirror v7_unified.train_v7._ordinary_ids for train split only, returning lengths."""
    side = root / t.SIDECAR
    path = side / "ordinary_lengths_v1.json"
    if path.is_file():
        lengths = {k: int(v) for k, v in json.loads(path.read_text()).items()}
    else:
        lengths = {}
        shards = {r["shard"] for r in meta["index"]["train"]}
        for name in sorted(shards):
            sc = torch.load(side / name, map_location="cpu", weights_only=True, mmap=True)
            lengths.update((uid, int(n)) for uid, n in zip(sc["ids"], sc["ordinary_samples"], strict=True))

    rows_out: list[dict[str, Any]] = []
    for i in meta["queries"]["train"]:
        row = meta["index"]["train"][i]
        uid = row["id"]
        if uid not in lengths:
            continue
        n = int(lengths[uid])
        pl = int(row["ordinary_frames"])
        expected = (n + 479) // 480
        if (cap and pl > cap) or not (pl == expected or (n % 480 == 0 and pl == expected + 1)):
            continue
        try:
            loss.v4.sanitize_transcript(row["text"])
        except (ValueError, TypeError):
            continue
        rows_out.append({
            "cache": root.name,
            "id": uid,
            "text": row["text"],
            "body": row["body"],
            "speaker": row.get("speaker", ""),
            "shard": row.get("shard", ""),
            "ordinary_samples": n,
            "ordinary_frames": pl,
        })
    return rows_out, lengths


def _select_balanced(
    by_cache: dict[str, list[dict[str, Any]]],
    max_clips: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select ~50% male / ~50% female clips, round-robin balanced across caches."""
    rng = random.Random(seed)
    cache_names = list(by_cache.keys())
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {"male": {}, "female": {}}
    for sex in ("male", "female"):
        for cname in cache_names:
            items = [r for r in by_cache[cname] if r["body"] == sex]
            rng.shuffle(items)
            pools[sex][cname] = items

    def _draw_sex(sex: str, quota: int) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        idx = {cname: 0 for cname in cache_names}
        while len(picked) < quota:
            progressed = False
            for cname in cache_names:
                i = idx[cname]
                arr = pools[sex][cname]
                if i < len(arr):
                    picked.append(arr[i])
                    idx[cname] = i + 1
                    progressed = True
                    if len(picked) >= quota:
                        break
            if not progressed:
                break
        return picked

    half = max_clips // 2
    rem = max_clips - 2 * half
    male = _draw_sex("male", half + rem)
    female = _draw_sex("female", half)

    # Top up if one sex fell short.
    short = max_clips - (len(male) + len(female))
    if short > 0:
        used = {(r["cache"], r["id"]) for r in male + female}
        for sex in ("male", "female"):
            for cname in cache_names:
                for r in pools[sex][cname]:
                    if short <= 0:
                        break
                    if (r["cache"], r["id"]) not in used:
                        (male if sex == "male" else female).append(r)
                        used.add((r["cache"], r["id"]))
                        short -= 1
                if short <= 0:
                    break

    selected = male + female
    rng.shuffle(selected)
    return selected


def _safe_stem(uid: str) -> str:
    return uid.replace("/", "_").replace("\\", "_")


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def _valid_existing(path: Path, expected_samples: int) -> bool:
    if not path.is_file() or path.stat().st_size < 64:
        return False
    try:
        info = sf.info(str(path))
        return info.samplerate == EXPECTED_SR and info.frames == expected_samples
    except Exception:
        return False


def _atomic_write_pcm16(dest: Path, audio: np.ndarray, sr: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".wav", dir=str(dest.parent))
    os.close(fd)
    try:
        sf.write(tmp_name, pcm, sr, subtype="PCM_16")
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _run_smoke(
    daemon: ChimeraDaemon,
    selected: list[dict[str, Any]],
    out_dir: Path,
) -> int:
    smoke_root = out_dir / "_smoke"
    on_dir = smoke_root / "chcv8_on"
    off_dir = smoke_root / "chcv8_off"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    on_dir.mkdir(parents=True, exist_ok=True)
    off_dir.mkdir(parents=True, exist_ok=True)

    # Use unique daemon plan IDs to avoid collisions across caches.
    items = [
        {"id": f"{r['cache']}__{_safe_stem(r['id'])}", "text": r["text"], "body": r["body"], "_row": r}
        for r in selected[:10]
    ]
    t_on = daemon.render_batch(items, on_dir, disable_cavity=False, no_cavity_spans=False)
    t_off = daemon.render_batch(items, off_dir, disable_cavity=True, no_cavity_spans=False)

    exact_len = 0
    active_clips = 0
    details = []
    for it in items:
        r = it["_row"]
        exp_n = r["ordinary_samples"]
        p_on = on_dir / f"{it['id']}.wav"
        p_off = off_dir / f"{it['id']}.wav"
        y_on, sr_on = _read_wav_mono(p_on)
        y_off, sr_off = _read_wav_mono(p_off)
        len_ok = (sr_on == EXPECTED_SR and sr_off == EXPECTED_SR and len(y_on) == exp_n and len(y_off) == exp_n)
        if len_ok:
            exact_len += 1
        n_cmp = min(len(y_on), len(y_off))
        diff = y_on[:n_cmp] - y_off[:n_cmp]
        max_diff = float(np.max(np.abs(diff))) if n_cmp else 0.0
        rms_on = float(np.sqrt(np.mean(y_on * y_on))) if len(y_on) else 0.0
        rms_off = float(np.sqrt(np.mean(y_off * y_off))) if len(y_off) else 0.0
        diff_rms = float(np.sqrt(np.mean(diff * diff))) if n_cmp else 0.0
        finite_ok = bool(np.all(np.isfinite(y_on)) and np.all(np.isfinite(y_off)))
        if max_diff > 0.05 and finite_ok:
            active_clips += 1
        details.append({
            "cache": r["cache"],
            "id": r["id"],
            "body": r["body"],
            "expected_samples": exp_n,
            "len_on": len(y_on),
            "len_off": len(y_off),
            "len_diff": len(y_on) - exp_n,
            "finite": finite_ok,
            "rms_on": round(rms_on, 6),
            "rms_off": round(rms_off, 6),
            "diff_rms": round(diff_rms, 6),
            "max_diff": round(max_diff, 6),
        })

    chcv8_active = active_clips == len(items) and len(items) > 0
    report = {
        "mode": "smoke",
        "n_clips": len(items),
        "t_on_s": round(t_on, 3),
        "t_off_s": round(t_off, 3),
        "exact_len_matches": exact_len,
        "max_len_diff_samples": max((abs(d["len_diff"]) for d in details), default=-1),
        "active_clips_gt_0p05": active_clips,
        "chcv8_active": chcv8_active,
        "clips": details,
    }
    print(json.dumps(report, indent=2), flush=True)
    return 0 if (chcv8_active and exact_len == len(items)) else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 0.00 ms frame-locked CHCV0008 D1 targets on CPU.")
    ap.add_argument("--cache-dirs", nargs="+", required=False, default=None, help="One or more cache dirs (space or comma separated).")
    ap.add_argument("--selection-file", type=Path, default=None, help="Load pre-filtered selection JSON (skips reading --cache-dirs).")
    ap.add_argument("--export-selection", type=Path, default=None, help="Write filtered selection JSON and exit without running ChimeraDaemon.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for PCM_16 WAVs and manifest.json.")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to chimera binary.")
    ap.add_argument("--conformer", type=Path, default=DEFAULT_CONFORMER, help="Path to prosody-en.chcf.gz.")
    ap.add_argument("--semantic", type=Path, default=DEFAULT_SEMANTIC, help="Path to sem-en.chsm.gz.")
    ap.add_argument("--paired-eval-panel", type=Path, default=None, help="Optional paired_modern_32.json to block.")
    ap.add_argument("--max-clips", type=int, default=5000, help="Total balanced M/F clips to render.")
    ap.add_argument("--max-ordinary-frames", type=int, default=750, help="Max 100 Hz ordinary frames.")
    ap.add_argument("--batch-size", type=int, default=200, help="Clips per daemon render_batch.")
    ap.add_argument("--jobs", type=int, default=32, help="chimera daemon --jobs worker count.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    ap.add_argument("--slice", type=str, default=None, help="Optional START:END slice of selected rows for parallel workers.")
    ap.add_argument("--smoke-only", action="store_true", help="Render 10 clips with cavity on/off and assert parity.")
    args = ap.parse_args()

    t0 = time.monotonic()
    if bool(args.selection_file) == bool(args.cache_dirs):
        ap.error("specify exactly one of --selection-file or --cache-dirs")
    if args.export_selection and args.selection_file:
        ap.error("--export-selection cannot be combined with --selection-file")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paired_panel = args.paired_eval_panel
    cache_dirs: list[Path] = []
    sel_cfg: dict[str, Any] = {}
    if args.selection_file is not None:
        sel_obj = json.loads(args.selection_file.read_text())
        selected = sel_obj["rows"]
        sel_cfg = sel_obj.get("config", {})
        sel_counts = Counter((r["cache"], r["body"]) for r in selected)
        print(f"[d1] loaded selection={len(selected)} from {args.selection_file} breakdown={dict(sorted(sel_counts.items()))}", flush=True)
    else:
        cache_dirs = _parse_cache_dirs(args.cache_dirs)
        panels = t.blocked_texts(CONFIG.parents[1])
        if paired_panel is None:
            cand = Path(__file__).resolve().parents[1] / "paired_modern_32.json"
            if cand.is_file():
                paired_panel = cand
        if paired_panel and paired_panel.is_file():
            prows = json.loads(paired_panel.read_text())[t.PAIRED_KEY]
            panels.update(t.text_key(r["text"]) for r in prows)
            print(f"[d1] blocked paired panel: {paired_panel} ({len(prows)} rows)", flush=True)

        by_cache: dict[str, list[dict[str, Any]]] = {}
        for root in cache_dirs:
            if not root.is_dir():
                raise FileNotFoundError(f"cache dir missing: {root}")
            meta = t._metadata(
                root,
                panels,
                allow_relaxed=True,
                exclude_datasets=("expresso",),
                rank=0,
                male_f0_min=75.0,
                male_f0_max=155.0,
                female_f0_min=135.0,
                female_f0_max=280.0,
            )
            rows, _ = _ordinary_train_rows(root, meta, args.max_ordinary_frames)
            sex_counts = Counter(r["body"] for r in rows)
            print(f"[d1] {root.name}: eligible={len(rows)} (M={sex_counts['male']}, F={sex_counts['female']})", flush=True)
            by_cache[root.name] = rows

        target_n = 10 if args.smoke_only else args.max_clips
        selected = _select_balanced(by_cache, target_n, args.seed)
        sel_counts = Counter((r["cache"], r["body"]) for r in selected)
        print(f"[d1] selected={len(selected)} breakdown={dict(sorted(sel_counts.items()))}", flush=True)

        if args.export_selection is not None:
            args.export_selection.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": "d1_selection_v1",
                "config": {
                    "cache_dirs": [str(p) for p in cache_dirs],
                    "paired_eval_panel": str(paired_panel) if paired_panel else None,
                    "exclude_datasets": ["expresso"],
                    "f0_bounds": {"male": [75.0, 155.0], "female": [135.0, 280.0]},
                    "max_clips": target_n,
                    "max_ordinary_frames": args.max_ordinary_frames,
                    "seed": args.seed,
                },
                "breakdown": {f"{k[0]}:{k[1]}": v for k, v in sorted(sel_counts.items())},
                "rows": selected,
            }
            fd, tmp_s = tempfile.mkstemp(prefix=".sel_", suffix=".json", dir=str(args.export_selection.parent))
            os.close(fd)
            Path(tmp_s).write_text(json.dumps(payload))
            os.replace(tmp_s, args.export_selection)
            print(f"[d1] EXPORTED selection={len(selected)} to {args.export_selection} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            return 0

    slice_tag = "all"
    if args.slice is not None:
        parts = args.slice.split(":")
        if len(parts) != 2:
            ap.error("--slice must have format START:END")
        s_lo = int(parts[0]) if parts[0] != "" else None
        s_hi = int(parts[1]) if parts[1] != "" else None
        selected = selected[s_lo:s_hi]
        slice_tag = args.slice.replace(":", "_")
        print(f"[d1] slice={args.slice} count={len(selected)}", flush=True)

    daemon = ChimeraDaemon(
        bin_path=args.bin,
        conformer=args.conformer,
        semantic=args.semantic,
        jobs=args.jobs,
        no_cavity=False,
    )
    try:
        if args.smoke_only:
            return _run_smoke(daemon, selected, args.out_dir)

        wav_root = args.out_dir / "wavs"
        wav_root.mkdir(parents=True, exist_ok=True)
        tmp_base = args.out_dir / f"_tmp_batch_{slice_tag}_{os.getpid()}"
        if tmp_base.exists():
            shutil.rmtree(tmp_base)

        todo: list[dict[str, Any]] = []
        manifest_rows: list[dict[str, Any]] = []
        skipped_existing = 0
        for r in selected:
            stem = _safe_stem(r["id"])
            rel = Path("wavs") / r["cache"] / f"{stem}.wav"
            dest = args.out_dir / rel
            if _valid_existing(dest, r["ordinary_samples"]):
                skipped_existing += 1
                manifest_rows.append({
                    "cache": r["cache"],
                    "id": r["id"],
                    "body": r["body"],
                    "speaker": r["speaker"],
                    "shard": r["shard"],
                    "wav_rel": str(rel),
                    "ordinary_samples": r["ordinary_samples"],
                    "ordinary_frames": r["ordinary_frames"],
                    "text": r["text"],
                })
            else:
                todo.append({**r, "_stem": stem, "_rel": str(rel), "_dest": dest})

        print(f"[d1] skipped_existing={skipped_existing} to_render={len(todo)}", flush=True)
        rendered = 0
        failed = 0
        failures: list[dict[str, Any]] = []
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            bdir = tmp_base / f"b_{start}"
            bdir.mkdir(parents=True, exist_ok=True)
            items = [
                {"id": f"{r['cache']}__{r['_stem']}", "text": r["text"], "body": r["body"]}
                for r in batch
            ]
            bt0 = time.monotonic()
            daemon.render_batch(items, bdir, disable_cavity=False, no_cavity_spans=False)
            bt_s = time.monotonic() - bt0
            b_ok = 0
            for r, it in zip(batch, items, strict=True):
                src = bdir / f"{it['id']}.wav"
                try:
                    y, sr = _read_wav_mono(src)
                    exp_n = r["ordinary_samples"]
                    if sr != EXPECTED_SR:
                        raise ValueError(f"sr={sr} != {EXPECTED_SR}")
                    if len(y) != exp_n:
                        raise ValueError(f"len={len(y)} != ordinary_samples={exp_n}")
                    if not np.all(np.isfinite(y)):
                        raise ValueError("non-finite samples")
                    rms = float(np.sqrt(np.mean(y * y)))
                    peak = float(np.max(np.abs(y)))
                    if rms <= 1e-4:
                        raise ValueError(f"low rms={rms:.3e}")
                    _atomic_write_pcm16(r["_dest"], y, sr)
                    manifest_rows.append({
                        "cache": r["cache"],
                        "id": r["id"],
                        "body": r["body"],
                        "speaker": r["speaker"],
                        "shard": r["shard"],
                        "wav_rel": r["_rel"],
                        "ordinary_samples": exp_n,
                        "ordinary_frames": r["ordinary_frames"],
                        "rms": round(rms, 6),
                        "peak": round(peak, 6),
                        "text": r["text"],
                    })
                    rendered += 1
                    b_ok += 1
                except Exception as exc:
                    failed += 1
                    failures.append({"cache": r["cache"], "id": r["id"], "error": str(exc)})
            shutil.rmtree(bdir, ignore_errors=True)
            elapsed = time.monotonic() - t0
            done = start + len(batch)
            rate = rendered / max(elapsed, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(
                f"[d1] batch {done}/{len(todo)} ok={b_ok}/{len(batch)} batch_s={bt_s:.1f} "
                f"total_ok={rendered} skipped={skipped_existing} failed={failed} "
                f"rate={rate:.2f} clips/s eta={eta/60:.1f}m",
                flush=True,
            )

        shutil.rmtree(tmp_base, ignore_errors=True)
        counts = Counter((r["cache"], r["body"]) for r in manifest_rows)
        manifest = {
            "schema": "d1_chcv0008_targets_v1",
            "config": {
                "disable_cavity": False,
                "no_cavity_spans": False,
                "overrides": {},
                "bin": str(args.bin),
                "conformer": str(args.conformer),
                "semantic": str(args.semantic),
                "cache_dirs": [str(p) for p in cache_dirs] if cache_dirs else sel_cfg.get("cache_dirs", []),
                "selection_file": str(args.selection_file) if args.selection_file else None,
                "paired_eval_panel": (str(paired_panel) if paired_panel else sel_cfg.get("paired_eval_panel")),
                "exclude_datasets": ["expresso"],
                "f0_bounds": {"male": [75.0, 155.0], "female": [135.0, 280.0]},
                "max_clips": args.max_clips,
                "max_ordinary_frames": args.max_ordinary_frames,
                "seed": args.seed,
                "slice": args.slice,
                "subtype": "PCM_16",
                "sample_rate": EXPECTED_SR,
            },
            "stats": {
                "total_valid": len(manifest_rows),
                "rendered_now": rendered,
                "skipped_existing": skipped_existing,
                "failed": failed,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "breakdown": {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
            },
            "failures": failures[:50],
            "rows": manifest_rows,
        }
        mpath = args.out_dir / (f"manifest_{slice_tag}.json" if args.slice is not None else "manifest.json")
        fd, tmp_m = tempfile.mkstemp(prefix=".manifest_", suffix=".json", dir=str(args.out_dir))
        os.close(fd)
        Path(tmp_m).write_text(json.dumps(manifest))
        os.replace(tmp_m, mpath)
        print(f"[d1] DONE valid={len(manifest_rows)} failed={failed} manifest={mpath}", flush=True)
        return 0 if failed == 0 and len(manifest_rows) > 0 else 1
    finally:
        daemon.close()


if __name__ == "__main__":
    raise SystemExit(main())
