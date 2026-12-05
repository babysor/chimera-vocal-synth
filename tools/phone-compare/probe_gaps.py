#!/usr/bin/env python3
"""Diagnostic probe runner for uncovered / high-error English phonemes and contexts.

Not a hill-climb judge (does not touch tools/asr/ or decide keep/revert).
Renders tools/phone-compare/probes/en_gaps.tsv with `chimera render texts --phones`,
then scores target-phone error rate and confusions on BOTH HuBERT and Meta wav2vec2,
plus Whisper medium.en word/sentence error rate.

Because HuBERT/Whisper (onnxruntime + faster-whisper) live in ~/.cache/chimera-asr/.venv
and Meta wav2vec2 (torch + transformers + CUDA) lives in system python3, this script
dispatches each backend to the right Python automatically.

Examples:
  # Full 50-sentence (100-wav) baseline:
  python3 tools/phone-compare/probe_gaps.py out/hill/gaps-baseline

  # Single group during parallel optimization against baseline:
  python3 tools/phone-compare/probe_gaps.py out/hill/try-oy --group oy \
      --against out/hill/gaps-baseline/report.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_PROBES = os.path.join(HERE, "probes", "en_gaps.tsv")
DEFAULT_BIN = os.path.join(REPO, "target", "release", "chimera")
ASR_PYTHON = os.path.expanduser("~/.cache/chimera-asr/.venv/bin/python")
SYS_PYTHON = "/usr/bin/python3"
WHISPER_CACHE = os.path.expanduser("~/.cache/chimera-asr/models")
META_MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
BODIES = ("male", "female")

sys.path.insert(0, HERE)
import compare as cmp  # noqa: E402


def norm_dx(seq):
    return ["T" if p == "DX" else p for p in seq]


def words(text):
    text = re.sub(r"[^a-z' ]+", " ", text.lower().replace("’", "'"))
    return [w.strip("'") for w in text.split() if w.strip("'")]


def word_edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for r in ref:
        prev, d[0] = d[0], d[0] + 1
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)]


def load_probes(path, groups=None):
    rows = []
    want = set(groups) if groups else None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            grp, sid, phone, text = line.split("\t", 3)
            if want is not None and grp not in want:
                continue
            rows.append({"group": grp, "id": sid, "phone": phone, "text": text})
    if not rows:
        sys.exit(f"no probes matched groups={groups} in {path}")
    return rows


def run_worker_hubert_whisper(out_dir, skip_hubert, skip_whisper, whisper_model, beam):
    manifest = json.load(open(os.path.join(out_dir, "manifest.json")))
    out = {}
    if not skip_hubert:
        hub = cmp.make_backend("hubert")
        hyps = {}
        for item in manifest:
            wav = os.path.join(out_dir, item["stem"] + ".wav")
            hyps[item["stem"]] = cmp.greedy_arpa(hub.logp(cmp.load16k(wav)), hub.blank, hub.vocab)
        out["hubert"] = hyps
    if not skip_whisper:
        import ctranslate2
        from faster_whisper import WhisperModel

        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        kwargs = {"device": device, "compute_type": compute, "download_root": WHISPER_CACHE}
        if device == "cpu":
            kwargs["cpu_threads"] = os.cpu_count()
        model = WhisperModel(whisper_model, **kwargs)
        wh = {}
        for item in manifest:
            wav = os.path.join(out_dir, item["stem"] + ".wav")
            segs, _ = model.transcribe(
                cmp.load16k(wav),
                language="en",
                beam_size=beam,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            heard = " ".join(s.text.strip() for s in segs).strip()
            ref_w, hyp_w = words(item["text"]), words(heard)
            wh[item["stem"]] = {
                "heard": heard,
                "errors": word_edits(ref_w, hyp_w),
                "words": len(ref_w),
            }
        out["whisper"] = wh
    json.dump(out, open(os.path.join(out_dir, "_asr_worker.json"), "w"))


def run_worker_meta(out_dir):
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    manifest = json.load(open(os.path.join(out_dir, "manifest.json")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(META_MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(META_MODEL_ID).to(device).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id
    hyps = {}
    with torch.no_grad():
        for item in manifest:
            wav = os.path.join(out_dir, item["stem"] + ".wav")
            a = cmp.load16k(wav)
            inp = proc(a, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            lp = cmp.log_softmax(model(inp).logits[0].cpu().numpy())
            hyps[item["stem"]] = cmp.greedy_arpa(lp, blank, vocab)
    json.dump({"meta": hyps}, open(os.path.join(out_dir, "_meta_worker.json"), "w"))


def score_phone(ref, hyp, target):
    """Return (tot, ok, conf_list) for target phone in aligned ref vs hyp."""
    tot = ok = 0
    confs = []
    for r, h, eq in cmp._align_ops(norm_dx(ref), norm_dx(hyp)):
        if r != target:
            continue
        tot += 1
        if eq:
            ok += 1
        else:
            confs.append("DEL" if h is None else h)
    return tot, ok, confs


def score_all_per(ref, hyp):
    ops = cmp._align_ops(norm_dx(ref), norm_dx(hyp))
    errs = sum(1 for _r, _h, eq in ops if not eq)
    return errs, len(ref)


def summarize(manifest, refs, hub_hyps, meta_hyps, wh_res):
    groups = defaultdict(
        lambda: {
            "phone": None,
            "utts": 0,
            "target_n": 0,
            "hub_ok": 0,
            "hub_conf": Counter(),
            "hub_by_body": defaultdict(lambda: [0, 0]),
            "hub_per_err": 0,
            "hub_per_n": 0,
            "meta_ok": 0,
            "meta_conf": Counter(),
            "meta_by_body": defaultdict(lambda: [0, 0]),
            "meta_per_err": 0,
            "meta_per_n": 0,
            "wh_err": 0,
            "wh_words": 0,
            "wh_bad_utts": 0,
        }
    )
    utts = []
    for item in manifest:
        st = item["stem"]
        grp = item["group"]
        ph = item["phone"]
        body = item["body"]
        ref = refs[st]
        g = groups[grp]
        g["phone"] = ph
        g["utts"] += 1

        row = {
            "stem": st,
            "group": grp,
            "phone": ph,
            "body": body,
            "text": item["text"],
            "ref": ref,
        }
        target_n = sum(1 for p in norm_dx(ref) if p == ph)
        g["target_n"] += target_n
        row["target_n"] = target_n

        if hub_hyps is not None:
            hyp = hub_hyps[st]
            tot, ok, confs = score_phone(ref, hyp, ph)
            pe, pn = score_all_per(ref, hyp)
            g["hub_ok"] += ok
            g["hub_conf"].update(confs)
            g["hub_by_body"][body][0] += tot - ok
            g["hub_by_body"][body][1] += tot
            g["hub_per_err"] += pe
            g["hub_per_n"] += pn
            row["hubert"] = {"hyp": hyp, "target_err": tot - ok, "target_n": tot, "confs": confs}

        if meta_hyps is not None:
            hyp = meta_hyps[st]
            tot, ok, confs = score_phone(ref, hyp, ph)
            pe, pn = score_all_per(ref, hyp)
            g["meta_ok"] += ok
            g["meta_conf"].update(confs)
            g["meta_by_body"][body][0] += tot - ok
            g["meta_by_body"][body][1] += tot
            g["meta_per_err"] += pe
            g["meta_per_n"] += pn
            row["meta"] = {"hyp": hyp, "target_err": tot - ok, "target_n": tot, "confs": confs}

        if wh_res is not None:
            w = wh_res[st]
            g["wh_err"] += w["errors"]
            g["wh_words"] += w["words"]
            if w["errors"] > 0:
                g["wh_bad_utts"] += 1
            row["whisper"] = w

        utts.append(row)

    summary = {}
    for grp, g in groups.items():
        tn = max(1, g["target_n"])
        entry = {
            "phone": g["phone"],
            "utts": g["utts"],
            "target_n": g["target_n"],
        }
        if hub_hyps is not None:
            entry["hubert_target_err"] = round(100.0 * (g["target_n"] - g["hub_ok"]) / tn, 2)
            entry["hubert_per"] = round(100.0 * g["hub_per_err"] / max(1, g["hub_per_n"]), 2)
            entry["hubert_male_err"] = round(
                100.0 * g["hub_by_body"]["male"][0] / max(1, g["hub_by_body"]["male"][1]), 2
            )
            entry["hubert_female_err"] = round(
                100.0 * g["hub_by_body"]["female"][0] / max(1, g["hub_by_body"]["female"][1]), 2
            )
            entry["hubert_conf"] = dict(g["hub_conf"].most_common(6))
        if meta_hyps is not None:
            entry["meta_target_err"] = round(100.0 * (g["target_n"] - g["meta_ok"]) / tn, 2)
            entry["meta_per"] = round(100.0 * g["meta_per_err"] / max(1, g["meta_per_n"]), 2)
            entry["meta_male_err"] = round(
                100.0 * g["meta_by_body"]["male"][0] / max(1, g["meta_by_body"]["male"][1]), 2
            )
            entry["meta_female_err"] = round(
                100.0 * g["meta_by_body"]["female"][0] / max(1, g["meta_by_body"]["female"][1]), 2
            )
            entry["meta_conf"] = dict(g["meta_conf"].most_common(6))
        if wh_res is not None:
            entry["whisper_wer"] = round(100.0 * g["wh_err"] / max(1, g["wh_words"]), 2)
            entry["whisper_err"] = g["wh_err"]
            entry["whisper_words"] = g["wh_words"]
            entry["whisper_bad_utts"] = g["wh_bad_utts"]
        summary[grp] = entry

    return summary, utts


def print_table(summary, prev_summary=None):
    hdr = (
        f"{'group':8s} {'ph':3s} {'n':>4s} | "
        f"{'HuB_err (M/F)':>19s} | {'Meta_err (M/F)':>19s} | "
        f"{'Whisp_WER (bad)':>16s} | top confusions (H / M)"
    )
    print(hdr)
    print("-" * len(hdr) + "-" * 24)
    for grp, s in summary.items():
        h_str = (
            f"{s['hubert_target_err']:5.1f}% ({s['hubert_male_err']:4.0f}/{s['hubert_female_err']:4.0f})"
            if "hubert_target_err" in s
            else "n/a"
        )
        m_str = (
            f"{s['meta_target_err']:5.1f}% ({s['meta_male_err']:4.0f}/{s['meta_female_err']:4.0f})"
            if "meta_target_err" in s
            else "n/a"
        )
        w_str = (
            f"{s['whisper_wer']:5.1f}% ({s['whisper_bad_utts']:2d}/{s['utts']:2d})"
            if "whisper_wer" in s
            else "n/a"
        )
        hc = ",".join(f"{k}:{v}" for k, v in list(s.get("hubert_conf", {}).items())[:3])
        mc = ",".join(f"{k}:{v}" for k, v in list(s.get("meta_conf", {}).items())[:3])
        line = f"{grp:8s} {s['phone']:3s} {s['target_n']:4d} | {h_str:>19s} | {m_str:>19s} | {w_str:>16s} | H[{hc}] M[{mc}]"
        if prev_summary and grp in prev_summary:
            ps = prev_summary[grp]
            deltas = []
            if "hubert_target_err" in s and "hubert_target_err" in ps:
                deltas.append(f"dH={s['hubert_target_err'] - ps['hubert_target_err']:+5.1f}")
            if "meta_target_err" in s and "meta_target_err" in ps:
                deltas.append(f"dM={s['meta_target_err'] - ps['meta_target_err']:+5.1f}")
            if "whisper_wer" in s and "whisper_wer" in ps:
                deltas.append(f"dW={s['whisper_wer'] - ps['whisper_wer']:+5.1f}")
            line += "  [" + " ".join(deltas) + "]"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="Output directory for rendered wavs, sidecars, and report.json")
    ap.add_argument("--probes", default=DEFAULT_PROBES, help="TSV probe file")
    ap.add_argument("--group", help="Comma-separated subset of groups (e.g. oy,ch)")
    ap.add_argument("--binary", default=DEFAULT_BIN, help="Path to chimera CLI binary")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8, help="Parallel render threads")
    ap.add_argument("--against", help="Earlier report.json for delta comparison")
    ap.add_argument("--whisper-model", default="medium.en")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--skip-render", action="store_true", help="Reuse existing wavs/sidecars in out")
    ap.add_argument("--skip-hubert", action="store_true")
    ap.add_argument("--skip-meta", action="store_true")
    ap.add_argument("--skip-whisper", action="store_true")
    ap.add_argument("--worker", choices=("asr", "meta"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker == "asr":
        run_worker_hubert_whisper(args.out, args.skip_hubert, args.skip_whisper, args.whisper_model, args.beam)
        return
    if args.worker == "meta":
        run_worker_meta(args.out)
        return

    os.makedirs(args.out, exist_ok=True)
    groups = [g.strip() for g in args.group.split(",") if g.strip()] if args.group else None
    probes = load_probes(args.probes, groups)

    manifest = []
    render_jobs = []
    for p in probes:
        for body in BODIES:
            stem = f"{p['id']}-{body}"
            manifest.append({**p, "body": body, "stem": stem})
            render_jobs.append({"stem": stem, "text": p["text"], "body": body})

    manifest_path = os.path.join(args.out, "manifest.json")
    jobs_path = os.path.join(args.out, "jobs.json")
    json.dump(manifest, open(manifest_path, "w"), indent=1)
    json.dump(render_jobs, open(jobs_path, "w"), indent=1)

    if not args.skip_render:
        cmd = [args.binary, "render", "texts", jobs_path, args.out, "--phones", "--jobs", str(args.jobs)]
        subprocess.run(cmd, check=True)

    refs = {}
    for item in manifest:
        sc = os.path.join(args.out, item["stem"] + ".json")
        refs[item["stem"]] = cmp.sidecar_to_arpa(json.load(open(sc)))

    # Run ASR worker (HuBERT + Whisper) and Meta worker in parallel when both enabled
    procs = []
    if not (args.skip_hubert and args.skip_whisper):
        py_asr = ASR_PYTHON if os.path.isfile(ASR_PYTHON) else sys.executable
        asr_cmd = [
            py_asr,
            os.path.abspath(__file__),
            args.out,
            "--worker",
            "asr",
            "--whisper-model",
            args.whisper_model,
            "--beam",
            str(args.beam),
        ]
        if args.skip_hubert:
            asr_cmd.append("--skip-hubert")
        if args.skip_whisper:
            asr_cmd.append("--skip-whisper")
        procs.append(("asr", subprocess.Popen(asr_cmd)))

    if not args.skip_meta:
        py_meta = SYS_PYTHON if os.path.isfile(SYS_PYTHON) else sys.executable
        meta_cmd = [py_meta, os.path.abspath(__file__), args.out, "--worker", "meta"]
        procs.append(("meta", subprocess.Popen(meta_cmd)))

    for name, p in procs:
        rc = p.wait()
        if rc != 0:
            sys.exit(f"{name} worker failed with exit code {rc}")

    hub_hyps = meta_hyps = wh_res = None
    asr_path = os.path.join(args.out, "_asr_worker.json")
    meta_path = os.path.join(args.out, "_meta_worker.json")
    if not (args.skip_hubert and args.skip_whisper):
        asr_data = json.load(open(asr_path))
        hub_hyps = asr_data.get("hubert")
        wh_res = asr_data.get("whisper")
        os.remove(asr_path)
    if not args.skip_meta:
        meta_hyps = json.load(open(meta_path)).get("meta")
        os.remove(meta_path)

    summary, utts = summarize(manifest, refs, hub_hyps, meta_hyps, wh_res)
    report = {
        "probes": os.path.relpath(args.probes, REPO),
        "binary": os.path.relpath(args.binary, REPO) if os.path.isabs(args.binary) else args.binary,
        "whisper_model": args.whisper_model,
        "beam": args.beam,
        "groups": summary,
        "utterances": utts,
    }
    report_path = os.path.join(args.out, "report.json")
    json.dump(report, open(report_path, "w"), indent=1)

    prev = json.load(open(args.against))["groups"] if args.against else None
    print_table(summary, prev)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
