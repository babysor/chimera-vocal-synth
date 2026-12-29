#!/usr/bin/env python3
"""Build, render and compare deterministic CPU fixtures with the local v7 reference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TARGET = HERE / "target"
TMP = TARGET / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXP.parent))
os.environ.update(TMPDIR=str(TMP), CARGO_TARGET_DIR=str(TARGET),
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
CPU = min(os.sched_getaffinity(0))
os.sched_setaffinity(0, {CPU})

import numpy as np
import torch
from exp_phys.diff_fdtd.v7_unified import brain_v7 as brain
from exp_phys.diff_fdtd.v7_unified.kernel import a6_layout as L, anatomy, torch_bridge as bridge
from exp_phys.diff_fdtd.v7_unified.kernel import waveguide_unified_36cell_cuda as wave

torch.set_num_threads(1)
torch.manual_seed(36)
HOP = 480
SCALE = 1.732
TRACE_DIR = EXP / "runs/planb_cuda_work/traces"


def local_compiler_scratch():
    # The host harness hardcodes /tmp in two places. Redirect only scratch
    # files, leaving its generated C, compiler flags and call ABI unchanged.
    def tempdir(**kw):
        return tempfile.TemporaryDirectory(**{**kw, "dir": TMP})

    def run(*args, **kw):
        kw["env"]["TMPDIR"] = str(TMP)
        return subprocess.run(*args, **kw)

    wave.tempfile = SimpleNamespace(TemporaryDirectory=tempdir)
    wave.subprocess = SimpleNamespace(run=run)


def raw_noise(ticks, seed):
    rng = np.random.Generator(np.random.Philox(seed))
    return rng.uniform(-1, 1, (ticks, 5))


def dynamic(female, ticks):
    """Moving lengths, partial occlusions and complete seals, cycle changes,
    velum and side ports, interrupted aspiration, two switched jet bands."""
    p = anatomy.resolve(float(female))
    b = p["body"]
    n = (ticks + HOP - 1) // HOP
    t = np.arange(n) * (2 * np.pi / 24)
    cells = brain.MESH.cells.argmax(1) if female else np.arange(36)
    u = np.linspace(0., 1., cells[-1] + 1)
    a = (1.65 + .52*np.cos(4*np.pi*u + .6*np.sin(t[:, None]))
         + .36*np.sin(7*np.pi*u + t[:, None])) * b["k"]**2
    slit = 23 if female else 26
    a[:, slit] = .115 + .061*np.cos(t)
    v = a*(1.04 + .018*np.sin(t[:, None]))
    m = .85*a
    m[10::24, slit-2] = 0.
    m[11::24, slit-2] = 0.
    m[16::24, -1] = 0.
    lengths = np.column_stack([p["dimensions"]["ph_len"]*(1+.016*np.cos(t)),
                               p["dimensions"]["or_len"]*(1+.013*np.sin(t))])
    frames = wave.fold.pack(dict(
        f0_hz=(226. if female else 133.)+14*np.sin(t), oq=.54+.09*np.cos(t), skew=.63,
        sharp=.5+.08*np.sin(t), effort_pressure=6.6+.9*np.sin(t), voicing=.86+.11*np.sin(t),
        abduction=.014+.082*(np.cos(t)<-.82), closure=.025+.02*np.sin(t),
        contact=.31, sonorant=.3, vowel_gate=.64, tail=.14-.1*np.cos(t),
        d_gap=.01*np.cos(t), d_asym=.03*np.sin(t), s_asp=.012, s_asym=.012, s_oq=.013,
        period_scale=1+.009*np.sin(t), cycle_amp=1+.04*np.cos(t), source_drift=.02*np.sin(t),
        return_jitter=.06*np.cos(t), fry=.012, tail_creak=.06))
    ctrl = L.pack(L.CTRL, dict(area=a[:, cells], volume=v[:, cells], minimum=m[:, cells],
                  lengths=lengths, av=.085*(1+np.cos(t)), sub=.018+.012*np.sin(t),
                  P_sub=7050+1050*np.sin(t), frames=frames), (n,))
    j = np.arange(0, ticks, 128)
    idx = j // HOP
    on = idx % 24
    site = int(np.flatnonzero(cells == slit)[-1])+1
    spec = L.pack(L.SPEC, dict(sheen=32.*(on!=4), opened=12.*(on!=4), low=18.*(on!=19),
        site=site, back=site-2, target=site+2, teeth=33, tf=33, tf2=34, blend=.34,
        switchable=1., enabled=np.where(on==10, 0, np.where(on<6, 1, 2)), bright=float(female),
        gap=m[idx, slit], flat=.8, lab=.3, burst=.48*(on==12), behind=1.8, active=.82,
        sg=2.9e-6, tg=4.3e-6, scale=b["teeth_scale"]), (len(j),))
    return (ctrl, [b[k] for k in bridge.BODY_NAMES], wave.fold.pack(p["glottis"], wave.fold.GLOT_V6_NAMES),
            [p["propagation"][k] for k in brain.w.PROP_NAMES], spec, raw_noise(ticks, 405+int(female)),
            p["spoken_level"] * (2 if female else 1), female)


def trace_fixture(directory):
    # Read a complete measured dev16 utterance, retaining its partial final
    # knot. Only the physical packing method is called, with zero residuals.
    import build_base_phys_sidecar_v5 as sidecar
    panel = json.loads((EXP / "panel.json").read_text())["dev16"]
    for row in sorted(panel, key=lambda r: r["id"] != "d_f01_conv"):
        if (directory / (row["id"] + "_trace.json")).is_file():
            break
    else:
        return None
    female = row["body"] == "female"
    profile = sidecar.profiles(json.loads(sidecar.CONFIG.read_text()))[row["body"]]
    trace = sidecar.read_trace_v5(directory, row)
    controls = sidecar.prepare_controls(trace, profile, hz=200)
    bp = torch.from_numpy(sidecar.pack_controls_v5(controls))[None]
    ticks = len(trace[1])
    planner = brain.DiffMotorBrainV7(d_model=32, n_layers=1, grad_checkpoint=False)
    noise = torch.tensor(raw_noise(ticks, 702), dtype=bp.dtype)[None]
    args, _, c, _ = planner.physical_controls(
        torch.zeros(1, bp.size(1), planner.out_dim), bp, None, None, None, ticks//2, noise,
        is_female=torch.tensor([female]))
    ctrl, body, gp, _, spec, _ = args
    return row["id"], (*(x[0].numpy() for x in (ctrl, body, gp, c["prop"], spec, noise)),
                       anatomy.resolve(float(female))["spoken_level"], female)


def metrics(actual, reference):
    x = actual.astype(np.float64)
    y = reference.astype(np.float64)
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("invalid comparison arrays")
    norm_x, norm = np.linalg.norm(x), np.linalg.norm(y)
    if norm == 0 or norm_x == 0:
        raise ValueError("silent comparison")
    return dict(rel_l2=float(np.linalg.norm(x-y)/norm), max_abs=float(np.max(np.abs(x-y))),
                cosine=float(1 - .5*np.linalg.norm(x/norm_x-y/norm)**2))


def compare(name, fixture, precision, directory, packed):
    dtype = torch.float32 if precision == "f32" else torch.float64
    wire = "<f4" if precision == "f32" else "<f8"
    *planes, level, female = fixture
    ctrl, body, gp, prop, spec, noise = [torch.as_tensor(x, dtype=dtype)[None] for x in planes]
    ticks = noise.size(1)
    fixed = bridge.build_fixed_torch(body, female=torch.tensor([female]))
    white = bridge.filter_white_torch(noise*SCALE, spec[..., :3],
        body[:, bridge.BODY_NAMES.index("sheenBandScale")], body[:, bridge.BODY_NAMES.index("aspirationHz")])
    q, ag, _, stats = bridge.unified(ctrl, fixed, gp, spec=spec, white=white, ticks=ticks, hop=HOP)
    if stats[0, 3:5].any() or stats[0, :3].sum() != ticks:
        raise RuntimeError(f"invalid reference {stats}")
    ref = brain.propagate(q, prop, level)
    meta = dict(dtype=precision, ticks=ticks, hop=HOP, level=level, female=female,
                geometry="fixed" if packed else "body", drive="white" if packed else "noise")
    if not packed:
        meta["noise_scale"] = SCALE
    base = directory / f"{name}-{precision}"
    def path(suffix):
        return base.with_suffix(suffix)
    path(".json").write_text(json.dumps(meta))
    with path(".bin").open("wb") as stream:
        for x in [ctrl, fixed if packed else body, gp, prop, spec, white if packed else noise]:
            x.numpy().astype(wire, copy=False).tofile(stream)
    cmd = [TARGET / "release/rust_unified36", path(".json"), path(".f32"),
           "--flow", path(".q"), "--aperture", path(".ag")]
    if precision == "f64":
        cmd.extend(["--native", path(".f64")])
    if name == "male" and precision == "f32":
        cmd.extend(["--wav", path(".wav"), "--timing", path(".timing")])
    timing = json.loads(subprocess.check_output(cmd, text=True))
    pcm = np.fromfile(path(".f32"), "<f4")
    native = pcm if precision == "f32" else np.fromfile(path(".f64"), wire)
    if not np.array_equal(native.astype("<f4"), pcm) or pcm.size != ticks//2:
        raise RuntimeError("invalid PCM encoding")
    if name == "male" and precision == "f32":
        from scipy.io import wavfile
        rate, samples = wavfile.read(path(".wav"))
        assert rate == 48000 and np.array_equal(samples, pcm)
        assert json.loads(path(".timing").read_text()) == timing
    if name == "female" and (np.max(np.abs(native)) < .75 - 1e-6 or ref.abs().max() < .75 - 1e-6):
        raise RuntimeError("female fixture failed to exercise peak limiting")
    if any(timing[k] for k in ("n_nonfinite", "n_over_1", "core_alloc_bytes")):
        raise RuntimeError(f"invalid render {timing}")
    result = dict(case=name, dtype=precision, **timing, **metrics(native,ref[0].numpy()),
                  pcm=metrics(pcm,ref[0].numpy()),
                  flow=metrics(np.fromfile(path(".q"), wire),q[0].numpy()),
                  aperture=metrics(np.fromfile(path(".ag"), wire),ag[0].numpy()),
                  paths=stats[0,:3].tolist(), geometry=meta["geometry"],drive=meta["drive"])
    path(".metrics").write_text(json.dumps(result,indent=2))
    return result


def report(results):
    with open("/proc/cpuinfo") as cpuinfo:
        model = next((line.split(":", 1)[1].strip() for line in cpuinfo
                      if line.startswith("model name")), "CPU")
    lines = [
        "# Unified36 forward parity",
        "",
        f"Release build on {model}, pinned to logical CPU {CPU}. "
        f"Reference uses torch {torch.__version__}, `torch_bridge.unified` and `brain_v7.propagate`.",
        "Native 48 kHz samples are compared at matching precision. Relative L2 uses the reference norm. "
        "Wall time includes physical setup, noise filtering when requested, 96 kHz simulation and propagation. File I/O is excluded.",
        "",
        "| Clip | dtype | audio_s | wall_s | RTF | rel_l2 | max_abs | cosine | core_alloc_bytes | n_nonfinite | n_over_1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        keys = ("case", "dtype", "audio_s", "wall_s", "rtf", "rel_l2", "max_abs", "cosine",
                "core_alloc_bytes", "n_nonfinite", "n_over_1")
        lines.append("| " + " | ".join(str(r[k]) for k in keys) + " |")
    lines += [
        "",
        "The CLI always writes float32 PCM. The table below includes that conversion for f64 runs. "
        "For f32 runs the native and PCM values are identical.",
        "",
        "| f64 to f32 PCM | rel_l2 | max_abs | cosine |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        if r["dtype"] == "f64":
            pcm = r["pcm"]
            lines.append(f"| {r['case']} | {pcm['rel_l2']} | {pcm['max_abs']} | {pcm['cosine']} |")
    lines += [
        "",
        "Male, female and steady use BODY plus seeded raw noise at scale 1.732. "
        "The synthetic female uses twice the nominal spoken level to exercise the limiter. Steady is a 1 s dynamic male render.",
        "CTRL hop is 480 ticks and SPEC hop is 128 ticks. The allocation counter surrounds the entire forward call, including state setup.",
    ]
    if any(r["geometry"] == "fixed" for r in results):
        lines += ["The full dev16 trace uses zero motor residuals and packed FIX plus WHITE. "
                  "Rust uses causal sample recurrences for the torch scan and FFT filters. Subnormal values are preserved."]
        for r in results:
            if r["geometry"] == "fixed":
                lines.append(f"- {r['case']} {r['dtype']} at 96 kHz had flow rel_l2 {r['flow']['rel_l2']} "
                             f"and aperture rel_l2 {r['aperture']['rel_l2']}.")
    elif len(results) == 6:
        lines.append("No local dev16 trace was available.")
    lines += [
        "Per-clip flow, aperture, PCM and solver path measurements are in `target/parity/*.metrics`.",
        "",
        "Run `cargo test --release` and `../../.venv/bin/python verify_parity.py` here. "
        "Use `target/release/rust_unified36 --help` for the fixture layout and output options.",
    ]
    return "\n".join(lines)+"\n"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    ap.add_argument("--case", choices=["male","female","steady","dev16"])
    ap.add_argument("--dtype", choices=["f32","f64"])
    args = ap.parse_args()
    subprocess.run(["cargo","build","--release","--offline"],cwd=HERE,check=True)
    local_compiler_scratch()
    dest = TARGET / "parity"
    dest.mkdir(exist_ok=True)
    results = []
    for case in ("male","female","steady","dev16"):
        if args.case and case!=args.case:
            continue
        if case=="dev16":
            trace = trace_fixture(args.trace_dir)
            if trace is None:
                print("No local dev16 trace at",args.trace_dir)
                continue
            name, fixture = trace
        else:
            name = case
            fixture = dynamic(case=="female", {"male":11520,"female":15360,"steady":96000}[case])
        for precision in ([args.dtype] if args.dtype else ["f32","f64"]):
            result = compare(name,fixture,precision,dest,case=="dev16")
            results.append(result)
    if not results:
        raise RuntimeError("no matching fixture")
    summary = report(results)
    if not args.case and not args.dtype:
        (HERE / "PARITY_REPORT.md").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
