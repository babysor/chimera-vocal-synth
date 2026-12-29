#!/usr/bin/env python3
"""Run the four tract gates and write a machine-readable record, including failures."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

if __package__:
    from .waveguide_cuda import DiffFDTDTract, WALL_CHEEK, ref_fdtd_f64, torch
else:
    from waveguide_cuda import DiffFDTDTract, WALL_CHEEK, ref_fdtd_f64, torch

FS = 96000
NAMES = ("area_frames", "glottal_drive_frames", "wall_params", "rad_params")
FFTS = (256, 512, 1024, 2048)


def _vowels(n):
    x = (np.arange(n) + 0.5) / n

    def bump(mu, width):
        return np.exp(-0.5 * ((x - mu) / width)**2)

    return np.stack([1.1 + 4.4*bump(.77, .21) - .72*bump(.23, .13),
                     .85 + 3.3*bump(.32, .18) - .66*bump(.74, .09) + .8*bump(.97, .07),
                     1.8 + 1.8*bump(.66, .16) - 1.3*bump(.46, .09) - 1.72*bump(.99, .07)])


def _pulse(phase):
    return np.sin(np.pi * np.minimum(phase % 1 / .62, 1.0))**2


def trajectories(batch=4, frames=4, framed=False):
    """Moving /a i u/ configurations and an alveolar constriction."""
    base = _vowels(44)
    i = np.arange(batch)[:, None]
    j = np.arange(frames)[None, :]
    alpha = .38 + .36*np.sin(.77*j + 1.4*i)
    a = (1-alpha[..., None])*base[i % 3] + alpha[..., None]*base[(i+1) % 3]
    a[3::4, 1::3, 36:39] = [.23, .05, .18]
    if framed:
        drive = 135 + 104*np.cos(j*1.6 + i*.8)
    else:
        t = np.arange(frames*960) / FS
        drive = (210 + 15*(i % 3)) * _pulse((117 + i % 7 * 16)*t) * np.minimum(1, t*500)
    wall = np.array(WALL_CHEEK) * (1 + .11*np.sin(i + np.arange(3)))
    rad = 1 + .16*np.cos(1.3*i + np.arange(2))
    return a, drive, wall, rad


def _tensors(xs, device, dtype, grad=False):
    return tuple(torch.as_tensor(x, device=device, dtype=dtype).requires_grad_(grad) for x in xs)


def _array(t):
    return t.detach().cpu().numpy().astype(np.float64, copy=False)


def _rel(diff, ref):
    return float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-30))


def parity(device):
    results = {}
    for framed in (False, True):
        xs = trajectories(framed=framed)
        reference = ref_fdtd_f64(*xs)
        for dtype in (torch.float32, torch.float64):
            tag = f"{'frames' if framed else 'samples'}_{dtype}"
            predicted = _array(DiffFDTDTract()(*_tensors(xs, device, dtype)))
            diffs = []
            for got, ref in zip(predicted, reference):
                delta = got - ref
                peak = float(abs(delta).max())
                normalized = peak / float(abs(ref).max())
                rel = _rel(delta, ref)
                diffs.append(dict(max_abs_diff=peak, rel_l2=rel, peak_normalized=normalized,
                                  passed=bool(min(normalized, rel) < 1e-4)))
            results[tag] = diffs
    return dict(passed=all(x["passed"] for rows in results.values() for x in rows), cases=results)


def grad_case(framed):
    if framed:
        # Two warps, dynamic shared memory opt-in in double, partial final tile.
        area = trajectories(4, 3, framed=True)[0][3:4]
    else:
        # Reverse flow, moving squeeze and cells below the volume floor.
        area = np.array([[[.56, .008, 1.3, 2., .049, .40, 1.7],
                          [.80, .009, 1., 2.4, .08, .51, 1.4],
                          [.66, .006, 1.2, 2.25, .072, .62, 1.45]]])
    steps = 287 if framed else 151
    kw = dict(n_samples=steps, frame_hz=800 if framed else 1600, dx=.4,
              ckpt_every=256 if framed else 128)
    u = (np.array([[130., -30., 202.]]) if framed else
         86*np.sin(np.arange(steps)[None, :]*.067) + 20)
    xs = (area, u, np.array(WALL_CHEEK), np.array([.95, 1.12]))
    z = np.random.default_rng(733).normal(size=(1, steps))
    return xs, kw, z


def finite_differences(xs, kw, z):
    """Full Jacobian-vector contraction by independent two-sided oracle calls.

    Vectorize all +/- perturbations over the batch dimension, including every
    sample of sample-rate drive. Only one scalar output projection is needed.
    """
    sizes = [x.size for x in xs]
    flat = np.concatenate([x.ravel() for x in xs])
    h = np.maximum(abs(flat), .01)*2e-5
    m = len(flat)
    perturb = np.diag(h)
    pair = flat + np.concatenate((perturb, -perturb))
    blocks = np.split(pair, np.cumsum(sizes)[:-1], axis=1)
    shapes = (xs[0].shape[1:], xs[1].shape[1:], xs[2].shape, xs[3].shape)
    args = [p.reshape(2*m, *shape) for p, shape in zip(blocks, shapes)]
    y = ref_fdtd_f64(*args, **kw)
    grad = (y[:m]-y[m:]) @ z[0] / (2*h)
    return np.split(grad, np.cumsum(sizes)[:-1])


def gradient_metrics(grads, fd):
    result = {}
    for name, g, ref in zip(NAMES, grads, fd):
        g = g.ravel()
        norm = np.linalg.norm(g)*np.linalg.norm(ref)
        cos = float(g @ ref / norm) if norm else 0.0
        err = float(np.max(abs(g-ref) / np.maximum(abs(ref), 1e-12)))
        result[name] = dict(cosine=cos, max_rel_error=err, rel_l2=_rel(g-ref, ref),
                            elements=int(g.size), passed=cos > .999)
    return result


def gradcheck(device):
    results = {}
    for framed in (True, False):
        xs, kw, z = grad_case(framed)
        ref = finite_differences(xs, kw, z)
        cfg = dict(kw)
        steps = cfg.pop("n_samples")
        for dtype in (torch.float32, torch.float64):
            tensors = _tensors(xs, device, dtype, grad=True)
            y = DiffFDTDTract(**cfg)(*tensors, n_samples=steps)
            gz = torch.as_tensor(z, device=device, dtype=dtype)
            grads = torch.autograd.grad(y, tensors, gz)
            tag = f"{'frames' if framed else 'samples'}_{dtype}"
            results[tag] = gradient_metrics(map(_array, grads), ref)
    return dict(passed=all(m["passed"] for row in results.values() for m in row.values()), cases=results)


def benchmark(device, repeats):
    batch, steps = 64, 19200
    inputs = _tensors(trajectories(batch, 20), device, torch.float32, grad=True)
    probe = torch.randn((batch, steps), device=device, dtype=torch.float32) / steps
    results = {}
    for ckpt in (128, 256):
        tract = DiffFDTDTract(ckpt_every=ckpt)
        for reverse in (False, True):
            def run():
                y = tract(*inputs)
                return torch.autograd.grad(y, inputs, probe) if reverse else (y,)

            for _ in range(3):
                run()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats-1):
                run()
            result = run()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / repeats
            peak = torch.cuda.max_memory_allocated(device) / 1e6
            finite = all(bool(x.isfinite().all()) for x in result)
            del result
            key = f"K{ckpt}_{'forward_backward' if reverse else 'forward'}"
            results[key] = dict(ms_per_call=ms, audio_sec_per_wall_sec=batch*steps/FS*1000/ms,
                                peak_allocated_MB=peak, passed=finite)
    return dict(batch=batch, samples=steps, fs=FS, dtype="float32", warmup=3, repeats=repeats,
                forward_records_checkpoints=True, results=results,
                passed=all(x["passed"] for x in results.values()))



RATE = 48000


def _candidates(override):
    """Known layouts only, including prepare_vctk48_data.py's real/train."""
    base = Path("/workspace/ut-phys")
    roots = [override] if override else [base/"vctk_48k", base/"vctk48", base/"data"]
    for root in roots:
        if not root.is_dir():
            continue
        manifest = root / "manifest.json"
        if root.name == "vctk48" and manifest.is_file():
            for row in json.loads(manifest.read_text()):
                if row["split"] == "train" and row["sr"] == RATE:
                    path = Path(row["real_flac"])
                    if path.is_file():
                        yield path
        for folder in ("", "train", "real/train", "p[0-9]*", "wav48/p[0-9]*",
                       "wav48_silence_trimmed/p[0-9]*", "vctk_48k", "vctk_48k/p[0-9]*",
                       "vctk48/real/train", "VCTK-Corpus/wav48/p[0-9]*"):
            stem = "p[0-9]*_*" if root == base/"data" else "*"
            for ext in ("wav", "flac"):
                yield from sorted(root.glob(str(Path(folder)/f"{stem}.{ext}")))


def _read_clip(path):
    try:
        import soundfile as sf
    except ImportError:
        import wave
        if path.suffix != ".wav":
            raise RuntimeError("install soundfile for FLAC input")
        with wave.open(str(path), "rb") as f:
            width = f.getsampwidth()
            if width not in (2, 4):
                raise ValueError("install soundfile for non-16/32-bit PCM input")
            data = np.frombuffer(f.readframes(f.getnframes()), dtype=f"<i{width}")
            x = data.reshape(-1, f.getnchannels()).astype(np.float32) / float(2**(8*width-1))
            sr = f.getframerate()
    else:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != RATE or x.shape[1] != 1 or len(x) < max(FFTS):
        raise ValueError("expected mono 48 kHz and at least 2048 samples")
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError("nonfinite or silent audio")
    return x[:, 0]


def _synthetic(index):
    # Independent harmonic source with three vowel formant peaks.
    n = RATE // 5
    spec = np.zeros(n//2+1, np.complex128)
    bins = np.arange(24 + 5*index, len(spec), 24 + 5*index)
    hz = bins*RATE/n
    peaks = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240)][index % 3]
    envelope = sum(np.exp(-.5*((hz-f)/110)**2) for f in peaks)
    spec[bins] = (envelope + .07) * np.exp(-1j*hz/300) / hz
    wave = np.fft.irfft(spec, n) * np.sin(np.pi*np.arange(n)/n)**2
    return (.6 * wave / abs(wave).max()).astype(np.float32)


def _clips(override):
    paths, clips, errors = set(), [], []
    for path in _candidates(override):
        if len(paths) >= 64:
            break
        if path in paths:
            continue
        paths.add(path)
        try:
            clips.append((str(path), _read_clip(path)))
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"{path} ({exc})")
            continue
        if len(clips) == 4:
            break
    if clips:
        return clips, "VCTK-48k", errors
    if errors:
        raise RuntimeError(f"no usable VCTK files in {len(paths)} candidates, first error {errors[0]}")
    print("No VCTK files found. Using four synthetic formant targets.", flush=True)
    return [(f"synthetic_{i}", _synthetic(i)) for i in range(4)], "synthetic", []


def _init_voice(x):
    # One pitch and vowel estimate per clip, 100 Hz RMS envelope.
    power = abs(np.fft.rfft(x))**2
    corr = np.fft.irfft(power, n=len(x))
    lo, hi = RATE//320, RATE//70
    f0 = RATE / (lo + np.argmax(corr[lo:hi]))
    bands = np.bincount((np.arange(len(power)) * RATE // (100*len(x))), weights=power)
    f1 = 2 + np.argmax(bands[2:10])
    f2 = 9 + np.argmax(bands[9:26])
    vowel = 0 if f1 >= 5 else (1 if f2 >= 15 else 2)
    starts = np.arange(0, len(x), RATE//100)
    rms = np.sqrt(np.add.reduceat(x.astype(np.float64)**2, starts) /
                  np.diff(np.append(starts, len(x))))
    centers = (starts + np.minimum(starts + RATE//100, len(x)) - 1) / 2
    t = np.arange(len(x))
    env = np.interp(t, centers, rms / rms.max())
    pulse = 200 * _pulse(t*f0/RATE)
    return _vowels(22)[vowel], env, pulse, len(starts), float(f0), "aiu"[vowel]


class _Fit:
    """One original clip per stream. Unequal lengths need no batch padding."""

    def __init__(self, name, x, device):
        self.name = name
        self.stream = torch.cuda.Stream(device=device)
        self.tract = DiffFDTDTract(fs=RATE)
        area, env, pulse, frames, self.f0, self.vowel = _init_voice(x)
        self.n = len(x)
        with torch.cuda.stream(self.stream):
            def tensor(value):
                return torch.as_tensor(value, device=device, dtype=torch.float32)

            self.target = tensor(x)[None, :]
            self.windows = [torch.hann_window(n, device=device, dtype=torch.float32) for n in FFTS]
            self.ref = [(m, m.norm().clamp_min(1e-9), (m + 1e-5).log())
                        for m in self.magnitudes(self.target)]
            self.area, self.env, self.pulse = map(tensor, (area, env, pulse))
            self.wall, self.rad = tensor(WALL_CHEEK), tensor([1., 1.])

            def zeros(*shape):
                return torch.zeros(*shape, device=device, dtype=torch.float32, requires_grad=True)

            self.da = zeros(1, frames, 22)
            self.dw, self.dr = zeros(3), zeros(2)
            # Multirate, piecewise-linear flow controls in cm³/s.
            self.flow = [zeros(1, 1, math.ceil(self.n / h)) for h in (48, 12, 4, 1)]
            self.params = [self.da, self.dw, self.dr, *self.flow]
            self.opt = torch.optim.Adam(self.params, lr=.04)
            with torch.no_grad():
                initial = self.render()
                self.gain = self.target.norm() / initial.norm().clamp_min(1e-12)
                self.initial = self.loss(initial*self.gain)

    def magnitudes(self, x):
        return [torch.stft(x, n, hop_length=n//4, window=w, center=False,
                           return_complex=True).abs() for n, w in zip(FFTS, self.windows)]

    def loss(self, y):
        terms = []
        for p, (ref, norm, log_ref) in zip(self.magnitudes(y), self.ref):
            sc = (p-ref).norm() / norm
            lm = ((p + 1e-5).log() - log_ref).abs().mean()
            terms.append(sc + lm)
        return torch.stack(terms).mean()

    def render(self):
        a = self.area * (.45*self.da.tanh()).exp()
        w = self.wall * (.3*self.dw.tanh()).exp()
        r = self.rad * (.3*self.dr.tanh()).exp()
        drive = self.pulse
        for param, scale in zip(self.flow, (65., 8., 1., .08)):
            curve = torch.nn.functional.interpolate(param, size=self.n, mode="linear",
                                                     align_corners=True)
            drive = drive + scale * curve[0, 0]
        return self.tract(a, (self.env * drive)[None, :], w, r)

    def step(self, fraction):
        with torch.cuda.stream(self.stream):
            self.opt.zero_grad(set_to_none=True)
            y = self.render()*self.gain
            value = self.loss(y)
            value.backward()
            checked = [value, y, *(p.grad for p in self.params)]
            self.counts = torch.stack([sum(test(z).sum() for z in checked)
                                       for test in (torch.isnan, torch.isinf)])
            self.opt.param_groups[0]["lr"] = .002 + .038*math.cos(.5*math.pi*fraction)**2
            self.opt.step()

    def finish(self, wav_dir, index):
        with torch.cuda.stream(self.stream), torch.no_grad():
            y = self.render()*self.gain
            final = self.loss(y)
            nan = int(y.isnan().sum()) + int(final.isnan()) + int(self.initial.isnan())
            inf = int(y.isinf().sum()) + int(final.isinf()) + int(self.initial.isinf())
            initial, final = float(self.initial), float(final)
            if wav_dir and not (nan or inf):
                import soundfile as sf
                wav_dir.mkdir(parents=True, exist_ok=True)
                for suffix, audio in (("target", self.target), ("fit", y)):
                    sf.write(wav_dir/f"clip_{index}_{suffix}.wav", _array(audio[0]), RATE,
                             subtype="FLOAT")
        return dict(path=self.name, samples=self.n, init_f0=self.f0, init_vowel=self.vowel,
                    initial_loss=initial, final_loss=final, relative_drop=1-final/initial,
                    nan_count=nan, inf_count=inf)


def proof(device, args):
    clips, source, errors = _clips(args.vctk_root)
    fits = [_Fit(name, x, device) for name, x in clips]
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    nan = inf = 0
    for step in range(args.steps):
        for fit in fits:
            fit.step(step / max(1, args.steps-1))
        torch.cuda.synchronize(device)
        for fit in fits:
            nn, ni = fit.counts.tolist()
            nan += nn
            inf += ni
        if nan or inf or time.perf_counter()-start >= args.poc_seconds:
            break
    elapsed = time.perf_counter() - start
    rows = [fit.finish(args.wav_dir, i) for i, fit in enumerate(fits)]
    nan += sum(row["nan_count"] for row in rows)
    inf += sum(row["inf_count"] for row in rows)
    initial = float(np.mean([r["initial_loss"] for r in rows]))
    final = float(np.mean([r["final_loss"] for r in rows]))
    drop = 1 - final/initial
    return dict(source=source, real_clips=len(rows) if source != "synthetic" else 0,
                fs=RATE, sections=22, clips=rows, skipped=errors, steps=step+1,
                requested_steps=args.steps, optimization_seconds=elapsed, ffts=FFTS,
                initial_loss=initial, final_loss=final, relative_drop=drop, nan_count=nan,
                inf_count=inf, passed=drop > .40 and nan == 0 and inf == 0)



def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("exp_phys/runs/diff_fdtd_verify.json"))
    parser.add_argument("--vctk-root", type=Path)
    parser.add_argument("--wav-dir", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--poc-seconds", type=float, default=60.)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.steps, args.poc_seconds, args.repeats) <= 0:
        parser.error("steps, poc-seconds and repeats must be positive")
    report = dict(device=args.device, seed=733, passed=False, gates={})
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def write():
        tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_json_safe(report), allow_nan=False, indent=2) + "\n")
        tmp.replace(args.out)

    stage = "setup"
    try:
        if torch is None:
            raise RuntimeError("PyTorch is required for the verification CLI")
        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("the four-gate CLI requires CUDA, use CPU tensors for the module fallback")
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.manual_seed(733)
        report.update(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                      cuda=torch.version.cuda, capability=torch.cuda.get_device_capability(device))
        gates = [("parity", parity), ("gradcheck", gradcheck),
                 ("benchmark", lambda d: benchmark(d, args.repeats)),
                 ("mr_stft", lambda d: proof(d, args))]
        for stage, run in gates:
            print(f"Running {stage}", flush=True)
            result = run(device)
            report["gates"][stage] = result
            write()
            print(json.dumps(_json_safe(result), allow_nan=False), flush=True)
        report["passed"] = all(g["passed"] for g in report["gates"].values())
        write()
    except Exception as exc:
        report["failed_stage"] = stage
        report["error"] = f"{type(exc).__name__} {exc}"
        write()
        raise
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

