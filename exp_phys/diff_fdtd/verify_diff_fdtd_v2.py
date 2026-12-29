"""Four acceptance gates for the multi-organ tract (independent of the planner).

Run from the repo root on a 3090:
  python exp_phys/diff_fdtd/verify_diff_fdtd_v2.py --device cuda \
      --out exp_phys/runs/diff_fdtd_v2_verify.json

--device numpy runs only the physics and reference adjoint checks. Missing
CUDA or a missing real corpus cannot satisfy the full acceptance gates.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np

if __package__:
    from . import waveguide_v2_cuda as wg
else:
    import waveguide_v2_cuda as wg

torch = wg.torch
FS, HOP = 96000, 960
NAMES = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet")
BODY = ("L_cm", "phi", "R", "M", "K", "rR", "rL", "fossa_hz", "fossa_Qb", "nasal_scale")
NEUTRAL = [17.1, .51, 800., 2.1, 3.e5, 1., 1., 4500., 4., 1.,
           150., .61, .65, .13, .004, 8.]
CASES = ("vowel", "nasal", "stop", "sibilant", "variable_L_cm")
FFTS = (256, 512, 1024, 2048)


def _energy(c, g, s):
    """Actual staggered H, including the cross term and both shunts."""
    def total(x):
        return x.reshape(len(g.A), -1).sum(1)

    surface = 2*c.perim*np.sqrt(np.pi*g.A)*c.dx
    poles = np.array(wg.VISC_R)/(2*np.pi*np.array(wg.VISC_HZ))
    dp = s.p[:, wg._HEAD]-s.p[:, wg._TAIL]
    twice = (total(g.A*c.dx/wg.BULK*s.p**2)
             + total(g.a*s.v*(wg.RHO*c.ell*s.v-c.h*dp))
             + total(poles*s.x**2)
             + total(.5*c.h*c.ip*g.ap*s.vp**2)
             + total(surface*(c.M*s.w**2+c.K*s.y**2))
             + total(g.lr*s.j**2)+total(c.Lb*s.u**2+c.Cb*s.pb**2))
    return .5*twice+s.E[:, 0]


def _geometry_test():
    rng = np.random.default_rng(492)
    body = np.tile(NEUTRAL, (3, 1))
    body[:, 0] = [14., 17.1, 20.]
    body[:, 1] = [.44, .51, .56]
    c = wg._Static(np, body, FS)
    area = rng.uniform(.5, 3., (3, 32))
    area[:, 26] = .32
    opened = np.ones((3, 31))
    zero = np.zeros((3, 1))
    jet = np.zeros_like(c.ell)
    jet[:, 16:31] = 1/15
    geo = wg._geometry(c, area, opened, zero+.11, zero+.21)
    # Excite *all* stores. Zero initial state with no source is a vacuous test.
    s = wg._State(*(rng.normal(size=x.shape)*scale for x, scale in zip(
        c.zero(), (600., 90., 3., .08, .00005, 70., 30., 120., 80., 0.))))
    s = s._replace(E=zero+.01)
    initial = last = _energy(c, geo, s)
    peak = -np.inf
    for _ in range(768):
        s, _, _ = wg._step(c, s, geo, geo, zero, jet, rng.uniform(-1, 1, zero.shape))
        current = _energy(c, geo, s)
        peak = max(peak, float(np.max(current-last)))
        last = current

    # A finite pocket between contacts 25 and 26 compresses before release.
    # Include the geometry bracket explicitly, with no work attributed to Psub.
    s = c.zero()
    old = wg._geometry(c, area, opened, zero, zero)
    balance, trapped, release, leak = -np.inf, 0., 0., 0.
    finite = True
    for t in range(300):
        g = opened.copy()
        g[:, 25:27] = np.clip(max(1-t/20, (t-128)/24), 0., 1.)
        a = area.copy()
        a[:, 26] *= 1-.025*np.clip((t-40)/60, 0., 1.)
        geo = wg._geometry(c, a, g, zero, zero)
        before = _energy(c, old, s)
        bracket = _energy(c, geo, wg._mapped(c, s, old, geo))-before
        sn, q, tape = wg._step(c, s, old, geo, zero, jet, rng.uniform(-1, 1, zero.shape))
        after = _energy(c, geo, sn)
        work = -(tape.p*c.dx*(geo.A-old.A)).sum(1)
        balance = max(balance, float(np.max(after-before-bracket-work)))
        finite &= bool(np.isfinite(after).all() and np.isfinite(q).all())
        if 20 <= t <= 128:
            leak = max(leak, float(abs(sn.v[:, 25:27]).max()))
        if t == 128:
            trapped = float(sn.p[:, 26].min())
        if t > 128:
            release = max(release, float(abs(geo.a[:, 26]*sn.v[:, 26]).max()))
        old, s = geo, sn
    return dict(fixed_steps=768, max_delta_H=peak, final_over_initial=(last/initial).tolist(),
                max_moving_balance_residual=balance, min_pocket_pressure=trapped,
                sealed_velocity=leak, peak_release_flow=release, finite=finite,
                passed=bool(peak <= 1.e-11 and (last < initial).all() and finite and
                            balance <= 1.e-11 and trapped > 0 and release > 0 and leak == 0))


def _ports_test():
    body = np.tile(NEUTRAL, (3, 1))
    c = wg._Static(np, body, FS)
    g = np.ones((3, 31))
    g[:, 30] = 0.
    zero = np.zeros((3, 1))
    av = np.array([[0.], [0.], [.35]])
    geo = wg._geometry(c, np.full((3, 32), 2.1), g, zero+.11, av)
    # Stream 0 starts at a nonzero equilibrium. The other two receive a
    # pressure step, with tissue only and with an open nasal path respectively.
    s = c.zero()
    p = s.p.copy()
    p[0, :31] = 4000.
    pb = s.pb.copy()
    pb[0, :] = 4000.
    s = s._replace(p=p, y=p/c.K, pb=pb)
    jet = np.zeros_like(c.ell)
    rad, ug, uv = [], [], []
    for t in range(512):
        ps = zero+4000.
        if t < 2:
            ps[1, 0] = -4000.
        s, _, tape = wg._step(c, s, geo, geo, ps, jet, zero)
        rad.append(tape.mapped.j[:, 1]+tape.yr[:, 1]*tape.p[:, 53])
        ug.append(tape.vp[:, 0]*geo.ap[:, 0])
        uv.append(tape.vp[:, 1]*geo.ap[:, 1])
    dc, tissue, murmur = abs(np.array(rad)).max(0)
    signed = bool(abs(ug[0][0]) < 1.e-12 and ug[0][1] < 0 < ug[0][2])
    seal = float(abs(np.array(uv)[:, :2]).max())
    return dict(max_nasal_dc_flow=float(dc), closed_velum_flow=seal,
                peak_tissue_ac=float(tissue), peak_nasal_murmur=float(murmur),
                zero_and_reverse_glottal_flow=signed,
                passed=bool(dc < 1.e-10 and seal == 0 and 0 < tissue < murmur and signed))


def _notch_test():
    # Extract the shunt's local pressure transmission in a matched tube from
    # the measured p_bar and u_bar impulse responses. End-to-end lip spectra
    # also have standing-wave minima that are unrelated to the fossa.
    body = np.tile(NEUTRAL, (3, 1))
    body[:, 7], body[:, 8] = [3500., 4500., 5500.], 8.
    c = wg._Static(np, body, FS)
    zero = np.zeros((3, 1))
    area = np.full((3, 32), 2.1)
    geo = wg._geometry(c, area, np.ones((3, 31)), zero, zero)
    s = c.zero()
    s = s._replace(p=s.p.copy())
    s.p[:, 0] = .1
    jet = np.zeros_like(c.ell)
    hist = np.empty((7680, 3, 2))
    for t in range(len(hist)):
        s, _, tape = wg._step(c, s, geo, geo, zero, jet, zero)
        hist[t, :, 0], hist[t, :, 1] = tape.p[:, 4], tape.u[:, 0]
    spectrum = np.fft.rfft(hist, axis=0)
    p, u = spectrum[:, :, 0], spectrum[:, :, 1]
    f = np.fft.rfftfreq(len(hist), 1/FS)
    idx = (f >= 2900) & (f <= 6100)
    transmission = abs(2*p[idx]/(2*p[idx]+wg.RHO*wg.C/area[:, 4]*u[idx]))
    notch = f[idx][transmission.argmin(0)]
    depth = 20*np.log10(transmission.min(0))
    return dict(target_hz=body[:, 7].tolist(), local_notch_hz=notch.tolist(),
                depth_db=depth.tolist(), bin_hz=float(f[1]),
                passed=bool((abs(notch-body[:, 7]) <= f[1]).all() and (depth < -3).all()))


def _pole_fit():
    hz = np.geomspace(100., 20000., 150)
    omega = 2*np.pi*np.array(wg.VISC_HZ)

    def impedance(w):
        s = 1j*w[:, None]
        return wg.VISC_DC+(np.array(wg.VISC_R)*s/(omega+s)).sum(1)

    ratio = impedance(2*FS*np.tan(math.pi*hz/FS))/impedance(2*math.pi*hz)
    return dict(max_abs_db=float(abs(20*np.log10(abs(ratio))).max()),
                max_abs_phase_deg=float(abs(np.angle(ratio, deg=True)).max()))


def physics_gate():
    result = dict(energy=_geometry_test(), ports=_ports_test(), fossa=_notch_test())
    result["passed"] = all(x["passed"] for x in result.values())
    result["bilinear_vs_continuous_poles"] = _pole_fit()
    return result


def trajectories(batch=5, steps=2926):
    """Include a partial final hop and a held seal, with lengths varying by row."""
    rng = np.random.default_rng(302)
    frames = (steps+HOP-1)//HOP
    body = np.tile(NEUTRAL, (batch, 1))
    row = np.arange(batch)
    body[:, 0] = np.resize([17.1, 16.5, 18.8, 20., 14.], batch)
    body[:, 1] = np.resize([.51, .5, .53, .56, .44], batch)
    body[:, 7] += 400*np.sin(row)
    body[:, 9] += .23*np.sin(row+.2)
    t = np.arange(steps)[None, :]/FS
    pos = (np.arange(32)+.5)/32
    phase = 2*np.pi*(115+13*(row % 7))[:, None]*t
    ag = .006+.14*np.maximum(0., np.sin(phase))**2
    xi = np.tanh(rng.normal(size=ag.shape))
    axis = np.arange(frames)[None, :]+row[:, None]*.3
    ps = 7100.+840.*np.sin(axis)
    A = (2.15+1.22*np.sin(2*np.pi*pos+.44*axis[:, :, None]))
    g = np.ones((batch, frames, 31))
    av = np.zeros_like(ps)
    jet = np.zeros_like(g)
    jet[:, :, 16:] = np.exp(-.5*((np.arange(16, 31)-27.5)/1.4)**2)
    jet /= jet.sum(2, keepdims=True)
    for b in range(batch):
        if b % 5 == 1:
            av[b] = .4+.28*np.sin(axis[b])
            g[b, :, 30] = 0.
        elif b % 5 == 2:
            g[b, :, 26] = np.resize([1., 0., 0., 1.], frames)
            ag[b, 952:969] = 0.
        elif b % 5 == 3:
            A[b, :, 26] = .13+.03*np.sin(axis[b])
            g[b, :, 26] = .36
            ag[b] = .205
        elif b % 5 == 4:
            av[b] = .12
            g[b, :, 17] = .55+.34*np.sin(axis[b])
    return A, g, av, ps, ag, body, jet, xi


def _torch_inputs(xs, device, dtype, grad):
    return tuple(torch.as_tensor(x, device=device, dtype=dtype).requires_grad_(grad and i < 7)
                 for i, x in enumerate(xs))


def _torch_run(xs, device, dtype, probe=None):
    inp = _torch_inputs(xs, device, dtype, probe is not None)
    q = wg.DiffMultiOrganTract()(*inp)
    if probe is None:
        return q.detach().cpu().numpy(), None
    dy = torch.as_tensor(probe, device=device, dtype=dtype)
    grads = torch.autograd.grad(q, inp[:7], dy)
    return q.detach().cpu().numpy(), tuple(x.cpu().numpy() for x in grads)


def _relative(x, y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y), 1.e-30))


def _microphone_check(device):
    """Check the boundary samples, even decimation phase and transpose of diff."""
    rng = np.random.default_rng(225)
    q = rng.normal(size=(2, 514))
    cot = rng.normal(size=(2, 257))
    taps = np.sinc(np.arange(-127, 128)*(44000/FS))*np.kaiser(255, 8.6)
    taps /= taps.sum()
    scale = wg.RHO*FS/(4*math.pi*100)
    pressure = scale*np.diff(q, prepend=0., axis=1)
    ref = np.array([np.convolve(x, taps, "same")[::2] for x in pressure])
    up = np.zeros_like(q)
    up[:, ::2] = cot
    adj = np.array([np.convolve(x, taps, "same") for x in up])
    expected = -scale*np.diff(adj, append=0., axis=1)
    source = torch.as_tensor(q, device=device).requires_grad_()
    pcm = wg.radiate_and_decimate_48k(source)
    grad, = torch.autograd.grad(pcm, (source,), torch.as_tensor(cot, device=device))
    forward = _relative(pcm.detach().cpu().numpy(), ref)
    backward = _relative(grad.cpu().numpy(), expected)
    return dict(forward_rel_l2=forward, vjp_rel_l2=backward,
                passed=forward < 1.e-11 and backward < 1.e-11)


def parity_gate(device):
    xs = trajectories()
    reports = {}
    for dtype, tol in ((torch.float32, 1.e-3), (torch.float64, 1.e-11)):
        # Quantize the inputs once, so both solvers see identical controls.
        same = tuple(a.astype(np.float32) for a in xs) if dtype == torch.float32 else xs
        y, _ = _torch_run(same, device, dtype)
        ref, _ = wg.ref_fdtd_v2_f64(*same)
        err = {name: _relative(y[i], ref[i]) for i, name in enumerate(CASES)}
        reports[str(dtype)] = dict(rel_l2=err, threshold=tol, passed=all(v < tol for v in err.values()))
    mic = _microphone_check(device)
    return dict(passed=mic["passed"] and all(row["passed"] for row in reports.values()),
                cases=reports, microphone=mic)


def _grad_case():
    rng = np.random.default_rng(173)
    T = 1138
    A, g, av, ps, ag, body, jet, xi = trajectories(1, T)
    g[:] = rng.uniform(.84, .98, g.shape)
    g[0, :, 26] = [.29, .43]
    A[0, :, 26] = [.18, .22]
    av[0] = [.18, .31]
    jet[:, :, 16:] += .018
    jet /= jet.sum(2, keepdims=True)
    ag += .06
    # Probe near the start, tile ends, full checkpoints, and both sides of 960.
    cols = ([(f, i) for f in range(2) for i in (0, 4, 15, 16, 25, 26, 31)],
            [(f, i) for f in range(2) for i in (0, 15, 16, 25, 26, 30)],
            [(0,), (1,)], [(0,), (1,)],
            [(t,) for t in (0, 3, 4, 7, 8, 15, 16, 63, 64, 700, 959, 960, 961, 994)],
            [(i,) for i in range(10)],
            [(f, i) for f in range(2) for i in (16, 22, 25, 26, 27, 30)])
    return (A, g, av, ps, ag, body, jet, xi), rng.normal(size=(1, T)), cols


def _finite_differences(xs, probe, cols):
    # Batch the coordinate pairs in the oracle. Scale both sides by the
    # unperturbed value to compare fractional changes across CGS units.
    pairs = [(i, idx) for i, group in enumerate(cols) for idx in group]
    inputs = [np.repeat(x, 2*(len(pairs)+1), axis=0) for x in xs]
    eps = 1.e-5
    for k, (i, idx) in enumerate(pairs):
        inputs[i][(2*k, *idx)] *= 1+eps
        inputs[i][(2*k+1, *idx)] *= 1-eps
    for i, idx in ((0, (1, 26)), (1, (0, 26)), (5, (0,))):
        inputs[i][(-2, *idx)] *= 1+eps
        inputs[i][(-1, *idx)] *= 1-eps
    q, _ = wg.ref_fdtd_v2_f64(*inputs)
    fd = (q[::2]-q[1::2]) @ probe[0]/(2*eps)
    groups = np.split(fd[:-1], np.cumsum(list(map(len, cols)))[:-1])
    return groups, fd[-1]


def _compare_grad(xs, grads, cols, fd, threshold):
    def cosine(a, b):
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        return float(np.clip(a @ b/denom, -1., 1.)) if denom > 0 else 0.

    groups = {}
    target, joint = fd
    joint_vjp = 0.
    for i, (name, group, ref) in enumerate(zip(NAMES, cols, target)):
        scale = np.array([xs[i][(0, *idx)] for idx in group])
        raw = np.array([grads[i][(0, *idx)] for idx in group], dtype=np.float64)
        v = raw*scale
        if i == 5:
            details = {key: dict(vjp=float(a), central_fd=float(b),
                                 relative_error=float(abs(a-b)/max(abs(b), 1.e-12)))
                       for key, a, b in zip(BODY, raw, ref/scale)}
            subgroups = {key: cosine(v[lo:hi], ref[lo:hi]) for key, lo, hi in
                         (("geometry", 0, 2), ("wall", 2, 5), ("radiation", 5, 7),
                          ("fossa", 7, 9), ("nose", 9, 10))}
        groups[name] = dict(cos=cosine(raw, ref/scale), relative_step_cos=cosine(v, ref),
                            rel_l2=_relative(raw, ref/scale), coordinates=len(v))
    for i, idx in ((0, (1, 26)), (1, (0, 26)), (5, (0,))):
        joint_vjp += grads[i][(0, *idx)]*xs[i][(0, *idx)]
    err = float(abs(joint_vjp-joint)/max(abs(joint), 1.e-12))
    zeros = bool((grads[5][:, 10:] == 0).all() and (grads[6][:, :, :16] == 0).all())
    return dict(groups=groups, body_columns=details, body_relative_step_cos=subgroups,
                joint_rel_error=err, inactive_zero=zeros,
                passed=bool(zeros and all(x["cos"] > threshold and x["relative_step_cos"] > threshold
                                          for x in groups.values())
                            and all(x > threshold for x in subgroups.values())
                            and all(np.isfinite(x).all() for x in grads)))


def _seal_check(device):
    # At the branch point the VJP selects zero. Probe the distinct opening
    # limit from g>0 with a right-sided difference that stays on that branch.
    xs = trajectories(1, 216)
    xs[1][:, :, 17] = 0.
    xs[4][:, 88:92] = 0.
    probe = np.random.default_rng(391).normal(size=xs[4].shape)
    solve = wg.ref_fdtd_v2_f64

    def vjp(vals):
        if device is None:
            return solve(*vals, grad_output=probe)[1]
        return _torch_run(vals, device, torch.float64, probe)[1]

    grads = vjp(xs)
    zeros = bool((grads[1][:, :, 17] == 0).all() and (grads[2] == 0).all()
                 and (grads[4][:, 88:92] == 0).all())
    step = 1.e-6
    pert = [np.repeat(x, 3, 0) for x in xs]
    pert[1][:, 0, 17] = 1.e-4+step*np.arange(3)
    q, _ = solve(*pert)
    right = (-3*q[0]+4*q[1]-q[2]) @ probe[0]/(2*step)
    val = vjp([x[:1] for x in pert])[1][0, 0, 17]
    err = float(abs(val-right)/max(abs(right), 1.e-12))
    return dict(closed_branch_zero=zeros, opening_rel_error=err, passed=zeros and err < 1.e-4)


def gradcheck_gate(device=None):
    xs, probe, cols = _grad_case()
    fd = _finite_differences(xs, probe, cols)
    _, grads = wg.ref_fdtd_v2_f64(*xs, grad_output=probe)
    results = {"numpy": _compare_grad(xs, grads, cols, fd, .999999)}
    if device is not None:
        for dtype in (torch.float64, torch.float32):
            _, grads = _torch_run(xs, device, dtype, probe)
            results[str(dtype)] = _compare_grad(xs, grads, cols, fd, .999)
    seal = _seal_check(device)
    return dict(passed=seal["passed"] and all(r["passed"] for r in results.values()),
                seal=seal, results=results)


def _resource_report():
    # cudaFuncGetAttributes reports total local storage. ptxas -v separates
    # spill loads and stores from the rest of the stack frame at build time.
    attrs = wg._extension().resources()
    stats = {}
    for index, tag in enumerate(("fp32_forward", "fp32_backward", "fp64_forward", "fp64_backward")):
        static, local, regs = attrs[index*3:index*3+3]
        k, tile, size = (64, 8, 4) if index < 2 else (16, 4, 8)
        dynamic = wg.shared_bytes(k, tile, size)-24*64*size if index % 2 else 0
        stats[tag] = dict(static_bytes=static, dynamic_bytes=dynamic, total_bytes=static+dynamic,
                          local_bytes_per_thread=local, registers_per_thread=regs)
    return stats


def throughput_gate(device):
    batch, steps, repeats = 64, 19200, 10
    inp = _torch_inputs(trajectories(batch, steps), device, torch.float32, True)
    tract = wg.DiffMultiOrganTract()
    probe = torch.cos(torch.arange(steps, device=device, dtype=torch.float32)*.03)
    probe = (probe/steps).repeat(batch, 1)

    def run():
        q = tract(*inp)
        return q, *torch.autograd.grad(q, inp[:7], probe)

    for _ in range(3):
        run()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        result = run()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end)/repeats
    rtf = 1000*batch*steps/(FS*ms)
    peak = torch.cuda.max_memory_allocated(device)
    finite = all(bool(x.isfinite().all()) for x in result)
    gpu = torch.cuda.get_device_name(device)
    resources = _resource_report()
    memory_ok = all(v["total_bytes"] < 65536 for v in resources.values())
    return dict(gpu=gpu, batch=batch, samples=steps, fs=FS, dtype="float32",
                warmups=3, repeats=repeats, checkpoint_every=64, forward_backward_ms=ms,
                aggregate_realtime_factor=rtf, peak_allocated_bytes=peak, finite=finite,
                resources=resources, passed=bool("3090" in gpu and finite and memory_ok
                                                  and ms < 256 and rtf > 50))


def _candidates(root):
    """Prefer the train manifest from prepare_vctk48_data.py. No recursive scan."""
    manifest = root/"manifest.json"
    if manifest.is_file():
        for row in json.loads(manifest.read_text()):
            if row.get("split") == "train" and row.get("sr") == 48000 and row.get("real_flac"):
                path = Path(row["real_flac"])
                if not path.is_absolute():
                    path = root/path
                yield path if path.is_file() else root/"real"/"train"/path.name
        return
    for folder in ("real/train", "train", "", "p[0-9]*", "wav48/p[0-9]*",
                   "wav48_silence_trimmed/p[0-9]*"):
        for ext in ("flac", "wav"):
            yield from sorted(root.glob(str(Path(folder)/f"*.{ext}")))


def _read_audio(path):
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix != ".wav":
            raise RuntimeError("FLAC input requires soundfile")
        import wave
        with wave.open(str(path), "rb") as wav:
            width, rate = wav.getsampwidth(), wav.getframerate()
            if width not in (2, 4) or wav.getnchannels() != 1:
                raise ValueError("expected mono PCM16/32, or install soundfile")
            x = np.frombuffer(wav.readframes(wav.getnframes()), dtype=f"<i{width}")
            x = x.astype(np.float32)/float(2**(8*width-1))
    else:
        x, rate = sf.read(str(path), dtype="float32")
    if rate != 48000 or x.ndim != 1 or len(x) < max(FFTS):
        raise ValueError("expected mono native 48 kHz and at least 2048 samples")
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError("nonfinite or silent clip")
    return x


def _clips(root):
    clips, errors, seen = [], [], set()
    if not root.is_dir():
        return clips, [f"missing VCTK-48k root {root}"]
    for path in _candidates(root):
        uid = path.stem.removesuffix("_mic1").removesuffix("_mic2")
        if uid in seen:
            continue
        try:
            x = _read_audio(path)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"{path} ({exc})")
            if len(errors) >= 64:
                break
            continue
        seen.add(uid)
        clips.append((str(path), x))
        if len(clips) == 4:
            break
    return clips, errors


class _Fit:
    """One complete utterance per stream. Adam fits physical inputs directly.

    The source has sample-level area freedom, so this tests inversion and
    gradient flow only. No waveform residual, learned renderer or extra gain.
    """

    def __init__(self, name, x, device, seed):
        self.name = name
        self.stream = torch.cuda.Stream(device=device)
        self.steps = 2*len(x)
        frames = (self.steps+HOP-1)//HOP
        self.tract = wg.DiffMultiOrganTract()
        with torch.cuda.stream(self.stream):
            def param(n, channels=None):
                shape = (1, n, channels) if channels else (1, n)
                return torch.zeros(shape, dtype=torch.float32, device=device, requires_grad=True)

            self.target = torch.as_tensor(x, device=device)[None, :]
            self.windows = [torch.hann_window(n, device=device) for n in FFTS]
            self.refs = [(a, a.norm()+1.e-9, (a+1.e-5).log()) for a in self.mags(self.target)]
            self.body = torch.tensor([NEUTRAL], dtype=torch.float32, device=device)
            self.a = param(frames, 32)
            self.ps = param(frames)
            self.open = torch.ones((1, frames, 31), device=device)
            self.av = torch.zeros_like(self.ps)
            self.jet = torch.zeros_like(self.open)
            self.jet[:, :, 29] = 1.
            gen = torch.Generator(device=device).manual_seed(seed)
            self.xi = torch.randn((1, self.steps), device=device, generator=gen).tanh()
            # Fixed neutral source initialization, then bounded multirate Ag.
            phase = (torch.arange(self.steps, dtype=torch.float64, device=device)
                     * (NEUTRAL[10]/FS)) % 1.
            pulse = torch.sin(math.pi*(phase/NEUTRAL[11]).clamp(max=1)).square()
            self.init_ag = torch.logit(((NEUTRAL[14]+NEUTRAL[13]*pulse)/.26).float())[None, :]
            self.source = [param(math.ceil(self.steps/h)) for h in (240, 48, 12, 4, 1)]
            self.params = [self.a, self.ps, *self.source]
            self.opt = torch.optim.Adam(self.params, lr=.015)
            self.counts = torch.zeros(2, dtype=torch.int64, device=device)
            with torch.no_grad():
                self.initial = self.render()
                self.rms = self.initial.square().mean().sqrt()

    def mags(self, x):
        out = []
        for n, w in zip(FFTS, self.windows):
            c = torch.stft(x, n, hop_length=n // 4, window=w, center=False, return_complex=True)
            out.append((c.real.square() + c.imag.square() + 1e-12).sqrt())
        return out

    def loss(self, x):
        terms = []
        for a, (ref, norm, log_ref) in zip(self.mags(x), self.refs):
            terms.append((a-ref).norm()/norm+((a+1.e-5).log()-log_ref).abs().mean())
        return torch.stack(terms).mean()

    def render(self):
        ag = self.init_ag
        for scale, z in zip((1., .6, .2, .055, .015), self.source):
            curve = torch.nn.functional.interpolate(
                z[:, None, :], size=self.steps, mode="linear", align_corners=True)
            ag = ag+scale*curve[:, 0]
        A = 2.1*(.7*self.a.tanh()).exp()
        ps = 2*980.665*NEUTRAL[15]*self.ps.sigmoid()
        q = self.tract(A, self.open, self.av, ps, .26*ag.sigmoid(), self.body, self.jet, self.xi)
        return wg.radiate_and_decimate_48k(q)

    def track(self, xs):
        for x in xs:
            self.counts[0] += x.isnan().sum()
            self.counts[1] += x.isinf().sum()

    def step(self, progress, gain):
        with torch.cuda.stream(self.stream):
            for group in self.opt.param_groups:
                group["lr"] = .015*(.05+.95*.5*(1+math.cos(math.pi*progress)))
            self.opt.zero_grad(set_to_none=True)
            audio = gain*self.render()
            loss = self.loss(audio)
            loss.backward()
            self.track([audio, loss, *(p.grad for p in self.params)])
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()

    def finish(self, gain):
        with torch.cuda.stream(self.stream), torch.no_grad():
            audio = gain*self.render()
            before = self.loss(gain*self.initial)
            after = self.loss(audio)
            self.track([self.initial, audio, before, after, *self.params])
            nan, inf = self.counts.tolist()
            return dict(path=self.name, samples_48k=self.steps//2, initial=float(before),
                        final=float(after), nan_count=nan, inf_count=inf)


def proof_gate(device, root, steps):
    clips, errors = _clips(root)
    if len(clips) != 4:
        return dict(real_clips=len(clips), errors=errors, passed=False,
                    reason="need four distinct real mono 48 kHz VCTK training clips")
    fits = [_Fit(name, x, device, 182+i) for i, (name, x) in enumerate(clips)]
    torch.cuda.synchronize(device)
    # One gain frozen across all four full utterances, no target matching.
    median = float(np.median([float(f.rms) for f in fits]))
    if not math.isfinite(median) or median <= 0:
        raise ValueError(f"bad initial RMS {median}")
    gain = .079/median
    start = time.perf_counter()
    for step in range(steps):
        for fit in fits:
            fit.step(step/max(1, steps-1), gain)
        torch.cuda.synchronize(device)
        if any(int(f.counts.sum()) for f in fits):
            break
    elapsed = time.perf_counter()-start
    rows = [fit.finish(gain) for fit in fits]
    init = float(np.mean([r["initial"] for r in rows]))
    final = float(np.mean([r["final"] for r in rows]))
    nan = sum(r["nan_count"] for r in rows)
    inf = sum(r["inf_count"] for r in rows)
    drop = 1-final/init if init > 0 else 0.
    return dict(real_clips=4, clips=rows, errors=errors, steps=step+1, seconds=elapsed,
                optimizer="Adam", ffts=FFTS, gain=gain, initial_loss=init, final_loss=final,
                relative_drop=drop, nan_count=nan, inf_count=inf,
                passed=bool(drop > .45 and nan == 0 and inf == 0))


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="cuda[:N], cpu, or numpy for local checks")
    parser.add_argument("--out", type=Path, default=Path("exp_phys/runs/diff_fdtd_v2_verify.json"))
    parser.add_argument("--vctk-root", type=Path, default=Path("/workspace/ut-phys/vctk48"))
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    device = None
    report = dict(device=args.device, fs=FS, frame_hz=100, passed=False, gates={})

    def gate(key, fn, *params):
        print(f"Running {key}", flush=True)
        try:
            result = fn(*params)
        except Exception as exc:
            traceback.print_exc()
            result = dict(passed=False, error=f"{type(exc).__name__} {exc}")
        report["gates"][key] = result
        print(f"{key} {'PASS' if result['passed'] else 'FAIL'}", flush=True)
        return result["passed"]

    gate("physics", physics_gate)
    try:
        if args.device != "numpy":
            if torch is None:
                raise RuntimeError("PyTorch unavailable")
            device = torch.device(args.device)
            if device.type == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable")
                if device.index is not None:
                    torch.cuda.set_device(device)
                report.update(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                              cuda=torch.version.cuda)
            elif device.type != "cpu":
                raise ValueError("expected cuda, cpu or numpy")
            gate("parity", parity_gate, device)
        gate("gradcheck", gradcheck_gate, device)
        if device is not None and device.type == "cuda":
            gate("throughput", throughput_gate, device)
            gate("vctk", proof_gate, device, args.vctk_root, args.steps)
    except Exception as exc:
        traceback.print_exc()
        report["error"] = f"{type(exc).__name__} {exc}"
    ok = "error" not in report and all(g["passed"] for g in report["gates"].values())
    report["local_checks_passed"] = ok
    report["passed"] = ok and len(report["gates"]) == 5
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False)+"\n")
    print(f"Report written to {args.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

