#!/usr/bin/env python3
"""Physics, analytic adjoint, parity and throughput gates for the v3 airway."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import waveguide_v3_cuda as w
else:
    import waveguide_v3_cuda as w

torch = w.torch
FS, H, RHO, C, PI = w.FS, w.H, w.RHO, w.C, w.PI
L, R, PL, PR = w._LEFT, w._RIGHT, w._PL, w._PR
NAMES = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet")
CASES = ("vowel", "nasal", "stop", "sibilant", "variable_L_cm")
PROP = np.array([73., .29, 253., 930., -.8, 1.7, 14500., .16, .34])


def _body():
    b = w.neutral_body_v3()
    b[[11, 12, 13, 14, 17, 18, 19, 25, 28, 29, 30, 31]] = (
        60., 1.87, 1.35, 1.14, .12, .19, .16, .42, 4.e-5, 850., .23, 2500.)
    return b


def _geom(c, a, g, ag=.12, av=.24):
    A = c["area"].copy()
    A[:, :32] = a
    op = np.ones((len(A),w.E))
    op[:, :31] = g
    ap = c["ap"].copy()
    ap[:, 1:3] = ag, av
    jet = np.zeros_like(op)
    jet[:, 16:31] = 1/15
    return dict(A=A, g=op, ap=ap, jet=jet, ps=np.zeros((len(A),1)), xi=np.zeros((len(A),1)))


def _area(c, geo):
    dx, A = c["dx"], geo["A"]
    return c["link"]*geo["g"]*(dx[:, L]+dx[:, R])/(dx[:, L]/A[:, L]+dx[:, R]/A[:, R])


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a+b), where=b!=0)


def _mapped(c, s, old, new):
    def remap(v, a, b):
        return _ratio(2*v*a, a+b)*(b>0)
    t = s.copy()
    t["v"] = remap(s["v"], _area(c, old), _area(c, new))
    t["vp"] = remap(s["vp"], old["ap"], new["ap"])
    t["p"] = s["p"]*old["A"]/new["A"]
    t["j"] = s["j"]*np.minimum(1., np.sqrt(new["A"]/old["A"]))
    return t


def _sum(a):
    return a.sum(1)


def _energy(c, g, s):
    """Discrete staggered H. Velocity/pressure cross term has a plus sign
    for a tail-minus-head pressure difference. Radiation observers do no work.
    """
    dx, A, p, v, ap = c["dx"], g["A"], s["p"], s["v"], g["ap"]
    surf = 2*np.sqrt(PI*A)*np.array(w._PERIM)*dx
    ell = .5*(dx[:, L]+dx[:, R])
    pmass = RHO*(c["plen"]+.5*ap*w._PORT["half"]*(
        (1-w._PORT["lung"])*dx[:, PL]/A[:, PL]+dx[:, PR]/A[:, PR]))
    lr = 8*RHO*c["baf"]/(3*PI**1.5*np.sqrt(A*np.where(w._NODE["rad"], w._NODE["rad"], 1.)))
    stores = dict(
        pressure=_sum(A*dx/w.BULK*p*p),
        series=_sum(_area(c, g)*v*(RHO*ell*v+H*(p[:, L]-p[:, R]))),
        visc=_sum(H*_ratio(c["vh"], c["va"])*s["x"]**2),
        ports=_sum(pmass*ap*s["vp"]**2),
        lung=_sum(H*_ratio(c["rex"], c["la"])*s["lungmem"]**2),
        wall=_sum(surf*(.5*H*c["mi"]*s["w"]**2+c["kw"]*s["y"]**2)),
        mucosa=_sum(surf*c["mu"]*(.5*H*c["ui"]*s["mw"]**2+c["uk"]*s["my"]**2)),
        thermal=_sum(H*surf*w._NODE["hot"]*_ratio(c["th"], c["ah"])*s["t1"]**2),
        thermal_lo=_sum(H*surf*w._NODE["hot"]*_ratio(c["tl"], c["al"])*s["t2"]**2),
        radiation=_sum(lr*s["j"]**2),
        reservoir=2*_sum(s["energy"]), teeth=_sum(s["bp"]**2+s["lp"]**2),
        slit_lp=_sum(s["slit_lp"]**2))
    return .5*sum(stores.values()), stores


def _dissipation(c, g, s, sn):
    """Independent integrated dissipation at fixed coefficients after remap."""
    dx, A, ap, a = c["dx"], g["A"], g["ap"], _area(c, g)
    mid = lambda k: .5*(s[k]+sn[k])
    p, v, u = mid("p"), mid("v"), mid("vp")
    surf = 2*np.sqrt(PI*A)*np.array(w._PERIM)*dx
    wr = 1/c["wi"]-c["mi"]-.5*H*c["kw"]
    mr = _ratio(1., c["uw"])-c["ui"]-.5*H*c["uk"]
    node = _sum(surf*(wr*mid("w")**2+c["mu"]*mr*mid("mw")**2))
    for t, r, alpha in (("t1","th","ah"),("t2","tl","al")):
        node += _sum(surf*w._NODE["hot"]*c[r]*(1-.5*c[alpha])*(p-s[t])**2)
    node += _sum((9*PI**2/(128*RHO*C))*w._NODE["rad"]*A*p*p)
    safe = np.where(ap>0, ap, 1.)
    loss = np.where(c["slit"]>0, 12*w.MU*c["plen"]*c["slit"]**2/safe**2,
                    2*w.VIS*c["plen"]/np.sqrt(safe))
    expansion = np.maximum(0., 1-ap/np.where(u>0, A[:,PR], A[:,PL]))
    k = .5*RHO*(w._PORT["kin"]+w._PORT["ex"]*expansion**2)
    port = _sum(ap*u*u*(loss+k*abs(u))+(c["rac"]-c["rex"])*(ap*u)**2
                +c["rex"]*(1-.5*c["la"])*(ap*u-s["lungmem"])**2)
    r = w.VIS*dx*w._VPER/A**1.5
    r = r[:, L]+r[:, R]
    flow = a*v
    series = _sum(r*flow**2+c["vh"]*(1-.5*c["va"])*(np.sqrt(r)*flow-s["x"])**2*(a>0))
    series += _sum(.5*_ratio(c["vh"], c["va"])*s["x"]**2*(a==0))
    diff = a*(1/A[:, L]-1/A[:, R])
    k = .5*RHO*((1-g["g"])**2+np.where(v*diff>0, 1., .1)*diff**2)
    series += _sum(k*a*abs(v)**3)
    # Energy budget of the coherent slit and scattered bandpass.
    energy = s["energy"]
    rt = .25*RHO*C*g["jet"]*energy/((1.+energy)*(a+.15))
    fc = np.clip(.28*.85*abs(s["v"])*c["band"]/np.maximum(a, .04), 2400., 9000.)
    # The bilinear RC and SVF outputs are scaled midpoint states.
    drive = (math.sqrt(.35*math.tan(PI*4500./FS))*mid("slit_lp")
             +np.sqrt(.65*1.8*np.tan(PI*fc/FS))*mid("bp"))
    series += _sum(rt*flow**2-2*np.sqrt(FS*rt)*drive*flow)
    delta = _sum(sn["energy"]-energy+.5*(sn["bp"]**2+sn["lp"]**2-s["bp"]**2-s["lp"]**2)
                 +.5*(sn["slit_lp"]**2-s["slit_lp"]**2))
    return H*(node+port+series)-delta


def _geometry_test():
    rng = np.random.default_rng(492)
    body = np.tile(_body(), (3,1))
    body[:, 0], body[:, 1] = [14.,17.1,20.], [.46,.51,.56]
    c = w._unpack(w._fixed(body))
    a = rng.uniform(.5, 3., (3,32))
    a[:, 26] = .32
    g = np.ones((3,31))
    geo = _geom(c, a, g)
    s = w._zero(3)
    scales = dict(p=600., w=.08, y=5.e-5, v=90., x=3., mw=.05, my=.00002,
                  j=70., vp=80., lungmem=20., t1=140., t2=210., energy=.01,
                  bp=.04, lp=.04, slit_lp=.04)
    for name, scale in scales.items():
        n = w._LAYOUT[name]
        slots = w._slots(name, n)
        s[name][:,slots] = rng.normal(size=(3,n))*scale if name!="energy" else scale
    initial, stores = _energy(c, geo, s)
    assert all(np.all(v>0) for v in stores.values())
    peak, last = -np.inf, initial
    for t in range(768):
        geo["xi"] = rng.uniform(-1, 1, (3,1))
        s, _, _ = w._step(c, s, geo, geo)
        current, _ = _energy(c, geo, s)
        peak = max(peak, float(np.max(current-last)))
        last = current
    old = _geom(c, a, g, 0., 0.)
    s = w._zero(3)
    balance, leakage, release, trapped = 0., 0., 0., 0.
    for t in range(300):
        g[:,25:27] = np.clip(max(1-t/20, (t-128)/24), 0., 1.)
        area = a.copy()
        area[:,26] *= 1-.025*np.clip((t-40)/60, 0., 1.)
        geo = _geom(c, area, g, 0., 0.)
        geo["xi"] = rng.uniform(-1, 1, (3,1))
        mapped = _mapped(c, s, old, geo)
        sn, q, _ = w._step(c, s, old, geo)
        before = _energy(c, geo, mapped)[0]
        after = _energy(c, geo, sn)[0]
        work = -_sum(.5*(sn["p"]+mapped["p"])*c["dx"]*(geo["A"]-old["A"]))
        residual = after-before-work+_dissipation(c, geo, mapped, sn)
        if not np.isfinite(q).all() or not np.isfinite(residual).all():
            raise FloatingPointError("moving geometry diverged")
        balance = max(balance, float(abs(residual).max()))
        if 20 <= t <= 128:
            leakage = max(leakage, float(abs(sn["v"][:,25:27]).max()),
                          float(abs(sn["p"][:,27:32]).max()))
        if t == 128:
            trapped = float(sn["p"][:,26].min())
        if t>128:
            release = max(release, float(abs(_area(c, geo)[:,26]*sn["v"][:,26]).max()))
        old, s = geo, sn
    return dict(fixed_steps=768, stores=list(stores), max_delta_H=peak,
                final_over_initial=(last/initial).tolist(), max_moving_balance_residual=balance,
                sealed_leakage=leakage, trapped_pressure=trapped, release_flow=release,
                passed=bool(peak<=1.e-11 and balance<=1.e-11 and leakage==0 and trapped>0
                            and release>0 and np.all(last<initial)))


def _notches():
    # Matched small-signal drives at each attachment, once with that branch
    # open, once with its neck shut. Compare local acoustic driving impedance.
    spec = [("fossae", 5, 13, 2000, 8400), ("fossa2", 5, 14, 2000, 10000),
            ("vallecula", 8, 16, 2500, 8500),
            ("ventricle", 1, 17, 2500, 9500), ("sublingual", 26, 18, 1500, 6500),
            ("buccal", 22, 19, 1000, 4800), ("maxillary", 42, 20, 370, 1100),
            ("sphenoid", 36, 21, 450, 1600)]
    b = np.tile(_body(), (2*len(spec), 1))
    nodes = np.repeat([r[1] for r in spec], 2)
    rows = np.arange(len(b))
    for i, (_, _, column, _, _) in enumerate(spec):
        if column==14:
            # Match the primary branch before switching off the second.
            b[2*i+1,12] *= b[2*i+1,14]
            b[2*i+1,13] *= .5
        b[2*i+1, column] = 0.
    c = w._unpack(w._fixed(b))
    geo = _geom(c, 2.1, 1., 0., .30)
    s = w._zero(len(b))
    s["p"][rows, nodes] = .01
    p = np.empty((len(b), 4096))
    for i in range(p.shape[1]):
        p[:,i] = s["p"][rows,nodes]
        s, _, _ = w._step(c, s, geo, geo)
    z = abs(np.fft.rfft(p))
    f = np.fft.rfftfreq(p.shape[1], H)
    report = {}
    for i,(name, _, _, lo, hi) in enumerate(spec):
        band = np.flatnonzero((f>=lo)&(f<=hi))
        db = 20*np.log10(z[2*i]/z[2*i+1])
        j = band[db[band].argmin()]
        report[name] = dict(hz=float(f[j]), delta_db=float(db[j]),
                            passed=bool(np.isfinite(db).all() and db[j]<-1.))
    return dict(branches=report, passed=all(x["passed"] for x in report.values()))


def _impulse():
    q = np.zeros((1, 16384))
    q[0, 0] = 1.
    y, _ = w.ref_propagate_48k_f64(q, PROP)
    taps = w._TAPS
    tail = float(np.max(abs(y[:, -512:])))
    amp = float(np.max(abs(y)))
    tap_count = np.count_nonzero(taps, axis=1).tolist()
    return dict(peak=amp, tail=tail, taps=tap_count, passed=bool(0<amp<1 and tail<1.e-11
        and tap_count==[12,48] and abs(taps[1].sum())<1.e-14
        and abs(np.linalg.norm(taps[0])-np.linalg.norm(taps[1]))<1.e-14))


def physics_gate():
    result = dict(energy=_geometry_test(), notches=_notches(), propagation=_impulse())
    result["passed"] = all(x["passed"] for x in result.values())
    return result


def trajectories(b=5, steps=2926, hz=100):
    rng = np.random.default_rng(268)
    hop = FS//hz
    frames = (steps+hop-1)//hop
    t = np.arange(steps)/FS
    a = np.linspace(0., 1., 32)
    f = np.arange(frames)[:,None]/frames
    A = np.broadcast_to(2.1+.93*np.cos(2*PI*(a+f*.07))+.21*np.sin(5*PI*a),
                        (b,frames,32)).copy()
    g = np.ones((b,frames,31))
    av = np.zeros((b,frames))
    ps = np.full((b,frames), 7800.)
    ag = np.empty((b,steps))
    body = np.tile(_body(), (b,1))
    jet = np.zeros_like(g)
    xi = np.tanh(rng.normal(size=(b,steps)))
    for i in range(b):
        case = i%5
        pulse = np.sin(2*PI*(115+21*case)*t)
        ag[i] = .15*np.maximum(0., pulse)**2
        if case == 1:
            av[i] = np.linspace(.22, .42, frames)
        elif case == 2:
            A[i,:,25] = .17
            g[i,:max(1, frames//2),24:26] = 0.
        elif case == 3:
            A[i,:,26] = .085
            ag[i] = .31
            jet[i,:,24:28] = [.05,.35,.55,.05]
        elif case == 4:
            body[i,0:3] = [14.65,.49,.90]
            body[i,8:10] = [.20,1.12]
            av[i] = .1
    return A,g,av,ps,ag,body,jet,xi


def _grad_case():
    xs = trajectories(1, 554, 750)
    A,g,av,ps,ag,body,jet,xi = xs
    rng = np.random.default_rng(239)
    g[:] = rng.uniform(.84,.99,g.shape)
    g[0,:,25] = [.42,.62,.56,.64,.52]
    A[0,:,26] = [.060,.071,.086,.075,.067]
    av[0] = [.18,.31,.29,.23,.21]
    ps[0] = [7400.,8000.,7700.,7400.,7300.]
    ag += .095
    jet[:,:,16:] = .01
    jet[:,:,24:28] += [.04,.28,.48,.05]
    cols = ([(i,j) for i in (0,2,4) for j in (0,5,15,16,26,31)],
            [(i,j) for i in (0,2) for j in (0,15,25,26,30)],
            [(i,) for i in range(5)], [(i,) for i in range(5)],
            [(i,) for i in (0,3,9,15,16,99,100,127,128,201,350,492)],
            [(i,) for i in range(w.BODY_DIM)],
            [(i,j) for i in (1,3) for j in (16,23,25,26,27,30)])
    return xs, rng.normal(size=(1, ag.shape[1])), cols


def _fd(xs, probes, cols):
    # Batch all independent central differences. Probe the same Jacobian
    # with two independent cotangents so every body component gets a cosine.
    pairs = [(i,ix) for i,group in enumerate(cols) for ix in group]
    inp = [np.repeat(x, len(pairs)*2, axis=0) for x in xs]
    eps = 1.e-5
    for j,(i,ix) in enumerate(pairs):
        inp[i][(2*j,*ix)] *= 1+eps
        inp[i][(2*j+1,*ix)] *= 1-eps
    q, _ = w.ref_fdtd_v3_f64(*inp, frame_hz=750)
    fd = ((q[::2]-q[1::2])@probes.T)/(2*eps)
    return np.split(fd, np.cumsum(list(map(len,cols)))[:-1])


def _torch_run(xs, dtype, hz, probe=None):
    raw = [torch.as_tensor(x, device="cuda", dtype=dtype).requires_grad_(probe is not None and i<7)
           for i,x in enumerate(xs)]
    q = w.DiffMultiOrganTractV3(frame_hz=hz)(*raw)
    grad = None
    if probe is not None:
        grad = torch.autograd.grad(q, raw[:7], torch.as_tensor(probe, device=q.device,dtype=dtype))
        grad = tuple(x.detach().cpu().double().numpy() for x in grad)
    return q.detach().cpu().double().numpy(), grad


def _run(xs, dtype, hz, probe=None):
    if dtype is None:
        return w.ref_fdtd_v3_f64(*xs, frame_hz=hz, grad_output=probe)
    return _torch_run(xs, dtype, hz, probe)


def _rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1.e-30))


def _compare(v, fd, threshold):
    a, b = np.ravel(v), np.ravel(fd)
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    cosine = float(np.clip(a@b/denom, -1., 1.)) if denom else 0.
    err = _rel(a,b)
    return dict(cos=cosine, rel_l2=err, passed=bool(cosine>threshold and
                err < (1.e-3 if threshold>.999 else .045)))


def _tract_grad(dtype, case, probes, fd, threshold):
    xs, _, cols = case
    raw = tuple(np.repeat(x, len(probes), axis=0) for x in xs)
    _, grads = _run(raw, dtype, 750, probes)
    groups, anatomy = {}, {}
    for i, (name, col, target) in enumerate(zip(NAMES, cols, fd)):
        v = np.array([grads[i][(slice(None), *k)]*xs[i][(0,*k)] for k in col])
        groups[name] = _compare(v, target, threshold)
        if name=="body":
            for k, u, t in zip(w.BODY_NAMES, v, target):
                anatomy[k] = dict(_compare(u,t,threshold), vjp=u.tolist(), central_fd=t.tolist())
    checks = [*groups.values(),*anatomy.values()]
    return dict(groups=groups, body=anatomy, min_cos=min(r["cos"] for r in checks),
                passed=all(r["passed"] for r in checks))


def _seal(dtype):
    xs = trajectories(1, 226)
    xs[1][:,:,17] = 0.
    xs[4][:,88:92] = 0.
    disabled = [7,11,13,14,16,17,18,19,20,21,24,25,26,28,30]
    xs[5][:,disabled] = 0.
    probe = np.random.default_rng(391).normal(size=xs[4].shape)
    _, d = _run(xs, dtype, 100, probe)
    zero = bool((d[1][:,:,17]==0).all() and (d[2]==0).all()
                and (d[4][:,88:92]==0).all() and (d[5][:,disabled]==0).all()
                and all(np.isfinite(x).all() for x in d))
    eps = 1.e-6
    pert = [np.repeat(x, 3, 0) for x in xs]
    pert[1][:,0,17] = 1.e-4+eps*np.arange(3)
    q, _ = w.ref_fdtd_v3_f64(*pert)
    right = (-3*q[0]+4*q[1]-q[2])@probe[0]/(2*eps)
    val = _run([x[:1] for x in pert], dtype, 100, probe)[1][1][0,0,17]
    err = abs(float(val-right))/max(abs(float(right)), 1.e-12)
    return dict(closed_and_dormant_zero=zero, opening_rel_error=err,
                passed=zero and err<(1.e-3 if dtype is not None else 1.e-5))


def _prop_case():
    rng = np.random.default_rng(585)
    q = rng.normal(size=(1, 4608))
    dy = rng.normal(size=(1, q.shape[1]//2))
    cols = [0,1,2,120,127,128,500,1102,1971,4190,4606,4607]
    p = PROP[None]
    eps = 1.e-5
    qs, ps = (np.repeat(x, 2*(len(cols)+p.size), 0) for x in (q,p))
    for j,k in enumerate(cols):
        qs[2*j:2*j+2,k] += [eps,-eps]
    for i in range(p.size):
        j = len(cols)+i
        ps[2*j:2*j+2,i] *= [1+eps,1-eps]
    audio, _ = w.ref_propagate_48k_f64(qs, ps)
    fd = ((audio[::2]-audio[1::2])@dy[0])/(2*eps)
    return q, p, dy, cols, fd


def _prop_grad(dtype, case, threshold):
    q,p,dy,cols,fd = case
    if dtype is None:
        _, (dq, dp) = w.ref_propagate_48k_f64(q,p,dy)
    else:
        x,params = [torch.tensor(a, device="cuda", dtype=dtype, requires_grad=True) for a in (q,p)]
        y = w.radiate_and_propagate_48k(x, params)
        grads = torch.autograd.grad(y, (x,params), torch.as_tensor(dy,device="cuda",dtype=dtype))
        dq, dp = [g.double().cpu().numpy() for g in grads]
    source = _compare(dq[0,cols], fd[:len(cols)], threshold)
    v, target = dp[0]*p[0], fd[len(cols):]
    params = _compare(v, target, threshold)
    errors = {n: float(abs(a-b)/max(abs(b),1.e-12)) for n,a,b in zip(w.PROP_NAMES,v,target)}
    return dict(Q=source, controls=params, per_control_error=errors,
                passed=source["passed"] and params["passed"] and
                max(errors.values()) < (1.e-4 if dtype is None else .02))


def gradcheck_gate(cuda):
    case = _grad_case()
    probes = np.vstack((case[1],np.random.default_rng(492).normal(size=case[1].shape)))
    fd, prop = _fd(case[0], probes, case[2]), _prop_case()
    reports = {}
    for dtype in ([None,torch.float64,torch.float32] if cuda else [None]):
        threshold = .999999 if dtype is None else .999
        name = "numpy" if dtype is None else str(dtype)
        tract = _tract_grad(dtype, case, probes, fd, threshold)
        seal = _seal(dtype)
        mic = _prop_grad(dtype, prop, threshold)
        reports[name] = dict(tract=tract, seal=seal, propagation=mic,
                             passed=all(x["passed"] for x in (tract, seal, mic)))
    return dict(results=reports, passed=all(x["passed"] for x in reports.values()))


def parity_gate():
    xs = trajectories()
    reports = {}
    for dtype, tol in ((torch.float32,1.e-3),(torch.float64,1.e-11)):
        # Match the numerical input to both solvers before measuring error.
        same = tuple(x.astype(np.float32) for x in xs) if dtype==torch.float32 else xs
        ref, _ = w.ref_fdtd_v3_f64(*same)
        q, _ = _torch_run(same, dtype, 100)
        source = ref.astype(np.float32) if dtype==torch.float32 else ref
        y, _ = w.ref_propagate_48k_f64(source, PROP)
        z = w.radiate_and_propagate_48k(torch.tensor(source, device="cuda", dtype=dtype),
                                        PROP).cpu().double().numpy()
        errors = {name: _rel(a,b) for name,a,b in zip(CASES,q,ref)}
        errors["propagation"] = _rel(z,y)
        reports[str(dtype)] = dict(relative_l2=errors, threshold=tol,
                                   passed=all(err<tol for err in errors.values()))
    return dict(results=reports, passed=all(x["passed"] for x in reports.values()))


def _resources():
    raw = w._extension().resources()
    stats = {}
    for j,name in enumerate(("fp32_forward","fp32_backward","fp64_forward","fp64_backward")):
        k,tile,size = w.FP32 if j<2 else w.FP64
        static,local,regs = raw[3*j:3*j+3]
        dyn = w.shared_bytes(k,tile,size)-size*w.SCRATCH if j%2 else 0
        stats[name] = dict(static_bytes=static,dynamic_bytes=dyn,total_bytes=static+dyn,
                           local_bytes_per_thread=local,registers_per_thread=regs,
                           passed=static+dyn<65536 and static==w.SCRATCH*size and (j>=2 or local==0))
    return stats


def throughput_gate():
    b, steps = 64, 19200
    reports = {}
    xs = trajectories(b,steps)
    for dtype, params in ((torch.float32,w.FP32), (torch.float64,w.FP64)):
        inputs = [torch.tensor(x,device="cuda",dtype=dtype,requires_grad=i<7) for i,x in enumerate(xs)]
        tract = w.DiffMultiOrganTractV3()
        probe = torch.cos(torch.arange(steps,device="cuda",dtype=dtype)*.03).repeat(b,1)/steps
        def run():
            q = tract(*inputs)
            return q, *torch.autograd.grad(q, inputs[:7], probe)
        run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        repeats = 5 if dtype == torch.float32 else 2
        start.record()
        for _ in range(repeats):
            result = run()
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)/repeats
        finite = all(bool(torch.isfinite(x).all()) for x in result)
        reports[str(dtype)] = dict(batch=b, steps=steps, repeats=repeats, checkpoint_every=params[0],
            tile=params[1], forward_backward_ms=ms, aggregate_realtime_factor=1000*b*steps/(FS*ms),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), passed=finite)
    stats = _resources()
    return dict(gpu=torch.cuda.get_device_name(), resources=stats, results=reports,
                passed=all(v["passed"] for v in [*reports.values(),*stats.values()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("numpy","cuda"), default="cuda")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cuda = args.device == "cuda"
    if cuda and (torch is None or not torch.cuda.is_available()):
        ap.error("CUDA verification requires CUDA-enabled PyTorch and nvcc")
    if cuda:
        torch.backends.cudnn.allow_tf32 = False
    layout = {}
    for key,params in (("fp32",w.FP32),("fp64",w.FP64)):
        k,tile,size = params
        assert w.shared_bytes(*params)<65536
        layout[key] = dict(K=k,tile=tile,static=w.SCRATCH*size,plane=w.PLANE*size,
                           total=w.shared_bytes(*params))
    result = dict(device=args.device, layout=layout)
    gates = {"physics":physics_gate,"gradcheck":lambda:gradcheck_gate(cuda)}
    if cuda:
        gates.update(parity=parity_gate,throughput=throughput_gate)
    for name, gate in gates.items():
        start = time.monotonic()
        result[name] = gate()
        status = "PASS" if result[name]["passed"] else "FAIL"
        print(f"{name} {status} ({time.monotonic()-start:.2f}s)",flush=True)
        if name=="gradcheck":
            for backend, row in result[name]["results"].items():
                mic = row["propagation"]
                print(f"  {backend} min tract/body cos={row['tract']['min_cos']:.12g} "
                      f"propagation Q={mic['Q']['cos']:.12g} params={mic['controls']['cos']:.12g}")
        if name in ("parity","throughput") or status=="FAIL":
            print(json.dumps(result[name],allow_nan=False))
    result["passed"] = all(result[n]["passed"] for n in gates)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

