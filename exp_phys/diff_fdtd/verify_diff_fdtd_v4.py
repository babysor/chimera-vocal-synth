#!/usr/bin/env python3
"""Physics, analytic adjoint, parity and throughput gates for the v4 airway."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import waveguide_v4_cuda as w
else:
    import waveguide_v4_cuda as w

torch = w.torch
FS, H, RHO, C, PI = w.FS, w.H, w.RHO, w.C, w.PI
GRIDS = (w.MALE,w.FEMALE)
MOD0 = (.13916,.105)
NAMES = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet")
OPTIONAL = ("ph_len","or_len","art","A_vol","A_min","sheen_ctrl")
CASES = ("vowel", "nasal", "stop", "sibilant", "variable_L_cm")
PROP = np.array([73., .29, 253., 930., -.8, 1.7, 14500., .16, .34])


def _body(topo=w.MALE):
    b = w.neutral_body_v4(topo.name)
    b[[11, 12, 13, 14, 17, 18, 19, 25, 28, 29, 30, 31]] = (
        60., 1.87, 1.35, 1.14, .12, .19, .16, .42, 4.e-5, 850., .23, 2500.)
    b[32:47] = [1.29,1.21,1.14,.56,.82,.75,1.32,.105,.143,1780.,1.24,.85,.8,.84,42.]
    return b


def _geom(c, a, g, ag=.12, av=.24):
    A = c["area"].copy()
    t = c["_topo"]
    A[:, :t.po] = a
    op = np.ones((len(A),t.E))
    op[:, :t.lip] = g
    ap = c["ap"].copy()
    ap[:, 1:3] = ag, av
    ctrl = np.tile([0.,0.,11.35,1.,15.6,.05,.08,.7,.04,.5,1.,0.,.12],(len(A),1))
    return dict(A=A,g=op,ap=ap,ctrl=ctrl,dx=c["dx"].copy(),ps=np.zeros((len(A),1)),xi=np.zeros((len(A),5)))


def _area(c, geo):
    L,R = c["_topo"].left,c["_topo"].right
    dx, A = geo["dx"], np.maximum(geo["A"],1.e-6)
    return c["link"]*geo["g"]*(dx[:, L]+dx[:, R])/(dx[:, L]/A[:, L]+dx[:, R]/A[:, R])


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a+b), where=b!=0)


def _mapped(c, s, old, new):
    L,R = c["_topo"].left,c["_topo"].right
    def remap(v, a, b):
        return _ratio(2*v*a, a+b)*(b>0)
    t = s.copy()
    def vol(g):
        return _area(c,g)*(g["dx"][:,L]+g["dx"][:,R])
    t["v"] = remap(s["v"],vol(old),vol(new))
    t["vp"] = remap(s["vp"], old["ap"], new["ap"])
    t["p"] = s["p"]*(np.maximum(old["A"],.02)*old["dx"])/(np.maximum(new["A"],.02)*new["dx"])
    t["j"] = s["j"]*np.minimum(1., np.sqrt(np.maximum(new["A"],1.e-4)/np.maximum(old["A"],1.e-4)))
    return t


def _sum(a):
    return a.sum(1)


def _energy(c, g, s):
    """Discrete staggered H. Velocity/pressure cross term has a plus sign
    for a tail-minus-head pressure difference. Radiation observers do no work.
    """
    dx, A, p, v, ap = g["dx"], g["A"], s["p"], s["v"], g["ap"]
    t = c["_topo"]
    L,R,PL,PR = t.left,t.right,t.pl,t.pr
    surf = 2*np.sqrt(PI*np.maximum(A,.02))*t.perim*dx
    ell = .5*(dx[:, L]+dx[:, R])
    pmass = RHO*(c["plen"]+.5*ap*w._PORT["half"]*(
        (1-w._PORT["lung"])*dx[:, PL]/A[:, PL]+dx[:, PR]/A[:, PR]))
    lr = 8*RHO*c["baf"]/(3*PI**1.5*np.sqrt(np.maximum(A,1.e-4)*np.where(t.node["rad"], t.node["rad"], 1.)))
    stores = dict(
        pressure=_sum(np.maximum(A,.02)*dx/w.BULK*p*p),
        series=_sum(_area(c, g)*v*(RHO*ell*v+H*(p[:, L]-p[:, R]))),
        visc=_sum(H*_ratio(c["vh"], c["va"])*s["x"]**2),
        ports=_sum(pmass*ap*s["vp"]**2),
        lung=_sum(H*_ratio(c["rex"], c["la"])*s["lungmem"]**2),
        wall=_sum(surf*(.5*H*c["mi"]*s["w"]**2+c["kw"]*s["y"]**2)),
        mucosa=_sum(surf*c["mu"]*(.5*H*c["ui"]*s["mw"]**2+c["uk"]*s["my"]**2)),
        thermal=_sum(H*surf*t.node["hot"]*_ratio(c["th"], c["ah"])*s["t1"]**2),
        thermal_lo=_sum(H*surf*t.node["hot"]*_ratio(c["tl"], c["al"])*s["t2"]**2),
        radiation=_sum(lr*s["j"]**2),
        **{k:2*_sum(s[k]) for k in STORES})
    return .5*sum(stores.values()),stores


# Filter histories shape white draws only. They cannot power the network.
STORES = ("energy","se","burst","ae","gf")


def _dissipation(c, g, s, sn, applied):
    """Independent integrated dissipation at fixed coefficients after remap."""
    dx, A, ap, a = g["dx"], g["A"], g["ap"], _area(c, g)
    mid = lambda k: .5*(s[k]+sn[k])
    p, v, u = mid("p"), mid("v"), mid("vp")
    t = c["_topo"]
    L,R,PL,PR = t.left,t.right,t.pl,t.pr
    surf = 2*np.sqrt(PI*np.maximum(A,.02))*t.perim*dx
    wr = 1/c["wi"]-c["mi"]-.5*H*c["kw"]
    mr = _ratio(1., c["uw"])-c["ui"]-.5*H*c["uk"]
    node = _sum(surf*(wr*mid("w")**2+c["mu"]*mr*mid("mw")**2))
    for key, r, alpha in (("t1","th","ah"),("t2","tl","al")):
        node += _sum(surf*t.node["hot"]*c[r]*(1-.5*c[alpha])*(p-s[key])**2)
    node += _sum((9*PI**2/(128*RHO*C))*t.node["rad"]*A*p*p)
    safe = np.where(ap>0, ap, 1.)
    loss = np.where(c["slit"]>0, 12*w.MU*c["plen"]*c["slit"]**2/safe**2,
                    2*w.VIS*c["plen"]/np.sqrt(safe))
    expansion = np.maximum(0., 1-ap/np.where(u>0, A[:,PR], A[:,PL]))
    k = .5*RHO*(w._PORT["kin"]+w._PORT["ex"]*expansion**2)
    port = _sum(ap*u*u*(loss+k*abs(u))+(c["rac"]-c["rex"])*(ap*u)**2
                +c["rex"]*(1-.5*c["la"])*(ap*u-s["lungmem"])**2)
    r = w.VIS*dx*t.vper/A**1.5
    r = r[:, L]+r[:, R]
    flow = a*v
    series = _sum(r*flow**2+c["vh"]*(1-.5*c["va"])*(np.sqrt(r)*flow-s["x"])**2*(a>0))
    series += _sum(.5*_ratio(c["vh"], c["va"])*s["x"]**2*(a==0))
    diff = a*(1/A[:, L]-1/A[:, R])
    k = .5*RHO*((1-g["g"])**2+np.where(v*diff>0, 1., .1)*diff**2)
    series += _sum(k*a*abs(v)**3)
    series -= _sum(applied*flow)
    delta = sum(_sum(sn[k]-s[k]) for k in STORES)
    return H*(node+port+series)-delta


def _geometry_test(topo=w.MALE):
    rng = np.random.default_rng(492)
    cell = topo.ph+8
    body = np.tile(_body(topo), (3,1))
    body[0,36:38] = 0.  # include the p3 NoiseSpec path in the same energy audit
    body[:, 0], body[:, 1] = [15.,17.1,20.], [.46,.51,.56]
    c = w._unpack(w._fixed(body,topo),topo)
    a = rng.uniform(.5, 3., (3,topo.po))
    a[:, cell] = .32
    a[:,cell+3:cell+5] = [.12,.22]
    g = np.ones((3,topo.lip))
    geo = _geom(c, a, g)
    s = w._zero(3,topo)
    scales = dict(p=600., w=.08, y=5.e-5, v=90., x=3., mw=.05, my=.00002,
                  j=70., vp=80., lungmem=20., t1=140., t2=210., energy=.01,
                  bp=.04, lp=.04, slit_lp=.04, se=.001, burst=.002, decay=.004,
                  ae=.001, gf=.002, gu=119., oa=.12, ou=250.)
    for name, scale in scales.items():
        n = topo.layout[name]
        slots = w._slots(name,n,topo)
        s[name][:,slots] = rng.normal(size=(3,n))*scale if name not in (*STORES,"decay","oa","ou","gu") else scale
    initial, stores = _energy(c, geo, s)
    assert all(np.all(v>0) for v in stores.values())
    peak, last = -np.inf, initial
    for t in range(768):
        geo["xi"] = rng.uniform(-1, 1, (3,5))
        s, _, _ = w._step(c, s, geo, geo)
        current, _ = _energy(c, geo, s)
        peak = max(peak, float(np.max(current-last)))
        last = current
    body[:,47:] = MOD0
    c = w._unpack(w._fixed(body,topo),topo)
    old = _geom(c, a, g, 0., 0.)
    s = w._zero(3,topo)
    balance, leakage, release, trapped, burst = 0., 0., 0., 0., 0.
    for t in range(300):
        g[:,cell-1:cell+1] = np.clip(max(1-t/20, (t-128)/24), 0., 1.)
        area = a.copy()
        area[:,cell] *= 1-.025*np.clip((t-40)/60, 0., 1.)
        area[:,1] += .01*np.clip((t-40)/60,0.,1.)
        geo = _geom(c, area, g, 0., 0.)
        geo["xi"] = rng.uniform(-1, 1, (3,5))
        geo["dx"][:,cell] *= 1.-.002*np.clip((t-40)/60,0.,1.)
        if t==21:  # Start the sealed interval charged, without wall pumping.
            s["p"][:,cell] = 8000.
        mapped = _mapped(c, s, old, geo)
        sn, q, tape = w._step(c, s, old, geo)
        before = _energy(c, geo, mapped)[0]
        after = _energy(c, geo, sn)[0]
        # Only the pocket can be sealed in this fixture.
        closed = 1.-np.minimum(1.,np.maximum(g[:,cell-1],g[:,cell])/.15)
        pm = .5*(sn["p"]+mapped["p"])
        volume = geo["dx"]*np.maximum(geo["A"],.02)
        seal = H*closed*(2*FS/w.BULK)*volume[:,cell]*.01*pm[:,cell]**2
        # Account for work at the moving source and the two shunt terminals
        # independently of the base solve. Rust draws endpoint velocity.
        gate = np.clip((geo["A"]/c["k2"]-.16)/.29,0.,1.)
        sc = volume*gate**2*(3-2*gate)
        sc[:,cell] *= 1-closed
        load = sn["vs2"].copy()
        for j,(gain,cv,spring) in enumerate(w.RLC):
            v,y = s[f"r{j}v"],s[f"r{j}y"]
            veq = gain*(mapped["p"]-cv*v-2*spring*y)
            load += sc*c[f"b{2+j}"]*(gain*sn["p"]+veq)
        residual = after-before+H*_sum(pm*load)+seal+_dissipation(c, geo, mapped, sn, tape[-1])
        if not np.isfinite(q).all() or not np.isfinite(residual).all():
            raise FloatingPointError("moving geometry diverged")
        balance = max(balance, float(abs(residual).max()))
        if 20 <= t <= 128:
            leakage = max(leakage, float(abs(sn["v"][:,cell-1:cell+1]).max()),
                          float(abs(sn["p"][:,cell+1:topo.po]).max()))
        if t == 128:
            trapped = float(sn["p"][:,cell].min())
        if t>128:
            burst = max(burst,float(sn["burst"].sum(1).max()))
            release = max(release, float(abs(_area(c, geo)[:,cell]*sn["v"][:,cell]).max()))
        old, s = geo, sn
    return dict(fixed_steps=768, stores=list(stores), max_delta_H=peak,
                final_over_initial=(last/initial).tolist(), max_moving_balance_residual=balance,
                sealed_leakage=leakage, trapped_pressure=trapped, release_flow=release, peak_burst_energy=burst,
                passed=bool(peak<=0 and balance<=1.e-11 and leakage==0 and 0<abs(trapped)<8000
                            and release>0 and burst>0 and np.all(last<initial)))


def _stop_seal(topo=w.MALE):
    """Expand a pressurized oral stop from cells 3–5 to 2–5."""
    c = w._unpack(w._fixed(_body(topo)[None],topo),topo)
    start = topo.ph+2
    geo = _geom(c,1.5,1.,av=0.)
    geo["ps"][:] = 8000.
    geo["A"][:,start:start+4] = .04
    geo["g"][:,start:start+4] = 0.
    s,energy,trace = w._zero(1,topo),0.,[]
    for t in range(384):
        old = geo
        if t==192:
            geo = dict(old,g=old["g"].copy())
            geo["g"][:,start-1] = 0.
        sn,q,_ = w._step(c,s,old,geo)
        drive = H*8000.*geo["ap"][0,0]*.5*(s["vp"][0,0]+sn["vp"][0,0])
        after = _energy(c,geo,sn)[0][0]
        trace.append((abs(q[0]),abs(sn["p"]).max(),after-energy-drive))
        s,energy = sn,after
    q,p,delta = np.asarray(trace).T
    before,after = q.reshape(2,-1).max(1)
    lip = topo.lip
    geo = _geom(c,1.5,1.,ag=0.,av=0.)
    geo["A"][:,lip] = 0.
    geo["g"][:,lip-1] = 0.
    s = w._zero(1,topo)
    s["p"][:,lip],s["j"][:,lip] = 8000.,12.
    sn,rad,_ = w._step(c,s,geo,geo)
    decay = float(sn["p"][0,lip]/8000.)
    lip_ok = (abs(decay-.99/1.01)<1.e-14 and rad[0]==sn["j"][0,lip]
              and abs(rad[0]-12*w.RAD_CLOSED_DECAY)<1.e-13 and sn["v"][0,lip-1]==0.)
    return dict(lip_pressure_ratio=decay,lip_flow=float(rad[0]),lip_passed=bool(lip_ok),peak_q_before=before,peak_q_after=after,peak_pressure=p.max(),max_delta_H=delta.max(),
                passed=bool(lip_ok and np.isfinite(trace).all() and 0<after<=before and p.max()<2*8000.
                            and delta.max()<=0.))


def _closed_port(topo):
    c = w._unpack(w._fixed(_body(topo)[None],topo),topo)
    geo = _geom(c,1.5,1.)
    s = w._zero(1,topo)
    # Nonzero velocity on every port. Include the glottis (right end),
    # velum and all five side attachments to the tract (left ends).
    s["vp"][:] = 3.
    baseline = w._step(c,s,geo,geo)[0]["vp"][0]
    sealed = dict(geo,A=geo["A"].copy(),g=geo["g"].copy())
    for i in [0,*topo.pl[2:8]]:
        sealed["A"][:,i] = 0.
        sealed["g"][:,max(0,i-1):i+1] = 0.
    sn,_,tape = w._step(c,s,geo,sealed)
    flow = w._port.run(tape[2])["portflow"][0]
    return dict(open_v=baseline[1:8].tolist(),sealed_flow=flow[1:8].tolist(),
                passed=bool(np.all(baseline[1:8]!=0.) and not flow[1:8].any()
                            and not sn["vp"][0,1:8].any() and np.all(flow[[0,8,9]]!=0.)))


def _mod0_damping():
    """Compare driving-point pressure energy at each shunt's resonance."""
    t = w.FEMALE
    bodies = np.tile(_body(t),(4,1))
    bodies[0,47],bodies[2,48] = MOD0
    c = w._unpack(w._fixed(bodies,t),t)
    geo = _geom(c,1.5,1.,ag=0.,av=0.)
    s = w._zero(4,t)
    rows = np.arange(4)
    sites = t.ph+np.array([0,0,8,8])
    s["p"][rows,sites] = .01
    p = np.empty((4,4096))
    for i in range(p.shape[1]):
        p[:,i] = s["p"][rows,sites]
        s,_,_ = w._step(c,s,geo,geo)
    omega = 2*PI*np.repeat([1760.,2950.],2)*H
    energy = abs((p*np.exp(-1j*omega[:,None]*np.arange(p.shape[1]))).sum(1))**2
    ratio = energy[::2]/energy[1::2]
    return dict(hz=[1760,2950],energy_ratio=ratio.tolist(),
                passed=bool(np.all((ratio>0.)&(ratio<1.))))


def _notches():
    # Matched small-signal drives at each attachment, once with that branch
    # open, once with its neck shut. Compare local acoustic driving impedance.
    spec = [("fossae", 5, 13, 2000, 8400), ("fossa2", 5, 14, 2000, 10000),
            ("vallecula", 9, 16, 2500, 8500),
            ("ventricle", 1, 17, 2500, 9500), ("sublingual", 30, 18, 1500, 6500),
            ("buccal", 25, 19, 1000, 4800), ("maxillary", 46, 20, 370, 1100),
            ("sphenoid", 40, 21, 450, 1600)]
    # Include a matched pair of uniform tubes in the same impulse batch.
    # Only the two per-frame lengths differ. Use a closed velum and dummy
    # necks so the third axial mode cannot swap with a side cavity.
    b = np.tile(_body(), (2*len(spec)+2, 1))
    b[-2:,[13,16,17,18,19]] = 0.
    nodes = np.r_[np.repeat([r[1] for r in spec],2),0,0]
    rows = np.arange(len(b))
    for i, (_, _, column, _, _) in enumerate(spec):
        if column==14:
            # Match the primary branch before switching off the second.
            b[2*i+1,12] *= b[2*i+1,14]
            b[2*i+1,13] *= .5
        b[2*i+1, column] = 0.
    c = w._unpack(w._fixed(b))
    geo = _geom(c, 2.1, 1., 0., .30)
    lengths = np.array([16.,18.])
    geo["dx"][-2:,:36] = lengths[:,None]/36
    geo["ap"][-2:,2] = 0.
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
    peaks = []
    for row,length in zip(z[-2:],lengths):
        f3 = 5*C/(4*length)
        band = np.flatnonzero((f>.85*f3)&(f<1.15*f3))
        peaks.append(float(f[band[row[band].argmax()]]))
    shift = peaks[1]-peaks[0]
    return dict(branches=report,uniform_lengths_cm=lengths.tolist(),F3_hz=peaks,
                shift_hz=shift,passed=shift<0 and all(x["passed"] for x in report.values()))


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
    result = dict(mod0_mode=_mod0_damping(), notches=_notches(), sources=_source_gate(),
                  broadband=_broadband_gate(), work=_work_gate(), propagation=_impulse())
    for t in GRIDS:
        result[t.name+"_energy"] = _geometry_test(t)
        result[t.name+"_stop_seal"] = _stop_seal(t)
        result[t.name+"_closedPortFix"] = _closed_port(t)
    result["passed"] = all(x["passed"] for x in result.values())
    return result


def trajectories(b=5, steps=2926, hz=100, topo=w.MALE):
    rng = np.random.default_rng(268)
    hop = FS//hz
    frames = (steps+hop-1)//hop
    t = np.arange(steps)/FS
    a = np.linspace(0., 1., 36)
    f = np.arange(frames)[:,None]/frames
    A = np.broadcast_to(2.1+.93*np.cos(2*PI*(a+f*.07))+.21*np.sin(5*PI*a),
                        (b,frames,36)).copy()
    g = np.ones((b,frames,35))
    av = np.zeros((b,frames))
    ps = np.full((b,frames), 7800.)
    ag = np.empty((b,steps))
    body = np.tile(_body(topo), (b,1))
    if topo is w.FEMALE:
        body[:,47:] = MOD0
    jet = np.zeros_like(g)
    xi = np.tanh(rng.normal(size=(b,steps,5)))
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
            A[i,:,29] = .085
            ag[i] = .31
            jet[i,:,27:31] = [.05,.35,.55,.05]
        elif case == 4:
            body[i,0:2] = [14.65,.49]
            body[i,8:10] = [.20,1.12]
            av[i] = .1
    return A,g,av,ps,ag,body,jet,xi


def _grad_case(topo=w.MALE):
    xs = trajectories(1, 554, 750, topo)
    A,g,av,ps,ag,body,jet,xi = xs
    rng = np.random.default_rng(239)
    g[:] = rng.uniform(.84,.99,g.shape)
    g[0,:,29] = [.42,.62,.56,.64,.52]
    A[0,:,29] = [.060,.071,.086,.075,.067]
    av[0] = [.18,.31,.29,.23,.21]
    ps[0] = [7400.,8000.,7700.,7400.,7300.]
    ag += .155
    A[:,:,30] = .143
    ps *= 1.46
    av *= .35
    # Select left face, velum, right face around the packed junction.
    g[0,:2,[topo.ph-3,topo.ph-2,17,18]] = np.array([.075,.03,.05,.08])[:,None]
    av[0,:2] = [.004,.005]
    g[:,:,29] += .18
    g[0,:2,24] = 0.  # sealed pocket then release under pressure
    # Probe both shunts and stay within the smooth alveolar transition.
    body[:,2] = .954 if topo is w.MALE else .9
    body[:,47:] = MOD0
    jet[:,:,18:18+topo.ol] = .001
    jet[:,:,29:31] += [.80,.20]
    teeth = 15.21 if topo is w.MALE else 14.6
    art = np.tile([teeth,.22,.19,.45,.14,.6,.83],(1,5,1))
    xs = (*xs,None,None,art)
    cols = ([(i,j) for i in (0,2,4) for j in (0,5,topo.ph-2,topo.ph-1,26,31)],
            [(i,j) for i in (0,2) for j in (0,topo.ph-3,17,18,25,26,30)],
            [(i,) for i in range(5)], [(i,) for i in range(5)],
            [(i,) for i in (0,3,9,15,16,99,100,127,128,201,350,492)],
            [(i,) for i in range(w.BODY_DIM)],
            [(i,j) for i in (1,3) for j in (18,23,25,26,29,30)])
    return xs, rng.normal(size=(1, ag.shape[1])), cols


def _fd(xs, probes, cols):
    # Batch all independent central differences. Probe the same Jacobian
    # with two independent cotangents so every body component gets a cosine.
    pairs = [(i,ix) for i,group in enumerate(cols) for ix in group]
    inp = [None if x is None else np.repeat(x,len(pairs)*2,axis=0) for x in xs]
    eps = 2.e-6
    for j,(i,ix) in enumerate(pairs):
        inp[i][(2*j,*ix)] *= 1+eps
        inp[i][(2*j+1,*ix)] *= 1-eps
    q, _ = w.ref_fdtd_v4_f64(*inp[:8],frame_hz=750,art=inp[10])
    fd = ((q[::2]-q[1::2])@probes.T)/(2*eps)
    return np.split(fd, np.cumsum(list(map(len,cols)))[:-1])


def _torch_run(xs, dtype, hz, probe=None):
    raw = [None if x is None else torch.as_tensor(x, device="cuda", dtype=dtype).requires_grad_(probe is not None and i!=7)
           for i,x in enumerate(xs)]
    q = w.DiffMultiOrganTractV4(frame_hz=hz)(*raw[:8],**dict(zip(OPTIONAL,raw[8:])))
    grad = None
    if probe is not None:
        grad = torch.autograd.grad(q, [x for x in raw if x is not None and x.requires_grad], torch.as_tensor(probe, device=q.device,dtype=dtype))
        grad = tuple(x.detach().cpu().double().numpy() for x in grad)
    return q.detach().cpu().double().numpy(), grad


def _run(xs, dtype, hz, probe=None):
    if dtype is None:
        kwargs = dict(zip(OPTIONAL,xs[8:]))
        return w.ref_fdtd_v4_f64(*xs[:8],frame_hz=hz,grad_output=probe,**kwargs)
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
    raw = tuple(None if x is None else np.repeat(x,len(probes),axis=0) for x in xs)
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


def _seal(dtype,topo):
    xs = trajectories(1, 226,topo=topo)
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
    q, _ = w.ref_fdtd_v4_f64(*pert)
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
    reports = {}
    prop = _prop_case()
    dtypes = [None,torch.float64,torch.float32] if cuda else [None]
    mic = {dt:_prop_grad(dt,prop,.999999 if dt is None else .999) for dt in dtypes}
    for t in GRIDS:
        case = _grad_case(t)
        probes = np.vstack((case[1],np.random.default_rng(492).normal(size=case[1].shape)))
        fd = _fd(case[0],probes,case[2])
        for dtype in dtypes:
            name = t.name+"_"+("numpy" if dtype is None else str(dtype))
            tract = _tract_grad(dtype,case,probes,fd,.999999 if dtype is None else .999)
            seal = _seal(dtype,t)
            reports[name] = dict(tract=tract,seal=seal,propagation=mic[dtype],
                                 passed=all(x["passed"] for x in (tract,seal,mic[dtype])))
    return dict(results=reports, passed=all(x["passed"] for x in reports.values()))


def _mixed_dispatch(dtype):
    # Interleave both grids. Compare outputs and every differentiable input
    # against the same rows rendered in homogeneous batches.
    rows = [np.array([1,3]),np.array([0,2])]
    sets = [trajectories(2,185,750,t) for t in GRIDS]
    sets[1][6][:,:,31:33] = [.4,.6]
    sets[1][0][:,:,29] = .017
    xs = tuple(np.concatenate(x)[[2,0,3,1]] for x in zip(*sets))
    probe = np.random.default_rng(214).normal(size=xs[4].shape)
    q,grads = _run(xs,dtype,750,probe)
    errors = []
    for idx,group in zip(rows,sets):
        y,bars = _run(group,dtype,750,probe[idx])
        errors.extend(_rel(a[idx],b) for a,b in zip((q,*grads),(y,*bars)))
    pad_zero = all(not grads[j][rows[1]][...,cols].any() for j,cols in (
        (0,[15,16,17,34,35]),(1,[14,15,16,33,34]),(6,[*range(18),33,34])))
    tol = 1.e-5 if dtype is not None and dtype==torch.float32 else 1.e-12
    return dict(max_relative_l2=max(errors),unused_grads_zero=pad_zero,
                passed=bool(pad_zero and all(x<tol for x in errors)))


def parity_gate():
    reports = {}
    for dtype, tol in ((torch.float32,1.e-3),(torch.float64,1.e-11)):
        for t in GRIDS:
            xs = trajectories(topo=t)
            # Include a truly sealed lip and a narrow, open fricative.
            xs[0][2,:2,18+t.ol] = 0.
            xs[1][2,:2,17+t.ol] = 0.
            xs[0][3,:,29] = .017
            same = tuple(x.astype(np.float32) for x in xs) if dtype==torch.float32 else xs
            ref, _ = w.ref_fdtd_v4_f64(*same)
            q, _ = _torch_run(same,dtype,100)
            source = ref.astype(np.float32) if dtype==torch.float32 else ref
            y, _ = w.ref_propagate_48k_f64(source,PROP)
            z = w.radiate_and_propagate_48k(torch.tensor(source,device="cuda",dtype=dtype),
                                           PROP).cpu().double().numpy()
            errors = {name:_rel(a,b) for name,a,b in zip(CASES,q,ref)}
            errors["propagation"] = _rel(z,y)
            reports[t.name+"_"+str(dtype)] = dict(relative_l2=errors,threshold=tol,
                                                    passed=all(err<tol for err in errors.values()))
        reports["mixed_"+str(dtype)] = _mixed_dispatch(dtype)
    return dict(results=reports, passed=all(x["passed"] for x in reports.values()))


def _resources():
    raw = w._extension().resources()
    stats = {}
    for i,t in enumerate(GRIDS):
        for j,name in enumerate(("fp32_forward","fp32_backward","fp64_forward","fp64_backward")):
            k,tile,size = w.FP32 if j<2 else w.FP64
            pos = 3*(4*i+j)
            static,local,regs = raw[pos:pos+3]
            dyn = w.shared_bytes(k,tile,size,t)-size*t.SCRATCH if j%2 else 0
            stats[t.name+"_"+name] = dict(static_bytes=static,dynamic_bytes=dyn,total_bytes=static+dyn,
                local_bytes_per_thread=local,registers_per_thread=regs,
                passed=static+dyn<w.SHARED_LIMIT and static==t.SCRATCH*size and regs<=255 and (j>=2 or local==0))
    for key in ("male_fp32_backward","female_fp32_backward"):
        assert stats[key]["local_bytes_per_thread"]==0, f"{key} register spill: {stats[key]}"
    return stats


def _throughput(topo):
    b, steps = 64, 19200
    reports = {}
    xs = trajectories(b,steps,topo=topo)
    for dtype, params in ((torch.float32,w.FP32), (torch.float64,w.FP64)):
        inputs = [torch.tensor(x,device="cuda",dtype=dtype,requires_grad=i<7) for i,x in enumerate(xs)]
        tract = w.DiffMultiOrganTractV4()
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
        reports[topo.name+"_"+str(dtype)] = dict(batch=b, steps=steps, repeats=repeats, checkpoint_every=params[0],
            tile=params[1], forward_backward_ms=ms, aggregate_realtime_factor=1000*b*steps/(FS*ms),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), passed=finite)
    return reports


def throughput_gate():
    stats = _resources()
    reports = {key:r for t in GRIDS for key,r in _throughput(t).items()}
    return dict(gpu=torch.cuda.get_device_name(), resources=stats, results=reports,
                passed=all(v["passed"] for v in [*reports.values(),*stats.values()]))


def _broadband_gate():
    """Independent first tick of Rust NoiseSpec, including a PTK and a female /s/."""
    x = {k:np.zeros((3,1)) for k in w._jet.names}
    for k,v in dict(level=1.,oral_len=17,pos=11.2,teeth=15.6,abd=.11,dx=.45,area=.18,u=305.,
                    jscale=1.,minimum=.12,band=1.,tooth=4.e-6,constr=3.e-6,boost=1.,voiced=1.,
                    white=.68,dental_white=-.44,harvested=.01).items():
        x[k].fill(v)
    x["ptk"][1] = 1.
    x["jscale"][2] = .9
    y = w._jet.run(x)
    a_jet = .18
    re = 2*305.*RHO/(w.MU*math.sqrt(PI*a_jet))
    excess = re**2-1800.**2
    factor = excess/(1+excess/(12000.**2-1800.**2))
    def filt(draw,hi,lo):
        poles = 2 if hi>=3000 else 4
        pole = lo if poles==2 else lo*1.48
        return draw*math.exp(-2*PI*H*hi)*(1-math.exp(-2*PI*H*pole))**poles
    expected = []
    for burst,alv in ((0,0),(1,0),(0,1)):
        top = min(10800+600*alv,305./a_jet/(2*math.sqrt(a_jet/PI))*(1+.35*alv))
        hp = 1200+2200*alv
        spread = math.sqrt(5000/max(hp,top))*math.sqrt(10500/max(4500,top))
        expected.append([3.e-6*(1+2*burst)*(1-.8*alv)*filt(.68,350+200*burst,2600+1600*burst),
                         4.e-6*spread*(1+.65*alv)*(1+burst)*filt(-.44,hp,top)])
    err = float(np.max(abs(np.hstack([y["sr"],y["tr"]])-factor*np.array(expected))))
    # A positive minimum cannot reopen a sealed face. A missing minimum
    # uses branch area for both gap and jet (Rust human_airway.rs:1986).
    sealed = w._jet.run(dict(x,area=np.array([[0.],[.0001],[.0002]])))
    legacy = w._jet.run(dict(x,area=np.full((3,1),.18),minimum=np.full((3,1),-1.)))
    # Legacy (-1) uses branch area (.18) for both gap and a_jet.
    same_18 = w._jet.run(dict(x,area=np.full((3,1),.18),minimum=np.full((3,1),.18)))
    areas = all(not sealed[k].any() and np.array_equal(legacy[k],same_18[k]) for k in ("sr","tr"))
    c = w._unpack(w._fixed(_body()[None]))
    geo = _geom(c,1.,1.)
    geo["A"][0,20:22] = [.252,.136]
    geo["g"][0,21:23] = [.3,0.]
    state,_,_ = w._step(c,w._zero(1),geo,geo)
    areas &= np.array_equal(state["oa"][0,19:23],[.252,.136,_area(c,geo)[0,21],0.])
    # Probe the new poles, pressure-work envelope and change of bandwidth.
    x["jvortex"].fill(.55)
    x["drop"].fill(55.)
    x["ptk"][1] = .6
    x["minimum"][0] = .26  # branch-limited here, minimum-limited on the other rows
    rng = np.random.default_rng(642)
    seeds = {k:rng.normal(size=(3,1)) for k in w._jet.out}
    grad = w._jet.run(x,seeds)
    ad,fd = [],[]
    for key in ("u","area","minimum","drop","band","ptk","jvortex","sl4","tl3","senv","tenv"):
        d = np.maximum(abs(x[key]),.01)*2.e-6
        a,b = (w._jet.run(dict(x,**{key:x[key]+sign*d})) for sign in (1,-1))
        ad.append(grad[key]*d)
        fd.append(sum(seeds[k]*(a[k]-b[k])*.5 for k in seeds))
    check = _compare(ad,fd,.999999)
    minimum = _compare(ad[2],fd[2],.999999)
    return dict(raw_error=err,seal_and_fallback=areas,gradcheck=check,minimum=minimum,
                passed=bool(areas and err<1.e-11 and check["passed"] and minimum["passed"]))


def _work_gate():
    """Isolate the DC work terms between the minimum draw and the cap."""
    gu = np.array([[160.],[-230.]])
    jet = dict(sr=3.,tr=-2.,sa=.16,ta=.94,budget=.1,ju=abs(gu))
    asp = dict.fromkeys(w._aspiration.names,0.)
    asp.update(gu=gu,gf=.1,ga=.12,voice=1.,onset=1.,asp=20.,wh=1.,sh_hp=.1,sh_lp=.8)
    def check(stage,x,key,store,allow,amp,load):
        y = stage.run(x)
        power = amp*(abs(gu)+amp*load/(RHO*C))
        scale = amp if stage is w._limit else 1.
        err = float(np.max(abs(y[allow]*scale-power)))
        eps = 1.e-3
        a,b = (stage.run(dict(x,**{key:x[key]+sign*eps})) for sign in (1,-1))
        ad,fd = [],[]
        for target in (store,allow):
            seeds = {k:float(k==target) for k in stage.out}
            weight = 1. if target==store else H*scale
            ad.append(weight*stage.run(x,seeds)[key])
            fd.append(weight*(a[target]-b[target])/(2*eps))
        grad = _compare(ad,fd,.999999)
        return dict(power_error=err,gradcheck=grad,passed=bool(err<1.e-11 and grad["passed"]))
    ju = check(w._limit,jet,"ju","energy","unit",5.,.94)
    flow = check(w._aspiration,asp,"gu","ae","allow",20.*.9*.8**4,.12)
    return dict(ju=ju,gu=flow,passed=ju["passed"] and flow["passed"])


def _source_gate():
    # Single-state tick in both directions, a coincident branch, silence,
    # and a request that exhausts the reservoir. Reference uses scalar Rust
    # equations rather than the generated adjoint.
    x = {k:np.zeros((5,1)) for k in w._jet_v7.names}
    for k,val in dict(level=1.,oral_len=17,pos=11.2,teeth=15.6,voice=.9,abd=.06,dx=.45,area=.12,
                      jscale=1.,band=1.,tooth=4.e-6,constr=3.e-6,boost=1.,mix=.86,
                      voiced=1.2,white=.68,jhp=.11,slit_hp=.04,slit_lp=.13,bp=.05,lp=.17).items():
        x[k].fill(val)
    x["u"][:,0] = [305.,-305.,0.,1.e-14,305.]
    x["harvested"][:,0] = [.1,.1,0.,1.e-30,1.e-10]
    y = w._jet_v7.run(x)
    inp = dict(y,sa=np.ones((5,1))*.16,ta=np.ones((5,1))*.94)
    z = w._limit.run(inp)
    h = .12/.85
    re = 305/.12*(2*.85*h/(.85+h))*RHO/w.MU
    factor = re**2/(1+re**2/1.44e8)
    def pole(v,u,f):
        a = 2*PI*f*H
        return v+a/(1+a)*(u-v)
    hp = pole(.11,.68,1200.)
    sp = pole(.04,.68,350.)
    slp = pole(.13,.68-sp,2600.)
    g = math.tan(PI*H*np.clip(.28*305/.12/h,2800.,11500.))
    band = (.05+g*(.68-hp-.17))/(1+g*(1.8+g))
    raw = np.array([slp*3.e-6,1.8*band*4.e-6])*(factor*.60)  # unity-gain SVF bandpass (k_damp=1.8)
    raw_err = float(np.max(abs(raw-[y["sr"][0,0],y["tr"][0,0]])))
    req = (abs(y["sr"])+abs(y["tr"]))**2*.94/(RHO*C)
    actual = (abs(z["slit_p"])+abs(z["teeth_p"]))**2*.94/(RHO*C)
    error = float(np.max(abs(actual-np.minimum(req,y["budget"]*FS))))
    check = dict(z,index=np.arange(17),sp=y["sp"],tp=y["tp"])
    projected = w._project.run(check)
    count = (np.abs(projected["noise"])>0).sum(1)
    adj = w._limit.run(inp,{k:np.ones_like(val) for k,val in z.items()})
    dj = w._jet_v7.run(x,{k:adj.get(k,np.ones_like(val)) for k,val in y.items()})
    finite = all(np.isfinite(a).all() for a in [*dj.values(),*adj.values()])
    distinct = bool(count[0]==4 and count[1]==2 and count[2]==count[3]==0 and
                    y["tp"][0]>y["sp"][0] and y["sp"][1]==y["tp"][1])
    # Exercise the interior of the Reynolds smoothstep rather than just
    # its saturated and dormant endpoints.
    x["u"][0,0] = 1800*.12*w.MU/RHO*(.85+h)/(2*.85*h)
    mid = w._jet_v7.run(x)
    mid_error = float(abs(mid["budget"][0,0]-.5*.86*.1))
    return dict(raw_error=raw_err,power_error=error,active_faces=count.tolist(),
        reynolds_midpoint_error=mid_error,
        finite_near_zero=finite,passed=bool(finite and distinct and mid_error<1.e-14 and raw_err<1.e-11 and error<1.e-10
        and (z["energy"]>=0).all() and req[-1,0]>actual[-1,0]>0.))


def _moving_case(topo=w.MALE):
    xs,probe,_ = _grad_case(topo)
    # A moving downstream minimum inside both smooth gates.
    xs[0][0,:,31] = [.34,.31,.29,.32,.33]
    if topo is w.FEMALE:
        # The dental projection clips at face 14. Keep the physical
        # constriction in the smooth teeth transition with these lengths.
        xs[-1][0,:,0] = 14.28
    ph = np.array([[8.68,8.69,8.71,8.70,8.705]])
    oral = np.array([[8.25,8.27,8.28,8.285,8.27]])
    return (*xs[:8],ph,oral,xs[-1]),probe


def _moving_grid(topo,cuda):
    # Explicit lengths replace L,phi. Exercise the art lanes, including the
    # effects of position on both load sampling and pressure projection.
    xs,probe = _moving_case(topo)
    # At the middle of the second interval all four knots contribute.
    c = w._unpack(w._fixed(xs[5],topo),topo)
    mid = w._sample(w._inputs(*xs,topo),c,192,128)
    expected = np.vstack(xs[8:10])[:,:4]@[1.,23.,23.,1.]/(48*np.array([topo.ph,topo.oral]))
    spline_error = float(np.max(abs(mid["dx"][0,[0,topo.ph]]-expected)))
    probes = np.vstack((probe,np.random.default_rng(74).normal(size=probe.shape)))
    repeated = tuple(np.repeat(x,2,axis=0) for x in xs)
    eps = 1.e-6
    pairs = [(8,(i,)) for i in range(5)]+[(9,(i,)) for i in range(5)]
    pairs += [(10,(f,k)) for k in range(7) for f in (1,3)]
    pairs += [(0,(i,31)) for i in range(5)]+[(5,(i,)) for i in (2,47,48)]
    vals = [np.repeat(x,len(pairs)*2,axis=0) for x in xs]
    for j,(i,key) in enumerate(pairs):
        vals[i][(2*j,*key)] += eps
        vals[i][(2*j+1,*key)] -= eps
    q,_ = _run(vals,None,750)
    fd = ((q[::2]-q[1::2])@probes.T)/(2*eps)
    names = ("ph_len","or_len",*w.ART_NAMES,"suffix_area","k","B2","B3")
    splits = [5,10,12,14,16,18,20,22,24,29,30,31]
    reports = {}
    for dtype in ([None,torch.float64,torch.float32] if cuda else [None]):
        _,grad = _run(repeated,dtype,750,probes)
        vjp = [grad[i-(i>7)][(slice(None),*key)] for i,key in pairs]
        report = {name:_compare(a,b,.999999 if dtype is None else .999)
                  for name,a,b in zip(names,np.split(np.asarray(vjp),splits),np.split(fd,splits))}
        reports["numpy" if dtype is None else str(dtype)] = dict(
            groups=report,min_cos=min(r["cos"] for r in report.values()),
            passed=all(r["passed"] for r in report.values()))
    return dict(results=reports,spline_error=spline_error,
                passed=spline_error<1.e-14 and all(r["passed"] for r in reports.values()))


def _moving_grad(cuda=False):
    reports = {t.name:_moving_grid(t,cuda) for t in GRIDS}
    return dict(results=reports,passed=all(x["passed"] for x in reports.values()))


def _aux_case():
    cases = [_moving_case(t)[0] for t in GRIDS]
    xs = tuple(np.concatenate(pair) for pair in zip(*cases))
    A = xs[0]
    # Differentiate the series, volume and minimum independently, including
    # a narrow oral slot. Use a nonconstant gain on each aspiration channel.
    f = np.arange(A.shape[1])[None,:,None]
    vol = A*(1.08+.005*f)
    amin = A*(.78-.013*f)
    sheen = np.broadcast_to((1+.07*f)*[31.,9.,93.],(*A.shape[:2],3)).copy()
    # Exercise the port ramp at a partially open glottis and a side branch.
    for r,t in enumerate(GRIDS):
        A[r,:,t.val_node] = .0068+.00015*np.arange(A.shape[1])
        vol[r,:,t.val_node] = .034
        amin[r,:,t.val_node] = .0052
    return (*xs,vol,amin,sheen)


def _aux_gate(cuda=False):
    """Mixed native grids, both precisions, one batched central-difference oracle."""
    xs = _aux_case()
    probe = np.random.default_rng(918).normal(size=xs[4].shape)
    # The partial port is a different padded column on each grid.
    groups = {"A_vol":(11,[(0,1),(1,20),(2,29),(3,31)]),
              "A_min":(12,[(0,1),(1,20),(2,29),(3,31)]),
              **{name:(13,[(f,j) for f in (0,1,2,3)]) for j,name in enumerate(w._SHEEN)},
              "partial_port":(0,[(f,None) for f in (1,2,3)])}
    pairs = [(i,f,j) for i,cols in groups.values() for f,j in cols]
    eps = 2.e-6
    # Each row is a separate tract. Perturb both grids in the same call.
    batch = [np.concatenate([x]*(2*len(pairs))) for x in xs]
    def col(r,j):
        return GRIDS[r].val_node if j is None else j
    for p,(i,f,j) in enumerate(pairs):
        for r in range(2):
            batch[i][4*p+r,f,col(r,j)] *= 1+eps
            batch[i][4*p+2+r,f,col(r,j)] *= 1-eps
    q,_ = _run(batch,None,750)
    diff = (q[0::4]-q[2::4],q[1::4]-q[3::4])
    fd = np.stack([d@z for d,z in zip(diff,probe)],axis=1)/(2*eps)
    splits = np.cumsum([len(cols) for _,cols in groups.values()])[:-1]
    results = {}
    ref,bars = _run(xs,None,750,probe)
    for dtype in ([None,torch.float64,torch.float32] if cuda else [None]):
        y,grad = (ref,bars) if dtype is None else _run(xs,dtype,750,probe)
        fp32 = dtype is not None and dtype==torch.float32
        vjp = np.array([[grad[i-(i>7)][r,f,col(r,j)]*xs[i][r,f,col(r,j)] for r in range(2)]
                        for i,f,j in pairs])
        checks = {name:_compare(v,d,.999 if fp32 else .999999)
                  for name,v,d in zip(groups,np.split(vjp,splits),np.split(fd,splits))}
        # Also compare every native VJP to NumPy, independently of the probes.
        parity = {name:_rel(a,b) for name,a,b in zip(("Q",*NAMES,*OPTIONAL),(y,*grad),(ref,*bars))}
        finite = all(np.isfinite(x).all() for x in (y,*grad))
        active = (all(np.all(np.linalg.norm(x.reshape(2,-1),axis=1)>0.) for x in grad[-3:-1])
                  and np.all(np.linalg.norm(grad[-1],axis=1)>0.))
        zero = (all(not grad[i][1,:,[15,16,17,34,35]].any() for i in (0,10,11))
                and not grad[5][:,[39,40,42,44,46]].any() and not grad[9][:,:,5:7].any())
        ok = (finite and active and zero and all(c["passed"] for c in checks.values())
              and parity["Q"]<(1.e-3 if fp32 else 1.e-11)
              and all(e<(.045 if fp32 else 1.e-8) for e in parity.values()))
        results["numpy" if dtype is None else str(dtype)] = dict(
            gradcheck=checks,relative_l2=parity,finite=bool(finite),active=bool(active),
            unused_grads_zero=bool(zero),passed=bool(ok))
    return dict(results=results,passed=all(r["passed"] for r in results.values()))


def _slice_ref(phase,q,sk,sh,zip_ph,eps_ph,asym,reb,exponent):
    # Independent scalar zipper_slice with endpoint-normalized contact.
    def rounded(x):
        return .5*(x+math.sqrt(x*x+eps2))
    acc = min(.98,max(0.,.58+asym+.2*reb))
    slope = .5*PI*sh*(1+acc)
    area,total = 0.,0.
    for y,weight,bow in zip(w.GL_Y,w.GL_W,w.GL_BOW):
        oq = min(q,.95-zip_ph*(w.GL_Y[-1]-.5))+zip_ph*(y-.5)
        tp = oq*sk
        tc = oq-tp
        eps2 = max(.008,slope*eps_ph/tc)**2
        end = (1-tp)/tc
        if phase<tp:
            pulse = (.5-.5*math.cos(PI*phase/tp))**exponent
        else:
            u = (phase-tp)/tc
            ua = u*(1-acc+acc*u)
            raw = ((1-sh)*(.5+.5*math.cos(PI*ua))+sh*math.cos(.5*PI*ua)
                   if u<=1 else max(-2.,-slope*(u-1)))
            floor = rounded(max(-2.,-slope*(end-1)))
            pulse = max(0.,rounded(raw)-floor)/(rounded(1.)-floor)
            hi = min(1.38,end)
            if .78<u<hi and hi>.84:
                r = (u-.78)/(hi-.78)
                pulse += .055*reb*math.sin(PI*r)**2*math.exp(-1.8*r)*(1-pulse)
        taper = min(.955,max(.88,oq+.015))
        if phase>taper:
            x = (phase-taper)/(1-taper)
            pulse *= 1-x*x*(3-2*x)
        area += weight*bow*pulse
        total += weight*bow
    return min(1.,max(0.,area/total))


def _trace_controls(gate,base):
    """In-memory v1/v2 fixture. A full 10 ms seal lies between two /s/ knots."""
    topo = w.FEMALE
    n,m = topo.ph,topo.oral
    length = 6*960+46
    count = (length+127)//128
    aux_names = ["p_lung_target", "teeth_s", "labiodental", "lateral",
                 "sublingual_area", "sheen_gain", "sheen_open_gain", "asp_low_gain",
                 "ph_len_sim", "or_len_sim", "oral_noise_idx_fixed", "noise_level_fixed"]
    meta = dict(schema_version=2, n_ph=n, n_or=m, n_ctrl=count, ctrl_hz=750,
                aux_cols=2*(n+m)+len(aux_names), aux_names=aux_names)
    ctrl = np.ones((count,n+m+13),np.float32)
    ph,oral,extra = np.split(ctrl,[n,n+m],axis=1)
    extra[:] = [8.4,8.1,0.,7100.,6000.,110.,.85,.62,.57,.12,.4,-1.,0.]
    ph[:,3] = 0.
    ph[12,4] = .1
    oral[:,6] = .10
    oral[11:20,0] = 0.
    mapp = dict(body=dict(k=.90,mix=0.),length_scale=[1.,1.],nasal_coupling=1.)
    # Trace v2 layout: [ph_vol(n), or_vol(m), ph_min(n), or_min(m), *aux_names]
    packed = np.tile(np.r_[np.full(n,1.2),np.full(m,1.3),np.full(n,.5),np.full(m,.6),
                           7600.,15.25,.21,.32,0.,14.,3.,78.,8.25,8.,-1.,0.],(count,1)).astype(np.float32)
    packed[12,4] = .2
    aux = gate._decode_aux(meta,packed)
    def prepare(hz,use):
        return gate._prepare_controls(meta,ctrl,length,hz,mapp,base,aux=aux,use_aux=use)
    native,down = prepare(750,True),prepare(100,True)
    single = prepare(750,False)
    # teeth_s=15.25 with anatomical ph_len=8.4, or_len=8.1, m=16 -> (15.25-8.4)/(8.1/16) = 13.530864
    expected_teeth = (15.25 - 8.4) / (8.1 / m)
    exact = (np.all(native["Psub"]==7600.) and np.all(native["ph_len"]==8.25)
             and np.all(native["or_len"]==8.) and np.allclose(native["art"][:,:3],[expected_teeth,.32,.21])
             and np.all(native["sheen_ctrl"]==[14.,3.,78.]) and np.all(native["A_min"][:,:n]==.5)
             and np.all(native["A_min"][:,18:34]==np.float32(.6))
             and np.all(native["A_vol"][:,18:34]==np.float32(1.3))
             and np.all(native["A_vol"][:,[15,16,17,34,35]]==1.)
             and np.all(single["Psub"]==7100.) and np.array_equal(native["A"],single["A"])
             and all(k not in single for k in OPTIONAL[3:]))
    aa = (np.all(native["A"][:,3]==np.float32(1.e-4))
          and np.all(down["A"][:,3]==np.float32(1.e-3))
          and native["A"][12,4]==np.float32(.1) and native["A_vol"][12,4]==np.float32(.2)
          and down["A"][1,4]<1. and down["A_vol"][1,4]<1.2
          and np.allclose(down["A"][:,24],.1) and down["open_g"][2,18]>0.)
    # Check the actual interpolated solver control on both sides of the zero
    # knot. A disabled source must ramp by at most one hop fraction per tick.
    body = _body(topo)[None]
    raw = w._inputs(*(down[k][None] for k in ("A","open_g","Av","Psub")),
                    np.zeros((1,length)),body,down["jet"][None],np.zeros((1,length,5)),
                    *(down[k][None] for k in ("ph_len","or_len","art")),topo)
    fixed = w._unpack(w._fixed(body,topo),topo)
    levels = [w._sample(raw,fixed,t,960)["ctrl"][0,3] for t in (960,1919,1920,1921,2880)]
    ramp = np.allclose(levels,[1.,1/960,0.,1/960,1.],atol=1.e-7)
    return dict(exact=bool(exact),area_filter=bool(aa),jet_levels=levels,
                passed=bool(exact and aa and ramp))


def _trace_gate(config):
    """Native female grid, a partial last hop, brief seals and cached sharpness."""
    import step0_parity_gate_v4 as gate
    import step0_parity_gate as base
    sidecar = _trace_controls(gate,base)
    m = gate._mapping(config,json.loads((gate.EXP/"panel.json").read_text())["dev16"])
    n = 6*960+46
    meta = dict(n_ph=15,n_or=16,ctrl_hz=750)
    rows = np.ones(((n+127)//128,31+13),np.float32)
    ph,oral,extra = np.split(rows,[15,31],axis=1)
    extra[:] = [8.4,8.1,0.,7100.,6000.,110.,.85,.62,.57,.12,.4,-1.,0.]
    extra[1:,5] = np.linspace(121.,202.,len(rows)-1)
    extra[8:,10] = .78
    oral[:,5:8] = [.4,.1,.2]  # away from the teeth gate, retain the centre
    oral[4:11,12:15] = oral[15,12:15] = 0.
    oral[9:11,10:12] = 0.
    oral[9,6] = .03
    ph[26,14] = .0002  # overlaps the fourth centred window outside ±2
    plan = np.tile([.5,.25,.8,.4],(7,1)).astype(np.float32)
    plan[0] = [0.,.5,0.,0.]
    c = {hz:gate._prepare_controls(meta,rows,n,hz,m["female"],base,plan) for hz in (750,100)}
    f = np.repeat(c[750]["f0"].astype(float),128)[:n]
    centers = np.arange(0,n,960)+64
    expected = np.array([f[max(0,i-480):i+480].mean() for i in centers],np.float32)
    f0_error = float(np.max(abs(c[100]["f0"]-expected)))
    ptk = c[750]["art"][:,7]
    timing = (c[750]["f0"][0]==121. and c[750]["sharp"][7]==extra[8,10]
              and not ptk[:11].any() and ptk[11]==1. and
              abs(ptk[12]-math.exp(-1/(750*.018)))<1.e-7
              and c[100]["art"][2,7]==1. and c[100]["art"][1,8]==oral[11,6])
    g = c[750]["open_g"]
    g100 = c[100]["open_g"]
    seals = (np.flatnonzero(g[8]==0).tolist()==[29,30,31,32]
             and np.flatnonzero(g[9]==0).tolist()==list(range(27,33))
             and np.all(g[15,29:33]==0.) and np.all(g[[14,16]]==1.)
             and np.all(g[26,[13,17]]==0.) and np.all(g100[4,[13,17]]==0.)
             and np.flatnonzero(g100[1]==0).tolist()==list(range(27,33))
             and np.flatnonzero(g100[2]==0).tolist()==[29,30,31,32]
             and np.all(g[:,[14,15,16,33,34]]==1.)
             and np.all(c[750]["A"][:,[15,16,17,34,35]]==1.)
             and c[750]["A"][9,24]==oral[9,6] and c[750]["A"][9,30]==np.float32(1.e-4))
    alpha = 1-math.exp(-1/(100*.008))
    lip = (.65+.50*alpha)*(1-.4*alpha)*m["female"]["body"]["k"]
    teeth = np.clip(16*(1-lip/c[100]["or_len"][1]),12.,15.2)
    sites = (np.allclose(c[100]["jet"][:,24],1.) and
             np.allclose(c[100]["art"][1,:3],[teeth,.4*alpha,.8*alpha]))
    levels = (all(len(p["body"])==49 for p in m.values()) and
              all(np.allclose([m[sex]["body"][k] for k in w.BODY_NAMES[-2:]],expected)
                  for sex,expected in (("male",(0.,0.)),("female",MOD0))))
    levels &= all(p["body"]["mix"]==p["body"]["stopMix"]==0.
                 and p["body"]["sheenBase"]==base_gain
                 and p["body"]["sheenScale"]==config["profile_"+sex]["sheenScale"]
                 for sex,p,base_gain in (("male",m["male"],20.),("female",m["female"],72.)))
    errors = []
    for hz,ctrl in c.items():
        hop = FS//hz
        args = [torch.tensor(ctrl[k][None],dtype=torch.float64) for k in
                ("f0","voicing","oq","skew","sharp","abduction","Psub")]
        def render(x):
            return w.diff_glottis_v6(*x,n,hop,m["female"]["glottis"],traced=True)
        # Compare to an independent 96 kHz pitch ramp with held motor targets.
        full = [x.repeat_interleave(hop,dim=1)[:,:n] for x in args]
        full[0] = torch.from_numpy(np.interp(np.arange(n),np.arange(0,n,hop),ctrl["f0"]))[None]
        errors.append(float((render(args)-render(full)).abs().max()))
    return dict(centered_f0_error_hz=f0_error,ramp_error=max(errors),timing=bool(timing),sidecar=sidecar,
                seals=bool(seals),sites=bool(sites),profile_levels=levels,
                passed=bool(sidecar["passed"] and timing and levels and seals and sites
                            and f0_error==0. and max(errors)<1.e-12))


def glottis_gate():
    if torch is None:
        # On the local CPU host torch lives in the project environment.
        import subprocess
        env = Path(__file__).resolve().parents[2]/".venv/bin/python3"
        if not env.exists():
            return dict(passed=False,error="PyTorch required to verify diff_glottis_v6")
        result = subprocess.check_output([str(env),"-B","-c",
            "import json,verify_diff_fdtd_v4 as v;print(json.dumps(v.glottis_gate()))"],
            cwd=Path(__file__).parent,text=True)
        return dict(json.loads(result),python=str(env))
    config = json.loads((Path(__file__).resolve().parents[1]/"configs/route_a_v6_p3.json").read_text())
    phase = torch.linspace(0.,1.,501,dtype=torch.float64)
    err = 0.
    for params in ((.84,.75,.62,.28,.024,.28,.14,.77),(.51,.46,.84,.045,.005,-.2,.6,1.21)):
        raw = w.zipper_pulse_v6(phase,*[torch.full_like(phase,a) for a in params])
        ref = np.array([_slice_ref(x,*params) for x in phase.numpy()])
        err = max(err,float(np.max(abs(raw.numpy()-ref))))
    rng = np.random.default_rng(137)
    report = {}
    for sex in ("male","female"):
        par = w.glot_v6_from_route_a_config(config,sex)
        n,hop = 2371,128
        frames = (n+hop-1)//hop
        def data(a):
            return torch.tensor(a*(1+.025*rng.normal(size=(1,frames))),
                                dtype=torch.float64,requires_grad=True)
        inputs = [data(a) for a in (112.3 if sex=="male" else 194.2,.79,.64,.56,.47,.012,7050.)]
        p = torch.tensor(list(par.values()),dtype=torch.float64,requires_grad=True)
        def render(args,params):
            return w.diff_glottis_v6(*args,n,hop,params)
        y = render(inputs,p)
        probe = torch.tensor(rng.normal(size=y.shape),dtype=torch.float64)
        bars = torch.autograd.grad((y*probe).sum(),[*inputs,p])
        vectors = [x.detach().abs().clamp_min(.01)*torch.tensor(rng.normal(size=x.shape))
                   for x in (*inputs,p)]
        eps = 2.e-6
        with torch.no_grad():
            base = [*inputs,p]
            ad = [(v*g).sum().item() for v,g in zip(vectors,bars)]
            batch = []
            for j in range(len(base)):
                batch.append(torch.cat([base[j]+sign*eps*vectors[j]*float(i==j)
                    for i in range(len(base)) for sign in (1,-1)]).reshape(2*len(base),-1))
            q = render(batch[:-1],batch[-1])
            fd = (((q[::2]-q[1::2])*probe).sum(1)/(2*eps)).numpy()
        report[sex] = dict(_compare(ad,fd,.999999),peak_cm2=float(y.detach().max()),
                           min_cm2=float(y.detach().min()))
    trace = _trace_gate(config)
    return dict(scalar_max_abs=err,profiles=report,trace=trace,
                passed=bool(trace["passed"] and err<1.e-12 and all(row["passed"] and row["peak_cm2"]>0
                                              and row["min_cm2"]>=0 for row in report.values())))


def _host_code(dtype,topo=w.MALE):
    """Run the generated blocks in barrier order on a C compiler without CUDA.
    Includes the CUDA lane routing, sample interpolation, transpose and packing.
    The host stores every step instead of replaying a GPU checkpoint tile.
    """
    import re
    src = w._cuda_grid(topo).split("FN real warp_sum")[0]
    src = src[src.index("constexpr int"):]
    if dtype==np.float64:
        src = src.replace(f"Tile={w.FP32[1]},DefaultK={w.FP32[0]}",
                          f"Tile={w.FP64[1]},DefaultK={w.FP64[0]}")
    src = re.sub(r"constexpr int (.*?);",r"enum {\1};",src)
    src = src.replace("__device__ __constant__", "static const")
    src = src.replace("static_assert","_Static_assert")
    src = src.replace("int(pos)","(int)pos")
    src = src.replace("const State& s","State s").replace("const BodyGrad& db","BodyGrad db")
    src = src.replace("const Knots& k","Knots k").replace("const Scratch& h","Scratch h")
    src = src.replace("Knots& k","Knots* kp").replace("k=Knots{f}","k=(Knots){f}")
    src = src.replace("Sample a{","Sample a={")
    src = src.replace("real& ","real* ").replace("weights(w,u,v,r,s)","weights(w,&u,&v,&r,&s)")
    src = src.replace("a=v*v*v/6; b=","*a=v*v*v/6; *b=").replace("; c=(-3*w3","; *c=(-3*w3").replace("; d=w3/6","; *d=w3/6")
    src = src.replace("FN Sample sample","#define k (*kp)\nFN Sample sample")
    src = src.replace("FN void flush","#undef k\nFN void flush")
    src = src.replace("FN void accumulate","#define k (*kp)\nFN void accumulate")
    src += "\n#undef k\n"
    typ = "float" if dtype==np.float32 else "double"
    hdr = """
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#define FN static inline
#define nullptr NULL
#define min(a,b) ((a)<(b)?(a):(b))
#define max(a,b) ((a)>(b)?(a):(b))
#define real(x) ((real)(x))
#define sincospi(x,s,c) (*(s)=sin(3.14159265358979323846*(x)),*(c)=cos(3.14159265358979323846*(x)))
"""
    hdr += f"typedef {typ} real;\n"
    if dtype==np.float32:
        hdr += "#define exp expf\n#define sqrt sqrtf\n#define fabs fabsf\n"
    for name in ("State","BodyGrad","Input","Output","Knots","Sample","Scratch"):
        hdr += f"typedef struct {name} {name};\n"
    steps = w._cuda_steps(topo).replace("if constexpr","if").replace("int(position)","(int)position")
    begin,tail = steps.split("if (!Reverse) {")
    end,rev = tail.split("} else {",1)
    rev = rev.rsplit("}",1)[0]
    stages = begin+"__syncthreads();if(!Reverse){"+end+"}"
    stages += "__syncthreads();"+rev
    stages = stages.replace("const bool oral=i>=PH && i<LIP;","")
    stages = re.sub("real noise=0,allow=0,leftover=0;|real dg=0,dg0=0,.*?;", "",stages)
    blocks = stages.split("__syncthreads();")
    # Variables live across barriers become arrays indexed by simulated lane.
    loops = []
    for j,block in enumerate(blocks):
        if j==len(begin.split("__syncthreads();"))+1:
            loops.append("if(!Reverse) continue;")
        for key in ("noise","allow","leftover","dg","dg0","dap","dap0","dps"):
            block = re.sub(r"(?<!\.)\b"+key+r"\b",key+"[i]",block)
        block = re.sub(r"\b(s|b|a|old|db)\.",r"\1[i].",block)
        block = block.replace("q = out_q","q[t] += out_q").replace(",sums);",",&sums[i]);")
        loops.append("for(int i=0;i<N;++i){ const bool oral=i>=PH && i<LIP;"+block+"}")
    return hdr+src+"""
void run(real** in,real** out,real* q,real* grad,int T,int F,int hop,real* cp) {
    Input x={in[0],in[1],in[2],in[3],in[4],in[5],in[6],in[7],in[8],in[9],in[10],T,F,hop,1};
    Output y={out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7],out[8],out[9]};
    State s[N]={0},b[N]={0}; BodyGrad db[N]={0};
    Knots cache[N]={0},sums[N]={0}; Scratch h={0}; const real* f=x.fixed;
    for(int i=0;i<N;i++){cache[i].j=-1; sums[i].j=-1;}
    for(int step=0;step<2*T;step++){
        int Reverse=step>=T, t=Reverse?2*T-1-step:step;
        Sample a[N],old[N]; real dq=grad[t];
        real noise[N]={0},allow[N]={0},leftover[N]={0},dg[N]={0},
             dg0[N]={0},dap[N]={0},dap0[N]={0},dps[N]={0};
        for(int i=0;i<N;++i){
            if(Reverse) s[i]=restore(cp+t*Plane,i,h.history); else save(cp+t*Plane,s[i],i,h.history);
            old[i]=sample(x,i,t>0?t-1:0,&cache[i],h.V0,NULL,NULL);
            a[i]=sample(x,i,t,&cache[i],h.V,h.amin,h.sheen);
            h.A[i]=a[i].A; h.A0[i]=old[i].A; h.p[i]=s[i].p;
            h.dx[i]=a[i].dx; h.dx0[i]=old[i].dx;
        }
"""+"\n".join(loops)+"""
    }
    for(int i=0;i<N;++i){flush(x,y,i,h.lacc,sums[i]);write_fixed(y.fixed,db[i],i,h);}
}
"""


def host_gate():
    results = {t.name:_host_grid(t) for t in GRIDS}
    return dict(results=results,passed=all(x["passed"] for x in results.values()))


def _host_grid(topo):
    import ctypes
    import os
    import shutil
    import subprocess
    if not shutil.which("gcc") or not hasattr(os,"memfd_create"):
        return dict(skipped="requires Linux memfd and gcc",passed=True)
    xs,probe = _moving_case(topo)
    result = {}
    # Exercise both static source selections in the same reference batch.
    # Each C run sees exactly the same rounded inputs as its NumPy partner.
    xs = (*xs[:-1],np.concatenate([xs[-1],np.tile([.65,.13],(1,5,1))],axis=-1))
    paired = tuple(None if x is None else np.concatenate([x.astype(np.float32),x]*2) for x in xs)
    paired[5][2:,36:38] = 0.
    probes = np.concatenate([probe.astype(np.float32),probe]*2)
    refs,gradients = _run(paired,None,750,probes)
    for dtype,tol in ((np.float32,.002),(np.float64,1.e-10)):
        # Keep the compiler output anonymous, including on a failed check.
        fd = os.memfd_create("ut_v4_"+dtype.__name__)
        path = f"/proc/self/fd/{fd}"
        try:
            cc = subprocess.run(["gcc","-std=c11","-pipe","-shared","-O2","-fPIC","-x","c","-",
                                 "-o",path,"-lm"],input=_host_code(dtype,topo),text=True,
                                capture_output=True,pass_fds=(fd,))
            if cc.returncode: raise RuntimeError(cc.stderr[:2200])
            lib = ctypes.CDLL(path)
        finally:
            os.close(fd)
        for offset,prefix in ((0,""),(2,"broadband_")):
            j = offset+int(dtype==np.float64)
            xs = tuple(None if x is None else x[j:j+1] for x in paired)
            ref = refs[j:j+1]
            grad = [x[j:j+1] for x in gradients]
            prepared = w._inputs(*(None if x is None else x.astype(dtype,copy=False) for x in xs),topo)
            raw = [np.ascontiguousarray(z,dtype=dtype) for z in prepared]
            body = raw[5]
            raw[5] = np.ascontiguousarray(w._fixed(body,topo),dtype=dtype)
            bars = [np.zeros_like(z) for z in raw[:7]]
            q = np.zeros_like(raw[4])
            dq = probe.astype(dtype)
            cp = np.empty((q.size,topo.PLANE),dtype=dtype)
            def ptr(z): return None if z is None else ctypes.c_void_p(z.ctypes.data)
            def ptrs(z): return (ctypes.c_void_p*len(z))(*map(ptr,z))
            lib.run.restype = None
            lib.run(ptrs(raw+[None]*3),ptrs(bars+[None]*3),ptr(q),ptr(dq),q.size,raw[0].shape[1],128,ptr(cp))
            bars[5] = w._static_vjp(body,bars[5],topo)
            # Compare at identical raw controls, including fractional jet coordinates.
            level,pos = prepared[6][:,:,3:4],prepared[6][:,:,2:3]
            jet = np.zeros_like(xs[6])
            jet[:,:,18:18+topo.ol] = bars[6][:,:,3:4]+bars[6][:,:,2:3]*(np.arange(topo.ol)-pos)/level
            if topo is w.FEMALE:
                a,g = bars[:2]
                bars[:2] = np.zeros_like(xs[0]),np.zeros_like(xs[1])
                bars[0][...,:15],bars[0][...,18:34] = a[...,:15],a[...,15:]
                bars[1][...,:14],bars[1][...,17:33] = g[...,:14],g[...,14:]
            got = [*bars[:6],jet,bars[6][:,:,0],bars[6][:,:,1],bars[6][:,:,4:]]
            errors = {k:_rel(a,b) for k,a,b in zip((*NAMES,"ph_len","or_len","art"),got,grad)}
            result[prefix+dtype.__name__] = dict(Q=_rel(q,ref),vjp=errors,threshold=tol,
                passed=bool(max(_rel(q,ref),*errors.values())<tol))
        import _ctypes
        _ctypes.dlclose(lib._handle)
    return dict(results=result,passed=all(r["passed"] for r in result.values()))


def compiler_gate():
    """Optional offline SM120 compile. No CUDA driver or device is required."""
    import ctypes as ct
    import ctypes.util
    import os
    import re
    import shutil
    import subprocess
    import sys
    roots = [Path(d)/"nvidia" for d in sys.path if d]
    roots += list((Path(__file__).resolve().parents[2]/".venv/lib").glob("python*/site-packages/nvidia"))
    roots.extend([Path(os.getenv("CUDA_HOME","/usr/local/cuda")),Path("/usr/local/cuda")])
    def find(patterns):
        return next((str(f) for root in roots for pat in patterns for f in root.glob(pat)
                     if f.is_file()),None)
    ptxas = shutil.which("ptxas") or find(["bin/ptxas","cuda_nvcc/bin/ptxas","cu*/bin/ptxas"])
    path = ct.util.find_library("nvrtc") or find(["cuda_nvrtc/lib/libnvrtc.so*",
              "cu*/lib/libnvrtc.so*","lib64/libnvrtc.so*"])
    if not (ptxas and path and hasattr(os,"memfd_create")):
        return dict(skipped="SM120 resource counts unavailable",nvrtc=path,ptxas=ptxas,passed=True)
    lib = ct.CDLL(path)
    src = w._cuda_source()
    code = "#define FN static __device__ __forceinline__\n"
    for ns in ("f32","f64","f32_female","f64_female"):
        head = "namespace "+ns+" {"
        code += head+src.split(head)[1].split("void launch(")[0]+"}\n"
    program = ct.c_void_p()
    rc = lib.nvrtcCreateProgram(ct.byref(program),code.encode(),b"ut_v4.cu",0,None,None)
    if rc: raise RuntimeError(f"nvrtcCreateProgram failed ({rc})")
    def read(key):
        size = ct.c_size_t()
        if getattr(lib,"nvrtcGet"+key+"Size")(program,ct.byref(size)):
            raise RuntimeError("nvrtc size failed for "+key)
        data = ct.create_string_buffer(size.value)
        if getattr(lib,"nvrtcGet"+key)(program,data):
            raise RuntimeError("nvrtc read failed for "+key)
        return data.value
    try:
        opts = (ct.c_char_p*2)(b"--std=c++17",b"--gpu-architecture=compute_120")
        if lib.nvrtcCompileProgram(program,len(opts),opts):
            raise RuntimeError(read("ProgramLog").decode()[-2400:])
        ptx = read("PTX")
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))
    fd = os.memfd_create("v4_ptx")
    try:
        os.write(fd,ptx)
        os.lseek(fd,0,0)
        proc = subprocess.run([ptxas,"-v","-arch=sm_120","-o",os.devnull,f"/proc/self/fd/{fd}"],
                              capture_output=True,pass_fds=(fd,),text=True)
    finally:
        os.close(fd)
    if proc.returncode: raise RuntimeError(proc.stderr[-2400:])
    metrics = {}
    for row in proc.stderr.split("Function properties for ")[1:]:
        key = re.search(r"(f(?:32|64)(?:_female)?)\d+(render|vjp)",row.splitlines()[0])
        match = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",row)
        if key and match:
            metrics["::".join(key.groups())] = dict(zip(("stack","spill_stores","spill_loads"),
                                                       map(int,match.groups())))
    return dict(arch="sm_120",resources=metrics,passed=len(metrics)==8 and
                all(not any(r.values()) for k,r in metrics.items() if k.startswith("f32")))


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
    for t in GRIDS:
        for key,params in (("fp32",w.FP32),("fp64",w.FP64)):
            k,tile,size = params
            total = w.shared_bytes(*params,t)
            assert total<w.SHARED_LIMIT
            layout[t.name+"_"+key] = dict(K=k,tile=tile,static=t.SCRATCH*size,plane=t.PLANE*size,
                                         total=total)
            print(f"{t.name} {key} CTA shared bytes {total}",flush=True)
    result = dict(device=args.device,layout=layout)
    gates = {"physics":physics_gate,"glottis":glottis_gate,
             "gradcheck":lambda:gradcheck_gate(cuda),"moving_gradcheck":lambda:_moving_grad(cuda),
             "trace_v2":lambda:_aux_gate(cuda)}
    if not cuda: gates.update(mixed=lambda:_mixed_dispatch(None),host_c=host_gate,compiler=compiler_gate)
    if cuda:
        gates.update(parity=parity_gate,throughput=throughput_gate)
    for name, gate in gates.items():
        start = time.monotonic()
        result[name] = gate()
        status = ("SKIP "+result[name]["skipped"] if "skipped" in result[name]
                  else "PASS" if result[name]["passed"] else "FAIL")
        print(f"{name} {status} ({time.monotonic()-start:.2f}s)",flush=True)
        if name=="gradcheck":
            for backend, row in result[name]["results"].items():
                mic = row["propagation"]
                print(f"  {backend} min tract/body cos={row['tract']['min_cos']:.12g} "
                      f"propagation Q={mic['Q']['cos']:.12g} params={mic['controls']['cos']:.12g}")
        if name in ("parity","throughput") or status=="FAIL":
            if name=="gradcheck":
                for row in result[name]["results"].values():
                    print({k:r for k,r in row["tract"]["body"].items() if not r["passed"]})
                    print(row["tract"]["groups"],row["seal"],row["propagation"])
            else:
                print(json.dumps(result[name],allow_nan=False))
    result["passed"] = all(result[n]["passed"] for n in gates)
    if args.out:
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

