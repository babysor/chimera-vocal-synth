"""Differentiable CGS spoken airway. No learned acoustic components.

One block per tract. Nodes 0:16 pharynx, 16:32 mouth, 32:54 nose, 54:70
trachea, 70:73 and 73:76 piriform fossae, 76:82 val/vent/sub/buc/max/sph.
Series velocities live at half steps. Ports, resonators and loads use the
implicit midpoint rule. All lengths are cm, areas cm², pressures dyn/cm².

body[:, 0:32], in BODY_NAMES order, contains
  0.. 2  combined pharynx+oral length, pharynx fraction, anatomical scale k
  3.. 5  pharynx and oral wall R, common multiplier of 3.2/2.1 wall mass
  6.. 9  tracheal area multiplier, wall radiation, glottal length/slit at k=1
 10..11  lip inertance baffle, radiating wall high-pass Hz
 12..15  base fossa length, total area (both at k=1), L/R length factor
         (zero selects one branch), teeth Strouhal frequency multiplier
 16..21  port areas at k=1 (vallecula, ventricle, sublingual, buccal,
         maxillary, sphenoid). Zero disconnects that port.
 22..25  mucosal Hz, Q, specific R, oral surface fraction
 26..29  thermal conductance per surface and Hz, then low branch G and Hz
 30..31  series high-frequency resistance multiplier and Hz.
The trace supplies pre-profiled A but *unscaled* Av. Apply nasalCoupling once
before calling. Psub denotes pressure at the lungs, not the last tracheal node.
"""
from __future__ import annotations

from functools import lru_cache
import inspect
import math

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

FS, N_NODES, BODY_DIM, THREADS = 96000, 82, 32, 128
RHO, C, MU = .00114, 35000., .000186
BULK = RHO*C*C
H, PI = 1/FS, math.pi
VIS = math.sqrt(RHO*MU*PI*700)*math.sqrt(PI)
LIP_RAD_SCALE, WALL_RAD = 1.35, .26
LEAK, HARVEST = H/.0025, .08
BODY_NAMES = tuple("""L_cm phi k pharynx_R oral_R wall_mass_scale trachea_area_scale
trachea_rad glottal_len glottal_slit lip_baffle wall_rad_hp_hz fossa_len
fossa_area fossa_asym teeth_scale vallecula ventricle sublingual buccal maxillary
sphenoid mucosa_hz mucosa_Q mucosa_R oral_mucosa thermal_g thermal_hz
thermal_lo_g thermal_lo_hz visc_hi_scale visc_hi_hz""".split())
assert len(BODY_NAMES) == BODY_DIM
PROP_NAMES = ("hp_hz", "chest_tilt", "chest_freq_hz", "mid_hz", "mid_db",
              "directivity_db", "hf_air_hz", "prop_wet", "prop_velvet")


def body_from_route_a_config(cfg, sex):
    """Return one float64 body. In a trace, replace L and phi with measured values."""
    if sex not in ("male", "female"):
        raise ValueError("expected male or female")
    female = sex == "female"
    p, v = cfg["profile_"+sex].get, cfg["v2_"+sex].get
    k = .9 if female else 1.
    ph = 8.8*k*(.55+.45*(.88 if female else 1.))*p("pharynxScale", 1.)
    oral = 8.3*k*p("oralScale", 1.)
    fold = p("foldLengthScale", 1.)
    asym = p("fossaAsym", 1.)
    return np.array([
        ph+oral, ph/(ph+oral), k, 2200*p("pharynxWallR", 1.),
        1300*p("oralWallR", 1.), p("wallMassScale", 1.), p("tracheaAreaScale", 1.),
        p("tracheaRad", .08), (.20 if female else .30)*fold,
        1.4*(.8 if female else 1.)*fold*p("glottalSlitScale", 1.),
        p("lipBaffle", .5), v("wallRadHpHz", 0.),
        (1.6 if female else 2.)*p("fossaScale", 1.), .9*p("fossaAreaScale", 1.),
        asym if abs(asym-1.) > 1.e-4 else 0., p("sibilantBandScale", 1.),
        .24*p("valleculaScale", 1.), v("ventricleArea", 0.), v("sublingualArea", 0.),
        v("buccalArea", 0.), .12, .10*p("sphenoidScale", 1.),
        p("mucosaHz", 650.), .9, 18000*p("mucosaR", 1.), p("oralMucosa", 0.),
        3.6e-5*p("thermalLossScale", 1.), p("thermalHz", 2800.),
        3.6e-5*v("thermalLoScale", 0.), v("thermalLoHz", 0.) or 700.,
        v("viscHiScale", 0.), v("viscHiHz", 0.) or 2400.], dtype=np.float64)


def neutral_body_v3(sex="male"):
    return body_from_route_a_config({"profile_"+sex: {}, "v2_"+sex: {}}, sex)


def propagation_from_route_a_config(cfg, sex):
    p, v = cfg["profile_"+sex].get, cfg["v2_"+sex].get
    return dict(zip(PROP_NAMES, (v("propHpHz", 0.), p("chestTilt", 0.),
        p("chestFreqHz", 200.), v("propMidHz", 950.) or 950., v("propMidDb", -2.5),
        p("directivityDb", 0.), v("hfAirHz", 13500.), v("propWet", .17),
        v("propVelvet", 0.))))


# Tiny straight-line expression builder. Both backends lower these same scalar
# programs, including their analytic transposes. No AD engine in the sample loop.
class _X:
    def __init__(self, op, *args):
        self.op, self.args = op, args

    def __add__(self, b): return _X("+", self, b)
    def __radd__(self, b): return self+b
    def __neg__(self): return _X("neg", self)
    def __sub__(self, b): return _X("-", self, b)
    def __rsub__(self, b): return _X("-", b, self)
    def __mul__(self, b): return _X("*", self, b)
    def __rmul__(self, b): return self*b
    def __truediv__(self, b): return _X("/", self, b)
    def __rtruediv__(self, b): return _X("/", b, self)
    def __abs__(self): return _X("abs", self)
    def __pow__(self, p):
        if p == 2: return self*self
        if p == 3: return self*self*self
        raise ValueError(p)


def _sqrt(a): return _X("sqrt", a)
def _exp(a): return _X("exp", a)
def _tanpi(a): return _X("tanpi", a)
def _if(a, b, c=0.): return _X("pos", a, b, c)  # a > 0, no derivative through test
def _safe(a): return _if(a, a, 1.)
def _max(a, b): return _if(a-b, a, b)


def _order(ys):
    seen, order = set(), []
    def visit(x):
        if isinstance(x, _X) and x not in seen:
            seen.add(x)
            for a in x.args:
                visit(a)
            order.append(x)
    for y in ys:
        visit(y)
    return order


def _transpose(ys, seeds, xs):
    bars = {}
    def add(x, d):
        if isinstance(x, _X):
            bars[x] = bars[x]+d if x in bars else d
    for y, seed in zip(ys, seeds):
        add(y, seed)
    for y in reversed(_order(ys)):
        if y.op == "arg" or y not in bars:
            continue
        d, op = bars[y], y.op
        a, *rest = y.args
        if op == "neg": add(a, -d)
        elif op == "abs": add(a, _if(a, d, _if(-a, -d)))
        elif op == "sqrt": add(a, .5*d/y)
        elif op == "exp": add(a, d*y)
        elif op == "tanpi": add(a, d*PI*(1+y*y))
        elif op == "sin": add(a, d*_X("cos", a))
        elif op == "cos": add(a, -d*_X("sin", a))
        elif op == "root":
            # Implicit derivative of z*y+k*y*|y|=a. Avoid retaining the
            # discriminant and differentiating the quadratic formula.
            z, k = rest
            t = d/(z+2*k*abs(y))
            add(a, t)
            add(z, -t*y)
            add(k, -t*y*abs(y))
        elif op == "pos":
            add(rest[0], _if(a, d))
            add(rest[1], _if(a, 0., d))
        else:
            b, = rest
            if op == "+": add(a, d); add(b, d)
            elif op == "-": add(a, d); add(b, -d)
            elif op == "*": add(a, d*b); add(b, d*a)
            elif op == "/":
                r = d/b
                add(a, r)
                add(b, -(r*y))
            else: raise ValueError(op)
    return [bars.get(x, 0.) for x in xs]


def _emit(ys, names, cuda):
    """Straight-line SSA, dead results omitted, common expressions shared."""
    lines, common = [], {}
    names = names.copy()
    def ref(x):
        if isinstance(x, _X):
            return names[x]
        s = repr(float(x))
        return f"real({s})" if cuda else s
    for x in _order(ys):
        if x in names:
            continue
        op = x.op
        a, *args = map(ref, x.args)
        if op == "pos":
            b, c = args
            code = f"({a}>0 ? {b} : {c})" if cuda else f"xp.where({a}>0,{b},{c})"
        elif op == "root":
            z, k = args
            root, mag = ("sqrt","fabs") if cuda else ("xp.sqrt","xp.abs")
            code = f"2*{a}/({z}+{root}({z}*{z}+4*{k}*{mag}({a})))"
        elif op == "neg": code = f"-({a})"
        elif op == "tanpi":
            code = f"tan_pi({a})" if cuda else f"xp.tan({PI}*{a})"
        elif op in ("sqrt", "abs", "exp", "sin", "cos"):
            name = {"abs": "fabs"}.get(op, op) if cuda else "xp."+op
            code = f"{name}({a})"
        else:
            code = f"{a} {op} {args[0]}"
        if code not in common:
            t = f"v{len(lines)}"
            common[code] = t
            lines.append(f"const real {t} = {code};" if cuda else f"{t} = {code}")
        names[x] = common[code]
    return lines, [ref(y) for y in ys]


def _program(xs, ys):
    lines, refs = _emit(ys, {x: f"x[{i}]" for i, x in enumerate(xs)}, False)
    src = "def run(xp,x):\n    "+"\n    ".join(lines+["return "+",".join(refs)+","])
    ns = {}
    exec(src, ns)
    return ns["run"]


class _Stage:
    def __init__(self, fn, *, passive_only=False):
        self.names = tuple(inspect.signature(fn).parameters)
        self.x = [_X("arg") for _ in self.names]
        args = dict(zip(self.names, self.x))
        if passive_only:
            args["anterior"] = None
        out = fn(**args)
        self.out, self.y = tuple(out), list(out.values())
        self.seeds = [_X("arg") for _ in self.out]
        self.d = _transpose(self.y, self.seeds, self.x)
        self.forward = _program(self.x, self.y)
        self.reverse = _program(self.x+self.seeds, self.d)

    def run(self, inputs, bars=None):
        x = [inputs[k] for k in self.names]
        if bars is None:
            return dict(zip(self.out, self.forward(np, x)))
        return dict(zip(self.names, self.reverse(np, x+[bars[k] for k in self.out])))


# Series and implicit port incidence. Every port has disjoint endpoints.
# Port 0 has only a right endpoint. The duplicated index is never a source.
_LEFT = list(range(31))+list(range(32, 53))+list(range(54, 69))+[70, 71, 73, 74, 5]
_RIGHT = [i+1 for i in _LEFT[:-1]]+[70]
_PL = [54, 69, 15, 5, 8, 1, 26, 22, 42, 36]
_PR = [54, 0, 32, 73, 76, 77, 78, 79, 80, 81]
N, E, P = N_NODES, len(_LEFT), len(_PL)
_RAD = [31, 53]
_NOSE = [2.6 if u < .18 else 2-.6*(u-.18) if u < .75 else 1.4 if u < .9 else 1.
         for u in [(j+.5)/22 for j in range(22)]]
_PERIM = [1.25]*16+[1.5]*16+[3.2]*22+[1.]*16+[1.3]*6+[1.2, 1.4, 1.3, 1.5, 0., 1.4]


def _rc(g, hz):
    w = 2*PI*H*hz
    on = _if(g, _if(hz, 1.))
    return _if(on, g/(1+w)), _if(on, w/(1+w))


def _anatomy(b):
    (length, phi, k, rp, ro, mass, tr, trrad, gl, slit, baffle, hp,
     fl, fa, asym, band, val, vent, sub, buc, mx, sph, hz, q, r, oral,
     gh, fh, glw, fw, vh, fv) = b
    k2 = k*k
    # Keep dormant cavities at positive internal volume, with their links off.
    on = _if(fl, _if(fa, 1.))
    dual = _if(on, _if(asym, 1.))
    ar = _if(on, fa*k2*_if(dual, .5, 1.), 1.)
    ratio = _if(dual, asym, 1.)
    fx = fl*k/3
    d1, d2 = _max(fx*ratio, C*H/.97), _max(fx/ratio, C*H/.97)
    volumes = [.50, .28, .85, 1.35, 14., 7.]
    sides = [k*(v**(1/3)) for v in volumes]
    ap = [2.5*k2, 0., 0., _if(dual, ar)]+[_if(a, a*k2) for a in (val, vent, sub, buc, mx, sph)]
    a = ([1.]*32+[x*k2 for x in _NOSE]+[2.5*k2*tr]*16+[ar]*3+
         [_if(dual, ar, 1.)]*3+[x*x for x in sides])
    dx = ([length*phi/16]*16+[length*(1-phi)/16]*16+[11.4*k/22]*22+
          [17*k/16]*16+[d1]*3+[d2]*3+sides)
    m = [3.2*mass]*16+[2.1*mass]*16+[1.]*22+[.6]*16+[2.1]*10+[1., 1.]
    rw = [rp]*16+[ro]*16+[3000.]*22+[1000.]*16+[800.]*10+[0., 3000.]
    kw = [3e5]*32+[1e6]*38+[3e5]*10+[0., 1e6]
    im = [2*FS*x for x in m]
    iw = [1/(x+y+.5*H*z) for x, y, z in zip(im, rw, kw)]
    active = _if(hz, _if(q, _if(r, 1.)))
    omega = 2*PI*_safe(hz)
    mm = _safe(q)*_safe(r)/omega
    mk = mm*omega*omega
    mi = 2*FS*mm
    mw = 1/(mi+_safe(r)+.5*H*mk)
    wt = [active]*16+[_if(oral, active*oral)]*16+[0.]*(N-32)
    th, ah = _rc(gh, fh)
    tl, al = _rc(glw, fw)
    vis, av = _rc(vh, fv)
    # Rust subtracts only the DC part of the acoustic termination. Treat
    # that relaxation as a passive high-pass impedance, not a pressure source.
    rac = .5*RHO*C/ap[0]
    rdc = .8*.980665/(k*k2)
    excess = rac-rdc
    alpha = 1-_exp(-excess*k*H/.0052)
    return dict(area=a, dx=dx, mi=im, wi=iw, kw=kw,
        skin=[WALL_RAD]*32+[0.]*22+[_if(trrad, trrad)]*16+[0.]*(N-70),
        mu=wt, ui=[mi]*32, uk=[mk]*32, uw=[mw]*32,
        th=[th]*54, ah=[ah]*54, tl=[tl]*54, al=[al]*54,
        hp=[_if(hp, 1-_exp(-2*PI*H*hp))]*70, baf=[baffle, 1.],
        vh=[vis]*E, va=[av]*E, band=[_if(band, band, 1.)]*15,
        link=[1.]*(E-1)+[on], ap=ap,
        plen=[1., gl*k, k, .35*k, .45*k, .30*k, .50*k, .60*k, .50*k, .45*k],
        slit=[0., slit*k]+[0.]*(P-2), rac=[rac], rex=[excess], la=[alpha])


# Expand repeated static coefficients once per tract, outside time stepping.
# Group their adjoints before differentiating the body map.
_B = [_X("arg") for _ in BODY_NAMES]
_FIELDS = _anatomy(_B)
_OFF, _IDS, _UNIQUE = {}, [], {}
for _key, _row in _FIELDS.items():
    _OFF[_key] = len(_IDS)
    for _value in _row:
        _IDS.append(_UNIQUE.setdefault(_value, len(_UNIQUE)))
NF = len(_IDS)
_STATIC = _program(_B, _UNIQUE)
_SB = [_X("arg") for _ in _UNIQUE]
_STATIC_T = _program(_B+_SB, _transpose(_UNIQUE, _SB, _B))


@lru_cache(maxsize=8)
def _index(device):
    return torch.tensor(_IDS, dtype=torch.long, device=device)


def _fixed(body):
    cuda = not isinstance(body, np.ndarray)
    xp = torch if cuda else np
    y = _STATIC(xp, tuple(body.T))
    zero = body[:, 0]*0.
    z = [zero+x if isinstance(x, (int, float)) else x for x in y]
    if cuda:
        return torch.stack(z, 1).index_select(1, _index(body.device))
    return np.stack(z, 1)[:, _IDS]


def _static_vjp(body, bars):
    if isinstance(body, np.ndarray):
        dst = np.zeros((len(body), len(_UNIQUE)))
        np.add.at(dst, (slice(None), _IDS), bars)
        return np.stack(_STATIC_T(np, (*body.T, *dst.T)), 1)
    dst = body.new_zeros((len(body), len(_UNIQUE)))
    dst.index_add_(1, _index(body.device), bars)
    return torch.stack(_STATIC_T(torch, (*body.T, *dst.T)), 1)


def _root(r, z, k):
    # z > 0 including on the inactive branch. Stable at k=0 and r=0.
    return _X("root", r, z, k)


def _remap(v, a0, a):
    return _if(a, _if(a0, 2*v*a0/_safe(a+a0)))


def _jet(a, vm, jet, xi, band, energy, bp, lp, slit_lp):
    mix = .65
    exc = xi*(_sqrt(LEAK*energy+1.e-16)-1.e-8)
    # Bilinear RC at 4.5 kHz. The all-pass scatter [[-r,t],[t,r]] is
    # orthogonal. Half-summing its output with the input gives exactly
    # slit² + delta(slit_lp²/2) = u_s² - (u_s - slit)².
    g = math.tan(PI*H*4500.)
    r = (1-g)/(1+g)
    t = math.sqrt(1-r*r)
    u_s = math.sqrt(1-mix)*exc
    slit = (.5*(1-r))*u_s+(.5*t)*slit_lp
    slit_next = t*u_s+r*slit_lp

    # Teeth SVF: teeth² + delta((bp²+lp²)/2) =
    # 2*u² - (sqrt(2)*u - teeth)², even for a time-varying corner.
    u = math.sqrt(mix*.5)*exc
    fc = .28*.85*abs(vm)*band/_max(a, .04)
    fc = _if(fc-9000., 9000., _max(fc, 2400.))
    f = _tanpi(H*fc)
    damp = 1.8*f
    z = (bp-f*lp+_sqrt(2*damp)*u)/(1+damp+f*f)
    teeth = _sqrt(damp)*z
    # Unit-vector mix: drive² + delta(H_filter) <= exc² <= LEAK*energy.
    # Completing the square bounds H*(noise*flow-rt*flow²) by drive².
    # With separation loss D the net change is <= -H*(1-HARVEST*gate)*D.
    drive = math.sqrt(1-mix)*slit+math.sqrt(mix)*teeth
    rt = _if(jet, .25*RHO*C*jet*(energy/(energy+1.))/(a+.15))
    noise = _if(rt, 2*_sqrt(FS*_safe(rt))*drive)
    return rt, noise, 2*z-bp, lp+2*f*z, slit_next


def _series(A, B, A0, B0, dx, dy, pl, pr, vl, vr, g, g0, jet, xi, anterior,
            link, vh, va, band, v, x, energy, bp, lp, slit_lp):
    # Use velocity as the unknown, even as the effective area approaches zero.
    a = _if(g, link*g*(dx+dy)/(dx/A+dy/B))
    a0 = _if(g0, link*g0*(dx+dy)/(dx/A0+dy/B0))
    vm = _remap(v, a0, a)
    inert = FS*RHO*(dx+dy)
    loss = VIS*(vl*dx/(A*_sqrt(A))+vr*dy/(B*_sqrt(B)))
    # Normalized viscous memory, so its energy is independent of geometry.
    root_r = _sqrt(loss)
    rt, noise, bn, ln, sn = (0.,)*5 if anterior is None else _jet(
        a, vm, jet, xi, band, energy, bp, lp, slit_lp)
    rhs = pl*A0/A-pr*B0/B+inert*vm+vh*root_r*x+noise
    diff = a*(1/A-1/B)
    sep = _if(rhs, diff, -diff)
    kap = .5*RHO*((1-g)**2+_if(sep, 1., .1)*sep**2)
    vel = _if(a, _root(rhs, inert+a*((1+vh)*loss+rt), kap))
    vn = _if(a, 2*vel-vm)
    dh = _if(a, 2*_sqrt(_safe(a)/PI))
    re = (RHO/MU)*dh*abs(vel)
    gate = 1/(1+_exp((1800-re)/400))
    en = (1-LEAK)*energy+HARVEST*H*gate*kap*a*abs(vel)**3
    return dict(v=vn, x=_if(a, x+va*(root_r*a*vel-x)), flow=a*vn,
                energy=_if(anterior, en) if anterior is not None else 0.,
                bp=_if(anterior, bn) if anterior is not None else 0.,
                lp=_if(anterior, ln) if anterior is not None else 0.,
                slit_lp=_if(anterior, sn) if anterior is not None else 0.)


_edge = _Stage(_series)
_quiet = _Stage(_series, passive_only=True)


def _load(A, A0, dx, perim, mi, wi, kw, mu, ui, uk, uw, baf, rad,
          w, y, mw, my, j):
    surf = 2*math.sqrt(PI)*perim*dx*_sqrt(A)
    iw = (mi*w-kw*y)*wi
    im = (ui*mw-uk*my)*uw
    # Flanagan parallel R || L. Decreasing aperture conserves momentum.
    jr = _if(A0-A, j*_sqrt(A/A0), j)
    ir = H*3*PI**1.5/(8*RHO)*_if(rad, _sqrt(_safe(rad)*A)/baf)
    gr = (9*PI*PI/(128*RHO*C))*rad*A
    return surf, iw, im, jr, ir, gr


@_Stage
def _base(A, A0, dx, perim, mi, wi, kw, mu, ui, uk, uw, baf, rad,
          w, y, mw, my, j, p, th, tl, hot, t1, t2, inflow):
    surf, iw, im, jr, ir, gr = _load(A, A0, dx, perim, mi, wi, kw, mu, ui, uk, uw,
                                      baf, rad, w, y, mw, my, j)
    cap = 2*FS/BULK*dx*A
    adm = cap+surf*(wi+mu*uw+hot*(th+tl))+gr+.5*ir
    history = surf*(iw+mu*im-hot*(th*t1+tl*t2))+jr
    free = (cap*(p*A0/A)+inflow-FS*dx*(A-A0)-history)/adm
    return dict(free=free, inv=1/adm)


@_Stage
def _port(A, B, dx, dy, bl, br, il, ir, lung, half, kin, ex, ap, ap0, plen,
          slit, rac, rex, la, ps, vp, lungmem):
    a = _safe(ap)
    vm = _remap(vp, ap0, ap)
    # L*a including the half sections (the fixed lung node has none).
    mass = RHO*(plen+.5*half*a*((1-lung)*dx/A+dy/B))
    inert = 2*FS*mass
    # Multiply through by a² (slit) or sqrt(a) (round neck). This keeps
    # both the discriminant and its VJP finite at arbitrarily small openings.
    scale = _if(slit, a*a, _sqrt(a))
    visc = _if(slit, 12*MU*plen*slit*slit, 2*VIS*plen)
    rhs = (1-lung)*bl+lung*ps-br+inert*vm+rex*lungmem
    exit_ratio = _if(rhs, 1-a/B, 1-a/A)
    kap = .5*RHO*(kin+ex*_max(exit_ratio, 0.)**2)
    z = (inert+a*(rac+(1-lung)*il+ir))*scale+visc
    vel = _if(ap, _root(rhs*scale, z, kap*scale))
    flow = ap*vel
    return dict(vp=_if(ap, 2*vel-vm), lungmem=lungmem+la*(flow-lungmem), portflow=flow)


@_Stage
def _finish(A, A0, dx, perim, mi, wi, kw, mu, ui, uk, uw, baf, rad,
            w, y, mw, my, j, p, ah, al, hot, t1, t2, free, inv, ports,
            skin, hp, wall_lp, nose, nasal):
    surf, iw, im, jr, ir, gr = _load(A, A0, dx, perim, mi, wi, kw, mu, ui, uk, uw,
                                      baf, rad, w, y, mw, my, j)
    pm = free+inv*ports
    pn = 2*pm-p*A0/A
    wm, mm = iw+pm*wi, im+pm*uw
    wn = 2*wm-w
    jn = jr+ir*pm
    wall = skin*surf*wn
    wl = wall_lp+hp*(wall-wall_lp)
    nl = nasal*(nose+(1-math.exp(-2*PI*H*3800))*(jn+gr*pn-nose))
    return dict(p=pn, w=wn, y=y+H*wm, mw=_if(mu, 2*mm-mw), my=_if(mu, my+H*mm),
                t1=t1+hot*ah*(pm-t1), t2=t2+hot*al*(pm-t2), j=jn,
                wall_lp=wl, nose=nl, q=wall-wl+nl+(1-nasal)*jn)


# The fixed band scale and the jet states share the same 15 oral faces.
_JET_VARS = ("band", "energy", "bp", "lp", "slit_lp")
_LAYOUT = dict(p=N, w=N, y=N, mw=32, my=32, t1=54, t2=54, j=2, wall_lp=70,
               nose=1, v=E, x=E, energy=15, bp=15, lp=15, slit_lp=15, vp=P, lungmem=1)
PLANE = sum(_LAYOUT.values())
# Four warp partials plus two padding words align the dynamic base to 16 B.
SCRATCH = 10*N+9*E+9*P+6
FP32, FP64 = (100, 10, 4), (16, 4, 8)


def shared_bytes(k, tile, itemsize):
    """Static Scratch plus ceil(K/Tile) tile starts and Tile replay planes."""
    return (SCRATCH+PLANE*((k+tile-1)//tile+tile))*itemsize


assert shared_bytes(*FP32) < 65536 and shared_bytes(*FP64) < 65536


def _config(xs, fs, frame_hz, ckpt_every, fp64):
    if fs != FS or not isinstance(frame_hz, int) or frame_hz <= 0 or FS % frame_hz:
        raise ValueError("96 kHz solver requires an integer control rate dividing 96000")
    hop = FS//frame_hz
    b, t = xs[4].shape
    f = (t+hop-1)//hop
    shapes = ((b,f,32), (b,f,31), (b,f), (b,f), (b,t), (b,32), (b,f,31), (b,t))
    if not (0 < b < 2**31 and 0 < t < 2**31-256):
        raise ValueError("invalid batch or sample count")
    for x, shape in zip(xs, shapes):
        if tuple(x.shape) != shape:
            raise ValueError(f"expected {shape}, got {tuple(x.shape)}")
    k, tile, size = FP64 if fp64 else FP32
    if ckpt_every is not None:
        k = ckpt_every
    if not isinstance(k, int) or k < 1 or shared_bytes(k, tile, size) >= 65536:
        raise ValueError("checkpoint must fit in < 64 KiB")
    return hop, k


def _slots(name, length):
    if name in ("j", "baf"): return _RAD
    if name == "nose": return [53]
    if name in _JET_VARS: return slice(16, 31)
    return slice(0, length)


def _width(name):
    if name in _JET_VARS or name in ("v", "x", "vh", "va", "link"): return E
    if name in ("vp", "lungmem", "ap", "plen", "slit", "rac", "rex", "la"): return P
    return N


def _unpack(table):
    fixed = {}
    for name, row in _FIELDS.items():
        length, width = len(row), _width(name)
        start = _OFF[name]
        src = table[:, start:start+length]
        if length == width:
            fixed[name] = src
        else:
            arr = np.full((len(src), width), 1. if name in ("band", "baf") else 0.)
            arr[:, _slots(name, length)] = src
            fixed[name] = arr
    return fixed


def _zero(b):
    return {name: np.zeros((b, _width(name))) for name in _LAYOUT}


def _weights(t, f, hop):
    i, r = divmod(t, hop)
    w = r/hop
    j = min(i+1, f-1)
    inds = (max(0, i-1), i, j, min(i+2, f-1))
    coeff = ((1-w)**3/6, (3*w**3-6*w*w+4)/6, (-3*w**3+3*w*w+3*w+1)/6, w**3/6)
    return inds, coeff, w


def _sample(xs, fixed, t, hop):
    A, g, av, ps, ag, _, jet, xi = xs
    idx, co, w = _weights(t, A.shape[1], hop)
    i, j = idx[1:3]
    def interp(x):
        return x[:, i]+w*(x[:, j]-x[:, i])
    area, ap = fixed["area"].copy(), fixed["ap"].copy()
    area[:, :32] = sum(u*A[:, k] for k, u in zip(idx, co))
    ap[:, 1], ap[:, 2] = ag[:, t], interp(av)
    op = np.ones((len(A), E))
    op[:, :31] = interp(g)
    drive = np.zeros_like(op)
    drive[:, 16:31] = interp(jet)[:, 16:31]
    return dict(A=area, g=op, ap=ap, ps=interp(ps)[:, None], jet=drive, xi=xi[:, t:t+1])


def _inc(flow, port=False):
    out = np.zeros((len(flow), N))
    if port:
        out[:, _PR] = flow
        out[:, _PL[1:]] -= flow[:, 1:]
    else:
        out[:, _RIGHT] = flow
        out[:, _LEFT[:-1]] -= flow[:, :-1]
        out[:, 5] -= flow[:, -1]
    return out


def _ends_add(dest, l, r, port=False):
    if port:
        dest[:, _PR] += r
        dest[:, _PL[1:]] += l[:, 1:]
    else:
        dest[:, _RIGHT] += r
        dest[:, _LEFT[:-1]] += l[:, :-1]
        dest[:, 5] += l[:, -1]


_VPER = np.array(_PERIM)*np.array([1.]*32+[2.1]*22+[1.]*(N-54))
_NODE = dict(perim=np.array(_PERIM), hot=np.isin(np.arange(N), [*range(31), *range(32, 53)])*1.,
             rad=np.array([0.]*31+[LIP_RAD_SCALE]+[0.]*21+[1.]+[0.]*(N-54)),
             nasal=(np.arange(N) == 53)*1.)
_PORT = dict(lung=(np.arange(P) == 0)*1., half=(np.arange(P) < 3)*1.,
             kin=np.array([0., .37, .3]+[0.]*(P-3)), ex=np.array([0., 1., .8]+[0.]*(P-3)))
_EDGE = dict(vl=_VPER[_LEFT], vr=_VPER[_RIGHT], anterior=np.isin(np.arange(E), range(16, 31))*1.)


def _step(c, s, old, cur):
    a, a0, dx, p = cur["A"], old["A"], c["dx"], s["p"]
    edge = dict(c, **s, **cur, **_EDGE)
    edge.update(A=a[:, _LEFT], B=a[:, _RIGHT], A0=a0[:, _LEFT], B0=a0[:, _RIGHT],
                dx=dx[:, _LEFT], dy=dx[:, _RIGHT], pl=p[:, _LEFT], pr=p[:, _RIGHT],
                g0=old["g"])
    e = _edge.run(edge)
    node = dict(c, **s, **_NODE, A=a, A0=a0, inflow=_inc(e["flow"]))
    node.update(_base.run(node))
    ports = dict(c, **s, **_PORT, ap=cur["ap"], ap0=old["ap"], ps=cur["ps"],
                 A=a[:, _PL], B=a[:, _PR], dx=dx[:, _PL], dy=dx[:, _PR],
                 bl=node["free"][:, _PL], br=node["free"][:, _PR],
                 il=node["inv"][:, _PL], ir=node["inv"][:, _PR])
    u = _port.run(ports)
    node["ports"] = _inc(u["portflow"], True)
    out = _finish.run(node)
    q = out.pop("q").sum(1)
    out.update({k: v for source in (u, e) for k, v in source.items() if k in _LAYOUT})
    return out, q, (edge, node, ports)


def _reverse(tape, b, dq, fixed_bars):
    edge, node, ports = tape
    d = _finish.run(node, dict(b, q=dq[:, None]))
    du = d["ports"][:, _PR].copy()
    du[:, 1:] -= d["ports"][:, _PL[1:]]
    dp = _port.run(ports, dict(b, portflow=du))
    for name, l, r in (("free", "bl", "br"), ("inv", "il", "ir"),
                       ("A", "A", "B"), ("dx", "dx", "dy")):
        _ends_add(d[name], dp[l], dp[r], True)
    base = _base.run(node, d)
    for name, a in base.items():
        d[name] = d.get(name, 0.)+a
    z = d["inflow"]
    de = _edge.run(edge, dict(b, flow=z[:, _RIGHT]-z[:, _LEFT]))
    for name, l, r in (("p", "pl", "pr"), ("A", "A", "B"),
                       ("A0", "A0", "B0"), ("dx", "dx", "dy")):
        _ends_add(d[name], de[l], de[r])
    prev = {name: (de if _width(name) == E else dp if _width(name) == P else d)[name]
            for name in _LAYOUT}
    # Restrict the transpose to slots actually present in the state.
    for name, n in _LAYOUT.items():
        if n < _width(name):
            sl = _slots(name, n)
            v = np.zeros_like(prev[name])
            v[:, sl] = prev[name][:, sl]
            prev[name] = v
    for name, row in _FIELDS.items():
        arr = (de if _width(name) == E else dp if _width(name) == P else d)
        start = _OFF[name]
        if name == "area":
            fixed_bars[:, start+32:start+N] += d["A"][:, 32:]+d["A0"][:, 32:]
        elif name == "ap":
            v = dp["ap"]+dp["ap0"]
            v[:, 1:3] = 0
            fixed_bars[:, start:start+P] += v
        else:
            fixed_bars[:, start:start+len(row)] += arr[name][:, _slots(name, len(row))]
    return prev, (d["A"], de["g"], dp["ap"]), (d["A0"], de["g0"], dp["ap0"]), dp["ps"], de["jet"]


def _scatter(grads, hop, t, geom, ps=None, jet=None):
    A, g, av, p, ag, _, j = grads
    idx, co, w = _weights(t, A.shape[1], hop)
    for i, u in zip(idx, co):
        A[:, i] += u*geom[0][:, :32]
    ag[:, t] += geom[2][:, 1]
    for i, u in zip(idx[1:3], (1-w, w)):
        g[:, i] += u*geom[1][:, :31]
        av[:, i] += u*geom[2][:, 2]
        if ps is not None:
            p[:, i] += u*ps[:, 0]
            j[:, i, 16:] += u*jet[:, 16:31]


def ref_fdtd_v3_f64(A, open_g, Av, Psub, Ag, body, jet, xi, fs=FS, frame_hz=100,
                    grad_output=None):
    """Return Q [B,T] and optional analytic VJP tuple for all inputs except fixed xi."""
    xs = tuple(np.asarray(a, np.float64) for a in (A, open_g, Av, Psub, Ag, body, jet, xi))
    hop, k = _config(xs, fs, frame_hz, None, True)
    A, g, av, ps, ag, body, jet, xi = xs
    if not all(np.isfinite(x).all() for x in xs):
        raise ValueError("nonfinite input")
    if ((A <= 0).any() or (g < 0).any() or (g > 1).any() or (av < 0).any()
            or (ag < 0).any() or (jet < 0).any() or (abs(xi) > 1).any()
            or (body < 0).any() or (body[:, [0,1,2,3,4,5,6,8,9,10]] <= 0).any()
            or (body[:, 1] >= 1).any()):
        raise ValueError("nonphysical area, aperture, excitation or anatomy")
    packed = _fixed(body)
    c = _unpack(packed)
    if grad_output is not None:
        grad_output = np.asarray(grad_output, np.float64)
        if grad_output.shape != ag.shape or not np.isfinite(grad_output).all():
            raise ValueError("expected finite grad_output [B,T]")
    s, q, starts = _zero(len(A)), np.empty_like(ag), []
    old = _sample(xs, c, 0, hop)
    for t in range(q.shape[1]):
        if grad_output is not None and t % k == 0:
            starts.append(s)
        cur = old if t == 0 else _sample(xs, c, t, hop)
        s, q[:, t], _ = _step(c, s, old, cur)
        old = cur
    if grad_output is None:
        return q, None
    grads = [np.zeros_like(x) for x in xs[:7]]
    db, b = np.zeros_like(packed), _zero(len(A))
    for start in reversed(range(0, q.shape[1], k)):
        s = starts.pop()
        old = _sample(xs, c, max(0, start-1), hop)
        replay = []
        for t in range(start, min(start+k, q.shape[1])):
            cur = _sample(xs, c, t, hop)
            s, _, tape = _step(c, s, old, cur)
            replay.append((t, tape))
            old = cur
        for t, tape in reversed(replay):
            b, cur, prev, psb, jb = _reverse(tape, b, grad_output[:, t], db)
            _scatter(grads, hop, t, cur, psb, jb)
            _scatter(grads, hop, max(0, t-1), prev)
    grads[5] = _static_vjp(body, db)
    return q, tuple(grads)


# SpokenPropagation at 48 kHz, no mixture-cavity post-processor.
def _reflections():
    raw = [(1.4,-.18),(4.2,.28),(5.9,-.24),(7.8,.21),(9.5,-.17),(11.8,.15),
           (14.5,-.13),(17.9,.11),(22.,-.09),(26.5,.07),(32.,-.05),(39.,.04)]
    taps = np.zeros((2, 2048))
    for ms, amp in raw:
        taps[0, int(ms*48+.5)] = amp
    seed, delays, v = 0x517cc1b7, [], []
    for i in range(48):
        seed = (seed*1664525+1013904223) & 0xffffffff
        t = .0015+(i+.1+.8*((seed >> 8)/16777216.))*(.040/48)
        delays.append(int(48000*t+.5))
        v.append((-1)**i*math.exp(-t/.015))
    v = np.array(v)-np.mean(v)
    taps[1, delays] = v*(np.linalg.norm(taps[0])/np.linalg.norm(v))
    return taps


_TAPS = _reflections()
_FIR = np.sinc(np.arange(-127,128)*(44000./FS))*np.kaiser(255, 8.6)
_FIR /= _FIR.sum()


def _clip(x, lo, hi):
    return _if(x-hi, hi, _max(x, lo))


def _biquads(hp_hz, chest_tilt, chest_freq_hz, mid_hz, mid_db, directivity_db,
             hf_air_hz, prop_wet, prop_velvet):
    def trig(hz):
        a = (2*PI/48000)*hz
        return _X("cos", a), _X("sin", a)
    def gain(db):
        return _exp((math.log(10.)/40)*db)
    def shelf(hz, db, sign):
        # sign +1 for low shelf, -1 for high shelf
        a = gain(db)
        c, s = trig(hz)
        r = _sqrt(a)*s/.707
        plus, minus = a+1, a-1
        den = plus+sign*minus*c+r
        return [a*(plus-sign*minus*c+r)/den, 2*a*(sign*minus-plus*c)/den,
                a*(plus-sign*minus*c-r)/den, -2*(sign*minus+plus*c)/den,
                (plus+sign*minus*c-r)/den]
    def lp(hz):
        c, s = trig(hz)
        al = s/math.sqrt(2)
        k = .5*(1-c)/(1+al)
        return [k, 2*k, k, -2*c/(1+al), (1-al)/(1+al)]
    hp = _exp((-2*PI/48000)*_clip(hp_hz, 0., 20160.))
    g = .5*(1+hp)
    rows = [_if(hp_hz-1, g, 1.), _if(hp_hz-1, -g), 0., _if(hp_hz-1, -hp), 0.]
    tilt = _clip(chest_tilt, -.6, .8)
    rows += shelf(_clip(chest_freq_hz, 110., 340.), 2.5+4.5*tilt, 1.)
    c, s = trig(_clip(mid_hz, 450., 2000.))
    a = gain(_clip(mid_db, -6., 3.)-1.5*tilt)
    al = .5*s
    den = 1+al/a
    rows += [(1+al*a)/den, -2*c/den, (1-al*a)/den, -2*c/den, (1-al/a)/den]
    rows += shelf(directivity_db*0+4800., -1.8+_clip(directivity_db, -6., 6.), -1.)
    hf = _clip(_if(hf_air_hz, hf_air_hz, 13500.), 6000., 20160.)
    rows += [_if(23040.-hf_air_hz, a, b) for a,b in zip(lp(hf), (1.,0.,0.,0.,0.))]
    rows += lp(hf_air_hz*0+4500.)
    return rows+[_clip(prop_wet, 0., .45), _clip(prop_velvet, 0., 1.)]


_PROP_X = [_X("arg") for _ in PROP_NAMES]
_COEF = _biquads(*_PROP_X)
_COEF_D = [_X("arg") for _ in _COEF]
_COEF_F = _program(_PROP_X, _COEF)
_COEF_T = _program(_PROP_X+_COEF_D, _transpose(_COEF, _COEF_D, _PROP_X))


def _coefficients(q, params, kwargs, xp):
    v = dict(zip(PROP_NAMES, (0., 0., 200., 950., -2.5, 0., 13500., .17, 0.)))
    if params is not None and not isinstance(params, dict):
        if params.shape[-1] != len(v):
            raise ValueError("expected [B,9] propagation parameters in PROP_NAMES order")
        params = {k: params[..., i] for i, k in enumerate(PROP_NAMES)}
    v.update(params or {})
    v.update(kwargs)
    if set(v) != set(PROP_NAMES):
        raise ValueError(f"unknown propagation controls {v.keys()-set(PROP_NAMES)}")
    if xp is np:
        z = np.zeros((len(q), 1))
        values = [np.asarray(v[k], np.float64).reshape(-1, 1)+z for k in PROP_NAMES]
    else:
        z = q.new_zeros((len(q), 1), dtype=torch.float64)
        if all(isinstance(v[k], (int,float,np.number)) for k in PROP_NAMES):
            # Move a constant profile in one transfer.
            values = list((z+q.new_tensor(list(v.values()), dtype=z.dtype)).split(1, dim=1))
        else:
            values = [torch.as_tensor(v[k], device=q.device, dtype=z.dtype).reshape(-1, 1)+z
                      for k in PROP_NAMES]
    if any(len(x) != len(q) for x in values):
        raise ValueError("each propagation control must be scalar or per batch")
    return values, [c+z for c in _COEF_F(xp, values)]


def _iir(x, row):
    b0,b1,b2,a1,a2 = (c[:,0] for c in row)
    y = np.empty_like(x)
    s, t = 0., 0.
    for i, u in enumerate(x.T):
        v = b0*u+s
        y[:, i] = v
        s, t = b1*u-a1*v+t, b2*u-a2*v
    return y


def _iir_t(x, y, row, dy):
    one = np.ones_like(row[0])
    a = _iir(dy[:, ::-1], [one, 0*one, 0*one, *row[3:]])[:, ::-1]
    dx, dc = np.zeros_like(x), []
    for i in range(5):
        d = i if i < 3 else i-2
        l = x.shape[1]-d
        if l <= 0:
            dc.append(one*0)
            continue
        if i < 3:
            dx[:, :l] += row[i]*a[:, d:]
        dc.append((a[:, d:]*(x if i < 3 else -y)[:, :l]).sum(1, keepdims=True))
    return dx, dc


def _fir(x):
    return np.stack([np.convolve(r, _FIR, "full")[127:127+len(r)] for r in x])


def _echo(x, taps, transpose=False):
    y = np.zeros_like(x)
    for d in np.flatnonzero(taps[:x.shape[1]]):
        if transpose:
            y[:, :-d] += taps[d]*x[:, d:]
        else:
            y[:, d:] += taps[d]*x[:, :-d]
    return y


def ref_propagate_48k_f64(Q, params=None, grad_output=None, dist_cm=100., **kwargs):
    """Return (audio, None) or (audio, (dQ, per-example [B,9] control VJP))."""
    q = np.asarray(Q, np.float64)
    if q.ndim != 2 or not q.shape[1] or q.shape[1] % 2 or not dist_cm > 0:
        raise ValueError("expected even [B,T] at 96 kHz and positive distance")
    values, coeff = _coefficients(q, params, kwargs, np)
    scale = RHO*FS/(4*PI*dist_cm)
    stages = [_fir(scale*np.diff(q, axis=1, prepend=0.))[:, ::2]]
    for i in range(0, 25, 5):
        stages.append(_iir(stages[-1], coeff[i:i+5]))
    wet, mix = coeff[-2:]
    y = stages[-1]
    early, velvet = (_echo(y, taps) for taps in _TAPS)
    taps = early+mix*(velvet-early)
    refl = _iir(wet*taps, coeff[25:30])
    if grad_output is None:
        return y+refl, None
    bar = np.asarray(grad_output, np.float64)
    if bar.shape != y.shape:
        raise ValueError("grad_output shape mismatch")
    d, dc = _iir_t(wet*taps, refl, coeff[25:30], bar)
    dc += [(d*taps).sum(1, keepdims=True), (d*wet*(velvet-early)).sum(1, keepdims=True)]
    d = bar+_echo(d*wet*(1-mix), _TAPS[0], True)+_echo(d*wet*mix, _TAPS[1], True)
    for i in reversed(range(5)):
        d, di = _iir_t(stages[i], stages[i+1], coeff[5*i:5*i+5], d)
        dc = di+dc
    controls = np.concatenate(_COEF_T(np, values+dc), 1)
    up = np.zeros_like(q)
    up[:, ::2] = d
    dq = -scale*np.diff(_fir(up), axis=1, append=0.)
    return y+refl, (dq, controls)


@lru_cache(maxsize=12)
def _filters(device, dtype):
    with torch.inference_mode(False):
        return tuple(torch.as_tensor(x, device=device, dtype=dtype) for x in (_FIR, _TAPS))


def radiate_and_decimate_48k(Q, fs=FS, dist_cm=100.):
    """v2 centered 255-tap Kaiser far-field radiation and even-phase FIR."""
    if fs != FS or Q.ndim != 2 or not Q.shape[1] or Q.shape[1] % 2 or not dist_cm > 0:
        raise ValueError("expected even [B,T] at 96 kHz and positive distance")
    p = torch.diff(Q, dim=1, prepend=torch.zeros_like(Q[:, :1]))*(RHO*fs/(4*PI*dist_cm))
    taps, _ = _filters(Q.device, Q.dtype)
    return torch.nn.functional.conv1d(p[:, None], taps[None, None], stride=2, padding=127)[:, 0]


def _fft_iir(x, row, first=False):
    # Exact finite prefix of the causal impulse response. Each stage is a
    # *linear* convolution. A sampled infinite transfer function would wrap.
    b0,b1,b2,a1,a2 = row
    size = x.shape[1]
    n = torch.arange(size, device=x.device, dtype=a1.dtype)
    if first:
        d = (-a1)**n
    else:
        bypass = a2 == 0
        radius = torch.sqrt(torch.where(bypass, torch.ones_like(a2), a2))
        theta = torch.acos(-a1/(2*radius))
        d = radius**n*torch.sin((n+1)*theta)/torch.sin(theta)
        d = torch.where(bypass, (n == 0).to(n.dtype), d)
    padded = torch.nn.functional.pad(d, (2,0))
    h = b0*d+b1*padded[:, 1:-1]+b2*padded[:, :-2]
    return _conv(x, h.to(x.dtype))


def _conv(x, h):
    n = 1 << (x.shape[1]+h.shape[1]-2).bit_length()
    return torch.fft.irfft(torch.fft.rfft(x, n)*torch.fft.rfft(h, n), n)[:, :x.shape[1]]


def radiate_and_propagate_48k(Q, params=None, fs=FS, dist_cm=100., **kwargs):
    """Differentiable [B,T] -> [B,T/2]. Accept a dict, [B,9] or named controls."""
    y = radiate_and_decimate_48k(Q, fs, dist_cm)
    _, coeff = _coefficients(Q, params, kwargs, torch)
    for i in range(0, 25, 5):
        y = _fft_iir(y, coeff[i:i+5], i == 0)
    wet, mix = coeff[-2:]
    _, taps = _filters(y.device, y.dtype)
    h = wet*(taps[0]+mix*(taps[1]-taps[0]))
    return y+_fft_iir(_conv(y, h.to(y.dtype)), coeff[25:30])


# CUDA code generation. Each lane owns at most one node, edge and port.
# The only cross-lane operations are incidence, its transpose and Q reduction.
def _slot(name, n):
    if name in ("j", "baf"): return "i==31 || i==53", "(i==53)"
    if name == "nose": return "i==53", "0"
    if name in _JET_VARS: return "i>=16 && i<31", "(i-16)"
    return f"i<{n}", "i"


def _table(names, offset, ptr, obj, write):
    lines = []
    for name, n in names.items():
        test, index = _slot(name, n)
        elem = f"{ptr}[{offset}+{index}]"
        target = f"{obj}.{name}"
        if write:
            lines.append(f"if ({test}) {elem}={target};")
        else:
            lines.append(f"{target}=({test}) ? {elem} : real(0);")
        offset += n
    return "\n".join(lines)


def _cuda_stage(stage, args, targets, seeds=None):
    refs = {x: "("+args[k]+")" for k,x in zip(stage.names, stage.x) if k in args}
    if seeds is None:
        outputs = dict(zip(stage.out, stage.y))
    else:
        refs.update({x: "("+seeds[k]+")" for k,x in zip(stage.out, stage.seeds)})
        outputs = dict(zip(stage.names, stage.d))
    lines, vals = _emit([outputs[k] for k in targets], refs, True)
    # Read every old value before writing any state or adjoint in place.
    lines.extend(f"const real out_{k} = {v};" for k,v in zip(targets, vals))
    lines.extend(f"{target} out_{k};" for k,target in targets.items())
    return "{\n"+"\n".join(lines)+"\n}"


def _cuda_steps():
    args = {k: "s."+k for k in _LAYOUT}
    for k, row in _FIELDS.items():
        test, idx = _slot(k, len(row))
        default = 1 if k in ("band", "baf") else 0
        args[k] = f"({test}) ? f[{_OFF[k]}+{idx}] : real({default})"
    node = dict(args, A="h.A[i]", A0="h.A0[i]", dx="h.dx[i]", perim="perim(i)",
                hot="i<54 && i!=31 && i!=53", nasal="i==53",
                rad="i==31 ? real(1.35) : real(i==53)", inflow="series_sum(h.flow,i)",
                free="h.free[i]", inv="h.inv[i]", ports="port_sum(h.portflow,i)")
    ends = dict(args, A="h.A[l]", B="h.A[r]", dx="h.dx[l]", dy="h.dx[r]")
    edge = dict(ends, A0="h.A0[l]", B0="h.A0[r]", pl="h.p[l]", pr="h.p[r]",
                vl="visc(l)", vr="visc(r)", g="a.g", g0="old.g", xi="xi",
                jet="a.jet", anterior="i>=16 && i<31")
    port = dict(ends, bl="h.free[l]", br="h.free[r]", il="h.inv[l]", ir="h.inv[r]",
                lung="i==0", half="i<3", kin="i==1 ? real(.37) : (i==2 ? real(.3) : real(0))",
                ex="i==1 ? real(1) : (i==2 ? real(.8) : real(0))",
                ap="a.ap", ap0="old.ap", ps="a.ps")
    def forward(stage, refs, scratch):
        tmp = {k: "h."+k+"[i] =" for k in scratch}
        state = {k: "s."+k+" =" for k in stage.out if k in _LAYOUT}
        if not state:
            return _cuda_stage(stage, refs, tmp)
        return ("if constexpr (Reverse) "+_cuda_stage(stage, refs, tmp)+
                " else "+_cuda_stage(stage, refs, dict(tmp, **state)))
    def reverse(stage, refs, extra, adj, plus=False):
        targets = {}
        seeds = {}
        # Truncated state vectors have no cotangent outside their support.
        for k in stage.out:
            if k in _LAYOUT:
                test = _slot(k, _LAYOUT[k])[0]
                seeds[k] = f"({test}) ? b.{k} : real(0)"
        for k in stage.names:
            if k in _LAYOUT: targets[k] = "b."+k+(" +=" if plus else " =")
            if k in _FIELDS: targets[k] = "db."+k+" +="
        targets.update(extra)
        seeds.update(adj)
        return _cuda_stage(stage, refs, targets, seeds)
    def ends(prefix, names):
        return {k: f"h.{prefix}{k}[i] =" for k in names.split()}
    def specialize(emit):
        # Only oral faces see the slit/SVF. Other warps do no trig,
        # Reynolds gate or energy-budget work.
        return ("if (i>=16 && i<31) {"+emit(_edge)+"} else {"+emit(_quiet)+"}")
    ef = specialize(lambda stage: forward(stage, edge, ("flow",)))
    nf = forward(_base, node, ("free","inv"))
    pf = forward(_port, port, ("portflow",))
    finish = _cuda_stage(_finish, node, {k: ("q =" if k=="q" else "s."+k+" =") for k in _finish.out})
    dr = reverse(_finish, node, dict(A="da =", A0="da0 =", free="h.bf[i] =",
                    inv="h.bi[i] =", ports="h.bu[i] ="), dict(q="dq"))
    dp = reverse(_port, port, dict(ends("u", "A B dx dy bl br il ir"),
                    ap="dap =", ap0="dap0 =", ps="dps ="),
                 dict(portflow="h.bu[r]-(i==0 ? real(0) : h.bu[l])"))
    dn = reverse(_base, node, dict(A="da +=", A0="da0 +=", inflow="h.df[i] ="),
                 dict(free="h.bf[i]+pu(h.ubl,h.ubr,i)", inv="h.bi[i]+pu(h.uil,h.uir,i)"), True)
    de = specialize(lambda stage: reverse(stage, edge, dict(ends("e", "A B A0 B0 dx dy pl pr"),
                    g="dg =", g0="dg0 =", jet="dj ="), dict(flow="h.df[r]-h.df[l]")))
    return f"""
    if(i<E) {{ const int l=left_node(i), r=right_node(i); {ef} }}
    __syncthreads();
    if(i<N) {nf}
    __syncthreads();
    if(i<P) {{ const int l=pl[i], r=pr[i]; {pf} }}
    __syncthreads();
    if constexpr (!Reverse) {{
        if(i<N) {finish}
    }} else {{
        real da=0,da0=0,dg=0,dg0=0,dj=0,dap=0,dap0=0,dps=0;
        if(i<N) {dr}
        __syncthreads();
        if(i<P) {{ const int l=pl[i], r=pr[i]; {dp} }}
        __syncthreads();
        if(i<N) {dn}
        __syncthreads();
        if(i<E) {{ const int l=left_node(i), r=right_node(i); {de} }}
        __syncthreads();
        if(i<N) {{
            b.p+=se(h.epl,h.epr,i);
            da+=se(h.eA,h.eB,i)+pu(h.uA,h.uB,i);
            da0+=se(h.eA0,h.eB0,i);
            db.dx+=se(h.edx,h.edy,i)+pu(h.udx,h.udy,i);
            if(i>=32) db.area+=da+da0;
        }}
        if(i<P && i!=1 && i!=2) db.ap+=dap+dap0;
        if(i<32) {{
            accumulate(x,y,i,t,da,dg,dap,dps,dj,sums);
            accumulate(x,y,i,t>0?t-1:0,da0,dg0,dap0,0,0,sums);
        }}
    }}
"""


_CORE = r"""
struct Scratch {
    real A[N], A0[N], p[N], dx[N], free[N], inv[N], bf[N], bi[N], bu[N], df[N];
    real flow[E], eA[E], eB[E], eA0[E], eB0[E], edx[E], edy[E], epl[E], epr[E];
    real portflow[P], uA[P], uB[P], udx[P], udy[P], ubl[P], ubr[P], uil[P], uir[P];
    real partial[6];
};
static_assert(sizeof(Scratch)==ScratchSize*sizeof(real), "v3 static scratch mismatch");
static_assert((ScratchSize+Plane*((DefaultK+Tile-1)/Tile+Tile))*sizeof(real)<65536,
              "v3 backward exceeds CTA shared memory");
struct Input {
    const real *A,*g,*av,*ps,*ag,*fixed,*jet,*xi;
    int T,F,hop,K;
};
struct Output { real *A,*g,*av,*ps,*ag,*fixed,*jet; };
struct Knots {
    int j;
    real a0,a1,a2,a3,g0,g1,j0,j1,z0,z1;
};
struct Sample { real A,g,ap,ps,jet; };

// x = fc/FS is in [0.025, 0.09375]. Work in units of pi to avoid the
// general tanf large-angle reducer and its seven-word local array.
FN real tan_pi(real x) {
    real s,c;
    sincospi(x,&s,&c);
    return s/c;
}
FN int left_node(int i) {
    return i<31 ? i : i<52 ? i+1 : i<67 ? i+2 : i<69 ? i+3 : i<71 ? i+4 : 5;
}
FN int right_node(int i) { return i==71 ? 70 : left_node(i)+1; }
FN real perim(int i) {
    if(i<16) return real(1.25);
    if(i<32) return real(1.50);
    if(i<54) return real(3.20);
    if(i<70) return 1;
    if(i<76 || i==78) return real(1.3);
    return i==76 ? real(1.2) : i==79 ? real(1.5) : i==80 ? real(0) : real(1.4);
}
FN real visc(int i) { return perim(i)*(i>=32 && i<54 ? real(2.1) : real(1)); }
FN int outgoing(int i) {
    if(i<31) return i;
    if(i>=32 && i<53) return i-1;
    if(i>=54 && i<69) return i-2;
    if(i==70 || i==71) return i-3;
    if(i==73 || i==74) return i-4;
    return -1;
}
FN int incoming(int i) { return i==70 ? 71 : (i>0 ? outgoing(i-1) : -1); }
FN real series_sum(const real* u,int i) {
    int a=incoming(i),b=outgoing(i);
    return (a>=0?u[a]:0)-(b>=0?u[b]:0)-(i==5?u[71]:0);
}
FN real se(const real* l,const real* r,int i) {
    int a=incoming(i),b=outgoing(i);
    return (a>=0?r[a]:0)+(b>=0?l[b]:0)+(i==5?l[71]:0);
}
FN real port_sum(const real* u,int i) {
    int a=incidence[i];
    return a>0 ? u[a-1] : a<0 ? -u[-1-a] : 0;
}
FN real pu(const real* l,const real* r,int i) {
    int a=incidence[i];
    return a>0 ? r[a-1] : a<0 ? l[-1-a] : 0;
}
FN void save(real* dst,const State& s,int i) {
@SAVE@
}
FN State restore(const real* src,int i) {
    State s;
@RESTORE@
    return s;
}
FN void write_fixed(real* dst,const BodyGrad& db,int i) {
@FIXED@
}
FN void weights(real w,real& a,real& b,real& c,real& d) {
    real v=1-w,w2=w*w,w3=w2*w;
    a=v*v*v/6; b=(3*w3-6*w2+4)/6; c=(-3*w3+3*w2+3*w+1)/6; d=w3/6;
}
FN Sample sample(Input x,int i,int t,Knots& k) {
    const int f=t/x.hop;
    const real w=real(t-f*x.hop)/x.hop;
    if(k.j!=f) {
        int n=min(f+1,x.F-1);
        k.j=f;
        if(i<32) {
            k.a0=x.A[32LL*max(f-1,0)+i]; k.a1=x.A[32LL*f+i];
            k.a2=x.A[32LL*n+i]; k.a3=x.A[32LL*min(f+2,x.F-1)+i];
        }
        if(i<31) {
            k.g0=x.g[31LL*f+i]; k.g1=x.g[31LL*n+i];
            if(i>=16) { k.j0=x.jet[31LL*f+i]; k.j1=x.jet[31LL*n+i]; }
        }
        if(i==0) { k.z0=x.ps[f]; k.z1=x.ps[n]; }
        if(i==2) { k.z0=x.av[f]; k.z1=x.av[n]; }
    }
    Sample a{1,1,0,0,0};
    if(i<32) {
        real u,v,r,s;
        weights(w,u,v,r,s);
        a.A=u*k.a0+v*k.a1+r*k.a2+s*k.a3;
    } else if(i<N) a.A=x.fixed[i];
    if(i<31) a.g=k.g0+w*(k.g1-k.g0);
    if(i>=16 && i<31) a.jet=k.j0+w*(k.j1-k.j0);
    if(i==0) a.ps=k.z0+w*(k.z1-k.z0);
    if(i<P) a.ap=i==1 ? x.ag[t] : (i==2 ? k.z0+w*(k.z1-k.z0) : x.fixed[@AP@+i]);
    return a;
}
// A single writer per control column. Combine all samples of a knot before
// writing global memory. Clamped end knots can alias, so use separate adds.
FN void flush(Input x,Output y,int i,const Knots& k) {
    int f=k.j;
    if(f<0 || i>=32) return;
    int n=min(f+1,x.F-1);
    y.A[32LL*max(f-1,0)+i]+=k.a0; y.A[32LL*f+i]+=k.a1;
    y.A[32LL*n+i]+=k.a2; y.A[32LL*min(f+2,x.F-1)+i]+=k.a3;
    if(i<31) {
        y.g[31LL*f+i]+=k.g0; y.g[31LL*n+i]+=k.g1;
        if(i>=16) { y.jet[31LL*f+i]+=k.j0; y.jet[31LL*n+i]+=k.j1; }
    }
    if(i==0) { y.ps[f]+=k.z0; y.ps[n]+=k.z1; }
    if(i==2) { y.av[f]+=k.z0; y.av[n]+=k.z1; }
}
FN void accumulate(Input x,Output y,int i,int t,real da,real dg,real dap,
                   real dps,real dj,Knots& k) {
    int f=t/x.hop;
    if(k.j!=f) { flush(x,y,i,k); k=Knots{f}; }
    real w=real(t-f*x.hop)/x.hop,u,v,r,s;
    weights(w,u,v,r,s);
    k.a0+=u*da; k.a1+=v*da; k.a2+=r*da; k.a3+=s*da;
    k.g0+=(1-w)*dg; k.g1+=w*dg;
    k.j0+=(1-w)*dj; k.j1+=w*dj;
    real dz=i==0 ? dps : dap;
    k.z0+=(1-w)*dz; k.z1+=w*dz;
    if(i==1) y.ag[t]+=dap;
}
FN real warp_sum(real x) {
    #pragma unroll
    for(int n=16;n>0;n>>=1) x+=__shfl_down_sync(0xffffffff,x,n);
    return x;
}
template<bool Reverse,bool Emit>
FN real step(Input x,State& s,Knots& cache,Scratch& h,int i,int t,State& b,
             BodyGrad& db,Knots& sums,Output y,real dq) {
    const real* f=x.fixed;
    Sample old=sample(x,i,t>0?t-1:0,cache), a=sample(x,i,t,cache);
    real xi=x.xi[t], q=0;
    // All readers of the preceding step finish before the next producer.
    __syncthreads();
    if(i<N) { h.A[i]=a.A; h.A0[i]=old.A; h.p[i]=s.p; h.dx[i]=f[@DX@+i]; }
    __syncthreads();
@STEPS@
    if constexpr (Emit) {
        real total=warp_sum(q);
        if((i&31)==0) h.partial[i>>5]=total;
        __syncthreads();
        if(i==0) return (h.partial[0]+h.partial[1])+(h.partial[2]+h.partial[3]);
    }
    return 0;
}
"""


_DRIVER = r"""
FN Input batch(Input x,long long b) {
    x.A+=32*b*x.F; x.g+=31*b*x.F; x.jet+=31*b*x.F; x.av+=b*x.F;
    x.ps+=b*x.F; x.ag+=b*x.T; x.xi+=b*x.T; x.fixed+=b*NF;
    return x;
}
__global__ __launch_bounds__(128) void render(Input input,real* out,real* cp) {
    __shared__ Scratch h;
    const int i=threadIdx.x;
    const long long row=blockIdx.x;
    Input x=batch(input,row);
    State s{},unused{};
    Knots cache{-1},sums{-1};
    BodyGrad db{};
    const int chunks=1+(x.T-1)/x.K;
    for(int t=0;t<x.T;++t) {
        if(cp && (t%x.K)==0) save(cp+(row*chunks+t/x.K)*Plane,s,i);
        real q=step<false,true>(x,s,cache,h,i,t,unused,db,sums,Output{},0);
        if(!i) out[row*x.T+t]=q;
    }
}
__global__ __launch_bounds__(128) void vjp(Input input,Output y,const real* dy,const real* cp) {
    __shared__ Scratch h;
    extern __shared__ __align__(16) unsigned char replay[];
    real* starts=reinterpret_cast<real*>(replay);
    const int i=threadIdx.x;
    const long long row=blockIdx.x;
    Input x=batch(input,row);
    y.A+=32*row*x.F; y.g+=31*row*x.F; y.jet+=31*row*x.F; y.av+=row*x.F;
    y.ps+=row*x.F; y.ag+=row*x.T; y.fixed+=row*NF;
    real* tape=starts+((x.K+Tile-1)/Tile)*Plane;
    State b{};
    BodyGrad db{};
    Knots cache{-1}, sums{-1};
    const int chunks=1+(x.T-1)/x.K;
    for(int k=chunks-1;k>=0;--k) {
        int begin=k*x.K,end=min(begin+x.K,x.T),tiles=(end-begin+Tile-1)/Tile;
        State s=restore(cp+(row*chunks+k)*Plane,i);
        // Every state slot is saved and restored by the same lane. Only
        // Scratch exchanges data between lanes, within step's barriers.
        for(int j=0;j<tiles;++j) {
            save(starts+j*Plane,s,i);
            if(j+1<tiles) {
                #pragma unroll 1
                for(int t=begin+j*Tile;t<begin+(j+1)*Tile;++t)
                    step<false,false>(x,s,cache,h,i,t,b,db,sums,y,0);
            }
        }
        for(int j=tiles-1;j>=0;--j) {
            int lo=begin+j*Tile,hi=min(lo+Tile,end);
            s=restore(starts+j*Plane,i);
            for(int t=lo;t<hi;++t) {
                save(tape+(t-lo)*Plane,s,i);
                if(t+1<hi) step<false,false>(x,s,cache,h,i,t,b,db,sums,y,0);
            }
            for(int t=hi-1;t>=lo;--t) {
                State old=restore(tape+(t-lo)*Plane,i);
                step<true,false>(x,old,cache,h,i,t,b,db,sums,y,dy[row*x.T+t]);
            }
        }
    }
    flush(x,y,i,sums);
    write_fixed(y.fixed,db,i);
}

void launch(const std::vector<torch::Tensor>& xs,const torch::Tensor& cp,
            const torch::Tensor& dy,std::vector<torch::Tensor>& out,int hop,int K,
            cudaStream_t stream) {
    int B=xs[0].size(0), F=xs[0].size(1), T=xs[4].size(1);
    Input x{xs[0].data_ptr<real>(),xs[1].data_ptr<real>(),xs[2].data_ptr<real>(),
            xs[3].data_ptr<real>(),xs[4].data_ptr<real>(),xs[5].data_ptr<real>(),
            xs[6].data_ptr<real>(),xs[7].data_ptr<real>(),T,F,hop,K};
    int bytes=sizeof(real)*Plane*((K+Tile-1)/Tile+Tile);
    int total=bytes+sizeof(Scratch);
    TORCH_CHECK(total<65536,"v3 checkpoint exceeds shared memory budget");
    if(!dy.numel()) {
        render<<<B,128,0,stream>>>(x,out[0].data_ptr<real>(),
                                  out[1].numel()?out[1].data_ptr<real>():nullptr);
    } else {
        Output y{out[0].data_ptr<real>(),out[1].data_ptr<real>(),out[2].data_ptr<real>(),
                 out[3].data_ptr<real>(),out[4].data_ptr<real>(),out[5].data_ptr<real>(),
                 out[6].data_ptr<real>()};
        if(total>49152) {
            int limit;
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                                  xs[0].get_device()));
            TORCH_CHECK(total<=limit,"insufficient opt-in shared memory");
            C10_CUDA_CHECK(cudaFuncSetAttribute(vjp,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                int(limit-sizeof(Scratch))));
        }
        vjp<<<B,128,bytes,stream>>>(x,y,dy.data_ptr<real>(),cp.data_ptr<real>());
    }
}
"""

_CPP = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> tract_v3(std::vector<torch::Tensor>,torch::Tensor,torch::Tensor,int,int,bool);
std::vector<int64_t> resources_v3();
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",&tract_v3);
    m.def("resources",&resources_v3);
}
"""
_HEADER = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <vector>
#define FN static __device__ __forceinline__
"""
_ENTRY = r"""
std::vector<int64_t> resources_v3() {
    std::vector<int64_t> out;
    auto inspect=[&](auto kernel) {
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs,kernel));
        out.push_back(attrs.sharedSizeBytes);
        out.push_back(attrs.localSizeBytes);
        out.push_back(attrs.numRegs);
    };
    inspect(f32::render); inspect(f32::vjp);
    inspect(f64::render); inspect(f64::vjp);
    return out;
}
std::vector<torch::Tensor> tract_v3(std::vector<torch::Tensor> xs,torch::Tensor cp,
        torch::Tensor dy,int hop,int K,bool record) {
    TORCH_CHECK(xs.size()==8 && K>0 && K<=256 && hop>0,"invalid v3 config");
    const auto& a=xs[0];
    TORCH_CHECK(a.is_cuda() && a.dim()==3 && xs[4].dim()==2,"invalid v3 input");
    c10::cuda::CUDAGuard guard(a.device());
    int64_t B=a.size(0), F=a.size(1), T=xs[4].size(1), chunks=1+(T-1)/K;
    TORCH_CHECK(B>0 && T>0 && F==1+(T-1)/hop,"invalid v3 shape");
    TORCH_CHECK(a.scalar_type()==at::kFloat || a.scalar_type()==at::kDouble,"FP32/64 required");
    const int64_t widths[]={F*32,F*31,F,F,T,f32::NF,F*31,T};
    auto valid=[&](const torch::Tensor& t) {
        return t.is_contiguous() && t.device()==a.device() && t.scalar_type()==a.scalar_type();
    };
    for(int j=0;j<8;++j) TORCH_CHECK(valid(xs[j]) && xs[j].numel()==B*widths[j],"bad v3 tensor");
    std::vector<torch::Tensor> out;
    if(!dy.numel()) {
        out.push_back(torch::empty_like(xs[4]));
        out.push_back(record ? torch::empty({B,chunks,f32::Plane},a.options()) : torch::empty({0},a.options()));
    } else {
        TORCH_CHECK(valid(cp) && cp.numel()==B*chunks*f32::Plane && valid(dy) && dy.numel()==B*T,
                    "invalid v3 checkpoint or output cotangent");
        for(int j=0;j<7;++j) out.push_back(torch::zeros_like(xs[j]));
    }
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    if(a.scalar_type()==at::kFloat) f32::launch(xs,cp,dy,out,hop,K,stream);
    else f64::launch(xs,cp,dy,out,hop,K,stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


def _cuda_source():
    c = _CORE.replace("@STEPS@", _cuda_steps())
    c = c.replace("@AP@", str(_OFF["ap"])).replace("@DX@", str(_OFF["dx"]))
    c = c.replace("@SAVE@", _table(_LAYOUT, 0, "dst", "s", True))
    c = c.replace("@RESTORE@", _table(_LAYOUT, 0, "src", "s", False))
    c = c.replace("@FIXED@", _table({k: len(r) for k,r in _FIELDS.items()}, 0, "dst", "db", True))
    incidence = [0]*N
    for i, (l,r) in enumerate(zip(_PL, _PR)):
        if i:
            assert not incidence[l]
            incidence[l] = -1-i
        assert not incidence[r]
        incidence[r] = i+1
    code = _HEADER
    for ns, dtype, (k, tile, _) in (("f32", "float", FP32), ("f64", "double", FP64)):
        code += f"""
namespace {ns} {{
using real={dtype};
constexpr int N={N},E={E},P={P},NF={NF},Plane={PLANE},ScratchSize={SCRATCH},Tile={tile},DefaultK={k};
struct State {{ real {','.join(_LAYOUT)}; }};
struct BodyGrad {{ real {','.join(_FIELDS)}; }};
"""
        for key, v in (("pl", _PL), ("pr", _PR), ("incidence", incidence)):
            code += f"__device__ __constant__ int {key}[] = {{"+",".join(map(str, v))+"};\n"
        code += c+_DRIVER+"\n}\n"
    return code+_ENTRY


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="ut_diff_fdtd_v3", cpp_sources=_CPP, cuda_sources=_cuda_source(),
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-Xptxas=-v"],
                       with_cuda=True)


_once = torch.autograd.function.once_differentiable if torch is not None else lambda f: f


class DiffFDTDMultiOrganV3(torch.autograd.Function if torch is not None else object):
    """Exact first-order discrete adjoint, using the same xi for replay."""
    @staticmethod
    def forward(ctx, A, open_g, Av, Psub, Ag, body, jet, xi, fs=FS, frame_hz=100, ckpt_every=None):
        xs = (A, open_g, Av, Psub, Ag, body, jet, xi)
        if (not A.is_cuda or A.dtype not in (torch.float32, torch.float64)
                or any(x.device != A.device or x.dtype != A.dtype for x in xs)):
            raise TypeError("expected eight CUDA tensors of matching FP32 or FP64 dtype")
        hop, k = _config(xs, fs, frame_hz, ckpt_every, A.dtype == torch.float64)
        raw = [x.contiguous() for x in xs]
        raw[5] = _fixed(body)
        empty = A.new_empty(0)
        record = any(ctx.needs_input_grad[:7])
        q, cp = _extension().run(raw, empty, empty, hop, k, record)
        if record:
            ctx.save_for_backward(*raw, cp, body)
            ctx.config = hop, k
        return q

    @staticmethod
    @_once
    def backward(ctx, grad_output):
        needed = ctx.needs_input_grad
        if not any(needed[:7]):
            return (None,)*len(needed)
        *raw, cp, body = ctx.saved_tensors
        grads = _extension().run(raw, cp, grad_output.contiguous(), *ctx.config, False)
        if needed[5]:
            grads[5] = _static_vjp(body, grads[5])
        return tuple(grads[i] if need and i < 7 else None for i,need in enumerate(needed))


class DiffMultiOrganTractV3(torch.nn.Module if torch is not None else object):
    """128 threads/tract, returns radiated Q in cm³/s at 96 kHz.

    A [B,F,32] strictly positive, open_g [B,F,31] in [0,1], Av/Psub
    [B,F], Ag [B,T], body [B,32], jet [B,F,31] nonnegative and fixed xi
    [B,T] in [-1,1]. Use CFL-safe geometry and F=ceil(T/hop). At a sealed
    aperture the closed branch has zero subgradient. No host synchronization
    for data-dependent validation on the training path.
    """
    def __init__(self, fs=FS, frame_hz=100, ckpt_every=None):
        if torch is None:
            raise ImportError("PyTorch is required for the CUDA solver")
        super().__init__()
        self.fs, self.frame_hz, self.ckpt_every = fs, frame_hz, ckpt_every

    def forward(self, A, open_g, Av, Psub, Ag, body, jet, xi):
        return DiffFDTDMultiOrganV3.apply(A, open_g, Av, Psub, Ag, body, jet, xi,
                                          self.fs, self.frame_hz, self.ckpt_every)

