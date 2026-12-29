"""Differentiable CGS spoken airway. No learned acoustic components.

One block per tract, specialized for 18+18 or 15+16 pharynx/oral cells.
Both grids append nose, trachea, two piriform fossae and six side cavities.
Series and port flows advance from endpoint pressures and stored momentum.
Radiation uses a coupled R–L load. All lengths are cm, areas cm², pressures dyn/cm².

body[:, :], in BODY_NAMES order, contains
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
 32..38  teeth, slit, alveolar, vortex, jet mix, release mix, voiced gain
 39..44  open/high and low, /h/ cutoff, sheen gain and band, sonorant shade
 45..46  dissipation gate blend, sex-specific sheen pressure (dyn/cm²).
 47..48  B2 and B3 shunt scales (zero for legacy 47-column bodies).
PROP_NAMES is the nine-value 48 kHz microphone/room vector. GLOT_V6_NAMES
lists the separate fold controls. Geometry, glottis and noise use CGS units.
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

FS, N_NODES, BODY_DIM, THREADS = 96000, 88, 49, 128
RHO, C, MU = .00114, 35000., .000186
BULK = RHO*C*C
H, PI = 1/FS, math.pi
VIS = math.sqrt(RHO*MU*PI*700)*2*math.sqrt(PI)
CLOSED, SQUEEZE = 2.e-4, .12
LIP_RAD_SCALE, WALL_RAD = 1.35, .26
LEAK, HARVEST = H/.0025, .08
BODY_NAMES = tuple("""L_cm phi k pharynx_R oral_R wall_mass_scale trachea_area_scale
trachea_rad glottal_len glottal_slit lip_baffle wall_rad_hp_hz fossa_len
fossa_area fossa_asym teeth_scale vallecula ventricle sublingual buccal maxillary
sphenoid mucosa_hz mucosa_Q mucosa_R oral_mucosa thermal_g thermal_hz
thermal_lo_g thermal_lo_hz visc_hi_scale visc_hi_hz teethNoiseScale constrictionNoiseScale
alvBoostScale jetVortex mix stopMix voicedNoiseScale openAspiration openAspLow
aspirationHz sheenScale sheenBandScale sonorantShadeScale v6AspDiss sheenBase
mod0_b2_scale mod0_b3_scale""".split())
assert len(BODY_NAMES) == BODY_DIM
PROP_NAMES = ("hp_hz", "chest_tilt", "chest_freq_hz", "mid_hz", "mid_db",
              "directivity_db", "hf_air_hz", "prop_wet", "prop_velvet")


def body_from_route_a_config_v4(cfg, sex):
    """Float64 anatomy. For traces use dynamic, profile-scaled lengths.
    Missing V7 switches select spoken NoiseSpec and its PTK envelope.
    HumanVoice::apply_voice_profile replaces the spoken sheen and aspiration
    defaults (human_voice.rs:2345-2356). Only the pressure base is multiplicative.
    """
    if sex not in ("male", "female"):
        raise ValueError("expected male or female")
    female = sex == "female"
    p, v = cfg["profile_"+sex].get, cfg["v2_"+sex].get
    k = .9 if female else 1.
    ph = .99*8.8*k*(.55+.45*(.88 if female else 1.))*p("pharynxScale", 1.)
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
        v("viscHiScale", 0.), v("viscHiHz", 0.) or 2400.,
        p("teethNoiseScale", 1.), p("constrictionNoiseScale", 1.),
        v("alvBoostScale", 1.), v("jetVortex", 0.), v("v7SibilantJet", 0.),
        v("v7StopRelease", 0.), p("voicedNoiseScale", 1.40 if female else 1.),
        p("openAspiration", .16 if female else .08), p("openAspLow", .28 if female else .14),
        p("aspirationHz", 2500. if female else 1700.),
        p("sheenScale", .40*(.45 if female else 1.)),
        p("sheenBandScale", 1.), p("sonorantShadeScale", 1.35 if female else 1.),
        v("v6AspDiss", 0.), 72. if female else 20.,
        v("mod0B2Scale", 0.) if female else 0.,
        v("mod0B3Scale", 0.) if female else 0.], dtype=np.float64)


def neutral_body_v4(sex="male"):
    return body_from_route_a_config_v4({"profile_"+sex: {}, "v2_"+sex: {}}, sex)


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
def _min(a, b): return _if(a-b, b, a)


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
        elif op == "log": add(a, d/a)
        elif op == "tanpi": add(a, d*PI*(1+y*y))
        elif op == "sinpi": add(a, PI*d*_X("cospi", a))
        elif op == "cospi": add(a, -PI*d*_X("sinpi", a))
        elif op == "sin": add(a, d*_X("cos", a))
        elif op == "cos": add(a, -d*_X("sin", a))
        elif op == "round": pass  # native branch selection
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
        elif op == "round":
            floor = "floor" if cuda else "xp.floor"
            code = f"{floor}({a}) + (({a}-{floor}({a}))>=0.5)"
        elif op == "neg": code = f"-({a})"
        elif op in ("sinpi","cospi"):
            code = f"{op}({a})" if cuda else f"xp.{op[:-2]}({PI}*{a})"
        elif op == "tanpi":
            code = f"tan_pi({a})" if cuda else f"xp.tan({PI}*{a})"
        elif op in ("sqrt", "abs", "exp", "log", "sin", "cos"):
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
    def __init__(self, fn, *, quiet=False):
        self.names = tuple(inspect.signature(fn).parameters)
        self.x = [_X("arg") for _ in self.names]
        args = dict(zip(self.names, self.x))
        if quiet:
            args["oral"] = None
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


_NOSE = [2.6 if u < .18 else 2-.6*(u-.18) if u < .75 else 1.4 if u < .9 else 1.
         for u in [(j+.5)/22 for j in range(22)]]


def _clip(x, lo, hi):
    return _if(x-hi, hi, _max(x, lo))


def _rc(g, hz):
    w = 2*PI*H*hz
    on = _if(g, _if(hz, 1.))
    return _if(on, g/(1+w)), _if(on, w/(1+w))


def _anatomy(b, topo):
    ph, oral_n, po, ol = topo.ph, topo.oral, topo.po, topo.ol
    N, E = topo.N, topo.E
    (length, phi, k, rp, ro, mass, tr, trrad, gl, slit, baffle, hp,
     fl, fa, asym, band, val, vent, sub, buc, mx, sph, hz, q, r, oral,
     gh, fh, glw, fw, vh, fv, teeth, constr, boost, vortex, mix, stop,
     voiced, asp, low, ahz, sheen, sband, shade, diss, sbase, b2, b3) = b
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
    a = ([1.]*po+[x*k2 for x in _NOSE]+[2.5*k2*tr]*18+[ar]*3+
         [_if(dual, ar, 1.)]*3+[x*x for x in sides])
    dx = ([length*phi/ph]*ph+[length*(1-phi)/oral_n]*oral_n+[11.4*k/22]*22+
          [17*k/18]*18+[d1]*3+[d2]*3+sides)
    m = [3.2*mass]*ph+[2.1*mass]*oral_n+[1.]*22+[.6]*18+[2.1]*10+[1., 1.]
    rw = [rp]*ph+[ro]*oral_n+[3000.]*22+[1000.]*18+[800.]*10+[0., 3000.]
    kw = [3e5]*po+[1e6]*40+[3e5]*10+[0., 1e6]
    im = [FS*x-.5*y for x,y in zip(m,rw)]
    iw = [1/(FS*x+.5*y) for x,y in zip(m,rw)]
    active = _if(hz, _if(q, _if(r, 1.)))
    omega = 2*PI*_safe(hz)
    mm = _safe(q)*_safe(r)/omega
    mk = mm*omega*omega
    mi = FS*mm-.5*r
    mw = 1/(FS*mm+.5*r)
    wt = [active]*ph+[_if(oral, active*oral)]*oral_n+[0.]*(N-po)
    th, ah = _rc(gh, fh)
    tl, al = _rc(glw, fw)
    vis, av = _rc(vh, fv)
    # Lower-airway pressure feedback uses the previous lung-flow pole.
    rac = .5*RHO*C/ap[0]
    rdc = .8*.980665/(k*k2)
    excess = rac-rdc
    alpha = 1-_exp(-excess*k*H/.0052)
    def pole(hz):
        return 1-_exp(-2*PI*H*hz)
    sb = _clip(sband, .4, 1.8)
    lo = _clip(sb, .70, 1.45)
    def smooth(lo, hi, x):
        u = min(1., max(0., (x-lo)/(hi-lo)))
        return u*u*(3-2*u)
    up = [i/(ph-1) for i in range(ph)]
    uo = [i/ol for i in range(oral_n)]
    w0 = [.65*smooth(.45,.88,u) for u in up]+[.85*(1-smooth(.40,.78,u)) for u in uo]
    w1 = [.65*smooth(.55,.95,u) for u in up]+[smooth(.04,.20,u)*(1-smooth(.68,.90,u)) for u in uo]
    return dict(area=a, dx=dx, k2=[k2]*po,
        b2=[b2*w for w in w0], b3=[b3*w for w in w1], mi=im, wi=iw, kw=kw,
        skin=[WALL_RAD]*po+[0.]*22+[_if(trrad, trrad)]*18+[0.]*(N-topo.fossa),
        mu=wt, ui=[mi]*po, uk=[mk]*po, uw=[mw]*po,
        th=[th]*topo.trach, ah=[ah]*topo.trach, tl=[tl]*topo.trach, al=[al]*topo.trach,
        hp=[_if(hp, 1-_exp(-2*PI*H*hp))]*topo.fossa, baf=[baffle, 1.],
        vh=[vis]*E, va=[av]*E, band=[_if(band, band, 1.)],
        jscale=[k], tooth=[3.e-6*1.59133*teeth/(k*k2)],
        constr=[1.364e-6*2.44474*constr/(k*k2)], boost=[boost],
        mix=[_clip(mix, 0., 1.)], voiced=[voiced], jvortex=[_clip(vortex, 0., 1.)],
        jstop=[_clip(stop, 0., 1.)],
        stop=[_clip(stop, 0., 1.)]*ol, kstop=[k]*ol,
        vortex=[_clip(vortex, 0., 1.)], asp=[asp*sbase], low=[low*900],
        sheen=[sheen*sbase], shade=[.60*_clip(shade,0.,1.8)], diss=[_clip(diss,0.,1.5)],
        sh_hp=[pole(1500*sb)], sh_lp=[pole(4500*1.48*sb)],
        lo_hp=[pole(320*lo)], lo_lp=[pole(1650*lo)], air_lp=[pole(1.48*ahz)],
        link=[1.]*(E-1)+[on], ap=ap,
        plen=[1., gl*k, k, .35*k, .45*k, .30*k, .50*k, .60*k, .50*k, .45*k],
        slit=[0., slit*k]+[0.]*(P-2), rac=[rac], rex=[excess], la=[alpha])


def _root(r, z, k):
    # z > 0 including on the inactive branch. Stable at k=0 and r=0.
    return _X("root", r, z, k)


def _smooth(lo, hi, x):
    t = _clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3-2*t)


def _pole(x, old, hz):
    w = (2*PI*H)*hz
    return old+w/(1+w)*(x-old)


def _env(x, old, attack=.00035, release=.0014):
    return old+_if(x-old, -math.expm1(-H/attack), -math.expm1(-H/release))*(x-old)


def _positive_root(x):
    # Do not differentiate sqrt on a dormant or FP32-subnormal branch.
    on = x - 1.e-30
    return _if(on, _sqrt(_if(on, x, 1.)))


@_Stage
def _jet_v7(pos, ph_count, oral_len, level, teeth, lat, lab, voice, abd, dx, area, u, harvested, white,
         jscale, band, tooth, constr, boost, mix, voiced, jhp, bp, lp, slit_hp, slit_lp, energy):
    """One moving Rust JetState. Coordinates are local oral branch numbers.
    JetVortex belongs to compute_noise/inject_sheen, not the JetState SVF.
    The area, volume flow and prepaid separation energy are from the same solve.
    """
    k = jscale
    pos = pos-ph_count
    a = _max(area, 1.e-4)
    norm = area/(k*k)
    behind = (teeth-pos-.5)*dx/k
    wt = (_smooth(1.42, 1.58, behind)*(1-_smooth(2.6, 4., behind))
          *(1-_smooth(.2, .5, norm))*(1-_smooth(.15, .6, lat)))
    # open_phase = 0 / .13 for the two adult anatomies.
    alv = _smooth(.055, .080, 1.3*(1-k))*(1-_smooth(1.98, 2.22, behind))*(1-_smooth(.12, .32, lab))
    scatter = mix*alv*_smooth(.30, .65, wt)
    vf = (_smooth(.28, .58, voice)*(1-_smooth(.12, .22, abd/(k*k)))
          *_smooth(.02, .07, norm)*(1-_smooth(.85, 1.5, norm)))
    active = level*(1-_smooth(.35, .9, norm))*_clip((1-.5*vf)*(1+(voiced-1)*vf), .1, 1.25)
    slit_gain = active*constr*(1-.80*scatter)*(1-_smooth(.65, .95, lat))
    teeth_gain = active*tooth*wt*(1+(1.65*boost-1)*scatter)

    # HumanAirway::flat_slit_band and self-impedance correction.
    wl = _smooth(.15, .55, lab)
    flat = ((1-_smooth(1.38, 1.55, behind))*_smooth(.02, .06, norm)
            *(wl*(1-_smooth(.16, .20, norm))+(1-wl)*_smooth(-.1, .1, behind)))
    gap = _max(area, 1.e-6)
    dhs = _max(1.e-4, -_max(-2*gap/(2.4*k), -2*_sqrt(gap/PI)))
    top = _clip(.30*abs(u)/gap/dhs, 2600., _if(wl-.5, 5200., 4500.))
    slit_lp_hz = 2600.+(top-2600.)*flat
    slit_hp_hz = 350.+50*flat
    forward = pos+.9*k/dx
    last = _if(forward-(oral_len-1.5), _if(lab-.5, 1., _if(abd-.08*k*k, 1.)))
    comp = _if(last, _clip(.75/_max(norm, .04), 1., _if(lab-.5, 3.2, 2.8)), 1.)
    slit_comp = _sqrt(2600./slit_lp_hz)*comp
    dental = _if(slit_lp_hz-3000., _smooth(.25,.50,behind)*(1-_smooth(1.2,1.45,behind))
                 *(1-_smooth(.15,.30,lab)))
    reverse = pos-.9*k/dx
    sp = _clip(_if(-u, reverse, forward+dental*(teeth-forward)), 0., oral_len-1.)
    tp = _clip(_if(-u, reverse, teeth+scatter), 0., oral_len-1.)

    width = _max(.05, k*(.85+1.55*_smooth(.15,.65,lab)))
    h = a/width
    dh = _max(1.e-4, 2*width*h/(width+h))
    velocity = -_max(-.8*C, -abs(u)/a)
    re = velocity*dh*(RHO/MU)
    gate = _smooth(1400., 2200., re)
    center = _clip(.28*velocity/_max(h, 1.e-4)*band, 2800., 11500.)
    shp = _pole(white, slit_hp, slit_hp_hz)
    slp = _pole(white-shp, slit_lp, slit_lp_hz)
    hp = _pole(white, jhp, 1200.+2200.*scatter)
    f = _tanpi(H*center)
    z = (bp+f*(white-hp-lp))/(1+f*(1.8+f))
    scale = gate*re**2/(1+re**2/1.44e8)*_if(-u, -1., 1.)
    on = _if(level, _if(mix, 1.))
    return dict(jhp=_if(on,hp,jhp), bp=_if(on,2*z-bp,bp), lp=_if(on,lp+2*f*z,lp),
                slit_hp=_if(on,shp,slit_hp), slit_lp=_if(on,slp,slit_lp),
                budget=(1-LEAK)*energy+_if(on,mix*gate*harvested),
                sp=sp+ph_count, tp=tp+ph_count, ju=abs(u), sr=_if(on,scale*slp*slit_comp*slit_gain),
                tr=_if(on,scale*(1.8*z)*teeth_gain))


def _noise_band(x, hp, l1, l2, l3, l4, low, high):
    """NoiseSpec poles, network.rs:2234-36,3274-95 (spoken Flanagan output)."""
    two = _if(3000.-high, 0., 1.)
    cutoff = _if(two, low, -_max(-1.48*low, -.44*FS))
    a = 1-_exp((-2*PI*H)*cutoff)
    hp = hp+(1-_exp((-2*PI*H)*high))*(x-hp)
    l1 = l1+a*(x-hp-l1)
    l2 = l2+a*(l1-l2)
    l3 = _if(two,l3,l3+a*(l2-l3))
    l4 = _if(two,l4,l4+a*(l3-l4))
    return hp,l1,l2,l3,l4,_if(two,l2,l4)


def _round_noise(u, area, seal_area=None):
    # Circular Reynolds number controls *level*. Only the flat-slit
    # Strouhal corner uses the much smaller hydraulic diameter.
    if seal_area is None:
        seal_area = area
    re2 = (4*(RHO/MU)**2/PI)*u**2/_max(area,1.e-6)
    x = _max(0.,re2-1800.**2)
    return _if(seal_area-2.e-4,x/(1.+x/(12000.**2-1800.**2)))


@_Stage
def _jet(pos, ph_count, oral_len, level, teeth, lat, lab, voice, abd, dx, area, u, white,
         jscale, band, tooth, constr, boost, voiced, jhp, bp, lp, slit_hp, slit_lp,
         ptk, minimum, jstop, jvortex, drop, dental_white, sl2, sl3, sl4, tl3, tl4,
         senv, tenv, direction, tdir, distance, fwd, bwd, oral_min, refresh,
         saved_area, saved_u, prev_src, prev_sp, prev_tp):
    """Legacy NoiseSpec. Band and gain use the preceding solve at control()
    while instantaneous Reynolds number and dipole direction use each solve.
    Positions are native, global branch numbers, including pharyngeal sites.
    """
    k = jscale
    saved_area = _if(refresh,area,saved_area)
    saved_u = _if(refresh,u,saved_u)
    a_jet = _max(saved_area,1.e-6)
    gap = _max(1.e-6,_if(minimum,minimum,a_jet))
    norm = gap/(k*k)
    behind = _if(fwd+.5,distance,(ph_count+teeth-pos-.5)*dx/k)
    oral_gap = _if(oral_min+0.5,oral_min/(k*k),norm)
    vf = (_smooth(.28,.58,voice)*(1-_smooth(.12,.22,abd/(k*k)))*
          _smooth(.02,.07,oral_gap)*(1-_smooth(.85,1.5,oral_gap)))
    active = level*_clip((1-.5*vf)*(1+(voiced-1)*vf),.10,1.25)
    fade = 1-_smooth(.35,.9,norm)
    wt = (_smooth(1.42,1.58,behind)*(1-_smooth(2.6,4.,behind))*
          (1-_smooth(.20,.50,norm))*(1-_smooth(.15,.6,lat)))
    # v6JetContinuous=0, no V8 anatomy mix. The female slit trim also
    # applies at small wt, whereas the teeth move and brighten only above .45.
    alv = (_if(1.3*(1-k)-.065,1.)*_if(behind-1.45,1.)*_if(2.10-behind,1.)*
           _if(.25-norm,1.)*_if(.30-lab,1.)*_if(.20-lat,1.))
    bright = _if(wt-.45,alv)
    burst = _if(jstop,0.,_if(abd-.06*k*k,_if(ptk-.01,ptk)))

    # flat_slit_band. Compensation is evaluated before PTK widens the band.
    wl = _smooth(.15,.55,lab)
    flat = ((1-_smooth(1.38,1.55,behind))*_smooth(.02,.06,norm)*
            (wl*(1-_smooth(.16,.20,norm))+(1-wl)*_smooth(-.10,.10,behind)))
    diameter = 2*_sqrt(a_jet/PI)
    dh = _max(1.e-4,-_max(-2*gap/(2.4*k),-2*_sqrt(gap/PI)))
    speed = abs(saved_u)/a_jet
    top = _clip(.30*abs(saved_u)/gap/dh,2600.,_if(wl-.5,5200.,4500.))
    low = 2600.+(top-2600.)*flat
    high = 350.+50.*flat
    off = _max(1.,_X("round",.9*k/dx))
    end = ph_count+oral_len-1.
    forward = _if(fwd+.5,fwd,_min(end,pos+off))
    backward = _if(bwd+.5,bwd,_max(0.,pos-off))
    last = _if(.5-abs(forward-pos),_if(lab-.5,1.,_if(abd-.08*k*k,1.)))
    comp = _if(last,_clip(.75/_max(norm,.04),1.,_if(lab-.5,3.2,2.8)),1.)
    sg = (constr*fade*(1-_smooth(.65,.95,lat))*comp*_sqrt(2600./low)*
          (1+2*burst)*(1-.80*alv))
    widen = _if(4200.-low,burst)
    low = low+_max(0.,-_max(-1600.*widen,low-4200.))
    high = high+(550.-high)*widen

    eddy = _max(diameter,.17*k*behind)
    top = speed*diameter/(eddy*eddy)
    top = -_max(-top*(1+.35*bright),-10800.-600.*bright)
    hp = 1200.+2200.*bright
    spread = _sqrt(5000./_max(top,hp))*_sqrt(10500./_max(top,4500.))
    tg = tooth*wt*spread*(1+(1.65*boost-1)*bright)*(1+burst)
    exit_w = _if(low-3000.,_if(.30-lab,_if(behind-.25,_if(1.45-behind,1.))))
    incisors = ph_count+_max(0.,_X("round",teeth))
    sf = _if(exit_w,_min(end,incisors),forward)
    tf = _min(end,incisors+bright)
    on = _if(level,_if(fade,1.))
    ton = _if(wt-.001,on)
    # set_noise_sources transfers the first matching (src,fwd) history.
    # Store index+1, reserving zero for an absent source.
    same_src = _if(.5-abs(prev_src-(pos+1)),1.)
    slit_old = (slit_hp,slit_lp,sl2,sl3,sl4,senv,direction)
    teeth_old = (jhp,bp,lp,tl3,tl4,tenv,tdir)
    def history(site,own):
        s = .5-abs(prev_sp-(site+1))
        t = .5-abs(prev_tp-(site+1))
        return [_if(refresh,_if(same_src,_if(s,l,_if(t,r))),o)
                for l,r,o in zip(slit_old,teeth_old,own)]
    sh,sl,sl2,sl3,sl4,senv,direction = history(sf,slit_old)
    th,bp,lp,tl3,tl4,tenv,tdir = history(tf,teeth_old)
    shp,s1,s2,s3,s4,slit = _noise_band(white,sh,sl,sl2,sl3,sl4,low,high)
    thp,t1,t2,t3,t4,dental = _noise_band(dental_white,th,bp,lp,tl3,tl4,top*band,hp*band)

    amp = active*_round_noise(u,area)
    ok = _smooth(30.,260.,_positive_root(drop*u))
    sign = _if(-u,-1.,1.)
    def source(live,gain,filt,env,last,fwd):
        demand = amp*gain
        target = demand*ok
        env = _if(live,_env(target,env))
        last = _if(live,_if(target-1.e-9,sign,last))
        way = _if(jvortex,_if(-last,-1.,1.),sign)
        return env,last,_if(-way,backward,fwd),live*way*filt*(demand+jvortex*(env-demand))
    se,direction,sp,sr = source(on,sg,slit,senv,direction,sf)
    te,tdir,tp,tr = source(ton,tg,dental,tenv,tdir,tf)
    return dict(jhp=_if(ton,thp),bp=_if(ton,t1),lp=_if(ton,t2),tl3=_if(ton,t3),tl4=_if(ton,t4),
                slit_hp=_if(on,shp),slit_lp=_if(on,s1),sl2=_if(on,s2),sl3=_if(on,s3),sl4=_if(on,s4),
                senv=se,tenv=te,direction=direction,tdir=tdir,sp=sp,tp=tp,
                saved_area=saved_area,saved_u=saved_u,prev_src=on*(pos+1),
                prev_sp=on*(sf+1),prev_tp=ton*(tf+1),sr=sr,tr=tr,budget=0.,ju=0.)


def _run_jet(j, bars=None):
    """Match the CUDA per-tract dispatch, also for mixed reference batches."""
    legacy = j["mix"]<=0
    def run(stage):
        result = stage.run(j,bars)
        # The two jet modes have different filter histories.
        for key in (_JS | _JF | {"drop","ptk","minimum"} if bars is not None else _JS-{"energy"}):
            if key not in result:
                result[key] = np.zeros_like(legacy,dtype=np.float64)
        return result
    if legacy.all(): return run(_jet)
    if not legacy.any(): return run(_jet_v7)
    x,y = run(_jet),run(_jet_v7)
    return {k:np.where(legacy,x.get(k,0.),y.get(k,0.)) for k in x.keys()|y.keys()}


def _limit_power(total, load, budget):
    # Guard inactive and subnormal-budget divisions so FP32 backward never
    # computes 0 * (+inf) = NaN in quiet utterance tails.
    requested = total**2*load/(RHO*C)
    cap = FS*budget
    limited = requested-cap
    has_cap = cap-1.e-25
    active = _if(limited, _if(has_cap, 1., 0.), 0.)
    num = _positive_root(_if(active, cap*(RHO*C)/load, 0.))
    denom = _if(active, _safe(total), 1.)
    gain = _if(limited, _if(has_cap, num/denom, 0.), 1.)
    return gain, _if(limited, 0., _max(0., budget-H*requested))


@_Stage
def _limit(sr, tr, budget, sa, ta, ju, bounded):
    load = _max(.01, _max(sa,ta))
    total = abs(sr)+abs(tr)
    gain, _ = _limit_power(total, load, budget)
    slit, dental = gain*sr, gain*tr
    amp = abs(slit)+abs(dental)
    # Fund work against the existing flow as well as the acoustic load.
    req = H*amp*(ju+amp*load/(RHO*C))
    want = _if(total, _max(req, .005*budget), 0.)
    draw = _if(want-budget, budget, want)
    energy = _max(0., budget-draw)
    # Sum of abs(site pressure) * unit over the two hats <= FS * draw.
    amp_on = amp-1.e-25
    return dict(energy=_if(bounded,energy),slit_p=_if(bounded,slit,sr),
                teeth_p=_if(bounded,dental,tr),
                unit=_if(bounded,_if(amp_on, FS*draw/_if(amp_on, amp, 1.))))


@_Stage
def _aspiration(gu, gf, ga, dp, voice, son, onset, wh, wl, wa, asp, low, sheen,
                has_sheen, sheen_gain, sheen_open_gain, asp_low_gain,
                vortex, shade, diss, sh_hp, sh_lp, lo_hp, lo_lp, air_lp,
                env, vort, hiss, ahp, al1, al2, al3, al4, lhp, ll1, ll2,
                hhp, hl1, hl2, hl3, hl4, ae, hdir, bounded):
    """Rust epilarynx, open aspiration and /h/ on three independent draws."""
    root = _positive_root(dp*gu)
    shade_gain = _clip(voice,0.,1.)*onset*(1-.50*shade*son)
    high_on = _if(has_sheen,sheen_gain+sheen_open_gain,shade_gain*(sheen+asp))
    low_on = _if(has_sheen,asp_low_gain,shade_gain*low)
    use_diss = _if(_if(has_sheen,sheen_open_gain,shade_gain*asp)+low_on,diss)
    e = _if(use_diss,_env(_clip(root, 0., 2240.), env, .0003, .004))
    jet = _smooth(140.,820.,abs(gu)/_sqrt(_max(.006, ga)))
    gate = .06+1.25*jet**2
    ve = _if(high_on*vortex,_env(.04+1.30*_smooth(250.,1600.,root)**2,vort),vort)
    gated = gate+vortex*(ve-gate)
    legacy = _smooth(.008,.055,ga)*_smooth(15.,140.,abs(gu))
    opened = legacy+diss*(_smooth(.12,.95,e/1400.)-legacy)
    extra = _max(0., opened-1.)
    opened = _clip(opened,0.,1.)+.4*extra/(.4+extra)
    def chain(x, hp, ch, cl, stages):
        h = hp+ch*(x-hp)
        y, result = x-h, [h]
        for old in stages:
            y = old+cl*(y-old)
            result.append(y)
        return result
    hi = chain(wh, ahp, sh_hp, sh_lp, [al1,al2,al3,al4])
    lo = chain(wl, lhp, lo_hp, lo_lp, [ll1,ll2])
    air = chain(wa, hhp, -math.expm1(-2*PI*300*H), air_lp, [hl1,hl2,hl3,hl4])
    amp = 6.4e-6*1.4*_round_noise(gu,ga)
    he = _env(amp*_smooth(30.,260.,root), hiss)
    sign = _if(-gu,-1.,1.)
    hdir = _if(amp*_smooth(30.,260.,root)-1.e-9,sign,hdir)
    way = _if(vortex,_if(-hdir,-1.,1.),sign)
    hnoise = (amp+vortex*(he-amp))*air[-1]
    # human_voice.rs:3234,3398-3426. The .60 sonorant weight is in shade.
    # Trace gains already include motor, source spans, tail, onset and shade.
    # Do not apply the estimated envelope twice, or mute the independent /h/.
    static = shade_gain*((sheen*gated+asp*opened)*hi[-1]+low*opened*lo[-1])
    traced = (sheen_gain*gated+sheen_open_gain*opened)*hi[-1]+asp_low_gain*opened*lo[-1]
    sheen_p = _if(has_sheen,traced,static)
    raw = sheen_p+sign*hnoise
    load = _max(.01, ga)
    avail = (1-LEAK)*ae+gf
    mag = abs(raw)
    gain, _ = _limit_power(mag, load, avail)
    p = gain*raw
    p_mag = abs(p)
    req = H*p_mag*(abs(gu)+p_mag*load/(RHO*C))
    want = _if(mag, _max(req, .01*avail), 0.)
    draw = _if(want-avail, avail, want)
    left = _max(0., avail-draw)
    out = dict(env=e,vort=ve,hiss=he,hdir=hdir,ae=_if(bounded,left),
               noise=_if(bounded,p,sheen_p+_if(way,hnoise)),allow=_if(bounded,FS*draw),
               back_noise=_if(bounded,0.,_if(-way,-hnoise)))
    # Gain setters clear the dormant band and the common dissipation
    # history when both open gains vanish (network.rs:1023-1086).
    hi = [_if(high_on,v) for v in hi]
    lo = [_if(low_on,v) for v in lo]
    out.update(zip("ahp al1 al2 al3 al4 lhp ll1 ll2 hhp hl1 hl2 hl3 hl4".split(), hi+lo+air))
    return out


def _hat(x):
    return _max(1.-abs(x), 0.)


@_Stage
def _project(index, sp, tp, slit_p, teeth_p, unit):
    s = _hat(index-sp)*slit_p
    t = _hat(index-tp)*teeth_p
    return dict(noise=s+t, allow=(abs(s)+abs(t))*unit)


@_Stage
def _burst(oa, burst, bhp, blp, decay, wb):
    # Only V7 stopMix funds this discharge. Spoken PTK modulates NoiseSpec.
    released = burst*decay
    hp = bhp+(2*PI*750*H)*(wb-bhp)
    lp = blp+(2*PI*6500*H)*(wb-hp-blp)
    z = RHO*C/_max(.01,oa)
    peak = -_max(-1000., -_positive_root(z*FS*released))
    return dict(bhp=_if(burst,hp), blp=_if(burst,lp),
                noise=peak*_clip(lp,-1.,1.), allow=FS*released, left=burst-released)


def _series_step(A, B, amin_l, amin_r, dx, dy, pl, pr, vl, vr, link, vh, va,
                 u, l_prev, x, noise, allow, left, decay, opening, stop, kstop,
                 oral, bounded, prev_area):
    # network.rs:2642-2677,2742-2782. Keep inactive arithmetic bounded
    # even when both faces are completely closed (SSA evaluates both arms).
    ae = _min(amin_l,amin_r)
    active = _if(CLOSED-_min(_min(A,B),ae),0.,link)
    a,b = _if(active,A,1.),_if(active,B,1.)
    L = .5*RHO*(dx/a+dy/b)
    R = .5*VIS*(vl*dx/(a*_sqrt(a))+vr*dy/(b*_sqrt(b)))
    hf = vh*R  # vh already includes (1 - visc_hi_alpha)
    free = pl-pr+FS*_min(l_prev,L)*u+hf*x
    z = FS*L+R+hf
    ef = _max(0.,1/_if(active,amin_l,1.)-1/b)
    eb = _max(0.,1/_if(active,amin_r,1.)-1/a)
    def solve(c):
        K = .5*RHO*_if(-c,eb*eb+.1*ef*ef,ef*ef+.1*eb*eb)
        return _if(active,_root(c,z,K)),K

    applied = noise
    if oral is not None:
        # Only V7 spends a separation-energy budget. Legacy NoiseSpec
        # enters the same momentum solve as every other pressure source.
        trial,_ = solve(free+noise)
        work = noise*trial
        over = work-allow
        paid = _if(over,_if(allow-1.e-25,1.))
        ratio = _if(over,_if(paid,allow/_if(paid,work,1.)),1.)
        applied = _if(bounded,noise*ratio,noise)
    un,K = solve(free+applied)
    out = dict(u=un,l_prev=_if(active,L,l_prev),x=_if(active,x+va*(un-x)),
               flow=un,invL=_if(active,1/L))
    if oral is None:
        return out
    power = K*abs(un)**3
    releasing = _if(active,_if(CLOSED-prev_area,1.,opening))
    release = _if(releasing,stop*.04*H*power)
    tau = _clip(.003*kstop*_sqrt(.05/_max(.0001,ae)),.002,.008)
    out.update(oa=ae,se=oral*_if(bounded,HARVEST*H*power),
               burst=oral*(left+release),decay=oral*_if(release,1-_exp(-H/tau),decay),
               opening=oral*_if(CLOSED-ae,1.),applied=applied)
    return out


_series = _Stage(_series_step)
_quiet = _Stage(_series_step,quiet=True)


RAD_CLOSED_DECAY = math.exp(-H/.00208)
VOL_LP = -math.expm1(-2*PI*60*H)


def _resonator(hz, q, r):
    omega = 2*PI*hz
    m = q*r/omega
    spring = m*omega*omega
    return 1/(r+2*m*FS+.5*spring*H), r-2*m*FS+.5*spring*H, spring


RLC = (_resonator(1760.,1.40,760.), _resonator(2950.,2.25,580.))


@_Stage
def _volume_gate(vmin, k2):
    return dict(vscale=1.-.75*_smooth(.15*k2,.60*k2,vmin))


@_Stage
def _volume(V, V0, dx, dx0, amin, vscale, count, trapped_vol):
    # Route A dual_area, conservative_motion=false (network.rs:2296-2409).
    raw = -FS*(_max(V,.02)*dx-_max(V0,.02)*dx0)*vscale
    rel = trapped_vol*min(1.,H/.0005)
    narrow = SQUEEZE-amin
    keep = _smooth(0.,SQUEEZE,amin)
    excess = raw*(1.-keep)
    return dict(kept=_if(narrow,raw*keep,raw+FS*rel),
                share=_if(narrow,_if(count,(excess+FS*rel)/_safe(count))),
                trapped_vol=trapped_vol+_if(narrow,_if(count,-rel,H*excess),-rel))


@_Stage
def _port(A, B, dx, dy, pl, pr, lung, half, kin, ex, ap, plen, slit, rac, rex,
          la, ps, up, lp_prev, lungmem, open_l, open_r):
    # The fixed pressure node contributes a 1 cm, 100 cm² half-section.
    # Route A enables closedPortFix. A masked port retains L but loses U.
    active = _if(CLOSED-ap,0.,_if(lung,1.,open_l)*open_r)
    a = _if(active,ap,1.)
    ia,ib = _if(lung,.01,1/_max(A,1.e-6)),1/_max(B,1.e-6)
    L = RHO*(plen/a+.5*half*(_if(lung,.01,dx*ia)+dy*ib))
    c = (1-lung)*pl+lung*(ps+rex*lungmem)-pr+FS*_min(lp_prev,L)*up
    ratio = _max(0.,1-a*_if(-c,ia,ib))
    # Scale the entire U equation, including the directional exit loss.
    # R*scale reduces to visc/a for either a slit or a round neck.
    scale = _if(slit,a*a,_sqrt(a))
    visc = _if(slit,12*MU*plen*slit*slit,VIS*plen)
    b = (FS*L+lung*rac)*scale+visc/a
    K = .5*RHO*(kin+ex*ratio*ratio)/(a*a)
    flow = _if(active,_root(c*scale,b,K*scale))
    return dict(up=flow,lp_prev=_if(active,L,lp_prev),portflow=flow,invL=_if(active,1/L),
                lungmem=lungmem+la*(flow-lungmem),gu=_if(slit,flow),
                gf=_if(slit,H*HARVEST*K*abs(flow)**3))


def _surface(V,dx,perim):
    return 2*math.sqrt(PI)*perim*dx*_sqrt(_max(V,.02))


@_Stage
def _finish(A, V, dx, perim, mi, wi, kw, mu, ui, uk, uw, baf, rad,
            w, y, mw, my, j, rad_l, p, th, tl, ah, al, hot, t1, t2,
            inflow, invsum, junction, spill, vs1, vs2, nose, nasal, cell_open,
            k2, b2, b3, r0v, r0y, r1v, r1y):
    # Explicit half-step walls and the independent two-pole displacement flow.
    surf = _surface(V,dx,perim)
    wn = _if(perim,(mi*w+p-kw*y)*wi)
    mn = _if(mu,(ui*mw+p-uk*my)*uw)
    vs1 = vs1+VOL_LP*(spill-vs1)
    vs2 = vs2+VOL_LP*(vs1-vs2)
    flow = inflow+vs2-surf*(wn+mu*mn)
    vol = dx*_max(V,.02)
    cap = _max(vol/BULK,_if(junction,H*H*invsum/2.4))
    ci = FS*cap
    gt,gl = hot*surf*th,hot*surf*tl
    sc = vol*_smooth(.16*k2,.45*k2,A)
    def companion(slot,v,y):
        gi,cv,spring = RLC[slot]
        return gi*(p-cv*v-2*spring*y)
    e0,e1 = companion(0,r0v,r0y),companion(1,r1v,r1y)
    shunt = sc*(b2*RLC[0][0]+b3*RLC[1][0])
    eq = sc*(b2*e0+b3*e1)

    # Crank-Nicolson radiation. rad_l tracks the last *open* inertance,
    # including across a seal. Q contains the aligned lip inductor flow
    # so the one subsequent backward difference gives Rust's direct term.
    a = _max(1.e-4,rad*_max(A,1.e-4))
    lr = (8*RHO/(3*PI))*baf/_sqrt(PI*a)
    jr = _if(rad,_if(rad_l,_if(lr-rad_l,j*rad_l/lr,j),j))
    h = _if(rad,.5*H/lr)
    g = _if(rad,(9*PI*PI/(256*RHO*C))*a)
    load = .5*h+g
    pn = ((ci-load)*p+flow-jr+gt*t1+gl*t2-eq)/(ci+load+gt+gl+shunt)
    pn = _if(rad+gt+gl+shunt,pn,p+(H/cap)*flow)
    pn = _if(cell_open,pn,_if(rad,.98*p,p))
    jn = _if(rad,_if(cell_open,jr+h*(p+pn),RAD_CLOSED_DECAY*j))
    nl = nasal*(nose+(-math.expm1(-2*PI*3800*H))*(jn+_if(cell_open,2*g*pn)-nose))
    def advance(slot,weight,v,y,eq):
        on = _if(cell_open,sc*weight)
        vn = RLC[slot][0]*pn+eq
        return _if(on,vn,.96*v),_if(on,y+.5*H*(vn+v),.96*y)
    r0v,r0y = advance(0,b2,r0v,r0y,e0)
    r1v,r1y = advance(1,b3,r1v,r1y,e1)
    return dict(pn=pn,w=wn,y=y+H*wn,mw=mn,my=_if(mu,my+H*mn),
                t1=t1+cell_open*hot*ah*(pn-t1),t2=t2+cell_open*hot*al*(pn-t2),
                vs1=vs1,vs2=vs2,j=jn,rad_l=_if(rad,_if(cell_open,lr,rad_l)),
                r0v=r0v,r0y=r0y,r1v=r1v,r1y=r1y,nose=nl,q=nl+(1-nasal)*jn)


@_Stage
def _align(pn, neighbor_p, relax, V, dx, perim, mi, wi, kw, wn, yn, skin, hp, wall_lp):
    p = pn+relax*(neighbor_p-pn)
    pred = (mi*wn+p-kw*yn)*wi
    wall = skin*_surface(V,dx,perim)*.5*(wn+pred)
    wl = wall_lp+hp*(wall-wall_lp)
    return dict(p=p,wall_lp=wl,wall_q=wall-wl)


# Packed support. Legacy dipoles address the entire pharynx and mouth.
_ORAL = set("se burst decay opening bhp blp stop kstop".split())
_JS = (set(_jet.out)-{"sp","tp","budget","sr","tr","ju"}) | {"energy"}
_AS = set(_aspiration.out)-{"noise","allow","back_noise"}
_JF = set("band jscale tooth constr boost mix voiced jvortex jstop".split())
_AF = set("vortex asp low sheen shade diss sh_hp sh_lp lo_hp lo_lp air_lp".split())
_PO_STATE = ("r0v","r0y","r1v","r1y","trapped_vol")
_PO_FIELDS = ("k2","b2","b3")
P = 10
ART_NAMES = ("teeth","lat","lab","voice","abd","son","onset")
_CTRL = ("ph","mouth","pos","level")+ART_NAMES+("ptk","minimum","distance","fwd","bwd","oral_min","sub")
_SHEEN = ("sheen_gain","sheen_open_gain","asp_low_gain")
# A scalar source has exactly one owner. Store both its histories and its
# long-lived adjoints once per CTA. The r2 reverse kernel already needed
# 253 registers/thread before adding the broadband poles and envelopes.
_BAR_SLOT = {k:i for i,k in enumerate(sorted(_AS|_JS|_AF|_JF))}
# Port 1 owns gu/gf. Use the last two scalar history slots instead of
# keeping two more recurrence registers live in all 128 threads.
_HIST_SLOT = {k:i for i,k in enumerate(sorted(_AS|_JS|{"gu","gf"}))}
assert len(_BAR_SLOT)<=64 and len(_HIST_SLOT)<=40 and len(_CTRL)==18
CM_H2O = 980.665
# Parameters in native Route A units (ms, cm², dimensionless coefficients).
GLOT_V6_NAMES = tuple("""zipperWedgeMs returnFilletMs posteriorGap glottalReturnAsym
closureRebound v6OqCap openSkew femaleContactWiden subglottalCouple mucosalLag
tension brightness skew2 oqDyn oqDelta foldOpenPhaseBias obstruentProtect
highF0Smooth sonorantShadeScale dpCouple onsetCouple amplitude k openPhase
adductionBias""".split())


# Deterministic V6 contract from glottis_v6_r73. Keep this module standalone
# for the staged CUDA worker. The tensor path and CUDA share the same cache,
# pressure, gap and area laws. One real per field, in this order on both grids.
_DP0 = 6.4 * CM_H2O
_DP_RATE, _VOICE_RATE = math.tau * 30, math.tau * 45
_DP_A, _VOICE_A, _SM_A = (-math.expm1(-r / FS) for r in (_DP_RATE, _VOICE_RATE, 250.))

# Each entry is one real in a replay plane. q == 0 marks an empty cache only
# at reset. phase_err carries the low part through a float32 wrap.
GLOT_STATE_NAMES = tuple("""phase phase_err dp_sm dp_acc dp_cnt dp_cycle
static_sm amp_sm closure_sm gap_sm voicing_sm q sk sh zw ef hz asym
cycle_period_scale cycle_amp alt""".split())
GLOT_STATE_WORDS = len(GLOT_STATE_NAMES)
_FRAME_DEFAULTS = dict(voicing=1., abduction=0., closure=0., d_asym=0., d_gap=0.,
                       tail=0., contact=0., sonorant=0., vowel_gate=1.,
                       s_oq=0., s_asym=0., s_asp=0., period_scale=1.,
                       cycle_amp=1., source_drift=0., return_jitter=0., fry=0., tail_creak=0.)
GLOT_FRAME_NAMES = ("f0_hz", "oq", "skew", "sharp", "effort_pressure", *_FRAME_DEFAULTS)
# Voicing is a continuous drive fraction. The trailing motor sidebands
# describe individual cycle realizations, sampled only on cache refresh.
_GLOT_LINEAR = GLOT_FRAME_NAMES.index("period_scale")


# CTA-local glottis scratch. Two primal and two adjoint states, frame
# and profile accumulators, lagged aspiration bar, right-knot gradient
# carry and padding to a multiple of four words for aligned replay.
_GLOT_WORDS = 4*GLOT_STATE_WORDS+len(GLOT_FRAME_NAMES)+len(GLOT_V6_NAMES)+1+_GLOT_LINEAR
_GLOT_SCRATCH = (_GLOT_WORDS+3)//4*4
FP32, FP64 = (32, 8, 4), (6, 3, 8)
SHARED_LIMIT = 98304


class Topo:
    """One immutable grid for the reference, static body map and CUDA generator."""
    def __init__(self, name, ph, oral):
        self.name, self.ph, self.oral = name, ph, oral
        po = self.po = ph+oral
        self.lip, self.ol = po-1, oral-1
        self.OR = slice(ph,self.lip)
        tr = self.trach = po+22
        fo = self.fossa = tr+18
        self.N = fo+12
        self.fossa_node = int(2.6/8.8*ph+.5)
        self.val_node = int(4.2/8.8*ph+.5)
        self.buccal_node = ph+int(oral*.42)
        self.sublingual_node = ph+int(oral*.68)
        self.left = [*range(self.lip),*range(po,tr-1),*range(tr,fo-1),
                     fo,fo+1,fo+3,fo+4,self.fossa_node]
        self.right = [i+1 for i in self.left[:-1]]+[fo]
        self.E = len(self.left)
        # Port 0 has only a right endpoint. All other endpoints are disjoint.
        self.pl = [tr,fo-1,ph-1,self.fossa_node,self.val_node,1,
                   self.sublingual_node,self.buccal_node,po+10,po+4]
        self.pr = [tr,0,po,fo+3,*range(fo+6,fo+12)]
        self.rad = [self.lip,tr-1]
        self.trachea_edge = self.left.index(fo-2)  # /h/ reverse dipole
        # Shared neighbor order and activation for volume and closure.
        # The fixed lung endpoint never moves, seals or forms a junction.
        neighbors = [[] for _ in range(self.N)]
        def connect(l,r,kind):
            neighbors[l].append((r,kind))
            neighbors[r].append((l,kind))
        for i,(l,r) in enumerate(zip(self.left,self.right)):
            connect(l,r,int(i==self.E-1))
        for i in range(1,P):
            connect(self.pl[i],self.pr[i],i if i>=3 else 0)
        self.degree = max(map(len,neighbors))
        self.neighbor,self.kind = np.array([row+[(0,-1)]*(self.degree-len(row))
                                            for row in neighbors]).transpose(2,0,1)
        # Rust visits the trachea before the pharynx, mouth and nose.
        order = np.arange(self.N)
        order[tr:fo] -= self.N
        self.earlier = order[self.neighbor]<order[:,None]
        self.perim = np.array([1.25]*ph+[1.5]*oral+[3.2]*22+[1.]*18+
                              [1.3]*6+[1.2,1.4,1.3,1.5,0.,1.4])
        self.vper = self.perim.copy()
        self.vper[po:tr] *= 2.1
        nodes = np.arange(self.N)
        self.node = dict(perim=self.perim,hot=((nodes<tr-1)&(nodes!=self.lip))*1.,
                         rad=(nodes==self.lip)*LIP_RAD_SCALE+(nodes==tr-1),
                         nasal=(nodes==tr-1)*1.)
        self.edge = dict(vl=self.vper[self.left],vr=self.vper[self.right],
                         oral=np.isin(np.arange(self.E),range(ph,self.lip))*1.)
        self.layout = dict(p=self.N,w=self.N,y=self.N,mw=po,my=po,t1=tr,t2=tr,j=2,
                           rad_l=2,wall_lp=fo,nose=1,u=self.E,l_prev=self.E,x=self.E,
                           up=P,lp_prev=P,lungmem=1,gu=1,gf=1,oa=self.lip,
                           vs1=self.N,vs2=self.N,
                           **dict.fromkeys(_PO_STATE,po),
                           **dict.fromkeys(sorted(_ORAL-{"stop","kstop"}),self.ol),
                           **dict.fromkeys(sorted(_JS|_AS),1))
        self.PLANE = sum(self.layout.values())
        # Expand repeated static coefficients once, sum their adjoints
        # before applying the transpose of the anatomical parameterization.
        args = [_X("arg") for _ in BODY_NAMES]
        self.fields = _anatomy(args,self)
        # Sparse adjoints otherwise reserve a full register in all 128 lanes
        # for the entire replay. Only the owning lanes access these slots.
        self.small, self.n_small = {}, 0
        for key,n in {**self.layout,**{k:len(v) for k,v in self.fields.items()}}.items():
            if n<=po and key not in _BAR_SLOT and key not in _PO_STATE+_PO_FIELDS:
                self.small[key] = (self.n_small,n)
                self.n_small += n
        words = (17*self.N+10*self.E+9*P+8*self.lip+37+len(_CTRL)+64+40+self.n_small+
                 (2*len(_PO_STATE)+len(_PO_FIELDS)+6)*po)
        self.pad = -words % 4
        self.SCRATCH = words+self.pad  # align dynamic replay to 16 bytes
        self.off, self.ids, unique = {}, [], {}
        for key,row in self.fields.items():
            self.off[key] = len(self.ids)
            for value in row:
                self.ids.append(unique.setdefault(value,len(unique)))
        self.NF, self.n_unique = len(self.ids), len(unique)
        self.static = _program(args,unique)
        seeds = [_X("arg") for _ in unique]
        self.static_t = _program(args+seeds,_transpose(unique,seeds,args))

    @lru_cache(maxsize=8)
    def index(self,device):
        return torch.tensor(self.ids,dtype=torch.long,device=device)


MALE, FEMALE = Topo("male",18,18), Topo("female",15,16)
TOPOLOGIES = {t.name:t for t in (MALE,FEMALE)}
# Retain the original male layout names for direct diagnostics.
N, E, NF, PLANE, SCRATCH = MALE.N, MALE.E, MALE.NF, MALE.PLANE, MALE.SCRATCH
_LEFT, _RIGHT, _PL, _PR = MALE.left, MALE.right, MALE.pl, MALE.pr
_RAD, _OR, _PERIM, _VPER = MALE.rad, MALE.OR, MALE.perim, MALE.vper
_NODE, _EDGE, _LAYOUT, _FIELDS, _OFF = MALE.node, MALE.edge, MALE.layout, MALE.fields, MALE.off


def _topo(topo):
    return TOPOLOGIES[topo] if isinstance(topo,str) else topo


def _layout(topo,closed_loop):
    t = _topo(topo)
    return (t.PLANE + (GLOT_STATE_WORDS if closed_loop else 0),
            t.SCRATCH + (_GLOT_SCRATCH if closed_loop else 0))


def shared_bytes(k,tile,itemsize,topo=MALE,closed_loop=False):
    plane,scratch = _layout(topo,closed_loop)
    return (scratch+plane*((k+tile-1)//tile+tile))*itemsize


assert all(shared_bytes(*spec,t,loop)<SHARED_LIMIT
           for spec in (FP32,FP64) for t in (MALE,FEMALE) for loop in (False,True))


def _body49(body):
    if body.ndim!=2 or body.shape[1] not in (47,BODY_DIM):
        raise ValueError("expected body [B,47] or [B,49]")
    if body.shape[1]==BODY_DIM:
        return body
    if isinstance(body,np.ndarray):
        return np.pad(body,((0,0),(0,2)))
    return torch.nn.functional.pad(body,(0,2))


def _fixed(body,topo=MALE):
    t = _topo(topo)
    body = _body49(body)
    cuda = not isinstance(body,np.ndarray)
    xp = torch if cuda else np
    y = t.static(xp,tuple(body.T))
    zero = body[:,0]*0.
    z = [zero+x if isinstance(x,(int,float)) else x for x in y]
    if cuda:
        return torch.stack(z,1).index_select(1,t.index(body.device))
    return np.stack(z,1)[:,t.ids]


def _static_vjp(body,bars,topo=MALE):
    t = _topo(topo)
    if isinstance(body,np.ndarray):
        dst = np.zeros((len(body),t.n_unique))
        np.add.at(dst,(slice(None),t.ids),bars)
        return np.stack(t.static_t(np,(*body.T,*dst.T)),1)
    dst = body.new_zeros((len(body),t.n_unique))
    dst.index_add_(1,t.index(body.device),bars)
    return torch.stack(t.static_t(torch,(*body.T,*dst.T)),1)


def _inputs(A, open_g, Av, Psub, Ag, body, jet, xi, ph_len, or_len, art, topo=MALE, sublingual_area=None):
    """Pack native NoiseSpec sites or V7 barycentric BranchPoint controls.
    Use [B,T,5] for independent slit, sheen, low, /h/ and teeth (V7 discharge) draws.
    A single supplied sequence also works, with deterministic shifted channels.
    """
    xp = np if isinstance(A,np.ndarray) else torch
    b,f,_ = A.shape
    t = _topo(topo)
    if A.shape!=(b,f,36) or open_g.shape!=(b,f,35) or jet.shape!=(b,f,35):
        raise ValueError("expected A [B,F,36] and open_g,jet [B,F,35]")
    body = _body49(body)
    if t is FEMALE:
        cat = np.concatenate if xp is np else torch.cat
        A = cat((A[...,:t.ph],A[...,18:18+t.oral]),-1)
        open_g = cat((open_g[...,:t.ph-1],open_g[...,17:18+t.ol]),-1)
    cat = np.concatenate if xp is np else torch.cat
    legacy = body[:,36:37]<=0
    # Padding and the connector at 17 have no tube-local NoiseSpec.
    weights = cat((jet[...,:t.ph-1]*legacy[...,None],jet[...,18:18+t.ol]),-1)
    coord = [*range(t.ph-1),*range(t.ph,t.lip)]
    coord = np.array(coord) if xp is np else A.new_tensor(coord)
    level = weights.sum(-1)
    pos = (weights*coord).sum(-1)/xp.where(level>0,level,1.)
    pos = xp.where(legacy,xp.floor(pos+.5),xp.clip(pos,t.ph,t.lip-1.))
    if (ph_len is None) != (or_len is None):
        raise ValueError("supply ph_len and or_len together, in cm")
    if ph_len is None:
        ph_len = body[:,0:1]*body[:,1:2]+level*0
        or_len = body[:,0:1]*(1-body[:,1:2])+level*0
    if art is None:
        # Neutral articulation for direct tract use.
        art = xp.stack([level*0+x for x in (t.oral-3.,0.,0.,1.,0.,0.,1.)],-1)
    if art.shape not in ((b,f,7),(b,f,9),(b,f,13)):
        raise ValueError("expected ART_NAMES and optional PTK, gap and native NoiseSpec controls")
    extras = [art[...,i] if i<art.shape[-1] else level*0+default
              for i,default in enumerate((0.,-1.,0.,-1.,-1.,-1.),7)]
    if sublingual_area is None:
        sublingual_area = level*0-1.
    elif sublingual_area.shape!=(b,f):
        raise ValueError("expected sublingual_area [B,F] in cm²")
    elif xp is np:
        if not np.isfinite(sublingual_area).all() or (sublingual_area<0).any():
            raise ValueError("nonphysical sublingual_area")
    else:
        if sublingual_area.device!=A.device or sublingual_area.dtype!=A.dtype:
            raise TypeError("sublingual_area must match A device and dtype")
        torch._assert_async(((sublingual_area>=0)&torch.isfinite(sublingual_area)).all(),
                            "nonphysical sublingual_area")
    ctrl = xp.stack([ph_len,or_len,pos,level,*(art[...,i] for i in range(7)),
                     *extras,sublingual_area],-1)
    if xi.ndim==2:
        xi = xp.stack([xi,*(xp.roll(xi,n,-1) for n in (107,239,389,631))],-1)
    return (A,open_g,Av,Psub,Ag,body,ctrl,xi)


def _aux_inputs(A,topo,A_vol=None,A_min=None,sheen_ctrl=None):
    """Discard the same five female padding cells as A, before validation."""
    aux = []
    for name,x,width in (("A_vol",A_vol,36),("A_min",A_min,36),("sheen_ctrl",sheen_ctrl,3)):
        if x is not None:
            if x.shape!=(*A.shape[:2],width):
                raise ValueError(f"expected {name} [B,F,{width}]")
            if width==36 and topo is FEMALE:
                cat = np.concatenate if isinstance(A,np.ndarray) else torch.cat
                x = cat((x[...,:topo.ph],x[...,18:18+topo.oral]),-1)
            if isinstance(A,np.ndarray):
                if not np.isfinite(x).all() or (x<0).any():
                    raise ValueError(f"nonphysical {name}")
            else:
                if x.device!=A.device or x.dtype!=A.dtype:
                    raise TypeError(f"{name} must match A device and dtype")
                valid = x>=0
                torch._assert_async((valid & torch.isfinite(x)).all(),f"nonphysical {name}")
        aux.append(x)
    return tuple(aux)


def _glot_inputs(A, Ag, glot_ctrl, glot_params):
    """Pack named controls without disconnecting tensor leaves from autograd."""
    if Ag is not None:
        if glot_ctrl is not None or glot_params is not None:
            raise ValueError("supply either external Ag or closed-loop glottis controls")
        return None,None
    if glot_ctrl is None or glot_params is None:
        raise ValueError("Ag=None requires both glot_ctrl and glot_params")
    b,f = A.shape[:2]
    cpu = isinstance(A,np.ndarray)
    def array(value):
        if cpu:
            return np.asarray(value,np.float64)
        if torch.is_tensor(value) and (value.dtype!=A.dtype or value.device!=A.device):
            raise TypeError("glottis tensors must match A dtype and device")
        return torch.as_tensor(value,device=A.device,dtype=A.dtype)
    def pack(value,names,shape,defaults):
        if isinstance(value,dict):
            missing = set(names)-value.keys()-defaults.keys()
            extra = value.keys()-set(names)
            if missing or extra:
                raise ValueError(f"missing glottis fields {sorted(missing)}, unknown {sorted(extra)}")
            cols = []
            for name in names:
                col = array(value[name] if name in value else defaults[name])
                if len(shape)==1 and col.shape==(b,1):
                    col = col[:,0]
                cols.append(np.broadcast_to(col,shape) if cpu else col.expand(shape))
            x = np.stack(cols,-1) if cpu else torch.stack(cols,-1)
        else:
            x = array(value)
            if names is GLOT_FRAME_NAMES and x.shape==(*shape,len(names)-1):
                # Older packed inputs have no phrase-end creak coefficient.
                x = np.pad(x,((0,0),(0,0),(0,1))) if cpu else torch.nn.functional.pad(x,(0,1))
            if len(shape)==1 and x.shape in ((len(names),),(1,len(names))):
                x = np.broadcast_to(x,(b,len(names))) if cpu else x.expand(b,-1)
        if x.shape!=(*shape,len(names)):
            raise ValueError(f"expected glottis shape {(*shape,len(names))}, got {x.shape}")
        if cpu:
            if not np.isfinite(x).all():
                raise ValueError("nonfinite glottis input")
        else:
            torch._assert_async(torch.isfinite(x).all(),"nonfinite glottis input")
        return x
    return (pack(glot_ctrl,GLOT_FRAME_NAMES,(b,f),_FRAME_DEFAULTS),
            pack(glot_params,GLOT_V6_NAMES,(b,),{}))


def _config(xs, fs, frame_hz, ckpt_every, fp64, topo=MALE, closed_loop=False):
    if fs!=FS or not isinstance(frame_hz,int) or frame_hz<=0 or FS%frame_hz:
        raise ValueError("96 kHz solver requires an integer control rate dividing 96000")
    hop = FS//frame_hz
    b,t = xs[4].shape
    f = (t+hop-1)//hop
    shapes = ((b,f,topo.po),(b,f,topo.lip),(b,f),(b,f),(b,t),(b,BODY_DIM),(b,f,len(_CTRL)),(b,t,5))
    if not (0<b<2**31 and 0<t<2**31-256):
        raise ValueError("invalid batch or sample count")
    for x,shape in zip(xs,shapes):
        if tuple(x.shape)!=shape:
            raise ValueError(f"expected {shape}, got {tuple(x.shape)}")
    k,tile,size = FP64 if fp64 else FP32
    if ckpt_every is not None:
        k = ckpt_every
    if not isinstance(k,int) or k<1 or shared_bytes(k,tile,size,topo,closed_loop)>=SHARED_LIMIT:
        raise ValueError("checkpoint must fit in < 96 KiB")
    return hop,k


def _slots(name,length,topo=MALE):
    if name in ("j","rad_l","baf"): return topo.rad
    if name=="nose": return [topo.trach-1]
    if name in _ORAL: return topo.OR
    if name in ("gu","gf"): return slice(1,2)
    return slice(0,length)


def _width(name,topo=MALE):
    if name in _JS|_AS|_JF|_AF: return 1
    if name in _ORAL or name in ("u","l_prev","x","oa","vh","va","link"): return topo.E
    if name in ("up","lp_prev","lungmem","gu","gf","ap","plen","slit","rac","rex","la"): return P
    return topo.N


def _unpack(table,topo=MALE):
    topo = _topo(topo)
    fixed = {"_topo":topo}
    for name, row in topo.fields.items():
        length, width = len(row), _width(name,topo)
        start = topo.off[name]
        src = table[:, start:start+length]
        if length == width:
            fixed[name] = src
        else:
            arr = np.full((len(src), width), 1. if name in ("band", "baf", "k2") else 0.)
            arr[:, _slots(name, length,topo)] = src
            fixed[name] = arr
    return fixed


def _zero(b,topo=MALE):
    return {name: np.zeros((b, _width(name,topo))) for name in topo.layout}


def _weights(t, f, hop):
    i, r = divmod(t, hop)
    w = r/hop
    j = min(i+1, f-1)
    inds = (max(0, i-1), i, j, min(i+2, f-1))
    coeff = ((1-w)**3/6, (3*w**3-6*w*w+4)/6, (-3*w**3+3*w*w+3*w+1)/6, w**3/6)
    if hop==128:
        w = (r+1)/hop
        return inds,(1-w,w,0.,0.),w
    return inds, coeff, w


def _sample(xs, fixed, t, hop):
    A,g,av,ps,ag,_,ctrl,xi = xs[:8]
    vol,amin,sheen = xs[8:] if len(xs)>8 else (None,)*3
    idx,co,w = _weights(t,A.shape[1],hop)
    native = hop==128
    i,j = idx[:2] if native else idx[1:3]
    def interp(x):
        return x[:,i]+w*(x[:,j]-x[:,i])
    def geometry(x):
        return interp(x) if native else sum(u*x[:,k] for k,u in zip(idx,co))
    area, ap, dx = fixed["area"].copy(), fixed["ap"].copy(), fixed["dx"].copy()
    topo = fixed["_topo"]
    area[:,:topo.po] = geometry(A)
    ap[:,1],ap[:,2] = ag[:,t],interp(av)
    sub = interp(ctrl[:,:,-1])
    ap[:,6] = np.where(sub>=0,sub,ap[:,6])
    # NoiseSpec is rebuilt on control boundaries, never between branches.
    z = ctrl[:,idx[1]].copy()
    z[:,:2] = geometry(ctrl[:,:,:2])
    if not native:
        z[:,2:] = np.where(fixed["mix"]>0,interp(ctrl[:,:,2:]),z[:,2:])
    dx[:,:topo.ph],dx[:,topo.ph:topo.po] = z[:,0:1]/topo.ph,z[:,1:2]/topo.oral
    pressure = w*ps[:,0] if native and t<hop else interp(ps)
    out = dict(A=area,ap=ap,ps=pressure[:,None],dx=dx,ctrl=z,xi=xi[:,t],
               refresh=float(t%hop==0),dynamic_sub=sub[:,None]>=0.)
    for key,x in (("V",vol),("amin",amin)):
        if x is not None:
            out[key] = area.copy()
            # A 100/200 Hz seal knot must remain a seal at the sample itself.
            out[key][:,:topo.po] = interp(x) if key=="amin" and hop in (480,960) else geometry(x)
    if sheen is not None:
        out["sheen_ctrl"] = sheen[:,idx[1]] if native else interp(sheen)
    return out


def _inc(flow, port=False,topo=MALE):
    out = np.zeros((len(flow), topo.N))
    if port:
        out[:, topo.pr] = flow
        out[:, topo.pl[1:]] -= flow[:, 1:]
    else:
        out[:, topo.right] = flow
        out[:, topo.left[:-1]] -= flow[:, :-1]
        out[:, topo.fossa_node] -= flow[:, -1]
    return out


def _ends_add(dest, l, r, port=False,topo=MALE):
    if port:
        dest[:, topo.pr] += r
        dest[:, topo.pl[1:]] += l[:, 1:]
    else:
        dest[:, topo.right] += r
        dest[:, topo.left[:-1]] += l[:, :-1]
        dest[:, topo.fossa_node] += l[:, -1]


_PORT = dict(lung=(np.arange(P)==0)*1.,half=(np.arange(P)<3)*1.,
             kin=np.array([0.,.37,.3]+[0.]*(P-3)),ex=np.array([0.,1.,.8]+[0.]*(P-3)))


def _pick(x, pos, bar=None, dest=None):
    """Rust BranchPoint::sample, or its transpose (including moving position)."""
    last = x.shape[1]-1
    lo = np.clip(pos.astype(np.int64),0,last)
    hi = np.minimum(last,lo+1)
    r = np.arange(len(x))[:,None]
    w = pos-lo
    if bar is None:
        return x[r,lo]+w*(x[r,hi]-x[r,lo])
    dest[r,lo] += (1-w)*bar
    dest[r,hi] += w*bar
    return bar*(x[r,hi]-x[r,lo])


def _sources(c,s,old,cur):
    t = c["_topo"]
    z,white = cur["ctrl"],cur["xi"]
    if z.shape[1]==13:  # legacy direct reference calls use local oral coordinates
        z = np.pad(z,((0,0),(0,5)),constant_values=-1.)
        z[:,2] += t.ph
        z[:,2] = np.where(c["mix"][:,0]>0,z[:,2],np.floor(z[:,2]+.5))
    d = {k:z[:,i:i+1] for i,k in enumerate(_CTRL)}
    oa,ou,se = (s[k][:,:t.lip] for k in ("oa","u","se"))
    pos = d["pos"]
    j = dict(c,**s,**d)
    j.update(oral_len=t.ol,ph_count=t.ph,dx=cur["dx"][:,t.ph:t.ph+1],
             area=_pick(oa,pos),u=_pick(ou,pos),refresh=cur.get("refresh",1.),
             drop=_pick(s["p"][:,:t.lip],pos)-_pick(s["p"][:,1:t.po],pos),
             dental_white=1.732*white[:,4:5],
             harvested=_pick(se,pos),white=1.732*white[:,:1])
    jet = _run_jet(j)
    lim = dict(jet,bounded=c["mix"],sa=_pick(oa,jet["sp"]),ta=_pick(oa,jet["tp"]))
    limited = _limit.run(lim)
    proj = dict(limited,index=np.arange(t.lip),sp=jet["sp"],tp=jet["tp"])
    dip = _project.run(proj)
    a = dict(c,**s,**d)
    gain = cur.get("sheen_ctrl")
    a.update({key:0. if gain is None else gain[:,i:i+1] for i,key in enumerate(_SHEEN)})
    a["has_sheen"] = float(gain is not None)
    a.update(gu=s["gu"][:,1:2],gf=s["gf"][:,1:2],ga=old["ap"][:,1:2],bounded=c["mix"],
             dp=s["p"][:,t.fossa-1:t.fossa]-s["p"][:,:1],
             wh=1.732*white[:,1:2],wl=1.732*white[:,2:3],wa=1.732*white[:,3:4])
    asp = _aspiration.run(a)
    b = dict(s,wb=white[:,4:5])
    burst = _burst.run(b)
    for k in ("noise","allow"):
        burst[k][:,:t.lip] += dip[k]
        burst[k][:,1:2] += asp[k]
    burst["noise"][:,t.trachea_edge] += asp["back_noise"][:,0]
    out = {k:v for group in (jet,limited,asp,burst) for k,v in group.items() if k in t.layout}
    return out,burst,(j,lim,proj,a,b)


def _neighbors(c,cur):
    t = c["_topo"]
    # The active neighbor list is anatomical. In the non-conservative
    # Route A profile it includes a closed glottis and a closed velum.
    enabled = c["ap"]>0
    enabled[:,0] = True
    enabled[:,1] = c["link"][:,-1]>0
    enabled[:,6] |= cur["ap"][:,6]>0
    return enabled[:,t.kind] & (t.kind>=0)


def _step(c,s,old,cur):
    t = c["_topo"]
    L,R,pl,pr = t.left,t.right,t.pl,t.pr
    A,A0,dx,dx0,p = cur["A"],old["A"],cur["dx"],old["dx"],s["p"]
    V,V0 = cur.get("V",A),old.get("V",A0)
    amin = np.minimum(A,cur.get("amin",A))
    cell = (amin>=CLOSED)*1.
    out,drive,src = _sources(c,s,old,cur)
    edge = dict(c,**s,**t.edge)
    edge.update(A=A[:,L],B=A[:,R],dx=dx[:,L],dy=dx[:,R],
                amin_l=amin[:,L],amin_r=amin[:,R],prev_area=s["oa"],
                pl=p[:,L],pr=p[:,R],bounded=c["mix"],**drive)
    e = _series.run(edge)
    e["oa"][:,t.lip:] = 0.
    ports = dict(c,**s,**_PORT,ap=cur["ap"],ps=cur["ps"],open_l=cell[:,pl],open_r=cell[:,pr],
                 A=A[:,pl],B=A[:,pr],dx=dx[:,pl],dy=dx[:,pr],pl=p[:,pl],pr=p[:,pr])
    u = _port.run(ports)
    il = np.zeros_like(A)
    _ends_add(il,e["invL"],e["invL"],topo=t)
    _ends_add(il,u["invL"],u["invL"],True,t)
    neighbors = _neighbors(c,cur)
    eligible = amin>=SQUEEZE
    count = (neighbors & eligible[:,t.neighbor]).sum(-1)
    node = dict(c,**s,**t.node,A=A,V=V,V0=V0,dx=dx,dx0=dx0,amin=amin,cell_open=cell,
                inflow=_inc(e["flow"],topo=t)+_inc(u["portflow"],True,t),
                invsum=il,junction=(neighbors.sum(-1)>=3)*1.,neighbors=neighbors,count=count,
                min_input=cur.get("amin"),has_vol="V" in cur,dynamic_sub=cur.get("dynamic_sub",np.zeros((len(A),1),bool)))
    # Retain the rightmost minimum on ties, as in the Rust reverse scan.
    minima = np.minimum.accumulate(amin[:,:t.po][:,::-1],axis=1)[:,::-1]
    winners = np.where(minima[:,:-1]<minima[:,1:],np.arange(t.lip),t.lip)
    node["vmin_idx"] = np.pad(np.minimum.accumulate(winners[:,::-1],axis=1)[:,::-1],
                               ((0,0),(0,1)),constant_values=t.lip)
    node["vmin"] = np.ones_like(A)
    node["vmin"][:,:t.po] = minima
    node.update(_volume_gate.run(node))
    node["vscale"][:,t.po:] = 0.
    volume = _volume.run(node)
    # Only the pharynx and mouth move. Axial donors precede side links
    # and there are at most two at a single receiver. Rust adds
    # the smaller share first, starting from the local kept value.
    incoming = neighbors*volume["share"][:,t.neighbor]
    first = incoming[:,:,0]
    second = incoming[:,:,1:].sum(-1)
    node["spill"] = volume["kept"]+eligible*np.minimum(first,second)+eligible*np.maximum(first,second)
    n = _finish.run(node)
    # Rust visits open neighbors on either side of a sealed cell in-place.
    mask = neighbors*cell[:,t.neighbor]
    weights = mask/np.maximum(1,mask.sum(-1,keepdims=True))
    relax = .02*(1-cell)*(t.node["rad"]==0)*(mask.sum(-1)>0)
    nearby = np.where(t.earlier,n["pn"][:,t.neighbor],p[:,t.neighbor])
    node.update(pn=n.pop("pn"),wn=n["w"],yn=n["y"],weights=weights,
                neighbor_p=(weights*nearby).sum(-1),relax=relax)
    align = _align.run(node)
    q = (n.pop("q")+align.pop("wall_q")).sum(1)
    out.update({k:v for group in (u,e,n,align,volume) for k,v in group.items() if k in t.layout})
    return out,q,(edge,node,ports,src,e["applied"])


def _source_vjp(src,b,de,dp,d):
    j,lim,proj,a,burst = src
    t = j["_topo"]
    seeds = {k:de[k] for k in ("noise","allow")}
    bd = _burst.run(burst,dict(seeds,bhp=b["bhp"],blp=b["blp"],left=de["left"]))
    for k in ("burst","bhp","blp"):
        de[k] = bd[k]
    de["oa"] = bd["oa"]
    de["decay"] += bd["decay"]
    da = _aspiration.run(a,dict(b,back_noise=de["noise"][:,t.trachea_edge:t.trachea_edge+1],
                                 **{k:v[:,1:2] for k,v in seeds.items()}))
    for k in ("gu","gf"):
        dp[k] = np.zeros_like(dp["up"])
        dp[k][:,1:2] = da[k]
    d["p"][:,t.fossa-1:t.fossa] += da["dp"]
    d["p"][:,:1] -= da["dp"]
    dp["ap0"] = np.zeros_like(dp["ap"])
    dp["ap0"][:,1:2] = da["ga"]
    pr = _project.run(proj,{k:v[:,:t.lip] for k,v in seeds.items()})
    summed = {k:v.sum(1,keepdims=True) for k,v in pr.items()}
    dl = _limit.run(lim,dict(summed,energy=b["energy"]))
    oa = j["oa"][:,:t.lip]
    for k,key in (("sp","sa"),("tp","ta")):
        dl[k] = summed[k]+_pick(oa,lim[k],dl[key],de["oa"][:,:t.lip])
    dj = _run_jet(j,dict(b,**dl))
    for i,sign in ((0,1.),(1,-1.)):
        dj["pos"] += _pick(j["p"][:,i:i+t.lip],j["pos"],sign*dj["drop"],d["p"][:,i:i+t.lip])
    de["se"] = np.zeros_like(de["u"])
    for k,key,values in (("oa","area",oa),("u","u",burst["u"]),("se","harvested",j["se"])):
        if key in dj:
            dj["pos"] += _pick(values[:,:t.lip],j["pos"],dj[key],de[k][:,:t.lip])
    d["dx"][:,t.ph:t.ph+1] += dj["dx"]
    ctrl = np.zeros((len(oa),len(_CTRL)))
    for i,k in enumerate(_CTRL[2:],2):
        ctrl[:,i:i+1] = dj.get(k,0.)+da.get(k,0.)
    d.update({k:dj[k] for k in _JS|_JF})
    d.update({k:da[k] for k in _AS|_AF})
    return ctrl,np.concatenate([da[k] for k in _SHEEN],axis=1)


def _reverse(tape,b,dq,fixed_bars):
    edge,node,ports,src,_ = tape
    topo = node["_topo"]
    align = _align.run(node,dict(b,wall_q=dq[:,None]))
    nearby = align["neighbor_p"][:,:,None]*node["weights"]
    index = (np.arange(len(dq))[:,None,None],topo.neighbor)
    np.add.at(align["pn"],index,nearby*topo.earlier)
    d = _finish.run(node,dict(b,pn=align["pn"],q=dq[:,None],
                              w=b["w"]+align["wn"],y=b["y"]+align["yn"]))
    np.add.at(d["p"],index,nearby*~topo.earlier)
    for name in ("V","dx","mi","wi","kw","skin","hp","wall_lp"):
        d[name] = d.get(name,0.)+align[name]
    nbr = topo.neighbor
    ds = d["spill"]*(node["amin"]>=SQUEEZE)
    shares = (node["neighbors"]*ds[:,nbr]).sum(-1)
    dv = _volume.run(node,dict(b,kept=d["spill"],share=shares))
    for name in ("V","V0","dx","dx0","amin","trapped_vol"):
        d[name] = d.get(name,0.)+dv[name]
    vg = _volume_gate.run(node,dict(vscale=dv["vscale"]))
    d["k2"] += vg["k2"]
    np.add.at(d["amin"],(np.arange(len(dq))[:,None],node["vmin_idx"]),vg["vmin"][:,:topo.po])
    z,inv = d["inflow"],d["invsum"]
    du = z[:,topo.pr].copy()
    du[:,1:] -= z[:,topo.pl[1:]]
    di = inv[:,topo.pr].copy()
    di[:,1:] += inv[:,topo.pl[1:]]
    dp = _port.run(ports,dict(b,portflow=du,invL=di))
    de = _series.run(edge,dict(b,flow=z[:,topo.right]-z[:,topo.left],
                               invL=inv[:,topo.left]+inv[:,topo.right],applied=0.))
    for name,l,r in (("A","A","B"),("dx","dx","dy"),("p","pl","pr")):
        _ends_add(d[name],dp[l],dp[r],True,topo)
        _ends_add(d[name],de[l],de[r],topo=topo)
    _ends_add(d["amin"],de["amin_l"],de["amin_r"],topo=topo)
    ctrl,sheen = _source_vjp(src,b,de,dp,d)
    # Static branches share A. When supplied, the moving minimum is
    # clamped to the current area. A tie belongs to the minimum input.
    own_min = np.zeros_like(d["A"],bool)
    if node["min_input"] is not None:
        own_min[:,:topo.po] = (node["min_input"]<=node["A"])[:,:topo.po]
    d["A"] += ~own_min*d["amin"]
    d["amin"] *= own_min
    start = topo.po if node["has_vol"] else 0
    d["A0"] = np.zeros_like(d["A"])
    d["A"][:,start:] += d["V"][:,start:]
    d["A0"][:,start:] = d["V0"][:,start:]
    ctrl[:,-1] = dp["ap"][:,6]*node["dynamic_sub"][:,0]
    def owner(name):
        return de if _width(name,topo)==topo.E else dp if _width(name,topo)==P else d
    de["opening"] = np.zeros_like(de["u"])  # no derivative through a discrete test
    prev = {name:owner(name)[name] for name in topo.layout}
    for name,n in topo.layout.items():
        if n<_width(name,topo):
            sl = _slots(name,n,topo)
            v = np.zeros_like(prev[name])
            v[:,sl] = prev[name][:,sl]
            prev[name] = v
    for name,row in topo.fields.items():
        start = topo.off[name]
        if name in ("area","dx"):
            k = "A" if name=="area" else "dx"
            fixed_bars[:,start+topo.po:start+topo.N] += d[k][:,topo.po:]+d[k+"0"][:,topo.po:]
        elif name=="ap":
            v = dp["ap"]+dp["ap0"]
            v[:,1:3] = 0.
            v[:,6] *= ~node["dynamic_sub"][:,0]
            fixed_bars[:,start:start+P] += v
        else:
            bar = owner(name)[name]
            if np.ndim(bar):  # discrete tests have a constant zero cotangent
                fixed_bars[:,start:start+len(row)] += bar[:,_slots(name,len(row),topo)]
    return (prev,(d["A"],dp["ap"],d["dx"],d["V"],d["amin"],sheen),
            (d["A0"],dp["ap0"],d["dx0"],d["V0"]),dp["ps"],ctrl,node["mix"])


def _scatter(topo,grads,hop,t,geom,ps=None,ctrl=None,mix=None):
    A,_,av,p,ag,_,z,vol,amin,sheen = grads
    idx,co,w = _weights(t,A.shape[1],hop)
    dl = np.stack((geom[2][:,:topo.ph].mean(1),geom[2][:,topo.ph:topo.po].mean(1)),1)
    for i,u in zip(idx,co):
        A[:,i] += u*geom[0][:,:topo.po]
        z[:,i,:2] += u*dl
        if vol is not None:
            vol[:,i] += u*geom[3][:,:topo.po]
        if ps is not None and amin is not None and hop not in (480,960):
            amin[:,i] += u*geom[4][:,:topo.po]
    ag[:,t] += geom[1][:,1]
    native = hop==128
    for m,(i,u) in enumerate(zip(idx[:2] if native else idx[1:3],(1-w,w))):
        av[:,i] += u*geom[1][:,2]
        if ps is not None:
            if not (native and t<hop and m==0):
                p[:,i] += u*ps[:,0]
            z[:,i,-1] += u*ctrl[:,-1]
            if hop in (480,960) and amin is not None:
                amin[:,i] += u*geom[4][:,:topo.po]
            if not native:
                z[:,i,2:-1] += u*(mix>0)*ctrl[:,2:-1]
                if sheen is not None:
                    sheen[:,i] += u*geom[5]
    if ps is not None:
        z[:,idx[1],2:-1] += (native | (mix<=0))*ctrl[:,2:-1]
        if native and sheen is not None:
            sheen[:,idx[1]] += geom[5]


def ref_fdtd_v4_f64(A, open_g, Av, Psub, Ag, body, jet, xi, fs=FS, frame_hz=100,
                    grad_output=None, ph_len=None, or_len=None, art=None, topo=None, *,
                    A_vol=None, A_min=None, sheen_ctrl=None, sublingual_area=None,
                    glot_ctrl=None, glot_params=None, return_ag=False):
    """Return Q [B,T] and VJPs in argument order, skipping xi and absent
    controls. Explicit lengths replace body L and phi, including in the VJP.
    For Ag=None omit the Ag partial and append packed glot_ctrl and glot_params
    bars in GLOT_FRAME_NAMES and GLOT_V6_NAMES order. With return_ag=True
    return (Q, gradients, actual_Ag) for aperture diagnostics.
    """
    gc,gp = _glot_inputs(np.asarray(A),Ag,glot_ctrl,glot_params)
    def result(q,grads):
        if gc is not None and grads is not None and not isinstance(glot_ctrl,dict):
            width = np.shape(glot_ctrl)[-1]
            grads = (*grads[:-2],grads[-2][...,:width],grads[-1])
        return (q,grads,raw[4]) if return_ag else (q,grads)
    if gc is not None:
        Ag = np.zeros(np.shape(xi)[:2],np.float64)
    raw = tuple(None if x is None else np.asarray(x,np.float64) for x in
                (A,open_g,Av,Psub,Ag,body,jet,xi,ph_len,or_len,art,A_vol,A_min,sheen_ctrl,sublingual_area,gc,gp))
    if grad_output is not None:
        grad_output = np.asarray(grad_output, np.float64)
        if grad_output.shape != raw[4].shape or not np.isfinite(grad_output).all():
            raise ValueError("expected finite grad_output [B,T]")
    if topo is None:
        female = raw[5][:,2]<.95
        if female.any() and not female.all():
            q = np.empty_like(raw[4])
            grads = None
            for mask,grid in ((~female,MALE),(female,FEMALE)):
                rows = tuple(None if x is None else x[mask] for x in raw)
                dy = None if grad_output is None else grad_output[mask]
                q[mask],partial = _ref_grid(rows,fs,frame_hz,dy,grid)
                if gc is not None and return_ag:
                    Ag[mask] = rows[4]
                if partial is not None:
                    if grads is None:
                        grads = tuple(np.empty((len(q),*x.shape[1:])) for x in partial)
                    for dst,src in zip(grads,partial):
                        dst[mask] = src
            return result(q,grads)
        topo = FEMALE if female.all() else MALE
    return result(*_ref_grid(raw,fs,frame_hz,grad_output,_topo(topo)))


def _ref_grid(raw,fs,frame_hz,grad_output,topo):
    jet,ph_len,art = raw[6],raw[8],raw[10]
    slots = [*range(topo.ph-1),*range(18,18+topo.ol)]
    xs = _inputs(*raw[:11],topo,raw[14])
    gc,gp = raw[15:]
    loop = gc is not None
    hop, k = _config(xs, fs, frame_hz, None, True,topo,loop)
    A, g, av, ps, ag, body, ctrl, xi = xs
    if not all(np.isfinite(x).all() for x in (*xs,jet[...,slots])):
        raise ValueError("nonfinite input")
    if ((A < 0).any() or (g < 0).any() or (g > 1).any() or (av < 0).any()
            or (ag < 0).any() or (jet[...,slots] < 0).any() or (abs(xi) > 1).any()
            or (body < 0).any() or (body[:, [0,1,2,3,4,5,6,8,9,10]] <= 0).any()
            or (body[:, 1] >= 1).any() or (ctrl[:,:,:2] <= np.array([topo.ph,topo.oral])*C*H).any()):
        raise ValueError("nonphysical area, aperture, excitation or anatomy")
    packed = _fixed(body,topo)
    aux = _aux_inputs(raw[0],topo,*raw[11:14])
    xs += aux
    c = _unpack(packed,topo)
    s, q, starts = _zero(len(A),topo), np.empty_like(ag), []
    folds = None
    if loop:
        advance,transpose = _glot_program()
        ns,nf = GLOT_STATE_WORDS,len(GLOT_FRAME_NAMES)
        folds = tuple(np.full(len(A),v) for v in _glot_initial().values())
        profile = tuple(gp.T)
        sub,supra = topo.pl[1],topo.pr[1]

        def tick(s,folds,t):
            # At 750 Hz each row already contains this block's realized F0.
            i,r = divmod(t,hop)
            j,w = min(i+1,gc.shape[1]-1),r/hop
            frame = gc[:,i]
            if hop!=128 and j!=i and r:
                frame = frame.copy()
                cur = frame[:,:_GLOT_LINEAR]
                cur += w*(gc[:,j,:_GLOT_LINEAR]-cur)
            else:
                w = 0.
            dp = s["p"][:,sub]-s["p"][:,supra]
            args = (*folds,*frame.T,*profile,dp)
            out = advance(np,args)
            return out[:-1],out[-1],(args,i,j,w)

    old = None
    for t in range(q.shape[1]):
        if grad_output is not None and t % k == 0:
            starts.append((s,folds))
        if loop:
            folds,ag[:,t],_ = tick(s,folds,t)
        cur = _sample(xs, c, t, hop)
        if t==0: old = cur
        s, q[:, t], _ = _step(c, s, old, cur)
        old = cur
    if grad_output is None:
        return q, None
    grads = [np.zeros_like(x) for x in xs[:7]]
    grads.extend(None if x is None else np.zeros_like(x) for x in aux)
    db, b = np.zeros_like(packed), _zero(len(A),topo)
    if loop:
        bgc,bgp = np.zeros_like(gc),np.zeros_like(gp)
        carry = (0.,)*ns
    for start in reversed(range(0, q.shape[1], k)):
        s,folds = starts.pop()
        old = _sample(xs, c, max(0, start-1), hop)
        replay = []
        for t in range(start, min(start+k, q.shape[1])):
            gtape = None
            if loop:
                folds,_,gtape = tick(s,folds,t)
            cur = _sample(xs, c, t, hop)
            s, _, tape = _step(c, s, old, cur)
            replay.append((t, tape, gtape))
            old = cur
        for t, tape, gtape in reversed(replay):
            b, cur, prev, psb, jb, mix = _reverse(tape, b, grad_output[:, t], db)
            _scatter(topo, grads, hop, t, cur, psb, jb, mix)
            _scatter(topo, grads, hop, max(0, t-1), prev)
            if loop:
                # Both the current port and the next tick's aspiration
                # have contributed to dAg[t], including across checkpoints.
                args,i,j,w = gtape
                bars = transpose(np,(*args,*carry,grads[4][:,t]))
                carry = bars[:ns]
                dx = np.stack(np.broadcast_arrays(*bars[ns:ns+nf]),-1)
                bgc[:,i] += dx
                if w:
                    right = w*dx[:,:_GLOT_LINEAR]
                    bgc[:,i,:_GLOT_LINEAR] -= right
                    bgc[:,j,:_GLOT_LINEAR] += right
                bgp += np.stack(np.broadcast_arrays(*bars[ns+nf:-1]),-1)
                b["p"][:,sub] += bars[-1]
                b["p"][:,supra] -= bars[-1]
    grads[5] = _static_vjp(body, db,topo)[:,:raw[5].shape[1]]
    if topo is FEMALE:
        for j in (0,7,8):
            a = grads[j]
            if a is not None:
                grads[j] = np.zeros_like(raw[0])
                grads[j][...,:topo.ph],grads[j][...,18:18+topo.oral] = a[...,:topo.ph],a[...,topo.ph:]
        g,grads[1] = grads[1],np.zeros_like(raw[1])
        grads[1][...,:topo.ph-1],grads[1][...,17:18+topo.ol] = g[...,:topo.ph-1],g[...,topo.ph-1:]
    aux_grads,grads = grads[7:],grads[:7]
    dc = grads.pop()
    dj = np.zeros_like(jet)
    legacy = body[:,36:37,None]<=0.
    dj[:,:,:topo.ph-1] = legacy*dc[:,:,3:4]
    dx = np.arange(topo.ph,topo.lip)-ctrl[:,:,2:3]
    dj[:,:,18:18+topo.ol] = dc[:,:,3:4]+np.where(legacy,0.,dc[:,:,2:3]*dx
                                        /np.where(ctrl[:,:,3:4]>0,ctrl[:,:,3:4],1.))
    grads.append(dj)
    if ph_len is None:
        dl,dr = dc[:,:,0].sum(1),dc[:,:,1].sum(1)
        grads[5][:,0] += body[:,1]*dl+(1-body[:,1])*dr
        grads[5][:,1] += body[:,0]*(dl-dr)
    else:
        grads.extend([dc[:,:,0],dc[:,:,1]])
    if art is not None: grads.append(dc[:,:,4:4+art.shape[-1]])
    grads.extend(x for x in aux_grads if x is not None)
    if raw[14] is not None: grads.append(dc[:,:,-1])
    if loop:
        del grads[4]
        grads.extend((bgc,bgp))
    return q,tuple(grads)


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
def _rust_fir():
    # decimator.rs:6-37, including the terminating I0 term.
    def i0(x):
        total = term = 1.
        for i in range(1,30):
            term *= (x/(2*i))**2
            total += term
            if term<1.e-12*total:
                break
        return total
    taps = []
    base = i0(8.5)
    for i in range(49):
        x,r = i-24,i/24.-1.
        sinc = math.sin(2*PI*.23*x)/(PI*x) if x else .46
        taps.append(sinc*(i0(8.5*math.sqrt(max(0.,1.-r*r)))/base))
    return np.array(taps)/sum(taps)


_FIR = _rust_fir()
_CENTERED = np.sinc(np.arange(-127,128)*(44000./FS))*np.kaiser(255,8.6)
_CENTERED /= _CENTERED.sum()
_DC = math.exp(-2*PI*25/48000)
_HOLD = 1200
_RELEASE = math.exp(-1/(.2*48000))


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


def _fir(x,causal_fir=True):
    taps,start = (_FIR,0) if causal_fir else (_CENTERED,127)
    return np.stack([np.convolve(r,taps,"full")[start:start+len(r)] for r in x])


def _dc_ref(x):
    y = np.empty_like(x)
    last = prev = 0.
    for i,v in enumerate(x.T):
        last = v-prev+_DC*last
        y[:,i] = last
        prev = v
    return y


def _limit_ref(x,bar):
    # human_voice.rs:2967-2983. The last reset owns the envelope gradient.
    y = np.empty_like(x)
    dx = None if bar is None else np.zeros_like(x)
    for i,row in enumerate(x):
        peak,hold,owner = 0.,0,0
        for j,v in enumerate(row):
            if abs(v)>=peak:
                peak,hold,owner = abs(v),_HOLD,j
            elif hold:
                hold -= 1
            else:
                peak *= _RELEASE
            gain = .75/peak if peak>.75 else 1.
            u = gain*v
            # Even on a release sample |u| <= .75/_RELEASE < .85.
            y[i,j] = u
            if bar is not None:
                dx[i,j] += bar[i,j]*gain
                if peak>.75:
                    dx[i,owner] -= bar[i,j]*u/row[owner]
    return y,dx


def _peak_limit(x):
    # Within hold+1 samples only the incoming envelope can decay. From
    # the first reset onward the envelope is just the running maximum.
    size = _HOLD+1
    step = torch.arange(1,size+1,device=x.device)
    peak = x.new_zeros((len(x),1))
    hold = torch.zeros_like(peak,dtype=torch.long)
    out = []
    for block in x.split(size,1):
        t = step[:block.shape[1]]
        n = (t-hold).clamp_min(0)
        av = block.abs()
        hit = av>=peak*_RELEASE**(n-1).clamp_min(0).to(x.dtype)
        reset = hit.cumsum(1)>0
        value,idx = torch.cummax(torch.where(reset,av,-1.),1)
        env = torch.where(reset,value,peak*_RELEASE**n.to(x.dtype))
        out.append(block*torch.where(env>.75,.75/env.clamp_min(.75),1.))
        peak = env[:,-1:]
        hold = torch.where(reset[:,-1:],size+idx[:,-1:]-len(t),(hold-len(t)).clamp_min(0))
    return torch.cat(out,1)


def _echo(x, taps, transpose=False):
    y = np.zeros_like(x)
    for d in np.flatnonzero(taps[:x.shape[1]]):
        if transpose:
            y[:, :-d] += taps[d]*x[:, d:]
        else:
            y[:, d:] += taps[d]*x[:, :-d]
    return y


def ref_propagate_48k_f64(Q, params=None, grad_output=None, dist_cm=100., *,
                          causal_fir=True, dc_block=True, rust_gain=False,
                          spoken_level=1., use_limiter=False, **kwargs):
    """Return (audio, None) or (audio, (dQ, per-example [B,9] control VJP))."""
    q = np.asarray(Q, np.float64)
    if q.ndim != 2 or not q.shape[1] or q.shape[1] % 2 or not dist_cm > 0:
        raise ValueError("expected even [B,T] at 96 kHz and positive distance")
    values, coeff = _coefficients(q, params, kwargs, np)
    scale = FS*5.5e-7*np.asarray(spoken_level).reshape(-1,1) if rust_gain else RHO*FS/(4*PI*dist_cm)
    raw = _fir(np.diff(q,axis=1,prepend=0.),causal_fir)[:,int(causal_fir)::2]*scale
    stages = [_dc_ref(raw) if dc_block else raw]
    for i in range(0, 25, 5):
        stages.append(_iir(stages[-1], coeff[i:i+5]))
    wet, mix = coeff[-2:]
    y = stages[-1]
    early, velvet = (_echo(y, taps) for taps in _TAPS)
    taps = early+mix*(velvet-early)
    refl = _iir(wet*taps, coeff[25:30])
    bar = None if grad_output is None else np.asarray(grad_output,np.float64)
    if bar is not None and bar.shape!=y.shape:
        raise ValueError("grad_output shape mismatch")
    audio = y+refl
    if use_limiter:
        audio,bar = _limit_ref(audio,bar)
    if bar is None:
        return audio,None
    d, dc = _iir_t(wet*taps, refl, coeff[25:30], bar)
    dc += [(d*taps).sum(1, keepdims=True), (d*wet*(velvet-early)).sum(1, keepdims=True)]
    d = bar+_echo(d*wet*(1-mix), _TAPS[0], True)+_echo(d*wet*mix, _TAPS[1], True)
    for i in reversed(range(5)):
        d, di = _iir_t(stages[i], stages[i+1], coeff[5*i:5*i+5], d)
        dc = di+dc
    controls = np.concatenate(_COEF_T(np, values+dc), 1)
    up = np.zeros_like(q)
    if dc_block:
        d = _dc_ref(d[:,::-1])[:,::-1]
    up[:,int(causal_fir)::2] = d
    filtered = _fir(up[:,::-1],causal_fir)[:,::-1]
    dq = -scale*np.diff(filtered,axis=1,append=0.)
    return audio,(dq,controls)


@lru_cache(maxsize=12)
def _filters(device, dtype, causal_fir=True):
    with torch.inference_mode(False):
        return tuple(torch.as_tensor(x, device=device, dtype=dtype) for x in (_FIR if causal_fir else _CENTERED, _TAPS))


def radiate_and_decimate_48k(Q, fs=FS, dist_cm=100., *, causal_fir=True, rust_gain=False, spoken_level=1.):
    """Difference the aligned flows once, then decimate at Rust's odd phase."""
    if fs != FS or Q.ndim != 2 or not Q.shape[1] or Q.shape[1] % 2 or not dist_cm > 0:
        raise ValueError("expected even [B,T] at 96 kHz and positive distance")
    p = torch.diff(Q,dim=1,prepend=torch.zeros_like(Q[:,:1]))
    taps,_ = _filters(Q.device,Q.dtype,causal_fir)
    if causal_fir:
        # Left-pad by 48, skip the even window, then stride by two.
        p = torch.nn.functional.pad(p,(48,0))[:,1:]
    y = torch.nn.functional.conv1d(p[:,None],taps.flip(0)[None,None],
                                   stride=2,padding=0 if causal_fir else 127)[:,0]
    if rust_gain:
        level = torch.as_tensor(spoken_level,device=Q.device,dtype=Q.dtype).reshape(-1,1)
        return y*(fs*5.5e-7*level)
    return y*(RHO*fs/(4*PI*dist_cm))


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
    h = b0*d+b1*padded[..., 1:-1]+b2*padded[..., :-2]
    return _conv(x, h.to(x.dtype))


def _conv(x, h):
    n = 1 << (x.shape[-1]+h.shape[-1]-2).bit_length()
    return torch.fft.irfft(torch.fft.rfft(x, n)*torch.fft.rfft(h, n), n)[..., :x.shape[-1]]


def radiate_and_propagate_48k(Q, params=None, fs=FS, dist_cm=100., *,
                              causal_fir=True, dc_block=True, rust_gain=False,
                              spoken_level=1., use_limiter=False, **kwargs):
    """Differentiable [B,T] -> [B,T/2]. Default gain keeps the training scale.
    For Rust audio set rust_gain and use_limiter, and supply spoken_level
    (.62 male, .525 female). Disable causal_fir and dc_block for v4 timing.
    """
    y = radiate_and_decimate_48k(Q,fs,dist_cm,causal_fir=causal_fir,
                                rust_gain=rust_gain,spoken_level=spoken_level)
    if dc_block:
        pole = y.new_tensor(-_DC,dtype=torch.float64)
        y = _fft_iir(y,(1.,-1.,0.,pole,0.),first=True)
    _, coeff = _coefficients(Q, params, kwargs, torch)
    for i in range(0, 25, 5):
        y = _fft_iir(y, coeff[i:i+5], i == 0)
    wet, mix = coeff[-2:]
    _, taps = _filters(y.device, y.dtype)
    h = wet*(taps[0]+mix*(taps[1]-taps[0]))
    audio = y+_fft_iir(_conv(y,h.to(y.dtype)),coeff[25:30])
    return _peak_limit(audio) if use_limiter else audio


# Deterministic V6 fold model. The Rust motor and the sampled tract are
# separate: dp may be supplied at 96 kHz, Psub always sets respiratory effort.
GL_Y = (.06943184420297371,.33000947820757187,.6699905217924281,.9305681557970263)
GL_W = (.17392742256872692,.3260725774312731,.3260725774312731,.17392742256872692)
GL_BOW = (.42048828412516396,.9467164552087643,.9467164552087643,.42048828412516396)
_WB = tuple(w*b for w,b in zip(GL_W,GL_BOW))
_POST = sum(w*y*y for w,y in zip(_WB,GL_Y))/sum(_WB)
def _gl_pos(x, a, b):
    # _X's pos is strict. Its predicate is a discrete choice in the transpose.
    if isinstance(x, _X):
        return _if(x, a, b)
    if not torch.is_tensor(a) and not torch.is_tensor(b):
        a = x.new_tensor(a)
    return torch.where(x > 0, a, b)


def _gl_lo(x, a):
    return _max(x, a) if isinstance(x, _X) else x.clamp_min(a)


def _gl_hi(x, a):
    return _min(x, a) if isinstance(x, _X) else x.clamp_max(a)


def _gl_clip(x, a, b):
    return _gl_hi(_gl_lo(x, a), b)


def _gl_smooth(a, b, x):
    u = _gl_clip((x - a) / (b - a), 0., 1.)
    return u * u * (3 - 2 * u)


def _gl_exp(x):
    return _exp(x) if isinstance(x, _X) else torch.exp(x)


def _gl_octaves(ref, base):
    x = ref / base
    v = _X("log", x) / math.log(2.) if isinstance(x, _X) else torch.log2(x)
    return _gl_lo(v, 0.)


def _gl_anatomy(p):
    # Same discrete body selection as _prepare_controls. Learning openPhase
    # changes contact spread, not the speaker's pressure threshold.
    return _gl_pos(.95 - p["k"], 1., 0.)


def _gl_gate(dp_sm, prior_static, prior_closed, p):
    k2 = p["k"] * p["k"]
    thr = (3. + .4 * _gl_anatomy(p)) * CM_H2O
    adduct = 1. - _gl_smooth(.08 * k2, .22 * k2, prior_static)
    return _gl_smooth(.8 * thr, 1.6 * thr, dp_sm), adduct * (1. - prior_closed)


def _gl_effort(pressure_cm):
    return _gl_clip((abs(pressure_cm) - 2.2) / 10., 0., 1.)


def _gl_tail_rel(tail, p):
    return _gl_clip(1. + 4.5 * (.040 + .005 * _gl_anatomy(p)), 0., 1.8) * tail


def _gl_motor(base, delta, gain, lower, upper):
    # H:3514-18 skips the *outer* clamp for a zero residual. Retain the
    # derivative at zero where base is already inside the legal interval.
    value = base + gain * _gl_clip(delta, -.20, .20)
    return _gl_pos(abs(delta), _gl_clip(value, lower, upper), value)


def _gl_gap_target(x, p, amplitude):
    gap = _gl_clip(p["posteriorGap"] + .015 * _gl_tail_rel(x["tail"], p), 0., .10)
    gap = _gl_clip(gap + _gl_clip(x["s_asp"], 0., .085), 0., .14)
    gap = _gl_motor(gap, x["d_gap"], .08, 0., .12)
    return _gl_lo(gap * amplitude * _POST, 0.)


def _gl_cache_values(x, p, dp_cycle, voice, prior_static, traced):
    """H:3348-3433,3514 and G:741-938. Arguments are sampled at cache fill."""
    delta = _gl_effort(x["effort_pressure"]) - .5
    td, bd = p["tension"] - .5, p["brightness"] - .25
    son = .60 * p["sonorantShadeScale"] * x["sonorant"]
    tail, sd = x["tail"], x["source_drift"]
    bias = _gl_clip(p["adductionBias"] - .16 * td + (.08 + .005 * _gl_anatomy(p)) * tail,
                 -.34, .24)
    bias = _gl_clip(bias + _gl_clip(x["s_oq"], -.24, .28), -.38, .34)
    base = _gl_lo(x["oq"] - .18 * delta + bias + sd, .28)
    hr = _gl_clip((.91 - base) / .30, .22, 1.)
    norm = _gl_clip(dp_cycle / _DP0, .30, 1.40)
    drop, lift = _gl_lo(1. - norm, 0.), _gl_lo(norm - 1., 0.)
    obs = 1. - _gl_clip(p["obstruentProtect"], 0., 1.) * (1. - _gl_clip(x["vowel_gate"], 0., 1.))
    dd = drop * obs
    soft = (1. - _gl_smooth(.15, .90, voice)) * obs
    pc, oc = p["dpCouple"], p["onsetCouple"]
    d = _gl_clip(p["oqDyn"], .40, 2.40)
    modern = abs(p["oqDyn"] - 1.)
    down = _gl_pos(modern, _gl_clip((base - .32) / .30, .25, 1.), hr)
    pt = pc * (.24 * dd - _gl_pos(modern, .14, .06) * lift)
    ot = oc * .18 * soft
    q = base + d * (_gl_pos(-pt, down, hr) * pt + _gl_pos(-ot, down, hr) * ot)
    q = _gl_lo(q, _gl_pos(modern, .22, .25)) + .98 * _gl_lo(prior_static, 0.)
    ref = _gl_clip(x["f0_hz"], 55., 420.)
    hi = _gl_octaves(ref, 180.)
    hf = _gl_clip(p["highF0Smooth"], 0., 1.)
    q = q + .36 * hi + hf * (_gl_lo(.855 - q, 0.) * (1. - _gl_exp(-.72 * hi)) - .36 * hi)
    cap = _gl_clip(p["v6OqCap"], .65, .88)
    knee = cap - .14
    q = _gl_pos(q - knee, knee + .14 * (1. - _gl_exp(-(q - knee) / .14)), q)
    q = _gl_hi(_gl_lo(q, .24), cap) * (1. - x["fry"]) + .16 * x["fry"]

    lag = _gl_clip(p["mucosalLag"] + .06 * bd, -.08, .10)
    sk0 = x["skew"] + lag
    sk = _gl_clip(sk0 - .08 * sd - pc * .05 * drop, .45, .80)
    if traced:
        sh = _gl_clip(x["sharp"], .24, .96)  # Already zip_sharp, not closure_sharpness.
    else:
        sh2 = _gl_clip(p["skew2"] + .25 * td + .20 * bd - .18 * son, .30, .95)
        dyn = d * (.12 * delta - pc * (.26 * dd - _gl_pos(modern, .14, .08) * lift)
                   - oc * .22 * soft)
        sh = _gl_clip(sh2 + .35 * (x["sharp"] * (1. - .42 * son) - .35) + dyn - .25 * sd,
                   .24, .96)
    dz = 1. + d * (pc * (.65 * dd - _gl_pos(modern, .28, .15) * lift) + oc * .55 * soft)
    df = 1. + d * (pc * (.50 * dd - _gl_pos(modern, .24, .12) * lift) + oc * .45 * soft)
    rel = _gl_tail_rel(tail, p)
    wedge = _gl_clip(p["zipperWedgeMs"] * (1. - .35 * bd) * (1. + .35 * son + .22 * rel),
                  .05, .55)
    fillet = _gl_clip(p["returnFilletMs"] * (1. - .35 * bd) * (1. + .30 * son + .20 * rel),
                   .02, .28)
    contact = _gl_pos(x["contact"] - 1.e-6, _gl_hi(x["contact"], 1.), 0.)
    extra = p["openPhase"] * contact * _gl_clip(p["femaleContactWiden"], 0., 1.5)
    wedge = _gl_hi(wedge * (1. + extra / (1. - _gl_clip(sk0, .45, .80))), .55)
    high = 1. / (1. + .35 * hf * _gl_octaves(ref, 195.))
    zw = _gl_clip(wedge * high * (1. - .30 * delta + .8 * sd) * _gl_lo(dz, .50), .04, 1.30)
    ef = _gl_clip(fillet * high * (1. - .25 * delta) * _gl_lo(df, .50), .02, .85)
    ef = _gl_clip(ef / (1. + .28 * _gl_clip(p["closureRebound"], 0., 1.) * _gl_octaves(ref, 170.)),
               .02, .85)
    rj = _gl_clip(x["return_jitter"], -.45, .55)
    zw = _gl_clip(zw * (1. + .70 * rj), .04, 1.30)
    ef = _gl_clip(ef * (1. + rj), .02, .85)
    asym = p["glottalReturnAsym"] + _gl_clip(x["s_asym"], -.48, .48)
    asym = _gl_pos(abs(x["s_asym"]), _gl_clip(asym, -.64, .64), asym)
    asym = _gl_motor(asym, x["d_asym"], 1., -.6, .8)
    hz = _gl_clip(x["f0_hz"] / x["period_scale"], 45., 480.)
    return dict(q=q, sk=sk, sh=sh, zw=zw, ef=ef, hz=hz, asym=asym,
                cycle_period_scale=x["period_scale"], cycle_amp=x["cycle_amp"])


def _gl_area(pulse, dp, p, s):
    ac = _gl_clip((dp - s["dp_sm"]) / _DP0, -1.2, 1.2)
    pulse = _gl_clip(pulse * (1. + .25 * p["subglottalCouple"] * ac), 0., 1.35)
    vib = s["amp_sm"] * s["cycle_amp"] * s["voicing_sm"] * pulse
    gap = s["gap_sm"] * s["voicing_sm"] * (1. - _gl_hi(pulse, 1.))
    return _gl_lo(vib + (s["static_sm"] + gap) * (1. - .92 * s["closure_sm"]), 0.)


def _glot_slice(c, p, y):
    ph = c["phase"]
    scale = c["hz"] * .001
    width = _gl_clip(scale * c["zw"], .004, .28)
    eps = _gl_clip(scale * c["ef"], .002, .24)
    centre = _gl_hi(c["q"], .95 - width * (GL_Y[3] - .5))
    reb = _gl_clip(p["closureRebound"], 0., 1.)
    acc = _gl_clip(.58 + c["asym"] + .20 * reb, 0., .98)
    sh = c["sh"]
    slope = .5 * math.pi * sh * (1. + acc)
    exponent = 2. * _gl_clip(p["openSkew"], .55, 1.85)
    contact = centre + width * (y - .5)
    tp = contact * c["sk"]
    tc = contact - tp
    eps2 = _gl_lo(slope * eps / tc, .008) ** 2
    end = (1. - tp) / tc

    def rounded(z):
        return .5 * (z + _sqrt(z * z + eps2))

    floor = rounded(_gl_lo(-slope * _gl_lo(end - 1., 0.), -2.))
    # sin² avoids cancellation at phase zero. Guard the log in *both*
    # branches, since SSA evaluates the unused opening during closure.
    sine = abs(_X("sinpi", .5 * ph / tp))
    opening = _gl_pos(ph, _gl_exp(exponent * _X("log", _gl_lo(sine, 1.e-20))), 0.)
    u = (ph - tp) / tc
    ua = u * (1. - acc + acc * u)
    raw = _gl_pos(u - 1., _gl_lo(-slope * (u - 1.), -2.),
               (1. - sh) * (.5 + .5 * _X("cospi", ua))
               + sh * _X("cospi", .5 * ua))
    val = _gl_lo(rounded(raw) - floor, 0.) / (rounded(1.) - floor)
    hi = _gl_hi(end, 1.38)
    rt = _gl_clip((u - .78) / (hi - .78), 0., 1.)
    arrest = .055 * reb * _X("sinpi", rt) ** 2 * _gl_exp(-1.8 * rt)
    inside = _gl_hi(_gl_hi(u - .78, hi - u), hi - .84)
    val = _gl_pos(inside, val + arrest * (1. - val), val)
    taper = _gl_clip(contact + .015, .88, .955)
    return _gl_pos(tp - ph, opening, val) * (1. - _gl_smooth(taper, 1., ph))


def _glot_tick(s, x, p, dp):
    """Advance pressure, prior-state voicing, compensated phase and tissue poles."""
    n = {}
    n["dp_sm"] = s["dp_sm"] + _DP_A * (dp - s["dp_sm"])
    acc, cnt = s["dp_acc"] + dp, s["dp_cnt"] + 1.
    pg, ag = _gl_gate(n["dp_sm"], s["static_sm"], s["closure_sm"], p)
    target = pg * ag * x["voicing"]
    n["voicing_sm"] = s["voicing_sm"] + _VOICE_A * (target - s["voicing_sm"])

    # Accumulate in Hz-samples so integer periods land on FS exactly, even
    # when f0/FS isn't representable. Carry addition and conversion residuals
    # separately from the bounded, normalized phase stored for the zipper.
    previous = s["phase"] * FS
    step = x["f0_hz"] / s["cycle_period_scale"] + s["phase_err"]
    advanced = previous + step
    wrap = _gl_pos(FS - advanced, 0., 1.)  # >=, including an exact crossing
    remainder = advanced - FS * wrap
    n["phase"] = remainder / FS
    n["phase_err"] = ((previous - advanced) + step) + (remainder - n["phase"] * FS)
    n["dp_cycle"] = _gl_pos(wrap, acc / cnt, s["dp_cycle"])
    n["dp_acc"] = _gl_pos(wrap, 0., acc)
    n["dp_cnt"] = _gl_pos(wrap, 0., cnt)
    amplitude = p["amplitude"] * (.45 + .75 * _gl_effort(x["effort_pressure"]))
    for k, value in (("static_sm", x["abduction"]), ("amp_sm", amplitude),
                     ("closure_sm", x["closure"]), ("gap_sm", _gl_gap_target(x, p, amplitude))):
        n[k] = s[k] + _SM_A * (value - s[k])
    return n, wrap


def _glot_motor(s, x, wrap):
    # H:3442-48, G:534,595-98. Trace F0 already contains the fry pitch
    # pull. Only the OQ mix and alternating period/level remain. The
    # initial cache is cycle zero and must not advance the alternation.
    alt = _if(wrap, -s["alt"], s["alt"])
    creak = x["tail_creak"] * x["tail"] * _gl_smooth(6.8, 4.4, x["effort_pressure"])
    dip = .28 * creak
    period = _clip(x["period_scale"] + .08 * dip * alt, .55, 1.8)
    amp = _max(.12, x["cycle_amp"] - _if(alt, .35 * dip))
    frame = dict(x, period_scale=_if(wrap, period, 1.), cycle_amp=_if(wrap, amp, x["cycle_amp"]),
                 fry=_max(x["fry"], .15 * creak))
    return frame, alt


def _glot_cycle(s, x, p, n, wrap):
    # A reset fills the cache without draining dp_acc. A wrap closes the
    # previous period including this sample before installing a new one.
    frame, alt = _glot_motor(s, x, wrap)
    cache = _gl_cache_values(frame, p, n["dp_cycle"], n["voicing_sm"], s["static_sm"], False)
    return dict(cache, alt=alt)


def _glot_area(total, dp, p, n):
    return _gl_area(_gl_clip(total / sum(_WB), 0., 1.), dp, p, n)


def _glot_initial():
    return dict(dict.fromkeys(GLOT_STATE_NAMES, 0.), dp_cycle=_DP0,
                cycle_period_scale=1., cycle_amp=1., alt=-1.)


def _glot_symbols():
    def symbols(keys):
        return {k:_X("arg") for k in keys}
    return (symbols(GLOT_STATE_NAMES), symbols(GLOT_FRAME_NAMES),
            symbols(GLOT_V6_NAMES), _X("arg"))


@lru_cache(None)
def _glot_program():
    """FP64 one-tick oracle. Transpose the same DAG split into CUDA stages below."""
    s,x,p,dp = _glot_symbols()
    n,wrap = _glot_tick(s,x,p,dp)
    refresh = _if(s["q"],wrap,1.)
    for k,value in _glot_cycle(s,x,p,n,wrap).items():
        n[k] = _if(refresh,value,s[k])
    total = sum(w*_glot_slice(n,p,y) for y,w in zip(GL_Y,_WB))
    xs = [*s.values(),*x.values(),*p.values(),dp]
    ys = [*(n[k] for k in GLOT_STATE_NAMES),_glot_area(total,dp,p,n)]
    seeds = [_X("arg") for _ in ys]
    return _program(xs,ys), _program(xs+seeds,_transpose(ys,seeds,xs))


def glot_v6_from_route_a_config(cfg,sex):
    if sex not in ("male","female"):
        raise ValueError("expected male or female")
    p,v = cfg["profile_"+sex],cfg["v2_"+sex]
    if v.get("glottisV6",1.)<=.5 or v.get("v6Perturb",0.)!=0.:
        raise ValueError("deterministic V6 requires glottisV6 on and v6Perturb off")
    female = sex=="female"
    k = .9 if female else 1.
    defaults = (.26 if female else .265,.078 if female else .095,.05 if female else 0.,
                -.07513,0.,.86,1.34 if female else 1.50,1.,.55 if female else .35,
                .01 if female else .02,.40766 if female else .45217,
                .25561 if female else .25648,.66 if female else .649,1.42,0.,0.,0.,0.,
                1.,.80,.75,.17*(.67 if female else 1.)*k*p.get("foldLengthScale",1.),
                k,.13 if female else 0.,.015 if female else .035)
    return {key:float(v.get(key,p.get(key,default))) for key,default in zip(GLOT_V6_NAMES,defaults)}


def _smooth_t(a,b,x):
    u = ((x-a)/(b-a)).clamp(0,1)
    return u.square()*(3-2*u)


def zipper_pulse_v6(ph,oq,skew,sharp,zip_ph,eps_ph,asym,rebound,open_skew):
    """Four longitudinal slices. oq is the cached, knee-limited mean.
    With v6Perturb=0 the three timing modes are zero even for v6SliceAsym>0.
    """
    y = ph.new_tensor(GL_Y)
    weights = ph.new_tensor(_WB)
    def axis(v):
        return torch.as_tensor(v,dtype=ph.dtype,device=ph.device).unsqueeze(-1)
    centre = torch.minimum(oq,.95-zip_ph*(GL_Y[3]-.5))
    contact = axis(centre)+axis(zip_ph)*(y-.5)
    tp = contact*axis(skew)
    tc = contact-tp
    phase = axis(ph)
    reb = axis(rebound).clamp(0.,1.)
    acc = (.58+axis(asym)+.20*reb).clamp(0.,.98)
    sh = axis(sharp)
    slope = .5*PI*sh*(1+acc)
    eps2 = (slope*axis(eps_ph)/tc).clamp_min(.008).square()
    u_end = (1.-tp)/tc
    end = (-slope*(u_end-1).clamp_min(0.)).clamp_min(-2.)
    def rounded(x):
        return .5*(x+torch.sqrt(x*x+eps2))
    floor = rounded(end)
    # sin² is algebraically the raised cosine, without cancellation near
    # phase zero. Use a positive base before pow even on its inactive branch.
    sine = torch.sin(.5*PI*phase/tp)
    opening = torch.where(phase>0,sine.abs().clamp_min(1.e-20).pow(
        2*axis(open_skew).clamp(.55,1.85)),0.)
    u = (phase-tp)/tc
    ua = u*(1.-acc+acc*u)
    raw = torch.where(u<=1.,(1.-sh)*(.5+.5*torch.cos(PI*ua))+sh*torch.cos(.5*PI*ua),
                      (-slope*(u-1.)).clamp_min(-2.))
    val = (rounded(raw)-floor).clamp_min(0.)/(rounded(1.)-floor)
    hi = u_end.clamp_max(1.38)
    rt = ((u-.78)/(hi-.78)).clamp(0.,1.)
    arrest = .055*reb*torch.sin(PI*rt).square()*torch.exp(-1.8*rt)
    val = torch.where((u>.78)&(u<hi)&(hi>.84),val+arrest*(1-val),val)
    taper = (contact+.015).clamp(.88,.955)
    pulse = torch.where(phase<tp,opening,val)*(1-_smooth_t(taper,1.,phase))
    return ((pulse*weights).sum(-1)/sum(_WB)).clamp(0.,1.)


def _smooth_causal(data,rate):
    """Exact finite prefix of the one-pole recursion, zero initial state."""
    t = torch.arange(data.shape[-1],device=data.device,dtype=torch.float64)
    impulse = -math.expm1(-rate*H)*torch.exp((-rate*H)*t)
    return _conv(data,impulse.to(data.dtype))


def diff_glottis_v6(f0_hz,voicing,oq,skew,sharp,abduction,Psub,t_len,hop,params,
                    *,dp=None,sonorant=None,vowel_gate=None,contact=None,
                    closure=None,tail=None,traced=False,effort_pressure=None,
                    d_asym=None,d_gap=None,gate_unvoiced=None,feedback=None,
                    s_oq=None,s_asym=None,s_asp=None):
    """Render differentiable Ag [B,T] at 96 kHz, with cm² abduction.

    Controls are [B,F] or [B,T]. Pass dp=p_sub-p_supra for measured feedback.
    effort_pressure is the pre-cut command in cmH2O. d_asym and d_gap are
    raw P2 columns 4 and 5. With no new controls, preserve the old voicing
    threshold and observed-voice defaults. gate_unvoiced=True applies the
    previous abduction/closure guard even to a traced voicing observation.
    feedback=True selects the Rust pressure-driven 45 Hz pole independently
    of whether sharpness is already cached.
    If omitted, use the pressure drive Psub (dyn/cm²). traced=True consumes
    already gated voicing, current input OQ and the observed zipper sharpness
    from trace_physics, aligned by _prepare_controls. Native glottis commands
    hold for 128 samples. Other rates use linear knots. Legacy traced calls
    retain held OQ, skew, sharpness and abduction.
    Otherwise voicing is the requested fraction, sharp is closure_sharpness,
    and oq=None constructs the resting quotient from the speaker profile.
    Cache refresh indices are discrete. Phase, cycle averages, envelope, four
    slices and their parameters are differentiable within each timing region.
    """
    if torch is None: raise ImportError("PyTorch required for diff_glottis_v6")
    if t_len<=0 or hop<=0 or f0_hz.ndim!=2:
        raise ValueError("expected positive duration and [B,F] controls")
    batch = f0_hz.shape[0]
    dev,dtype = f0_hz.device,f0_hz.dtype
    def tensor(x):
        return torch.as_tensor(x,device=dev,dtype=dtype)
    if isinstance(params,dict):
        if set(params)!=set(GLOT_V6_NAMES): raise ValueError("invalid GLOT_V6_NAMES")
        p = {k:tensor(v).reshape(-1,1) for k,v in params.items()}
    else:
        par = tensor(params).reshape(-1,len(GLOT_V6_NAMES))
        p = {k:par[:,i:i+1] for i,k in enumerate(GLOT_V6_NAMES)}
    t = torch.arange(t_len,device=dev)
    i = t//hop
    frac = (t%hop).to(dtype)/hop
    def expand(x,held=hop==128):
        x = tensor(x)
        if x.ndim==0: return x.expand(batch,t_len)
        if x.ndim!=2 or x.shape[0] not in (1,batch):
            raise ValueError("expected scalar, [B,F] or [B,T] control")
        x = x.expand(batch,-1)
        if x.shape[1] in (1,t_len): return x.expand(batch,t_len)
        frames = (t_len+hop-1)//hop
        if x.shape[1] not in (frames,frames+1): raise ValueError("incorrect control duration")
        if held: return x[:,i]
        return torch.lerp(x[:,i],x[:,(i+1).clamp_max(x.shape[1]-1)],frac)
    legacy = all(a is None for a in (effort_pressure,d_asym,d_gap,gate_unvoiced,feedback,s_oq,s_asym,s_asp))
    held = hop==128 or (traced and legacy)
    if gate_unvoiced is None:
        gate_unvoiced = not legacy
    f0 = expand(f0_hz)
    sk,sh,abd = (expand(x,held) for x in (skew,sharp,abduction))
    voice,ps = expand(voicing),expand(Psub,False)
    pressure = ps if dp is None else expand(dp,False)
    dp_sm = _smooth_causal(pressure,2*PI*30)
    cm = ps/CM_H2O if effort_pressure is None else expand(effort_pressure)
    effort = _gl_effort(cm)
    amplitude = p["amplitude"]*(.45+.75*effort)
    zero = torch.zeros_like(f0)
    cl = zero if closure is None else expand(closure)
    tail = zero if tail is None else expand(tail)
    static,amp,closed = _smooth_causal(torch.stack([abd,amplitude,cl],1),250.).unbind(1)
    def lag(x):
        return torch.nn.functional.pad(x[:,:-1],(1,0))
    pg, ag = _gl_gate(dp_sm,lag(static),lag(closed),p)
    if legacy:
        pg = _smooth_t(2.*CM_H2O,4.*CM_H2O,dp_sm)
    feedback = not traced if feedback is None else feedback
    if feedback:
        voice = _smooth_causal(pg*ag*voice,2*PI*45)
    elif gate_unvoiced:
        voice = voice*ag
    def optional(value,default=0.):
        return expand(default if value is None else value)
    son = zero if sonorant is None else expand(sonorant,held)
    gate = (voice if legacy else 1.+zero) if vowel_gate is None else expand(vowel_gate,held)
    contact = (voice if legacy else zero) if contact is None else expand(contact,held)
    integrated = f0.cumsum(-1,dtype=torch.float64)
    cycles = integrated*H if legacy else integrated/FS
    turn = cycles.floor()
    ph = (cycles-turn).to(dtype)
    refresh = (turn!=lag(turn)) | (t==0)
    start = torch.cummax(torch.where(refresh,t,0),dim=1).values
    def cache(x):
        return x.expand(batch,t_len).gather(1,start)
    # Complete a period including the wrap sample before updating the cache.
    prefix = pressure.cumsum(1,dtype=torch.float64)
    previous = lag(start)
    # The initial cache fill at t=0 does not drain the pressure accumulator.
    count = t+1-torch.where(previous>0,previous+1,0)
    mean = (prefix-torch.where(previous>0,prefix.gather(1,previous),0.))/count
    dp_cycle = cache(torch.where(t==0,6.4*CM_H2O,mean)).to(dtype)
    if oq is None:
        op = (p["openPhase"]+p["foldOpenPhaseBias"]).clamp(-.05,.25)
        offset = (p["oqDelta"]-.10-.02*(p["openPhase"]/.13 if legacy else _gl_anatomy(p))).clamp(-.26,.26)
        oq = (.78-.36*p["tension"]+op+offset).clamp(.25,.95)+zero
        if not legacy:
            cut = p["foldOpenPhaseBias"].clamp_min(0.)*p["obstruentProtect"].clamp(0.,1.)*(1.-gate.clamp(0.,1.))
            oq = ((oq-.07*(effort-.5)).clamp(.25,.95)-cut).clamp(.25,.95)
    else:
        oq = expand(oq,held)
    x = dict(f0_hz=f0,effort_pressure=cm,oq=oq,skew=sk,sharp=sh,sonorant=son,
             vowel_gate=gate,contact=contact,tail=tail,d_asym=optional(d_asym),
             d_gap=optional(d_gap),s_oq=optional(s_oq),s_asym=optional(s_asym),
             s_asp=optional(s_asp),source_drift=zero,return_jitter=zero,fry=zero,
             cycle_amp=1.+zero,period_scale=1.+zero)
    c = _gl_cache_values({k:cache(v) for k,v in x.items()},p,dp_cycle,cache(voice),
                         cache(lag(static)),traced)
    scale = .001*c["hz"]
    pulse = zipper_pulse_v6(ph,c["q"],c["sk"],c["sh"],(scale*c["zw"]).clamp(.004,.28),
                            (scale*c["ef"]).clamp(.002,.24),c["asym"],
                            p["closureRebound"],p["openSkew"])
    c.update(amp_sm=amp,gap_sm=_smooth_causal(_gl_gap_target(x,p,amplitude),250.),
             static_sm=static,closure_sm=closed,dp_sm=dp_sm,voicing_sm=voice)
    area = _gl_area(pulse,pressure,p,c)
    return area+0.*ps if effort_pressure is not None and dp is not None else area


# CUDA code generation. Each lane owns at most one node, edge and port.
# The only cross-lane operations are incidence, its transpose and Q reduction.
def _slot(name,n):
    if name in ("j","rad_l","baf"): return "i==LIP || i==TR-1","(i==TR-1)"
    if name=="nose": return "i==TR-1","0"
    if name in _ORAL: return "i>=PH && i<LIP","(i-PH)"
    if name in _AS|_AF or name in ("gu","gf"): return "i==1","0"
    return f"i<{n}","i"


def _po_history(name,ptr="h.history"):
    return f"{ptr}[40+{_PO_STATE.index(name)}*PO+i]"


def _po_bar(name):
    return f"h.source_bars[64+{(_PO_STATE+_PO_FIELDS).index(name)}*PO+i]"


def _small_bar(topo,name):
    start,n = topo.small[name]
    _,index = _slot(name,n)
    return f"h.small[{start}+{index}]"


def _table(names, offset, ptr, obj, write, topo=MALE):
    lines = []
    for name, n in names.items():
        test, index = _slot(name, n)
        elem = f"{ptr}[{offset}+{index}]"
        target = f"{obj}.{name}"
        if obj=="db" and name in _BAR_SLOT:
            target = f"h.source_bars[{_BAR_SLOT[name]}]"
        if obj=="s" and name in _HIST_SLOT:
            target = f"hist[{_HIST_SLOT[name]}]"
        if obj=="s" and name in _PO_STATE:
            target = _po_history(name,"hist")
        if obj=="db" and name in _PO_FIELDS:
            target = _po_bar(name)
        if obj=="db" and name in topo.small:
            target = _small_bar(topo,name)
        if write:
            lines.append(f"if ({test}) {elem}={target};")
        elif name in _HIST_SLOT or name in _PO_STATE:
            lines.append(f"if ({test}) {target}={elem};")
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


def _cuda_glottis():
    """Lower the tick, wrap-only cache, quadrature and area separately.

    The owner uses CTA scratch for persistent state and bars. Reversing one
    quadrature point at a time avoids keeping four sets of intermediates live.
    All indices into checkpoint, frame and profile rows come from their names.
    """
    s,x,p,dp = _glot_symbols()
    n = {k:_X("arg") for k in s}
    wrap,point,total = (_X("arg") for _ in range(3))
    refs,bars = {},{}
    for group,src,dst in ((s,"g.s","g.prev"),(n,"g.n","g.b"),
                          (x,"frame","g.dx"),(p,"a.gp","g.bp")):
        for j,var in enumerate(group.values()):
            refs[var],bars[var] = f"{src}[{j}]",f"{dst}[{j}]"
    # Inline only the columns used by each stage. Most are wrap-only.
    linear = {x[k]:j for j,k in enumerate(GLOT_FRAME_NAMES[:_GLOT_LINEAR])}
    for var,j in linear.items():
        refs[var] = f"glot_sample(frame,next,{j},u)"
    refs.update({dp:"pressure",wrap:"wrap",point:"gy[j]",total:"sum"})
    bars.update({dp:"dpressure",total:"dsum"})

    def lower(results,targets,seeds=None):
        names = refs.copy()
        if seeds is not None:
            ds = [_X("arg") for k in results]
            names.update(zip(ds,seeds))
            deriv = _transpose(results,ds,list(bars))
            results,keys = zip(*((d,k) for k,d in zip(bars,deriv) if isinstance(d,_X)))
            targets = [bars[k]+" +=" for k in keys]
        lines,values = _emit(results,names,True)
        lines.extend(f"{dest} {val};" for dest,val in zip(targets,values))
        if seeds is not None:
            right = [f"g.right[{linear[k]}] += u*{v};"
                     for k,v in zip(keys,values) if k in linear]
            if right:
                lines.extend(["if(r!=f) {",*right,"}"])
        return "{\n"+"\n".join(lines)+"\n}"

    tick,flag = _glot_tick(s,x,p,dp)
    cycle = _glot_cycle(s,x,p,n,wrap)
    assert set(tick).isdisjoint(cycle) and set(tick)|set(cycle)==set(s)
    assert tuple(cycle)==GLOT_STATE_NAMES[len(tick):]
    def targets(d):
        return [refs[n[k]]+" =" for k in d]
    def reverse(d):
        return lower(list(d.values()),None,[bars[n[k]] for k in d])
    pulse = _glot_slice(n,p,point)
    area = _glot_area(total,dp,p,n)
    def values(seq):
        return ", ".join(f"real({v!r})" for v in seq)
    pad = _GLOT_SCRATCH-_GLOT_WORDS
    return f"""
__device__ __constant__ real gy[4] = {{{values(GL_Y)}}};
__device__ __constant__ real gw[4] = {{{values(_WB)}}};
__device__ __constant__ real initial[GS] = {{{values(_glot_initial().values())}}};
struct GlotMem {{
    volatile real s[GS],n[GS],b[GS],prev[GS],dx[GC],bp[GP],lag,right[{_GLOT_LINEAR}];
    {f"real pad[{pad}];" if pad else ""}
}};
static_assert(sizeof(GlotMem)=={_GLOT_SCRATCH}*sizeof(real),"glottis scratch");
static_assert(TractPlane+GS==Plane,"glottis checkpoint stride");

// The same lane saves and restores each plane, including the partial last tile.
FN void glottis_save(real* dst,const GlotMem& g) {{
    #pragma unroll
    for(int j=0;j<GS;++j) dst[TractPlane+j]=g.s[j];
}}
FN void glottis_restore(GlotMem& g,const real* src) {{
    #pragma unroll
    for(int j=0;j<GS;++j) g.s[j]=src[TractPlane+j];
}}

FN real glot_sample(const real* left,const real* right,int j,real u) {{
    const real v=left[j];
    return u==0 ? v : v+u*(right[j]-v);
}}

// Forward and tile replay share the compensated phase and wrap predicate.
// During replay Ag is already on the forward tape. Only the state must advance.
template<bool Reverse,bool Emit>
FN real glottis_step(Input a,Output y,GlotMem& g,int t,real pressure,real dAg) {{
    const int f=t/a.hop,r=a.hop==128 ? f : min(f+1,a.F-1);
    const real u=r==f ? real(0) : real(t-f*a.hop)/a.hop;
    const real* frame=a.gc+1LL*f*GC;
    const real* next=a.gc+1LL*r*GC;
    real wrap;
    {lower([*tick.values(),flag],targets(tick)+["wrap ="])}
    const bool refresh=wrap>0 || g.s[{GLOT_STATE_NAMES.index("q")}]<=0;
    if(refresh) {lower(list(cycle.values()),targets(cycle))}
    else {{
        #pragma unroll
        for(int j={len(tick)};j<GS;++j) g.n[j]=g.s[j];
    }}
    if constexpr (!Reverse) {{
        #pragma unroll
        for(int j=0;j<GS;++j) g.s[j]=g.n[j];
        if constexpr (!Emit) return a.ag[t];
    }}
    real sum=0;
    #pragma unroll 1
    for(int j=0;j<4;++j) {lower([pulse],["sum += gw[j]*"])}
    if constexpr (!Reverse) {{
        real ag;
        {lower([area],["ag ="])}
        a.ag[t]=ag;
        return ag;
    }} else {{
        real dpressure=0,dsum=0;
        #pragma unroll
        for(int j=0;j<GS;++j) g.prev[j]=0;
        {lower([area],None,["dAg"])}
        #pragma unroll 1
        for(int j=0;j<4;++j) {lower([pulse],None,["(dsum*gw[j])"])}
        if(refresh) {reverse(cycle)}
        else {{
            #pragma unroll
            for(int j={len(tick)};j<GS;++j) g.prev[j]=g.b[j];
        }}
        {reverse(tick)}
        #pragma unroll
        for(int j=0;j<GS;++j) g.b[j]=g.prev[j];
        // One owner accumulates across replay tiles. Split the total
        // once per knot and never write a second bar for a clamped end.
        if(t==f*a.hop) {{
            if(r!=f) {{
                #pragma unroll 1
                for(int j=0;j<{_GLOT_LINEAR};++j) {{
                    const real dr=g.right[j];
                    g.dx[j]-=dr;
                    y.gc[1LL*r*GC+j]+=dr;
                    g.right[j]=0;
                }}
            }}
            #pragma unroll
            for(int j=0;j<GC;++j) {{
                y.gc[1LL*f*GC+j]+=g.dx[j];
                g.dx[j]=0;
            }}
        }}
        return dpressure;
    }}
}}
"""


def _cuda_steps(topo=MALE):
    _LAYOUT, _FIELDS, _OFF = topo.layout, topo.fields, topo.off
    args = {k:"s."+k for k in _LAYOUT}
    args.update({k:f"i<PO ? {_po_history(k)} : real(0)" for k in _PO_STATE})
    args.update({k:f"h.history[{i}]" for k,i in _HIST_SLOT.items()})
    for k in ("gu","gf"):
        args[k] = f"i==1 ? h.history[{_HIST_SLOT[k]}] : real(0)"
    for k,row in _FIELDS.items():
        test,idx = _slot(k,len(row))
        default = 1 if k in ("band","baf","k2") else 0
        args[k] = f"({test}) ? f[{_OFF[k]}+{idx}] : real({default})"
    node = dict(args,A="h.A[i]",V="h.V[i]",V0="h.V0[i]",dx="h.dx[i]",dx0="h.dx0[i]",
                perim="perim(i)",hot="i<TR-1 && i!=LIP",nasal="i==TR-1",
                rad="i==LIP ? real(1.35) : real(i==TR-1)",cell_open="is_open(h,i)",
                inflow="series_sum(h.flow,i)+port_sum(h.portflow,i)",
                invsum="inverse_sum(h,i)",junction="degree>=3",spill="spill",
                amin="h.amin[i]",vscale="h.vscale[i]",count="count",
                pn="h.pn[i]",wn="wn",yn="yn",relax="relax",neighbor_p="nearby")
    vg = _cuda_stage(_volume_gate,dict(vmin="h.amin[win]",k2=f"f[{_OFF['k2']}]"),
                     dict(vscale="h.vscale[j] ="))
    dvg = _cuda_stage(_volume_gate,dict(vmin="h.amin[(int)h.vmin_idx[i]]",k2=args["k2"]),
                      dict(vmin="h.vscale[i] =",k2=_po_bar("k2")+" +="),dict(vscale="h.vscale[i]"))
    ends = dict(args,A="h.A[l]",B="h.A[r]",dx="h.dx[l]",dy="h.dx[r]",pl="h.p[l]",pr="h.p[r]")
    edge = dict(ends,amin_l="h.amin[l]",amin_r="h.amin[r]",prev_area="s.oa",
                vl="visc(l)",vr="visc(r)",bounded="bounded",
                noise="noise",allow="allow",left="leftover",oral="oral")
    port = dict(ends,lung="i==0",half="i<3",kin="i==1 ? real(.37) : (i==2 ? real(.3) : real(0))",
                ex="i==1 ? real(1) : (i==2 ? real(.8) : real(0))",
                ap="h.ap[i]",ps="h.ps",open_l="is_open(h,l)",open_r="is_open(h,r)")
    ctrl = {k:f"control(x,t,{j})" for j,k in enumerate(_CTRL)}
    source = dict(args,**ctrl)
    source.update(ph_count="real(PH)",oral_len="real(OL)",refresh="t%x.hop==0",dx="h.dx[PH]",
                  area="pick(h.oa,position)",u="pick(h.ou,position)",
                  drop="pick(h.p,position)-pick(h.p+1,position)",
                  dental_white="real(1.732)*x.xi[5LL*t+4]",
                  harvested="pick(h.se,position)",white="real(1.732)*x.xi[5LL*t]",pos="position")
    limit = {k:"h."+k for k in ("sr","tr","budget","ju")}
    limit.update(sa="pick(h.oa,h.sp)",ta="pick(h.oa,h.tp)",bounded="bounded")
    project = {k:"h."+k for k in _project.names}
    project["index"] = "real(j)"
    asp = dict(args,**ctrl)
    asp.update({k:f"h.sheen[{j}]" for j,k in enumerate(_SHEEN)},has_sheen="x.sheen!=nullptr")
    asp.update(ga="h.ga",dp="h.p[FO-1]-h.p[0]",wh="real(1.732)*x.xi[5LL*t+1]",
               wl="real(1.732)*x.xi[5LL*t+2]",wa="real(1.732)*x.xi[5LL*t+3]",bounded="bounded")
    burst = dict(args,wb="x.xi[5LL*t+4]")

    def state_target(k):
        if k in ("gu","gf"): return f"if(i==1) h.history[{_HIST_SLOT[k]}] ="
        return ("if(i<PO) "+_po_history(k) if k in _PO_STATE else args[k])+" ="
    def forward(stage,refs,tmp):
        state = {k:state_target(k) for k in stage.out if k in _LAYOUT}
        out = _cuda_stage(stage,refs,tmp)
        if not state: return out
        return ("if constexpr (Reverse) "+out+" else "+
                _cuda_stage(stage,refs,dict(tmp,**state)))
    def reverse(stage,refs,extra,adj,plus=False):
        targets,seeds = {},{}
        for k in stage.out:
            if k in _LAYOUT:
                test = _slot(k,_LAYOUT[k])[0]
                bar = f"h.source_bars[{_BAR_SLOT[k]}]" if k in _BAR_SLOT else f"b.{k}"
                if k in _PO_STATE: bar = _po_bar(k)
                if k in topo.small: bar = _small_bar(topo,k)
                seeds[k] = f"({test}) ? {bar} : real(0)"
        for k in stage.names:
            if k in _LAYOUT: targets[k] = "b."+k+(" +=" if plus else " =")
            if k in _FIELDS: targets[k] = "db."+k+" +="
            if k in _BAR_SLOT:
                targets[k] = f"h.source_bars[{_BAR_SLOT[k]}]"+(" +=" if k in _FIELDS else " =")
            if k in _PO_STATE or k in _PO_FIELDS:
                add = k in _PO_FIELDS or plus
                targets[k] = "if(i<PO) "+_po_bar(k)+(" +=" if add else " =")
            if k in topo.small:
                test,_ = _slot(k,topo.small[k][1])
                targets[k] = f"if({test}) "+_small_bar(topo,k)+(" +=" if plus or k in _FIELDS else " =")
        targets.update(extra)
        seeds.update(adj)
        return _cuda_stage(stage,refs,targets,seeds)
    def arr(prefix,names):
        return {k:f"h.{prefix}{k}[i] =" for k in names.split()}
    def put(names):
        return {k:f"h.{k} =" for k in names.split()}
    def select_jet(emit):
        # The switch is static per tract. Keep the two filter banks in
        # separate scopes, including their adjoints, to bound register life.
        return f'if(f[{_OFF["mix"]}]>0) {{'+emit(_jet_v7)+'} else {'+emit(_jet)+'}'
    jf = select_jet(lambda stage: forward(stage,source,put("sp tp sr tr budget ju")))
    lf = forward(_limit,limit,put("unit slit_p teeth_p"))
    pj = forward(_project,project,dict(noise="noise =",allow="allow ="))
    af = forward(_aspiration,asp,dict(noise="h.front =",allow="h.credit =",back_noise="h.back ="))
    bf = forward(_burst,burst,dict(noise="noise +=",allow="allow +=",left="leftover ="))
    def specialize(emit):
        return "if(i<LIP){"+emit(_series)+"} else {"+emit(_quiet)+"}"
    ef = specialize(lambda stage:forward(stage,edge,dict(flow="h.flow[i] =",invL="h.eil[i] =")))
    pf = forward(_port,port,dict(portflow="h.portflow[i] =",invL="h.uil[i] ="))
    vf = forward(_volume,node,dict(kept="kept =",share="h.share[i] ="))
    mid = dict(pn="h.pn[i] =",w="wn =",y="yn =")
    extra = {k:state_target(k) for k in _finish.out if k not in mid and k!="q"}
    nf = ("if constexpr (Reverse) "+_cuda_stage(_finish,node,mid)+" else "+
          _cuda_stage(_finish,node,dict(mid,q="q =",**extra)))
    align = _cuda_stage(_align,node,dict(p="s.p =",wall_lp="s.wall_lp =",wall_q="q +="))
    da = reverse(_align,node,dict(pn="h.dpn[i] =",neighbor_p="dnear =",
                 wn="b.w +=",yn="b.y +=",dx="h.ddx[i] =",V="h.dV[i] ="),dict(wall_q="dq"))
    dn = reverse(_finish,node,dict(A="h.da[i] =",V="h.dV[i] +=",dx="h.ddx[i] +=",
                 inflow="h.df[i] =",invsum="h.di[i] =",spill="h.dspill[i] ="),
                 dict(q="dq",pn="h.dpn[i]+later"))
    dv = reverse(_volume,node,dict(V="h.dV[i] +=",V0="h.dV0[i] =",dx="h.ddx[i] +=",
                 dx0="h.ddx0[i] =",amin="h.dmin[i] =",vscale="h.vscale[i] ="),
                 dict(kept="h.dspill[i]",share="dshare"))
    dp = reverse(_port,port,dict(arr("u","A B dx dy pl pr"),ap="dap =",ps="dps ="),
                 dict(portflow="h.df[r]-(i==0 ? real(0) : h.df[l])",
                      invL="h.di[r]+(i==0 ? real(0) : h.di[l])"))
    de = specialize(lambda stage:reverse(stage,edge,dict(arr("e","A B dx dy pl pr amin_l amin_r"),
                 noise="dn =",allow="dw =",left="dl ="),
                 dict(flow="h.df[r]-h.df[l]",invL="h.di[l]+h.di[r]",applied="real(0)")))
    dburst = reverse(_burst,burst,dict(decay=_small_bar(topo,"decay")+" +="),dict(noise="dn",allow="dw",left="dl"))
    dasp = reverse(_aspiration,asp,dict({k:f"h.dsheen[{j}] =" for j,k in enumerate(_SHEEN)},
                   ga="dap0 =",dp="h.ddp =",voice="h.dv =",
                   son="h.dc[9] =",onset="h.dc[10] ="),dict(noise="h.dn[1]",allow="h.dw[1]",back_noise="h.dback"))
    pj_t = reverse(_project,project,{k:"d_"+k+" +=" for k in _project.names if k!="index"},
                   dict(noise="h.dn[j]",allow="h.dw[j]"))
    dl = reverse(_limit,limit,{k:"d_"+k+" =" for k in _limit.names if k!="bounded"},
                 dict(slit_p="d_slit_p",teeth_p="d_teeth_p",unit="d_unit"))
    def jet_reverse(stage):
        extra = dict({k:f"h.dc[{i}] =" for i,k in enumerate(_CTRL) if 2<=i<=8},
                     dx="h.dc[1] =",area="d_area =",u="d_u =",harvested="d_se =")
        if stage is _jet:
            extra.pop("harvested")
            extra.update({k:f"h.dc[{j}] =" for j,k in enumerate(_CTRL) if 11<=j<=16})
            extra.update(drop="h.djetp =")
        return reverse(stage,source,extra,
                       dict(sp="d_sp",tp="d_tp",budget="d_budget",sr="d_sr",tr="d_tr",ju="d_ju"))
    dj = select_jet(jet_reverse)
    return f"""
    const bool oral=i>=PH && i<LIP;
    const bool bounded=f[{_OFF["mix"]}]>0;
    const bool own_min=i<PO && x.amin && h.amin[i]<=a.A;
    real noise=0,allow=0,leftover=0;
    if(i<N) h.amin[i]=min(a.A,h.amin[i]);
    if(i<P) h.ap[i]=a.ap;
    if(i==0) h.ps=a.ps;
    if(i==1 && !Closed) h.ga=old.ap;
    if(i<LIP) {{ h.oa[i]=s.oa; h.ou[i]=s.u; h.se[i]=oral?s.se:0; }}
    __syncthreads();
    @GL_FORWARD@
    if(i==0) {{
        int win=LIP;
        #pragma unroll 1
        for(int j=LIP;j>=0;--j) {{
            if(h.amin[j]<h.amin[win]) win=j;
            if constexpr (Reverse) h.vmin_idx[j]=real(win);
            {vg}
        }}
        const real position=control(x,t,2); {jf} {lf}
    }}
    if(i==1) {{ {af} }}
    int degree=0,count=0,links=0;
    if(i<N) {{
        #pragma unroll
        for(int k=0;k<DEG;++k) {{
            int kind=link_kind[k*N+i],m=neighbor[k*N+i];
            if(kind<0) continue;
            bool active=kind==0 || (kind==1 ? f[{_OFF["link"]}+E-1]>0 :
                (f[{_OFF["ap"]}+kind]>0 || h.ap[kind]>0));
            if(active) {{links|=1<<k; ++degree; count+=int(eligible(h,m));}}
        }}
    }}
    __syncthreads();
    if(i<LIP) {{int j=i;
        {pj}
        if(i==1) {{noise+=h.front; allow+=h.credit;}}
        if(oral) {{ {bf} }}
    }}
    if(i==TRACHEA_EDGE) noise+=h.back;
    if(i<E) {{ const int l=left_node(i),r=right_node(i); {ef} }}
    if(i<P) {{ const int l=pl[i],r=pr[i]; {pf} }}
    real kept=0,wn=0,yn=0;
    if(i<PO) {{ {vf} }} else if(i<N) h.share[i]=0;
    __syncthreads();
    real spill=kept;
    if(i<N) {{
        if(eligible(h,i)) {{
            real first=(links&1)?h.share[neighbor[i]]:0,second=0;
            #pragma unroll
            for(int k=1;k<DEG;++k) if(links&(1<<k)) second+=h.share[neighbor[k*N+i]];
            spill+=min(first,second); spill+=max(first,second);
        }}
        {nf}
    }}
    __syncthreads();
    real nearby=0,relax=0;
    int open_count=0;
    if(i<LIP && !is_open(h,i)) {{
        #pragma unroll
        for(int k=0;k<DEG;++k) if(links&(1<<k)) {{
            int m=neighbor[k*N+i];
            if(is_open(h,m)) {{
                nearby+=earlier[k*N+i]?h.pn[m]:h.p[m];
                ++open_count;
            }}
        }}
        if(open_count) {{ nearby/=open_count; relax=real(.02); }}
    }}
    if constexpr (!Reverse) {{
        if(i<N) {{ {align} s.w=wn; s.y=yn; }}
    }} else {{
        real dap=0,dap0=0,dps=0;
        if(i<N) {{
            real dnear;
            {da}
            h.dnear[i]=open_count?dnear/open_count:0;
        }}
        __syncthreads();
        if(i<N) {{
            real later=0,prior=0;
            if(is_open(h,i)) {{
                #pragma unroll
                for(int k=0;k<DEG;++k) if(links&(1<<k)) {{
                    int m=neighbor[k*N+i];
                    if(earlier[k*N+i]) prior+=h.dnear[m]; else later+=h.dnear[m];
                }}
            }}
            {dn}
            b.p+=prior;
        }}
        __syncthreads();
        if(i<PO) {{
            real dshare=0;
            #pragma unroll
            for(int k=0;k<DEG;++k) if(links&(1<<k)) {{
                int m=neighbor[k*N+i];
                if(eligible(h,m)) dshare+=h.dspill[m];
            }}
            {dv}
            {dvg}
            h.dvs_a[i]=0;
        }}
        if(i<P) {{ const int l=pl[i],r=pr[i]; {dp} }}
        if(i<E) {{
            real dn=0,dw=0,dl=0;
            const int l=left_node(i),r=right_node(i); {de}
            if(i<LIP) {{
                if(oral) {{ {dburst} }}
                h.doa[i]=oral?{_small_bar(topo,"oa")}:0;
                h.dou[i]=0; h.dse[i]=0;
                h.dn[i]=dn; h.dw[i]=dw;
            }}
            if(i==TRACHEA_EDGE) h.dback=dn;
        }}
        __syncthreads();
        if(i==1) {{
        {dasp}
        @GL_ADJOINT@
    }}
        if(i==0) {{
            #pragma unroll 1
            for(int j=0;j<PO;++j) h.dvs_a[(int)h.vmin_idx[j]]+=h.vscale[j];
            real d_sp=0,d_tp=0,d_slit_p=0,d_teeth_p=0,d_unit=0;
            #pragma unroll 1
            for(int j=0;j<LIP;++j) {pj_t}
            real d_sr,d_tr,d_sa,d_ta,d_budget,d_ju;
            {dl}
            d_sp+=pick_t(h.oa,h.doa,h.sp,d_sa);
            d_tp+=pick_t(h.oa,h.doa,h.tp,d_ta);
            real d_area,d_u,d_se=0;
            const real position=control(x,t,2);
            h.djetp=0; h.jpos=position;
            for(int j=11;j<NC;++j) h.dc[j]=0;
            {dj}
            int lo=min(LIP-1,int(position)),hi=min(LIP-1,lo+1);
            h.dc[2]+=h.djetp*((h.p[hi]-h.p[lo])-(h.p[1+hi]-h.p[1+lo]));
            h.dc[2]+=pick_t(h.oa,h.doa,position,d_area);
            h.dc[2]+=pick_t(h.ou,h.dou,position,d_u);
            h.dc[2]+=pick_t(h.se,h.dse,position,d_se);
        }}
        if(i<N) {{
            b.p+=se(h.epl,h.epr,i)+pu(h.upl,h.upr,i);
            h.da[i]+=se(h.eA,h.eB,i)+pu(h.uA,h.uB,i);
            h.ddx[i]+=se(h.edx,h.edy,i)+pu(h.udx,h.udy,i);
            if(i>=PO) {{
                db.area+=h.da[i]+h.dV[i]+se(h.eamin_l,h.eamin_r,i);
                db.dx+=h.ddx[i];
            }} else h.dmin[i]+=se(h.eamin_l,h.eamin_r,i);
        }}
        __syncthreads();
        if(i<LIP) {{
            {_small_bar(topo,"oa")}=h.doa[i]; b.u+=h.dou[i];
            if(oral) {_small_bar(topo,"se")}=h.dse[i];
        }}
        if(i<N) b.p+=(i==FO-1?h.ddp:(i==0?-h.ddp:0));
        if(i<PO) {{
            real w=real(i)-h.jpos;
            b.p+=h.djetp*((fabs(w)<1 ? 1-fabs(w) : 0)-(fabs(w-1)<1 ? 1-fabs(w-1) : 0));
        }}
        bool sub=i==6 && x.jet[1LL*NC*(t/x.hop)+NC-1]>=0;
        if(i<P && i!=1 && i!=2 && !sub) {_small_bar(topo,"ap")}+=dap;
        if(sub) linear_bar(x,y.jet,NC,NC-1,t,dap);
        if(i<PO) {{
            real dc=0,dc0=0;
            if(i<2) {{
                dc=i==1?h.dc[1]:0;
                const int first=i==0 ? 0 : PH, count=i==0 ? PH : ORAL_N;
                #pragma unroll 1
                for(int j=0;j<count;++j) {{dc+=h.ddx[first+j]; dc0+=h.ddx0[first+j];}}
                dc/=count; dc0/=count;
            }} else if(i<NC-1) dc=h.dc[i]+(i==7?h.dv:0);
            real dmin=h.dmin[i]+h.dvs_a[i];
            if(!own_min) h.da[i]+=dmin;
            int prev=t>0?t-1:0;
            accumulate(x,y,i,t,h.da[i]+(y.vol?0:h.dV[i]),dap,dps,dc,h.lacc,sums);
            accumulate(x,y,i,prev,y.vol?0:h.dV0[i],dap0,0,dc0,h.lacc,sums);
            if(y.vol) {{
                cubic_bar(x,y.vol,PO,i,t,h.dV[i]);
                cubic_bar(x,y.vol,PO,i,prev,h.dV0[i]);
            }}
            if(own_min) minimum_bar(x,y.amin,i,t,dmin);
            if(y.sheen && i<3) {{
                if(x.hop==128) y.sheen[3LL*(t/x.hop)+i]+=h.dsheen[i];
                else linear_bar(x,y.sheen,3,i,t,h.dsheen[i]);
            }}
        }}
    }}
"""


_CORE = r"""
struct Input {
    const real *A,*g,*av,*ps;
    real* ag;
    const real *fixed,*jet,*xi,*vol,*amin,*sheen,*gc,*gp;
    int T,F,hop,K;
};
struct Output { real *A,*g,*av,*ps,*ag,*fixed,*jet,*vol,*amin,*sheen,*gc,*gp; };
@GL_CODE@
struct Scratch {
    real A[N],p[N],dx[N],dx0[N],V[N],V0[N],amin[N],pn[N],share[N];
    real dpn[N],dnear[N],df[N],di[N],dspill[N],da[N],ddx[N],dV[N];
    real dV0[PO],ddx0[PO],dmin[PO],vscale[PO],vmin_idx[PO],dvs_a[PO];
    real flow[E],eil[E],eA[E],eB[E],edx[E],edy[E],epl[E],epr[E],eamin_l[E],eamin_r[E];
    real ap[P],portflow[P],uil[P],uA[P],uB[P],udx[P],udy[P],upl[P],upr[P];
    real oa[LIP],ou[LIP],se[LIP],doa[LIP],dou[LIP],dse[LIP],dn[LIP],dw[LIP];
    real partial[4],sp,tp,sr,tr,budget,unit,slit_p,teeth_p,ddp,dv,dc[NC],djetp,jpos,ju,lacc[8];
    real front,credit,back,dback,ga,ps,sheen[3],dsheen[3];
    volatile real small[Small],source_bars[64+8*PO],history[40+5*PO];
    @PAD@
    @GL_FIELD@
};
static_assert(sizeof(Scratch)==ScratchSize*sizeof(real), "v4 static scratch mismatch");
static_assert((ScratchSize+Plane*((DefaultK+Tile-1)/Tile+Tile))*sizeof(real)<98304,
              "v4 backward exceeds CTA shared memory");
struct Knots {
    int j;
    real a0,a1,a2,a3,j0,j1,z0,z1;
};
struct Sample { real A,ap,ps,dx; };
FN bool is_open(const Scratch& h,int i) { return h.amin[i]>=real(2.e-4); }
FN bool eligible(const Scratch& h,int i) { return h.amin[i]>=real(.12); }
FN real control(Input x,int t,int j) {
    int u=t/x.hop, v=min(u+1,x.F-1);
    real a=x.jet[1LL*NC*u+j];
    if(x.hop==128 || x.fixed[@MIX@]<=0) return a;
    real z=a+real(t-u*x.hop)/x.hop*(x.jet[1LL*NC*v+j]-a);
    return j==2 ? min(real(LIP-1),max(real(PH),z)) : z;
}
FN real pick(const real* a,real pos) {
    int j=min(LIP-1,int(pos)), k=min(LIP-1,j+1);
    return a[j]+(pos-j)*(a[k]-a[j]);
}
FN real pick_t(const real* a,real* d,real pos,real seed) {
    int j=min(LIP-1,int(pos)), k=min(LIP-1,j+1);
    d[j]+=(1-(pos-j))*seed; d[k]+=(pos-j)*seed;
    return seed*(a[k]-a[j]);
}

// x = fc/FS is in [2800/96000, 11500/96000]. Work in units of pi to avoid the
// general tanf large-angle reducer and its seven-word local array.
FN real tan_pi(real x) {
    real s,c;
    sincospi(x,&s,&c);
    return s/c;
}
FN int left_node(int i) {
    return i<LIP ? i : i<TR-2 ? i+1 : i<FO-3 ? i+2 :
           i<FO-1 ? i+3 : i<E-1 ? i+4 : FOSSA_NODE;
}
FN int right_node(int i) { return i==E-1 ? FO : left_node(i)+1; }
FN real perim(int i) {
    if(i<PH) return real(1.25);
    if(i<PO) return real(1.50);
    if(i<TR) return real(3.20);
    if(i<FO) return 1;
    if(i<FO+6 || i==FO+8) return real(1.3);
    return i==FO+6 ? real(1.2) : i==FO+9 ? real(1.5) : i==FO+10 ? real(0) : real(1.4);
}
FN real visc(int i) { return perim(i)*(i>=PO && i<TR ? real(2.1) : real(1)); }
FN int outgoing(int i) {
    if(i<LIP) return i;
    if(i>=PO && i<TR-1) return i-1;
    if(i>=TR && i<FO-1) return i-2;
    if(i==FO || i==FO+1) return i-3;
    if(i==FO+3 || i==FO+4) return i-4;
    return -1;
}
FN int incoming(int i) { return i==FO ? E-1 : (i>0 ? outgoing(i-1) : -1); }
FN real series_sum(const real* u,int i) {
    int a=incoming(i),b=outgoing(i);
    return (a>=0?u[a]:0)-(b>=0?u[b]:0)-(i==FOSSA_NODE?u[E-1]:0);
}
FN real se(const real* l,const real* r,int i) {
    int a=incoming(i),b=outgoing(i);
    return (a>=0?r[a]:0)+(b>=0?l[b]:0)+(i==FOSSA_NODE?l[E-1]:0);
}
FN real port_sum(const real* u,int i) {
    int a=incidence[i];
    return a>0 ? u[a-1] : a<0 ? -u[-1-a] : 0;
}
FN real pu(const real* l,const real* r,int i) {
    int a=incidence[i];
    return a>0 ? r[a-1] : a<0 ? l[-1-a] : 0;
}
FN real inverse_sum(const Scratch& h,int i) {
    int a=incoming(i),b=outgoing(i),port=incidence[i];
    return (a>=0?h.eil[a]:0)+(b>=0?h.eil[b]:0)+(i==FOSSA_NODE?h.eil[E-1]:0)
        +(port?h.uil[abs(port)-1]:0);
}
FN void save(real* dst,const State& s,int i,const Scratch& h) {
    const volatile real* hist=h.history;
@SAVE@
@GL_SAVE@
}
FN State restore(const real* src,int i,Scratch& h) {
    volatile real* hist=h.history;
    State s;
@RESTORE@
@GL_RESTORE@
    return s;
}
FN void write_fixed(real* dst,const BodyGrad& db,int i,const Scratch& h) {
@FIXED@
}
FN void weights(real w,real& a,real& b,real& c,real& d) {
    real v=1-w,w2=w*w,w3=w2*w;
    a=v*v*v/6; b=(3*w3-6*w2+4)/6; c=(-3*w3+3*w2+3*w+1)/6; d=w3/6;
}
FN real linear_sample(const real* src,int width,int i,int f,int n,real w) {
    real v=src[1LL*width*f+i];
    return v+w*(src[1LL*width*n+i]-v);
}
// Trace-only columns have a single writer per row and lane. Accumulate
// both ends even when the final knot is clamped onto itself.
FN void linear_bar(Input x,real* dst,int width,int i,int t,real d) {
    int f=t/x.hop, n=min(f+1,x.F-1);
    real w=real(t-f*x.hop)/x.hop;
    if(x.hop==128) {n=f; f=max(0,f-1); w+=real(1)/128;}
    dst[1LL*width*f+i]+=(1-w)*d;
    dst[1LL*width*n+i]+=w*d;
}
FN real cubic_sample(const real* src,int width,int i,int f,int n,int F,real u,real v,real r,real s) {
    return u*src[1LL*width*max(f-1,0)+i]+v*src[1LL*width*f+i]+
           r*src[1LL*width*n+i]+s*src[1LL*width*min(f+2,F-1)+i];
}
FN void cubic_bar(Input x,real* dst,int width,int i,int t,real d) {
    int f=t/x.hop, n=min(f+1,x.F-1);
    real w=real(t-f*x.hop)/x.hop,u,v,r,s;
    if(x.hop==128) {linear_bar(x,dst,width,i,t,d); return;}
    weights(w,u,v,r,s);
    dst[1LL*width*max(f-1,0)+i]+=u*d;
    dst[1LL*width*f+i]+=v*d;
    dst[1LL*width*n+i]+=r*d;
    dst[1LL*width*min(f+2,x.F-1)+i]+=s*d;
}
FN void minimum_bar(Input x,real* dst,int i,int t,real d) {
    if(x.hop==480||x.hop==960) linear_bar(x,dst,PO,i,t,d);
    else cubic_bar(x,dst,PO,i,t,d);
}
FN Sample sample(Input x,int i,int t,Knots& k,real* vol,real* amin,real* sheen) {
    const bool native=x.hop==128;
    const int f=t/x.hop,n=min(f+1,x.F-1),prev=max(f-1,0);
    const int l=native?prev:f,r=native?f:n;
    const real w=real(t-f*x.hop+int(native))/x.hop;
    if(k.j!=f) {
        k.j=f;
        if(i<PO) {
            k.a0=x.A[1LL*PO*prev+i]; k.a1=x.A[1LL*PO*f+i];
            k.a2=x.A[1LL*PO*n+i]; k.a3=x.A[1LL*PO*min(f+2,x.F-1)+i];
        }
        if(i==0) { k.z0=native && f==0?real(0):x.ps[l]; k.z1=x.ps[r]; }
        if(i==2) { k.z0=x.av[l]; k.z1=x.av[r]; }
    }
    Sample a{1,0,0,0};
    if(i<PO) {
        real u,v,q,s;
        weights(w,u,v,q,s);
        a.A=native?k.a0+w*(k.a1-k.a0):u*k.a0+v*k.a1+q*k.a2+s*k.a3;
        vol[i]=!x.vol?a.A:native?linear_sample(x.vol,PO,i,l,r,w)
                                :cubic_sample(x.vol,PO,i,f,n,x.F,u,v,q,s);
        if(amin) amin[i]=!x.amin?a.A:(native||(x.hop==480||x.hop==960))?linear_sample(x.amin,PO,i,l,r,w)
                                                          :cubic_sample(x.amin,PO,i,f,n,x.F,u,v,q,s);
        const int id=i<PH?0:1;
        a.dx=(native?linear_sample(x.jet,NC,id,l,r,w):cubic_sample(x.jet,NC,id,f,n,x.F,u,v,q,s))
             /(i<PH?PH:ORAL_N);
    } else if(i<N) {
        a.A=x.fixed[i]; a.dx=x.fixed[@DX@+i];
        vol[i]=a.A;
        if(amin) amin[i]=a.A;
    }
    if(i==0) a.ps=k.z0+w*(k.z1-k.z0);
    if(i<P) a.ap=i==1 ? (Closed?real(0):x.ag[t]) : (i==2 ? k.z0+w*(k.z1-k.z0) : x.fixed[@AP@+i]);
    if(i==6 && x.jet[1LL*NC*f+NC-1]>=0) a.ap=linear_sample(x.jet,NC,NC-1,l,r,w);
    if(sheen && i<3) sheen[i]=!x.sheen?real(0):native?x.sheen[3LL*f+i]:linear_sample(x.sheen,3,i,l,r,w);
    return a;
}
// A single writer per control column. Combine all samples of a knot before
// writing global memory. Clamped end knots can alias, so use separate adds.
FN void flush(Input x,Output y,int i,real* lacc,const Knots& k) {
    int f=k.j;
    if(f<0 || i>=PO) return;
    int n=min(f+1,x.F-1);
    y.A[1LL*PO*max(f-1,0)+i]+=k.a0; y.A[1LL*PO*f+i]+=k.a1;
    y.A[1LL*PO*n+i]+=k.a2; y.A[1LL*PO*min(f+2,x.F-1)+i]+=k.a3;
    if(i<2) {
        real* d=lacc+4*i;
        y.jet[1LL*NC*max(f-1,0)+i]+=d[0]; y.jet[1LL*NC*f+i]+=d[1];
        y.jet[1LL*NC*n+i]+=d[2]; y.jet[1LL*NC*min(f+2,x.F-1)+i]+=d[3];
        d[0]=d[1]=d[2]=d[3]=0;
    } else if(i<NC-1) { y.jet[1LL*NC*f+i]+=k.j0; y.jet[1LL*NC*n+i]+=k.j1; }
    int l=x.hop==128?max(f-1,0):f,r=x.hop==128?f:n;
    if(i==0) { y.ps[l]+=k.z0; y.ps[r]+=k.z1; }
    if(i==2) { y.av[l]+=k.z0; y.av[r]+=k.z1; }
}
FN void accumulate(Input x,Output y,int i,int t,real da,real dap,
                   real dps,real dj,real* lacc,Knots& k) {
    int f=t/x.hop;
    if(k.j!=f) { flush(x,y,i,lacc,k); k=Knots{f}; }
    real w=real(t-f*x.hop)/x.hop,u,v,r,s;
    if(x.hop==128) {w+=real(1)/128; u=1-w; v=w; r=0; s=0;}
    else weights(w,u,v,r,s);
    k.a0+=u*da; k.a1+=v*da; k.a2+=r*da; k.a3+=s*da;
    if(i<2) {
        real* d=lacc+4*i;
        d[0]+=u*dj; d[1]+=v*dj; d[2]+=r*dj; d[3]+=s*dj;
    } else if(i<NC-1) {
        if(x.hop==128 || x.fixed[@MIX@]<=0) k.j0+=dj;
        else {k.j0+=(1-w)*dj; k.j1+=w*dj;}
    }
    real dz=i==0 ? dps : dap;
    if(!(i==0 && x.hop==128 && f==0)) k.z0+=(1-w)*dz;
    k.z1+=w*dz;
    if(!Closed && i==1) y.ag[t]+=dap;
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
    real q=0;
    // All readers of the preceding step finish before the next producer.
    __syncthreads();
    Sample old=sample(x,i,t>0?t-1:0,cache,h.V0,nullptr,nullptr);
    Sample a=sample(x,i,t,cache,h.V,h.amin,h.sheen);
    if(i<N) { h.A[i]=a.A; h.p[i]=s.p; h.dx[i]=a.dx; h.dx0[i]=old.dx; }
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
    x.A+=PO*b*x.F; x.g+=LIP*b*x.F; x.jet+=NC*b*x.F; x.av+=b*x.F;
    x.ps+=b*x.F; x.ag+=b*x.T; x.xi+=5*b*x.T; x.fixed+=b*NF;
    if(Closed) { x.gc+=GC*b*x.F; x.gp+=GP*b; }
    if(x.vol) x.vol+=PO*b*x.F;
    if(x.amin) x.amin+=PO*b*x.F;
    if(x.sheen) x.sheen+=3*b*x.F;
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
    @GL_INIT@
    if(i<40) h.history[i]=real(0);
    if(i<PO) for(int j=0;j<5;++j) h.history[40+j*PO+i]=real(0);
    __syncthreads();
    for(int t=0;t<x.T;++t) {
        if(cp && (t%x.K)==0) save(cp+(row*chunks+t/x.K)*Plane,s,i,h);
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
    y.A+=PO*row*x.F; y.g+=LIP*row*x.F; y.jet+=NC*row*x.F; y.av+=row*x.F;
    y.ps+=row*x.F; y.fixed+=row*NF;
    if(Closed) { y.gc+=GC*row*x.F; y.gp+=GP*row; }
    else y.ag+=row*x.T;
    @GL_BARS@
    if(y.vol) y.vol+=PO*row*x.F;
    if(y.amin) y.amin+=PO*row*x.F;
    if(y.sheen) y.sheen+=3*row*x.F;
    real* tape=starts+((x.K+Tile-1)/Tile)*Plane;
    State b{};
    BodyGrad db{};
    #pragma unroll 1
    for(int j=i;j<Small;j+=128) h.small[j]=real(0);
    if(i<64) h.source_bars[i]=real(0);
    if(i<PO) for(int j=0;j<8;++j) h.source_bars[64+j*PO+i]=real(0);
    if(i<8) h.lacc[i]=real(0);
    Knots cache{-1}, sums{-1};
    const int chunks=1+(x.T-1)/x.K;
    for(int k=chunks-1;k>=0;--k) {
        int begin=k*x.K,end=min(begin+x.K,x.T),tiles=(end-begin+Tile-1)/Tile;
        State s=restore(cp+(row*chunks+k)*Plane,i,h);
        // Every state slot is saved and restored by the same lane. Only
        // Scratch exchanges data between lanes, within step's barriers.
        #pragma unroll 1
        for(int j=0;j<tiles;++j) {
            save(starts+j*Plane,s,i,h);
            if(j+1<tiles) {
                #pragma unroll 1
                for(int t=begin+j*Tile;t<begin+(j+1)*Tile;++t)
                    step<false,false>(x,s,cache,h,i,t,b,db,sums,y,0);
            }
        }
        #pragma unroll 1
        for(int j=tiles-1;j>=0;--j) {
            int lo=begin+j*Tile,hi=min(lo+Tile,end);
            s=restore(starts+j*Plane,i,h);
            #pragma unroll 1
            for(int t=lo;t<hi;++t) {
                save(tape+(t-lo)*Plane,s,i,h);
                if(t+1<hi) step<false,false>(x,s,cache,h,i,t,b,db,sums,y,0);
            }
            #pragma unroll 1
            for(int t=hi-1;t>=lo;--t) {
                State old=restore(tape+(t-lo)*Plane,i,h);
                step<true,false>(x,old,cache,h,i,t,b,db,sums,y,dy[row*x.T+t]);
            }
        }
    }
    @GL_FLUSH@
    flush(x,y,i,h.lacc,sums);
    write_fixed(y.fixed,db,i,h);
}

void launch(const std::vector<torch::Tensor>& xs,const torch::Tensor& cp,
            const torch::Tensor& dy,std::vector<torch::Tensor>& out,int hop,int K,
            cudaStream_t stream) {
    int B=xs[0].size(0), F=xs[0].size(1), T=xs[4].size(1);
    auto aux=[](const torch::Tensor& a) { return a.numel() ? a.data_ptr<real>() : nullptr; };
    Input x{xs[0].data_ptr<real>(),xs[1].data_ptr<real>(),xs[2].data_ptr<real>(),
            xs[3].data_ptr<real>(),xs[4].data_ptr<real>(),xs[5].data_ptr<real>(),
            xs[6].data_ptr<real>(),xs[7].data_ptr<real>(),aux(xs[8]),aux(xs[9]),aux(xs[10]),
            Closed?aux(xs[11]):nullptr,Closed?aux(xs[12]):nullptr,T,F,hop,K};
    int bytes=sizeof(real)*Plane*((K+Tile-1)/Tile+Tile);
    int total=bytes+sizeof(Scratch);
    TORCH_CHECK(total<98304,"v4 checkpoint exceeds shared memory budget");
    if(!dy.numel()) {
        render<<<B,128,0,stream>>>(x,out[0].data_ptr<real>(),
                                  out[1].numel()?out[1].data_ptr<real>():nullptr);
    } else {
        Output y{out[0].data_ptr<real>(),out[1].data_ptr<real>(),out[2].data_ptr<real>(),
                 out[3].data_ptr<real>(),aux(out[4]),out[5].data_ptr<real>(),
                 out[6].data_ptr<real>(),aux(out[7]),aux(out[8]),aux(out[9]),
                 Closed?aux(out[10]):nullptr,Closed?aux(out[11]):nullptr};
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
std::vector<torch::Tensor> tract_v4(std::vector<torch::Tensor>,torch::Tensor,torch::Tensor,int,int,bool);
std::vector<int64_t> resources_v4(bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",&tract_v4);
    m.def("resources",&resources_v4,pybind11::arg("closed_loop")=false);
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
std::vector<int64_t> resources_v4(bool closed) {
    std::vector<int64_t> out;
    auto inspect=[&](auto kernel) {
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs,kernel));
        out.push_back(attrs.sharedSizeBytes);
        out.push_back(attrs.localSizeBytes);
        out.push_back(attrs.numRegs);
    };
    if(closed) {
        inspect(f32_closed::render); inspect(f32_closed::vjp);
        inspect(f64_closed::render); inspect(f64_closed::vjp);
        inspect(f32_female_closed::render); inspect(f32_female_closed::vjp);
        inspect(f64_female_closed::render); inspect(f64_female_closed::vjp);
    } else {
        inspect(f32::render); inspect(f32::vjp);
        inspect(f64::render); inspect(f64::vjp);
        inspect(f32_female::render); inspect(f32_female::vjp);
        inspect(f64_female::render); inspect(f64_female::vjp);
    }
    return out;
}
std::vector<torch::Tensor> tract_v4(std::vector<torch::Tensor> xs,torch::Tensor cp,
        torch::Tensor dy,int hop,int K,bool record) {
    const bool closed=xs.size()==13;
    TORCH_CHECK((xs.size()==11 || closed) && K>0 && K<=256 && hop>0,"invalid v4 config");
    const auto& a=xs[0];
    TORCH_CHECK(a.is_cuda() && a.dim()==3 && xs[4].dim()==2,"invalid v4 input");
    c10::cuda::CUDAGuard guard(a.device());
    int64_t B=a.size(0), F=a.size(1), T=xs[4].size(1), chunks=1+(T-1)/K;
    TORCH_CHECK(B>0 && T>0 && F==1+(T-1)/hop,"invalid v4 shape");
    TORCH_CHECK(a.scalar_type()==at::kFloat || a.scalar_type()==at::kDouble,"FP32/64 required");
    const int64_t po=a.size(2);
    const bool female=po==f32_female::PO;
    TORCH_CHECK(female || po==f32::PO,"invalid native grid");
    const int64_t plane=closed ? (female ? f32_female_closed::Plane : f32_closed::Plane)
                               : (female ? f32_female::Plane : f32::Plane);
    const int64_t nf=female ? f32_female::NF : f32::NF;
    const int64_t widths[]={F*po,F*(po-1),F,F,T,nf,F*f32::NC,T*5,F*po,F*po,F*3,F*f32::GC,f32::GP};
    auto valid=[&](const torch::Tensor& t) {
        return t.is_contiguous() && t.device()==a.device() && t.scalar_type()==a.scalar_type();
    };
    for(size_t j=0;j<xs.size();++j) TORCH_CHECK(valid(xs[j]) &&
        (xs[j].numel()==B*widths[j] || (j>=8 && j<11 && !xs[j].numel())),"bad v4 tensor");
    std::vector<torch::Tensor> out;
    if(!dy.numel()) {
        out.push_back(torch::empty_like(xs[4]));
        out.push_back(record ? torch::empty({B,chunks,plane},a.options()) : torch::empty({0},a.options()));
    } else {
        TORCH_CHECK(valid(cp) && cp.numel()==B*chunks*plane && valid(dy) && dy.numel()==B*T,
                    "invalid v4 checkpoint or output cotangent");
        for(size_t j=0;j<xs.size();++j) {
            if(j==7) continue;
            if(j==4 && closed) out.push_back(torch::empty({0},a.options()));
            else out.push_back(xs[j].numel() ? torch::zeros_like(xs[j]) : xs[j]);
        }
    }
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    const bool fp32=a.scalar_type()==at::kFloat;
    auto launch=female ? (fp32 ? f32_female::launch : f64_female::launch)
                       : (fp32 ? f32::launch : f64::launch);
    if(closed) launch=female ? (fp32 ? f32_female_closed::launch : f64_female_closed::launch)
                            : (fp32 ? f32_closed::launch : f64_closed::launch);
    launch(xs,cp,dy,out,hop,K,stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


def _glot_hooks():
    return dict(
        CODE=_cuda_glottis(), FIELD="GlotMem gl;",
        INIT="if(i==96) for(int j=0;j<GS;++j) h.gl.s[j]=initial[j];",
        SAVE="if(i==96) glottis_save(dst,h.gl);",
        RESTORE="if(i==96) glottis_restore(h.gl,src);",
        BARS=f"""if(i==1) {{
            for(int j=0;j<GS;++j) h.gl.b[j]=0;
            for(int j=0;j<GC;++j) h.gl.dx[j]=0;
            for(int j=0;j<GP;++j) h.gl.bp[j]=0;
            for(int j=0;j<{_GLOT_LINEAR};++j) h.gl.right[j]=0;
            h.gl.lag=0;
        }}""",
        FLUSH="if(i==1) for(int j=0;j<GP;++j) y.gp[j]=h.gl.bp[j];",
        FORWARD="""
    // The last warp advances the glottis while the first builds jets.
    // Glottal adjacency is unconditional (kind 0). Port flow reads ap
    // only after the next CTA barrier. Aspiration takes the previous Ag.
    if(i==96) {
        if constexpr (Reverse) h.ap[1]=x.ag[t];
        else h.ap[1]=glottis_step<false,Emit>(x,y,h.gl,t,h.p[FO-1]-h.p[0],0);
    }
    if(t==0) __syncthreads();
    if(i==1) h.ga=t?x.ag[t-1]:h.ap[1];
""",
        ADJOINT="""
        // Port 1 owns both Ag cotangents. The lag crosses tile/chunk
        // boundaries. At tick zero old and current geometry alias.
        const real dAg=dap+h.gl.lag+(t?real(0):dap0);
        h.gl.lag=dap0;
        h.ddp+=glottis_step<true,false>(x,y,h.gl,t,h.p[FO-1]-h.p[0],dAg);
        // The following CTA barrier publishes h.ddp to both node owners.
""")


def _cuda_grid(topo,closed_loop=False):
    _OFF, _FIELDS, _LAYOUT = topo.off, topo.fields, topo.layout
    _PL, _PR = topo.pl, topo.pr
    N, E, NF = topo.N, topo.E, topo.NF
    plane,scratch = _layout(topo,closed_loop)
    c = (_CORE+_DRIVER).replace("@STEPS@", _cuda_steps(topo))
    hooks = _glot_hooks() if closed_loop else {}
    for key in ("CODE","FIELD","INIT","SAVE","RESTORE","BARS","FLUSH","FORWARD","ADJOINT"):
        c = c.replace(f"@GL_{key}@",hooks.get(key,""))
    c = c.replace("@MIX@",str(_OFF["mix"]))
    c = c.replace("@PAD@",f"real pad[{topo.pad}];" if topo.pad else "")
    c = c.replace("@AP@", str(_OFF["ap"])).replace("@DX@", str(_OFF["dx"]))
    c = c.replace("@SAVE@", _table(_LAYOUT, 0, "dst", "s", True))
    c = c.replace("@RESTORE@", _table(_LAYOUT, 0, "src", "s", False))
    c = c.replace("@FIXED@", _table({k: len(r) for k,r in _FIELDS.items()}, 0, "dst", "db", True,topo))
    incidence = [0]*N
    for i, (l,r) in enumerate(zip(_PL, _PR)):
        if i:
            assert not incidence[l]
            incidence[l] = -1-i
        assert not incidence[r]
        incidence[r] = i+1
    code = ""
    for ns, dtype, (k, tile, _) in (("f32", "float", FP32), ("f64", "double", FP64)):
        if topo is FEMALE: ns += "_female"
        if closed_loop: ns += "_closed"
        code += f"""
namespace {ns} {{
using real={dtype};
constexpr int N={N},E={E},P={P},NF={NF},NC={len(_CTRL)},Plane={plane},ScratchSize={scratch},Small={topo.n_small},Tile={tile},DefaultK={k};
constexpr bool Closed={str(closed_loop).lower()};
constexpr int TractPlane={topo.PLANE},GS={GLOT_STATE_WORDS},GC={len(GLOT_FRAME_NAMES)},GP={len(GLOT_V6_NAMES)};
constexpr int DEG={topo.degree},TRACHEA_EDGE={topo.trachea_edge};
constexpr int PH={topo.ph},ORAL_N={topo.oral},PO={topo.po},LIP={topo.lip},OL={topo.ol},TR={topo.trach},FO={topo.fossa},FOSSA_NODE={topo.fossa_node};
struct State {{ real {','.join(k for k in _LAYOUT if k not in _HIST_SLOT and k not in _PO_STATE)}; }};
struct BodyGrad {{ real {','.join(k for k in _FIELDS if k not in _PO_FIELDS and k not in _BAR_SLOT and k not in topo.small)}; }};
"""
        for key, v in (("pl", _PL), ("pr", _PR), ("incidence", incidence),
                       ("neighbor",topo.neighbor.T.ravel()),("link_kind",topo.kind.T.ravel()),
                       ("earlier",topo.earlier.T.astype(int).ravel())):
            code += f"__device__ __constant__ int {key}[] = {{"+",".join(map(str, v))+"};\n"
        code += c+"\n}\n"
    return code


def _cuda_source():
    return _HEADER+"".join(_cuda_grid(t,loop) for loop in (False,True)
                           for t in (MALE,FEMALE))+_ENTRY


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="ut_diff_fdtd_v4_r73_full", cpp_sources=_CPP, cuda_sources=_cuda_source(),
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-Xptxas=-v"],
                       with_cuda=True)


_once = torch.autograd.function.once_differentiable if torch is not None else lambda f: f


def _cuda_inputs(xs,aux,topo,fs,frame_hz,ckpt_every,gc,gp):
    # In closed-loop mode slot 4 is private output storage for the exact
    # emitted aperture. The backward replay reads it but never overwrites it.
    A,_,_,_,ag,body,_,xi = xs
    loop = ag is None
    if loop != (gc is not None and gp is not None) or (gc is None)!=(gp is None):
        raise ValueError("invalid external Ag / glottis inputs")
    if loop:
        xs = (*xs[:4],A.new_empty(xi.shape[:2]),*xs[5:])
        if gc.shape!=(*A.shape[:2],len(GLOT_FRAME_NAMES)) or gp.shape!=(len(A),len(GLOT_V6_NAMES)):
            raise ValueError("invalid packed glottis controls")
        aux = (*aux,gc,gp)
    if (not A.is_cuda or A.dtype not in (torch.float32,torch.float64)
            or any(z.device!=A.device or z.dtype!=A.dtype for z in (*xs,*aux) if z is not None)):
        raise TypeError("expected CUDA tensors of matching FP32 or FP64 dtype")
    hop,k = _config(xs,fs,frame_hz,ckpt_every,A.dtype==torch.float64,topo,loop)
    raw = [x.contiguous() for x in xs]
    raw[5] = _fixed(body,topo)
    empty = A.new_empty(0)
    raw.extend(empty if x is None else x.contiguous() for x in aux)
    return raw,empty,hop,k


class DiffFDTDMultiOrganV4(torch.autograd.Function if torch is not None else object):
    """Exact first-order discrete adjoint, using the same xi for replay."""
    @staticmethod
    def forward(ctx, A, open_g, Av, Psub, Ag, body, controls, xi, fs=FS, frame_hz=100, ckpt_every=None,
                topo="male", A_vol=None, A_min=None, sheen_ctrl=None, glot_ctrl=None, glot_params=None):
        topo = _topo(topo)
        ctx.body_width = body.shape[1]
        body = _body49(body)
        ctx.legacy_ctrl = controls.shape[-1]==13
        if ctx.legacy_ctrl:
            controls = torch.nn.functional.pad(controls,(0,5),value=-1.)
            pos = controls[:,:,2]+topo.ph
            controls[:,:,2] = torch.where(body[:,36:37]>0,pos,torch.floor(pos+.5))
        xs = (A, open_g, Av, Psub, Ag, body, controls, xi)
        raw,empty,hop,k = _cuda_inputs(xs,(A_vol,A_min,sheen_ctrl),topo,fs,frame_hz,
                                       ckpt_every,glot_ctrl,glot_params)
        record = any(ctx.needs_input_grad[:7]) or any(ctx.needs_input_grad[12:])
        q, cp = _extension().run(raw, empty, empty, hop, k, record)
        if record:
            ctx.save_for_backward(*raw, cp, body)
            ctx.config = hop, k
            ctx.topo = topo
        if Ag is None:
            ctx.mark_non_differentiable(raw[4])
            ctx.set_materialize_grads(False)
            return q,raw[4]
        return q

    @staticmethod
    @_once
    def backward(ctx, grad_output, grad_ag=None):
        needed = ctx.needs_input_grad
        if not (any(needed[:7]) or any(needed[12:])):
            return (None,)*len(needed)
        *raw, cp, body = ctx.saved_tensors
        grads = _extension().run(raw, cp, grad_output.contiguous(), *ctx.config, False)
        if needed[5]:
            grads[5] = _static_vjp(body, grads[5],ctx.topo)[:,:ctx.body_width]
        if ctx.legacy_ctrl:
            grads[6] = grads[6][...,:13]
            grads[6][:,:,2] *= body[:,36:37]>0
        # xi and the four solver arguments are non-differentiable.
        bars = (*grads[:7],None,None,None,None,None,*grads[7:])
        return tuple(bar if need else None for bar,need in zip(bars,needed))


_DUAL_STREAMS = {}


def _dual_streams(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pair = _DUAL_STREAMS.get(idx)
    if pair is None:
        pair = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        _DUAL_STREAMS[idx] = pair
    return pair


def _record_all(tensors, stream):
    for t in tensors:
        if t is not None and t.is_cuda and t.numel():
            t.record_stream(stream)


class _DualSexTractV4(torch.autograd.Function if torch is not None else object):
    """Run MALE and FEMALE tracts concurrently on two CUDA streams inside one Function."""
    @staticmethod
    def forward(ctx,
                m0, m1, m2, m3, m4, m5, m6, m7, ma0, ma1, ma2, body_m,
                f0, f1, f2, f3, f4, f5, f6, f7, fa0, fa1, fa2, body_f,
                fs=FS, frame_hz=100, ckpt_every=None, body_width=BODY_DIM,
                mgc=None,mgp=None,fgc=None,fgp=None):
        xs_m = (m0, m1, m2, m3, m4, m5, m6, m7)
        xs_f = (f0, f1, f2, f3, f4, f5, f6, f7)
        dev = m0.device
        raw_m,empty_m,hop_m,k_m = _cuda_inputs(xs_m,(ma0,ma1,ma2),MALE,fs,frame_hz,ckpt_every,mgc,mgp)
        raw_f,empty_f,hop_f,k_f = _cuda_inputs(xs_f,(fa0,fa1,fa2),FEMALE,fs,frame_hz,ckpt_every,fgc,fgp)
        needed = ctx.needs_input_grad
        rec_m = any(needed[:7]) or any(needed[8:11]) or any(needed[28:30])
        rec_f = any(needed[12:19]) or any(needed[20:23]) or any(needed[30:32])
        ctx.records = rec_m,rec_f
        ext = _extension()
        sm, sf = _dual_streams(dev)
        parent = torch.cuda.current_stream(dev)
        sm.wait_stream(parent)
        sf.wait_stream(parent)
        with torch.cuda.stream(sm):
            _record_all(raw_m, sm)
            qm, cp_m = ext.run(raw_m, empty_m, empty_m, hop_m, k_m, rec_m)
        with torch.cuda.stream(sf):
            _record_all(raw_f, sf)
            qf, cp_f = ext.run(raw_f, empty_f, empty_f, hop_f, k_f, rec_f)
        parent.wait_stream(sm)
        parent.wait_stream(sf)
        _record_all((qm, cp_m, qf, cp_f), parent)

        if rec_m or rec_f:
            ctx.save_for_backward(*raw_m, cp_m, body_m, *raw_f, cp_f, body_f)
            ctx.cfg = (hop_m, k_m, hop_f, k_f, body_width)
            ctx.streams = (sm, sf)
        if mgc is not None:
            ctx.mark_non_differentiable(raw_m[4],raw_f[4])
            return qm,qf,raw_m[4],raw_f[4]
        return qm, qf

    @staticmethod
    @_once
    def backward(ctx, grad_m, grad_f, *unused):
        needed = ctx.needs_input_grad
        rec_m,rec_f = ctx.records
        if not (rec_m or rec_f):
            return (None,)*len(needed)
        saved = ctx.saved_tensors
        n = len(saved)//2
        *raw_m,cp_m,body_m = saved[:n]
        *raw_f,cp_f,body_f = saved[n:]
        hop_m, k_m, hop_f, k_f, body_width = ctx.cfg
        dy_m = grad_m.contiguous()
        dy_f = grad_f.contiguous()
        ext = _extension()
        sm, sf = ctx.streams
        parent = torch.cuda.current_stream(dy_m.device)
        sm.wait_stream(parent)
        sf.wait_stream(parent)
        with torch.cuda.stream(sm):
            _record_all((*raw_m, cp_m, body_m, dy_m), sm)
            gm = ext.run(raw_m,cp_m,dy_m,hop_m,k_m,False) if rec_m else [None]*(len(raw_m)-1)
            if needed[5]:
                gm[5] = _static_vjp(body_m, gm[5], MALE)[:, :body_width]
        with torch.cuda.stream(sf):
            _record_all((*raw_f, cp_f, body_f, dy_f), sf)
            gf = ext.run(raw_f,cp_f,dy_f,hop_f,k_f,False) if rec_f else [None]*(len(raw_f)-1)
            if needed[17]:
                gf[5] = _static_vjp(body_f, gf[5], FEMALE)[:, :body_width]
        parent.wait_stream(sm)
        parent.wait_stream(sf)
        _record_all((*gm, *gf), parent)

        bars_m = (*gm[:7], None, *gm[7:10], None)
        bars_f = (*gf[:7], None, *gf[7:10], None)
        bars = (*bars_m,*bars_f,None,None,None,None,*gm[10:],*gf[10:])
        return tuple(b if n else None for b, n in zip(bars, needed))


class DiffMultiOrganTractV4(torch.nn.Module if torch is not None else object):
    """128 threads/tract, returns radiated Q in cm³/s at 96 kHz.

    A [B,F,36] nonnegative, open_g [B,F,35] in [0,1], Av/Psub
    [B,F], Ag [B,T], body [B,47 or 49], jet [B,F,35] nonnegative (pharyngeal
    and oral NoiseSpec weights or V7 oral weights, sum controls level) and fixed xi [B,T] or [B,T,5] in
    [-1,1]. Optional ph_len,or_len [B,F] override static lengths, art
    [B,F,7] uses ART_NAMES (teeth in branch units, abduction in cm²).
    Columns 8 and 9 optionally supply PTK and gap. Trace replay can append
    distance behind teeth, forward and reverse branch indices and oral gap.
    F=ceil(T/hop). A_vol >= 0 and A_min >= 0 share A's padded layout.
    Native geometry ramps from the previous knot (initially the first).
    Optional sublingual_area [B,F] replaces the static aperture in cm².
    sheen_ctrl [B,F,3] supplies final nonnegative gains in _SHEEN order.
    open_g is retained for compatibility. A and A_min set seals. At a sealed
    aperture the closed branch has zero subgradient. k<.95 selects 15+16
    native cells. Female padding is discarded before the custom function.

    Ag=None enables the deterministic 96 kHz feedback loop. Pass glot_ctrl
    [B,F,len(GLOT_FRAME_NAMES)] and glot_params [B,len(GLOT_V6_NAMES)] or
    dictionaries keyed by those names. Required frame fields are f0_hz,
    oq, skew, sharp (before sonorant shading) and effort_pressure (cmH2O).
    The optional voicing command defaults to 1. The native pole gates it.
    At hop 128 all commands hold for the native Rust block. At other
    rates continuous commands interpolate linearly. Cycle realizations
    and the optional tail_creak coefficient are held at the current knot.
    return_ag=True returns (Q, Ag) with a detached diagnostic aperture.
    Differentiate Q to train the source and tract together.
    """
    def __init__(self, fs=FS, frame_hz=100, ckpt_every=None):
        if torch is None:
            raise ImportError("PyTorch is required for the CUDA solver")
        super().__init__()
        self.fs, self.frame_hz, self.ckpt_every = fs, frame_hz, ckpt_every

    def forward(self,A,open_g,Av,Psub,Ag,body,jet,xi,ph_len=None,or_len=None,art=None,*,
                A_vol=None,A_min=None,sheen_ctrl=None,sublingual_area=None,
                glot_ctrl=None,glot_params=None,return_ag=False):
        gc,gp = _glot_inputs(A,Ag,glot_ctrl,glot_params)
        # The pad operation itself transposes 49 columns back to 47.
        body = _body49(body)
        body_width = body.shape[1]
        inputs = (A,open_g,Av,Psub,Ag,body,jet,xi,ph_len,or_len,art,A_vol,A_min,sheen_ctrl,sublingual_area,gc,gp)
        def prepare(topo, rows=None):
            xs = inputs if rows is None else tuple(
                None if x is None else x.index_select(0,rows) for x in inputs)
            raw = _inputs(*xs[:11],topo,xs[14])
            aux = _aux_inputs(xs[0],topo,*xs[11:14])
            return raw,aux,xs[5],xs[15:]

        female = (body[:,2]<.95).tolist()
        if not any(female) or all(female):
            topo = FEMALE if female[0] else MALE
            raw,aux,_,glot = prepare(topo)
            result = DiffFDTDMultiOrganV4.apply(*raw,self.fs,self.frame_hz,self.ckpt_every,
                                                topo.name,*aux,*(glot if gc is not None else ()))
            if gc is not None:
                return result if return_ag else result[0]
            return (result,Ag.detach()) if return_ag else result
        mi = torch.tensor([i for i, f in enumerate(female) if not f], device=A.device, dtype=torch.long)
        fi = torch.tensor([i for i, f in enumerate(female) if f], device=A.device, dtype=torch.long)
        raw_m,aux_m,body_m,glot_m = prepare(MALE,mi)
        raw_f,aux_f,body_f,glot_f = prepare(FEMALE,fi)
        result = _DualSexTractV4.apply(
            *raw_m,*aux_m,body_m,*raw_f,*aux_f,body_f,
            self.fs,self.frame_hz,self.ckpt_every,body_width,
            *((*glot_m,*glot_f) if gc is not None else ()))
        def merge(m,f):
            out = A.new_empty(xi.shape[:2])
            out.index_copy_(0,mi,m)
            out.index_copy_(0,fi,f)
            return out
        q = merge(*result[:2])
        if return_ag:
            return q,merge(*result[2:]) if gc is not None else Ag.detach()
        return q
