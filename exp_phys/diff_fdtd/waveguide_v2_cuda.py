"""CGS multi-organ staggered waveguide. No learned components.

State at the start of a step: integer-time pressure, walls, loads and ports,
half-step chain velocities and loss histories. See DIFF_FDTD_V2_DESIGN §2.
The NumPy oracle and the CPU torch path share a vectorized discrete adjoint.
CUDA runs one block per tract and replays short tiles in shared memory.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

N_ORAL, N_PHARYNX, N_NOSE, N_NODES, BODY_DIM = 32, 16, 22, 54, 16
RHO, C, MU = .00114, 35000., .000186
BULK = RHO*C*C
VISC_DC = .266041061
VISC_HZ = (248.890045, 2530.72058, 35298.6099)
VISC_R = (.657727628, 1.96480484, 12.4302886)
WALL_RAD = 0.26
LIP_RAD_SCALE = 1.35
TURB_HARVEST = 0.35
TURB_Z = 0.12
TURB_EREF = 10.0
PHARYNX_PERIM, ORAL_PERIM, NASAL_PERIM = 1.25, 1.50, 3.20
PHARYNX_R_SCALE, ORAL_R_SCALE = 1.57, 0.93
PHARYNX_M_SCALE, ORAL_M_SCALE = 1.52, 1.00
_VIS = math.sqrt(RHO*MU*math.pi*700) * math.sqrt(math.pi)
_TAIL = [*range(31), *range(32, 53)]
_HEAD = [i+1 for i in _TAIL]
_RAD = [31, 53]
_U = [(j+.5)/22 for j in range(22)]
_NOSE = [2.6 if u < .18 else 2-.6*(u-.18) if u < .75 else 1.4 if u < .9 else 1.
         for u in _U]


def _config(inputs, fs, frame_hz, ckpt_every, fp64):
    A, _, _, _, ag, *_ = inputs
    if A.ndim != 3 or ag.ndim != 2:
        raise ValueError("A must be [B,F,32] and Ag [B,T]")
    if not (isinstance(fs, int) and isinstance(frame_hz, int)
            and 0 < frame_hz <= fs < 2**31 and fs % frame_hz == 0):
        raise ValueError("fs must be a positive integer multiple of frame_hz")
    hop = fs // frame_hz
    b, f, t = *A.shape[:2], ag.shape[1]
    if not (0 < b < 2**31 and 0 < t < 2**31-256 and f == (t+hop-1)//hop):
        raise ValueError("require nonempty batch and F = ceil(T / hop)")
    expected = [(b,f,32), (b,f,31), (b,f), (b,f), (b,t), (b,16), (b,f,31), (b,t)]
    for x, shape in zip(inputs, expected):
        if tuple(x.shape) != shape:
            raise ValueError(f"expected {shape}, got {tuple(x.shape)}")
    k, tile, size = (16, 4, 8) if fp64 else (64, 8, 4)
    if ckpt_every is not None:
        k = ckpt_every
    if not isinstance(k, int) or k < 1 or shared_bytes(k, tile, size) >= 65536:
        raise ValueError("ckpt_every must be positive and fit in <64 KiB per CTA")
    return hop, k


def shared_bytes(k, tile, itemsize):
    """Static scratch and dynamic tile starts + tape, per backward CTA."""
    return itemsize * 64 * (24 + 8*((k+tile-1)//tile + tile))


def _ramp(t, frames, hop):
    i, r = divmod(t, hop)
    return i, min(i+1, frames-1), r/hop if i+1 < frames else 0.


class _State(NamedTuple):
    p: object
    v: object
    x: object                 # [B,52,3]
    w: object
    y: object                 # wall displacement
    j: object                 # lip, nostril
    u: object                 # fossa, transvelar
    pb: object
    vp: object                # glottis, velum
    E: object


def _cat(xp, *xs):
    return xp.concatenate(xs, 1)


def _sum(a):
    return a.sum(1)[:, None]


def _ends(xp, l, r):
    """Add tail and head contributions. There is no edge from 31 to 32."""
    z = xp.zeros_like(l[:, :1])
    return (_cat(xp, l[:, :31], z, l[:, 31:], z)
            + _cat(xp, z, r[:, :31], z, r[:, 31:]))


def _port(xp, a):
    # P^T a, P maps a port flow to signed node inflow.
    return _cat(xp, a[:, :1], a[:, 32:33]-a[:, 15:16])


def _shunt(xp, a):
    return _cat(xp, a[:, 4:5], a[:, 15:16]-a[:, 32:33])


def _sparse(xp, like, rad, sh, port):
    out = xp.zeros_like(like)
    out[:, _RAD] = rad
    out[:, 4] = sh[:, 0]
    out[:, 0] = port[:, 0]
    out[:, 15] = sh[:, 1]-port[:, 1]
    out[:, 32] = -out[:, 15]
    return out


def _root(xp, r, z, k, a):
    q = 2*r/(z+xp.sqrt(z*z+4*k*abs(r)))
    return xp.where(a > 0, q, xp.zeros_like(q))


def _remap(xp, v, old, a):
    active = (a > 0) & (old > 0)
    return 2*v*old*active/xp.where(active, old+a, xp.ones_like(a))


def _unmap(xp, grad, v, old, a):
    active = (a > 0) & (old > 0)
    t = 2*grad*active/xp.where(active, old+a, xp.ones_like(a))
    r = t*v/xp.where(active, old+a, xp.ones_like(a))
    return t*old, r*a, -r*old


class _Static:
    def __init__(self, xp, body, fs):
        def const(x):
            return (np.asarray(x, dtype=body.dtype) if xp is np else body.new_tensor(x))[None, :]

        self.xp, self.fs, self.h = xp, fs, 1./fs
        self.L, phi, R, M, K, rr, rl, f, qb, self.ns = (body[:, i:i+1] for i in range(10))
        k = self.L/17.1
        self.nose = k*k*self.ns*const(_NOSE)
        self.dx = _cat(xp, phi*self.L/16*const([1]*16), (1-phi)*self.L/16*const([1]*16),
                       11.4*k/22*const([1]*22))
        self.ell = (self.dx[:, _TAIL]+self.dx[:, _HEAD])/2
        self.inert = 2*fs*RHO*self.ell
        oral = const([1]*32+[0]*22)
        self.perim = const([PHARYNX_PERIM]*16+[ORAL_PERIM]*16+[NASAL_PERIM]*22)
        self.r_scale = const([PHARYNX_R_SCALE]*16+[ORAL_R_SCALE]*16+[0.]*22)
        self.m_scale = const([PHARYNX_M_SCALE]*16+[ORAL_M_SCALE]*16+[0.]*22)
        self.rad_scale = const([LIP_RAD_SCALE, 1.])
        self.M = self.m_scale*M+(1-oral)
        self.K = oral*K+(1-oral)*1.e6
        self.W = 2*fs*self.M+self.r_scale*R+(1-oral)*3000+.5*self.h*self.K
        self.skin = WALL_RAD*oral
        self.Gr = (9*math.pi**2/(128*RHO*C))/rr
        self.Lr = (8*RHO/(3*math.pi**1.5))*rl
        self.Cb = const([1.8, .05])*k**3/BULK
        self.omega = 2*fs*xp.tan(math.pi/fs*_cat(xp, f, xp.ones_like(f)*500))
        self.Lb = 1/(self.omega**2*self.Cb)
        self.qb = _cat(xp, qb, xp.ones_like(qb))
        self.Rb = self.omega*self.Lb/self.qb
        self.Wb = 2*fs*self.Lb+self.Rb+.5*self.h/self.Cb
        self.ip = 2*fs*RHO*k*const([.3, 1.])
        self.kp = RHO/(2*const([.70, .75])**2)
        omega = 2*math.pi*const(VISC_HZ)
        self.beta = omega/(fs+.5*omega)
        self.b = const(VISC_R)/(1+.5*self.h*omega)
        self.vis = _VIS*const([1]*31+[2.1]*21)
        self.jet_mask = const([0]*16+[1]*15+[0]*21)
        self.leak = -math.expm1(-self.h/.002)
        self.znose = xp.zeros_like(self.nose[:, 1:])

    def zero(self):
        xp = self.xp
        z = xp.zeros_like(self.dx)
        e = xp.zeros_like(self.ell)
        pair = z[:, :2]
        return _State(z, e, xp.zeros_like(e[:, :, None]*self.b), z, z,
                      pair, pair, pair, pair, z[:, :1])


class _Geometry(NamedTuple):
    A: object
    g: object
    a: object
    ap: object
    lr: object


def _geometry(c, A, g, ag, av):
    xp = c.xp
    A = _cat(xp, A, c.nose)
    g = _cat(xp, g, c.znose+1)
    r = c.dx/A
    a = g*2*c.ell/(r[:, _TAIL]+r[:, _HEAD])
    return _Geometry(A, g, a, _cat(xp, ag, av), c.Lr/xp.sqrt(c.rad_scale*A[:, _RAD]))


def _bsp_weights(w):
    w2 = w*w
    w3 = w2*w
    om = 1.-w
    return (om*om*om/6., (3.*w3-6.*w2+4.)/6., (-3.*w3+3.*w2+3.*w+1.)/6., w3/6.)


def _sample(c, xs, hop, t):
    A, g, av, ps, ag, _, jet, xi = xs
    frames = A.shape[1]
    i, j, w = _ramp(t, frames, hop)
    im1, ip1, ip2 = max(i-1, 0), min(i+1, frames-1), min(i+2, frames-1)
    b0, b1, b2, b3 = _bsp_weights(w)
    A_t = b0*A[:, im1]+b1*A[:, i]+b2*A[:, ip1]+b3*A[:, ip2]

    def interp(x):
        return x[:, i]+w*(x[:, j]-x[:, i])

    geo = _geometry(c, A_t, interp(g), ag[:, t:t+1], interp(av)[:, None])
    return geo, interp(ps)[:, None], _cat(c.xp, interp(jet), c.znose), xi[:, t:t+1]


def _mapped(c, s, old, cur):
    xp = c.xp
    return s._replace(p=s.p*(old.A/cur.A), v=_remap(xp, s.v, old.a, cur.a),
                      j=s.j*xp.sqrt(old.lr/cur.lr), vp=_remap(xp, s.vp, old.ap, cur.ap))


class _Tape(NamedTuple):
    mapped: _State
    loss: object
    diff: object
    kap: object
    z: object
    hist: object
    v: object
    sig: object
    gate: object
    rturb: object
    s_rp: object
    H: object
    S: object
    yr: object
    D: object
    Z: object
    vp: object
    p: object
    w: object
    u: object


def _step(c, state, old, geo, ps, jet, xi):
    xp, fs, h = c.xp, c.fs, c.h
    A, g, a, ap, lr = geo
    s = _mapped(c, state, old, geo)
    inv = 1/A
    visc = c.dx*inv*xp.sqrt(inv)
    s2 = c.vis*(visc[:, _TAIL]+visc[:, _HEAD])
    loss = xp.sqrt(s2)
    diff = inv[:, _TAIL]-inv[:, _HEAD]
    kap = .5*RHO*((1-g)**2+(a*diff)**2)
    e_frac = s.E/(s.E+TURB_EREF)
    rturb = c.jet_mask*(TURB_Z*(RHO*C)*jet*e_frac/(a+.2))
    z = c.inert+a*(s2*(VISC_DC+c.b.sum())+rturb)
    hist = (c.b*s.x).sum(2)
    power = jet*c.leak*fs*s.E
    r_pass = .5*s2*VISC_DC+rturb
    s_rp = xp.sqrt(r_pass)
    noise = 2*s_rp*(xp.sqrt(power+1.e-12)-1.e-6)*xi*c.jet_mask
    r = s.p[:, _TAIL]-s.p[:, _HEAD]+c.inert*s.v+loss*hist+noise
    v = _root(xp, r, z, kap, a)
    vn = 2*v-s.v
    flow = a*vn
    xn = s.x+c.beta*((loss*a*v)[:, :, None]-s.x)
    a_safe = xp.where(a > 0, a, xp.ones_like(a))
    dh = xp.where(a > 0, 2*xp.sqrt(a_safe/math.pi), xp.zeros_like(a))
    re = RHO/MU*abs(v)*dh
    sig = 1/(1+xp.exp((1800-re)/400))
    gate = c.jet_mask*sig*(.2/(.2+a))**2
    en = (1-c.leak)*s.E+TURB_HARVEST*h*_sum(gate*kap*a*abs(v)**3)

    H = (2*fs/BULK)*c.dx*A
    S = 2*c.perim*xp.sqrt(math.pi*A)*c.dx
    iw = (2*fs*c.M*s.w-c.K*s.y)/c.W
    ib = (2*fs*c.Lb*s.u-s.pb)/c.Wb
    ir = h/lr
    yr = c.Gr*c.rad_scale*A[:, _RAD]+.5*ir
    D = H+S/c.W
    D[:, _RAD] += yr
    D[:, 4] += 1/c.Wb[:, 0]
    I = S*iw
    I[:, _RAD] += s.j
    I[:, 4] += ib[:, 0]
    inflow = _ends(xp, -flow, flow)
    base = (H*s.p+inflow-fs*c.dx*(A-old.A)-I)/D
    Z = _cat(xp, 1/D[:, :1], 1/D[:, 15:16]+1/D[:, 32:33])
    d = _cat(xp, ps, xp.zeros_like(ps))-_port(xp, base)
    it, yt = ib[:, 1:], 1/c.Wb[:, 1:]
    den = 1+Z[:, 1:]*yt
    d[:, 1:] = (d[:, 1:]-Z[:, 1:]*it)/den
    zp = _cat(xp, Z[:, :1], Z[:, 1:]/den)
    vp = _root(xp, d+c.ip*s.vp, c.ip+zp*ap, c.kp, ap)
    up = ap*vp
    ut = it+yt*(d[:, 1:]-zp[:, 1:]*up[:, 1:])
    p = base
    p[:, 0] += up[:, 0]/D[:, 0]
    p[:, 15] -= (up[:, 1]+ut[:, 0])/D[:, 15]
    p[:, 32] += (up[:, 1]+ut[:, 0])/D[:, 32]
    w = iw+p/c.W
    u = ib+_shunt(xp, p)/c.Wb
    rad_load = s.j+ir*p[:, _RAD]
    rad = _cat(xp, rad_load[:, :1], s.j[:, 1:]+yr[:, 1:]*p[:, 53:54])
    q = _sum(rad)+_sum(c.skin*S*w)
    sn = _State(2*p-s.p, vn, xn, 2*w-s.w, s.y+h*w, rad_load,
                2*u-s.u, s.pb+h*u/c.Cb, 2*vp-s.vp, en)
    return sn, q, _Tape(s, loss, diff, kap, z, hist, v, sig, gate, rturb, s_rp, H, S, yr, D, Z, vp, p, w, u)


def _aperture_vjp(c, geo, da):
    """Transpose of the length-weighted harmonic aperture at both endpoints."""
    xp = c.xp
    r = c.dx/geo.A
    den = r[:, _TAIL]+r[:, _HEAD]
    q = da/den
    drag = q*geo.a
    dA = _ends(xp, drag, drag)*r/geo.A
    ddx = _ends(xp, q*geo.g, q*geo.g)-_ends(xp, drag, drag)/geo.A
    return dA, q*(2*c.ell), ddx


def _reverse(c, body, state, old, geo, jet, xi, tape, b, dq):
    xp, fs, h = c.xp, c.fs, c.h
    A, g, a, ap, lr = geo
    s, loss, diff, kap, z, hist, v, sig, gate, rturb, s_rp, H, S, yr, D, Z, vp, p, w, u = tape
    # Transpose the implicit residual in p_bar. Its Jacobian is D plus
    # two disjoint rank-one port terms. Tissue is parallel to the velum.
    gw = 2*b.w+h*b.y+dq*c.skin*S
    gu = 2*b.u+h*b.pb/c.Cb
    rv = (ap > 0)/(c.ip+2*c.kp*abs(vp))
    ir = h/lr
    rad_rhs = _cat(xp, (b.j[:, :1]+dq)*ir[:, :1], b.j[:, 1:]*ir[:, 1:]+dq*yr[:, 1:])
    rhs = 2*b.p+gw/c.W+_sparse(
        xp, p, rad_rhs, gu/c.Wb, -2*b.vp*rv)
    adm = ap*rv
    adm[:, 1] += 1/c.Wb[:, 1]
    lam = rhs/D
    corr = _port(xp, lam)*adm/(1+Z*adm)
    lam[:, 0] -= corr[:, 0]/D[:, 0]
    lam[:, 15] += corr[:, 1]/D[:, 15]
    lam[:, 32] -= corr[:, 1]/D[:, 32]

    db = xp.zeros_like(body)
    sw = (gw-S*lam)/c.W
    dw = 2*fs*c.M*sw-b.w
    dy = b.y-c.K*sw
    db[:, 2:3] = -_sum((sw*w*c.r_scale)[:, :32])
    db[:, 3:4] = 2*fs*_sum((sw*(s.w-w)*c.m_scale)[:, :32])
    db[:, 4:5] = -_sum((sw*(s.y+.5*h*w))[:, :32])
    ds = (dq*c.skin-lam)*w*S
    dA = ds/(2*A)
    ddx = ds/c.dx
    dp = H*lam-b.p
    dvol = fs*lam*(2*(s.p-p)/BULK-1)
    dA += c.dx*dvol
    dprev = c.dx*fs*lam
    ddx += fs*lam*((2/BULK)*(s.p-p)*A+(old.A-A))

    jr = dq-lam[:, _RAD]
    dj0 = b.j+jr
    dj = dj0*xp.sqrt(old.lr/lr)
    g_yr = _cat(xp, -lam[:, 31:32], jr[:, 1:])
    g_ir = _cat(xp, b.j[:, :1]+dq-.5*lam[:, 31:32], b.j[:, 1:]+.5*jr[:, 1:])
    gr = g_yr*p[:, _RAD]*c.Gr*c.rad_scale*A[:, _RAD]
    gl = -ir*p[:, _RAD]*g_ir
    rem = .25*dj0*s.j
    dA[:, _RAD] += (gr-.5*gl+rem)/A[:, _RAD]
    dprev[:, _RAD] -= rem/old.A[:, _RAD]
    db[:, 5:6] = -_sum(gr)/body[:, 5:6]
    db[:, 6:7] = _sum(gl)/body[:, 6:7]

    su = (gu-_shunt(xp, lam))/c.Wb
    du = 2*fs*c.Lb*su-b.u
    dpb = b.pb-su
    dlb = 2*fs*c.Lb*su*(s.u-u)
    drb = -c.Rb*su*u
    dcb = -h*u/c.Cb*(b.pb-.5*su)-dlb-drb
    db[:, 0:1] = 3*_sum(dcb)/c.L
    db[:, 7:8] = ((-2*dlb-drb)*2*math.pi*(1+(.5*h*c.omega)**2)/c.omega)[:, :1]
    db[:, 8:9] = -drb[:, :1]/c.qb[:, :1]

    pp = _port(xp, lam)
    rp = rv*(2*b.vp+ap*pp)
    dvp, dap0, dap = _unmap(xp, c.ip*rp-b.vp, state.vp, old.ap, ap)
    dap += pp*vp
    db[:, 0:1] += _sum(c.ip*rp*(s.vp-vp))/c.L

    # Staggered chain, separation work and the reservoir source.
    flow_bar = lam[:, _HEAD]-lam[:, _TAIL]
    vn_bar = b.v+flow_bar*a
    mem = (b.x*c.beta).sum(2)
    da = flow_bar*(2*v-s.v)+mem*loss*v
    dv = 2*vn_bar+mem*loss*a
    dl = mem*a*v
    speed = abs(v)
    dep = TURB_HARVEST*h*b.E*gate
    dkap = dep*a*speed**3
    work = dep*kap*speed**3
    a_safe = xp.where(a > 0, a, xp.ones_like(a))
    dh = xp.where(a > 0, 2*xp.sqrt(a_safe/math.pi), xp.zeros_like(a))
    ddh_da = xp.where(a > 0, 1/xp.sqrt(math.pi*a_safe), xp.zeros_like(a))
    dre = work*a*(1-sig)/400*(RHO/MU)
    da += work*(1-2*a/(.2+a))+dre*speed*ddh_da
    dv += xp.sign(v)*(3*dep*kap*a*v**2+dre*dh)
    r = dv*(a > 0)/(z+2*kap*speed)
    dv0, da0, dam = _unmap(xp, c.inert*r-vn_bar, state.v, old.a, a)
    da += dam
    dp += _ends(xp, r, -r)
    dx = b.x*(1-c.beta)+(r*loss)[:, :, None]*c.b
    dl += r*hist
    dz = -r*v
    dkap += dz*speed
    dc = VISC_DC+c.b.sum()
    da += dz*loss**2*dc+dkap*RHO*a*diff**2
    dg = dkap*RHO*(g-1)
    dr = dkap*RHO*a*a*diff
    dA -= _ends(xp, dr, -dr)/A**2
    dell = RHO*fs*r*(s.v-v)
    ddx += _ends(xp, dell, dell)

    root_power = xp.sqrt(c.leak*fs*jet*s.E+1.e-12)
    src = r*xi*c.jet_mask*(a > 0)
    dr_pass = src*(root_power-1.e-6)/s_rp
    dr_turb = dz*a+dr_pass
    inv_ae = 1/(a+.2)
    denom_e = s.E+TURB_EREF
    e_frac = s.E/denom_e
    c_turb = c.jet_mask*(TURB_Z*(RHO*C)*inv_ae)
    da += dz*rturb-dr_turb*rturb*inv_ae
    power_bar = src*s_rp/root_power*c.leak*fs
    djet = power_bar*s.E+dr_turb*c_turb*e_frac
    dE = (1-c.leak)*b.E+_sum(power_bar*jet+dr_turb*c_turb*jet*TURB_EREF/(denom_e*denom_e))
    dloss2 = c.vis*(.5*dl/loss+dz*a*dc+dr_pass*(.5*VISC_DC))
    dvis = _ends(xp, dloss2, dloss2)/(A*xp.sqrt(A))
    ddx += dvis
    dA -= 1.5*dvis*c.dx/A

    # Conserve Cp. dx is time independent, so it cancels in this ratio.
    dprev += dp*state.p/A
    dA -= dp*s.p/A
    dp *= old.A/A
    anew, gnew, dnew = _aperture_vjp(c, geo, da)
    aold, gold, dold = _aperture_vjp(c, old, da0)
    dA += anew
    dprev += aold
    ddx += dnew+dold
    dn = _sum(((dA+dprev)*A)[:, 32:])
    db[:, 9:10] = dn/c.ns
    db[:, 0:1] += (_sum(ddx*c.dx)+2*dn)/c.L
    db[:, 1:2] = c.L/16*(_sum(ddx[:, :16])-_sum(ddx[:, 16:32]))
    adj = _State(dp, dv0, dx, dw, dy, dj, du, dpb, dvp, dE)
    return (adj, (dA[:, :32], (dg+gnew)[:, :31], dap),
            (dprev[:, :32], gold[:, :31], dap0), rp[:, 0], db, djet[:, :31])


def _simulate(xp, xs, fs, hop, ckpt, grad=None, checkpoints=None):
    """Bound reverse storage even on CPU. Rebuild the local step for its VJP."""
    A, _, _, _, ag, body, _, _ = xs
    c = _Static(xp, body, fs)
    steps, frames = ag.shape[1], A.shape[1]
    if checkpoints is None:
        s, old, q = c.zero(), None, xp.empty_like(ag)
        saved = []
        for t in range(steps):
            if ckpt and t % ckpt == 0:
                saved.append(s)
            cur, ps, jet, xi = _sample(c, xs, hop, t)
            s, qt, _ = _step(c, s, old or cur, cur, ps, jet, xi)
            q[:, t] = qt[:, 0]
            old = cur
        if grad is None:
            return q, saved
    else:
        q, saved = None, checkpoints
    da, dg, dav, dps, dag, db, dj = (xp.zeros_like(x) for x in xs[:7])
    adj = c.zero()
    lag = (xp.zeros_like(da[:, 0]), xp.zeros_like(dg[:, 0]), xp.zeros_like(db[:, :2]))
    for start in reversed(range(0, steps, ckpt)):
        s = saved[start//ckpt]
        old = _sample(c, xs, hop, start-1)[0] if start else None
        history = []
        for t in range(start, min(start+ckpt, steps)):
            geo, ps, jet, xi = _sample(c, xs, hop, t)
            sn, _, tape = _step(c, s, old or geo, geo, ps, jet, xi)
            history.append((t, s, old or geo, geo, jet, xi, tape))
            s, old = sn, geo
        while history:
            t, state, old, geo, jet, xi, tape = history.pop()
            adj, now, prev, ps, dbody, jg = _reverse(
                c, body, state, old, geo, jet, xi, tape, adj, grad[:, t:t+1])
            ga, gg, gp = [n+l if t else n+l+o for n, l, o in zip(now, lag, prev)]
            lag = prev
            dag[:, t] = gp[:, 0]
            db += dbody
            i, j, w = _ramp(t, frames, hop)
            im1, ip1, ip2 = max(i-1, 0), min(i+1, frames-1), min(i+2, frames-1)
            b0, b1, b2, b3 = _bsp_weights(w)
            da[:, im1] += b0*ga
            da[:, i] += b1*ga
            da[:, ip1] += b2*ga
            da[:, ip2] += b3*ga
            for out, val in ((dg, gg), (dav, gp[:, 1]), (dps, ps), (dj, jg)):
                out[:, i] += (1-w)*val
                if i != j:
                    out[:, j] += w*val
    return q, (da, dg, dav, dps, dag, db, dj)


def ref_fdtd_v2_f64(A, open_g, Av, Psub, Ag, body, jet, xi, fs=96000, frame_hz=100,
                    grad_output=None):
    """Return (Q, None) or (Q, (dA, dopen, dAv, dPsub, dAg, dbody, djet)).

    Pure NumPy float64 VJP of sum(Q * grad_output). xi is a fixed realization.
    An exactly sealed aperture selects the closed branch (zero subgradient).
    """
    xs = tuple(np.asarray(a, np.float64) for a in (A, open_g, Av, Psub, Ag, body, jet, xi))
    hop, ckpt = _config(xs, fs, frame_hz, None, True)
    A, g, av, _, ag, body, jet, xi = xs
    if not all(np.isfinite(x).all() for x in xs):
        raise ValueError("nonfinite physical inputs")
    if ((A <= 0).any() or (g < 0).any() or (g > 1).any() or (ag < 0).any()
            or (av < 0).any() or (jet < 0).any() or (abs(xi) > 1).any()
            or (body[:, :10] <= 0).any() or (body[:, 1] >= 1).any()
            or (body[:, 7] >= fs/2).any()):
        raise ValueError("nonphysical geometry, aperture, load or excitation")
    if grad_output is not None:
        grad_output = np.asarray(grad_output, np.float64)
        if grad_output.shape != ag.shape or not np.isfinite(grad_output).all():
            raise ValueError("grad_output must be finite [B,T]")
    q, grads = _simulate(np, xs, fs, hop, ckpt if grad_output is not None else 0, grad_output)
    return q, grads if grad_output is not None else None


# C-compatible lane routines. CUDA instantiates the same source for float and
# double. Keeping barriers in the driver also permits serial host-C testing of
# the *actual* step, including the reverse and knot scatter, without nvcc.
_CORE = r"""
typedef struct {
    real fs,h,b1,b2,b3,t1,t2,t3,dc,leak;
    int F,T,hop,K;
} Params;
typedef struct {
    const real *A,*g,*av,*ps,*ag,*body,*jet,*xi;
} Input;
typedef struct {
    real *A,*g,*av,*ps,*ag,*body,*jet;
} Output;
typedef struct {
    real p,v,x1,x2,x3,w,y;  // dense
    real load,u,pb,E;       // load = port velocity or radiation J
} State;
typedef struct {
    real dx,nose,m,k,iw,perim,r_scale,m_scale,gr,lr,cb,lb,rb,ib,omega,ip,kp;
} Fixed;
typedef struct {
    real p[64],A[64],old[64],dx[64],flow[64],base[64],id[64],net[64];
    real rhs[64],lambda[64],right[64],prev[64],length[64],pressure[64];
    real sums[10][64]; // final per-lane derivatives of body[0:10]
} Scratch;
typedef struct {
    real A,A0,g,g0,j,ps,av,av0;
    real w,wp;
    int f;
} Sample;
typedef struct {
    int f;
    real am1,a0,a1,a2,g0,g1,j0,j1; // j slots carry Psub at 0, Av at 15, jet at 16..30
    real lag_ag;
} Knots;
typedef struct {
    real a,old,kap,loss,history,vm,v,z,sig,gate,rootP,rturb,srp;
} Edge;
typedef struct {
    real surface,iw,ir,yr,J,ib,port,port0,vm,v,Z,ut;
} Node;
typedef struct {
    real p,w,sw,gu,rv,extra;
} Mean;
typedef struct {
    real A,A0,g,g0,j,port,prior,ps,dp,dx;
} Bars;
typedef struct {
    real L,phi,r,m,k,rr,rl,hz,qb,nose;
} BodyGrad;
typedef struct { real prev,old,now; } RemapGrad;

FN real sq(real x) { return x*x; }
FN real cube(real x) { return x*x*x; }
FN real root(real r,real z,real k) {
    return 2*r/(z+SQRT(z*z+4*k*ABS(r)));
}
FN real remap(real v,real old,real a) {
    return a>0 && old>0 ? 2*old*v/(old+a) : 0;
}
FN RemapGrad unmap(real b,real v,real old,real a) {
    RemapGrad d = {};
    if(a>0 && old>0) {
        real f=2*b/(old+a);
        d.prev=f*old;
        d.old=f*v*a/(old+a);
        d.now=-f*v*old/(old+a);
    }
    return d;
}

FN Fixed setup(Params c,const real* b,int i) {
    Fixed q = {};
    real k=b[0]/R(17.1), phi=b[1];
    q.dx=i<16 ? phi*b[0]/16 : (i<32 ? (1-phi)*b[0]/16 : R(11.4)*k/22);
    real r=(i-32+R(.5))/22;
    q.nose=k*k*b[9]*(r<R(.18) ? R(2.6) :
            (r<R(.75) ? 2-R(.6)*(r-R(.18)) : (r<R(.9) ? R(1.4) : R(1))));
    q.perim=i<16 ? R(P_PERIM) : (i<32 ? R(O_PERIM) : R(N_PERIM));
    q.r_scale=i<16 ? R(P_R_SC) : (i<32 ? R(O_R_SC) : R(0));
    q.m_scale=i<16 ? R(P_M_SC) : (i<32 ? R(O_M_SC) : R(0));
    q.m=i<32 ? q.m_scale*b[3] : R(1);
    q.k=i<32 ? b[4] : R(1.e6);
    q.iw=1/(2*c.fs*q.m+(i<32 ? q.r_scale*b[2] : R(3000))+R(.5)*c.h*q.k);
    q.gr=R(9*PI*PI/(128*RHO*SOUND))/b[5];
    q.lr=R(8*RHO/(3*PI*1.7724538509055160273))*b[6];
    if(i==4 || i==15) {
        q.cb=(i==4 ? R(1.8) : R(.05))*cube(k)/R(BULK);
        q.omega=2*c.fs*TAN(R(PI)*c.h*(i==4 ? b[7] : R(500)));
        q.lb=1/(sq(q.omega)*q.cb);
        q.rb=q.omega*q.lb/(i==4 ? b[8] : R(1));
        q.ib=1/(2*c.fs*q.lb+q.rb+R(.5)*c.h/q.cb);
    }
    q.ip=2*c.fs*R(RHO)*k*(i==0 ? R(.3) : R(1));
    q.kp=R(.5*RHO)/sq(i==0 ? R(.70) : R(.75));
    return q;
}

FN real lerp(real a,real b,real w) {
    return w==1 ? b : a+w*(b-a);
}
FN real bsp4(real m1,real c0,real c1,real p2,real w) {
    real w2=w*w, w3=w2*w, om=1-w;
    return (om*om*om*m1+(3*w3-6*w2+4)*c0+(-3*w3+3*w2+3*w+1)*c1+w3*p2)/R(6);
}
// Assign a knot endpoint to the interval on its left. Both geometries
// therefore use the same cached pair even at a tile/checkpoint boundary.
FN Sample sample_at(Params c,Input x,Fixed q,int i,int t,Knots* cache) {
    int f=(t ? t-1 : 0)/c.hop;
    int j=f+1<c.F ? f+1 : f;
    int r=f==j ? 0 : t-f*c.hop;
    if(cache->f!=f) {
        cache->f=f;
        if(i<32) {
            int fm1=f>0 ? f-1 : 0;
            int fp2=f+2<c.F ? f+2 : c.F-1;
            cache->am1=x.A[32LL*fm1+i]; cache->a0=x.A[32LL*f+i];
            cache->a1=x.A[32LL*j+i]; cache->a2=x.A[32LL*fp2+i];
        }
        if(i<31) {
            cache->g0=x.g[31LL*f+i]; cache->g1=x.g[31LL*j+i];
            if(i==0) { cache->j0=x.ps[f]; cache->j1=x.ps[j]; }
            if(i==15) { cache->j0=x.av[f]; cache->j1=x.av[j]; }
            if(i>=16) { cache->j0=x.jet[31LL*f+i]; cache->j1=x.jet[31LL*j+i]; }
        }
    }
    Sample z = {};
    z.f=f; z.w=R(r)/c.hop; z.wp=R(r ? r-1 : 0)/c.hop;
    z.A=i<32 ? bsp4(cache->am1,cache->a0,cache->a1,cache->a2,z.w) : q.nose;
    z.A0=i<32 ? bsp4(cache->am1,cache->a0,cache->a1,cache->a2,z.wp) : q.nose;
    z.g=i<31 ? lerp(cache->g0,cache->g1,z.w) : R(1);
    z.g0=i<31 ? lerp(cache->g0,cache->g1,z.wp) : R(1);
    if(i>=16 && i<31) z.j=lerp(cache->j0,cache->j1,z.w);
    if(i==0) z.ps=lerp(cache->j0,cache->j1,z.w);
    if(i==15) {
        z.av=lerp(cache->j0,cache->j1,z.w);
        z.av0=lerp(cache->j0,cache->j1,z.wp);
    }
    return z;
}

FN void prepare(Scratch* sh,int i,Sample a,Fixed q,State s) {
    sh->p[i]=s.p*(a.A0/a.A);
    sh->A[i]=a.A; sh->old[i]=a.A0; sh->dx[i]=q.dx;
}
FN int edge_lane(int i) { return i<53 && i!=31; }
FN int anterior(int i) { return i>=16 && i<31; }

FN Edge series(Params c,Sample a,State s,Scratch* sh,int i,real xi) {
    Edge e = {};
    if(edge_lane(i)) {
        real l=sh->dx[i], m=sh->dx[i+1], u=1/a.A, v=1/sh->A[i+1];
        e.a=a.g*(l+m)/(l*u+m*v);
        e.old=a.g0*(l+m)/(l/a.A0+m/sh->old[i+1]);
        e.vm=remap(s.v,e.old,e.a);
        real vis=R(VIS)*(i>=32 ? R(2.1) : R(1));
        real s2=vis*(l*u*SQRT(u)+m*v*SQRT(v));
        e.loss=SQRT(s2);
        e.kap=R(.5*RHO)*(sq(1-a.g)+sq(e.a*(u-v)));
        real inertia=c.fs*R(RHO)*(l+m);
        e.z=inertia+e.a*s2*c.dc;
        e.history=c.b1*s.x1+c.b2*s.x2+c.b3*s.x3;
        if(e.a>0) {
            real r=sh->p[i]-sh->p[i+1]+inertia*e.vm+e.loss*e.history;
            if(anterior(i)) {
                real e_frac=s.E/(s.E+R(TURB_EREF));
                e.rturb=R(TURB_Z*RHO*SOUND)*a.j*e_frac/(e.a+R(.2));
                e.z+=e.a*e.rturb;
                real r_pass=R(.5*VDC)*s2+e.rturb;
                e.srp=SQRT(r_pass);
                e.rootP=SQRT(a.j*c.leak*c.fs*s.E+R(1.e-12));
                r+=2*e.srp*(e.rootP-R(1.e-6))*xi;
            }
            e.v=root(r,e.z,e.kap);
            if(anterior(i)) {
                real re=R(RHO/MU)*ABS(e.v)*(2*SQRT(e.a/R(PI)));
                e.sig=1/(1+EXP((1800-re)/400));
                e.gate=e.sig*sq(R(.2)/(R(.2)+e.a));
            }
        }
    }
    sh->flow[i]=e.a*(2*e.v-e.vm);
    return e;
}
FN real deposit(Edge e) { return e.gate*e.kap*e.a*cube(ABS(e.v)); }

FN Node node_base(Params c,Fixed q,Sample a,State s,Scratch* sh,int i) {
    Node n = {};
    n.surface=2*q.perim*SQRT(R(PI)*a.A)*q.dx;
    n.iw=(2*c.fs*q.m*s.w-q.k*s.y)*q.iw;
    real H=R(2/BULK)*c.fs*q.dx*a.A;
    real D=H+n.surface*q.iw, I=n.surface*n.iw;
    if(i==31 || i==53) {
        real a_rad=(i==31 ? R(LIP_SC) : R(1))*a.A;
        real u=SQRT(a_rad);
        n.ir=c.h*u/q.lr;
        n.yr=q.gr*a_rad+R(.5)*n.ir;
        n.J=s.load*SQRT(SQRT(a.A)/SQRT(a.A0));
        D+=n.yr; I+=n.J;
    }
    if(i==4 || i==15) {
        n.ib=(2*c.fs*q.lb*s.u-s.pb)*q.ib;
        if(i==4) { D+=q.ib; I+=n.ib; }
    }
    real flow=(i && i!=32 ? sh->flow[i-1] : R(0))-sh->flow[i];
    sh->id[i]=1/D;
    sh->base[i]=(H*sh->p[i]+flow-c.fs*q.dx*(a.A-a.A0)-I)*sh->id[i];
    return n;
}

// The owner of 15 solves the tissue and velum simultaneously, then
// publishes equal and opposite flows. Glottal pressure is implicit too.
FN void ports(Params c,Fixed q,Sample a,State s,Scratch* sh,int i,
              Input x,int t,Node* n) {
    if(i==0 || i==15) {
        real d=i==0 ? a.ps-sh->base[0] : sh->base[15]-sh->base[32];
        n->Z=sh->id[i]+(i==15 ? sh->id[32] : R(0));
        real Z=n->Z;
        if(i==15) {
            real f=1/(1+Z*q.ib);
            d=(d-Z*n->ib)*f; Z*=f;
        }
        n->port=i==0 ? x.ag[t] : a.av;
        n->port0=i==0 ? x.ag[t ? t-1 : 0] : a.av0;
        n->vm=remap(s.load,n->port0,n->port);
        if(n->port>0) n->v=root(d+q.ip*n->vm,q.ip+Z*n->port,q.kp);
        real U=n->port*n->v;
        if(i==15) {
            n->ut=n->ib+q.ib*(d-Z*U);
            U+=n->ut;
            sh->net[32]=U;
        }
        sh->net[i]=i==0 ? U : -U;
    }
}
FN Mean means(Fixed q,Node n,Scratch* sh,int i) {
    Mean m = {};
    m.p=sh->base[i]+((i==0 || i==15 || i==32) ? sh->net[i]*sh->id[i] : R(0));
    m.w=n.iw+m.p*q.iw;
    return m;
}
FN real advance(Params c,Fixed q,State* s,Edge e,Node n,Mean m,
                Scratch* sh,int i,real work) {
    s->p=2*m.p-sh->p[i];
    s->w=2*m.w-s->w; s->y+=c.h*m.w;
    real rad=i<32 ? R(WALL_R)*n.surface*m.w : R(0);
    if(i==31 || i==53) {
        s->load=n.J+n.ir*m.p;
        rad+=i==31 ? s->load : (n.J+n.yr*m.p);
    }
    if(i==4 || i==15) {
        real u=i==4 ? n.ib+q.ib*m.p : n.ut;
        s->u=2*u-s->u; s->pb+=c.h*u/q.cb;
    }
    if(i==0 || i==15) s->load=2*n.v-n.vm;
    s->v=2*e.v-e.vm;
    real inx=e.loss*e.a*e.v;
    s->x1+=c.t1*(inx-s->x1);
    s->x2+=c.t2*(inx-s->x2);
    s->x3+=c.t3*(inx-s->x3);
    if(i<32) s->E=(1-c.leak)*s->E+R(HARVEST)*c.h*work;
    return rad;
}


// Reverse the local residual, including both pressure feedback paths.
// A tissue or port term added at 15 also contributes its negative at 32.
FN void adj_rhs(Params c,Fixed q,Node n,State b,Mean* m,real dy,Scratch* sh,int i) {
    m->sw=2*b.w+c.h*b.y+(i<32 ? R(WALL_R)*dy*n.surface : R(0));
    real rhs=2*b.p+q.iw*m->sw;
    if(i==31) rhs+=(b.load+dy)*n.ir;
    else if(i==53) rhs+=b.load*n.ir+dy*n.yr;
    if(i==4 || i==15) {
        m->gu=2*b.u+c.h*b.pb/q.cb;
        m->extra=m->gu*q.ib;
    }
    if(i==0 || i==15) {
        m->rv=n.port>0 ? 1/(q.ip+2*q.kp*ABS(n.v)) : R(0);
        m->extra+=(i==0 ? -2 : 2)*b.load*m->rv;
    }
    sh->rhs[i]=rhs+m->extra;
}
FN void solve_adj(Fixed q,Node n,Mean m,Scratch* sh,int i) {
    if(i==32) return; // lane 15 owns both coefficients
    real l=sh->rhs[i]*sh->id[i];
    if(i==0) l/=1+n.Z*n.port*m.rv;
    if(i==15) {
        real r=(sh->rhs[32]-m.extra)*sh->id[32];
        real adm=n.port*m.rv+q.ib;
        real d=(l-r)*adm/(1+n.Z*adm);
        l-=sh->id[15]*d;
        sh->lambda[32]=r+sh->id[32]*d;
    }
    sh->lambda[i]=l;
}

FN Bars reverse_node(Params c,Fixed q,Sample a,State s,State* b,
                     Node n,Mean m,real dy,Scratch* sh,int i,BodyGrad* body) {
    Bars d = {};
    real l=sh->lambda[i], skin=i<32 ? R(WALL_R)*dy : R(0);
    real sw=(m.sw-n.surface*l)*q.iw;
    real ds=(skin-l)*m.w*n.surface;
    real dv=c.fs*l*(R(2/BULK)*(sh->p[i]-m.p)-1);
    d.dp=R(2/BULK)*c.fs*q.dx*a.A*l-b->p;
    d.A=ds/(2*a.A)+q.dx*dv;
    d.A0=c.fs*q.dx*l;
    d.dx=ds/q.dx+c.fs*l*(R(2/BULK)*(sh->p[i]-m.p)*a.A+(a.A0-a.A));
    if(i<32) {
        body->r-=q.r_scale*sw*m.w;
        body->m+=2*c.fs*q.m_scale*sw*(s.w-m.w);
        body->k-=sw*(s.y+R(.5)*c.h*m.w);
    }
    b->w=2*c.fs*q.m*sw-b->w;
    b->y-=q.k*sw;
    if(i==31 || i==53) {
        real a_rad=(i==31 ? R(LIP_SC) : R(1))*a.A;
        real gj=dy-l, j0=b->load+gj;
        real g_yr=i==31 ? -l : gj;
        real g_ir=i==31 ? (b->load+dy-R(.5)*l) : (b->load+R(.5)*gj);
        real gr=g_yr*m.p*q.gr*a_rad, gl=-n.ir*m.p*g_ir;
        real rem=R(.25)*j0*n.J;
        b->load=j0*SQRT(SQRT(a.A)/SQRT(a.A0));
        d.A+=(gr-R(.5)*gl+rem)/a.A;
        d.A0-=rem/a.A0;
        body->rr-=gr; body->rl+=gl;
    }
    if(i==4 || i==15) {
        real u=i==4 ? n.ib+q.ib*m.p : n.ut;
        real gu=(m.gu-l+(i==15 ? sh->lambda[32] : R(0)))*q.ib;
        real dl=2*c.fs*q.lb*gu*(s.u-u);
        real dr=-q.rb*gu*u;
        real dc=-c.h*u/q.cb*(b->pb-R(.5)*gu)-dl-dr;
        body->L+=3*dc;
        if(i==4) {
            body->hz+=(-2*dl-dr)*R(2*PI)*(1+sq(R(.5)*c.h*q.omega))/q.omega;
            body->qb-=dr;
        }
        b->u=2*c.fs*q.lb*gu-b->u;
        b->pb-=gu;
    }
    if(i==0 || i==15) {
        real pp=i==0 ? l : sh->lambda[32]-l;
        real r=m.rv*(2*b->load+n.port*pp);
        RemapGrad v=unmap(q.ip*r-b->load,s.load,n.port0,n.port);
        b->load=v.prev;
        d.port=v.now+pp*n.v;
        d.prior=v.old; d.ps=r;
        body->L+=q.ip*r*(n.vm-n.v);
    }
    return d;
}

FN void aperture_grad(real a,real g,real da,real l,real r,real A,real B,
                      real* dl,real* dr,real* dA,real* dB,real* dg) {
    real f=da/(l/A+r/B);
    *dg+=f*(l+r);
    *dl+=f*(g-a/A); *dr+=f*(g-a/B);
    *dA+=f*a*l/(A*A); *dB+=f*a*r/(B*B);
}

// Return this edge's contribution to the *previous* scalar reservoir.
FN real reverse_series(Params c,Sample a,State s,State* b,Edge e,real xi,
                       Scratch* sh,int i,Bars* d) {
    real r=0, right=0, prev=0, length=0, energy=0;
    if(edge_lane(i)) {
        real l=sh->dx[i], m=sh->dx[i+1], B=sh->A[i+1], B0=sh->old[i+1];
        real flow=sh->lambda[i+1]-sh->lambda[i];
        real dvn=b->v+flow*e.a;
        real mem=c.t1*b->x1+c.t2*b->x2+c.t3*b->x3;
        real da=flow*(2*e.v-e.vm)+mem*e.loss*e.v;
        real dv=2*dvn+mem*e.loss*e.a;
        real dl=mem*e.a*e.v, dk=0, speed=ABS(e.v);
        if(anterior(i) && e.a>0) {
            real dep=R(HARVEST)*c.h*b->E*e.gate;
            dk=dep*e.a*cube(speed);
            real work=dep*e.kap*cube(speed);
            real dre=work*e.a*(1-e.sig)*R(RHO/MU/400);
            real dh=2*SQRT(e.a/R(PI));
            da+=work*(1-2*e.a/(R(.2)+e.a))+dre*speed/SQRT(R(PI)*e.a);
            dv+=((e.v>0)-(e.v<0))*(3*dep*e.kap*e.a*sq(speed)+dre*dh);
        }
        if(e.a>0) r=dv/(e.z+2*e.kap*speed);
        RemapGrad v=unmap(c.fs*R(RHO)*(l+m)*r-dvn,s.v,e.old,e.a);
        b->v=v.prev;
        da+=v.now;
        b->x1=(1-c.t1)*b->x1+c.b1*e.loss*r;
        b->x2=(1-c.t2)*b->x2+c.b2*e.loss*r;
        b->x3=(1-c.t3)*b->x3+c.b3*e.loss*r;
        dl+=r*e.history;
        real dz=-r*e.v, diff=1/a.A-1/B;
        dk+=dz*speed;
        da+=dz*sq(e.loss)*c.dc+dk*R(RHO)*e.a*sq(diff);
        d->g=dk*R(RHO)*(a.g-1);
        real dr=dk*R(RHO)*sq(e.a)*diff;
        d->A-=dr/sq(a.A);
        right=dr/sq(B);
        d->dp+=r;
        real dell=R(RHO)*c.fs*r*(e.vm-e.v);
        real dr_pass=0;
        if(anterior(i) && e.a>0) {
            real src=r*xi;
            dr_pass=src*(e.rootP-R(1.e-6))/e.srp;
            real dr_turb=dz*e.a+dr_pass;
            real inv_ae=1/(e.a+R(.2));
            real denom_e=s.E+R(TURB_EREF);
            real e_frac=s.E/denom_e;
            real c_turb=R(TURB_Z*RHO*SOUND)*inv_ae;
            da+=dz*e.rturb-dr_turb*e.rturb*inv_ae;
            real power=src*e.srp/e.rootP*c.leak*c.fs;
            d->j=power*s.E+dr_turb*c_turb*e_frac;
            energy=power*a.j+dr_turb*c_turb*a.j*R(TURB_EREF)/sq(denom_e);
        }
        real dv2=R(VIS)*(i>=32 ? R(2.1) : R(1))*(R(.5)*dl/e.loss+dz*e.a*c.dc+R(.5*VDC)*dr_pass);
        real left_vis=dv2/(a.A*SQRT(a.A)), right_vis=dv2/(B*SQRT(B));
        d->dx+=dell+left_vis;
        length=dell+right_vis;
        d->A-=R(1.5)*left_vis*l/a.A;
        right-=R(1.5)*right_vis*m/B;
        aperture_grad(e.a,a.g,da,l,m,a.A,B,&d->dx,&length,&d->A,&right,&d->g);
        aperture_grad(e.old,a.g0,v.old,l,m,a.A0,B0,&d->dx,&length,&d->A0,&prev,&d->g0);
    }
    sh->right[i]=right; sh->prev[i]=prev; sh->length[i]=length; sh->pressure[i]=r;
    return energy;
}
FN void gather(Fixed q,Sample a,State s,State* b,Scratch* sh,int i,Bars* d,BodyGrad* body) {
    if(i && i!=32) {
        d->dp-=sh->pressure[i-1];
        d->A+=sh->right[i-1]; d->A0+=sh->prev[i-1];
        d->dx+=sh->length[i-1];
    }
    d->A0+=d->dp*s.p/a.A;
    d->A-=d->dp*sh->p[i]/a.A;
    b->p=d->dp*(a.A0/a.A);
    body->L+=d->dx*q.dx;
    if(i<32) body->phi+=(i<16 ? d->dx : -d->dx);
    else if(i<54) {
        real dn=(d->A+d->A0)*a.A;
        body->nose+=dn; body->L+=2*dn;
    }
}

FN void flush(Output y,int i,Knots* g,int F) {
    int f=g->f;
    if(f<0) return;
    int next=f+1<F;
    if(i<32) {
        int fm1=f>0 ? f-1 : 0;
        int fp1=f+1<F ? f+1 : F-1;
        int fp2=f+2<F ? f+2 : F-1;
        y.A[32LL*fm1+i]+=g->am1;
        y.A[32LL*f+i]+=g->a0;
        y.A[32LL*fp1+i]+=g->a1;
        y.A[32LL*fp2+i]+=g->a2;
    }
    if(i<31) {
        y.g[31LL*f+i]+=g->g0;
        if(next) y.g[31LL*(f+1)+i]+=g->g1;
        if(anterior(i)) {
            y.jet[31LL*f+i]+=g->j0;
            if(next) y.jet[31LL*(f+1)+i]+=g->j1;
        }
        if(i==0 || i==15) {
            real* port=i==0 ? y.ps : y.av;
            port[f]+=g->j0;
            if(next) port[f+1]+=g->j1;
        }
    }
}
// All t for a given (batch,face) have the same writer, including t-1.
FN void scatter(Params c,Sample a,Bars d,Output y,int i,int t,Knots* g) {
    if(i>=32) return;
    int f=a.f;
    if(g->f!=f) {
        flush(y,i,g,c.F);
        Knots z = {};
        z.f=f; z.lag_ag=g->lag_ag; *g=z;
    }
    real w=a.w, w2=w*w, w3=w2*w, om=1-w;
    real wp=a.wp, wp2=wp*wp, wp3=wp2*wp, omp=1-wp;
    g->am1+=(om*om*om*d.A+omp*omp*omp*d.A0)/R(6);
    g->a0+=((3*w3-6*w2+4)*d.A+(3*wp3-6*wp2+4)*d.A0)/R(6);
    g->a1+=((-3*w3+3*w2+3*w+1)*d.A+(-3*wp3+3*wp2+3*wp+1)*d.A0)/R(6);
    g->a2+=(w3*d.A+wp3*d.A0)/R(6);
    g->g0+=(1-a.w)*d.g+(1-a.wp)*d.g0;
    g->g1+=a.w*d.g+a.wp*d.g0;
    real value=i==0 ? d.ps : (i==15 ? d.port : d.j);
    g->j0+=(1-a.w)*value;
    g->j1+=a.w*value;
    if(i==0) {
        y.ag[t]=d.port+g->lag_ag+(t==0 ? d.prior : R(0));
        g->lag_ag=d.prior;
    }
    if(i==15) {
        g->j0+=(1-a.wp)*d.prior;
        g->j1+=a.wp*d.prior;
    }
}
FN void body_part(BodyGrad g,const real* b,Scratch* sh,int i) {
    sh->sums[0][i]=g.L/b[0]; sh->sums[1][i]=g.phi*b[0]/16;
    sh->sums[2][i]=g.r; sh->sums[3][i]=g.m; sh->sums[4][i]=g.k;
    sh->sums[5][i]=g.rr/b[5]; sh->sums[6][i]=g.rl/b[6];
    sh->sums[7][i]=g.hz; sh->sums[8][i]=g.qb/b[8]; sh->sums[9][i]=g.nose/b[9];
}

// The sparse plane stores load at 0/15/31/53, (u,pb) at 54:58, E at 58.
FN void save(real* p,State s,int i) {
    p[i]=s.p; p[64+i]=s.v; p[128+i]=s.x1; p[192+i]=s.x2;
    p[256+i]=s.x3; p[320+i]=s.w; p[384+i]=s.y;
    if(i<54 || i>58) p[448+i]=s.load;
    if(i==4) { p[448+54]=s.u; p[448+55]=s.pb; }
    if(i==15) { p[448+56]=s.u; p[448+57]=s.pb; }
    if(i==0) p[448+58]=s.E;
}
FN State restore(const real* p,int i) {
    State s = {};
    s.p=p[i]; s.v=p[64+i]; s.x1=p[128+i]; s.x2=p[192+i];
    s.x3=p[256+i]; s.w=p[320+i]; s.y=p[384+i];
    if(i<54) s.load=p[448+i];
    if(i==4) { s.u=p[448+54]; s.pb=p[448+55]; }
    if(i==15) { s.u=p[448+56]; s.pb=p[448+57]; }
    if(i<32) s.E=p[448+58];
    return s;
}
"""


def _defines(fp64):
    suffix = "" if fp64 else "f"
    return f"""
typedef {"double" if fp64 else "float"} real;
#define R(x) ((real)(x))
#define PI ({math.pi!r})
#define RHO ({RHO!r})
#define SOUND ({C!r})
#define MU ({MU!r})
#define BULK ({BULK!r})
#define VDC ({VISC_DC!r})
#define VIS ({_VIS!r})
#define WALL_R ({WALL_RAD!r})
#define LIP_SC ({LIP_RAD_SCALE!r})
#define HARVEST ({TURB_HARVEST!r})
#define TURB_Z ({TURB_Z!r})
#define TURB_EREF ({TURB_EREF!r})
#define P_PERIM ({PHARYNX_PERIM!r})
#define O_PERIM ({ORAL_PERIM!r})
#define N_PERIM ({NASAL_PERIM!r})
#define P_R_SC ({PHARYNX_R_SCALE!r})
#define O_R_SC ({ORAL_R_SCALE!r})
#define P_M_SC ({PHARYNX_M_SCALE!r})
#define O_M_SC ({ORAL_M_SCALE!r})
#define SQRT sqrt{suffix}
#define EXP exp{suffix}
#define TAN tan{suffix}
#define ABS fabs{suffix}
"""


def _coeffs(fs):
    w = [2*math.pi*f/fs for f in VISC_HZ]
    poles = [r/(1+.5*u) for r, u in zip(VISC_R, w)]
    return [fs, 1./fs, *poles, *(u/(1+.5*u) for u in w), VISC_DC+sum(poles),
            -math.expm1(-1./(fs*.002))]


_DRIVER = r"""
static_assert(sizeof(Scratch)==24*64*sizeof(real), "unexpected shared padding");
constexpr int Tile=sizeof(real)==4 ? 8 : 4;
constexpr int Plane=8*64;

FN real warp_sum(real x) {
    #pragma unroll
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

// Specialize away all tape/adjoint and Q work in the two replay loops.
template<bool Reverse,bool Emit>
FN real step(Params c,Input x,Fixed q,State& s,Knots& cache,Scratch& sh,int i,int t,
             State* adj=nullptr,BodyGrad* body=nullptr,Knots* sums=nullptr,
             Output y={},real dy=0) {
    Sample a=sample_at(c,x,q,i,t,&cache);
    real xi=x.xi[t];
    prepare(&sh,i,a,q,s);
    __syncthreads();
    Edge e=series(c,a,s,&sh,i,xi);
    __syncthreads();
    Node n=node_base(c,q,a,s,&sh,i);
    __syncthreads();
    ports(c,q,a,s,&sh,i,x,t,&n);
    __syncthreads();
    Mean m=means(q,n,&sh,i);
    if(!Reverse) {
        real work=i<32 ? warp_sum(deposit(e)) : R(0);
        real rad=advance(c,q,&s,e,n,m,&sh,i,work);
        if(Emit) {
            if(i==53) sh.net[53]=rad;
            if(i<32) rad=warp_sum(rad);
            __syncthreads();
            if(!i) return rad+sh.net[53];
        }
        return 0;
    }
    adj_rhs(c,q,n,*adj,&m,dy,&sh,i);
    __syncthreads();
    solve_adj(q,n,m,&sh,i);
    __syncthreads();
    Bars d=reverse_node(c,q,a,s,adj,n,m,dy,&sh,i,body);
    real energy=reverse_series(c,a,s,adj,e,xi,&sh,i,&d);
    if(i<32) adj->E=(1-c.leak)*adj->E+warp_sum(energy);
    __syncthreads();
    gather(q,a,s,adj,&sh,i,&d,body);
    scatter(c,a,d,y,i,t,sums);
    return 0;
}

FN Input batch_input(Params c,Input x,long long b) {
    return {x.A+32*b*c.F,x.g+31*b*c.F,x.av+b*c.F,x.ps+b*c.F,x.ag+b*c.T,
            x.body+16*b,x.jet+31*b*c.F,x.xi+b*c.T};
}
__global__ void render(Params c,Input xs,real* Q,real* ckpt) {
    __shared__ Scratch sh;
    int i=threadIdx.x;
    long long b=blockIdx.x;
    Input x=batch_input(c,xs,b);
    Fixed q=setup(c,x.body,i);
    State s{};
    Knots cache{-1};
    int chunks=1+(c.T-1)/c.K;
    for(int k=0;k<chunks;++k) {
        if(ckpt) save(ckpt+(b*chunks+k)*Plane,s,i);
        int end=min((k+1)*c.K,c.T);
        for(int t=k*c.K;t<end;++t) {
            real v=step<false,true>(c,x,q,s,cache,sh,i,t);
            if(!i) Q[b*c.T+t]=v;
        }
    }
}
__global__ void vjp(Params c,Input xs,const real* dy,const real* ckpt,Output ys) {
    __shared__ Scratch sh;
    extern __shared__ double aligned[];
    int i=threadIdx.x;
    long long b=blockIdx.x;
    Input x=batch_input(c,xs,b);
    Output y{ys.A+32*b*c.F,ys.g+31*b*c.F,ys.av+b*c.F,ys.ps+b*c.F,ys.ag+b*c.T,
             ys.body+16*b,ys.jet+31*b*c.F};
    Fixed q=setup(c,x.body,i);
    real* starts=reinterpret_cast<real*>(aligned);
    real* tape=starts+((c.K+Tile-1)/Tile)*Plane;
    State adj{};
    BodyGrad body{};
    Knots cache{-1}, sums{-1};
    int chunks=1+(c.T-1)/c.K;
    for(int k=chunks-1;k>=0;--k) {
        int begin=k*c.K,end=min(begin+c.K,c.T);
        int tiles=(end-begin+Tile-1)/Tile;
        State s=restore(ckpt+(b*chunks+k)*Plane,i);
        for(int j=0;j<tiles;++j) {
            save(starts+j*Plane,s,i);
            if(j==tiles-1) break;
            for(int t=begin+j*Tile;t<begin+(j+1)*Tile;++t)
                step<false,false>(c,x,q,s,cache,sh,i,t);
        }
        __syncthreads();  // E broadcast on restore
        for(int j=tiles-1;j>=0;--j) {
            int lo=begin+j*Tile,hi=min(lo+Tile,end);
            s=restore(starts+j*Plane,i);
            for(int t=lo;t<hi;++t) {
                save(tape+(t-lo)*Plane,s,i);
                // The reverse step reconstructs its own intermediate values.
                if(t+1<hi) step<false,false>(c,x,q,s,cache,sh,i,t);
            }
            __syncthreads();
            for(int t=hi-1;t>=lo;--t) {
                State old=restore(tape+(t-lo)*Plane,i);
                step<true,false>(c,x,q,old,cache,sh,i,t,&adj,&body,&sums,y,dy[b*c.T+t]);
            }
        }
    }
    flush(y,i,&sums,c.F);
    body_part(body,x.body,&sh,i);
    __syncthreads();
    // One reduction per body component, each lane reads both warps.
    for(int r=i/32;r<10;r+=2) {
        int j=i%32;
        real sum=warp_sum(sh.sums[r][j]+sh.sums[r][j+32]);
        if(!j) y.body[r]=sum;
    }
}

void run(const std::vector<torch::Tensor>& xs,const torch::Tensor& ckpt,
         const torch::Tensor& dy,std::vector<torch::Tensor>& out,
         const std::vector<double>& v,int hop,int K,cudaStream_t stream) {
    int B=xs[0].size(0), F=xs[0].size(1), T=xs[4].size(1);
    Params c{R(v[0]),R(v[1]),R(v[2]),R(v[3]),R(v[4]),R(v[5]),R(v[6]),R(v[7]),
             R(v[8]),R(v[9]),F,T,hop,K};
    Input x{xs[0].data_ptr<real>(),xs[1].data_ptr<real>(),xs[2].data_ptr<real>(),
            xs[3].data_ptr<real>(),xs[4].data_ptr<real>(),xs[5].data_ptr<real>(),
            xs[6].data_ptr<real>(),xs[7].data_ptr<real>()};
    if(!dy.numel()) {
        render<<<B,64,0,stream>>>(c,x,out[0].data_ptr<real>(),
                               out[1].numel() ? out[1].data_ptr<real>() : nullptr);
    } else {
        Output y{out[0].data_ptr<real>(),out[1].data_ptr<real>(),out[2].data_ptr<real>(),
                 out[3].data_ptr<real>(),out[4].data_ptr<real>(),out[5].data_ptr<real>(),
                 out[6].data_ptr<real>()};
        int bytes=sizeof(real)*Plane*((K+Tile-1)/Tile+Tile);
        int total=bytes+sizeof(Scratch);
        TORCH_CHECK(total<65536,"shared memory must be below 64 KiB");
        if(total>48*1024) {
            int limit;
            C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit,
                cudaDevAttrMaxSharedMemoryPerBlockOptin,xs[0].get_device()));
            TORCH_CHECK(total<=limit,"device shared memory too small for ckpt_every");
            C10_CUDA_CHECK(cudaFuncSetAttribute(vjp,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               int(limit-sizeof(Scratch))));
        }
        vjp<<<B,64,bytes,stream>>>(c,x,dy.data_ptr<real>(),ckpt.data_ptr<real>(),y);
    }
}
"""

_CPP = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> multi_organ(std::vector<torch::Tensor> xs,torch::Tensor ckpt,
    torch::Tensor dy,std::vector<double> v,int hop,int K,bool record);
std::vector<int64_t> multi_organ_resources();
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &multi_organ);
    m.def("resources", &multi_organ_resources);
}
"""

_CUDA_HEADER = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <vector>
#define FN static __device__ __forceinline__
"""

_CUDA_ENTRY = r"""
std::vector<int64_t> multi_organ_resources() {
    std::vector<int64_t> out;
    auto inspect=[&](auto kernel) {
        cudaFuncAttributes a{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&a,kernel));
        out.push_back(a.sharedSizeBytes);
        out.push_back(a.localSizeBytes);
        out.push_back(a.numRegs);
    };
    inspect(single_v2::render); inspect(single_v2::vjp);
    inspect(double_v2::render); inspect(double_v2::vjp);
    return out;
}

std::vector<torch::Tensor> multi_organ(std::vector<torch::Tensor> xs,torch::Tensor ckpt,
    torch::Tensor dy,std::vector<double> v,int hop,int K,bool record) {
    TORCH_CHECK(xs.size()==8 && v.size()==10 && K>0 && K<=256 && hop>0,"invalid v2 config");
    const auto& a=xs[0];
    TORCH_CHECK(a.dim()==3 && xs[4].dim()==2 && a.size(0)>0 && a.size(0)<INT32_MAX &&
                xs[4].size(1)>0 && xs[4].size(1)<INT32_MAX-256,"invalid sizes");
    int64_t b=a.size(0),t=xs[4].size(1),f=(t-1)/hop+1,chunks=(t-1)/K+1;
    int64_t counts[]={b*f*32,b*f*31,b*f,b*f,b*t,b*16,b*f*31,b*t};
    auto check=[&](const torch::Tensor& ten,int64_t n) {
        TORCH_CHECK(ten.is_cuda() && ten.device()==a.device() && ten.is_contiguous() &&
                    ten.scalar_type()==a.scalar_type() && ten.numel()==n,"bad v2 tensor");
    };
    for(int i=0;i<8;++i) check(xs[i],counts[i]);
    TORCH_CHECK(a.size(1)==f,"incorrect knot count");
    c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t stream=c10::cuda::getCurrentCUDAStream();
    std::vector<torch::Tensor> out;
    if(dy.numel()) {
        check(dy,b*t); check(ckpt,b*chunks*512);
        for(int i=0;i<7;++i)
            out.push_back(i==4 ? torch::empty_like(xs[i]) : torch::zeros_like(xs[i]));
    } else {
        out={torch::empty({b,t},a.options()),
             torch::empty({b,record ? chunks : int64_t(0),8,64},a.options())};
    }
    if(a.scalar_type()==at::kFloat) single_v2::run(xs,ckpt,dy,out,v,hop,K,stream);
    else if(a.scalar_type()==at::kDouble) double_v2::run(xs,ckpt,dy,out,v,hop,K,stream);
    else TORCH_CHECK(false,"expected FP32 or FP64");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


def _cuda_source():
    code = _CUDA_HEADER
    for name, fp64 in (("single_v2", False), ("double_v2", True)):
        code += f"namespace {name} {{\n"+_defines(fp64)+_CORE+_DRIVER+"\n}\n"
        code += "".join(f"#undef {s}\n" for s in
                        "R PI RHO SOUND MU BULK VDC VIS WALL_R LIP_SC HARVEST TURB_Z TURB_EREF P_PERIM O_PERIM N_PERIM P_R_SC O_R_SC P_M_SC O_M_SC SQRT EXP TAN ABS".split())
    return code+_CUDA_ENTRY


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="ut_diff_fdtd_v2", cpp_sources=_CPP, cuda_sources=_cuda_source(),
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-Xptxas=-v"],
                       with_cuda=True)


_once = torch.autograd.function.once_differentiable if torch is not None else lambda f: f


class DiffFDTDMultiOrgan(torch.autograd.Function if torch is not None else object):
    """First-order VJP for the seven controls. xi is replayed, never resampled."""

    @staticmethod
    def forward(ctx, A, open_g, Av, Psub, Ag, body, jet, xi,
                fs=96000, frame_hz=100, ckpt_every=None):
        xs = (A, open_g, Av, Psub, Ag, body, jet, xi)
        if (A.dtype not in (torch.float32, torch.float64) or
                any(x.device != A.device or x.dtype != A.dtype for x in xs)):
            raise TypeError("all eight tensors must share device and FP32/FP64 dtype")
        hop, k = _config(xs, fs, frame_hz, ckpt_every, A.dtype == torch.float64)
        xs = tuple(x.contiguous() for x in xs)
        ctx.config = fs, hop, k
        record = any(ctx.needs_input_grad[:7])
        if A.is_cuda:
            empty = A.new_empty(0)
            q, saved = _extension().run(xs, empty, empty, _coeffs(fs), hop, k, record)
            if record:
                ctx.save_for_backward(*xs, saved)
        else:
            q, states = _simulate(torch, xs, fs, hop, k if record else 0)
            if record:
                ctx.save_for_backward(*xs, *(x for state in states for x in state))
        return q

    @staticmethod
    @_once
    def backward(ctx, grad_output):
        needed = ctx.needs_input_grad
        if not any(needed[:7]):
            return (None,)*len(needed)
        xs, saved = ctx.saved_tensors[:8], ctx.saved_tensors[8:]
        fs, hop, k = ctx.config
        if xs[0].is_cuda:
            grads = _extension().run(xs, saved[0], grad_output.contiguous(),
                                     _coeffs(fs), hop, k, False)
        else:
            n = len(_State._fields)
            states = [_State(*saved[i:i+n]) for i in range(0, len(saved), n)]
            _, grads = _simulate(torch, xs, fs, hop, k, grad_output, states)
        return tuple(grads[i] if flag and i < 7 else None for i, flag in enumerate(needed))


class DiffMultiOrganTract(torch.nn.Module if torch is not None else object):
    """Stateless 54-node CGS tract. Returns Q [B,T] in cm³/s.

    body columns 0..9 are L, phi, R, M, K, rR, rL, fossa Hz, Qb and nasal
    scale. Columns 10..15 belong to the source and have zero tract derivative.
    Supply positive pocket areas, stable dx, nonnegative apertures, normalized
    anterior jet weights and bounded xi. The hot path does no device-to-host reads.
    """
    def __init__(self, fs: int = 96000, frame_hz: int = 100, ckpt_every: int | None = None):
        if torch is None:
            raise ImportError("PyTorch is required for DiffMultiOrganTract")
        super().__init__()
        self.fs, self.frame_hz, self.ckpt_every = fs, frame_hz, ckpt_every

    def forward(self, A: torch.Tensor, open_g: torch.Tensor, Av: torch.Tensor,
                Psub: torch.Tensor, Ag: torch.Tensor, body: torch.Tensor,
                jet: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return DiffFDTDMultiOrgan.apply(A, open_g, Av, Psub, Ag, body, jet, xi,
                                        self.fs, self.frame_hz, self.ckpt_every)


@lru_cache(maxsize=8)
def _decimator(device, dtype):
    # A synchronous, one-time copy makes the cached FIR usable on independent
    # streams, including when the first call came from an inference context.
    with torch.inference_mode(False):
        n = torch.arange(-127, 128, dtype=torch.float64, device="cpu")
        window = torch.kaiser_window(255, periodic=False, beta=8.6, device="cpu", dtype=n.dtype)
        taps = torch.sinc(n*(44000./96000.))*window
        return (taps/taps.sum()).to(device=device, dtype=dtype).reshape(1, 1, 255)


def radiate_and_decimate_48k(Q: torch.Tensor, fs: int = 96000,
                             dist_cm: float = 100.0) -> torch.Tensor:
    """Far-field dyn/cm². Center the FIR on samples 0,2,... (127-sample delay)."""
    if fs != 96000 or Q.ndim != 2 or not Q.shape[1] or Q.shape[1] % 2 or not dist_cm > 0:
        raise ValueError("expected nonempty even-length [B,T] at 96 kHz and positive distance")
    p = torch.diff(Q, dim=1, prepend=torch.zeros_like(Q[:, :1]))*(RHO*fs/(4*math.pi*dist_cm))
    return torch.nn.functional.conv1d(p[:, None, :], _decimator(Q.device, Q.dtype),
                                      stride=2, padding=127)[:, 0]

