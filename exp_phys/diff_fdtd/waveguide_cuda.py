"""Differentiable single-tube AirwayNetwork. CGS throughout, zero initial state."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

RHO, C, MU = 1.14e-3, 35000.0, 1.86e-4
WALL_CHEEK = (800.0, 2.1, 3.0e5)  # R, M, K per unit surface
NODE_MIN, SQUEEZE = 0.02, 0.12


@dataclass(frozen=True)
class _Config:
    samples: int
    hop: int
    ckpt: int
    wall: bool
    fs: int
    floor: float
    volume: float  # fs * dx
    ci: float      # C_node * fs / Q
    surface: float
    inert: float   # L * fs / (1/A_left + 1/A_right)
    visc: float
    kin: float
    lp: float
    g: float       # 1 / (2 R_rad A)
    h: float       # dt / (2 L_rad sqrt(A))

    def coeffs(self):
        return [self.fs, self.floor, self.volume, self.ci, self.surface, self.inert,
                self.visc, self.kin, self.lp, self.g, self.h, NODE_MIN, SQUEEZE]


def _config(a, u, wall, rad, fs, frame_hz, L_cm, dx, n_samples, ckpt_every, A_min):
    if a.ndim != 3 or u.ndim != 2 or u.shape[0] != a.shape[0] or min(*a.shape, u.shape[1]) < 1:
        raise ValueError("expected nonempty area [B,F,N] and drive [B,G]")
    b, frames, n = a.shape
    for p, size in ((wall, 3), (rad, 2)):
        if p is not None and tuple(p.shape) not in ((size,), (b, size)):
            raise ValueError(f"expected [{size}] or [{b},{size}]")
    if not (1 <= n <= 64 and isinstance(ckpt_every, int) and 1 <= ckpt_every <= 256):
        raise ValueError("require 1..64 sections and 1..256 samples per checkpoint")
    if not (fs > 0 and frame_hz > 0 and fs % frame_hz == 0):
        raise ValueError("fs must be a positive integer multiple of frame_hz")
    hop = int(fs // frame_hz)
    if n_samples is None:
        n_samples = frames * hop if u.shape[1] == frames else u.shape[1]
    if not isinstance(n_samples, int) or not (1 <= n_samples < 2**31 - 256):
        raise ValueError("invalid n_samples")
    if u.shape[1] not in (frames, n_samples):
        raise ValueError("drive length must match area frames or n_samples")
    dx = float(dx if dx is not None else L_cm / n)
    if not (math.isfinite(dx) and dx >= C / fs):
        raise ValueError("require finite dx and CFL = c/(fs*dx) <= 1")
    if not (math.isfinite(A_min) and A_min >= 2e-4):
        raise ValueError("A_min must keep all series branches open (>= 2e-4 cm²)")
    surface = 2 * math.sqrt(math.pi) * dx
    visc = math.sqrt(RHO * MU * (2 * math.pi * 700) / 2)
    return _Config(n_samples, hop, ckpt_every, wall is not None, fs, A_min,
                   dx * fs, dx * fs / (RHO * C * C), surface, RHO * dx * fs / 2,
                   visc * surface / 2, RHO / 2, -math.expm1(-2 * math.pi * 60 / fs),
                   9 * math.pi**2 / (256 * RHO * C),
                   3 * math.pi**1.5 / (16 * fs * RHO))


def _floor(xp, a, f):
    # C1 rational extension, exactly identity for a >= 2*f.
    low = f / (3 * f - a.clip(None, 2 * f))
    return xp.where(a >= 2 * f, a, f + f * low), low * low


def _ramp(t, frames, hop):
    i, r = divmod(t, hop)
    if i >= frames - 1:
        return frames - 1, frames - 1, 0.0
    return i, i + 1, r / hop


def _lerp(x, i, j, w):
    return x[:, i] + w * (x[:, j] - x[:, i])


def _cat(xp, x, y):
    return xp.concatenate((x, y), 1)


def _neighbors(xp, x):
    z = xp.zeros_like(x[:, :1])
    return _cat(xp, z, x[:, :-1]) + _cat(xp, x[:, 1:], z)


def _spill(xp, c, a, prev, target):
    q = a.clip(NODE_MIN, None)
    raw = c.volume * (prev.clip(NODE_MIN, None) - q)
    r = (a / SQUEEZE).clip(None, 1.0)
    keep = r * r * (3 - 2 * r)
    opened = xp.where((a >= SQUEEZE) | (target >= SQUEEZE), xp.ones_like(a), 0.0)
    count = _neighbors(xp, opened).clip(1, None)
    return q, raw, r, keep, opened, count


def _edges(xp, c, a, prev):
    ia = 1 / a
    ip = 1 / prev
    b = c.inert * (ia[:, :-1] + ia[:, 1:])
    old = c.inert * (ip[:, :-1] + ip[:, 1:])
    loss = c.visc * xp.sqrt(a) * ia * ia
    visc = loss[:, :-1] + loss[:, 1:]
    return ia, b, old, visc, ia[:, :-1] - ia[:, 1:]


class _State(NamedTuple):
    p: object
    u: object
    v: object
    x: object
    ul: object
    s1: object
    s2: object


def _step(xp, c, a, prev, target, drive, wall, rad, state):
    p, u, v, x, ul, s1, s2 = state
    q, raw, _, keep, opened, count = _spill(xp, c, a, prev, target)
    inj = raw * keep + opened * _neighbors(xp, raw * (1 - keep) / count)
    s1 = s1 + c.lp * (inj - s1)
    s2 = s2 + c.lp * (s1 - s2)

    _, b, old, visc, d = _edges(xp, c, a, prev)
    rhs = p[:, :-1] - p[:, 1:] + xp.where(b < old, b, old) * u
    k = c.kin * xp.where((rhs >= 0) == (d >= 0), xp.ones_like(d), 0.1) * d * d
    z = b + visc
    un = 2 * rhs / (z + xp.sqrt(z * z + 4 * k * abs(rhs)))

    if c.wall:
        r, m, stiff = wall
        v = ((c.fs * m - r / 2) * v + p - stiff * x) / (c.fs * m + r / 2)
        x = x + v / c.fs
    flow = (_cat(xp, drive, un) - _cat(xp, un, xp.zeros_like(ul))
            + s2 - c.surface * xp.sqrt(q) * v)
    ci = c.ci * q
    lip = a[:, -1:]
    ul0 = ul * xp.sqrt((lip / prev[:, -1:]).clip(None, 1.0))
    g, h = c.g * lip / rad[0], c.h * xp.sqrt(lip) / rad[1]
    load = g + h / 2
    pl, cl = p[:, -1:], ci[:, -1:]
    pn = (pl * (cl - load) + flow[:, -1:] - ul0) / (cl + load)
    ul = ul0 + h * (pl + pn)
    ur = (ul0 + ul) / 2 + g * (pl + pn)
    p = _cat(xp, p[:, :-1] + flow[:, :-1] / ci[:, :-1], pn)
    return _State(p, un, v, x, ul, s1, s2), ur


def _simulate(xp, c, area, drive, wall, rad, grad=None):
    """NumPy oracle and native torch CPU path. Save history only for the VJP."""
    frames = area.shape[1]
    a, slope = _floor(xp, area, c.floor)
    w = tuple(wall[:, i:i+1] for i in range(3))
    r = (rad[:, :1], rad[:, 1:])
    prev = a[:, 0]
    z = xp.zeros_like(prev)
    last = z[:, :1]
    s = _State(z, z[:, :-1], z, z, last, z, z)
    tape, audio = [], []
    framed = drive.shape[1] == frames
    for t in range(c.samples):
        i, j, f = _ramp(t, frames, c.hop)
        cur = _lerp(a, i, j, f)
        ug = _lerp(drive, i, j, f)[:, None] if framed else drive[:, t:t+1]
        target = a[:, j if f else i]
        sn, ur = _step(xp, c, cur, prev, target, ug, w, r, s)
        if grad is not None:
            tape.append((s, sn, cur, prev, target))
        audio.append((ur - last) * c.fs)
        s, prev, last = sn, cur, ur
    y = xp.concatenate(audio, 1)
    if grad is None:
        return y
    da, du, dw, dr = (xp.zeros_like(x) for x in (a, drive, wall, rad))
    adj = _State(z, z[:, :-1], z, z, z[:, :1], z, z)
    lag_a, lag_b = z, z[:, :-1]
    next_grad = z[:, :1]
    for t in range(c.samples - 1, -1, -1):
        gy = grad[:, t:t+1]
        adj, lag_a, lag_b, ga, gu = _reverse(
            xp, c, *tape.pop(), w, r, adj, lag_a, lag_b, c.fs * (gy - next_grad), dw, dr)
        i, j, f = _ramp(t, frames, c.hop)
        da[:, i] += (1 - f) * ga
        da[:, j] += f * ga
        if framed:
            du[:, i:i+1] += (1 - f) * gu
            du[:, j:j+1] += f * gu
        else:
            du[:, t:t+1] = gu
        next_grad = gy
    da[:, 0] += lag_a  # initial V = V(frame 0), initial U = UL = 0
    return y, (da * slope, du, dw, dr)


def _reverse(xp, c, s, sn, a, prev, target, wall, rad, adj, lag_a, lag_b, zur, dw, dr):
    """Transpose of one step. lag_a and lag_b are previous-area and previous-L*fs paths."""
    bp, bu, bv, bx, bul, bs1, bs2 = adj
    q, raw, r, keep, opened, count = _spill(xp, c, a, prev, target)
    ci = c.ci * q
    lip, oldlip = a[:, -1:], prev[:, -1:]
    g, h = c.g * lip / rad[0], c.h * xp.sqrt(lip) / rad[1]
    scale = xp.sqrt((lip / oldlip).clip(None, 1.0))
    psum, load = s.p[:, -1:] + sn.p[:, -1:], g + h / 2
    buln = bul + zur / 2
    bsum = h * buln + g * zur
    bf_lip = (bp[:, -1:] + bsum) / (ci[:, -1:] + load)
    bf = _cat(xp, bp[:, :-1] / ci[:, :-1], bf_lip)
    bp = _cat(xp, bp[:, :-1], bsum + bf_lip * (ci[:, -1:] - load))
    bul0 = buln + zur / 2 - bf_lip
    bul = bul0 * scale
    gh = h * psum * (buln - bf_lip / 2)
    gg = g * psum * (zur - bf_lip)
    dr[:, :1] -= gg / rad[0]
    dr[:, 1:] -= gh / rad[1]
    closing = xp.where(lip < oldlip, bul * s.ul / 2, 0.0)
    ga = lag_a + 0.0
    ga[:, -1:] += (gg + gh / 2 + closing) / lip

    bq = c.ci * bf * (s.p - sn.p)
    if c.wall:
        rw, mw, kw = wall
        surf = c.surface * xp.sqrt(q)
        bq = bq - 0.5 * surf * sn.v * bf / q
        bv0 = (bv + bx / c.fs - surf * bf) / (c.fs * mw + rw / 2)
        dw[:, 0] -= (bv0 * (s.v + sn.v)).sum(1) / 2
        dw[:, 1] += c.fs * (bv0 * (s.v - sn.v)).sum(1)
        dw[:, 2] -= (bv0 * s.x).sum(1)
        bp = bp + bv0
        bv, bx = (c.fs * mw - rw / 2) * bv0, bx - kw * bv0

    bs2 = bs2 + bf
    bs1 = bs1 + c.lp * bs2
    binj = c.lp * bs1
    bs1, bs2 = (1 - c.lp) * bs1, (1 - c.lp) * bs2
    bshare = _neighbors(xp, opened * binj) / count
    braw = binj * keep + (1 - keep) * bshare
    ga += (binj - bshare) * raw * (6 / SQUEEZE) * r * (1 - r)
    ga += xp.where(a > NODE_MIN, bq - c.volume * braw, 0.0)
    lag_a = xp.where(prev > NODE_MIN, c.volume * braw, 0.0)
    lag_a[:, -1:] -= closing / oldlip

    ia, b, old, visc, d = _edges(xp, c, a, prev)
    k0 = c.kin * xp.where((sn.u >= 0) == (d >= 0), xp.ones_like(d), 0.1)
    rhs_bar = (bu + bf[:, 1:] - bf[:, :-1]) / (b + visc + 2 * k0 * d * d * abs(sn.u))
    bz = -rhs_bar * sn.u
    bm = rhs_bar * s.u
    b_inert = lag_b + bz + xp.where(b < old, bm, 0.0)
    lag_b = xp.where(b < old, 0.0, bm)
    bd = 2 * k0 * d * bz * abs(sn.u)
    bu = xp.where(b < old, b, old) * rhs_bar
    zero = xp.zeros_like(bul)
    bp = bp + _cat(xp, rhs_bar, zero) - _cat(xp, zero, rhs_bar)
    br = _cat(xp, bz, zero) + _cat(xp, zero, bz)
    bi = _cat(xp, c.inert * b_inert + bd, zero) + _cat(xp, zero, c.inert * b_inert - bd)
    ga -= ia * ia * (bi + 1.5 * c.visc * br / xp.sqrt(a))
    return _State(bp, bu, bv, bx, bul, bs1, bs2), lag_a, lag_b, ga, bf[:, :1]


def ref_fdtd_f64(area_frames, glottal_drive_frames, wall_params=None, rad_params=None,
                 *, fs=96000, frame_hz=100, L_cm=17.5, dx=None, n_samples=None,
                 ckpt_every=128, A_min=0.005, grad_output=None):
    """Return [B,T] dU_rad/dt. With grad_output also return the four input VJPs.

    A missing wall is rigid. A missing radiation pair means unit scales. For
    sample-rate drive T is inferred when its length differs from the frame count.
    """
    a, u, w, r, grad = (None if x is None else np.asarray(x, dtype=np.float64)
                        for x in (area_frames, glottal_drive_frames, wall_params, rad_params, grad_output))
    c = _config(a, u, w, r, fs, frame_hz, L_cm, dx, n_samples, ckpt_every, A_min)
    b = len(a)
    if grad is not None and grad.shape != (b, c.samples):
        raise ValueError("grad_output must have shape [B,T]")
    if any(x is not None and not np.isfinite(x).all() for x in (a, u, w, r, grad)):
        raise ValueError("nonfinite solver input")
    if ((r is not None and (r <= 0).any()) or
            (w is not None and ((w < 0).any() or (w[..., 1] <= 0).any()))):
        raise ValueError("mass and radiation scales must be positive, R and K nonnegative")
    ww = np.broadcast_to(WALL_CHEEK if w is None else w, (b, 3))
    rr = np.broadcast_to((1.0, 1.0) if r is None else r, (b, 2))
    result = _simulate(np, c, a, u, ww, rr, grad)
    if grad is None:
        return result
    y, (da, du, dw, dr) = result

    def reduce(p, g):
        return None if p is None else (g.sum(0) if p.ndim == 1 else g)

    return y, (da, du, reduce(w, dw), reduce(r, dr))


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> fdtd_cuda(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, std::vector<double>, int, int, int, bool, bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &fdtd_cuda);
}
"""

_CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int MaxN = 64, Tile = 16;
template<class T> struct Params {
    T fs, floor, volume, ci, surface, inert, visc, kin, lp, g, h, node_min, squeeze;
    int n, frames, samples, hop, ckpt;
    bool wall, framed;
};
template<class T> struct Tissue { T num, den, stiff, rs, ls; };
template<class T> struct State {
    T p, u, v, x, s1, s2;  // last lane uses u for integer-time U_L
};
template<class T> struct Scratch {
    T p[MaxN], ia[MaxN], ip[MaxN], loss[MaxN], opened[MaxN];
    T u[MaxN], spill[MaxN], other[MaxN];
};
template<class T> struct Knots {
    int i;
    T a0, a1, u0, u1;
};
template<class T> struct Input {
    int i;
    T w, a, prev, target, ug;
};
template<class T> struct Edge { T b, old, z, d; };
template<class T> struct Bars {
    State<T> s;
    T lag_a, lag_b, next, rw, mw, kw, rs, ls;
};

template<class T> __device__ inline T sq(T x) { return x * x; }
template<class T> __device__ inline T floored(T x, T f) {
    return x >= 2*f ? x : f + f * (f / (3*f - x));
}
template<class T> __device__ inline T slope(T x, T f) {
    return x >= 2*f ? T(1) : sq(f / (3*f - x));
}
template<class T> __device__ inline T ramp(T l, T r, T w) {
    return w == T(1) ? r : l + w * (r - l);
}
template<class T> __device__ inline T neighbors(const T* a, int i, int n) {
    return (i ? a[i-1] : T(0)) + (i+1 < n ? a[i+1] : T(0));
}

// Endpoint knots belong to the incoming interval. Old geometry uses the same
// cached pair, even on the first step after a checkpoint.
template<class T> __device__ inline Input<T> inputs(
        const Params<T>& c, const T* a, const T* u, Knots<T>& cache, int t, int lane) {
    int i = min((t ? t-1 : 0) / c.hop, c.frames-1);
    if (cache.i != i) {
        int j = min(i+1, c.frames-1);
        cache.i = i;
        cache.a0 = floored(a[int64_t(i)*c.n + lane], c.floor);
        cache.a1 = floored(a[int64_t(j)*c.n + lane], c.floor);
        if (c.framed && lane == 0) {
            cache.u0 = u[i];
            cache.u1 = u[j];
        }
    }
    int r = i+1 == c.frames ? 0 : t-i*c.hop;
    T w = T(r) / c.hop, wp = T(r ? r-1 : 0) / c.hop;
    T cur = ramp(cache.a0, cache.a1, w);
    T prev = ramp(cache.a0, cache.a1, wp);
    T ug = lane ? T(0) : (c.framed ? ramp(cache.u0,cache.u1,w) : u[t]);
    return {i, w, cur, prev, t ? cache.a1 : cache.a0, ug};
}

template<class T> __device__ inline Tissue<T> tissue(
        const Params<T>& c, const T* w, const T* r) {
    return {w[1]*c.fs - w[0]/2, w[1]*c.fs + w[0]/2, w[2], r[0], r[1]};
}

template<bool Full, class T> __device__ inline void save(
        T* out, int n, int i, const State<T>& s) {
    out[i] = s.p; out[n+i] = s.u; out[2*n+i] = s.v; out[3*n+i] = s.x;
    if (Full) { out[4*n+i] = s.s1; out[5*n+i] = s.s2; }
}
template<bool Full, class T> __device__ inline State<T> restore(
        const T* in, int n, int i) {
    return {in[i],in[n+i],in[2*n+i],in[3*n+i],
            Full ? in[4*n+i] : T(0), Full ? in[5*n+i] : T(0)};
}
template<class T> __device__ inline void geometry(
        const Params<T>& c, const Input<T>& in, Scratch<T>& sh, int i) {
    T ia = T(1)/in.a;
    sh.ia[i] = ia;
    sh.ip[i] = T(1)/in.prev;
    sh.loss[i] = c.visc * sqrt(in.a) * ia * ia;
    sh.opened[i] = (in.a >= c.squeeze || in.target >= c.squeeze) ? T(1) : T(0);
}
template<class T> __device__ inline Edge<T> edge(
        const Params<T>& c, const Scratch<T>& sh, int i) {
    T b = c.inert * (sh.ia[i] + sh.ia[i+1]);
    T old = c.inert * (sh.ip[i] + sh.ip[i+1]);
    return {b, old, b + (sh.loss[i] + sh.loss[i+1]), sh.ia[i] - sh.ia[i+1]};
}
template<class T> __device__ inline T kfactor(const Params<T>& c, T rhs, T d) {
    return c.kin * ((rhs >= 0) == (d >= 0) ? T(1) : T(0.1));
}

template<class T> __device__ inline T advance(
        const Params<T>& c, const Tissue<T>& w, const Input<T>& in,
        State<T>& s, Scratch<T>& sh, int i) {
    bool lip = i+1 == c.n;
    T q = max(in.a,c.node_min), ci = c.ci*q;
    T raw = c.volume * (max(in.prev,c.node_min) - q);
    T r = min(in.a/c.squeeze,T(1)), keep = r*r*(3-2*r);
    geometry(c,in,sh,i);
    sh.p[i] = s.p;
    __syncthreads();
    T count = max(T(1),neighbors(sh.opened,i,c.n));
    sh.spill[i] = raw * (1-keep) / count;
    if (!lip) {
        Edge<T> e = edge(c,sh,i);
        T rhs = s.p - sh.p[i+1] + min(e.b,e.old)*s.u;
        T k = kfactor(c,rhs,e.d)*e.d*e.d;
        s.u = 2*rhs / (e.z + sqrt(e.z*e.z + 4*k*fabs(rhs)));
    }
    sh.u[i] = lip ? T(0) : s.u;
    if (c.wall) {
        s.v = (w.num*s.v + s.p - w.stiff*s.x) / w.den;
        s.x += s.v / c.fs;
    }
    __syncthreads();
    T inj = raw*keep + sh.opened[i]*neighbors(sh.spill,i,c.n);
    s.s1 += c.lp * (inj - s.s1);
    s.s2 += c.lp * (s.s1 - s.s2);
    T flow = (i ? sh.u[i-1] : in.ug) - sh.u[i] + s.s2 - c.surface*sqrt(q)*s.v;
    if (!lip) {
        s.p += flow / ci;
        return T(0);
    }
    T ul0 = s.u * sqrt(min(in.a/in.prev,T(1)));
    T g = c.g*in.a/w.rs, h = c.h*sqrt(in.a)/w.ls, load = g+h/2;
    T pn = (s.p*(ci-load) + flow - ul0) / (ci+load);
    T psum = s.p + pn;
    s.p = pn;
    s.u = ul0 + h*psum;
    return (ul0+s.u)/2 + g*psum;
}

template<class T> __global__ void forward_kernel(
        Params<T> c, const T* area, const T* drive, const T* wall, const T* rad,
        T* y, T* snapshots) {
    const int i = threadIdx.x;
    const int64_t b = blockIdx.x;
    const T* a = area + b*c.frames*c.n;
    const T* u = drive + b*(c.framed ? c.frames : c.samples);
    const int chunks = (c.samples-1)/c.ckpt + 1;
    Tissue<T> w = tissue(c,wall+b*3,rad+b*2);
    __shared__ Scratch<T> sh;
    State<T> s{};
    Knots<T> cache{-1,0,0,0,0};
    T last = 0;
    for (int t = 0; t < c.samples; ++t) {
        if (snapshots && t % c.ckpt == 0)
            save<true>(snapshots + (b*chunks + t/c.ckpt)*6*c.n,c.n,i,s);
        Input<T> in = inputs(c,a,u,cache,t,i);
        T ur = advance(c,w,in,s,sh,i);
        if (i+1 == c.n) y[b*c.samples+t] = c.fs*(ur-last);
        last = ur;
    }
}


template<class T> __device__ inline void reverse_step(
        const Params<T>& c, const Tissue<T>& w, const Input<T>& in,
        const State<T>& s, const State<T>& sn, Bars<T>& b, T gy,
        Scratch<T>& sh, int i, T& ga, T& gu) {
    bool lip = i+1 == c.n;
    T q = max(in.a,c.node_min), ci = c.ci*q;
    T bp = b.s.p, bf, old_area = 0;
    ga = b.lag_a;
    if (!lip) {
        bf = bp / ci;
    } else {
        T zur = c.fs * (gy-b.next);
        b.next = gy;
        T scale = sqrt(min(in.a/in.prev,T(1)));
        T g = c.g*in.a/w.rs, h = c.h*sqrt(in.a)/w.ls;
        T load = g+h/2, psum = s.p+sn.p;
        T buln = b.s.u + zur/2;
        T bsum = h*buln + g*zur;
        bf = (bp+bsum)/(ci+load);
        bp = bsum + bf*(ci-load);
        b.s.u = (buln + zur/2 - bf)*scale;
        T gh = h*psum*(buln-bf/2), gg = g*psum*(zur-bf);
        b.rs -= gg/w.rs;
        b.ls -= gh/w.ls;
        T closing = in.a < in.prev ? b.s.u*s.u/2 : T(0);
        ga += (gg + gh/2 + closing)/in.a;
        old_area = -closing/in.prev;
    }
    gu = bf; // only lane 0 has an external drive
    T bq = c.ci*bf*(s.p-sn.p);
    if (c.wall) {
        T surf = c.surface*sqrt(q);
        bq -= surf*sn.v*bf/(2*q);
        T bv0 = (b.s.v + b.s.x/c.fs - surf*bf) / w.den;
        b.rw -= bv0*(s.v+sn.v)/2;
        b.mw += c.fs*bv0*(s.v-sn.v);
        b.kw -= bv0*s.x;
        bp += bv0;
        b.s.v = w.num*bv0;
        b.s.x -= w.stiff*bv0;
    }
    b.s.s2 += bf;
    b.s.s1 += c.lp*b.s.s2;
    T binj = c.lp*b.s.s1;
    b.s.s1 *= 1-c.lp;
    b.s.s2 *= 1-c.lp;
    geometry(c,in,sh,i);
    sh.p[i] = bf;
    sh.u[i] = sh.opened[i]*binj;
    __syncthreads();
    T count = max(T(1),neighbors(sh.opened,i,c.n));
    T bshare = neighbors(sh.u,i,c.n)/count;
    T raw = c.volume * (max(in.prev,c.node_min)-q);
    T r = min(in.a/c.squeeze,T(1)), keep = r*r*(3-2*r);
    T braw = binj*keep + (1-keep)*bshare;
    ga += (binj-bshare)*raw*(6/c.squeeze)*r*(1-r);
    if (in.a > c.node_min) ga += bq - c.volume*braw;
    b.lag_a = old_area + (in.prev > c.node_min ? c.volume*braw : T(0));
    if (!lip) {
        Edge<T> e = edge(c,sh,i);
        T k0 = kfactor(c,sn.u,e.d);
        T rhs_bar = (b.s.u + sh.p[i+1]-bf)/(e.z + 2*k0*e.d*e.d*fabs(sn.u));
        T bz = -rhs_bar*sn.u, bm = rhs_bar*s.u;
        T bi = c.inert*(b.lag_b + bz + (e.b < e.old ? bm : T(0)));
        b.lag_b = e.b < e.old ? T(0) : bm;
        T bd = 2*k0*e.d*bz*fabs(sn.u);
        b.s.u = min(e.b,e.old)*rhs_bar;
        bp += rhs_bar;
        ga -= sq(sh.ia[i])*(bi+bd) + T(1.5)*sh.loss[i]*sh.ia[i]*bz;
        sh.other[i] = -sq(sh.ia[i+1])*(bi-bd) - T(1.5)*sh.loss[i+1]*sh.ia[i+1]*bz;
        sh.spill[i] = rhs_bar;
    }
    __syncthreads();
    if (i) {
        bp -= sh.spill[i-1];
        ga += sh.other[i-1];
    }
    b.s.p = bp;
}

// Accumulate both interpolation weights in registers until a knot boundary.
// Only this lane writes its section, and only lane zero writes the drive.
template<class T> __device__ inline void flush(
        const Params<T>& c, const T* a, T* da, T* du, const Knots<T>& sums, int lane) {
    if (sums.i < 0) return;
    int i = sums.i, j = min(i+1,c.frames-1);
    int64_t left = int64_t(i)*c.n + lane, right = int64_t(j)*c.n + lane;
    da[left] += sums.a0 * slope(a[left],c.floor);
    if (j != i) da[right] += sums.a1 * slope(a[right],c.floor);
    if (!lane && c.framed) {
        du[i] += sums.u0;
        if (j != i) du[j] += sums.u1;
    }
}

template<class T> __global__ void backward_kernel(
        Params<T> c, const T* area, const T* drive, const T* wall, const T* rad,
        const T* dy, const T* snapshots, T* da, T* du, T* dw, T* dr) {
    const int i = threadIdx.x;
    const int64_t b = blockIdx.x;
    const T* a = area + b*c.frames*c.n;
    const T* u = drive + b*(c.framed ? c.frames : c.samples);
    da += b*c.frames*c.n;
    du += b*(c.framed ? c.frames : c.samples);
    const int chunks = (c.samples-1)/c.ckpt + 1;
    Tissue<T> w = tissue(c,wall+b*3,rad+b*2);
    __shared__ Scratch<T> sh;
    extern __shared__ double aligned[];
    T* starts = reinterpret_cast<T*>(aligned);
    T* tape = starts + ((c.ckpt+Tile-1)/Tile)*6*c.n;
    Bars<T> bars{};
    Knots<T> cache{-1,0,0,0,0}, sums{-1,0,0,0,0};
    for (int k = chunks-1; k >= 0; --k) {
        const int begin = k*c.ckpt, end = min(begin+c.ckpt,c.samples);
        const int tiles = (end-begin+Tile-1)/Tile;
        State<T> sn = restore<true>(snapshots + (b*chunks+k)*6*c.n,c.n,i);
        // Rebuild tile boundaries. Neither tape ever leaves shared memory.
        for (int j = 0; j < tiles; ++j) {
            save<true>(starts+j*6*c.n,c.n,i,sn);
            if (j+1 == tiles) break;
            for (int t = begin+j*Tile; t < begin+(j+1)*Tile; ++t)
                advance(c,w,inputs(c,a,u,cache,t,i),sn,sh,i);
        }
        for (int j = tiles-1; j >= 0; --j) {
            int lo = begin+j*Tile, hi = min(lo+Tile,end);
            sn = restore<true>(starts+j*6*c.n,c.n,i);
            for (int t = lo; t < hi; ++t) {
                save<false>(tape+(t-lo)*4*c.n,c.n,i,sn);
                advance(c,w,inputs(c,a,u,cache,t,i),sn,sh,i);
            }
            __syncthreads(); // sh.u changes roles
            for (int t = hi-1; t >= lo; --t) {
                State<T> s = restore<false>(tape+(t-lo)*4*c.n,c.n,i);
                Input<T> in = inputs(c,a,u,cache,t,i);
                T ga, gu, gy = i+1 == c.n ? dy[b*c.samples+t] : T(0);
                reverse_step(c,w,in,s,sn,bars,gy,sh,i,ga,gu);
                sn = s;
                if (t == 0) ga += bars.lag_a;
                if (in.i != sums.i) {
                    flush(c,a,da,du,sums,i);
                    sums = Knots<T>{in.i,0,0,0,0};
                }
                sums.a0 += (1-in.w)*ga;
                sums.a1 += in.w*ga;
                if (!i) {
                    if (c.framed) {
                        sums.u0 += (1-in.w)*gu;
                        sums.u1 += in.w*gu;
                    } else du[t] = gu;
                }
            }
        }
    }
    flush(c,a,da,du,sums,i);
    if (i+1 == c.n) { dr[2*b] = bars.rs; dr[2*b+1] = bars.ls; }
    sh.ia[i] = bars.rw;
    sh.ip[i] = bars.mw;
    sh.loss[i] = bars.kw;
    __syncthreads();
    if (!i) {
        T rw = 0, mw = 0, kw = 0;
        for (int j=0; j<c.n; ++j) {
            rw += sh.ia[j]; mw += sh.ip[j]; kw += sh.loss[j];
        }
        dw[3*b] = rw; dw[3*b+1] = mw; dw[3*b+2] = kw;
    }
}
} // namespace

std::vector<torch::Tensor> fdtd_cuda(
        torch::Tensor a, torch::Tensor u, torch::Tensor w, torch::Tensor r,
        torch::Tensor saved, torch::Tensor dy, std::vector<double> v,
        int samples, int hop, int ckpt, bool wall, bool record) {
    for (const auto& x : {a,u,w,r,saved,dy}) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.device()==a.device()
                    && x.scalar_type()==a.scalar_type(), "expected contiguous matching CUDA tensors");
    }
    TORCH_CHECK(a.dim()==3 && u.dim()==2 && w.dim()==2 && r.dim()==2 &&
                a.size(0)>0 && a.size(0)<=INT32_MAX && a.size(1)>0 && a.size(1)<INT32_MAX &&
                a.size(2)>0 && a.size(2)<=MaxN, "invalid solver dimensions");
    int batch = int(a.size(0)), frames = int(a.size(1)), n = int(a.size(2));
    TORCH_CHECK(samples>0 && samples<=INT32_MAX-256 && hop>0 && ckpt>0 && ckpt<=256 &&
                u.size(0)==batch && (u.size(1)==frames || u.size(1)==samples) &&
                w.size(0)==batch && w.size(1)==3 && r.size(0)==batch && r.size(1)==2 &&
                v.size()==13, "invalid solver arguments");
    int chunks = (samples-1)/ckpt+1;
    bool backward = dy.numel()!=0;
    c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    std::vector<torch::Tensor> out;
    if (backward) {
        TORCH_CHECK(dy.numel()==int64_t(batch)*samples &&
                    saved.numel()==int64_t(batch)*chunks*6*n, "invalid reverse buffers");
        out = {torch::zeros_like(a), u.size(1)==frames ? torch::zeros_like(u) : torch::empty_like(u),
               torch::empty_like(w), torch::empty_like(r)};
    } else {
        out = {torch::empty({batch,samples},a.options()),
               torch::empty({batch,record ? chunks : 0,6,n},a.options())};
    }
    AT_DISPATCH_FLOATING_TYPES(a.scalar_type(), "diff_fdtd", [&] {
        using T = scalar_t;
        Params<T> c{T(v[0]),T(v[1]),T(v[2]),T(v[3]),T(v[4]),T(v[5]),T(v[6]),
                    T(v[7]),T(v[8]),T(v[9]),T(v[10]),T(v[11]),T(v[12]),
                    n,frames,samples,hop,ckpt,wall,u.size(1)==frames};
        if (!backward) {
            forward_kernel<T><<<batch,n,0,stream>>>(c,a.data_ptr<T>(),u.data_ptr<T>(),
                w.data_ptr<T>(),r.data_ptr<T>(),out[0].data_ptr<T>(),
                record ? out[1].data_ptr<T>() : nullptr);
        } else {
            int bytes = int(sizeof(T))*n*(6*((ckpt+Tile-1)/Tile)+4*std::min(Tile,ckpt));
            if (bytes+int(sizeof(Scratch<T>)) > 48*1024) {
                int limit = 0;
                C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit,
                    cudaDevAttrMaxSharedMemoryPerBlockOptin, a.get_device()));
                int available = limit-int(sizeof(Scratch<T>));
                TORCH_CHECK(bytes<=available, "reduce ckpt_every for this device's shared memory");
                C10_CUDA_CHECK(cudaFuncSetAttribute(backward_kernel<T>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, std::min(available,81920)));
            }
            backward_kernel<T><<<batch,n,bytes,stream>>>(c,a.data_ptr<T>(),u.data_ptr<T>(),
                w.data_ptr<T>(),r.data_ptr<T>(),dy.data_ptr<T>(),saved.data_ptr<T>(),
                out[0].data_ptr<T>(),out[1].data_ptr<T>(),out[2].data_ptr<T>(),out[3].data_ptr<T>());
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline

    # PyTorch chooses the visible device's architecture (3090 = sm_86).
    return load_inline(name="ut_diff_fdtd", cpp_sources=_CPP, cuda_sources=_CUDA,
                       extra_cflags=["-O3"], extra_cuda_cflags=["-O3"], with_cuda=True)


def _cuda(c, tensors, saved, dy, record):
    return _extension().run(*tensors, saved, dy, c.coeffs(), c.samples, c.hop,
                            c.ckpt, c.wall, record)


def _batch_param(a, x, size):
    if x is None:
        return a.new_ones((len(a), size))
    return x.expand(len(a), size).contiguous()


_once = torch.autograd.function.once_differentiable if torch is not None else lambda f: f


class DiffFDTDWaveguide(torch.autograd.Function if torch is not None else object):
    """First-order analytic VJP. Use .apply(a, u, w, r, ...) or DiffFDTDTract."""

    @staticmethod
    def forward(ctx, area_frames, glottal_drive_frames, wall_params=None, rad_params=None,
                fs=96000, frame_hz=100, L_cm=17.5, dx=None, n_samples=None,
                ckpt_every=128, A_min=0.005):
        a, u, w, r = area_frames, glottal_drive_frames, wall_params, rad_params
        if a.device.type not in ("cpu", "cuda") or a.dtype not in (torch.float32, torch.float64):
            raise TypeError("expected CPU or CUDA float32/float64")
        if any(x is not None and (x.dtype != a.dtype or x.device != a.device) for x in (u, w, r)):
            raise TypeError("all input tensors must have the same dtype and device")
        c = _config(a, u, w, r, fs, frame_hz, L_cm, dx, n_samples, ckpt_every, A_min)
        tensors = (a.contiguous(), u.contiguous(), _batch_param(a, w, 3), _batch_param(a, r, 2))
        ctx.config = c
        ctx.shared = (w is not None and w.ndim == 1, r is not None and r.ndim == 1)
        record = any(ctx.needs_input_grad[:4])
        empty = a.new_empty(0)
        if a.is_cuda:
            y, saved = _cuda(c, tensors, empty, empty, record)
        else:
            y, saved = _simulate(torch, c, *tensors), empty
        if record:
            ctx.save_for_backward(*tensors, saved)
        return y

    @staticmethod
    @_once
    def backward(ctx, grad_output):
        a, u, w, r, saved = ctx.saved_tensors
        if a.is_cuda:
            grads = _cuda(ctx.config, (a, u, w, r), saved, grad_output.contiguous(), False)
        else:
            _, grads = _simulate(torch, ctx.config, a, u, w, r, grad_output)
        result = [None] * len(ctx.needs_input_grad)
        for i, needed in enumerate(ctx.needs_input_grad[:4]):
            if needed:
                result[i] = grads[i].sum(0) if i >= 2 and ctx.shared[i-2] else grads[i]
        return tuple(result)


class DiffFDTDTract(torch.nn.Module if torch is not None else object):
    """Stateless B x F x N tract -> B x samples, inferred N, optional rigid walls."""

    def __init__(self, *, fs=96000, frame_hz=100, L_cm=17.5, dx=None,
                 ckpt_every=128, A_min=0.005):
        if torch is None:
            raise ImportError("install PyTorch to use DiffFDTDTract, or use ref_fdtd_f64")
        super().__init__()
        self.fs, self.frame_hz, self.L_cm, self.dx = fs, frame_hz, L_cm, dx
        self.ckpt_every, self.A_min = ckpt_every, A_min

    def forward(self, area_frames, glottal_drive_frames, wall_params=None,
                rad_params=None, *, n_samples=None):
        return DiffFDTDWaveguide.apply(
            area_frames, glottal_drive_frames, wall_params, rad_params,
            self.fs, self.frame_hz, self.L_cm, self.dx, n_samples, self.ckpt_every, self.A_min)

