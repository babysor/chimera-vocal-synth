"""Parameter-free 48 kHz glottal flow and anterior jet noise in CGS units.

Each knot is at the start of its hop, as in DiffFDTDTract. With only controls
the result is glottal volume flow [B,T] in cm³/s. Supplying area_frames returns
(flow, anterior) where anterior [B,T] is added to the *radiated* flow derivative
in cm³/s². No post-filter or trainable noise source is involved.
"""
from __future__ import annotations

import math

import numpy as np

if __package__:
    from .waveguide_cuda import MU, RHO, torch
else:
    from waveguide_cuda import MU, RHO, torch

FS, FRAME_HZ = 48000, 100
HOP = FS // FRAME_HZ
_BANDS = ((600, 6000), (2000, 12000))


def _soft_clip(x, lo, hi, width):
    """C¹ clamp with quadratic shoulders, exactly linear in the interior."""
    left = (lo + width - x).clip(0., 2 * width)
    right = (x - hi + width).clip(0., 2 * width)
    return x.clip(lo - width, hi + width) + (left * left - right * right) / (4 * width)


def _upsample(x, xp):
    # One broadcasted interpolation for all controls, without a [B,T,N] tract.
    if xp is np:
        end = np.concatenate((x[:, 1:], x[:, -1:]), axis=1)
        w = np.arange(HOP, dtype=x.dtype) / HOP
    else:
        end = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
        w = torch.arange(HOP, dtype=x.dtype, device=x.device) / HOP
    y = x[:, :, None, :] + (end - x)[:, :, None, :] * w[None, None, :, None]
    return y.reshape(x.shape[0], -1, x.shape[-1])


def _noise(x, channels, seed, white_noise, xp):
    """Independent unit-variance band noises. Pass [B,C,T] white samples for parity."""
    shape = (x.shape[0], channels, x.shape[1])
    white = white_noise
    if xp is np:
        if white is None:
            white = np.random.default_rng(seed).standard_normal(shape)
        white = np.asarray(white, dtype=x.dtype)
        gains = np.zeros((channels, shape[-1] // 2 + 1), dtype=x.dtype)
    else:
        if white is None:
            gen = torch.Generator(device=x.device).manual_seed(seed)
            white = torch.randn(shape, device=x.device, dtype=x.dtype, generator=gen)
        if white.dtype != x.dtype or white.device != x.device:
            raise TypeError("white_noise and controls must have matching dtype and device")
        gains = x.new_zeros((channels, shape[-1] // 2 + 1))
    if tuple(white.shape) != shape:
        raise ValueError(f"expected white_noise {shape}")
    # T is a whole number of hops and all cutoffs are multiples of FRAME_HZ.
    # Use exact bin indices so rounding cannot move a float32 cutoff by one bin.
    for i, (lo, hi) in enumerate(_BANDS[:channels]):
        gains[i, lo * shape[-1] // FS:hi * shape[-1] // FS] = math.sqrt(FS / (2 * (hi - lo)))
    return xp.fft.irfft(xp.fft.rfft(white) * gains, n=shape[-1])


def _excite(ctrl, area, use_frication, seed, white_noise, xp):
    if ctrl.ndim != 3 or ctrl.shape[2] != 5 or min(ctrl.shape) < 1:
        raise ValueError("expected nonempty [B,F,5] glottal_ctrl")
    oral = use_frication and area is not None
    if area is not None and (area.ndim != 3 or area.shape[:2] != ctrl.shape[:2]
                             or area.shape[2] < 1):
        raise ValueError("expected matching [B,F,N] area_frames")
    if oral:
        # Compute the bottleneck at motor knots. amin shares gradients at ties.
        if xp is np:
            ctrl = np.concatenate((ctrl, area.min(axis=-1, keepdims=True)), axis=-1)
        else:
            ctrl = torch.cat((ctrl, area.amin(dim=-1, keepdim=True)), dim=-1)
    samples = _upsample(ctrl, xp)
    f0 = _soft_clip(samples[..., 0], 55., 420., 2.)
    amp = samples[..., 1].clip(0., None)
    oq = samples[..., 2].clip(.35, .90)
    skew = samples[..., 3].clip(.45, .85)
    asp = samples[..., 4].clip(0., None)

    # Accumulate in double even for long float32 utterances. Start at phase 0.
    cycles = (xp.cumsum(f0, 1, dtype=xp.float64) - f0) / FS
    if xp is np:
        phase = cycles - np.floor(cycles)
    else:
        phase = (cycles - torch.floor(cycles.detach())).to(f0.dtype)
    # Two half-cosines joined at peak flow, with zero slope at the join and
    # at both ends of the open phase. The periodic extension is C¹ at wrap.
    u = phase / oq
    ramp = xp.minimum(u / skew, (1. - u) / (1. - skew)).clip(0., 1.)
    pulse = xp.sin((math.pi / 2) * ramp) ** 2
    noise = _noise(f0, 2 if oral else 1, seed, white_noise, xp)
    # Bounded, signed turbulent fluctuations, zero at closure. Flow cannot reverse.
    flow = amp * pulse * (1. + xp.tanh(asp * noise[:, 0]))
    if area is None:
        return flow
    if not oral:
        return flow, xp.zeros_like(flow)

    # Circular orifice, Re = rho * (Q/A) * diameter / mu. The cycle mean of
    # the pulse is amp*oq/2. Breathiness also proxies unmodulated leak as a
    # fraction of the 450 cm³/s flow scale, allowing jets without voicing.
    a = samples[..., 5].clip(.005, None)
    q = .5 * amp * oq + 450. * asp
    re = (2 * RHO / (MU * math.sqrt(math.pi))) * q / xp.sqrt(a)
    gate = 1. / (1. + xp.exp((1800. - re) / 400.))
    # Narrow constrictions divert a small fraction of flow into a turbulent
    # jet. Its envelope collapses upon release, giving brief noise bursts.
    jet = .05 * q * gate * (.2 / (.2 + a)) * noise[:, 1]
    anterior = xp.diff(jet, prepend=xp.zeros_like(jet[:, :1])) * FS
    return flow, anterior


def diff_glottis_numpy(glottal_ctrl, area_frames=None, *, use_frication=True,
                       seed=0, white_noise=None):
    """Float64 NumPy oracle. The two backends have different seeded RNGs.

    Supply identical white_noise for cross-backend comparisons. Channel 0 is
    aspiration and channel 1 is present only for enabled oral turbulence.
    """
    ctrl = np.asarray(glottal_ctrl, dtype=np.float64)
    area = None if area_frames is None else np.asarray(area_frames, dtype=np.float64)
    return _excite(ctrl, area, use_frication, seed, white_noise, np)


class DiffGlottis(torch.nn.Module if torch is not None else object):
    """Pure physics, no learned parameters. Controls are [B,F,5] at 100 Hz
    ordered as Hz, peak cm³/s, open quotient, skew and aspiration gain.
    Seeded noise is repeatable for a fixed input shape, device and dtype.
    """

    def __init__(self, use_frication: bool = True, seed: int = 0):
        if torch is None:
            raise ImportError("use diff_glottis_numpy without PyTorch")
        super().__init__()
        self.use_frication = use_frication
        self.seed = seed

    def forward(self, glottal_ctrl, area_frames=None, *, seed=None, white_noise=None):
        if glottal_ctrl.dtype not in (torch.float32, torch.float64):
            raise TypeError("glottal_ctrl must be float32 or float64")
        if area_frames is not None and (area_frames.dtype != glottal_ctrl.dtype
                                        or area_frames.device != glottal_ctrl.device):
            raise TypeError("area and controls must have matching dtype and device")
        return _excite(glottal_ctrl, area_frames, self.use_frication,
                       self.seed if seed is None else seed, white_noise, torch)
