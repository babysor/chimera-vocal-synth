"""A 100 Hz planner followed by fixed, differentiable physical transforms."""
from __future__ import annotations

import math

import numpy as np

if __package__:
    from .diff_glottis import _soft_clip
    from .diff_motor_brain import _MotorBlock, _Module, torch
else:
    from diff_glottis import _soft_clip
    from diff_motor_brain import _MotorBlock, _Module, torch

FS, HOP = 96000, 960
BANDS = ((600, 6000), (600, 8000), (3000, 14000))
SHAPE_BIAS = math.log(math.log(2.1 / .04) / math.log(8. / 2.1))


def bspline_basis():
    """Cox-de Boor recursion at 32 cell centers, clamped cubic, 10 bases."""
    x = (np.arange(32)[:, None] + .5) / 32
    t = np.r_[np.zeros(3), np.linspace(0, 1, 8), np.ones(3)]
    b = ((t[:-1] <= x) & (x < t[1:])).astype(np.float64)
    for degree in (1, 2, 3):
        width = t[degree:] - t[:-degree]
        w = np.divide(x - t[:-degree], width, where=width > 0,
                      out=np.zeros_like(b))
        b = w[:, :-1] * b[:, :-1] + (1. - w[:, 1:]) * b[:, 1:]
    return b


def init_bias():
    """Absolute logits. Zero residual from this bias gives 2.1 cm²."""
    return np.array([SHAPE_BIAS] * 10 + [.045, .045, .045, .04,
                     0., .5, 1.5, 0., 0., .04, .08, 0., .15], dtype=np.float64)


def shape_area_numpy(b):
    logits = np.asarray(b) @ bspline_basis().T
    return .04 * 200. ** np.exp(-np.logaddexp(0., -logits))


def smoothstep(x):
    s = x.clamp(0., 1.)
    return s.square() * (3. - 2. * s)


def _hold(x, lengths):
    """Extend only within a padded batch. Never interpolate to a padding value."""
    last = torch.minimum(torch.arange(x.size(1), device=x.device), lengths[:, None] - 1)
    return x.gather(1, last[..., None].expand_as(x))


class DiffMotorBrainV2(_Module):
    """Complete the entire learned calculation in one call, before sample zero."""

    def __init__(self, ch=192, n_blocks=6):
        super().__init__()
        nn = torch.nn
        self.in_proj = nn.Linear(46, ch)
        self.blocks = nn.ModuleList(_MotorBlock(ch, 2 ** (i % 5)) for i in range(n_blocks))
        self.norm = nn.LayerNorm(ch)
        self.motor = nn.Linear(ch, 23)
        self.register_buffer("feat_mean", torch.zeros(30))
        self.register_buffer("feat_std", torch.ones(30))
        self.register_buffer("basis", torch.from_numpy(bspline_basis()).float())
        kernel = torch.exp(-.5 * torch.arange(-3, 4).float().square())
        self.register_buffer("gaussian", (kernel / kernel.sum()).view(1, 1, 7))
        self.register_buffer("faces", torch.arange(16, 31).float())
        nn.init.normal_(self.motor.weight, std=1e-3)
        self.init_bias()

    def init_bias(self):
        with torch.no_grad():
            self.motor.bias.copy_(torch.as_tensor(init_bias()))

    def set_norm(self, mean, std):
        mean, std = (torch.as_tensor(v)[:30] for v in (mean, std))
        if (mean.shape != (30,) or std.shape != (30,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("invalid train plan statistics")
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-4))

    def forward(self, plan, z, frame_lengths=None):
        """[B,F,31] and [B,16] -> [B,F,23]. Column 30 is never consumed."""
        if plan.ndim != 3 or plan.size(-1) != 31 or z.shape != (plan.size(0), 16):
            raise ValueError("expected plan [B,F,31], z [B,16]")
        b, f = plan.shape[:2]
        valid = None
        if frame_lengths is not None:
            valid = (torch.arange(f, device=plan.device) < frame_lengths[:, None])[..., None]
        x = (plan[..., :30] - self.feat_mean) / self.feat_std
        x = self.in_proj(torch.cat((x, z[:, None].expand(-1, f, -1)), -1))
        for block in self.blocks:
            # Padded positions cannot carry information back through a dilation.
            x = block(x if valid is None else x.masked_fill(~valid, 0.))
        raw = self.motor(self.norm(x))
        if valid is not None:
            raw = _hold(raw, frame_lengths)
        slow = torch.cat((raw[..., :10], raw[..., 14:16]), -1)
        slow = slow.transpose(1, 2).reshape(b * 12, 1, f)
        fn = torch.nn.functional
        slow = fn.conv1d(fn.pad(slow, (3, 3), mode="replicate"), self.gaussian)
        slow = slow.view(b, 12, f).transpose(1, 2)
        out = torch.cat((slow[..., :10], raw[..., 10:14], slow[..., 10:], raw[..., 16:]), -1)
        return out if valid is None else _hold(out, frame_lengths)

    def physical_controls(self, u, body, samples, noise):
        """Fixed physics only. Return contiguous §2 inputs and loss-side knots."""
        b, f, channels = u.shape
        t = samples * 2
        if (channels != 23 or body.shape != (b, 16) or f != (t + HOP - 1) // HOP
                or noise.shape != (b, 3, t)):
            raise ValueError("inconsistent physical control dimensions")
        area = .04 * torch.pow(200., torch.sigmoid(u[..., :10] @ self.basis.T))
        gates = u.new_ones((b, f, 31))
        gates[..., [17, 26, 30]] = 1. - smoothstep(u[..., 10:13])
        k = body[:, 0:1] / 17.1
        av = 1.5 * k.square() * smoothstep(u[..., 13])
        pitch, pressure, voice, opening, skew, abd, asp, place, teeth = u[..., 14:].unbind(-1)
        fref, oq0, skew0, a0, leak, p0 = body[:, None, 10:].unbind(-1)
        f0 = _soft_clip(fref * torch.exp2((8. / 12.) * pitch.tanh()), 55., 420., 2.)
        psub = 980.665 * p0 * 2. * smoothstep(pressure)
        oq, skew = oq0 + .09 * opening.tanh(), skew0 + .05 * skew.tanh()
        s = smoothstep(teeth)

        def gaussian(center):
            return torch.softmax(-.5 * ((self.faces - center) / .8).square(), -1)

        anterior = torch.lerp(gaussian(16. + 14. * place.sigmoid()[..., None]),
                              gaussian(29.).expand(b, f, -1), s[..., None])
        jet = torch.nn.functional.pad(anterior, (16, 0))
        knots = torch.stack((f0, oq, skew, voice.sigmoid(), smoothstep(abd),
                             smoothstep(asp), s), -1)
        hz, oq_t, sk_t, nu, ab_t, asp_t, s_t = _interpolate(knots, t).unbind(-1)
        cycles = (hz.cumsum(1, dtype=torch.float64) - hz) / FS
        phase = (cycles - cycles.detach().floor()).to(hz.dtype)
        q = phase / oq_t
        ramp = torch.minimum(q / sk_t, (1. - q) / (1. - sk_t)).clamp(0., 1.)
        psi = torch.sin((math.pi / 2) * ramp).square()
        ag = (leak + .2 * ab_t + nu * a0 * psi) * (1. + .1 * asp_t * noise[:, 0].tanh())
        xi = torch.lerp(noise[:, 1], noise[:, 2], s_t).tanh()
        return dict(A=area.contiguous(), open_g=gates, Av=av.contiguous(), Psub=psub.contiguous(),
                    Ag=ag.contiguous(), body=body.contiguous(), jet=jet.contiguous(), xi=xi.contiguous(),
                    f0_hz=f0, v_logit=voice, oq=oq, skew=skew)


def _interpolate(knots, t):
    end = torch.cat((knots[:, 1:], knots[:, -1:]), 1)
    w = torch.arange(HOP, device=knots.device, dtype=knots.dtype) / HOP
    y = torch.lerp(knots[:, :, None], end[:, :, None], w[None, None, :, None])
    return y.flatten(1, 2)[:, :t]


def band_noise(ids, sample_counts, seed, device, dtype=None):
    """Independent GPU generators per (seed, utterance, channel), indexed by sample.

    FFT block sizes depend only on the native utterance length, so shuffling,
    validation batching and DDP reassignment do not change a noise realization.
    """
    dtype = dtype or torch.float32
    t = 2 * max(sample_counts)
    result = torch.zeros(len(ids), 3, t, device=device, dtype=dtype)
    groups = {}
    for i, size in enumerate(sample_counts):
        frames = (size * 2 + HOP - 1) // HOP
        n = HOP * (1 << (frames - 1).bit_length())
        groups.setdefault(n, []).append(i)
    gen = torch.Generator(device=device)
    for n, rows in groups.items():
        white = result.new_empty(len(rows), 3, n)
        for j, i in enumerate(rows):
            words = list(ids[i].encode("utf-8"))
            for c in range(3):
                key = np.random.SeedSequence([seed, c, *words]).generate_state(1, np.uint64)
                white[j, c].normal_(generator=gen.manual_seed(int(key[0])))
        gain = result.new_zeros(3, n // 2 + 1)
        for c, (lo, hi) in enumerate(BANDS):
            gain[c, lo * n // FS:hi * n // FS] = math.sqrt(FS / (2 * (hi - lo)))
        samples = torch.fft.irfft(torch.fft.rfft(white) * gain, n=n)
        result[rows, :, :min(t, n)] = samples[..., :t]
    return result


def smoothness_loss(controls, frame_lengths=None):
    """Equal utterance weights, ignoring every difference that touches padding."""
    area = controls["A"].log()
    source = torch.stack((12 * controls["f0_hz"].log2(), controls["oq"], controls["skew"]), -1)
    x = torch.cat((area, source), -1)
    if frame_lengths is None:
        frame_lengths = torch.full((x.size(0),), x.size(1), device=x.device)
    def energy(y, order):
        valid = torch.arange(y.size(1), device=y.device) < (frame_lengths[:, None] - order)
        return (y.square().mean(-1) * valid).sum(1) / valid.sum(1).clamp_min(1)

    loss = energy(area.diff(n=2, dim=2), 0)
    for order in (1, 2):
        if x.size(1) > order:
            loss = loss + energy(x.diff(n=order, dim=1), order)
    return loss.mean()


BANDS_V25 = ((600, 6000), (2000, 12000), (2000, 12000))


def _convex_residual(base, delta):
    """Exact base at delta=0, strictly inside [0, 1], zero logit(0/1) singularities."""
    return base + torch.where(delta >= 0.0, (1.0 - base) * delta, base * delta)


def _diff_zipper_ag_v25(f0_hz, voicing, oq, skew, sharp, abduction, t_len, hop, a0, leak):
    """Differentiable Birkholz-Titze zipper glottis matching v2.3 step0_parity_gate.

    Inputs are [B, F] at 100 Hz; a0 and leak are [B, 1] (or float).
    """
    knots = torch.stack((f0_hz, voicing, oq, skew, sharp, abduction), dim=-1)
    end = torch.cat((knots[:, 1:], knots[:, -1:]), dim=1)
    w = torch.arange(hop, device=knots.device, dtype=knots.dtype) / float(hop)
    seq = torch.lerp(knots[:, :, None], end[:, :, None], w[None, None, :, None]).flatten(1, 2)[:, :t_len]
    hz, v, oq_t, sk_t, sh_t, abd_t = seq.unbind(-1)

    hz = hz.clamp(45.0, 500.0)
    v = v.clamp(0.0, 1.0)
    oq_t = oq_t.clamp(0.24, 0.86)
    sk_t = sk_t.clamp(0.45, 0.80)
    sh_t = sh_t.clamp(0.24, 0.96)
    abd_t = abd_t.clamp(0.0, 1.0)

    cycles = (hz.cumsum(dim=1, dtype=torch.float64) - hz) / float(FS)
    ph = (cycles - cycles.detach().floor()).to(hz.dtype)

    tp = oq_t * sk_t
    tc = (oq_t * (1.0 - sk_t)).clamp_min(1e-4)
    a1, a2 = 0.42, 0.58
    slope_end = 0.5 * math.pi * sh_t * (1.0 + a2)

    open_val = 0.5 - 0.5 * torch.cos(math.pi * (ph / tp.clamp_min(1e-4)).clamp(0.0, 1.0))

    u = ((ph - tp) / tc).clamp(min=0.0, max=4.0)
    ua = u.clamp(max=1.0) * (a1 + a2 * u.clamp(max=1.0))
    cos_part = (1.0 - sh_t) * (0.5 + 0.5 * torch.cos(math.pi * ua)) + sh_t * torch.cos(0.5 * math.pi * ua)
    lin_part = (-slope_end * (u - 1.0)).clamp(min=-2.0)
    raw = torch.where(u <= 1.0, cos_part, lin_part)

    fil_phase = (0.00008 * hz).clamp(0.002, 0.06)
    eps = 0.35 * slope_end * (fil_phase / tc).clamp(0.01, 0.5)
    sm = 0.5 * (raw + torch.sqrt(raw * raw + eps * eps + 1e-12))

    u_end = ((1.0 - tp) / tc).clamp(min=1.0, max=4.0)
    raw_end = (-slope_end * (u_end - 1.0)).clamp(min=-2.0)
    fl_end = 0.5 * (raw_end + torch.sqrt(raw_end * raw_end + eps * eps + 1e-12))
    pulse = ((sm - fl_end).clamp_min(0.0)) / (1.0 - fl_end).clamp_min(0.25)

    psi = torch.where(ph < tp, open_val, pulse).clamp(0.0, 1.0)
    eff_abd = abd_t * (1.0 - v).clamp(0.0, 1.0)
    ag = leak * (0.3 + 0.7 * (1.0 - v)) + 0.28 * eff_abd + v * a0 * psi
    return ag.clamp(0.0, 0.40)


def band_noise_v25(ids, sample_counts, seed, device, dtype=None):
    """Band-limited noise matching v2.3 step0_parity_gate (ch0: 600-6k, ch1-2: 2k-12k)."""
    dtype = dtype or torch.float32
    t = 2 * max(sample_counts)
    result = torch.zeros(len(ids), 3, t, device=device, dtype=dtype)
    groups = {}
    for i, size in enumerate(sample_counts):
        frames = (size * 2 + HOP - 1) // HOP
        n = HOP * (1 << (frames - 1).bit_length())
        groups.setdefault(n, []).append(i)
    gen = torch.Generator(device=device)
    for n, rows in groups.items():
        white = result.new_empty(len(rows), 3, n)
        for j, i in enumerate(rows):
            words = list(ids[i].encode("utf-8"))
            for c in range(3):
                key = np.random.SeedSequence([seed, c, *words]).generate_state(1, np.uint64)
                white[j, c].normal_(generator=gen.manual_seed(int(key[0])))
        gain = result.new_zeros(3, n // 2 + 1)
        for c, (lo, hi) in enumerate(BANDS_V25):
            gain[c, lo * n // FS:hi * n // FS] = math.sqrt(FS / (2 * (hi - lo)))
        samples = torch.fft.irfft(torch.fft.rfft(white) * gain, n=n)
        result[rows, :, :min(t, n)] = samples[..., :t]
    return result


class DiffMotorBrainV25(_Module):
    """Step-0 anchored residual 100 Hz planner around pure-physics chimera_v8 trajectories."""

    def __init__(self, ch=192, n_blocks=6):
        super().__init__()
        nn = torch.nn
        self.in_proj = nn.Linear(88, ch)
        self.blocks = nn.ModuleList(_MotorBlock(ch, 2 ** (i % 5)) for i in range(n_blocks))
        self.norm = nn.LayerNorm(ch)
        # Dual zero-init residual heads so Step 0 is identically Δ=0.
        self.slow_head = nn.Linear(ch, 14)
        self.fast_head = nn.Linear(ch, 9)
        nn.init.zeros_(self.slow_head.weight)
        nn.init.zeros_(self.slow_head.bias)
        nn.init.zeros_(self.fast_head.weight)
        nn.init.zeros_(self.fast_head.bias)
        self.register_buffer("feat_mean", torch.zeros(30))
        self.register_buffer("feat_std", torch.ones(30))
        self.register_buffer("basis", torch.from_numpy(bspline_basis()).float())
        kernel = torch.exp(-.5 * torch.arange(-3, 4).float().square())
        self.register_buffer("gaussian", (kernel / kernel.sum()).view(1, 1, 7))
        self.register_buffer("faces", torch.arange(16, 31).float())

    def set_norm(self, mean, std):
        mean, std = (torch.as_tensor(v)[:30] for v in (mean, std))
        if (mean.shape != (30,) or std.shape != (30,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("invalid train plan statistics")
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-4))

    @staticmethod
    def _base_summary(base_phys):
        A_b = base_phys[..., :32].clamp_min(0.04)
        g_b = base_phys[..., [32 + 17, 32 + 26, 32 + 30]]
        av_b = base_phys[..., 63:64]
        ps_b = base_phys[..., 64:65] / 8000.0
        f0_b = torch.log2(base_phys[..., 65:66].clamp(55.0, 420.0) / 150.0)
        v_b = base_phys[..., 66:67]
        oq_b = (base_phys[..., 67:68] - 0.55) * 4.0
        sk_b = (base_phys[..., 68:69] - 0.65) * 5.0
        jc_b = (base_phys[..., 71:72] - 23.0) / 7.0
        return torch.cat((A_b.log(), g_b, av_b, ps_b, f0_b, v_b, oq_b, sk_b, jc_b), dim=-1)

    def forward(self, plan, base_phys, z, frame_lengths=None):
        """plan [B,F,31], base_phys [B,F,72], z [B,16] -> residual u [B,F,23]."""
        if plan.ndim != 3 or plan.size(-1) != 31 or base_phys.size(-1) != 72 or z.shape != (plan.size(0), 16):
            raise ValueError("expected plan [B,F,31], base_phys [B,F,72], z [B,16]")
        b, f = plan.shape[:2]
        valid = None
        if frame_lengths is not None:
            valid = (torch.arange(f, device=plan.device) < frame_lengths[:, None])[..., None]
        xp = (plan[..., :30] - self.feat_mean) / self.feat_std
        xb = self._base_summary(base_phys)
        x = self.in_proj(torch.cat((xp, xb, z[:, None].expand(-1, f, -1)), -1))
        for block in self.blocks:
            x = block(x if valid is None else x.masked_fill(~valid, 0.))
        h = self.norm(x)
        slow = self.slow_head(h)
        fast = self.fast_head(h)
        if valid is not None:
            slow = _hold(slow, frame_lengths)
            fast = _hold(fast, frame_lengths)
        fn = torch.nn.functional
        s_t = slow.transpose(1, 2).reshape(b * 14, 1, f)
        s_t = fn.conv1d(fn.pad(s_t, (3, 3), mode="replicate"), self.gaussian)
        slow = s_t.view(b, 14, f).transpose(1, 2)
        out = torch.cat((slow, fast), dim=-1)
        return out if valid is None else _hold(out, frame_lengths)

    def physical_controls(self, u, base_phys, body, samples, noise, frame_lengths=None, *, retarget_f0=True):
        """Apply bounded residuals around base_phys using exact v2.3 zipper glottis."""
        b, f, channels = u.shape
        t = samples * 2
        if (channels != 23 or base_phys.shape != (b, f, 72) or body.shape != (b, 16)
                or f != (t + HOP - 1) // HOP or noise.shape != (b, 3, t)):
            raise ValueError("inconsistent residual physical control dimensions")

        A_b = base_phys[..., :32].clamp_min(0.04)
        g_b = base_phys[..., 32:63].clamp(0.0, 1.0)
        Av_b = base_phys[..., 63].clamp_min(0.0)
        Ps_b = base_phys[..., 64].clamp_min(0.0)
        f0_b = base_phys[..., 65].clamp(55.0, 420.0)
        v_b = base_phys[..., 66].clamp(0.0, 1.0)
        oq_b = base_phys[..., 67].clamp(0.24, 0.86)
        sk_b = base_phys[..., 68].clamp(0.45, 0.80)
        abd_b = base_phys[..., 69].clamp(0.0, 1.0)
        sh_b = base_phys[..., 70].clamp(0.24, 0.96)
        jc_b = base_phys[..., 71].clamp(16.0, 30.0)

        area = (A_b * torch.exp(0.65 * torch.tanh(u[..., :10] @ self.basis.T))).clamp(0.04, 12.0)

        gates = g_b.clone()
        gates[..., [17, 26, 30]] = _convex_residual(g_b[..., [17, 26, 30]], 0.5 * torch.tanh(u[..., 14:17]))
        gates = gates.clamp(0.0, 1.0)

        d_av = torch.tanh(u[..., 17])
        av = (Av_b * torch.exp(0.6 * d_av) + 0.4 * torch.relu(d_av)).clamp(0.0, 2.5)
        psub = (Ps_b * torch.exp(0.5 * torch.tanh(u[..., 18]))).clamp(0.0, 22000.0)

        if retarget_f0:
            if frame_lengths is not None:
                valid_f = torch.arange(f, device=u.device)[None] < frame_lengths[:, None]
            else:
                valid_f = torch.ones((b, f), dtype=torch.bool, device=u.device)
            vmask = (v_b > 0.5) & valid_f
            vcnt = vmask.sum(dim=1, keepdim=True)
            f0_b_mean = (f0_b.masked_fill(~vmask, 0.0).sum(dim=1, keepdim=True)
                         / vcnt.clamp_min(1).float())
            f0_b_ref = torch.where(vcnt > 0, f0_b_mean, torch.full_like(f0_b_mean, 150.0))
            f0_scale = (body[:, 10:11] / f0_b_ref.clamp(55.0, 420.0)).clamp(0.65, 1.55)
        else:
            f0_scale = 1.0
        f0 = (f0_b * f0_scale * torch.exp2(0.5 * torch.tanh(u[..., 10]))).clamp(55.0, 420.0)

        oq = (oq_b + 0.15 * torch.tanh(u[..., 11])).clamp(0.24, 0.86)
        skew = (sk_b + 0.12 * torch.tanh(u[..., 12])).clamp(0.45, 0.80)
        sharp = (sh_b + 0.25 * torch.tanh(u[..., 13])).clamp(0.24, 0.96)
        voicing = _convex_residual(v_b, 0.7 * torch.tanh(u[..., 19])).clamp(0.0, 1.0)
        v_logit = torch.logit(voicing.clamp(1e-4, 1.0 - 1e-4))
        abd = _convex_residual(abd_b, 0.6 * torch.tanh(u[..., 20])).clamp(0.0, 1.0)

        jet_center = (jc_b + 3.0 * torch.tanh(u[..., 21])).clamp(16.0, 30.0)
        anterior = torch.softmax(-0.5 * ((self.faces - jet_center[..., None]) / 0.8).square(), -1)
        jet = torch.nn.functional.pad(anterior, (16, 0))

        # Symmetric aspiration modulation: exact 0 at u=0 with live gradient 0.08.
        asp = 0.08 * torch.tanh(u[..., 22])
        ag = _diff_zipper_ag_v25(
            f0, voicing, oq, skew, sharp, abd, t, HOP,
            a0=body[:, 13:14], leak=body[:, 14:15],
        )
        asp_t = _interpolate(asp[..., None], t).squeeze(-1)
        ag = (ag * (1.0 + asp_t * noise[:, 0].tanh())).clamp(0.0, 0.40)

        xi = noise[:, 1].tanh()
        return dict(A=area.contiguous(), open_g=gates.contiguous(), Av=av.contiguous(),
                    Psub=psub.contiguous(), Ag=ag.contiguous(), body=body.contiguous(),
                    jet=jet.contiguous(), xi=xi.contiguous(),
                    f0_hz=f0, v_logit=v_logit, oq=oq, skew=skew)
