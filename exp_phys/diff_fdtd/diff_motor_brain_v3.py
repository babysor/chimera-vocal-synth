"""Enrollment and 100 Hz residual controls for RouteA_v6_p4_P2v3."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .diff_motor_brain_v2 import (DiffMotorBrainV25, _convex_residual, _hold,
                                      _interpolate, smoothness_loss)
    from .step0_parity_gate_v3 import ZIPPER_A0, _diff_zipper_ag_v3 as _zipper
    from .waveguide_v3_cuda import (BODY_NAMES, FS, PROP_NAMES, body_from_route_a_config,
                                    propagation_from_route_a_config)
else:
    from diff_motor_brain_v2 import (DiffMotorBrainV25, _convex_residual, _hold,
                                     _interpolate, smoothness_loss)
    from step0_parity_gate_v3 import ZIPPER_A0, _diff_zipper_ag_v3 as _zipper
    from waveguide_v3_cuda import (BODY_NAMES, FS, PROP_NAMES, body_from_route_a_config,
                                   propagation_from_route_a_config)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "route_a_v6_p3.json"
HOP = FS // 100
TRACT_KEYS = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet", "xi")
BANDS_V3 = ((600, 6000), (500, 12000), (500, 12000))
ANATOMY = ("L_cm", "phi", "pharynx_R", "oral_R", "wall_mass_scale",
           "trachea_area_scale", "lip_baffle", "fossa_len", "fossa_area",
           "teeth_scale", "mucosa_R", "thermal_g")


class PhysicalSpeakerEncoderV3(nn.Module):
    """A zero residual preserves the entire F0-blended Route A profile."""

    def __init__(self, ref_mean, ref_std, cfg=None):
        super().__init__()
        if cfg is None:
            cfg = json.loads(CONFIG.read_text())
        for sex in ("male", "female"):
            body = body_from_route_a_config(cfg, sex)
            prop = propagation_from_route_a_config(cfg, sex)
            self.register_buffer("body_" + sex, torch.tensor(body, dtype=torch.float32))
            self.register_buffer("prop_" + sex, torch.tensor([prop[k] for k in PROP_NAMES],
                                                             dtype=torch.float32))
            self.register_buffer("a0_" + sex, torch.tensor(ZIPPER_A0[sex], dtype=torch.float32))
        mean, std = (torch.as_tensor(x, dtype=torch.float32) for x in (ref_mean, ref_std))
        if (mean.shape != (162,) or std.shape != (162,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("expected 162 finite train-only enrollment statistics")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(1e-4))
        self.net = nn.Sequential(nn.Linear(162, 128), nn.GELU(), nn.Linear(128, 20))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def encode_stats(self, stats):
        if stats.ndim != 3 or stats.shape[-1] != 162 or not stats.shape[1]:
            raise ValueError("expected enrollment stats [B,K,162], K > 0")
        f0_anchor = (2.0 ** stats[:, :, 160].mean(dim=1)).clamp(75., 280.)
        fem = torch.sigmoid((f0_anchor - 135.) / 18.)
        w = fem[:, None]
        body_anchor = (1 - w) * self.body_male + w * self.body_female
        prop_anchor = (1 - w) * self.prop_male + w * self.prop_female
        a0_anchor = (1 - fem) * self.a0_male + fem * self.a0_female

        codes = 2. * self.net((stats - self.mean) / self.std).tanh()
        z = codes.mean(1)
        d = z.tanh()
        # Use the blended profile length. Even the shortest oral/pharyngeal
        # segment has dx >= 14 * .44 / 16 = .385 cm > 35000 / 96000.
        body = list(body_anchor.unbind(1))
        body[0] = (body[0] * torch.exp(.08 * d[:, 0])).clamp(14., 20.)
        body[1] = (body[1] + .025 * d[:, 1]).clamp(.44, .56)
        scales = torch.exp(.25 * d[:, 2:12])
        for j, name in enumerate(ANATOMY[2:]):
            col = BODY_NAMES.index(name)
            body[col] = body[col] * scales[:, j]

        prop = list(prop_anchor.unbind(1))
        prop[1] = (prop[1] + .25 * d[:, 12]).clamp(-.6, .8)
        prop[4] = (prop[4] + 1.5 * d[:, 13]).clamp(-6., 3.)
        prop[5] = (prop[5] + 2. * d[:, 14]).clamp(-6., 6.)
        glot = torch.stack((f0_anchor * torch.exp2(.25 * d[:, 15]),
                            a0_anchor * torch.exp(.25 * d[:, 16]),
                            (.004 * torch.exp(z[:, 17])).clamp(.0005, .025)), 1)
        return torch.stack(body, 1), torch.stack(prop, 1), glot, z, codes

    def forward(self, stats):
        return self.encode_stats(stats)


def band_noise_v3(ids, sample_counts, seed, device, dtype=None):
    """48 kHz lengths in, [B,3,T96] out. Channel 1 reuses the gate's white draw."""
    sizes = [2 * int(n) for n in sample_counts]
    if not sizes or min(sizes) <= 0 or len(ids) != len(sizes):
        raise ValueError("expected one positive sample count per clip")
    result = torch.zeros(len(ids), 3, max(sizes), device=device, dtype=dtype or torch.float32)
    groups = {}
    for i, t in enumerate(sizes):
        groups.setdefault(1 << (t - 1).bit_length(), []).append(i)
    gen = torch.Generator(device=device)
    for n, rows in groups.items():
        white = result.new_zeros(len(rows), 3, n)
        for j, i in enumerate(rows):
            uid = ids[i].encode("utf-8")
            for c in range(3):
                words = [seed, *uid] if c == 1 else [seed, c, *uid]
                key = np.random.SeedSequence(words).generate_state(1, np.uint64)
                white[j, c, :sizes[i]].normal_(generator=gen.manual_seed(int(key[0])))
        freq = torch.fft.rfftfreq(n, d=1. / FS, device=device)
        mask = torch.stack([(freq >= lo) & (freq <= hi) for lo, hi in BANDS_V3])
        filtered = torch.fft.irfft(torch.fft.rfft(white) * mask, n=n)
        for j, i in enumerate(rows):
            y = filtered[j, :, :sizes[i]]
            result[i, :, :sizes[i]] = y / y.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return result


def _diff_zipper_ag_v3(f0_hz, voicing, oq, skew, sharp, abduction, t_len, hop, a0, leak):
    """Use the parity gate's 1.0 * eff_abd in cm² and its 0.50 cm² Ag ceiling."""
    return _zipper(f0_hz, voicing, oq, skew, sharp, abduction.clamp(0., .50),
                   t_len, hop, a0=a0, leak=leak)


class DiffMotorBrainV3(DiffMotorBrainV25):
    """Reuse the V25 B-spline basis, motor blocks, normalization and zero heads."""

    def __init__(self, ch=192, n_blocks=6):
        super().__init__(ch=ch, n_blocks=n_blocks)
        self.in_proj = nn.Linear(30 + 42 + 20, ch)

    def forward(self, plan, base_phys, z, frame_lengths=None):
        if (plan.ndim != 3 or plan.size(-1) != 31 or base_phys.shape != (*plan.shape[:2], 72)
                or z.shape != (plan.size(0), 20)):
            raise ValueError("expected plan [B,F,31], base_phys [B,F,72], z [B,20]")
        b, f = plan.shape[:2]
        valid = None
        if frame_lengths is not None:
            valid = (torch.arange(f, device=plan.device) < frame_lengths[:, None])[..., None]
        xp = (plan[..., :30] - self.feat_mean) / self.feat_std
        x = self.in_proj(torch.cat((xp, self._base_summary(base_phys),
                                    z[:, None].expand(-1, f, -1)), -1))
        for block in self.blocks:
            x = block(x if valid is None else x.masked_fill(~valid, 0.))
        h = self.norm(x)
        slow, fast = self.slow_head(h), self.fast_head(h)
        if valid is not None:
            slow = _hold(slow, frame_lengths)
        s = slow.transpose(1, 2).reshape(b * 14, 1, f)
        s = F.conv1d(F.pad(s, (3, 3), mode="replicate"), self.gaussian)
        out = torch.cat((s.view(b, 14, f).transpose(1, 2), fast), dim=-1)
        return out if valid is None else _hold(out, frame_lengths)

    def physical_controls(self, u, base_phys, body, prop, glot, samples, noise,
                          frame_lengths=None, *, retarget_f0=True):
        """Av already includes nasalCoupling. Abduction and Ag are both in cm²."""
        b, f, channels = u.shape
        t = samples * 2
        if (channels != 23 or base_phys.shape != (b, f, 72) or body.shape != (b, 32)
                or prop.shape != (b, 9) or glot.shape != (b, 3)
                or f != (t + HOP - 1) // HOP or noise.shape != (b, 3, t)):
            raise ValueError("inconsistent v3 physical control dimensions")
        if frame_lengths is not None:
            base_phys = _hold(base_phys, frame_lengths)
        A_b = base_phys[..., :32]
        g_b = base_phys[..., 32:63]
        Av_b, Ps_b, f0_b, v_b, oq_b, sk_b, abd_b, sh_b, jc_b = base_phys[..., 63:].unbind(-1)

        area = (A_b * torch.exp(.45 * torch.tanh(u[..., :10] @ self.basis.T))).clamp(.04, 12.)
        gates = g_b.clone()
        gates[..., [17, 26, 30]] = _convex_residual(
            g_b[..., [17, 26, 30]], .45 * torch.tanh(u[..., 14:17]))
        obstr_open = (A_b[..., 16:].min(dim=-1).values > .35).float() * v_b
        d_av = torch.tanh(u[..., 17])
        av = (Av_b * torch.exp(.5 * d_av) + .08 * obstr_open * torch.relu(d_av)).clamp(0., 2.5)
        psub = (Ps_b * torch.exp(.40 * torch.tanh(u[..., 18]))).clamp(0., 22000.)

        f0_scale = 1.
        if retarget_f0:
            voiced = v_b > .5
            if frame_lengths is not None:
                voiced = voiced & (torch.arange(f, device=u.device) < frame_lengths[:, None])
            count = voiced.sum(1, keepdim=True)
            mean = f0_b.masked_fill(~voiced, 0.).sum(1, keepdim=True) / count.clamp_min(1)
            ref = torch.where(count > 0, mean, 150.)
            f0_scale = (glot[:, 0:1] / ref.clamp(55., 420.)).clamp(.65, 1.55)
        f0 = (f0_b * f0_scale * torch.exp2(.45 * torch.tanh(u[..., 10]))).clamp(55., 420.)
        oq = (oq_b + .10 * torch.tanh(u[..., 11])).clamp(.24, .86)
        skew = (sk_b + .08 * torch.tanh(u[..., 12])).clamp(.45, .80)
        sharp = (sh_b + .15 * torch.tanh(u[..., 13])).clamp(.24, .96)
        voicing = _convex_residual(v_b, .45 * torch.tanh(u[..., 19])).clamp(0., 1.)
        v_logit = torch.logit(voicing.clamp(1e-4, 1. - 1e-4))
        abd = (abd_b * torch.exp(.45 * torch.tanh(u[..., 20]))).clamp(0., .50)
        jet_center = (jc_b + 2.5 * torch.tanh(u[..., 21])).clamp(16., 30.)
        anterior = torch.softmax(-.5 * ((self.faces - jet_center[..., None]) / .8).square(), -1)
        jet = F.pad(anterior, (16, 0))
        asp = .08 * torch.tanh(u[..., 22])
        ag = _diff_zipper_ag_v3(f0, voicing, oq, skew, sharp, abd, t, HOP,
                               a0=glot[:, 1:2], leak=glot[:, 2:3])
        asp_t = _interpolate(asp[..., None], t).squeeze(-1)
        ag = (ag * (1. + asp_t * noise[:, 0].tanh())).clamp(0., .50)
        xi = noise[:, 1].tanh()
        return dict(A=area.contiguous(), open_g=gates.contiguous(), Av=av.contiguous(),
                    Psub=psub.contiguous(), Ag=ag.contiguous(), body=body.contiguous(),
                    jet=jet.contiguous(), xi=xi.contiguous(), prop=prop.contiguous(),
                    f0_hz=f0, v_logit=v_logit, oq=oq, skew=skew)
