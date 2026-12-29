"""Enrollment and residual motor planning for the 100 Hz V4 Route A tract."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import waveguide_v4_cuda as w
    from .conformer_backbone_v4 import ConformerMotorBackboneV4
    from .diff_motor_brain_v2 import _convex_residual, _hold, smoothness_loss
    from .speaker_encoder_v4 import PhysicalSpeakerEncoderV4
else:
    import waveguide_v4_cuda as w
    from conformer_backbone_v4 import ConformerMotorBackboneV4
    from diff_motor_brain_v2 import _convex_residual, _hold, smoothness_loss
    from speaker_encoder_v4 import PhysicalSpeakerEncoderV4

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "route_a_v6_p3.json"
FS, HOP = 96000, 960
BASE_PHYS_V4_DIM = 94
TARGET = "RouteA_v6_p4_P2v3"
TRACT_KEYS = ("A", "open_g", "Av", "Psub", "Ag", "body", "jet", "xi", "ph_len", "or_len", "art")
ANATOMY = ("L_cm", "phi", "pharynx_R", "oral_R", "wall_mass_scale", "trachea_area_scale",
           "lip_baffle", "fossa_len", "fossa_area", "teeth_scale", "mucosa_R", "thermal_g")
_MIN_LENGTH = 18 * w.C * w.H / .97
_MIN_LENGTH_PH_F = 15 * w.C * w.H / .97
_MIN_LENGTH_OR_F = 16 * w.C * w.H / .97
AREA_FLOOR = 1.e-3


def make_noise_v4(ids, sample_counts, seed, device, dtype=None):
    """48 kHz clip lengths in, independent bipolar [B,T96,5] draws with zero padding out."""
    sizes = [2 * int(n) for n in sample_counts]
    if not sizes or len(ids) != len(sizes) or min(sizes) <= 0:
        raise ValueError("expected one positive sample count per clip")
    noise = torch.zeros(len(ids), max(sizes), 5, device=device, dtype=dtype or torch.float32)
    gen = torch.Generator(device=device)
    for i, (uid, t) in enumerate(zip(ids, sizes)):
        key = np.random.SeedSequence([seed, *uid.encode()]).generate_state(1, np.uint64)
        # The CUDA random stream depends on the draw size. Use the native endpoint.
        row = noise[i:i + 1, :t]
        torch.rand(row.shape, generator=gen.manual_seed(int(key[0])), out=row)
        row.mul_(2).sub_(1)
    return noise


class SpeakerAnatomyEncoderV4(nn.Module):
    """Blend Route A profiles at the enrollment pitch, then apply bounded residuals."""

    def __init__(self, ref_mean, ref_std, cfg=None, *, l_cm_rel_bound=.03):
        super().__init__()
        self.encoder = PhysicalSpeakerEncoderV4(ref_mean, ref_std, out_dim=20, channels=96,
                                                l_cm_rel_bound=l_cm_rel_bound)
        if cfg is None:
            cfg = json.loads(CONFIG.read_text())
        for sex in ("male", "female"):
            body = w.body_from_route_a_config_v4(cfg, sex)
            prop = w.propagation_from_route_a_config(cfg, sex)
            glot = w.glot_v6_from_route_a_config(cfg, sex)
            self.register_buffer("body_" + sex, torch.tensor(body, dtype=torch.float32))
            # The parity gate designs the propagation filters from FP64 parameters.
            self.register_buffer("prop_" + sex, torch.tensor([prop[k] for k in w.PROP_NAMES],
                                                             dtype=torch.float64))
            self.register_buffer("glot_" + sex, torch.tensor([glot[k] for k in w.GLOT_V6_NAMES],
                                                             dtype=torch.float32))
            level = .62 if sex == "male" else .875 * .60
            self.register_buffer("spoken_level_" + sex, torch.tensor(level, dtype=torch.float32))

    def profile_anchors(self, sex):
        """Unbatched static body [47], propagation [9], folds [25] and scalar gain."""
        if sex not in ("male", "female"):
            raise ValueError("expected male or female")
        return tuple(getattr(self, key + "_" + sex) for key in ("body", "prop", "glot", "spoken_level"))

    def forward(self, mel, mel_mask, ref_stats, clip_mask=None, *, is_female=None):
        """Return (body, prop, glot, f0_target, l_scale, spoken_level, z, codes, l_cm_loss).

        When is_female [B] bool is supplied (verified sidecar sex), grid dispatch
        is strictly pinned: male k >= 0.955 (18+18), female k <= 0.945 (15+16).
        """
        result = self.encoder(mel, mel_mask, ref_stats, clip_mask)
        z, codes = result["z_mean"], result["z_per_clip"]
        valid = mel_mask.any(-1)
        if clip_mask is not None:
            valid = valid & clip_mask
        count = valid.sum(1)
        hz = ref_stats[..., 160].masked_fill(~valid, -torch.inf).exp2()
        f0_anchor = torch.where(count > 0, hz.sum(1) / count.clamp_min(1), 150.).clamp(75., 280.)
        if is_female is not None:
            fem = is_female.to(device=z.device, dtype=z.dtype).reshape(-1)
        else:
            fem = torch.sigmoid((f0_anchor - 135.) / 18.)
        mix = fem[:, None]
        body = list(((1. - mix) * self.body_male + mix * self.body_female).unbind(1))
        if is_female is not None:
            body[2] = torch.where(is_female.to(z.device), body[2].clamp_max(.945), body[2].clamp_min(.955))
        prop = list(((1. - mix) * self.prop_male + mix * self.prop_female).unbind(1))
        glot = dict(zip(w.GLOT_V6_NAMES,
                        ((1. - mix) * self.glot_male + mix * self.glot_female).unbind(1)))
        spoken_level = (1. - fem) * self.spoken_level_male + fem * self.spoken_level_female

        d = z.tanh()
        l_scale = 1. + self.encoder.bounded_l_cm_delta(z[:, 0])
        body[0] = body[0] * l_scale
        body[1] = (body[1] + .025 * d[:, 1]).clamp(.44, .56)
        scales = torch.exp(.25 * d[:, 2:12])
        for j, name in enumerate(ANATOMY[2:]):
            col = w.BODY_NAMES.index(name)
            body[col] = body[col] * scales[:, j]
        prop[1] = (prop[1] + .25 * d[:, 12]).clamp(-.6, .8)
        prop[4] = (prop[4] + 1.5 * d[:, 13]).clamp(-6., 3.)
        prop[5] = (prop[5] + 2. * d[:, 14]).clamp(-6., 6.)
        glot["amplitude"] = glot["amplitude"] * torch.exp(.25 * d[:, 15])
        glot["posteriorGap"] = (glot["posteriorGap"] + .015 * d[:, 16]).clamp(0., .10)
        glot["tension"] = (glot["tension"] + .08 * d[:, 17]).clamp(.05, .95)
        glot["brightness"] = (glot["brightness"] + .08 * d[:, 18]).clamp(0., .95)
        f0_target = f0_anchor * torch.exp2(.12 * d[:, 19])
        return (torch.stack(body, 1), torch.stack(prop, 1), torch.stack(list(glot.values()), 1),
                f0_target, l_scale, spoken_level, z, codes, result["l_cm_penalty"])


def bspline_basis_v4():
    """Clamped cubic Cox-de Boor basis with 16 coefficients at 36 cell centers."""
    x = (np.arange(36)[:, None] + .5) / 36
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 14), np.ones(3)]
    basis = ((knots[:-1] <= x) & (x < knots[1:])).astype(np.float64)
    for degree in (1, 2, 3):
        width = knots[degree:] - knots[:-degree]
        alpha = np.divide(x - knots[:-degree], width, where=width > 0, out=np.zeros_like(basis))
        basis = alpha[:, :-1] * basis[:, :-1] + (1. - alpha[:, 1:]) * basis[:, 1:]
    return torch.from_numpy(basis).float()


def bspline_basis_female_v4():
    """31 native centers (15 ph + 16 oral) embedded at [0:15, 18:34], zero at pads."""
    x = (np.arange(31)[:, None] + .5) / 31
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 14), np.ones(3)]
    basis = ((knots[:-1] <= x) & (x < knots[1:])).astype(np.float64)
    for degree in (1, 2, 3):
        width = knots[degree:] - knots[:-degree]
        alpha = np.divide(x - knots[:-degree], width, where=width > 0, out=np.zeros_like(basis))
        basis = alpha[:, :-1] * basis[:, :-1] + (1. - alpha[:, 1:]) * basis[:, 1:]
    padded = np.zeros((36, 16), dtype=np.float32)
    padded[:15] = basis[:15]
    padded[18:34] = basis[15:]
    return torch.from_numpy(padded)


def _jet_weights(pos, level, is_female=None):
    """Encode oral position as two adjacent face weights (max 14 F / 16 M)."""
    if is_female is not None:
        max_pos = torch.where(is_female[:, None], pos.new_tensor(14.), pos.new_tensor(16.))
        pos = torch.minimum(pos.clamp_min(0.), max_pos)
        lo = pos.floor().long().clamp_max(15)
        lo = torch.where(is_female[:, None], lo.clamp_max(13), lo)
    else:
        lo = pos.floor().long().clamp_max(15)
    right = level * (pos - lo)
    index = torch.stack((18 + lo, 19 + lo), -1)
    weights = torch.stack((level - right, right), -1)
    return level.new_zeros(*level.shape, 35).scatter(-1, index, weights)


class DiffMotorBrainV4(nn.Module):
    """Plan 21 smoothed and 11 fast residuals, all exactly zero at initialization."""

    def __init__(self, in_dim=78, d_model=256, n_layers=6, n_heads=4, kernel_size=7,
                 dropout=0., spk_dim=20, grad_checkpoint=False):
        super().__init__()
        self.backbone = ConformerMotorBackboneV4(
            in_dim=in_dim, out_dim=None, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            kernel_size=kernel_size, dropout=dropout, spk_dim=spk_dim, grad_checkpoint=grad_checkpoint)
        self.slow_head = nn.Linear(d_model, 21)
        self.fast_head = nn.Linear(d_model, 11)
        for head in (self.slow_head, self.fast_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("feat_mean", torch.zeros(30))
        self.register_buffer("feat_std", torch.ones(30))
        self.register_buffer("basis", bspline_basis_v4())
        self.register_buffer("basis_female", bspline_basis_female_v4())
        self.register_buffer("female_pad_mask", torch.tensor(
            [1 if i in (15, 16, 17, 34, 35) else 0 for i in range(36)], dtype=torch.bool),
            persistent=False)
        self.register_buffer("gate_idx", torch.tensor([17, 27, 32]), persistent=False)
        kernel = torch.exp(-.5 * torch.arange(-3, 4).float().square())
        self.register_buffer("gaussian", (kernel / kernel.sum()).view(1, 1, 7))

    def set_norm(self, mean, std):
        mean, std = (torch.as_tensor(v)[:30] for v in (mean, std))
        if (mean.shape != (30,) or std.shape != (30,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("invalid train plan statistics")
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-4))

    def _base_summary(self, bp):
        gates = bp[..., 36:71].index_select(-1, self.gate_idx)
        other = torch.stack((bp[..., 71], bp[..., 72] / 8000.,
                             (bp[..., 74].clamp_min(1e-6) / 150.).log2(), bp[..., 75],
                             (bp[..., 76] - .55) * 4., (bp[..., 77] - .65) * 5.,
                             (bp[..., 82] - 8.) / 8., bp[..., 83], bp[..., 91]), -1)
        return torch.cat((bp[..., :36].clamp_min(1e-6).log(), gates, other), -1)

    def forward(self, plan, base_phys, z, frame_lengths=None):
        if (plan.ndim != 3 or plan.size(-1) not in (30, 31)
                or base_phys.shape != (*plan.shape[:2], BASE_PHYS_V4_DIM)):
            raise ValueError("expected plan [B,F,30 or 31] and base_phys [B,F,94]")
        b, f = plan.shape[:2]
        mask = None
        if frame_lengths is not None:
            mask = torch.arange(f, device=plan.device) < frame_lengths[:, None]
        xp = (plan[..., :30] - self.feat_mean) / self.feat_std
        x = torch.cat((xp, self._base_summary(base_phys)), -1)
        h = self.backbone(x, mask=mask, cond=z)
        slow = self.slow_head(h)
        if mask is not None:
            slow = _hold(slow, frame_lengths)
        s = slow.transpose(1, 2).reshape(b * 21, 1, f)
        s = F.conv1d(F.pad(s, (3, 3), mode="replicate"), self.gaussian)
        out = torch.cat((s.view(b, 21, f).transpose(1, 2), self.fast_head(h)), -1)
        return out if mask is None else _hold(out, frame_lengths)

    def physical_controls(self, u, base_phys, body, prop, glot, samples, noise,
                          frame_lengths=None, *, f0_target=None, l_scale=None, retarget_f0=True,
                          is_female=None):
        """Map 100 Hz residuals and r7.2 sidecar knots to the 96 kHz solver.

        samples is the longest 48 kHz waveform length. The sidecar already includes
        nasal coupling and the profile's branch length scales. Abduction is in cm².
        """
        b, f, channels = u.shape
        t = samples * 2
        if (channels != 32 or base_phys.shape != (b, f, BASE_PHYS_V4_DIM)
                or body.shape != (b, w.BODY_DIM) or prop.shape != (b, len(w.PROP_NAMES))
                or glot.shape != (b, len(w.GLOT_V6_NAMES))
                or f != (t + HOP - 1) // HOP or noise.shape != (b, t, 5)):
            raise ValueError("inconsistent v4 physical control dimensions")
        if is_female is None:
            is_female = body[:, 2] < .95
        else:
            is_female = is_female.to(device=u.device, dtype=torch.bool).reshape(b)
        if frame_lengths is not None:
            base_phys = _hold(base_phys, frame_lengths)
        area_b, gates_b = base_phys[..., :36], base_phys[..., 36:71]
        (av_b, ps_b, dp_b, f0_b, v_b, oq_b, sk_b, abd_b, sh_b,
         ph_b, or_b, pos_b, level_b) = base_phys[..., 71:84].unbind(-1)
        art_b, vowel = base_phys[..., 84:93], base_phys[..., 93]

        delta_m = u[..., :16] @ self.basis.T
        delta_f = u[..., :16] @ self.basis_female.T
        delta_a = torch.where(is_female[:, None, None], delta_f, delta_m)
        delta_a_res = .45 * torch.tanh(delta_a)
        area = (area_b * torch.exp(delta_a_res)).clamp_min(AREA_FLOOR)
        pad_mask = is_female[:, None, None] & self.female_pad_mask[None, None, :]
        area = torch.where(pad_mask, area_b.new_ones(()), area)
        slow, source, d_gates, release = u[..., 16:].tanh().split((5, 5, 3, 3), -1)
        d_ph, d_or, d_oq, d_skew, d_sharp = slow.unbind(-1)
        d_f0, d_voice, d_abd, d_av, d_pressure = source.unbind(-1)
        d_pos, d_level, d_ptk = release.unbind(-1)
        scale = 1. if l_scale is None else l_scale
        if torch.is_tensor(scale):
            scale = scale.reshape(-1, 1)
        min_ph = torch.where(is_female[:, None], ph_b.new_tensor(_MIN_LENGTH_PH_F), ph_b.new_tensor(_MIN_LENGTH))
        min_or = torch.where(is_female[:, None], or_b.new_tensor(_MIN_LENGTH_OR_F), or_b.new_tensor(_MIN_LENGTH))
        ph_len = torch.maximum(ph_b * scale * torch.exp(.03 * d_ph), min_ph)
        or_len = torch.maximum(or_b * scale * torch.exp(.03 * d_or), min_or)
        oq = oq_b + .06 * d_oq
        skew = sk_b + .05 * d_skew
        sharp = sh_b + .10 * d_sharp

        if retarget_f0 and f0_target is not None:
            voiced = v_b > .5
            if frame_lengths is not None:
                voiced = voiced & (torch.arange(f, device=u.device) < frame_lengths[:, None])
            count = voiced.sum(1)
            mean = f0_b.masked_fill(~voiced, 0.).sum(1) / count.clamp_min(1)
            ref = torch.where(count > 0, mean, 150.)
            f0_b = f0_b * (f0_target.reshape(b) / ref.clamp_min(1e-6)).clamp(.65, 1.55)[:, None]
        f0 = f0_b * torch.exp2(.25 * d_f0)
        voicing = _convex_residual(v_b, .45 * d_voice)
        abd = (abd_b * torch.exp(.45 * d_abd)).clamp(0., .50)
        obstr_open = (area_b[..., 18:].amin(-1) > .35) * v_b
        av = av_b * torch.exp(.5 * d_av) + .03 * obstr_open * F.relu(d_av)
        pressure_scale = torch.exp(.25 * d_pressure)
        psub, dp = ps_b * pressure_scale, dp_b * pressure_scale
        selected = _convex_residual(gates_b.index_select(-1, self.gate_idx), .45 * d_gates)
        gates = gates_b.index_copy(-1, self.gate_idx, selected)
        pos_cap = torch.where(is_female[:, None], pos_b.new_tensor(14.), pos_b.new_tensor(16.))
        pos = torch.minimum((pos_b + 2.5 * d_pos).clamp_min(0.), pos_cap)
        level = _convex_residual(level_b, .45 * d_level)
        jet = _jet_weights(pos, level, is_female=is_female)
        ptk = _convex_residual(art_b[..., 7], .35 * d_ptk)
        art = torch.cat((art_b[..., :3], voicing[..., None], abd[..., None],
                         art_b[..., 5:7], ptk[..., None], art_b[..., 8:9]), -1)
        ag = w.diff_glottis_v6(f0, voicing, oq, skew, sharp, abd, psub, t, HOP, glot,
                                dp=dp, sonorant=art[..., 5], vowel_gate=vowel, traced=True)
        return dict(A=area, open_g=gates, Av=av, Psub=psub, Ag=ag.contiguous(), body=body,
                    jet=jet, xi=noise, ph_len=ph_len, or_len=or_len, art=art, prop=prop,
                    f0_hz=f0, v_logit=torch.logit(voicing, eps=1e-4), oq=oq, skew=skew,
                    sharp=sharp, voicing=voicing, abduction=abd, dp=dp, jet_pos=pos, jet_level=level,
                    delta_a=delta_a_res, is_female=is_female)


def smoothness_loss_v4(controls, frame_lengths=None):
    """Native-grid pre-clamp log-area residual smoothness plus source and branch-length ratio."""
    r = controls["delta_a"]
    is_f = controls["is_female"].to(device=r.device, dtype=torch.bool).reshape(r.size(0))
    source = torch.stack((12 * controls["f0_hz"].log2(), controls["oq"], controls["skew"]), -1)
    ratio = (controls["ph_len"] / controls["or_len"]).log()
    b, f, _ = r.shape
    if frame_lengths is None:
        frame_lengths = torch.full((b,), f, device=r.device)
    t_idx = torch.arange(f, device=r.device)[None]

    def per_utt_mean(y, order):
        valid = t_idx[:, :y.size(1)] < (frame_lengths[:, None] - order)
        return (y.square().mean(-1) * valid).sum(1) / valid.sum(1).clamp_min(1)

    rm = r[..., :36]
    rf = torch.cat((r[..., :15], r[..., 18:34]), dim=-1)
    sa_m = per_utt_mean(rm.diff(n=2, dim=2), 0)
    sa_f = per_utt_mean(rf.diff(n=2, dim=2), 0)
    smooth_area = torch.where(is_f, sa_f, sa_m)

    smooth_time = r.new_zeros((b,))
    for order in (1, 2):
        if f > order:
            tr_m = per_utt_mean(rm.diff(n=order, dim=1), order)
            tr_f = per_utt_mean(rf.diff(n=order, dim=1), order)
            tr = torch.where(is_f, tr_f, tr_m)
            ts = per_utt_mean(source.diff(n=order, dim=1), order)
            smooth_time = smooth_time + (36.0 / 39.0) * tr + (3.0 / 39.0) * ts

    if f > 1:
        len_valid = t_idx[:, :f - 1] < (frame_lengths[:, None] - 1)
        length_loss = (ratio.diff(dim=1).square().masked_fill(~len_valid, 0.).sum(1)
                       / len_valid.sum(1).clamp_min(1))
    else:
        length_loss = r.new_zeros((b,))
    return (smooth_area + smooth_time + .1 * length_loss).mean()
