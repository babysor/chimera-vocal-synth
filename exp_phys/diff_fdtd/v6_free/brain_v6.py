"""Route A v6, on the immutable 200 Hz v5.2 sidecar and the two Plan B grids.

Stage 0 is an explicit v5.2 replay. Stage 1 unlocks bounded source and shared
profile controls. Stage 2 also unlocks native contact, volume, jet and release.
All three use the native glottal pole. Stages 1 and 2 learn the bounded
propagation profile alongside the glottal and body profiles.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exp_phys.runs.planb_cuda_work import waveguide_v4_cuda_planb_verified as w
from exp_phys.diff_fdtd import diff_motor_brain_v5 as v5

CLOSED, HZ, CFL = w.CLOSED, 200, .965
S0 = .9
PADS = (15, 16, 17, 34, 35)
# Positive, partition-of-unity cubic B-spline interpolation in Plan B.
# Leave extra FP32 rounding margin at the interpolated knots.
LENGTH_MIN = ((6.800519, 6.800519), (5.667099, 6.044906))
LENGTH_MARGIN = 1e-5
BRAIN_SCHEMA = "v6_free_200hz_v2"
SOURCE_EVENTS = ("oq", "skew", "closure_sharp", "abduction", "pressure", "permission")
ART_EVENTS = ("release", "jet", "new_jet", "local", "contact", "volume")
BASE_DIM = 29
SOURCE_END = BASE_DIM + len(SOURCE_EVENTS)
FULL_DIM = SOURCE_END + 3 + 3 * 36

# Each entry gives lower, upper and excursion. Multiplicative budgets are
# log radii, additive budgets are indicated by an explicit fourth field.
GLOT_BOUNDS = {
    "zipperWedgeMs": (.06, .55, .45), "returnFilletMs": (.02, .28, .45),
    "posteriorGap": (0., .10, .05, "add"),
    "glottalReturnAsym": (-.58, .40, .25, "add"),
    "closureRebound": (0., 1., .35, "add"), "openSkew": (.55, 1.85, .35),
    "mucosalLag": (-.06, .08, .04, "add"), "tension": (.15, .85, .20, "add"),
    "brightness": (0., .8, .25, "add"), "skew2": (.38, .92, .15, "add"),
    "sonorantShadeScale": (0., 1.8, .40, "add"),
    "onsetCouple": (0., 1.5, .40, "add"), "amplitude": (0., math.inf, .35),
    "adductionBias": (-.34, .24, .15, "add"),
}
BODY_BOUNDS = {
    "pharynx_R": (770., 5280., .50), "oral_R": (455., 3120., .50),
    "wall_mass_scale": (.40, 1.60, .40), "lip_baffle": (.2, 2.2, .45),
    "teeth_scale": (.72, 1.35, .25), "mucosa_hz": (450., 950., .30),
    "mucosa_R": (2520., 43200., .60), "oral_mucosa": (0., 1., .40, "add"),
    "thermal_g": (0., 9e-5, .50), "thermal_hz": (1100., 6500., .45),
    "visc_hi_scale": (0., math.inf, .50),
    # /s0 must also fit the physical profile box.
    "teethNoiseScale": (.35, 2. * S0, .50),
    "constrictionNoiseScale": (.35, 2. * S0, .50),
    "alvBoostScale": (.25, 1.5, .40), "jetVortex": (0., 1., .40, "add"),
    "voicedNoiseScale": (.25, 2.2, .50), "openAspiration": (0., 5., .60),
    "openAspLow": (0., 2.5, .60), "aspirationHz": (900., 4800., .45),
    "sheenScale": (0., 3., .60), "sheenBandScale": (.45, 1.65, .35),
    "v6AspDiss": (0., 1.5, .40, "add"),
}
PROP_BOUNDS = {
    "hp_hz": (30., 120., .55), "chest_tilt": (-.6, .8, .7, "add"),
    "chest_freq_hz": (110., 340., .45), "mid_hz": (450., 2000., .45),
    "mid_db": (-6., 3., 4.5, "add"), "directivity_db": (-5., 4., 3.5, "add"),
    "hf_air_hz": (6000., 20000., .45), "prop_wet": (0., .25, .15, "add"),
    "prop_velvet": (0., .50, .25, "add"),
}
NOISE_COLS = tuple(w.BODY_NAMES.index(n) for n in ("teethNoiseScale", "constrictionNoiseScale"))
BOUNDS = dict(glot=GLOT_BOUNDS, body=BODY_BOUNDS, prop=PROP_BOUNDS, cfl=CFL, length_min=LENGTH_MIN,
              margin=LENGTH_MARGIN, contact=(0., .5 * CLOSED), open_min=2 * CLOSED,
              jet_s0=S0, area=.60, volume=.05, length=.04, pressure=.30,
              oq=.08, skew=.065, sharp=.12, abduction=.50, av=.60, pitch_st=3.)


def native_cells(female):
    """Broadcastable [B,1,36] mask in wire coordinates."""
    i = torch.arange(36, device=female.device)
    return ~(female[:, None, None] & (((i >= 15) & (i < 18)) | (i >= 34)))


def smoothstep(x):
    x = x.clamp(0., 1.)
    return x.square() * (3. - 2. * x)


def project_lengths(ph, oral, female):
    return tuple(x.clamp_min(0.).maximum(
        torch.where(female[:, None], LENGTH_MIN[1][j], LENGTH_MIN[0][j]) + LENGTH_MARGIN)
        for j, x in enumerate((ph, oral)))


def max_nu(ph, oral, female):
    p = torch.where(female[:, None], 15., 18.) / ph
    o = torch.where(female[:, None], 16., 18.) / oral
    return (w.C * w.H) * torch.maximum(p, o).amax()


def jet_strength(base_level, g):
    """Physical jet level. Its effective relative derivative at zero is 1-s0."""
    return base_level * torch.sigmoid(math.log(S0 / (1. - S0)) + g.tanh())


def solver_body(body, jet_level):
    # BODY is constant per utterance. Inactive frames multiply both gains
    # by exactly zero. Leave an entirely inactive utterance untouched.
    active = jet_level.gt(0).any(1, keepdim=True)
    cols = list(body.unbind(1))
    for i in NOISE_COLS:
        cols[i] = torch.where(active[:, 0], cols[i] / S0, cols[i])
    return torch.stack(cols, 1)


class ProfileResiduals(nn.Module):
    """One row per sex, no enrollment deltas or unused ABI coordinates."""

    def __init__(self, abi, bounds, anchors):
        super().__init__()
        self.names = tuple(bounds)
        self.raw = nn.Parameter(torch.zeros(2, len(bounds)))
        for key, value in {
            "cols": [abi.index(k) for k in bounds],
            "lo": [v[0] for v in bounds.values()], "hi": [v[1] for v in bounds.values()],
            "radius": [v[2] for v in bounds.values()],
            "add": [len(v) == 4 for v in bounds.values()],
        }.items():
            dtype = anchors.dtype if key in ("lo", "hi", "radius") else None
            self.register_buffer(key, torch.tensor(value, dtype=dtype), persistent=False)
        values = anchors[:, self.cols]
        if not (torch.isfinite(values) & (values >= self.lo) & (values <= self.hi)).all():
            raise ValueError(f"out-of-bounds profile anchor in {self.names}")
        self.register_buffer("anchors", anchors, persistent=False)

    def profiles(self):
        a = self.anchors.index_select(1, self.cols)
        d = self.raw.tanh() * self.radius
        # Zero gain stays off for log excursions. Additive controls may cross zero.
        p = torch.where(self.add, a + d, a * d.exp()).clamp(self.lo, self.hi)
        return self.anchors.index_copy(1, self.cols, p)

    def drift(self):
        a = self.anchors.index_select(1, self.cols)
        p = self.profiles().index_select(1, self.cols)
        ratio = p.clamp_min(1e-12) / a.clamp_min(1e-12)
        return torch.where(self.add, p - a, ratio.log()) / self.radius


def _prop_anchors(cfg):
    rows = [w.propagation_from_route_a_config(cfg, sex) for sex in v5.SEXES]
    return torch.tensor([[row[k] for k in w.PROP_NAMES] for row in rows], dtype=torch.float64)


def _profile_anchors(cfg):
    if cfg.get("disable_cavity") is not True:
        raise ValueError("v6_free requires disable_cavity=true")
    bodies, folds = [], []
    for sex, grid in zip(v5.SEXES, (w.MALE, w.FEMALE)):
        body = w.body_from_route_a_config_v4(cfg, sex)
        if body[36] or body[37] or cfg["v2_" + sex].get("v6JetContinuous", 0):
            raise ValueError("v6_free requires the legacy single-site jet and PTK")
        fixed = w._unpack(w._fixed(body[None], grid), grid)
        dx = fixed["dx"][:, grid.po:]
        if not (np.isfinite(dx) & (dx > w.C * w.H / CFL)).all():
            raise ValueError(f"{sex} fixed-organ CFL violation")
        bodies.append(body)
        gp = w.glot_v6_from_route_a_config(cfg, sex)
        if gp["k"] != body[2]:
            raise ValueError("glottal scale disagrees with the native grid")
        folds.append([gp[k] for k in w.GLOT_V6_NAMES])
    return torch.tensor(np.stack(bodies), dtype=torch.float32), torch.tensor(folds)


def _sheen(base, old, new, female):
    """Ratios of effective gains, including span and P2 terms in both arms."""
    dyn = base["s_asp"] * torch.where(female[:, None], 1., .65)
    dyn = dyn + .08 * base["d_gap"].clamp(-.20, .20)
    gains = []
    for trace, key, mult in zip(base["sheen_ctrl"].unbind(-1),
                                 ("sheenScale", "openAspiration", "openAspLow"), (0., 16., 22.)):
        col = w.BODY_NAMES.index(key)
        before = old[:, col, None] + mult * dyn
        after = new[:, col, None] + mult * dyn
        live = (trace > 0) & (before > 0)
        ratio = after.clamp_min(0) / torch.where(live, before, 1.)
        # A closed effective branch cannot be reconstructed from a ratio.
        gains.append(torch.where(live, trace * ratio, trace))
    return torch.stack(gains, -1)


def _pre_sharp(gp, effort, female, effort_sharp):
    t = gp[:, w.GLOT_V6_NAMES.index("tension"), None]
    b = gp[:, w.GLOT_V6_NAMES.index("brightness"), None]
    shape = (.4 * t + 1.375 * F.relu(t - .60) + .8 * (b - .25)).clamp(0., 1.)
    delta = ((effort.abs() - 2.2) / 10.).clamp(0., 1.) - .5
    return (shape + torch.where(female[:, None], 0., .09)
            + effort_sharp * torch.where(female[:, None], delta, delta.relu())).clamp(0., 1.)


def _open_envelope(a, fallback):
    """Gather nearest truly open temporal neighbor. Fully sealed tracks use
    an explicit anatomical open target, trainable through the local head.
    """
    t = torch.arange(a.size(1), device=a.device)[None, :, None]
    ok = a >= 2 * CLOSED
    left = torch.where(ok, t, -1).cummax(1).values
    right = torch.where(ok, t, a.size(1)).flip(1).cummin(1).values.flip(1)
    idx = torch.where((left >= 0) & ((t - left <= right - t) | (right == a.size(1))),
                      left, right)
    return torch.where(idx < a.size(1), a.gather(1, idx.clamp_max(a.size(1) - 1)), fallback)


def native_contact(base, female, coarse, local, contact_delta, volume):
    """C1 temporal commands with a compact, flat-top spatial kernel.

    The center is exactly one for distance <= 0.5. At the next native cell
    weight is S(1/3), and at distance >= 1.25 it vanishes. Independent
    logits address either tube without crossing the connector or a pad.
    """
    native = native_cells(female)
    a, amin, vol = (base[k] for k in ("A", "A_min", "A_vol"))
    sealed_a = a < CLOSED
    sealed = torch.minimum(a, amin) < CLOSED
    adjacent = native[..., 1:] & native[..., :-1]
    adjacent = adjacent & (torch.arange(35, device=a.device) != 17)
    # Apply spatial smoothing ONLY to the learned residual contact_delta, never
    # bleeding base sealed cells onto adjacent open cells at step 0.
    d_left = F.pad(contact_delta[..., :-1] * adjacent, (1, 0))
    d_right = F.pad(contact_delta[..., 1:] * adjacent, (0, 1))
    delta_s = contact_delta + (7. / 27.) * 0.5 * (d_left + d_right)
    logits = torch.where(sealed, 8.0, -8.0) + delta_s
    logits_a = torch.where(sealed_a, 8.0, -8.0) + delta_s
    contact = torch.sigmoid(logits) * native
    contact_a = torch.sigmoid(logits_a) * native

    target = torch.where(female[:, None, None], .25 * .9**2, .25)
    anchor = _open_envelope(a, target)
    # Additive gain matches exact v5.2 (0.45 * coarse.tanh()) when local == 0,
    # while preserving full +-1.05 log-area freedom when unlocked.
    gain = (.45 * coarse.tanh() + .60 * local.tanh()).exp()
    aopen = (anchor * gain).clamp_min(2 * CLOSED)
    open_min = torch.where(amin >= 2 * CLOSED, amin, anchor)
    open_min = (open_min * gain).clamp_min(2 * CLOSED).minimum(aopen)
    contact_area = a.clamp(0., .5 * CLOSED)
    sealed_min = amin.clamp(0., .5 * CLOSED).minimum(contact_area)
    area = torch.lerp(aopen.log(), contact_area.clamp_min(5e-5).log(), contact_a).exp()
    minimum = area.minimum(torch.lerp(open_min.log(), sealed_min.clamp_min(5e-5).log(), contact).exp())
    # Wall volume follows tract motion, including the pocket behind a seal.
    coupled = vol * gain
    # A previously collapsed cell may have zero recorded volume. Reopening
    # it restores at least its open cross section, preserving larger pockets.
    coupled = torch.where(sealed_a, torch.lerp(coupled.maximum(aopen), coupled, contact_a), coupled)
    v = coupled * (.05 * volume.tanh()).exp()
    return dict(A=area.masked_fill(~native, 1.), A_min=minimum.masked_fill(~native, 1.),
                A_vol=v.masked_fill(~native, 1.), contact_i=contact,
                contact_logit=logits, open_area=aopen.masked_fill(~native, 1.))


def _jets(c, base, female, shift_v52, gain_v52, jet_new, new_logit, eligible):
    """Preserve trained v5.2 legacy jet sites at step 0, adjust their strength
    via zero-init jet_new, and activate brand-new sites ONLY via dedicated
    zero-init new_logit (biased at -6.5 -> 0.0015 at step 0).
    """
    a = c["A"].minimum(c["A_min"])
    active = base["Psub"] > 0
    ph = torch.where(female[:, None], 15, 18)
    oral = torch.where(female[:, None], 16, 18)
    legacy = c["body"][:, w.BODY_NAMES.index("mix"), None] <= 0
    pos_v52, level_v52, _ = v5._move_jet(base, female[:, None], legacy, shift_v52.tanh(), gain_v52.tanh())
    pos_int = pos_v52.round().long()
    legal = ((pos_int >= 0) & (pos_int < ph - 1)) | ((pos_int >= 18) & (pos_int < 17 + oral))
    def sample(x, idx):
        return x.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    face = a[..., 1:].minimum(a[..., :-1])
    opened = sample(face, pos_int.clamp(0, 34)) >= CLOSED
    orig_ok = active & legal & opened & (base["jet_level"] > 0)
    orig_level = jet_strength(level_v52, jet_new) * orig_ok
    cells = a.masked_fill(~native_cells(female), torch.inf)
    open_cells = cells.masked_fill(cells < CLOSED, torch.inf)
    gap, idx = open_cells.min(-1)
    k = c["body"][:, 2, None]
    live = active & (~orig_ok) & torch.isfinite(gap) & (gap < .9 * k.square())
    if eligible is not None:
        if eligible.shape != active.shape or eligible.dtype != torch.bool:
            raise ValueError("jet_eligible must be a bool [B,F] event mask")
        live = live & eligible
    in_ph = idx < 18
    local = torch.where(in_ph, idx, idx - 18)
    n = torch.where(in_ph, ph, oral)
    site = torch.where(in_ph, 0, 18) + local.minimum(n - 2)
    dx_o = c["or_len"] / oral
    dx = torch.where(in_ph, c["ph_len"] / ph, dx_o)
    center = torch.where(in_ph, 0., c["ph_len"]) + (local + .5) * dx
    behind = (c["ph_len"] + c["art"][..., 0] * dx_o - center) / k
    reach = (.9 * k / dx + .5).floor().long().clamp_min(1)
    cell = torch.where(in_ph, local, ph + local)
    def branch(j):
        return torch.where(j < ph, j.clamp_min(0).minimum(ph - 2), j.minimum(ph + oral - 2))
    attrs = torch.stack((gap, behind, branch(cell + reach), branch(cell - reach),
                         cells[..., 18:].amin(-1)), -1)
    art = c["art"]
    c["art"] = torch.cat((art[..., :8], torch.where(live[..., None], attrs, art[..., 8:])), -1)
    pos = torch.where(live, site.to(pos_v52.dtype), pos_v52)
    level = torch.where(live, (new_logit - 6.5).sigmoid(), orig_level)
    c["jet_orig_ok"] = orig_ok
    c["new_jet_logit"] = new_logit
    c["jet_pos"] = pos
    c["jet_level"] = level
    c["effective_jet_level"] = level / S0
    c["jet"] = torch.zeros_like(base["jet"]).scatter(
        -1, pos.round().long().clamp(0, 34)[..., None], level[..., None])


def _load_v52(module, state, prefix):
    """A migration is deliberately separate from a v6 optimizer resume."""
    if "planner" in state:
        if state.get("brain_schema") != v5.BRAIN_SCHEMA_V52:
            raise ValueError("expected a v5.2 checkpoint")
        if state.get("args", {}).get("encoder_z_bound", 0.) != 0.:
            raise ValueError("identity requires the fixed-body v5.2 contract")
        if "config" in state and state["config"] != module.cfg:
            raise ValueError("identity requires matching profile anchors")
        state = state["planner"]
    if not prefix and any(k.startswith("brain.") for k in state):
        state = {k[6:]: v for k, v in state.items() if k.startswith("brain.")}
    new = tuple(prefix + k for k in ("source_head.", "event_head.", "body_profile.",
                                     "glot_profile.", "prop_profile."))
    dest = module.state_dict()
    expected = {k for k in dest if not k.startswith(new)}
    if set(state) != expected:
        raise ValueError(f"v5.2 schema mismatch: {sorted(set(state) ^ expected)}")
    for k in expected:
        x = state[k]
        if x.shape != dest[k].shape or x.dtype != dest[k].dtype or not torch.isfinite(x).all():
            raise ValueError(f"invalid v5.2 tensor {k}")
    for k in ("basis", "gaussian"):
        if not torch.equal(state[prefix + k].to(dest[prefix + k]), dest[prefix + k]):
            raise ValueError(f"unexpected v5.2 {k}")
    module.load_state_dict({k: state[k] if k in expected else torch.zeros_like(v)
                            for k, v in dest.items()}, strict=True)
    module.set_stage(0)
    return module


class DiffMotorBrainV6(v5.DiffMotorBrainV5):
    """The 29 original rows retain their order. Row 26 becomes a new-site
    activation logit, and row 27 is an active-support strength command.
    """

    def __init__(self, d_model=256, n_layers=6, n_heads=4, kernel_size=7,
                 grad_checkpoint=True, spk_dim=v5.SPK_DIM, cfg=None, stage=2):
        cfg = cfg or json.loads(v5.CONFIG.read_text())
        super().__init__(d_model, n_layers, n_heads, kernel_size, grad_checkpoint,
                         spk_dim, cfg, v5.BRAIN_SCHEMA_V52)
        self.cfg = cfg
        self.brain_schema = BRAIN_SCHEMA
        if any(getattr(w, k) != getattr(v5.w, k) for k in
               ("FS", "C", "H", "CLOSED", "BODY_NAMES", "GLOT_V6_NAMES", "PROP_NAMES")):
            raise RuntimeError("v5.2 sidecar and verified Plan B ABI differ")
        self.source_head = nn.Linear(d_model, len(SOURCE_EVENTS))
        self.event_head = nn.Linear(d_model, FULL_DIM - SOURCE_END)
        for head in (self.source_head, self.event_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        body, glot = _profile_anchors(cfg)
        self.body_profile = ProfileResiduals(w.BODY_NAMES, BODY_BOUNDS, body)
        self.glot_profile = ProfileResiduals(w.GLOT_V6_NAMES, GLOT_BOUNDS, glot)
        self.prop_profile = ProfileResiduals(w.PROP_NAMES, PROP_BOUNDS, _prop_anchors(cfg))
        kernel = torch.exp(-.5 * (torch.arange(-1, 2) / .75).square())
        self.register_buffer("slow_kernel", (kernel / kernel.sum()).view(1, 1, 3), persistent=False)
        self.register_buffer("effort_sharp", torch.tensor([
            cfg["profile_" + s].get("effortSharp", .4) for s in v5.SEXES]), persistent=False)
        self.set_stage(stage)

    def load_from_v52_state_dict(self, state):
        return _load_v52(self, state, "")

    def set_stage(self, stage):
        if stage not in (0, 1, 2):
            raise ValueError("stage must be 0, 1 or 2")
        self.stage = stage
        self.out_dim = (BASE_DIM, SOURCE_END, FULL_DIM)[stage]
        self.requires_grad_(stage > 0)
        self.backbone.requires_grad_(stage == 2)
        self.event_head.requires_grad_(stage == 2)
        self.enabled_heads = (() if not stage else
                              ("source", "fold_profile", "body_profile", "prop_profile", *SOURCE_EVENTS))
        if stage == 2:
            self.enabled_heads += ("backbone", "tract", "new_jet_logit", *ART_EVENTS)

    def forward(self, plan, base_phys_v5, z, frame_lengths=None, plan_lengths=None):
        if not self.stage:
            return super().forward(plan, base_phys_v5, z, frame_lengths, plan_lengths)
        b, f = base_phys_v5.shape[:2]
        mask = None if frame_lengths is None else torch.arange(f, device=plan.device) < frame_lengths[:, None]
        x = v5.upsample_plan(plan[..., :30], f, frame_lengths, plan_lengths)
        x = torch.cat(((x - self.feat_mean) / self.feat_std, self._base_summary(base_phys_v5)), -1)
        h = self.backbone(x, mask=mask, cond=z)
        slow = self.slow_head(h)
        if mask is not None:
            slow = v5._hold(slow, frame_lengths)
        s = slow.transpose(1, 2).reshape(b * 21, 1, f)
        # Preserve v5.2's trained gaussian smoothing and live_mask on inherited
        # motor rows; keep source_head and event_head unsmoothed at 200 Hz.
        s = F.conv1d(F.pad(s, (6, 6), mode="replicate"), self.gaussian)
        motor = torch.cat((s.view(b, 21, f).transpose(1, 2), self.fast_head(h)), -1) * self.live_mask
        if self.stage == 1:
            # Frozen rows also use zero optimizer decay at this stage.
            motor = torch.cat((motor[..., :18].detach(), motor[..., 18:26],
                               motor[..., 26:].detach()), -1)
        parts = [motor, self.source_head(h)]
        if self.stage == 2:
            parts.append(self.event_head(h))
        u = torch.cat(parts, -1)
        return u if mask is None else v5._hold(u, frame_lengths)

    def physical_controls(self, u, base_phys_v5, body, prop, glot, samples, noise, frame_lengths=None,
                          *, f0_target=None, l_scale=None, retarget_f0=True, is_female=None,
                          base_f0_ref=None, enrolled_f0=None, detach_f0_waveform=True,
                          retarget_f0_clamp=(.72, 1.35), jet_eligible=None):
        if not detach_f0_waveform:
            raise ValueError("waveform F0 must stay detached")
        female = (body[:, 2] < .95) if is_female is None else is_female
        i = female.long()
        if not self.stage:
            xs, aux, c, ref = super().physical_controls(
                u, base_phys_v5, body, prop, glot, samples, noise, frame_lengths,
                f0_target=f0_target, l_scale=l_scale, retarget_f0=retarget_f0,
                is_female=female, base_f0_ref=base_f0_ref, enrolled_f0=enrolled_f0,
                detach_f0_waveform=True, retarget_f0_clamp=retarget_f0_clamp)
            ph, oral = project_lengths(c["ph_len"], c["or_len"], female)
            # Never mislabel an unsafe legacy anchor as an exact migration.
            torch._assert_async(((ph == c["ph_len"]) & (oral == c["or_len"])).all(),
                                "v5.2 identity conflicts with strict CFL margin")
            aux["glot_ctrl"]["voicing"] = torch.ones_like(c["voicing"])
            return xs, aux, c, ref

        n, f, dim = u.shape
        if (dim != self.out_dim or base_phys_v5.shape != (n, f, v5.BASE_PHYS_V5_DIM)
                or f != (samples + 239) // 240 or noise.shape != (n, 2 * samples, 5)):
            raise ValueError("inconsistent motor rows, 200 Hz sidecar or 96 kHz noise")
        if frame_lengths is not None:
            base_phys_v5, u = (v5._hold(t, frame_lengths) for t in (base_phys_v5, u))
        b = v5.unpack_controls_v5(base_phys_v5)
        b["jet_pos"], b["jet_level"] = v5._jet_site(b["jet"])
        b["is_female"] = female
        b["f0_hz"] = b.pop("f0")
        ref = dict(b)
        if retarget_f0 and f0_target is not None:
            lo, hi = v5.validate_retarget_f0_clamp(retarget_f0_clamp)
            if base_f0_ref is None:
                voiced = b["voicing"] > .5
                if frame_lengths is not None:
                    voiced &= torch.arange(f, device=u.device) < frame_lengths[:, None]
                count = voiced.sum(1)
                avg = (b["f0_hz"] * voiced).sum(1) / count.clamp_min(1)
                base_f0_ref = torch.where(count > 0, avg, 150.)
            raw = b["f0_hz"]
            def retarget(hz):
                return raw * (hz / base_f0_ref.clamp_min(1e-6)).clamp(lo, hi)[:, None]
            b["f0_hz"] = retarget(f0_target)
            ref["f0_hz"] = retarget(enrolled_f0) if enrolled_f0 is not None else b["f0_hz"]

        body0, gp0 = self.body_profile.anchors[i], self.glot_profile.anchors[i]
        body = self.body_profile.profiles()[i]
        gp = self.glot_profile.profiles()[i]
        c = dict(b, Ag=None, body=body, xi=noise, prop=self.prop_profile.profiles()[i], glot_params=gp)
        coarse = torch.bmm(u[..., :16], self.basis[i].transpose(1, 2))
        ph, oral = (b[k] * (.03 * u[..., j].tanh()).exp()
                    for j, k in enumerate(("ph_len", "or_len"), 16))
        c["ph_len"], c["or_len"] = project_lengths(ph, oral, female)

        oq, skew, sharp, abd, pressure, perm = u[..., BASE_DIM:SOURCE_END].unbind(-1)
        c["oq"] = b["oq"] + .06 * u[..., 18].tanh() + .12 * oq.tanh()
        c["skew"] = b["skew"] + .05 * u[..., 19].tanh() + .10 * skew.tanh()
        p = (.25 * u[..., 25].tanh() + .35 * pressure.tanh()).exp()
        for k in ("Psub", "effort_pressure", "dp"):
            c[k] = b[k] * p
        # Preserve the cached P2 correction in pre-shade coordinates.
        old = _pre_sharp(gp0, b["effort_pressure"], female, self.effort_sharp[i, None])
        new = _pre_sharp(gp, c["effort_pressure"], female, self.effort_sharp[i, None])
        dsharp = (new - old) + .10 * u[..., 20].tanh() + .15 * sharp.tanh()
        c["closure_sharp"] = b["closure_sharp"] + dsharp
        c["sharp"] = b["sharp"] + dsharp
        c["f0_hz"] = b["f0_hz"] * (.25 * u[..., 21].tanh()).exp2()
        # Decouple permission from trained v5.2 voicing residual so step 0 stays ~0.9985.
        voice = u[..., 22]
        c["permission_logit"] = 6.5 + perm
        c["permission"] = c["permission_logit"].sigmoid()
        c["voicing"] = v5._convex_residual(b["voicing"], .45 * voice.tanh())
        c["v_logit"] = torch.logit(c["voicing"], eps=1e-4)
        abduction = b["abduction"] * (.45 * u[..., 23].tanh() + .50 * abd.tanh()).exp()
        c["abduction"] = abduction.minimum(b["abduction"].clamp_min(.5))
        av = u[..., 24].tanh()
        opened = (b["A"][..., 18:].masked_fill(~native_cells(female)[..., 18:], torch.inf)
                  .amin(-1) > .35) * b["voicing"]
        c["Av"] = b["Av"] * (.50 * av).exp() + .03 * opened * F.relu(av)
        c["sheen_ctrl"] = _sheen(b, body0, body, female)
        burst = u[..., 28]
        if self.stage == 2:
            burst = burst + u[..., SOURCE_END]
        c["art"] = b["art"].clone()
        c["art"][..., 3] = c["voicing"]
        c["art"][..., 4] = c["abduction"]
        c["art"][..., 7] = v5._convex_residual(b["art"][..., 7], .35 * burst.tanh())
        if self.stage == 2:
            local, contact, volume = u[..., SOURCE_END + 3:].split(36, -1)
            c.update(native_contact(b, female, coarse, local, contact, volume))
            _jets(c, b, female, u[..., 26], u[..., 27], u[..., SOURCE_END + 1], u[..., SOURCE_END + 2], jet_eligible)
            adapted = solver_body(body, c["jet_level"])
        else:
            gain = (.45 * coarse.tanh()).exp()
            for key in ("A", "A_min", "A_vol"):
                a = b[key]
                c[key] = torch.where(a < CLOSED, a, (a * gain).clamp_min(CLOSED))
            c["jet"] = b["jet"].masked_fill((b["Psub"] == 0)[..., None], 0.)
            c["jet_level"] = c["jet"].sum(-1)
            adapted = body
        frame = {key: c[key] for key in v5.SOURCE}
        frame.update(f0_hz=c["f0_hz"].detach(), sharp=c["closure_sharp"],
                     voicing=c["permission"], sonorant=c["son"], vowel_gate=c["vowel"],
                     tail_creak=self.creak[i, None])
        aux = {k: c[k] for k in v5.AUX}
        aux.update(glot_ctrl=frame, glot_params=gp)
        xs = tuple(adapted if k == "body" else c[k] for k in v5.TRACT_KEYS)
        return xs, aux, c, ref


def propagate(q, prop, level):
    return w.radiate_and_propagate_48k(q, prop, causal_fir=True, dc_block=True,
                                       rust_gain=True, spoken_level=level, use_limiter=True)


class PlannerV6(nn.Module):
    """Fixed enrollment, one bounded physical profile per native grid."""

    def __init__(self, meta=None, cfg=None, *, stage=2, **brain_kwargs):
        super().__init__()
        meta = meta or {}
        self.cfg = cfg or json.loads(v5.CONFIG.read_text())
        self.encoder = v5.SpeakerAnatomyEncoderV5(meta.get("ref_mean"), meta.get("ref_std"),
                                                   self.cfg, z_bound=0.)
        self.encoder.set_encoder_frozen(True)
        self.encoder.requires_grad_(False)
        self.brain = DiffMotorBrainV6(cfg=self.cfg, stage=stage, **brain_kwargs)
        if meta:
            self.brain.set_norm(meta["feat_mean"], meta["feat_std"])
        if not (torch.equal(self.encoder.body, self.brain.body_profile.anchors)
                and torch.equal(self.encoder.glot, self.brain.glot_profile.anchors)
                and torch.equal(self.encoder.prop, self.brain.prop_profile.anchors)):
            raise ValueError("v5.2 and Plan B physical profiles disagree")

    @property
    def stage(self):
        return self.brain.stage

    def set_stage(self, stage):
        self.brain.set_stage(stage)

    def load_from_v52_state_dict(self, state):
        return _load_v52(self, state, "brain.")

    def forward(self, batch, tract=None):
        voice = self.encoder(batch["ref_mel"], batch["mel_mask"], batch["refs"],
                             is_female=batch["is_female"])
        u = self.brain(batch["plan"], batch["base_phys"], voice[6],
                       batch["frames"], batch["plan_lengths"])
        if tract is None:
            return u, *voice[:6]
        body, prop, glot, f0, scale, level = voice[:6]
        xs, aux, c, ref = self.brain.physical_controls(
            u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
            batch["frames"], f0_target=f0, l_scale=scale, retarget_f0="pcm" in batch,
            base_f0_ref=batch.get("base_f0_ref"), enrolled_f0=self.encoder.enrolled_f0,
            is_female=batch["is_female"], jet_eligible=batch.get("jet_eligible"))
        q = tract(*xs, **aux)
        y = propagate(q, c["prop"] if self.stage else prop.detach(), level)
        valid = torch.arange(y.size(1), device=y.device) < batch["lengths"][:, None]
        return y.masked_fill(~valid, 0.), c, ref, u


@torch.no_grad()
def verify_v52_identity(planner, legacy, batch, tract):
    """Compare migrated and reference controls, packed ABI, Q and PCM.
    Caller supplies a Plan B CUDA module or the FP64 reference adapter.
    """
    if planner.stage != 0 or legacy.brain.brain_schema != v5.BRAIN_SCHEMA_V52:
        raise ValueError("expected identity stage and v5.2 reference")
    if planner.training or legacy.training:
        raise ValueError("identity requires evaluation mode")
    def run(model):
        voice = model(batch)
        u, body, prop, glot, f0, scale, level = voice
        xs, aux, c, base = model.brain.physical_controls(
            u, batch["base_phys"], body, prop, glot, max(batch["sizes"]), batch["noise"],
            batch["frames"], f0_target=f0, l_scale=scale, retarget_f0="pcm" in batch,
            base_f0_ref=batch.get("base_f0_ref"), enrolled_f0=model.encoder.enrolled_f0,
            is_female=batch["is_female"], retarget_f0_clamp=(.72, 1.35), detach_f0_waveform=True)
        gc, gp = w._glot_inputs(xs[0], xs[4], aux["glot_ctrl"], aux["glot_params"])
        q = tract(*xs, **aux)
        return {**c, **{f"ref.{k}": v for k, v in base.items()},
                **dict(zip(v5.TRACT_KEYS, xs)), **{k: aux[k] for k in v5.AUX},
                **{f"output.{j}": t for j, t in enumerate(voice)},
                "packed_frame": gc, "packed_glottis": gp, "Q": q, "audio": propagate(q, prop.detach(), level)}
    ref, actual = run(legacy), run(planner)
    if ref.keys() != actual.keys():
        raise AssertionError("migration changed the v5.2 schema")
    for k, expected in ref.items():
        x = actual[k]
        if x is None and expected is None:
            continue
        if (x.dtype != expected.dtype or not torch.equal(expected, x)
                or not torch.isfinite(x).all()):
            raise AssertionError(f"v5.2 mismatch {k}, max_abs={(x.double()-expected.double()).abs().max()}")
    if not actual["Q"].any() or not actual["audio"].any():
        raise AssertionError("identity probe needs non-silent solver output")
    return 0.0

