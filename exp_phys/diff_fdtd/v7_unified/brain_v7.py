"""200 Hz Route A motor planning. The output boundary is the physical ABI."""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exp_phys.runs.planb_cuda_work import waveguide_v4_cuda_planb_verified as w
from exp_phys.diff_fdtd import diff_motor_brain_v5 as v5

from .kernel import resampling
from .kernel.torch_bridge import (BODY_NAMES, build_fixed_torch, trace_spec_torch,
                                  filter_white_torch, unified, wave)
from .text_features import TEXT_DIM

CLOSED, HZ, HOP, CFL = w.CLOSED, 200, 480, 1.
OQ_BIAS_SCALE, SHARP_BIAS_SCALE = .10, .15
BRAIN_SCHEMA = "v7_unified_200hz_v1"
DYNAMIC = ("sublingual_area", "s_asp", "d_gap", "s_oq", "s_asym", "sheen_ctrl")
SOURCE_EVENTS = ("oq", "skew", "closure_sharp", "abduction", "pressure", "permission")
ART_EVENTS = ("release", "jet", "new_jet", "local", "contact", "volume")
BASE_DIM = 29
SOURCE_END = BASE_DIM + len(SOURCE_EVENTS)
EVENT_END = SOURCE_END + 3 + 3 * 36

# Each entry gives lower, upper and excursion. Multiplicative budgets are
# log radii, additive budgets are indicated by an explicit fourth field.
GLOT_BOUNDS = {
    "zipperWedgeMs": (.06, .55, .45), "returnFilletMs": (.02, .28, 1.25),
    "posteriorGap": (0., .10, .05, "add"),
    "glottalReturnAsym": (-.58, .40, .25, "add"),
    "closureRebound": (0., 1., .35, "add"), "openSkew": (.55, 1.85, .35),
    "mucosalLag": (-.06, .08, .04, "add"), "tension": (.15, .85, .20, "add"),
    "brightness": (0., .8, .25, "add"), "skew2": (.38, .92, .15, "add"),
    "sonorantShadeScale": (0., 1.8, .40, "add"),
    "onsetCouple": (0., 1.5, .40, "add"), "amplitude": (0., math.inf, .35),
    "adductionBias": (-.34, .24, .15, "add"),
}
GLOT_BOUNDS.update({
    "subglottalCouple": (0., 1.5, .35, "add"), "dpCouple": (0., 1.5, .4, "add"),
    "oqDyn": (.40, 2.40, .35), "oqDelta": (-.18, .18, .08, "add"),
    "foldOpenPhaseBias": (-.18, .18, .08, "add"), "openPhase": (-.05, .25, .06, "add"),
    "highF0Smooth": (0., 1., .25, "add"), "femaleContactWiden": (0., 1.5, .50, "add"),
    "obstruentProtect": (0., 1., .25, "add"), "v6OqCap": (.65, .88, .07, "add"),
})
BODY_BOUNDS = {
    "pharynx_R": (770., 5280., .50), "oral_R": (455., 3120., .50),
    "wall_mass_scale": (.40, 1.60, .40), "lip_baffle": (.2, 2.2, .45),
    "teeth_scale": (.72, 1.35, .25), "mucosa_hz": (450., 950., .30),
    "mucosa_R": (2520., 43200., .60), "oral_mucosa": (0., 1., .40, "add"),
    "thermal_g": (0., 9e-5, .50), "thermal_hz": (1100., 6500., .45),
    "visc_hi_scale": (0., math.inf, .50),
    "teethNoiseScale": (.35, 1.8, .50),
    "constrictionNoiseScale": (.35, 1.8, .50),
    "alvBoostScale": (.25, 1.5, .40), "jetVortex": (0., 1., .40, "add"),
    "voicedNoiseScale": (.25, 2.2, .50), "openAspiration": (0., 5., .60),
    "openAspLow": (0., 2.5, .60), "aspirationHz": (900., 4800., .45),
    "sheenScale": (0., 3., .60), "sheenBandScale": (.45, 1.65, .35),
    "v6AspDiss": (0., 1.5, .40, "add"),
}
BODY_BOUNDS.update({
    "fossa_len": (.96, 3.2, .24), "fossa_area": (.36, 1.8, .32),
    "fossa_asym": (.72, 1.38, .18), "vallecula": (.005, .6, .50),
    "ventricle": (.005, .6, .50), "sublingual": (0., .35, .04, "add"),
    "buccal": (0., .35, .04, "add"), "maxillary": (.01, .4, .45),
    "sphenoid": (.005, .4, .45), "glottal_len": (.10, .50, .30),
    "glottal_slit": (.4, 2.4, .30), "wall_rad_hp_hz": (15., 250., .50),
    "mucosa_Q": (.3, 2., .40), "thermal_lo_g": (0., 1.2e-4, .50),
    "thermal_lo_hz": (180., 2400., .50), "visc_hi_hz": (900., 6000., .45),
    "sheenBase": (5., 120., .5), "sonorantShadeScale": (0., 1.8, .4, "add"),
    "mod0_b2_scale": (0., .8, .16, "add"), "mod0_b3_scale": (0., .8, .16, "add"),
})
PROP_BOUNDS = {
    "hp_hz": (30., 120., .55), "chest_tilt": (-.599, .799, .7, "add"),
    "chest_freq_hz": (111., 339., .45), "mid_hz": (451., 1999., .45),
    "mid_db": (-5.99, 2.99, 4.5, "add"), "directivity_db": (-5., 4., 3.5, "add"),
    "hf_air_hz": (6001., 20000., .45), "prop_wet": (0., .25, .15, "add"),
    "prop_velvet": (0., .50, .25, "add"),
}
GLOT_BOUNDS_FULL = dict(GLOT_BOUNDS, amplitude=(.02, 1., .35))
BODY_BOUNDS_FULL = dict(BODY_BOUNDS, visc_hi_scale=(0., 3., .25, "add"),
                        trachea_rad=(.005, .25, .50))
PROP_BOUNDS_FULL = dict(PROP_BOUNDS, hp_hz=(2., 200., .55),
                        directivity_db=(-5.99, 5.99, 3.5, "add"),
                        prop_wet=(0., .449, .15, "add"), prop_velvet=(0., .999, .25, "add"))
FULL_DIM = EVENT_END + len(DYNAMIC)
BOUNDS = dict(glot=GLOT_BOUNDS, body=BODY_BOUNDS, prop=PROP_BOUNDS, dyn6=DYNAMIC,
              hop=HOP, noise_hop=128, cfl=CFL, contact_bias=6.5, jet_bias=-3.5, noise_scale=1.732)
BOUNDS_FULL = dict(BOUNDS, glot=GLOT_BOUNDS_FULL, body=BODY_BOUNDS_FULL, prop=PROP_BOUNDS_FULL)
MESH = resampling.port_mesh((15, 16), True)


def smoothstep(x):
    x = x.clamp(0., 1.)
    return x.square() * (3. - 2. * x)


class ProfileResiduals(nn.Module):
    """Anchored physical coordinates shared by the sex and enrollment paths."""

    def __init__(self, abi, bounds, anchors, profile_mode: str = "legacy"):
        super().__init__()
        if profile_mode not in ("legacy", "full"):
            raise ValueError("expected legacy or full profile mode")
        self.profile_mode = profile_mode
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
        if profile_mode == "full":
            # A zero lower bound in log coordinates is -inf. A zero gain
            # anchor cannot move multiplicatively and stays at raw zero.
            linear = self.add | (values == 0)
            for key, bound in (("raw_lo", self.lo), ("raw_hi", self.hi)):
                ratio = bound.masked_fill(linear, 1.) / values.masked_fill(linear, 1.)
                delta = torch.where(self.add, bound - values, ratio.log())
                self.register_buffer(key, (delta / self.radius).to(self.raw), persistent=False)

    @torch.no_grad()
    def project_(self):
        if self.profile_mode == "full":
            self.raw.clamp_(self.raw_lo, self.raw_hi)

    def profiles(self):
        a = self.anchors.index_select(1, self.cols)
        if self.profile_mode == "full":
            d = self.raw * self.radius
            gain = d.masked_fill(self.add | (a == 0), 0.).exp()
        else:
            d = self.raw.tanh() * self.radius
            gain = d.exp()
        # Zero gain stays off for log excursions. Additive controls may cross zero.
        p = torch.where(self.add, a + d, a * gain).clamp(self.lo, self.hi)
        return self.anchors.index_copy(1, self.cols, p)

    def enrolled(self, i, raw):
        # The speaker head replaces the global residual, including in full mode.
        anchors = self.anchors[i]
        a = anchors.index_select(1, self.cols)
        d = raw.tanh() * self.radius
        p = torch.where(self.add, a + d, a * d.exp()).clamp(self.lo, self.hi)
        return anchors.index_copy(1, self.cols, p)

    def drift(self):
        a = self.anchors.index_select(1, self.cols)
        p = self.profiles().index_select(1, self.cols)
        # A disabled gain has no log drift, including at a zero lower bound.
        ratio = torch.where(a == 0, 1., p.clamp_min(1e-12) / a.clamp_min(1e-12))
        return torch.where(self.add, p - a, ratio.log()) / self.radius


def _prop_anchors(cfg):
    rows = [w.propagation_from_route_a_config(cfg, sex) for sex in v5.SEXES]
    return torch.tensor([[row[k] for k in w.PROP_NAMES] for row in rows], dtype=torch.float64)


def _profile_anchors(cfg):
    if cfg.get("disable_cavity") is not True:
        raise ValueError("v7_unified requires disable_cavity=true")
    bodies, folds = [], []
    for sex in v5.SEXES:
        body = w.body_from_route_a_config_v4(cfg, sex)
        if body[36] or body[37] or cfg["v2_" + sex].get("v6JetContinuous", 0):
            raise ValueError("v7_unified requires the legacy single-site jet and PTK")
        bodies.append(body)
        gp = w.glot_v6_from_route_a_config(cfg, sex)
        if gp["k"] != body[2]:
            raise ValueError("glottal scale disagrees with the native grid")
        folds.append([gp[k] for k in w.GLOT_V6_NAMES])
    return torch.tensor(np.stack(bodies), dtype=torch.get_default_dtype()), torch.tensor(folds)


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



def _oq_target(gp, effort, gate, female):
    # Plan B pre-cache law. Observed sidecar OQ includes the original
    # pressure, profile and P2 correction, so only apply the difference.
    p = dict(zip(w.GLOT_V6_NAMES, gp[..., None].unbind(1)))
    bias = p["foldOpenPhaseBias"]
    phase = (p["openPhase"]+bias).clamp(-.05,.25)
    offset = (p["oqDelta"]-.10-.02*female[:,None]).clamp(-.26,.26)
    base = (.78-.36*p["tension"]+phase+offset).clamp(.25,.95)
    delta = ((effort.abs()-2.2)/10).clamp(0,1)-.5
    cut = bias.relu()*p["obstruentProtect"]*(1-gate.clamp(0,1))
    return ((base-.07*delta).clamp(.25,.95)-cut).clamp(.25,.95)


def _sheen(base, c, old, new, residual):
    """Preserve measured onset/tail. Undo the pre-profile gains before
    reapplying the current shading, P2 gap and source aspiration span.
    """
    def gains(b, body):
        p = dict(zip(BODY_NAMES,body[...,None].unbind(1)))
        dyn = b["s_asp"]*torch.where(b["is_female"][:,None],1.,.65)
        dyn = dyn + .08*b["d_gap"].clamp(-.2,.2)
        shade = 1.-.30*p["sonorantShadeScale"]*b["son"]
        return torch.stack(((p["sheenBase"]*p["sheenScale"]).expand_as(dyn),
                            p["sheenBase"]*(p["openAspiration"]+16*dyn).relu(),
                            900*(p["openAspLow"]+22*dyn).relu()),-1)*shade[...,None]
    before, after = gains(base,old), gains(c,new)
    trace = base["sheen_ctrl"]
    scale = torch.where(before>0, after/before.clamp_min(1.e-12), 1.)
    return trace*scale*(.6*residual.tanh()).exp()[...,None]


def _contact(b, coarse, local, contact, volume, k, contact_bias=6.5):
    """Center log-area changes at each measured seal, including exact zeros."""
    a, m = b["A"], b["A_min"]
    adjacent = torch.arange(35,device=a.device)!=17
    left = F.pad(contact[...,:-1]*adjacent,(1,0))
    right = F.pad(contact[...,1:]*adjacent,(0,1))
    delta = contact+(7./54.)*(left+right)
    gain = .45*coarse.tanh()+.60*local.tanh()
    envelope = _open_envelope(a,.25*k[:,None,None].square()).clamp_min(2*CLOSED)
    def shape(x, sealed):
        center = torch.where(sealed,contact_bias,-contact_bias)
        logit = center+delta
        off = logit.sigmoid()-center.sigmoid()
        span = (envelope/(.25*CLOSED)).log()
        # Shift before taking logs so zero can reopen. expm1(0) is exactly zero.
        coupling = 1-logit.sigmoid()
        if contact_bias < 6.5:
            # No gain motion through a resting seal. Negative delta reopens it.
            coupling = torch.where(sealed, (-off / center.sigmoid()).clamp_min(0.), coupling)
        change = gain*coupling-span*off
        y = x + (x+.25*CLOSED)*change.expm1()
        return y.clamp_min(0.), logit
    area,_ = shape(a,a<CLOSED)
    minimum,logit = shape(m,a.minimum(m)<CLOSED)
    return dict(A=area, A_min=minimum, A_vol=b["A_vol"]*(gain+.05*volume.tanh()).exp(),
                contact_i=logit.sigmoid(), contact_logit=logit, open_area=envelope*gain.exp())


def _jets(c, b, shift, strength, extra, new, eligible):
    """Relocate a newly blocked measured jet to the tightest open physical face."""
    a = c["A"].minimum(c["A_min"])
    face = a[...,1:].minimum(a[...,:-1])
    pos = b["jet_pos"].round().long().clamp(0,34)
    def sample(x):
        return x.gather(-1,pos[...,None]).squeeze(-1)
    live = (b["jet_level"]>0) & (b["Psub"]>0)
    orig_ok = live & (sample(face)>=CLOSED)
    k = c["body"][:,2,None]
    legal = (face>=CLOSED) & (torch.arange(35,device=a.device)!=17)
    gap,idx = face.masked_fill(~legal,torch.inf).min(-1)
    candidate = (~orig_ok) & (gap<.9*k.square()) & (b["Psub"]>0)
    if eligible is not None:
        candidate = candidate | (eligible & ~orig_ok & torch.isfinite(gap) & (b["Psub"]>0))
    # A discrete site is replaced only on a geometry transition. An absent
    # measured site remains exactly off until a constriction appears.
    before = b["A"].minimum(b["A_min"])
    was_open = sample(before[...,1:].minimum(before[...,:-1]))>=CLOSED
    relocate = candidate & ((live & was_open) | ((~live) & (gap<before.amin(-1))))
    level = b["jet_level"]*(.45*strength.tanh()+.4*extra.tanh()).exp()
    level = torch.where(relocate, (new-3.5).sigmoid(), torch.where(orig_ok, level, torch.zeros_like(level)))
    site = torch.where(relocate,idx,pos)
    c.update(jet_orig_ok=orig_ok, new_jet_logit=new, jet_pos=site.to(a.dtype),
             jet_level=level, effective_jet_level=level, relocate=relocate,
             jet_gap=gap, jet_shift=shift.tanh(),
             jet=torch.zeros_like(b["jet"]).scatter(-1,site[...,None],level[...,None]))


class UnifiedTract(nn.Module):
    def __init__(self, tile=64, noise_scale=1.732):
        super().__init__()
        self.tile = tile
        self.noise_scale = float(noise_scale)

    def forward(self, ctrl, body, gp, female, spec, noise):
        b = dict(zip(BODY_NAMES, body.unbind(1)))
        fixed = build_fixed_torch(body, female=female)
        white = filter_white_torch(noise * self.noise_scale, spec[...,:3], b["sheenBandScale"], b["aspirationHz"])
        return unified(ctrl,fixed,gp,spec=spec,white=white,ticks=noise.size(1),hop=HOP,tile=self.tile)


def _pack(c, frame):
    values = {**wave.fold.law["_FRAME_DEFAULTS"], **frame}
    frames = torch.stack([torch.zeros_like(c["Psub"])+values[n] for n in w.GLOT_FRAME_NAMES],-1)
    scalar = torch.stack([c[k] for k in ("ph_len","or_len","Av","sublingual_area","Psub")],-1)
    return torch.cat((c["A"],c["A_vol"],c["A_min"],scalar,frames),-1)


class _ProjectedInput(nn.Identity):
    """Input projection has already been applied before summing modalities."""
    def __init__(self,dim):
        super().__init__()
        self.in_features = dim


class DiffMotorBrainV7(nn.Module):
    """All learned heads terminate before the fold/tract boundary."""
    def __init__(self, d_model=256, n_layers=6, n_heads=4, kernel_size=7,
                 grad_checkpoint=True, spk_dim=v5.SPK_DIM, cfg=None, stage=2,
                 profile_mode: str = "legacy", dyn6_mode: str = "legacy",
                 dropout: float = 0., text_dropout: float = 0.,
                 tract_len_radius: float = 0.03, contact_bias: float = 6.5,
                 enable_ref_encoder: bool = False, ref_static_mode: str = "none"):
        super().__init__()
        if not math.isfinite(tract_len_radius) or tract_len_radius < 0:
            raise ValueError("tract_len_radius must be finite and nonnegative")
        if not math.isfinite(contact_bias) or contact_bias <= 0:
            raise ValueError("contact_bias must be finite and positive")
        if ref_static_mode not in ("none", "bounded") or (ref_static_mode != "none" and not enable_ref_encoder):
            raise ValueError("ref_static_mode must be none, or bounded with enable_ref_encoder")
        self.tract_len_radius, self.contact_bias = tract_len_radius, float(contact_bias)
        self.enable_ref_encoder, self.ref_static_mode = enable_ref_encoder, ref_static_mode
        if dyn6_mode not in ("legacy", "wide"):
            raise ValueError("expected legacy or wide dyn6_mode")
        self.dyn6_mode = dyn6_mode
        self.profile_mode, self.text_dropout = profile_mode, text_dropout
        cfg = cfg or json.loads(v5.CONFIG.read_text())
        self.cfg, self.brain_schema = cfg, BRAIN_SCHEMA
        if BODY_NAMES!=w.BODY_NAMES or wave.fold.GLOT_FRAME_NAMES!=w.GLOT_FRAME_NAMES:
            raise RuntimeError("unified ABI disagrees with the verified Plan B worker")
        self.backbone = v5.ConformerMotorBackboneV4(
            in_dim=d_model, out_dim=None, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            kernel_size=kernel_size, spk_dim=spk_dim, grad_checkpoint=grad_checkpoint, dropout=dropout)
        # Project before invoking the existing Conformer so that both inputs
        # share its exact padding, conditioning and checkpoint path.
        self.backbone.in_proj = _ProjectedInput(d_model)
        self.motor_proj = nn.Linear(78,d_model)
        self.text_norm = nn.LayerNorm(TEXT_DIM, elementwise_affine=False)
        self.text_proj = nn.Linear(TEXT_DIM,d_model)
        self.slow_head = nn.Linear(d_model,21)
        self.fast_head = nn.Linear(d_model,8)
        self.event_head = nn.Linear(d_model,EVENT_END-SOURCE_END)
        self.source_head = nn.Linear(d_model,len(SOURCE_EVENTS))
        self.dyn6_head = nn.Linear(d_model,len(DYNAMIC))
        for head in (self.slow_head,self.fast_head,self.event_head,self.source_head,
                     self.dyn6_head,self.text_proj):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("feat_mean",torch.zeros(30))
        self.register_buffer("feat_std",torch.ones(30))
        self.register_buffer("basis",v5.bspline_basis_v4().to(self.feat_mean))
        self.register_buffer("faces",torch.tensor([17,27,32]),persistent=False)
        kernel = torch.exp(-.5*(torch.arange(-6,7)/2.).square())
        self.register_buffer("gaussian",(kernel/kernel.sum()).view(1,1,-1))
        # The only wire-format conversion. Each measured daughter and
        # original face has a physical owner from the bisection stencil.
        ph,oral = MESH.grid
        wire = np.r_[np.arange(ph),18+np.arange(oral)]
        mapped = MESH.faces.argmax(0)+1
        cells = wire[MESH.cells.argmax(1)]
        self.register_buffer("cell_map",torch.tensor(np.stack((np.arange(36),cells))),persistent=False)
        self.register_buffer("face_map",torch.tensor(np.stack((np.arange(1,36),
                             np.pad(mapped,(0,35-len(mapped)),mode='edge')))),persistent=False)
        jets = np.zeros(35,dtype=np.int64)
        jets[wire[:-1]] = mapped-1
        self.register_buffer("jet_map",torch.tensor(np.stack((np.arange(35),jets))),persistent=False)
        self.register_buffer("creak",torch.tensor([cfg["profile_"+s].get("tailCreak",.06)
                                                    for s in v5.SEXES]),persistent=False)
        self.register_buffer("effort_sharp",torch.tensor([cfg["profile_"+s].get("effortSharp",.4)
                                                         for s in v5.SEXES]),persistent=False)
        body, glot = _profile_anchors(cfg)
        bounds = BOUNDS_FULL if profile_mode == "full" else BOUNDS
        self.body_profile = ProfileResiduals(BODY_NAMES, bounds["body"], body, profile_mode)
        self.glot_profile = ProfileResiduals(w.GLOT_V6_NAMES, bounds["glot"], glot, profile_mode)
        self.prop_profile = ProfileResiduals(w.PROP_NAMES, bounds["prop"], _prop_anchors(cfg), profile_mode)
        if profile_mode == "full":
            self.oq_offset_bias = nn.Parameter(torch.zeros(2))
            self.sharp_offset_bias = nn.Parameter(torch.zeros(2))
        if enable_ref_encoder:
            from exp_phys.diff_fdtd.speaker_encoder_v4 import PhysicalSpeakerEncoderV4
            self.ref_encoder = PhysicalSpeakerEncoderV4(out_dim=spk_dim)
            # V4 normally emits zero residuals. Both our FiLM and static heads
            # already start at zero, so a zero code would deadlock both products.
            nn.init.xavier_uniform_(self.ref_encoder.head.weight)
            if ref_static_mode == "bounded":
                self.ref_widths = tuple(len(m.names) for m in self.static_profiles)
                self.ref_static_head = nn.Linear(spk_dim, sum(self.ref_widths))
                nn.init.zeros_(self.ref_static_head.weight)
                nn.init.zeros_(self.ref_static_head.bias)
        self.set_stage(stage)

    set_norm = v5.DiffMotorBrainV5.set_norm

    @property
    def static_profiles(self):
        return self.body_profile, self.glot_profile, self.prop_profile

    @torch.no_grad()
    def set_ref_norm(self, ref_mean, ref_std):
        if not self.enable_ref_encoder:
            raise ValueError("reference normalization requires enable_ref_encoder")
        mean, std = (torch.as_tensor(x, dtype=torch.float32) for x in (ref_mean, ref_std))
        if (mean.shape != (162,) or std.shape != (162,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std < 0).any()):
            raise ValueError("expected finite ref_mean and nonnegative ref_std of shape [162]")
        self.ref_encoder.ref_mean.copy_(mean)
        self.ref_encoder.ref_std.copy_(std.clamp_min(1e-4))

    def speaker_code(self, batch):
        bp = batch["base_phys"]
        if not self.enable_ref_encoder:
            return bp.new_zeros(len(bp), self.backbone.spk_dim)
        mel, mask = batch.get("ref_mel"), batch.get("ref_mel_mask")
        if (mel is None or mask is None or mel.ndim != 4 or mel.size(0) != len(bp)
                or mel.size(1) < 3 or mask.shape != mel.shape[:3] or mask.dtype != torch.bool
                or not mask.any(-1).all()):
            raise ValueError("expected at least 3 nonempty reference clips per row with valid ref_mel_mask")
        return self.ref_encoder(mel.float(), mask, batch.get("ref_stats"))["z_mean"]

    @property
    def static_biases(self):
        return (self.oq_offset_bias, self.sharp_offset_bias) if self.profile_mode == "full" else ()

    @torch.no_grad()
    def project_profiles(self):
        if self.profile_mode == "full":
            for profile in (self.body_profile, self.glot_profile, self.prop_profile):
                profile.project_()
            self.oq_offset_bias.clamp_(-.35 / OQ_BIAS_SCALE, .35 / OQ_BIAS_SCALE)
            self.sharp_offset_bias.clamp_(-.45 / SHARP_BIAS_SCALE, .45 / SHARP_BIAS_SCALE)

    def set_stage(self,stage):
        if stage not in (0,1,2):
            raise ValueError("expected stage 0, 1 or 2")
        self.stage, self.out_dim = stage, FULL_DIM
        self.requires_grad_(stage>0)
        for m in (self.motor_proj,self.backbone,self.event_head):
            m.requires_grad_(stage==2)
        self.enabled_heads = () if not stage else ("slow","fast","source","dyn6","text_proj",
                                                  "glot_profile","body_profile","prop_profile")
        if stage==2:
            self.enabled_heads += ("backbone","event")
        if self.enable_ref_encoder:
            self.enabled_heads += ("ref_encoder",)
        if self.ref_static_mode == "bounded":
            self.enabled_heads += ("ref_static_head",)
            for profile in self.static_profiles:
                profile.raw.requires_grad_(False)

    def _base(self,bp,female):
        b = v5.unpack_controls_v5(bp)
        i = female.long()
        cells = self.cell_map[i,None,:].expand_as(b["A"])
        for name in ("A","A_min","A_vol"):
            b[name] = b[name].gather(2,cells)
        pos,b["jet_level"] = v5._jet_site(b["jet"])
        b["jet_pos"] = self.jet_map[i].gather(1,pos.round().long().clamp(0,34)).to(bp.dtype)
        b["jet"] = torch.zeros_like(b["jet"]).scatter(
            2,b["jet_pos"].long()[...,None],b["jet_level"][...,None])
        b["is_female"],b["f0_hz"] = female,b.pop("f0")
        return b

    def forward(self,plan,base_phys_v5,z,frame_lengths=None,plan_lengths=None, *,
                is_female=None,text=None,source_anchor=None,shortcut_gain=1.):
        b,f = base_phys_v5.shape[:2]
        if is_female is None:
            raise ValueError("the v5 wire conversion requires the sidecar sex")
        if not self.stage:
            return base_phys_v5.new_zeros((b,f,FULL_DIM))
        mask = None if frame_lengths is None else torch.arange(f, device=plan.device)<frame_lengths[:,None]
        x = v5.upsample_plan(plan[...,:30],f,frame_lengths,plan_lengths)
        c = self._base(base_phys_v5,is_female)
        rest = torch.stack((c["Av"], c["Psub"]/8000, (c["f0_hz"].clamp_min(1e-6)/150).log2(),
                            c["voicing"],(c["oq"]-.55)*4,(c["skew"]-.65)*5,
                            (c["jet_pos"]-17)/17,c["jet_level"],c["art"][...,7]),-1)
        a = c["A"].minimum(c["A_min"])
        opened = (a[...,1:].minimum(a[...,:-1])>=CLOSED).to(a.dtype)
        x = self.motor_proj(torch.cat(((x-self.feat_mean)/self.feat_std,c["A"].clamp_min(1e-6).log(),
                                       opened.index_select(-1,self.faces),rest),-1))
        if text is None:
            semantic = torch.zeros_like(x)
        else:
            text = text.detach().to(x)
            if self.training and self.text_dropout > 0:
                drop = torch.rand((b, 1, 1), device=x.device) < self.text_dropout
                text = text.masked_fill(drop, 0.)
            semantic = self.text_proj(self.text_norm(text))
            semantic = semantic.masked_fill(~text.ne(0).any(-1,keepdim=True),0.)
        h = self.backbone(x+semantic,mask=mask,cond=z)
        slow = self.slow_head(h)
        if mask is not None:
            slow = v5._hold(slow,frame_lengths)
        s = slow.transpose(1,2).reshape(b*21,1,f)
        s = F.conv1d(F.pad(s,(6,6),mode="replicate"),self.gaussian)
        motor = torch.cat((s.view(b,21,f).transpose(1,2),self.fast_head(h)),-1)
        if self.stage==1:
            motor = torch.cat((motor[...,:18].detach(),motor[...,18:26],motor[...,26:].detach()),-1)
        # The main readouts start at zero. A short identity path into the
        # bounded source commands gives text_proj a real first-step gradient.
        shortcut = F.adaptive_avg_pool1d(semantic, len(SOURCE_EVENTS))
        source = self.source_head(h)
        if source_anchor is None:
            source = source + (shortcut if shortcut_gain == 1. else shortcut * shortcut_gain)
        elif shortcut_gain == 1.:
            source = source + shortcut - source_anchor  # Legacy order of operations.
        else:
            source = source + (shortcut - source_anchor) * shortcut_gain
        u = torch.cat((motor,source,self.event_head(h),self.dyn6_head(h)),-1)
        return u if mask is None else v5._hold(u,frame_lengths)


    def physical_controls(self, u, base_phys_v5, body, prop, glot, samples, noise, frame_lengths=None,
                          *, is_female=None, detach_f0_waveform=True, jet_eligible=None, z=None):
        if not detach_f0_waveform:
            raise ValueError("waveform F0 must stay detached")
        female = (body[:, 2] < .95) if is_female is None else is_female
        i = female.long()
        n, f, dim = u.shape
        if (dim != self.out_dim or base_phys_v5.shape != (n, f, v5.BASE_PHYS_V5_DIM)
                or f != (samples + 239) // 240 or noise.shape != (n, 2 * samples, 5)):
            raise ValueError("inconsistent motor rows, 200 Hz sidecar or 96 kHz noise")
        if frame_lengths is not None:
            base_phys_v5, u = (v5._hold(t, frame_lengths) for t in (base_phys_v5, u))
        b = self._base(base_phys_v5,female)
        ref = dict(b)
        body0, gp0 = self.body_profile.anchors[i], self.glot_profile.anchors[i]
        if self.ref_static_mode == "bounded":
            if z is None:
                raise ValueError("bounded speaker profiles require the enrollment code")
            # No static length coordinate. The motor owns both length excursions.
            deltas = self.ref_static_head(z).split(self.ref_widths, dim=-1)
            body, gp, prop = (m.enrolled(i, d) for m, d in zip(self.static_profiles, deltas))
        else:
            body = self.body_profile.profiles()[i]
            gp = self.glot_profile.profiles()[i]
            prop = self.prop_profile.profiles()[i]
        c = dict(b, Ag=None, body=body, xi=noise, prop=prop, glot_params=gp)
        coarse = u[..., :16] @ self.basis.T
        ph, oral = (b[k] * (self.tract_len_radius * u[..., j].tanh()).exp()
                    for j, k in enumerate(("ph_len", "or_len"), 16))
        c["ph_len"], c["or_len"] = ph, oral

        oq, skew, sharp, abd, pressure, perm = u[..., BASE_DIM:SOURCE_END].unbind(-1)
        c["oq"] = b["oq"] + .06 * u[..., 18].tanh() + .12 * oq.tanh()
        c["skew"] = b["skew"] + .05 * u[..., 19].tanh() + .10 * skew.tanh()
        p = (.25 * u[..., 25].tanh() + .35 * pressure.tanh()).exp()
        for k in ("Psub", "effort_pressure", "dp"):
            c[k] = b[k] * p
        oq0 = _oq_target(gp0, b["effort_pressure"], b["vowel"], female)
        oq_static = _oq_target(gp, b["effort_pressure"], b["vowel"], female) - oq0
        oq_shift = _oq_target(gp, c["effort_pressure"], b["vowel"], female) - oq0
        # Preserve the cached P2 correction in pre-shade coordinates.
        old = _pre_sharp(gp0, b["effort_pressure"], female, self.effort_sharp[i, None])
        sharp_static = _pre_sharp(gp, b["effort_pressure"], female, self.effort_sharp[i, None]) - old
        sharp_shift = _pre_sharp(gp, c["effort_pressure"], female, self.effort_sharp[i, None]) - old
        if self.profile_mode == "full":
            oq_bias = OQ_BIAS_SCALE * self.oq_offset_bias[i, None]
            sharp_bias = SHARP_BIAS_SCALE * self.sharp_offset_bias[i, None]
            oq_static = oq_static + oq_bias
            oq_shift = oq_shift + oq_bias
            sharp_static = sharp_static + sharp_bias
            sharp_shift = sharp_shift + sharp_bias
        c["static_oq_shift"], c["static_sharp_shift"] = oq_static, sharp_static
        c["oq"] = c["oq"] + oq_shift
        dsharp = sharp_shift + .10 * u[..., 20].tanh() + .15 * sharp.tanh()
        c["closure_sharp"] = b["closure_sharp"] + dsharp
        c["sharp"] = b["sharp"] + dsharp
        c["f0_hz"] = b["f0_hz"] * (.25 * u[..., 21].tanh()).exp2()
        # Permission is unity in the unmodified closed-loop replay.
        voice = u[..., 22]
        c["permission_logit"] = 6.5 + perm
        c["permission"] = (c["permission_logit"].sigmoid()/torch.sigmoid(torch.full_like(perm,6.5))).clamp_max(1.)
        c["voicing"] = v5._convex_residual(b["voicing"], .45 * voice.tanh())
        c["v_logit"] = torch.logit(c["voicing"], eps=1e-4)
        abduction = b["abduction"] * (.45 * u[..., 23].tanh() + .50 * abd.tanh()).exp()
        c["abduction"] = abduction.minimum(b["abduction"].clamp_min(.5))
        av = u[..., 24].tanh()
        opened = (b["A"][..., 18:]
                  .amin(-1) > .35) * b["voicing"]
        c["Av"] = b["Av"] * (.50 * av).exp() + .03 * opened * F.relu(av)

        sub,asp,gap,soq,asym,sheen = u[...,EVENT_END:].unbind(-1)
        # Static aperture supplies the baseline, dynamic CTRL.sub overrides
        # the FIX port at every tick. Preserve the measured tongue motion.
        j = BODY_NAMES.index("sublingual")
        k = body[:,2]
        offset = (body[:,j]-body0[:,j])*k.square()
        c["sublingual_area"] = ((b["sublingual_area"]+offset[:,None])*(.55*sub.tanh()).exp()
                                 + .015*k[:,None].square()*sub.tanh()).clamp_min(0.)
        if self.dyn6_mode == "wide":
            c["s_asp"] = (b["s_asp"] + .085 * asp.tanh()).clamp(0., .085)
            c["d_gap"] = (b["d_gap"] + .20 * gap.tanh()).clamp(-.20, .20)
            c["s_oq"] = (b["s_oq"] + .24 * soq.tanh()).clamp(-.24, .28)
            c["s_asym"] = (b["s_asym"] + .48 * asym.tanh()).clamp(-.48, .48)
        else:
            for name,delta,radius in (("s_asp",asp,.04),("d_gap",gap,.10),
                                       ("s_oq",soq,.10),("s_asym",asym,.15)):
                c[name] = b[name]+radius*delta.tanh()
            c["s_asp"] = c["s_asp"].clamp(0., .085)
        c["sheen_ctrl"] = _sheen(b,c,body0,body,sheen)
        burst = u[...,28]+u[...,SOURCE_END]
        c["art"] = b["art"].clone()
        c["art"][...,3] = c["voicing"]
        c["art"][...,4] = c["abduction"]
        c["art"][...,7] = v5._convex_residual(b["art"][...,7],.35*burst.tanh())
        local,contact,volume = u[...,SOURCE_END+3:EVENT_END].split(36,-1)
        cells = self.cell_map[i, None, :].expand_as(local)
        local,contact,volume = (t.gather(2, cells) for t in (local,contact,volume))
        c.update(_contact(b,coarse,local,contact,volume,k,self.contact_bias))
        _jets(c,b,u[...,26],u[...,27],u[...,SOURCE_END+1],u[...,SOURCE_END+2],jet_eligible)
        frame = {name:c[name] for name in v5.SOURCE}
        frame.update(f0_hz=c["f0_hz"].detach(),sharp=c["closure_sharp"],
                     voicing=c["permission"],sonorant=c["son"],vowel_gate=c["vowel"],
                     tail_creak=self.creak[i,None])
        ctrl = _pack(c,frame)
        spec = trace_spec_torch(c,self.face_map[i],2*samples)
        return (ctrl,body,gp,female,spec,noise), {}, c, ref


def propagate(q, prop, level):
    return w.radiate_and_propagate_48k(q,prop,causal_fir=True,dc_block=True,
                                       rust_gain=True,spoken_level=level,use_limiter=True)


def propagate_with_peak(q, prop, level, *, lengths=None):
    audio = w.radiate_and_propagate_48k(q, prop, causal_fir=True, dc_block=True,
                                       rust_gain=True, spoken_level=level, use_limiter=False)
    magnitude = audio.abs()
    if lengths is not None:
        magnitude.masked_fill_(torch.arange(audio.size(1), device=audio.device) >= lengths[:, None], 0.)
    return w._peak_limit(audio), magnitude.amax(dim=1)


_DEFAULT_TRACT = object()


class PlannerV7(nn.Module):
    """Optional pre-phonation enrollment. Pitch remains on the supplied sidecar."""
    def __init__(self,meta=None,cfg=None,*,stage=2,profile_mode: str = "legacy",
                 dyn6_mode: str = "legacy", shortcut_gain: float = 1.0,
                 tract_len_radius: float = 0.03, contact_bias: float = 6.5,
                 enable_ref_encoder: bool = False, ref_static_mode: str = "none", **brain_kwargs):
        super().__init__()
        self.cfg = cfg or json.loads(v5.CONFIG.read_text())
        self.shortcut_gain = shortcut_gain
        self.brain = DiffMotorBrainV7(cfg=self.cfg,stage=stage,profile_mode=profile_mode,
                                      dyn6_mode=dyn6_mode, tract_len_radius=tract_len_radius,
                                      contact_bias=contact_bias, enable_ref_encoder=enable_ref_encoder,
                                      ref_static_mode=ref_static_mode, **brain_kwargs)
        if meta:
            self.brain.set_norm(meta["feat_mean"],meta["feat_std"])
            if enable_ref_encoder and ("ref_mean" in meta or "ref_std" in meta):
                self.set_ref_norm(meta["ref_mean"], meta["ref_std"])
        self.register_buffer("level",torch.tensor([.62,.875*.60]),persistent=False)

    def set_ref_norm(self, ref_mean, ref_std):
        self.brain.set_ref_norm(ref_mean, ref_std)

    @property
    def stage(self):
        return self.brain.stage

    def set_stage(self,stage):
        self.brain.set_stage(stage)

    def forward(self,batch,tract=_DEFAULT_TRACT):
        """Omit tract for normal synthesis, or pass None for motor-only DDP training."""
        bp,female = batch["base_phys"],batch["is_female"]
        i = female.long()
        z = self.brain.speaker_code(batch)
        u = self.brain(batch["plan"],bp,z,batch["frames"],batch["plan_lengths"],
                       is_female=female,text=batch.get("text_features"),shortcut_gain=self.shortcut_gain)
        if tract is None:
            return None,None,None,u
        xs,_,c,ref = self.brain.physical_controls(u,bp,self.brain.body_profile.anchors[i],
                            None,None,max(batch["sizes"]),batch["noise"],batch["frames"],
                            is_female=female,jet_eligible=batch.get("jet_eligible"),z=z)
        q,ag,_,stats = (UnifiedTract() if tract is _DEFAULT_TRACT else tract)(*xs)
        c.update(q=q,ag=ag,stats=stats)
        if batch.get("report_peak", False):
            y, c["pre_peak"] = propagate_with_peak(q,c["prop"],self.level[i],lengths=batch["lengths"])
        else:
            y = propagate(q,c["prop"],self.level[i])
        valid = torch.arange(y.size(1),device=y.device)<batch["lengths"][:,None]
        return y.masked_fill(~valid,0.),c,ref,u

