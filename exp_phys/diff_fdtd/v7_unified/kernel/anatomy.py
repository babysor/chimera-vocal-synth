"""Route A continuous anatomy v1. CGS units. No topology or register selection."""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

EXP = Path(__file__).resolve().parents[3]
CONFIG = EXP / "configs/route_a_v6_p3.json"
RECEIPT = EXP / "runs/step0_parity_gate_v4_r73b.json"
PANEL = EXP / "panel.json"


@lru_cache(None)
def _config():
    cfg = json.loads(CONFIG.read_text())
    if cfg["name"] != "RouteA_v6_p3" or cfg["disable_cavity"] is not True:
        raise ValueError("expected frozen Route A without acoustic cavity")
    for sex in ("male", "female"):
        v = cfg["v2_" + sex]
        if v["glottisV6"] != 1 or v["v6Perturb"] != 0:
            raise ValueError("expected deterministic V6")
    return cfg


@dataclass(frozen=True)
class BodyMix:
    f: float = 0.
    h: float = 0.

    def __post_init__(self):
        if not (0 <= self.f <= 1 and 0 <= self.h <= 1):
            raise ValueError("BodyMix coordinates must be in [0, 1]")

    @property
    def weights(self):
        return (1-self.h)*(1-self.f), (1-self.h)*self.f, self.h

    @property
    def a(self):
        _, wf, wh = self.weights
        return wf + wh

    def blend(self, male, female, child):
        m, f, h = self.weights
        return m*male + f*female + h*child


# profile.rs bounds. Residuals in these fields are shifts in log odds.
BOUNDS = dict(pharynxScale=(.8, 1.25), oralScale=(.82, 1.22),
              nasalScale=(.75, 1.35), tracheaScale=(.75, 1.35),
              foldLengthScale=(.5, 1.65), glottalSlitScale=(.5, 1.8),
              foldOpenPhaseBias=(-.18, .18), nasalCoupling=(.35, 1.8),
              fossaScale=(.6, 1.6), fossaAreaScale=(.4, 2.), fossaAsym=(.72, 1.38),
              epilarynx=(0., 1.), lipBaffle=(.2, 2.2), pharynxWallR=(.35, 2.4),
              oralWallR=(.35, 2.4), wallMassScale=(.4, 1.6), thermalHz=(1100., 6500.),
              thermalLossScale=(0., 2.5), posteriorGap=(0., .1),
              aspirationHz=(900., 4800.), oqDelta=(-.18,.18))
LOG_DIMS = {"scale", "pharynx_proportion", "tongue_radius", "lip_width",
            "fold_length", "mod0B2Scale", "mod0B3Scale"}
GEOMETRIC = {"pharynxWallR", "oralWallR", "wallMassScale", "thermalHz",
             "thermalLossScale", "mucosaR", "mucosaHz", "viscHiHz", "viscHiScale",
             "thermalLoHz", "thermalLoScale", "chestFreqHz", "aspirationHz",
             "fossaAsym"}


def _shift(x, r, lo, hi):
    if not lo <= x <= hi:
        raise ValueError("base outside physiological interval")
    if r == 0 or x in (lo, hi):
        return x
    if r > 0:
        return lo + (hi-lo) * (x-lo) / ((x-lo) + (hi-x)*math.exp(-r))
    t = (x-lo)*math.exp(r)
    return lo + (hi-lo)*t / (t + hi-x)


def _bounded_phase(x):
    # The male bias saturates the Rust lower bound. Ease the two saturation
    # corners over ±.01, preserving the linear interior and both endpoints.
    if x < -.04:
        return -.05+max(0.,x+.06)**2/.04
    if x > .24:
        return .25-max(0.,.26-x)**2/.04
    return x


def register_lift(mix, f0_hz, gain):
    """C1 onset at 195 Hz and a smooth approach to the .45 cm lift cap."""
    if not (0 < f0_hz < math.inf and 0 <= gain < math.inf):
        raise ValueError("invalid register")
    def onset(x):
        return x if x>=.01 else max(0.,x)**2*(.02-x)/.0001
    x = onset(gain*math.log2(f0_hz/195.))
    return mix.a*(x if x<=.44 else .45-onset(.45-x))


@dataclass(frozen=True)
class Anatomy:
    mix: BodyMix = BodyMix()
    residuals: Mapping[str, float] = field(default_factory=dict)
    version = 1

    def __post_init__(self):
        r = dict(self.residuals)
        if r.keys() - (BOUNDS.keys() | LOG_DIMS):
            raise ValueError("unknown physical residual")
        if not all(math.isfinite(x) for x in r.values()):
            raise ValueError("nonfinite physical residual")
        object.__setattr__(self, "residuals", MappingProxyType(r))

    def _res(self, name, x):
        r = self.residuals.get(name, 0.)
        if name in BOUNDS:
            return _shift(x, r, *BOUNDS[name])
        return x*math.exp(r) if name in LOG_DIMS else x

    def dimensions(self):
        b = self.mix.blend
        return {key: self._res(key, value) for key, value in dict(
            scale=b(1., .9, .74), pharynx_proportion=b(1., .88, .8),
            tongue_radius=b(2.25, 2.2, 2.15), lip_width=b(4.6, 4.4, 4.),
            fold_length=b(1., .67, .35), open_phase=.13*self.mix.a).items()}

    def profile(self):
        cfg = _config()
        default = dict(alvBoostScale=1., femaleContactWiden=1., mod0B2Scale=0.,
                       mod0B3Scale=0., nasalScale=1., tracheaScale=1.,
                       glottalSlitScale=1., foldLengthScale=1.)
        def params(sex):
            return {**default, **cfg["profile_"+sex], **cfg["v2_"+sex]}
        m, f = params("male"), params("female")
        # No frozen child speaker. Use neutral length multipliers and the
        # female/child source family for the other profile coefficients.
        result = {}
        for key, x in m.items():
            y = f[key]
            z = 1. if key in ("pharynxScale", "oralScale") else y
            if key in GEOMETRIC and 1. not in self.mix.weights:
                v = math.exp(self.mix.blend(math.log(x), math.log(y), math.log(z)))
            else:
                v = self.mix.blend(x, y, z)
            result[key] = self._res(key, v)
        return result

    def build(self):
        """Resolve parameters independently of the r7.3b receipt used in tests."""
        p, d = self.profile(), self.dimensions()
        k, q, a = d["scale"], d["pharynx_proportion"], self.mix.a
        def interp(x, y):
            return (1-a)*x + a*y
        ph = .99*8.8*k*(.55+.45*q)*p["pharynxScale"]
        oral = 8.3*k*p["oralScale"]
        fold = p["foldLengthScale"]
        # 'body' stores unscaled duct, slit and fossa lengths. Multiply by k
        # exactly once in physical geometry, as in waveguide_v4_cuda._anatomy.
        body = dict(L_cm=ph+oral, phi=ph/(ph+oral), k=k,
                    pharynx_R=2200*p["pharynxWallR"], oral_R=1300*p["oralWallR"],
                    wall_mass_scale=p["wallMassScale"], trachea_area_scale=1.,
                    trachea_rad=p["tracheaRad"], glottal_len=interp(.30,.20)*fold,
                    glottal_slit=1.4*interp(1.,.8)*fold*p["glottalSlitScale"],
                    lip_baffle=p["lipBaffle"], wall_rad_hp_hz=p["wallRadHpHz"],
                    fossa_len=2*interp(1.,.8)*p["fossaScale"],
                    fossa_area=.9*p["fossaAreaScale"], fossa_asym=p["fossaAsym"],
                    teeth_scale=p["sibilantBandScale"], vallecula=.24*p["valleculaScale"],
                    ventricle=p["ventricleArea"], sublingual=p["sublingualArea"],
                    buccal=p["buccalArea"], maxillary=.12, sphenoid=.1*p["sphenoidScale"],
                    mucosa_hz=p["mucosaHz"], mucosa_Q=.9, mucosa_R=18000*p["mucosaR"],
                    oral_mucosa=p["oralMucosa"], thermal_g=3.6e-5*p["thermalLossScale"],
                    thermal_hz=p["thermalHz"], thermal_lo_g=3.6e-5*p["thermalLoScale"],
                    thermal_lo_hz=p["thermalLoHz"], visc_hi_scale=p["viscHiScale"],
                    visc_hi_hz=p["viscHiHz"], mix=0., stopMix=0., sheenBase=interp(20.,72.),
                    mod0_b2_scale=p["mod0B2Scale"], mod0_b3_scale=p["mod0B3Scale"])
        for key in ("teethNoiseScale constrictionNoiseScale alvBoostScale jetVortex "
                    "voicedNoiseScale openAspiration openAspLow aspirationHz sheenScale "
                    "sheenBandScale sonorantShadeScale v6AspDiss").split():
            body[key] = p[key]
        prop = dict(hp_hz=p["propHpHz"], chest_tilt=p["chestTilt"],
                    chest_freq_hz=p["chestFreqHz"], mid_hz=p["propMidHz"],
                    mid_db=p["propMidDb"], directivity_db=p["directivityDb"],
                    hf_air_hz=p["hfAirHz"], prop_wet=p["propWet"], prop_velvet=p["propVelvet"])
        keys = ("zipperWedgeMs returnFilletMs posteriorGap glottalReturnAsym closureRebound "
                "v6OqCap openSkew femaleContactWiden subglottalCouple mucosalLag tension "
                "brightness skew2 oqDyn oqDelta foldOpenPhaseBias obstruentProtect "
                "highF0Smooth sonorantShadeScale")
        glottis = {key: p[key] for key in keys.split()}
        glottis.update(dpCouple=.8, onsetCouple=.75, amplitude=.17*d["fold_length"]*k*fold,
                       k=k, openPhase=d["open_phase"], adductionBias=interp(.035,.015))
        d.update(ph_len=ph, or_len=oral, nasal_len=11.4*k*p["nasalScale"],
                 trachea_len=17*k*p["tracheaScale"], duct=k*body["glottal_len"],
                 slit=k*body["glottal_slit"], pressure_threshold=(3+.4*a)*980.665,
                 oq_offset=interp(-.10,-.12)+p["oqDelta"], contact=a,
                 presence=.09*(1-a), contact_widen=d["open_phase"]*p["femaleContactWiden"],
                 effective_open_phase=_bounded_phase(d["open_phase"]+p["foldOpenPhaseBias"]),
                 sheen_tail=interp(.45,.50), source_aspiration=interp(.65,1.),
                 gate_decay=interp(.07,.032), held_gate_decay=interp(.02,.032),
                 breath_out_depth=.09*a)
        return dict(body=body, glottis=glottis, propagation=prop, dimensions=d,
                    profile=p, spoken_level=interp(.62,.525), nasal_coupling=p["nasalCoupling"],
                    length_scale=[.99*p["pharynxScale"], p["oralScale"]],
                    effort_sharp=.40, tail_creak=.06, event_plan=False)


def resolve(f=0., h=0., **residuals):
    return Anatomy(BodyMix(f, h), residuals).build()

