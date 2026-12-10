"""Continuous physical speaker parameterization mapping R^D <-> CHIMERA VoiceProfile.

Every dimension maps smoothly via sigmoid into physiologically valid, CFL-safe bounds
matching `crates/chimera/src/voice/profile.rs`. Leaving the anchor `base` fixed to
`"male"` or `"female"` keeps the loss landscape C^1 smooth across the `male_presence`
boundary while sculpting vocal tract proportions, wall acoustics, articulatory setting,
and Birkholz-Titze zipper glottal dynamics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    key: str
    lo: float
    hi: float
    default_male: float
    default_female: float
    log_scale: bool = False

    def default_for(self, sex: str) -> float:
        return self.default_female if sex == "female" else self.default_male

    def _soft_floor(self) -> float | None:
        if (
            not self.log_scale
            and abs(self.lo) < 1e-12
            and (abs(self.default_male - self.lo) < 1e-12 or abs(self.default_female - self.lo) < 1e-12)
        ):
            # Pad linear origin negatively so 0.0 sits around u=0.123 (z=-1.97) instead of logit plateau z=-9.2.
            return -0.14 * (self.hi - self.lo)
        return None

    def encode(self, val: float) -> float:
        """Map physical value in [lo, hi] -> normalized u in [0, 1]."""
        v = min(max(float(val), self.lo), self.hi)
        if self.log_scale:
            u = (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            lo_eff = self._soft_floor()
            base = lo_eff if lo_eff is not None else self.lo
            u = (v - base) / (self.hi - base)
        return min(max(u, 1e-3), 1.0 - 1e-3)

    def decode(self, u: float) -> float:
        """Map normalized u in [0, 1] -> physical value in [lo, hi]."""
        u = min(max(float(u), 0.0), 1.0)
        if self.log_scale:
            return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        lo_eff = self._soft_floor()
        base = lo_eff if lo_eff is not None else self.lo
        return min(max(base + u * (self.hi - base), self.lo), self.hi)


# 27 continuous pure-physical timbre dimensions (+ f0Hz handled per-sex or anchored to measured F0)
TIMBRE_SPECS: tuple[ParamSpec, ...] = (
    # ---- Tract & side-cavity geometry (6) ----
    ParamSpec("pharynxScale", 0.82, 1.22, 1.00, 1.00, log_scale=True),
    ParamSpec("oralScale", 0.84, 1.20, 1.00, 1.00, log_scale=True),
    ParamSpec("tracheaScale", 0.80, 1.28, 1.00, 1.00, log_scale=True),
    ParamSpec("nasalScale", 0.80, 1.25, 1.00, 1.00, log_scale=True),
    ParamSpec("valleculaScale", 0.15, 2.20, 1.00, 1.00),
    ParamSpec("nasalCoupling", 0.55, 1.60, 1.00, 1.00),
    # ---- Wall, viscothermal & radiation acoustics (6) ----
    ParamSpec("pharynxWallR", 0.55, 2.15, 1.00, 1.00, log_scale=True),
    ParamSpec("oralWallR", 0.65, 2.20, 1.00, 1.00, log_scale=True),
    ParamSpec("wallMassScale", 0.44, 1.45, 1.00, 1.00, log_scale=True),
    ParamSpec("thermalLossScale", 0.55, 2.20, 1.00, 1.00),
    ParamSpec("lipRadiation", 0.85, 2.05, 1.50, 1.50),
    ParamSpec("tracheaRad", 0.04, 0.38, 0.18, 0.18),
    # ---- Habitual articulatory setting (4) ----
    ParamSpec("larynxOffset", -0.42, 0.42, 0.00, 0.00),
    ParamSpec("epilarynx", 0.35, 0.96, 0.80, 0.80),
    ParamSpec("rootOffset", -0.28, 0.28, 0.00, 0.00),
    ParamSpec("velumBias", 0.00, 0.008, 0.00, 0.00),
    # ---- Glottal voice source & dynamic zipper (11) ----
    ParamSpec("tension", 0.26, 0.80, 0.50, 0.50),
    ParamSpec("brightness", 0.14, 0.58, 0.25, 0.25),
    ParamSpec("breathiness", 0.04, 0.11, 0.08, 0.08),
    ParamSpec("roughness", 0.00, 0.03, 0.00, 0.00),
    ParamSpec("oqDelta", -0.16, 0.12, 0.00, 0.00),
    ParamSpec("chinkScale", 0.00, 1.15, 0.00, 0.00),
    ParamSpec("zipperWedgeMs", 0.10, 0.95, 0.24, 0.24, log_scale=True),
    ParamSpec("returnFilletMs", 0.038, 0.68, 0.095, 0.095, log_scale=True),
    ParamSpec("skew2", 0.48, 0.84, 0.649, 0.660),
    ParamSpec("sheenScale", 0.15, 2.75, 0.78, 0.78),
    ParamSpec("tailCreak", 0.00, 0.55, 0.28, 0.28),
    # ---- Pharyngeal mucosa damping & orthogonal area morphology (5) ----
    ParamSpec("mucosaR", 0.20, 1.25, 1.00, 1.00, log_scale=True),
    ParamSpec("mucosaHz", 480.0, 900.0, 650.0, 650.0, log_scale=True),
    ParamSpec("pharynxAreaScale", 0.78, 1.38, 1.00, 1.00, log_scale=True),
    ParamSpec("oralAreaScale", 0.88, 1.20, 1.00, 1.00, log_scale=True),
    ParamSpec("lipAreaScale", 0.86, 1.28, 1.00, 1.00, log_scale=True),
    # ---- Dynamic glottal coupling slopes (3) ----
    ParamSpec("dpCouple", -0.45, 1.45, 0.65, 0.65),
    ParamSpec("onsetCouple", 0.15, 1.35, 0.60, 0.60),
    ParamSpec("f0PerCm", 0.15, 0.95, 0.45, 0.45),
    # ---- Additional existing posture/cavity/zipper dims (4) ----
    ParamSpec("sphenoidScale", 0.10, 2.05, 1.00, 1.00),
    ParamSpec("jawOffset", -0.08, 0.08, 0.00, 0.00),
    ParamSpec("lipProtOffset", -0.10, 0.10, 0.00, 0.00),
    ParamSpec("mucosalLag", -0.04, 0.06, 0.02, 0.01),
    # ---- Chassis v3: oral taper, tongue-body setting, piriform fossa, and source micro-dynamics (12) ----
    ParamSpec("oralAreaTaper", -0.16, 0.18, 0.00, 0.00),
    ParamSpec("tbXOffset", -0.16, 0.16, 0.00, 0.00),
    ParamSpec("tbYOffset", -0.18, 0.18, 0.00, 0.00),
    ParamSpec("fossaScale", 0.65, 1.55, 1.00, 1.00, log_scale=True),
    ParamSpec("fossaAreaScale", 0.45, 1.90, 1.00, 1.00, log_scale=True),
    ParamSpec("jitterFloor", 0.000, 0.0075, 0.000, 0.000),
    ParamSpec("shimmerFloor", 0.000, 0.048, 0.000, 0.000),
    ParamSpec("glottalNoiseScale", 0.35, 2.30, 1.00, 1.00, log_scale=True),
    ParamSpec("posteriorGap", 0.000, 0.085, 0.000, 0.000),
    ParamSpec("sourceDrift", 0.000, 0.110, 0.000, 0.000),
    ParamSpec("effortSharp", 0.15, 0.92, 0.40, 0.40),
    ParamSpec("effortOq", -0.78, 0.25, -0.25, -0.25),
    # ---- Chassis v4: pitch-synchronous open jet aspiration, sheen band, F0 tilt & return jitter (4) ----
    ParamSpec("openAspiration", 0.00, 4.50, 0.00, 0.00),
    ParamSpec("sheenBandScale", 0.55, 1.55, 1.00, 1.00, log_scale=True),
    ParamSpec("f0TiltCouple", -0.85, 0.95, 0.00, 0.00),
    ParamSpec("returnJitter", 0.00, 0.28, 0.00, 0.00),
    # ---- Chassis v5: Schroeder-Fant 8-mode cosine vocal tract, lip baffle, thermal corner, sub-2kHz open jet (11) ----
    ParamSpec("tractCos1", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos2", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos3", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos4", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos5", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos6", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos7", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos8", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("lipBaffle", 0.58, 1.80, 1.00, 1.00, log_scale=True),
    ParamSpec("thermalHz", 1200.0, 5200.0, 2800.0, 2800.0, log_scale=True),
    ParamSpec("openAspLow", 0.00, 2.20, 0.00, 0.00),
    # ---- Chassis v5.2 Planner: 2×2 articulatory vowel-space affine + rhotic/rounding + speaker prosody (15) ----
    ParamSpec("vowelTbXx", 0.76, 1.36, 1.00, 1.00),
    ParamSpec("vowelTbYy", 0.76, 1.36, 1.00, 1.00),
    ParamSpec("vowelTbXy", -0.22, 0.22, 0.00, 0.00),
    ParamSpec("vowelTbYx", -0.22, 0.22, 0.00, 0.00),
    ParamSpec("vowelTbXShift", -0.20, 0.20, 0.00, 0.00),
    ParamSpec("vowelTbYShift", -0.18, 0.18, 0.00, 0.00),
    ParamSpec("vowelJawScale", 0.76, 1.36, 1.00, 1.00),
    ParamSpec("vowelJawShift", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("vowelLipRound", 0.65, 1.38, 1.00, 1.00),
    ParamSpec("vowelRootShift", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("rhoticCurl", 0.65, 1.35, 1.00, 1.00),
    ParamSpec("f0Decl", 0.04, 0.36, 0.195, 0.195),
    ParamSpec("vowelDurScale", 0.80, 1.25, 1.00, 1.00),
    ParamSpec("endBreath", 0.62, 1.04, 0.84, 0.84),
    ParamSpec("f0Gain", 0.60, 1.75, 1.00, 1.00),
    # ---- Chassis v6: F4-F6 cosine modes (9..16), oral mucosa damping (female B1/B2), consonant turbulence scales (11) ----
    ParamSpec("tractCos9", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos10", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos11", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos12", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos13", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos14", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos15", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("tractCos16", -0.24, 0.24, 0.00, 0.00),
    ParamSpec("oralMucosa", 0.00, 1.00, 0.00, 0.00),
    ParamSpec("teethNoiseScale", 0.45, 1.85, 1.00, 1.00, log_scale=True),
    ParamSpec("constrictionNoiseScale", 0.45, 1.85, 1.00, 1.00, log_scale=True),
    # ---- Chassis v7: asymmetric double fossa, subglottal trachea area, open skew, voicing pole,
    #      phrase creak, articulator kinematics, sibilant frequency & velar nasal coarticulation (10) ----
    ParamSpec("fossaAsym", 0.76, 1.32, 1.00, 1.00, log_scale=True),
    ParamSpec("tracheaAreaScale", 0.65, 1.55, 1.00, 1.00, log_scale=True),
    ParamSpec("openSkew", 0.62, 1.55, 1.00, 1.00, log_scale=True),
    ParamSpec("voicePoleHz", 20.0, 80.0, 35.0, 35.0, log_scale=True),
    ParamSpec("phraseRough", 0.00, 0.38, 0.15, 0.15),
    ParamSpec("articZeta", 0.75, 1.48, 1.15, 1.15),
    ParamSpec("sibilantBandScale", 0.78, 1.28, 1.00, 1.00, log_scale=True),
    ParamSpec("articSpeed", 0.76, 1.38, 1.00, 1.00, log_scale=True),
    ParamSpec("overlap", 0.76, 1.25, 1.00, 1.00),
    ParamSpec("velumCoart", 0.20, 1.90, 1.00, 1.00),
    # ---- Chassis v8: female & expressive dynamic range unlocks (5) ----
    ParamSpec("tailOq", -0.30, 0.16, 0.00, 0.00),
    ParamSpec("oqDyn", 0.55, 2.20, 1.00, 1.00, log_scale=True),
    ParamSpec("vowelSpace", 0.78, 1.40, 1.00, 1.00),
    ParamSpec("breathDyn", 0.00, 0.26, 0.00, 0.00),
    ParamSpec("breathSpan", 0.65, 2.10, 1.00, 1.00, log_scale=True),
)

# Register dimension (log-scaled F0 ratio around sex center when optimizing F0 jointly)
F0_SPEC_MALE = ParamSpec("f0Hz", 65.0, 175.0, 84.5, 84.5, log_scale=True)
F0_SPEC_FEMALE = ParamSpec("f0Hz", 130.0, 290.0, 168.0, 168.0, log_scale=True)

DIM_TIMBRE = len(TIMBRE_SPECS)


def f0_spec_for(sex: str) -> ParamSpec:
    return F0_SPEC_FEMALE if sex == "female" else F0_SPEC_MALE


def all_specs(sex: str, include_f0: bool = True) -> tuple[ParamSpec, ...]:
    return (f0_spec_for(sex),) + TIMBRE_SPECS if include_f0 else TIMBRE_SPECS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 1e-4, 1.0 - 1e-4)
    return np.log(u / (1.0 - u))


def default_u(sex: str, include_f0: bool = True, f0_hz: float | None = None) -> np.ndarray:
    specs = all_specs(sex, include_f0)
    u = np.array([s.encode(s.default_for(sex)) for s in specs], dtype=np.float64)
    if include_f0 and f0_hz is not None:
        u[0] = specs[0].encode(f0_hz)
    return u


def u_to_z(u: np.ndarray) -> np.ndarray:
    return _logit(u)


def z_to_u(z: np.ndarray) -> np.ndarray:
    return _sigmoid(z)


def u_to_profile(
    u: np.ndarray,
    sex: str,
    *,
    include_f0: bool = True,
    fixed_f0_hz: float | None = None,
    accent: float | None = None,
    rate: float | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    specs = all_specs(sex, include_f0)
    assert len(u) == len(specs), f"expected {len(specs)} dims, got {len(u)}"
    prof: dict[str, Any] = {"base": sex}
    if name:
        prof["name"] = name
    for val_u, spec in zip(u, specs):
        prof[spec.key] = round(spec.decode(float(val_u)), 5)
    if not include_f0 and fixed_f0_hz is not None:
        prof["f0Hz"] = round(float(fixed_f0_hz), 3)
    if accent is not None:
        prof["accent"] = round(float(np.clip(accent, 0.08, 0.45)), 4)
    if rate is not None:
        prof["rate"] = round(float(np.clip(rate, 0.68, 1.45)), 4)
    return prof


def z_to_profile(z: np.ndarray, sex: str, **kwargs: Any) -> dict[str, Any]:
    return u_to_profile(z_to_u(z), sex, **kwargs)


_LEGACY_ALIASES = {"vowelTbXx": "vowelTbXX", "vowelTbYy": "vowelTbYY", "vowelTbXy": "vowelTbXY", "vowelTbYx": "vowelTbYX"}


def profile_to_u(prof: dict[str, Any], sex: str, include_f0: bool = True) -> np.ndarray:
    specs = all_specs(sex, include_f0)
    return np.array(
        [
            s.encode(prof.get(s.key, prof.get(_LEGACY_ALIASES.get(s.key, ""), s.default_for(sex))))
            for s in specs
        ],
        dtype=np.float64,
    )


def sample_random_u(
    rng: np.random.Generator,
    n: int,
    sex: str,
    *,
    include_f0: bool = True,
    spread: float = 0.85,
) -> np.ndarray:
    """Sample diverse, physically plausible normalized vectors in [0.04, 0.96]^D.

    Uses a mix of uniform coverage (to span extreme speakers) and Beta-concentrated
    samples around the conversational prior (to keep high density near natural voices).
    """
    specs = all_specs(sex, include_f0)
    d = len(specs)
    u_def = default_u(sex, include_f0)
    out = np.empty((n, d), dtype=np.float64)
    n_unif = n // 2
    # Half broad uniform across [0.05, 0.95]
    out[:n_unif] = rng.uniform(0.05, 0.95, size=(n_unif, d))
    # Half Gaussian in logit-space around default
    z_def = u_to_z(u_def)
    z_samp = z_def[None, :] + rng.normal(0.0, 1.25 * spread, size=(n - n_unif, d))
    out[n_unif:] = z_to_u(z_samp)
    # Keep F0 broadly distributed across the full sex register
    if include_f0:
        out[:, 0] = rng.uniform(0.05, 0.95, size=n)
    return out


TRACT_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "valleculaScale",
        "sphenoidScale",
        "nasalCoupling",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "jawOffset",
        "lipProtOffset",
        "tbXOffset",
        "tbYOffset",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "lipBaffle",
        "thermalHz",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelJawShift",
        "vowelLipRound",
        "vowelRootShift",
        "rhoticCurl",
    }
)

V5_COSINE_KEYS: frozenset[str] = frozenset(f"tractCos{k}" for k in range(1, 17))
V5_AFFINE_KEYS: frozenset[str] = frozenset(
    {
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelJawShift",
        "vowelLipRound",
        "vowelRootShift",
        "rhoticCurl",
    }
)
PROSODY_KEYS: frozenset[str] = frozenset(
    {"f0Decl", "vowelDurScale", "endBreath", "f0Gain", "articZeta", "articSpeed", "overlap", "vowelSpace", "breathDyn", "breathSpan"}
)

# Full clean physical Chassis v5.2 basis (8-mode cosine + full 2x2 vowel affine +
# walls/bandwidth damping + side-cavity zeros + impedance area scales + female-capable glottal dynamics + F0 IQR gain).
LASER_STAGE1_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "nasalCoupling",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "pharynxWallR",
        "oralWallR",
        "wallMassScale",
        "thermalLossScale",
        "thermalHz",
        "lipRadiation",
        "lipBaffle",
        "tracheaRad",
        "valleculaScale",
        "sphenoidScale",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "larynxOffset",
        "epilarynx",
        "rootOffset",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelLipRound",
        "rhoticCurl",
        "vowelSpace",
    }
)

LASER_ALL_KEYS: frozenset[str] = LASER_STAGE1_KEYS | frozenset(
    {
        "tension",
        "brightness",
        "breathiness",
        "oqDelta",
        "chinkScale",
        "zipperWedgeMs",
        "returnFilletMs",
        "skew2",
        "mucosalLag",
        "sheenScale",
        "sheenBandScale",
        "openAspLow",
        "openAspiration",
        "glottalNoiseScale",
        "jitterFloor",
        "shimmerFloor",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "posteriorGap",
        "sourceDrift",
        "dpCouple",
        "onsetCouple",
        "effortSharp",
        "effortOq",
        "f0PerCm",
        "f0TiltCouple",
        "tailCreak",
        "returnJitter",
        "f0Decl",
        "vowelDurScale",
        "endBreath",
        "f0Gain",
        "articZeta",
        "articSpeed",
        "overlap",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

MUFFLE_RISK_KEYS: frozenset[str] = frozenset(
    {
        "oralAreaScale",
        "lipAreaScale",
        "pharynxAreaScale",
        "larynxOffset",
        "velumBias",
        "breathiness",
        "roughness",
        "tbXOffset",
        "tbYOffset",
        "jawOffset",
        "lipProtOffset",
    }
)

WALL_DAMP_KEYS: frozenset[str] = frozenset(
    {"pharynxWallR", "oralWallR", "wallMassScale", "thermalLossScale", "thermalHz", "mucosaR", "mucosaHz", "oralMucosa"}
)

CLEAN_GLOTTAL_KEYS: frozenset[str] = frozenset(
    {
        "openAspiration",
        "openAspLow",
        "sheenScale",
        "sheenBandScale",
        "chinkScale",
        "posteriorGap",
        "f0TiltCouple",
        "returnJitter",
        "returnFilletMs",
        "zipperWedgeMs",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "jitterFloor",
        "shimmerFloor",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

# Decomposed 3-Block Subspaces (28-34D each -> ~2.7x denser CMA-ES coverage than flat 81D!):
# Block 1: Global vocal-tract geometry, walls/oralMucosa, side cavities, F1-F3 cosines (1..8) & vowel affine (32D)
BLOCK1_TRACT_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "nasalCoupling",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "pharynxWallR",
        "oralWallR",
        "wallMassScale",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "valleculaScale",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "larynxOffset",
        "epilarynx",
        "rootOffset",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelLipRound",
        "rhoticCurl",
        "vowelSpace",
    }
)

# Block 2: Glottal voice source, soft female closure/breathiness, F4-F6 cosines (9..16), lip/thermal radiation & prosody (36D)
BLOCK2_SOURCE_HI_KEYS: frozenset[str] = frozenset(
    {
        "tension",
        "brightness",
        "breathiness",
        "oqDelta",
        "chinkScale",
        "posteriorGap",
        "zipperWedgeMs",
        "returnFilletMs",
        "skew2",
        "mucosalLag",
        "sheenScale",
        "sheenBandScale",
        "openAspiration",
        "openAspLow",
        "glottalNoiseScale",
        "jitterFloor",
        "shimmerFloor",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "sourceDrift",
        "dpCouple",
        "onsetCouple",
        "effortSharp",
        "effortOq",
        "f0PerCm",
        "f0TiltCouple",
        "tailCreak",
        "returnJitter",
        "lipRadiation",
        "lipBaffle",
        "thermalLossScale",
        "thermalHz",
        "tracheaRad",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "f0Decl",
        "vowelDurScale",
        "endBreath",
        "f0Gain",
        "articZeta",
        "articSpeed",
        "overlap",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

# Block 3 (96 kHz FDTD joint polish): highest-leverage tract + F3-F6 + glottal + prosody jointly (34D)
BLOCK3_POLISH_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "mucosaR",
        "oralMucosa",
        "wallMassScale",
        "pharynxWallR",
        "oralWallR",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "valleculaScale",
        "epilarynx",
        "larynxOffset",
        "lipRadiation",
        "lipBaffle",
        "thermalHz",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tension",
        "brightness",
        "oqDelta",
        "chinkScale",
        "posteriorGap",
        "returnFilletMs",
        "zipperWedgeMs",
        "skew2",
        "openSkew",
        "voicePoleHz",
        "jitterFloor",
        "shimmerFloor",
        "openAspiration",
        "openAspLow",
        "sheenScale",
        "sheenBandScale",
        "f0TiltCouple",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "f0Gain",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)


def sample_realistic_v7_u(
    rng: np.random.Generator,
    n: int,
    sex: str,
    *,
    include_f0: bool = True,
) -> np.ndarray:
    """Sample diverse, high-naturalness Chassis v7 physical voices for Encoder & Forward Surrogate training.

    Samples only the active clean physical dimensions (`LASER_ALL_KEYS` + `f0Hz`), keeping
    muffle-risk traps at stock defaults, enforcing realistic pharynx/oral length correlation,
    and mixing 3 tiers (tight natural, broad expressive, and targeted subspace perturbations)
    so the Differentiable Forward Surrogate learns crisp partial derivatives along every axis.
    """
    specs = all_specs(sex, include_f0=include_f0)
    d = len(specs)
    u_def = default_u(sex, include_f0=include_f0)
    z_def = u_to_z(u_def)

    active = np.array([s.key in LASER_ALL_KEYS for s in specs], dtype=bool)
    if include_f0:
        active[0] = True
    # Scale per-dimension exploration inversely with muffle risk
    dim_scale = np.zeros(d, dtype=np.float64)
    key_to_idx = {s.key: i for i, s in enumerate(specs)}
    for i, s in enumerate(specs):
        if not active[i]:
            continue
        if s.key in MUFFLE_RISK_KEYS:
            dim_scale[i] = 0.55
        elif s.key == "tension" and sex == "female":
            dim_scale[i] = 0.95
        elif s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS:
            dim_scale[i] = 1.25
        elif s.key in V5_COSINE_KEYS:
            dim_scale[i] = 1.05
        elif s.key in PROSODY_KEYS:
            dim_scale[i] = 1.15
        elif s.key in V5_AFFINE_KEYS:
            dim_scale[i] = 0.95
        else:
            dim_scale[i] = 1.00

    n1 = int(round(n * 0.30))  # tight natural neighborhood
    n2 = int(round(n * 0.45))  # broad expressive speaker diversity
    n3 = n - n1 - n2           # targeted subspace & frontier perturbations

    z_all = np.repeat(z_def[None, :], n, axis=0)
    # Tier 1: tight natural neighborhood
    z_all[:n1] += rng.normal(0.0, 0.55, size=(n1, d)) * dim_scale[None, :]
    # Tier 2: broad expressive diversity
    z_all[n1 : n1 + n2] += rng.normal(0.0, 1.05, size=(n2, d)) * dim_scale[None, :]
    # Tier 3: sparse/subspace strong perturbations (teaches sharp Jacobian gradients!)
    block_masks = [
        np.array([s.key in BLOCK1_TRACT_KEYS for s in specs], dtype=bool),
        np.array([s.key in BLOCK2_SOURCE_HI_KEYS for s in specs], dtype=bool),
        np.array([s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS for s in specs], dtype=bool),
        np.array([s.key in V5_COSINE_KEYS for s in specs], dtype=bool),
        np.array([s.key in V5_AFFINE_KEYS for s in specs], dtype=bool),
    ]
    for r in range(n3):
        bm = block_masks[r % len(block_masks)]
        # Small global background + strong subspace move
        dz = rng.normal(0.0, 0.32, size=d) * dim_scale
        dz[bm] = rng.normal(0.0, 1.45, size=int(bm.sum())) * dim_scale[bm]
        z_all[n1 + n2 + r] += dz

    # Enforce anatomical pharynxScale/oralScale correlation so tract proportions stay human
    if "pharynxScale" in key_to_idx and "oralScale" in key_to_idx:
        ip, io = key_to_idx["pharynxScale"], key_to_idx["oralScale"]
        common = rng.normal(0.0, 0.85, size=n)
        diff = rng.normal(0.0, 0.45, size=n)
        z_all[:, ip] = z_def[ip] + common + 0.5 * diff
        z_all[:, io] = z_def[io] + common - 0.5 * diff

    # Lock inactive keys strictly to stock default
    z_all[:, ~active] = z_def[~active]
    u_all = np.clip(z_to_u(z_all), 0.01, 0.99)
    u_all[:, ~active] = u_def[~active]

    if include_f0:
        # Broad realistic F0 coverage across the full sex register
        u_all[:, 0] = rng.uniform(0.06, 0.94, size=n)
    return u_all


def blend_profile(
    prof: dict[str, Any],
    sex: str,
    *,
    tract_strength: float = 1.0,
    source_strength: float = 0.50,
    keep_rate: bool = False,
) -> dict[str, Any]:
    """Smoothly interpolate a cloned VoiceProfile toward the spoken baseline in normalized u-space.

    Keeping `tract_strength=1.0` preserves anatomical speaker identity (formant spacing / VTLN)
    while moderating `source_strength` (0.35..0.65) preserves UTMOS naturalness and low Whisper WER.
    """
    out: dict[str, Any] = {"base": sex}
    if "name" in prof:
        out["name"] = prof["name"]
    if "f0Hz" in prof:
        out["f0Hz"] = prof["f0Hz"]
    if "accent" in prof:
        out["accent"] = round(0.22 + source_strength * (float(prof["accent"]) - 0.22), 4)
    if keep_rate and "rate" in prof:
        out["rate"] = prof["rate"]
    for spec in TIMBRE_SPECS:
        if spec.key not in prof:
            continue
        if spec.key in TRACT_KEYS or (keep_rate and spec.key in PROSODY_KEYS):
            a = tract_strength
        else:
            a = source_strength
        u_def = spec.encode(spec.default_for(sex))
        u_src = spec.encode(float(prof[spec.key]))
        out[spec.key] = round(spec.decode(u_def + a * (u_src - u_def)), 5)
    if "phoneShift" in prof and isinstance(prof["phoneShift"], dict) and prof["phoneShift"]:
        ps_out: dict[str, dict[str, float]] = {}
        for ipa, shifts in prof["phoneShift"].items():
            if not isinstance(shifts, dict):
                continue
            sc = {k: round(float(v) * tract_strength, 4) for k, v in shifts.items() if abs(float(v) * tract_strength) >= 0.003}
            if sc:
                ps_out[ipa] = sc
        if ps_out:
            out["phoneShift"] = ps_out
    return out
