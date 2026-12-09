//! Physical speaker identity (`VoiceProfile`): a low-dimensional, interpretable set of anatomical,
//! acoustic-wall, articulatory-setting, and glottal-source parameters for sculpting or cloning a
//! human voice without samples or neural audio.
//!
//! Leaving all fields `None` (`VoiceProfile::default()`) leaves the voice bit-identical to the
//! underlying body/spoken-English baseline. Every numeric field is clamped to safe physiological
//! and CFL-safe bounds when applied; applying a profile allocates nothing.

use crate::anatomy::human::BodyMix;
use crate::math::clamp;
use crate::phonetics::planner::VowelAffine;
use serde::{Deserialize, Serialize};

/// Habitual pharyngeal / velopharyngeal articulatory setting offsets applied on top of scored
/// gestures before computing airway areas (Laver 1980 vocal settings).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticSettingBias {
    /// Habitual larynx height offset (cm, template scale; − = lowered/warm, + = raised/bright).
    pub larynx: f64,
    /// Habitual tongue root advance (+) / retraction (−) (cm, template scale).
    pub root: f64,
    /// Voicing-gated velopharyngeal opening bias (cm², template scale; 0 on unvoiced stops).
    pub velum: f64,
    /// Habitual jaw opening offset (cm, template scale).
    pub jaw: f64,
    /// Habitual lip protrusion offset (cm, template scale).
    pub lip_prot: f64,
    /// Habitual tongue-body horizontal setting offset (cm, template scale; open vowels only).
    pub tb_x: f64,
    /// Habitual tongue-body vertical setting offset (cm, template scale; open vowels only).
    pub tb_y: f64,
}

impl ArticSettingBias {
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.larynx == 0.0
            && self.root == 0.0
            && self.velum == 0.0
            && self.jaw == 0.0
            && self.lip_prot == 0.0
            && self.tb_x == 0.0
            && self.tb_y == 0.0
    }
}

/// Pure-physical speaker identity profile.
///
/// Designed for both human voice sculpting ("捏音色") and automated analysis-by-synthesis cloning
/// against real speaker recordings. Every field is optional so partial JSON patches work cleanly
/// and `VoiceProfile::default()` is a guaranteed bit-identical no-op.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VoiceProfile {
    /// Optional human-readable speaker or preset name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Calibrated anatomical base (`"male"`, `"female"`, `"child"`, or `{ "female": f, "child": c }`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base: Option<BodyMix>,

    // ---- Speaking register & prosody (used by speech planner / CLI) ----
    /// Habitual speaking median F0 (Hz; 60..340).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0_hz: Option<f64>,
    /// Prosodic F0 excursion depth (default spoken 0.22; 0.08..0.45).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accent: Option<f64>,
    /// Speaking rate multiplier relative to default reading rate (0.72..1.30).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,

    // ---- Acoustic tract & side-cavity proportions (VTLN without shifting consonant places) ----
    /// Multiplicative acoustic pharynx length scale (0.80..1.25; 1.0 = default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pharynx_scale: Option<f64>,
    /// Multiplicative acoustic oral cavity length scale (0.82..1.22; 1.0 = default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oral_scale: Option<f64>,
    /// Multiplicative subglottal trachea length scale (0.75..1.35; 1.0 = default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trachea_scale: Option<f64>,
    /// Multiplicative nasal passage length scale (0.75..1.35; 1.0 = default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nasal_scale: Option<f64>,
    /// Multiplier on epiglottic vallecula neck area (~5 kHz trough; 0.0..2.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vallecula_scale: Option<f64>,
    /// Multiplier on sphenoid sinus neck area (~1 kHz nasal pole/zero; 0.0..2.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sphenoid_scale: Option<f64>,
    /// Multiplier on velopharyngeal port coupling area during nasals (0.35..1.80).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nasal_coupling: Option<f64>,

    // ---- Wall, viscothermal & radiation acoustics ----
    /// Multiplier on pharynx yielding-wall resistance (0.35..2.40; controls B1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pharynx_wall_r: Option<f64>,
    /// Multiplier on oral yielding-wall resistance (0.35..2.40; controls B1/B2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oral_wall_r: Option<f64>,
    /// Multiplier on pharynx and oral soft-tissue wall mass (0.60..1.60).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_mass_scale: Option<f64>,
    /// Multiplier on passive RC viscothermal high-frequency wall loss (0.0..2.50).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermal_loss_scale: Option<f64>,
    /// Absolute Flanagan lip radiation aperture multiplier (0.60..2.40; spoken default 1.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_radiation: Option<f64>,
    /// Absolute trachea/chest-wall radiation fraction (0.0..0.50; spoken default 0.18).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trachea_rad: Option<f64>,

    // ---- Habitual articulatory setting (Laver vocal posture) ----
    /// Habitual larynx height offset in template cm (−1.0..+1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub larynx_offset: Option<f64>,
    /// Resting epilaryngeal narrowing 0..1 (spoken default 0.8; controls 2.5–3.5 kHz ring).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epilarynx: Option<f64>,
    /// Habitual tongue-root offset in template cm (−0.65..+0.65; − retracted/dark, + advanced/clear).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_offset: Option<f64>,
    /// Voicing-gated habitual velopharyngeal opening bias in cm² (0.0..0.25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub velum_bias: Option<f64>,
    /// Habitual jaw opening offset in template cm (−0.20..+0.25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jaw_offset: Option<f64>,
    /// Habitual lip protrusion offset in template cm (−0.25..+0.35).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_prot_offset: Option<f64>,

    // ---- Glottal source & dynamic zipper characteristics ----
    /// Subglottal speaking pressure (cmH₂O; 5.0..10.5; default 7.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    /// Fold tension / adduction (0.15..0.85; default 0.50).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tension: Option<f64>,
    /// Fold closing brightness (0.0..0.80; default 0.25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brightness: Option<f64>,
    /// Glottal breathiness (0.0..0.35; spoken default 0.08).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breathiness: Option<f64>,
    /// Baseline roughness / hoarseness (0.0..0.35; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    /// Additive delta on spoken modal open-quotient offset (−0.18..+0.18).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oq_delta: Option<f64>,
    /// Posterior glottal chink scale (0.0..1.50; spoken default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chink_scale: Option<f64>,
    /// Birkholz–Titze anterior-posterior zipper closure duration (ms; 0.06..0.55; default 0.24).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zipper_wedge_ms: Option<f64>,
    /// Glottal contact return-phase fillet (ms; 0.02..0.24; default 0.095).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_fillet_ms: Option<f64>,
    /// Zipper mucosal closing edge steepness (0.38..0.92; default 0.649/0.66).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skew2: Option<f64>,
    /// Zipper mucosal wave phase lag (−0.06..+0.08; default 0.02/0.01).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mucosal_lag: Option<f64>,
    /// Closed-phase aspiration sheen multiplier (0.0..2.20; spoken default 0.78).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheen_scale: Option<f64>,
    /// Phrase-final low-OQ creak strength (0.0..0.70; spoken default 0.28).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tail_creak: Option<f64>,

    // ---- Pharyngeal mucosal damping, orthogonal area morphology, and dynamic glottal coupling ----
    /// Multiplier on pharyngeal mucosal resonator resistance (0.35..2.40; controls F1 boom damping).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mucosa_r: Option<f64>,
    /// Pharyngeal mucosal resonator center frequency in Hz (450.0..950.0; spoken default 650.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mucosa_hz: Option<f64>,
    /// Multiplier on open pharyngeal cross-sectional area above epilarynx (0.55..1.75; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pharynx_area_scale: Option<f64>,
    /// Multiplier on open palatal/oral cross-sectional area behind incisors (0.55..1.75; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oral_area_scale: Option<f64>,
    /// Multiplier on open anterior dental/lip cross-sectional area (0.50..1.85; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_area_scale: Option<f64>,
    /// Transglottal ΔP coupling slope on zipper open quotient/closure (0.0..1.50; spoken default 0.65).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp_couple: Option<f64>,
    /// Glottal onset abduction coupling slope (0.0..1.50; spoken default 0.60).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onset_couple: Option<f64>,
    /// Passive subglottal-pressure → F0 coupling in semitones per cmH₂O (0.0..1.20; spoken default 0.45).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0_per_cm: Option<f64>,

    // ---- Chassis v3: oral taper, tongue-body setting, piriform fossa, and source micro-dynamics (slots 40..51) ----
    /// Front-to-back oral area taper (−0.45..+0.45; default 0.0, shifts F2/F3 balance).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oral_area_taper: Option<f64>,
    /// Habitual tongue-body horizontal offset on open vowels (−0.45..+0.45 cm; − fronted, + backed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tb_x_offset: Option<f64>,
    /// Habitual tongue-body vertical offset on open vowels (−0.35..+0.35 cm; − lowered, + raised).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tb_y_offset: Option<f64>,
    /// Multiplicative piriform fossa length scale (0.60..1.60; controls 3.5–5.5 kHz F4/F5 notch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fossa_scale: Option<f64>,
    /// Multiplicative piriform fossa cross-sectional area scale (0.40..2.00).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fossa_area_scale: Option<f64>,
    /// Baseline cycle-to-cycle jitter floor (0.0..0.015; spoken default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jitter_floor: Option<f64>,
    /// Baseline cycle-to-cycle shimmer floor (0.0..0.12; spoken default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shimmer_floor: Option<f64>,
    /// Multiplier on glottal aspiration turbulence gain (0.20..3.00; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glottal_noise_scale: Option<f64>,
    /// Posterior triangular cartilaginous glottal gap weight (0.0..0.10; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub posterior_gap: Option<f64>,
    /// Slow 0.5 Hz physiological drift depth on OQ and zipper spread (0.0..0.14; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_drift: Option<f64>,
    /// Symmetric effort-to-closure-sharpness slope (0.0..1.00; spoken default 0.40).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort_sharp: Option<f64>,
    /// Symmetric effort-to-open-quotient slope (−0.70..0.0; spoken default −0.25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort_oq: Option<f64>,
    /// Open-phase pitch-synchronous glottal jet aspiration scale (`0.0..2.0`; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_aspiration: Option<f64>,
    /// Multiplier on the `1.5–4.5 kHz` glottal turbulence bandpass (`0.45..1.65`; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheen_band_scale: Option<f64>,
    /// F0-driven dynamic spectral tilt & OQ coupling (`-0.60..1.20`; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0_tilt_couple: Option<f64>,
    /// Cycle-to-cycle return-phase mucosal slope micro-jitter (`0.0..0.35`; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_jitter: Option<f64>,
    // ---- Chassis v5: Schroeder-Fant 8-mode cosine vocal-tract area basis, radiation/thermal, sub-2kHz aspiration ----
    /// Schroeder-Fant cosine log-area mode 1–8 (`-0.35..+0.35`; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos3: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos4: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos5: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos6: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos7: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tract_cos8: Option<f64>,
    /// Flanagan lip-baffle inertance multiplier (`0.45..2.20`; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_baffle: Option<f64>,
    /// Passive RC viscothermal wall-loss corner frequency in Hz (`1100..6500`; default 2800).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermal_hz: Option<f64>,
    /// Sub-2 kHz flow-modulated open-phase glottal jet aspiration (`0.0..2.50`; default 0.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_asp_low: Option<f64>,
    // ---- Planner-level speaker vowel-space 2×2 affine warp & prosody (JSON / planner only) ----
    #[serde(alias = "vowelTbXX", skip_serializing_if = "Option::is_none")]
    pub vowel_tb_xx: Option<f64>,
    #[serde(alias = "vowelTbYY", skip_serializing_if = "Option::is_none")]
    pub vowel_tb_yy: Option<f64>,
    #[serde(alias = "vowelTbXY", skip_serializing_if = "Option::is_none")]
    pub vowel_tb_xy: Option<f64>,
    #[serde(alias = "vowelTbYX", skip_serializing_if = "Option::is_none")]
    pub vowel_tb_yx: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_tb_x_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_tb_y_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_jaw_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_jaw_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_lip_round: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_root_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rhotic_curl: Option<f64>,
    /// Speaker statement F0 declination slope (`0.04..0.36`; default 0.195).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0_decl: Option<f64>,
    /// Speaker vowel-to-consonant duration multiplier (`0.75..1.35`; default 1.0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vowel_dur_scale: Option<f64>,
    /// Speaker statement-final carrier breath taper (`0.62..1.05`; default 0.84).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_breath: Option<f64>,
}

/// Number of scalar engine parameters packed into the WASM value area for `engine_set_voice_profile`.
pub const VOICE_PROFILE_WASM_LEN: usize = 67;

impl VoiceProfile {
    /// Whether no engine or planner override is set.
    pub fn is_empty(&self) -> bool {
        self.base.is_none()
            && self.f0_hz.is_none()
            && self.accent.is_none()
            && self.rate.is_none()
            && self.pharynx_scale.is_none()
            && self.oral_scale.is_none()
            && self.trachea_scale.is_none()
            && self.nasal_scale.is_none()
            && self.vallecula_scale.is_none()
            && self.sphenoid_scale.is_none()
            && self.nasal_coupling.is_none()
            && self.pharynx_wall_r.is_none()
            && self.oral_wall_r.is_none()
            && self.wall_mass_scale.is_none()
            && self.thermal_loss_scale.is_none()
            && self.lip_radiation.is_none()
            && self.trachea_rad.is_none()
            && self.larynx_offset.is_none()
            && self.epilarynx.is_none()
            && self.root_offset.is_none()
            && self.velum_bias.is_none()
            && self.jaw_offset.is_none()
            && self.lip_prot_offset.is_none()
            && self.pressure.is_none()
            && self.tension.is_none()
            && self.brightness.is_none()
            && self.breathiness.is_none()
            && self.roughness.is_none()
            && self.oq_delta.is_none()
            && self.chink_scale.is_none()
            && self.zipper_wedge_ms.is_none()
            && self.return_fillet_ms.is_none()
            && self.skew2.is_none()
            && self.mucosal_lag.is_none()
            && self.sheen_scale.is_none()
            && self.tail_creak.is_none()
            && self.mucosa_r.is_none()
            && self.mucosa_hz.is_none()
            && self.pharynx_area_scale.is_none()
            && self.oral_area_scale.is_none()
            && self.lip_area_scale.is_none()
            && self.dp_couple.is_none()
            && self.onset_couple.is_none()
            && self.f0_per_cm.is_none()
            && self.oral_area_taper.is_none()
            && self.tb_x_offset.is_none()
            && self.tb_y_offset.is_none()
            && self.fossa_scale.is_none()
            && self.fossa_area_scale.is_none()
            && self.jitter_floor.is_none()
            && self.shimmer_floor.is_none()
            && self.glottal_noise_scale.is_none()
            && self.posterior_gap.is_none()
            && self.source_drift.is_none()
            && self.effort_sharp.is_none()
            && self.effort_oq.is_none()
            && self.open_aspiration.is_none()
            && self.sheen_band_scale.is_none()
            && self.f0_tilt_couple.is_none()
            && self.return_jitter.is_none()
            && self.tract_cos1.is_none()
            && self.tract_cos2.is_none()
            && self.tract_cos3.is_none()
            && self.tract_cos4.is_none()
            && self.tract_cos5.is_none()
            && self.tract_cos6.is_none()
            && self.tract_cos7.is_none()
            && self.tract_cos8.is_none()
            && self.lip_baffle.is_none()
            && self.thermal_hz.is_none()
            && self.open_asp_low.is_none()
            && self.vowel_tb_xx.is_none()
            && self.vowel_tb_yy.is_none()
            && self.vowel_tb_xy.is_none()
            && self.vowel_tb_yx.is_none()
            && self.vowel_tb_x_shift.is_none()
            && self.vowel_tb_y_shift.is_none()
            && self.vowel_jaw_scale.is_none()
            && self.vowel_jaw_shift.is_none()
            && self.vowel_lip_round.is_none()
            && self.vowel_root_shift.is_none()
            && self.rhotic_curl.is_none()
            && self.f0_decl.is_none()
            && self.vowel_dur_scale.is_none()
            && self.end_breath.is_none()
    }

    /// Build a [`VowelAffine`] when any speaker vowel-space warp field is set.
    pub fn vowel_affine(&self) -> Option<VowelAffine> {
        if self.vowel_tb_xx.is_none()
            && self.vowel_tb_yy.is_none()
            && self.vowel_tb_xy.is_none()
            && self.vowel_tb_yx.is_none()
            && self.vowel_tb_x_shift.is_none()
            && self.vowel_tb_y_shift.is_none()
            && self.vowel_jaw_scale.is_none()
            && self.vowel_jaw_shift.is_none()
            && self.vowel_lip_round.is_none()
            && self.vowel_root_shift.is_none()
            && self.rhotic_curl.is_none()
        {
            return None;
        }
        let p = self.clamped();
        let af = VowelAffine {
            tb_xx: p.vowel_tb_xx.unwrap_or(1.0),
            tb_yy: p.vowel_tb_yy.unwrap_or(1.0),
            tb_xy: p.vowel_tb_xy.unwrap_or(0.0),
            tb_yx: p.vowel_tb_yx.unwrap_or(0.0),
            tb_x_shift: p.vowel_tb_x_shift.unwrap_or(0.0),
            tb_y_shift: p.vowel_tb_y_shift.unwrap_or(0.0),
            jaw_scale: p.vowel_jaw_scale.unwrap_or(1.0),
            jaw_shift: p.vowel_jaw_shift.unwrap_or(0.0),
            lip_round: p.vowel_lip_round.unwrap_or(1.0),
            root_shift: p.vowel_root_shift.unwrap_or(0.0),
            rhotic_curl: p.rhotic_curl.unwrap_or(1.0),
        };
        (!af.is_identity()).then_some(af)
    }

    /// Return a copy with every present scalar clamped into safe physical/CFL bounds.
    pub fn clamped(&self) -> Self {
        let c = |v: Option<f64>, lo: f64, hi: f64| v.filter(|x| x.is_finite()).map(|x| clamp(x, lo, hi));
        Self {
            name: self.name.clone(),
            base: self.base.map(|b| BodyMix::new(b.female, b.child)),
            f0_hz: c(self.f0_hz, 60.0, 340.0),
            accent: c(self.accent, 0.08, 0.45),
            rate: c(self.rate, 0.68, 1.45),
            pharynx_scale: c(self.pharynx_scale, 0.80, 1.25),
            oral_scale: c(self.oral_scale, 0.82, 1.22),
            trachea_scale: c(self.trachea_scale, 0.75, 1.35),
            nasal_scale: c(self.nasal_scale, 0.75, 1.35),
            vallecula_scale: c(self.vallecula_scale, 0.0, 2.50),
            sphenoid_scale: c(self.sphenoid_scale, 0.0, 2.50),
            nasal_coupling: c(self.nasal_coupling, 0.35, 1.80),
            pharynx_wall_r: c(self.pharynx_wall_r, 0.35, 2.40),
            oral_wall_r: c(self.oral_wall_r, 0.35, 2.40),
            wall_mass_scale: c(self.wall_mass_scale, 0.60, 1.60),
            thermal_loss_scale: c(self.thermal_loss_scale, 0.0, 2.50),
            lip_radiation: c(self.lip_radiation, 0.60, 2.40),
            trachea_rad: c(self.trachea_rad, 0.0, 0.50),
            larynx_offset: c(self.larynx_offset, -1.0, 1.0),
            epilarynx: c(self.epilarynx, 0.0, 1.0),
            root_offset: c(self.root_offset, -0.65, 0.65),
            velum_bias: c(self.velum_bias, 0.0, 0.25),
            jaw_offset: c(self.jaw_offset, -0.20, 0.25),
            lip_prot_offset: c(self.lip_prot_offset, -0.25, 0.35),
            pressure: c(self.pressure, 5.0, 10.5),
            tension: c(self.tension, 0.15, 0.85),
            brightness: c(self.brightness, 0.0, 0.80),
            breathiness: c(self.breathiness, 0.0, 0.35),
            roughness: c(self.roughness, 0.0, 0.35),
            oq_delta: c(self.oq_delta, -0.18, 0.18),
            chink_scale: c(self.chink_scale, 0.0, 1.50),
            zipper_wedge_ms: c(self.zipper_wedge_ms, 0.06, 0.55),
            return_fillet_ms: c(self.return_fillet_ms, 0.02, 0.24),
            skew2: c(self.skew2, 0.38, 0.92),
            mucosal_lag: c(self.mucosal_lag, -0.06, 0.08),
            sheen_scale: c(self.sheen_scale, 0.0, 2.20),
            tail_creak: c(self.tail_creak, 0.0, 0.70),
            mucosa_r: c(self.mucosa_r, 0.35, 2.40),
            mucosa_hz: c(self.mucosa_hz, 450.0, 950.0),
            pharynx_area_scale: c(self.pharynx_area_scale, 0.55, 1.75),
            oral_area_scale: c(self.oral_area_scale, 0.55, 1.75),
            lip_area_scale: c(self.lip_area_scale, 0.50, 1.85),
            dp_couple: c(self.dp_couple, 0.0, 1.50),
            onset_couple: c(self.onset_couple, 0.0, 1.50),
            f0_per_cm: c(self.f0_per_cm, 0.0, 1.20),
            oral_area_taper: c(self.oral_area_taper, -0.45, 0.45),
            tb_x_offset: c(self.tb_x_offset, -0.45, 0.45),
            tb_y_offset: c(self.tb_y_offset, -0.35, 0.35),
            fossa_scale: c(self.fossa_scale, 0.60, 1.60),
            fossa_area_scale: c(self.fossa_area_scale, 0.40, 2.00),
            jitter_floor: c(self.jitter_floor, 0.0, 0.015),
            shimmer_floor: c(self.shimmer_floor, 0.0, 0.12),
            glottal_noise_scale: c(self.glottal_noise_scale, 0.20, 3.00),
            posterior_gap: c(self.posterior_gap, 0.0, 0.10),
            source_drift: c(self.source_drift, 0.0, 0.14),
            effort_sharp: c(self.effort_sharp, 0.0, 1.00),
            effort_oq: c(self.effort_oq, -0.70, 0.0),
            open_aspiration: c(self.open_aspiration, 0.0, 2.0),
            sheen_band_scale: c(self.sheen_band_scale, 0.45, 1.65),
            f0_tilt_couple: c(self.f0_tilt_couple, -0.60, 1.20),
            return_jitter: c(self.return_jitter, 0.0, 0.35),
            tract_cos1: c(self.tract_cos1, -0.35, 0.35),
            tract_cos2: c(self.tract_cos2, -0.35, 0.35),
            tract_cos3: c(self.tract_cos3, -0.35, 0.35),
            tract_cos4: c(self.tract_cos4, -0.35, 0.35),
            tract_cos5: c(self.tract_cos5, -0.35, 0.35),
            tract_cos6: c(self.tract_cos6, -0.35, 0.35),
            tract_cos7: c(self.tract_cos7, -0.35, 0.35),
            tract_cos8: c(self.tract_cos8, -0.35, 0.35),
            lip_baffle: c(self.lip_baffle, 0.45, 2.20),
            thermal_hz: c(self.thermal_hz, 1100.0, 6500.0),
            open_asp_low: c(self.open_asp_low, 0.0, 2.50),
            vowel_tb_xx: c(self.vowel_tb_xx, 0.60, 1.40),
            vowel_tb_yy: c(self.vowel_tb_yy, 0.60, 1.40),
            vowel_tb_xy: c(self.vowel_tb_xy, -0.45, 0.45),
            vowel_tb_yx: c(self.vowel_tb_yx, -0.45, 0.45),
            vowel_tb_x_shift: c(self.vowel_tb_x_shift, -0.50, 0.50),
            vowel_tb_y_shift: c(self.vowel_tb_y_shift, -0.45, 0.45),
            vowel_jaw_scale: c(self.vowel_jaw_scale, 0.60, 1.45),
            vowel_jaw_shift: c(self.vowel_jaw_shift, -0.30, 0.30),
            vowel_lip_round: c(self.vowel_lip_round, 0.50, 1.50),
            vowel_root_shift: c(self.vowel_root_shift, -0.50, 0.50),
            rhotic_curl: c(self.rhotic_curl, 0.55, 1.45),
            f0_decl: c(self.f0_decl, 0.04, 0.36),
            vowel_dur_scale: c(self.vowel_dur_scale, 0.75, 1.35),
            end_breath: c(self.end_breath, 0.62, 1.05),
        }
    }

    /// Decode the 67 engine-side physical scalars from a flat NaN-patched slice (WASM C-ABI).
    pub fn from_wasm_slice(v: &[f64]) -> Self {
        let opt = |i: usize| v.get(i).copied().filter(|x| x.is_finite());
        Self {
            pharynx_scale: opt(0),
            oral_scale: opt(1),
            trachea_scale: opt(2),
            nasal_scale: opt(3),
            vallecula_scale: opt(4),
            sphenoid_scale: opt(5),
            nasal_coupling: opt(6),
            pharynx_wall_r: opt(7),
            oral_wall_r: opt(8),
            wall_mass_scale: opt(9),
            thermal_loss_scale: opt(10),
            lip_radiation: opt(11),
            trachea_rad: opt(12),
            larynx_offset: opt(13),
            epilarynx: opt(14),
            root_offset: opt(15),
            velum_bias: opt(16),
            jaw_offset: opt(17),
            lip_prot_offset: opt(18),
            pressure: opt(19),
            tension: opt(20),
            brightness: opt(21),
            breathiness: opt(22),
            roughness: opt(23),
            oq_delta: opt(24),
            chink_scale: opt(25),
            zipper_wedge_ms: opt(26),
            return_fillet_ms: opt(27),
            skew2: opt(28),
            mucosal_lag: opt(29),
            sheen_scale: opt(30),
            tail_creak: opt(31),
            mucosa_r: opt(32),
            mucosa_hz: opt(33),
            pharynx_area_scale: opt(34),
            oral_area_scale: opt(35),
            lip_area_scale: opt(36),
            dp_couple: opt(37),
            onset_couple: opt(38),
            f0_per_cm: opt(39),
            oral_area_taper: opt(40),
            tb_x_offset: opt(41),
            tb_y_offset: opt(42),
            fossa_scale: opt(43),
            fossa_area_scale: opt(44),
            jitter_floor: opt(45),
            shimmer_floor: opt(46),
            glottal_noise_scale: opt(47),
            posterior_gap: opt(48),
            source_drift: opt(49),
            effort_sharp: opt(50),
            effort_oq: opt(51),
            open_aspiration: opt(52),
            sheen_band_scale: opt(53),
            f0_tilt_couple: opt(54),
            return_jitter: opt(55),
            tract_cos1: opt(56),
            tract_cos2: opt(57),
            tract_cos3: opt(58),
            tract_cos4: opt(59),
            tract_cos5: opt(60),
            tract_cos6: opt(61),
            tract_cos7: opt(62),
            tract_cos8: opt(63),
            lip_baffle: opt(64),
            thermal_hz: opt(65),
            open_asp_low: opt(66),
            ..Default::default()
        }
    }

    /// Built-in hand-sculpted physical speaker presets for quick testing and UI demos.
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "baritone" => Some(Self {
                name: Some("Warm Baritone".into()),
                base: Some(BodyMix::MALE),
                f0_hz: Some(78.0),
                pharynx_scale: Some(1.09),
                oral_scale: Some(1.05),
                trachea_scale: Some(1.10),
                larynx_offset: Some(-0.45),
                root_offset: Some(-0.18),
                epilarynx: Some(0.72),
                trachea_rad: Some(0.26),
                pharynx_wall_r: Some(1.15),
                thermal_loss_scale: Some(1.15),
                zipper_wedge_ms: Some(0.28),
                return_fillet_ms: Some(0.11),
                skew2: Some(0.62),
                tail_creak: Some(0.42),
                ..Default::default()
            }),
            "crisp_tenor" => Some(Self {
                name: Some("Crisp Tenor".into()),
                base: Some(BodyMix::MALE),
                f0_hz: Some(118.0),
                pharynx_scale: Some(0.93),
                oral_scale: Some(0.95),
                larynx_offset: Some(0.28),
                epilarynx: Some(0.88),
                brightness: Some(0.32),
                zipper_wedge_ms: Some(0.19),
                return_fillet_ms: Some(0.075),
                skew2: Some(0.72),
                lip_radiation: Some(1.65),
                thermal_loss_scale: Some(0.80),
                ..Default::default()
            }),
            "warm_alto" => Some(Self {
                name: Some("Warm Alto".into()),
                base: Some(BodyMix::FEMALE),
                f0_hz: Some(152.0),
                pharynx_scale: Some(1.08),
                oral_scale: Some(1.04),
                larynx_offset: Some(-0.35),
                epilarynx: Some(0.72),
                pharynx_wall_r: Some(1.20),
                oral_wall_r: Some(1.15),
                trachea_rad: Some(0.24),
                zipper_wedge_ms: Some(0.28),
                return_fillet_ms: Some(0.11),
                oq_delta: Some(-0.03),
                sheen_scale: Some(0.65),
                ..Default::default()
            }),
            "breathy_soprano" => Some(Self {
                name: Some("Soft Breathy Soprano".into()),
                base: Some(BodyMix::FEMALE),
                f0_hz: Some(212.0),
                pharynx_scale: Some(0.92),
                oral_scale: Some(0.94),
                larynx_offset: Some(0.25),
                epilarynx: Some(0.65),
                breathiness: Some(0.14),
                chink_scale: Some(0.35),
                oq_delta: Some(0.05),
                zipper_wedge_ms: Some(0.30),
                return_fillet_ms: Some(0.12),
                skew2: Some(0.58),
                sheen_scale: Some(1.15),
                ..Default::default()
            }),
            "nasal_narrator" => Some(Self {
                name: Some("Bright Nasal Narrator".into()),
                base: Some(BodyMix::new(0.25, 0.0)),
                f0_hz: Some(106.0),
                pharynx_scale: Some(0.96),
                oral_scale: Some(0.98),
                nasal_coupling: Some(1.25),
                velum_bias: Some(0.07),
                epilarynx: Some(0.86),
                brightness: Some(0.30),
                skew2: Some(0.70),
                ..Default::default()
            }),
            _ => None,
        }
    }

    /// Names of all built-in presets.
    pub const PRESET_NAMES: &'static [&'static str] = &["baritone", "crisp_tenor", "warm_alto", "breathy_soprano", "nasal_narrator"];
}
