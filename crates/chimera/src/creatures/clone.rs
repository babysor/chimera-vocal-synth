//! Individual animal body & timbre cloning profile (`CreatureBodyProfile`) and its
//! zero-allocation, minimum-phase spectral filter (`CreatureTimbreFilter`).
//!
//! Strictly honours the engine contract (`docs/rust-engine.md`):
//! - Transcendental math ONLY via `crate::math`.
//! - Zero heap allocation during rendering.
//! - Unconditionally stable across 16–96 kHz sample rates (bands near/above Nyquist auto-bypass).
//! - Default profile is an exact identity no-op (bit-identical to uncloned creatures).

use crate::airway::network::tiny;
use crate::math::{PI, cos, js_max, js_min, pow, sin, sqrt};
use serde::{Deserialize, Serialize};

/// Six log-spaced biological acoustic bands (Hz) spanning large canine/mammal chest warmth through
/// feline hiss & songbird syrinx sheen.
pub const CREATURE_EQ_BANDS_HZ: [f64; 6] = [120.0, 350.0, 900.0, 2200.0, 4800.0, 8500.0];

const BRIGHTNESS_SHELF_HZ: f64 = 1800.0;

fn finite_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() { js_min(hi, js_max(lo, v)) } else { fallback }
}

/// Compact individual animal body/timbre overrides applied on top of any species simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CreatureBodyProfile {
    /// Physical airway tube-length scale (`1.0` = species default; `<1` smaller body/muzzle, `>1` larger).
    pub tract_scale: f64,
    /// Pitch register multiplier applied to `ParamRole::Pitch` parameters (`1.0` = species default).
    pub pitch_scale: f64,
    /// High-shelf spectral brightness tilt at 1.8 kHz in dB (`-6..+6`).
    pub brightness_db: f64,
    /// Additive bias on the species' texture/roughness parameter (`rough` / `drive` / `hiss`, `-0.5..+0.5`).
    pub roughness_bias: f64,
    /// Bounded 6-band minimum-phase EQ gains in dB (`-5..+5` per band).
    pub eq_gains_db: [f64; 6],
}

impl Default for CreatureBodyProfile {
    fn default() -> Self {
        Self {
            tract_scale: 1.0,
            pitch_scale: 1.0,
            brightness_db: 0.0,
            roughness_bias: 0.0,
            eq_gains_db: [0.0; 6],
        }
    }
}

impl CreatureBodyProfile {
    pub fn clamped(self) -> Self {
        let mut eq = [0.0; 6];
        for i in 0..6 {
            eq[i] = finite_clamp(self.eq_gains_db[i], -5.0, 5.0, 0.0);
        }
        Self {
            tract_scale: finite_clamp(self.tract_scale, 0.45, 1.65, 1.0),
            pitch_scale: finite_clamp(self.pitch_scale, 0.40, 2.50, 1.0),
            brightness_db: finite_clamp(self.brightness_db, -6.0, 6.0, 0.0),
            roughness_bias: finite_clamp(self.roughness_bias, -0.50, 0.50, 0.0),
            eq_gains_db: eq,
        }
    }

    pub fn is_default(&self) -> bool {
        (self.tract_scale - 1.0).abs() <= 1e-6
            && (self.pitch_scale - 1.0).abs() <= 1e-6
            && self.brightness_db.abs() <= 1e-3
            && self.roughness_bias.abs() <= 1e-6
            && self.eq_gains_db.iter().all(|g| g.abs() <= 1e-3)
    }
}

/// Which species parameter receives `roughness_bias` (if any).
/// Note: `cat` intentionally omits `hiss` here because `hiss` abducts the folds into unvoiced noise;
/// feline hiss is controlled explicitly via the call/performer `hiss` parameter.
pub fn roughness_param_key(species_id: &str) -> Option<&'static str> {
    match species_id {
        "wolf" => Some("rough"),
        "songbird" => Some("drive"),
        "seal" => Some("grit"),
        "alligator" => Some("rough"),
        "elk" => Some("rough"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    active: bool,
}

impl Default for Biquad {
    fn default() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0, active: false }
    }
}

impl Biquad {
    fn set_bypass(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.active = false;
    }

    /// RBJ peaking EQ; auto-bypasses if gain is tiny or frequency approaches Nyquist.
    fn set_peaking(&mut self, fs: f64, fc: f64, q: f64, gain_db: f64) {
        if gain_db.abs() < 0.05 || fc <= 10.0 || fc >= 0.42 * fs {
            self.set_bypass();
            return;
        }
        let a = pow(10.0, gain_db / 40.0);
        let w0 = (2.0 * PI * fc) / fs;
        let cos_w0 = cos(w0);
        let alpha = sin(w0) / (2.0 * q);
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
        self.active = true;
    }

    /// RBJ high-shelf filter; auto-bypasses if gain is tiny or frequency approaches Nyquist.
    fn set_high_shelf(&mut self, fs: f64, fc: f64, slope: f64, gain_db: f64) {
        if gain_db.abs() < 0.05 || fc <= 10.0 || fc >= 0.42 * fs {
            self.set_bypass();
            return;
        }
        let a = pow(10.0, gain_db / 40.0);
        let w0 = (2.0 * PI * fc) / fs;
        let cos_w0 = cos(w0);
        let sin_w0 = sin(w0);
        let alpha = (sin_w0 * 0.5) * sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0);
        let two_sqrt_a_alpha = 2.0 * sqrt(a) * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        let inv = 1.0 / a0;
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
        self.active = true;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        if !self.active {
            return x;
        }
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn flush_tiny(&mut self) {
        tiny(&mut self.z1);
        tiny(&mut self.z2);
    }
}

/// Zero-allocation cascaded minimum-phase timbre filter (6 peaking bands + 1 high shelf).
#[derive(Clone, Debug)]
pub struct CreatureTimbreFilter {
    fs: f64,
    bands: [Biquad; 6],
    shelf: Biquad,
    active: bool,
}

impl CreatureTimbreFilter {
    pub fn new(fs: f64) -> Self {
        Self {
            fs,
            bands: [Biquad::default(); 6],
            shelf: Biquad::default(),
            active: false,
        }
    }

    pub fn configure(&mut self, p: &CreatureBodyProfile) {
        let mut any = false;
        for i in 0..6 {
            self.bands[i].set_peaking(self.fs, CREATURE_EQ_BANDS_HZ[i], 1.35, p.eq_gains_db[i]);
            any |= self.bands[i].active;
        }
        self.shelf.set_high_shelf(self.fs, BRIGHTNESS_SHELF_HZ, 0.75, p.brightness_db);
        any |= self.shelf.active;
        self.active = any;
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    pub fn process(&mut self, mut x: f64) -> f64 {
        if !self.active {
            return x;
        }
        for b in &mut self.bands {
            x = b.process(x);
        }
        self.shelf.process(x)
    }

    pub fn flush_tiny(&mut self) {
        if !self.active {
            return;
        }
        for b in &mut self.bands {
            b.flush_tiny();
        }
        self.shelf.flush_tiny();
    }
}
