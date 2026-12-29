//! Pure-Physics 48-Section Time-Domain Kelly–Lochbaum 1D Acoustic Waveguide (`KlWaveguide48`)
//! and Biomimetic Articulatory Motor Cortex (`KlArticMotorWeights` / `CHKM0001`).
//!
//! Physics & Engine Contract:
//! - 100% causal sample-by-sample time-domain 1D traveling-wave scattering lattice (`P = 48`
//!   cylindrical air sections, `dx = c / (2 * 48 kHz) = 0.365 cm`), mathematically equivalent
//!   to the 1D Webster horn PDE with zero numerical dispersion up to Nyquist (`24 kHz`).
//! - Driven directly by Chimera's real physical Birkholz–Titze / Hertzian-contact vocal-fold
//!   glottal flow `U_g[n]` and glottal aperture `a_g[n]` + pitch-synchronous open-phase `Re²`
//!   glottal-jet turbulent aspiration + aerodynamic unvoiced constriction turbulence.
//! - Zero FFT, zero WOLA, zero audio-to-audio post-filter (`0 B`), zero render-time heap
//!   allocation, `crate::math`-only transcendentals, passive & BIBO-stable (`|k_m| <= 0.980`)
//!   across `16..96 kHz`, block-size invariant, and 100% zero-default bit-identical when unset.
//! - `KlArticMotorWeights` (`CHKM0001` INT8) runs ONCE at `plan()` time (off the audio thread)
//!   to predict smooth 5 ms physical vocal-tract Log-Area Ratios (`LAR_1..LAR_48`), physical
//!   excitation RMS (`log_g`), and periodic voicing fraction (`pf`) directly from the `Plan`.

use std::sync::Arc;

use crate::anatomy::human::BodyMix;
use crate::math::{PI, cos, exp, js_max, ln, sin, sqrt, tanh};
use crate::phonetics::Plan;
use crate::voice::artic_motor::{ARTIC_IN_DIM, ARTIC_VOCAB, extract_artic_features};

pub const KL_ORDER: usize = 48;
pub const KL_OUT_DIM: usize = 50; // 0..48: LAR_1..48, 48: log_g, 49: pf
pub const KL_SPEC_ERB: usize = 80;
pub const KL_SPEC_OUT_DIM: usize = KL_SPEC_ERB + 1; // 0..80: E_dB on ERB-80 [0..24 kHz], 80: pf logit
pub const KL_REF_FS: f64 = 48000.0;

/// Fixed 32-tap causal glottal-shape whitening FIR calibrated purely on Chimera's resting `d(Ug)/dt`
/// pulse autocorrelation (zero target speech!). Flattens Chimera's finite mucosal-return slope
/// across 80..6400 Hz before feeding the pre-emphasized Kelly–Lochbaum waveguide.
const FIR32_MALE: [f64; 33] = [
    1.0, -1.0510520714619591, 0.07247309275069624, -0.18452285461453277,
    -0.05977548380207744, 0.1152077548629118, 0.08351494679808141, 0.0634897821336949,
    -0.015862725719521385, -0.020654167531506687, -0.00040809082227439083, -0.06948367637665574,
    0.004120928715035847, 0.02936273426355521, 0.010101551656076152, 0.064994587036257,
    0.0191463405125544, -0.027767907044224983, -0.017028343057355674, -0.025777926838348036,
    -0.0010409858267659531, 0.010948734694468299, -0.0080316645671563, 0.002336435987138265,
    0.012705579328355183, -0.00021202541536629346, 0.016333225574207626, 0.003493824546603106,
    -0.004797511151906647, -0.013646543901095815, -0.016296125186807692, 0.001587050047215939,
    0.0094733125705993,
];

const FIR32_FEMALE: [f64; 33] = [
    1.0, -0.9554671958781688, -0.19306649445723842, -0.2020167983822654,
    0.08539395625946729, 0.25558042733743397, 0.03462138874232401, -0.023337630936592246,
    -0.02748922079028402, -0.033937089334610565, 0.03731708334965184, 0.026941350706786767,
    -0.015406187751356151, 0.04270089235406063, 0.048382162006993766, 0.0016579849397010532,
    -0.0625310107103423, -0.09129183997558925, -0.009769177491096863, 0.08637512918231116,
    0.05855296594333386, 0.012213883361161198, -0.018383189716497956, -0.041619787074516884,
    -0.015067022156091653, -0.02807387281354169, -0.020523426848340888, 0.027356449965812657,
    0.0241265503150573, 0.017222950350528524, -1.4700860111546634e-05, -0.018686136902226504,
    0.0014541278378635948,
];

#[inline]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[derive(Clone, Debug, Default)]
struct Biquad2 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad2 {
    fn butter_lp(fc: f64, fs: f64) -> Self {
        let w0 = 2.0 * PI * clamp_f64(fc, 20.0, 0.45 * fs) / fs;
        let cw = cos(w0);
        let sw = sin(w0);
        let alpha = sw / sqrt(2.0);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 - cw) * 0.5 / a0,
            b1: (1.0 - cw) / a0,
            b2: (1.0 - cw) * 0.5 / a0,
            a1: (-2.0 * cw) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butter_hp(fc: f64, fs: f64) -> Self {
        let w0 = 2.0 * PI * clamp_f64(fc, 20.0, 0.45 * fs) / fs;
        let cw = cos(w0);
        let sw = sin(w0);
        let alpha = sw / sqrt(2.0);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cw) * 0.5 / a0,
            b1: -(1.0 + cw) / a0,
            b2: (1.0 + cw) * 0.5 / a0,
            a1: (-2.0 * cw) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn low_shelf(fc: f64, gain_db: f64, fs: f64) -> Self {
        let a = exp(gain_db * (crate::math::ln(10.0) / 40.0));
        let w0 = 2.0 * PI * clamp_f64(fc, 20.0, 0.45 * fs) / fs;
        let cw = cos(w0);
        let sw = sin(w0);
        let alpha = sw / sqrt(2.0);
        let sq = 2.0 * sqrt(a) * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cw + sq;
        Self {
            b0: a * ((a + 1.0) - (a - 1.0) * cw + sq) / a0,
            b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cw) / a0,
            b2: a * ((a + 1.0) - (a - 1.0) * cw - sq) / a0,
            a1: -2.0 * ((a - 1.0) + (a + 1.0) * cw) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cw - sq) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Zero-allocation causal sample-by-sample 48-section Kelly–Lochbaum 1D Acoustic Waveguide Solver.
#[derive(Clone, Debug)]
pub struct KlWaveguide48 {
    fs_out: f64,
    is_female: bool,
    b: [f64; KL_ORDER],
    y_prev: f64,
    ug_prev: f64,
    fir_buf: [f64; 33],
    fir_pos: usize,
    hp_ev: Biquad2,
    ls_ev: Biquad2,
    lp_ev: Biquad2,
    lp_gn: Biquad2,
    hp_out: Biquad2,
    ap1_z: f64,
    ap2_z: f64,
    ev_var: f64,
    ev_peak: f64,
    ag_env: f64,
    rng: u64,
    rate_phase: f64,
    prev_out: f64,
    cur_out: f64,
    sample_idx: u64,
}

impl KlWaveguide48 {
    pub fn new(fs_out: f64, is_female: bool) -> Self {
        let mut s = Self {
            fs_out: js_max(8000.0, fs_out),
            is_female,
            b: [0.0; KL_ORDER],
            y_prev: 0.0,
            ug_prev: 0.0,
            fir_buf: [0.0; 33],
            fir_pos: 0,
            hp_ev: Biquad2::butter_hp(65.0, KL_REF_FS),
            ls_ev: Biquad2::low_shelf(if is_female { 380.0 } else { 320.0 }, if is_female { -2.6 } else { -2.0 }, KL_REF_FS),
            lp_ev: Biquad2::butter_lp(if is_female { 3400.0 } else { 2800.0 }, KL_REF_FS),
            lp_gn: Biquad2::butter_lp(if is_female { 3400.0 } else { 2800.0 }, KL_REF_FS),
            hp_out: Biquad2::butter_hp(75.0, KL_REF_FS),
            ap1_z: 0.0,
            ap2_z: 0.0,
            ev_var: 1e-4,
            ev_peak: 1e-2,
            ag_env: 1e-4,
            rng: 0x9E37_79B9_7F4A_7C15u64,
            rate_phase: 0.0,
            prev_out: 0.0,
            cur_out: 0.0,
            sample_idx: 0,
        };
        s.reset(is_female);
        s
    }

    pub fn reset(&mut self, is_female: bool) {
        self.is_female = is_female;
        self.b = [0.0; KL_ORDER];
        self.y_prev = 0.0;
        self.ug_prev = 0.0;
        self.fir_buf = [0.0; 33];
        self.fir_pos = 0;
        self.hp_ev = Biquad2::butter_hp(65.0, KL_REF_FS);
        self.ls_ev = Biquad2::low_shelf(if is_female { 380.0 } else { 320.0 }, if is_female { -2.6 } else { -2.0 }, KL_REF_FS);
        let fc = if is_female { 3400.0 } else { 2800.0 };
        self.lp_ev = Biquad2::butter_lp(fc, KL_REF_FS);
        self.lp_gn = Biquad2::butter_lp(fc, KL_REF_FS);
        self.hp_out = Biquad2::butter_hp(75.0, KL_REF_FS);
        self.ap1_z = 0.0;
        self.ap2_z = 0.0;
        self.ev_var = 1e-4;
        self.ev_peak = 1e-2;
        self.ag_env = 1e-4;
        self.rng = if is_female { 0xD1B5_4A32_D192_ED03u64 } else { 0x9E37_79B9_7F4A_7C15u64 };
        self.rate_phase = 0.0;
        self.prev_out = 0.0;
        self.cur_out = 0.0;
        self.sample_idx = 0;
    }

    #[inline]
    fn next_gauss(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..4 {
            let mut x = self.rng;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.rng = x;
            let u = ((x.wrapping_mul(2685821657736338717u64)) >> 11) as f64 * (1.0 / 9007199254740992.0);
            s += u - 0.5;
        }
        s * 1.7320508075688772
    }

    /// Single 48 kHz internal physical waveguide tick (zero heap allocation).
    #[inline]
    fn tick_48k(&mut self, ug: f64, ag: f64, t_s: f64, track: &[[f64; KL_OUT_DIM]], hop_s: f64, active_voicing: f64, gate: f64) -> f64 {
        let last = track.len() - 1;
        let pos = clamp_f64(t_s / hop_s, 0.0, last as f64);
        let f0 = pos as usize;
        let f1 = if f0 < last { f0 + 1 } else { last };
        let u = pos - f0 as f64;
        let a_fr = &track[f0];
        let b_fr = &track[f1];

        // 1. Source-calibrated forward glottal excitation from Chimera's real Ug[n] & ag[n]
        let d1 = ug - 0.99 * self.ug_prev;
        self.ug_prev = ug;
        self.fir_buf[self.fir_pos] = d1;
        let fir = if self.is_female { &FIR32_FEMALE } else { &FIR32_MALE };
        let mut ev = 0.0;
        let mut idx = self.fir_pos;
        for &c in fir {
            ev += c * self.fir_buf[idx];
            idx = if idx == 0 { 32 } else { idx - 1 };
        }
        self.fir_pos = if self.fir_pos == 32 { 0 } else { self.fir_pos + 1 };

        ev = self.hp_ev.step(ev);
        ev = self.ls_ev.step(ev);
        // Gentle 2-stage causal allpass glottal-wall phase dispersion
        let y1 = -0.34 * ev + self.ap1_z;
        self.ap1_z = ev + 0.34 * y1;
        let y2 = 0.22 * y1 + self.ap2_z;
        self.ap2_z = y1 - 0.22 * y2;
        ev = y2;

        // Causal 25 ms RMS tracker + slow adaptive peak reference (zero lookahead!)
        const ALPHA_R: f64 = 1.0 / (0.025 * 48000.0);
        const ALPHA_PK: f64 = 1.0 / (0.400 * 48000.0);
        self.ev_var += ALPHA_R * (ev * ev - self.ev_var);
        let ev_rms = sqrt(js_max(self.ev_var, 1e-12));
        if ev_rms > self.ev_peak {
            self.ev_peak += 0.01 * (ev_rms - self.ev_peak);
        } else {
            self.ev_peak += ALPHA_PK * (ev_rms - self.ev_peak);
        }
        let floor_e = 0.07 * js_max(self.ev_peak, 1e-4);
        let ev_u = ev / sqrt(self.ev_var + floor_e * floor_e);

        let scale_lo = if self.is_female { 0.52 } else { 0.58 };
        let scale_hi = if self.is_female { 1.04 } else { 0.94 };
        let ev_lo_raw = self.lp_ev.step(ev_u);
        let ev_lo = ev_lo_raw * scale_lo;
        let ev_hi = (ev_u - ev_lo_raw) * scale_hi;

        let gn = self.next_gauss();
        let gn_lo = self.lp_gn.step(gn);
        let gn_hi = gn - gn_lo;

        // Pitch-synchronous open-phase glottal-jet Re^2 turbulent aspiration
        let ag_pos = js_max(0.0, ag);
        self.ag_env += ALPHA_R * (ag_pos - self.ag_env);
        let open_w = clamp_f64(ag_pos / (js_max(self.ag_env, 1e-6) * 2.2), 0.0, 1.0);
        let jet_mod = 0.72 + 0.56 * open_w;

        let asp_lo = if self.is_female { 0.12 } else { 0.10 };
        let coh_hi = if self.is_female { 0.45 } else { 0.50 };
        let voiced_exc = (sqrt(1.0 - asp_lo * asp_lo) * ev_lo + asp_lo * gn_lo)
            + (coh_hi * ev_hi + sqrt(1.0 - coh_hi * coh_hi) * gn_hi * jet_mod);

        // Smooth voicing blend: predicted pf(t) gated by actual physical glottal oscillation!
        let pf = clamp_f64((1.0 - u) * a_fr[49] + u * b_fr[49], 0.0, 0.96);
        let osc_w = clamp_f64((ev_rms / js_max(self.ev_peak, 1e-4) - 0.04) / 0.16, 0.0, 1.0);
        let vo_gate = js_max(osc_w, clamp_f64(active_voicing, 0.0, 1.0));
        let vw = clamp_f64(pf * vo_gate, 0.0, 0.96);
        let nw = sqrt(js_max(0.0, 1.0 - vw * vw));
        let exc = vw * voiced_exc + nw * gn;

        // 2. Exact 48-Section Causal Kelly–Lochbaum 1D Acoustic Waveguide Lattice
        let log_g = clamp_f64((1.0 - u) * a_fr[48] + u * b_fr[48], -14.0, 0.5);
        // Physical lung-pressure gating: zero lung pressure -> silent airway (eliminates pause hiss!)
        let gate_w = clamp_f64(gate, 0.0, 1.0);
        let g = exp(log_g) * gate_w;
        let mut f = exc * g;
        for m in (0..KL_ORDER).rev() {
            let lar = clamp_f64((1.0 - u) * a_fr[m] + u * b_fr[m], -4.2, 4.2);
            let km = tanh(0.5 * lar);
            f -= km * self.b[m];
            if m + 1 < KL_ORDER {
                self.b[m + 1] = self.b[m] + km * f;
            }
        }
        self.b[0] = f;
        // Physical lip-radiation integration (0.97) + 75 Hz acoustic radiation HPF (no sub-bass rumble)
        let y_int = f + 0.97 * self.y_prev;
        self.y_prev = y_int;
        let y = self.hp_out.step(y_int);
        if y.is_finite() { clamp_f64(y, -4.0, 4.0) } else { 0.0 }
    }

    /// Step one output sample at `fs_out` (`16..96 kHz` safe, 1:1 exact at `48 kHz`, zero alloc).
    #[inline]
    pub fn step(&mut self, ug: f64, ag: f64, t_s: f64, track: &[[f64; KL_OUT_DIM]], hop_s: f64, active_voicing: f64, gate: f64) -> f64 {
        if track.is_empty() {
            return 0.0;
        }
        if (self.fs_out - KL_REF_FS).abs() < 1.0 {
            let t_now = self.sample_idx as f64 / KL_REF_FS;
            self.sample_idx = self.sample_idx.wrapping_add(1);
            return self.tick_48k(ug, ag, t_now, track, hop_s, active_voicing, gate);
        }
        // Sample-rate adaptive stepping for 16..96 kHz (strictly passive & bounded)
        let ratio = KL_REF_FS / self.fs_out;
        self.rate_phase += ratio;
        let mut acc = 0.0;
        let mut n_ticks = 0usize;
        while self.rate_phase >= 1.0 {
            self.rate_phase -= 1.0;
            self.prev_out = self.cur_out;
            self.cur_out = self.tick_48k(ug, ag, t_s, track, hop_s, active_voicing, gate);
            acc += self.cur_out;
            n_ticks += 1;
        }
        if n_ticks > 1 {
            acc / n_ticks as f64
        } else {
            self.prev_out + self.rate_phase * (self.cur_out - self.prev_out)
        }
    }

    pub fn flush_tiny(&mut self) {
        for v in &mut self.b {
            crate::airway::network::tiny(v);
        }
        for bq in [&mut self.hp_ev, &mut self.ls_ev, &mut self.lp_ev, &mut self.lp_gn, &mut self.hp_out] {
            crate::airway::network::tiny(&mut bq.z1);
            crate::airway::network::tiny(&mut bq.z2);
        }
        crate::airway::network::tiny(&mut self.y_prev);
        crate::airway::network::tiny(&mut self.ap1_z);
        crate::airway::network::tiny(&mut self.ap2_z);
    }

    pub fn denormal_states(&self) -> usize {
        use crate::airway::network::is_denormal;
        let bq_d: usize = [&self.hp_ev, &self.ls_ev, &self.lp_ev, &self.lp_gn, &self.hp_out]
            .iter()
            .map(|bq| usize::from(is_denormal(bq.z1)) + usize::from(is_denormal(bq.z2)))
            .sum();
        self.b.iter().filter(|v| is_denormal(**v)).count()
            + bq_d
            + [self.y_prev, self.ap1_z, self.ap2_z].iter().filter(|v| is_denormal(**v)).count()
    }
}

// ---------- Pure-Rust INT8 Biomimetic KlArticMotorWeights (`CHKM0001`) ----------

#[derive(Clone, Debug)]
struct QLinear {
    out_dim: usize,
    in_dim: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl QLinear {
    #[inline]
    fn matvec(&self, x: &[f32], y: &mut [f32]) {
        for r in 0..self.out_dim {
            let row = &self.q[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for c in 0..self.in_dim {
                acc += row[c] as f32 * x[c];
            }
            y[r] = acc * self.scale[r] + self.bias[r];
        }
    }
}

#[derive(Clone, Debug)]
struct LayerNormW {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNormW {
    #[inline]
    fn apply(&self, x: &[f32], y: &mut [f32]) {
        let d = self.w.len();
        let inv = 1.0 / d as f32;
        let mut mean = 0.0f32;
        for &v in &x[..d] {
            mean += v;
        }
        mean *= inv;
        let mut var = 0.0f32;
        for &v in &x[..d] {
            let df = v - mean;
            var += df * df;
        }
        let inv_std = 1.0 / sqrt((var * inv) as f64 + 1e-5) as f32;
        for i in 0..d {
            y[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
    }
}

#[derive(Clone, Debug)]
struct ConvNeXtBlock {
    kernel: usize,
    dilation: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln: LayerNormW,
    pw1: QLinear,
    pw2: QLinear,
    gamma: Vec<f32>,
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    let xf = x as f64;
    let c = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf);
    (0.5 * xf * (1.0 + tanh(c))) as f32
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + exp(-clamp_f64(x, -30.0, 30.0)))
}

#[derive(Clone, Debug)]
struct SpecToKlTable {
    lo_idx: Vec<usize>,
    frac: Vec<f64>,
    cos_mat: Vec<f64>, // (KL_ORDER + 1) * N_BINS
}

impl SpecToKlTable {
    const NFFT: usize = 1024;
    const N_BINS: usize = Self::NFFT / 2 + 1; // 513

    fn new() -> Self {
        let ln10 = ln(10.0);
        let e_hi = 21.4 * (ln(1.0 + 0.00437 * 24000.0) / ln10);
        let mut fg = [0.0f64; KL_SPEC_ERB];
        for i in 0..KL_SPEC_ERB {
            let e = e_hi * (i as f64) / ((KL_SPEC_ERB - 1) as f64);
            fg[i] = (exp(e * ln10 / 21.4) - 1.0) / 0.00437;
        }
        fg[0] = 0.0;
        fg[KL_SPEC_ERB - 1] = 24000.0;

        let mut lo_idx = Vec::with_capacity(Self::N_BINS);
        let mut frac = Vec::with_capacity(Self::N_BINS);
        let mut seg = 0usize;
        for k in 0..Self::N_BINS {
            let f = 24000.0 * (k as f64) / ((Self::N_BINS - 1) as f64);
            while seg + 2 < KL_SPEC_ERB && fg[seg + 1] < f {
                seg += 1;
            }
            let denom = js_max(1e-9, fg[seg + 1] - fg[seg]);
            let u = clamp_f64((f - fg[seg]) / denom, 0.0, 1.0);
            lo_idx.push(seg);
            frac.push(u);
        }

        let mut cos_mat = Vec::with_capacity((KL_ORDER + 1) * Self::N_BINS);
        for m in 0..=KL_ORDER {
            for k in 0..Self::N_BINS {
                let wk = if k == 0 || k + 1 == Self::N_BINS {
                    1.0 / Self::NFFT as f64
                } else {
                    2.0 / Self::NFFT as f64
                };
                cos_mat.push(wk * cos(2.0 * PI * (m as f64) * (k as f64) / Self::NFFT as f64));
            }
        }
        Self { lo_idx, frac, cos_mat }
    }

    /// Deterministic Wiener–Khinchin cosine transform + 48-step Levinson–Durbin:
    /// guarantees 100% passive `|k_m| <= 0.980` and exact matched residual energy `log_g = 0.5 * ln(e_48)`.
    fn convert_frame(&self, e_db: &[f64; KL_SPEC_ERB], out: &mut [f64; KL_OUT_DIM]) {
        let ln10_10 = ln(10.0) / 10.0;
        let mut p_fft = [0.0f64; Self::N_BINS];
        for k in 0..Self::N_BINS {
            let lo = self.lo_idx[k];
            let u = self.frac[k];
            let db = clamp_f64((1.0 - u) * e_db[lo] + u * e_db[lo + 1], -140.0, 40.0);
            p_fft[k] = exp(db * ln10_10);
        }
        let mut r = [0.0f64; KL_ORDER + 1];
        for m in 0..=KL_ORDER {
            let row = &self.cos_mat[m * Self::N_BINS..(m + 1) * Self::N_BINS];
            let mut acc = 0.0;
            for k in 0..Self::N_BINS {
                acc += row[k] * p_fft[k];
            }
            r[m] = acc;
        }
        r[0] = js_max(r[0], 1e-16) * 1.00005;

        let mut a = [0.0f64; KL_ORDER + 1];
        let mut a_prev = [0.0f64; KL_ORDER + 1];
        a[0] = 1.0;
        let mut e = r[0];
        for m in 1..=KL_ORDER {
            let mut acc = 0.0;
            for j in 0..m {
                acc += a[j] * r[m - j];
            }
            let km = clamp_f64(-acc / js_max(e, 1e-16), -0.980, 0.980);
            a_prev[1..m].copy_from_slice(&a[1..m]);
            for j in 1..m {
                a[j] = a_prev[j] + km * a_prev[m - j];
            }
            a[m] = km;
            e = js_max(e * (1.0 - km * km), 1e-16);
            out[m - 1] = ln((1.0 + km) / (1.0 - km));
        }
        out[48] = clamp_f64(0.5 * ln(e), -14.0, 0.5);
    }
}

#[derive(Clone, Debug)]
pub struct KlArticMotorWeights {
    pub d_model: usize,
    pub hidden: usize,
    pub hop_s: f64,
    spec_table: Option<SpecToKlTable>,
    in_mean: [f32; ARTIC_IN_DIM],
    in_inv_std: [f32; ARTIC_IN_DIM],
    spk_male: Vec<f32>,
    spk_female: Vec<f32>,
    stem: QLinear,
    ipa_emb: Vec<f32>,
    stem_ln: LayerNormW,
    blocks: Vec<ConvNeXtBlock>,
    head_ln: LayerNormW,
    head: QLinear,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.data.len() {
            return Err("CHKM0001 truncated u32".into());
        }
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.pos + n * 4 > self.data.len() {
            return Err("CHKM0001 truncated f32 vec".into());
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap()));
            self.pos += 4;
        }
        Ok(out)
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        if self.pos + n > self.data.len() {
            return Err("CHKM0001 truncated i8 vec".into());
        }
        let out = self.data[self.pos..self.pos + n].iter().map(|&b| b as i8).collect();
        self.pos += n;
        Ok(out)
    }
    fn qlinear(&mut self, out_dim: usize, in_dim: usize) -> Result<QLinear, String> {
        let q = self.i8_vec(out_dim * in_dim)?;
        let scale = self.f32_vec(out_dim)?;
        let bias = self.f32_vec(out_dim)?;
        Ok(QLinear { out_dim, in_dim, q, scale, bias })
    }
    fn ln(&mut self, d: usize) -> Result<LayerNormW, String> {
        let w = self.f32_vec(d)?;
        let b = self.f32_vec(d)?;
        Ok(LayerNormW { w, b })
    }
}

impl KlArticMotorWeights {
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        if bytes.len() < 36 {
            return Err("CHKM truncated header".into());
        }
        let is_spec = if &bytes[0..8] == b"CHKM0001" {
            false
        } else if &bytes[0..8] == b"CHKM0002" {
            true
        } else {
            return Err("invalid CHKM0001/CHKM0002 magic".into());
        };
        let mut r = Reader { data: bytes, pos: 8 };
        let d_model = r.u32()? as usize;
        let hidden = r.u32()? as usize;
        let n_blocks = r.u32()? as usize;
        let in_dim = r.u32()? as usize;
        let out_dim = r.u32()? as usize;
        let vocab = r.u32()? as usize;
        let hop_ms = r.f32()? as f64;
        let expect_out = if is_spec { KL_SPEC_OUT_DIM } else { KL_OUT_DIM };
        if in_dim != ARTIC_IN_DIM || out_dim != expect_out || vocab != ARTIC_VOCAB {
            return Err(format!("CHKM dim mismatch: in={in_dim} out={out_dim} (expected {expect_out}) vocab={vocab}"));
        }
        let m_vec = r.f32_vec(ARTIC_IN_DIM)?;
        let s_vec = r.f32_vec(ARTIC_IN_DIM)?;
        let mut in_mean = [0.0f32; ARTIC_IN_DIM];
        let mut in_inv_std = [1.0f32; ARTIC_IN_DIM];
        in_mean.copy_from_slice(&m_vec);
        in_inv_std.copy_from_slice(&s_vec);
        let spk_male = r.f32_vec(d_model)?;
        let spk_female = r.f32_vec(d_model)?;
        let stem = r.qlinear(d_model, ARTIC_IN_DIM)?;
        let ipa_emb = r.f32_vec(ARTIC_VOCAB * d_model)?;
        let stem_ln = r.ln(d_model)?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let kernel = r.u32()? as usize;
            let dilation = r.u32()? as usize;
            let dw_w = r.f32_vec(d_model * kernel)?;
            let dw_b = r.f32_vec(d_model)?;
            let ln = r.ln(d_model)?;
            let pw1 = r.qlinear(hidden, d_model)?;
            let pw2 = r.qlinear(d_model, hidden)?;
            let gamma = r.f32_vec(d_model)?;
            blocks.push(ConvNeXtBlock { kernel, dilation, dw_w, dw_b, ln, pw1, pw2, gamma });
        }
        let head_ln = r.ln(d_model)?;
        let head = r.qlinear(expect_out, d_model)?;
        Ok(Arc::new(Self {
            d_model,
            hidden,
            hop_s: clamp_f64(hop_ms * 1e-3, 0.001, 0.050),
            spec_table: if is_spec { Some(SpecToKlTable::new()) } else { None },
            in_mean,
            in_inv_std,
            spk_male,
            spk_female,
            stem,
            ipa_emb,
            stem_ln,
            blocks,
            head_ln,
            head,
        }))
    }

    pub fn predict(&self, feats: &[[f32; ARTIC_IN_DIM]], ipa_ids: &[u8], is_female: bool) -> Vec<[f64; KL_OUT_DIM]> {
        let t_len = feats.len().min(ipa_ids.len());
        if t_len == 0 {
            return Vec::new();
        }
        let d = self.d_model;
        let spk = if is_female { &self.spk_female } else { &self.spk_male };
        let mut x = vec![0.0f32; t_len * d];
        let mut x_in = [0.0f32; ARTIC_IN_DIM];
        let mut tmp_d = vec![0.0f32; d];

        for t in 0..t_len {
            for c in 0..ARTIC_IN_DIM {
                x_in[c] = (feats[t][c] - self.in_mean[c]) * self.in_inv_std[c];
            }
            self.stem.matvec(&x_in, &mut tmp_d);
            let id = (ipa_ids[t] as usize).min(ARTIC_VOCAB - 1);
            let emb = &self.ipa_emb[id * d..(id + 1) * d];
            for c in 0..d {
                tmp_d[c] += emb[c] + spk[c];
            }
            self.stem_ln.apply(&tmp_d, &mut x[t * d..(t + 1) * d]);
        }

        let mut dw_out = vec![0.0f32; t_len * d];
        let mut h_buf = vec![0.0f32; self.hidden];
        let mut o_buf = vec![0.0f32; d];
        for blk in &self.blocks {
            let half = (blk.kernel / 2) as isize;
            let dil = blk.dilation as isize;
            for t in 0..t_len {
                let dst = &mut dw_out[t * d..(t + 1) * d];
                dst.copy_from_slice(&blk.dw_b);
                for k in 0..blk.kernel {
                    let src_t = t as isize + (k as isize - half) * dil;
                    if src_t < 0 || src_t >= t_len as isize {
                        continue;
                    }
                    let src = &x[src_t as usize * d..(src_t as usize + 1) * d];
                    for c in 0..d {
                        dst[c] += src[c] * blk.dw_w[c * blk.kernel + k];
                    }
                }
            }
            for t in 0..t_len {
                blk.ln.apply(&dw_out[t * d..(t + 1) * d], &mut tmp_d);
                blk.pw1.matvec(&tmp_d, &mut h_buf);
                for v in &mut h_buf {
                    *v = gelu_f32(*v);
                }
                blk.pw2.matvec(&h_buf, &mut o_buf);
                let dst = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += blk.gamma[c] * o_buf[c];
                }
            }
        }

        if let Some(table) = self.spec_table.as_ref() {
            let mut out = vec![[0.0f64; KL_OUT_DIM]; t_len];
            let mut y_spec = [0.0f32; KL_SPEC_OUT_DIM];
            let mut e_db = [0.0f64; KL_SPEC_ERB];
            for t in 0..t_len {
                self.head_ln.apply(&x[t * d..(t + 1) * d], &mut tmp_d);
                self.head.matvec(&tmp_d, &mut y_spec);
                for b in 0..KL_SPEC_ERB {
                    e_db[b] = clamp_f64(y_spec[b] as f64, -135.0, 25.0);
                }
                table.convert_frame(&e_db, &mut out[t]);
                out[t][49] = sigmoid_f64(y_spec[KL_SPEC_ERB] as f64) * 0.96;
                if ipa_ids[t] == 0 && feats[t][1] < 0.05 {
                    out[t][48] = -14.0;
                    out[t][49] = 0.0;
                }
            }
            return out;
        }

        let mut raw = vec![[0.0f64; KL_OUT_DIM]; t_len];
        let mut y_out = [0.0f32; KL_OUT_DIM];
        for t in 0..t_len {
            self.head_ln.apply(&x[t * d..(t + 1) * d], &mut tmp_d);
            self.head.matvec(&tmp_d, &mut y_out);
            for m in 0..KL_ORDER {
                raw[t][m] = clamp_f64(y_out[m] as f64, -4.2, 4.2);
            }
            raw[t][48] = clamp_f64(y_out[48] as f64, -14.0, 0.5);
            raw[t][49] = sigmoid_f64(y_out[49] as f64) * 0.96;
        }

        if t_len >= 3 {
            let mut sm = raw.clone();
            for t in 0..t_len {
                let p = if t > 0 { t - 1 } else { 0 };
                let n = if t + 1 < t_len { t + 1 } else { t_len - 1 };
                // Smooth vocal-tract geometry (LAR 0..48) while keeping log_g & pf sharp for plosive bursts!
                for c in 0..KL_ORDER {
                    sm[t][c] = 0.25 * raw[p][c] + 0.50 * raw[t][c] + 0.25 * raw[n][c];
                }
            }
            return sm;
        }
        raw
    }

    pub fn predict_from_plan(&self, plan: &Plan, tail: f64, mix: BodyMix, base_f0: f64) -> Vec<[f64; KL_OUT_DIM]> {
        let (feats, ids) = extract_artic_features(plan, tail, mix, base_f0, self.hop_s);
        let is_female = mix.female >= 0.5 || base_f0 > 145.0;
        self.predict(&feats, &ids, is_female)
    }
}
