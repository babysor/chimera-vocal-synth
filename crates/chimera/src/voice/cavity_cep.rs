//! Hard-guarded pure-physics zero-text dual-rate minimum-phase compensator (`CHCP0001`).
//!
//! Designed under strict Route B guardrails to eliminate high-rate WOLA chatter, Female harmonic
//! chasing, and broadband AM wobble while preserving 100% of CHIMERA's 1D FDTD waveform & phase:
//! 1. ZERO text, phoneme, prosody, or emotion conditioning (`n_text_ch = 0`, `n_emo_ch = 0`,
//!    `set_text_spans()` unconditionally ignored).
//! 2. Harmonic-blind smooth transfer basis: either real-cepstrum `c[0..=L]` (`L <= 144`,
//!    `<= 3.0 ms` @ 48 kHz, strictly below Female pitch period `T0 ≈ 4.5–5.5 ms`) with **1-FFT exact
//!    causal minimum-phase** synthesis, OR Glasberg–Moore ERB bands (`16..=80`).
//! 3. Dual-rate temporal smoothing separating slow bounded broadband gain `c0` (`tau_c0_s`,
//!    `c0_max_db`) from crisp spectral shape (`tau_shape_s`, `max_db <= 24.0 dB`).
//! 4. ZERO neural vocoder, zero neural noise, zero phase dispersion (`n_noise = 0, n_phase = 0`).
//! 5. Cache-resident `QLinearI8` (AVX2/SSE2/WASM-SIMD128), zero heap alloc during `step()`,
//!    block-size invariant, `crate::math` only, stable across `16..=96 kHz`.

use super::cavity_v5::{GruWeightsI8, QLinearI8, gru_step_i8};
use super::{CausalDwState, LayerNorm, Reader, sigmoid_f32, silu_f32, tanh_f32};
use crate::analysis::fft::Fft;
use crate::math::{PI, cos, exp, js_round, log10, pow, sin};

pub const CAVITY_MAGIC_CEP: &[u8; 8] = b"CHCP0001";
pub const CEP_DOF_CEP: u8 = 0;
pub const CEP_DOF_ERB: u8 = 1;
pub const CEP_MAX_ORDER: usize = 144;
pub const CEP_MAX_ERB_OUT: usize = 80;
pub const CEP_MAX_DB_LIMIT: f32 = 24.0;
pub const CEP_MAX_C0_DB_LIMIT: f32 = 12.0;
pub const CEP_MAX_LOOKAHEAD_HOPS: usize = 48;
const CEP_EMA_TAU_S: f64 = 0.60;
const DB_TO_LN: f64 = 0.11512925464970229; // ln(10) / 20

#[inline]
fn hz_to_erb(f: f64) -> f64 {
    21.4 * log10(0.00437 * f.max(0.0) + 1.0)
}

#[inline]
fn erb_to_hz(e: f64) -> f64 {
    (pow(10.0, e / 21.4) - 1.0) / 0.00437
}

fn build_erb_basis(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    let e_lo = hz_to_erb(f_lo.max(20.0));
    let e_hi = hz_to_erb(f_hi.max(f_lo + 10.0));
    let mut centers = vec![0.0f64; n_bands];
    let mut e_centers = vec![0.0f64; n_bands];
    for b in 0..n_bands {
        let frac = (b as f64) / ((n_bands - 1).max(1) as f64);
        let ec = e_lo + frac * (e_hi - e_lo);
        e_centers[b] = ec;
        centers[b] = erb_to_hz(ec);
    }
    let mut w = vec![0.0f64; n_bands * n_bins];
    let hi_taper_end = (f_hi + 3000.0).min(fs_out * 0.49);
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        if f <= centers[0] {
            w[fi] = 1.0;
        } else if f >= centers[n_bands - 1] {
            let v = if hi_taper_end > f_hi + 10.0 && f < hi_taper_end {
                0.5 * (1.0 + cos(PI * (f - f_hi) / (hi_taper_end - f_hi)))
            } else {
                0.0
            };
            w[(n_bands - 1) * n_bins + fi] = v;
        } else {
            let ef = hz_to_erb(f);
            let mut idx = 0usize;
            while idx + 1 < n_bands - 1 && e_centers[idx + 1] < ef {
                idx += 1;
            }
            let t = (ef - e_centers[idx]) / (e_centers[idx + 1] - e_centers[idx]).max(1e-9);
            w[idx * n_bins + fi] = 1.0 - t;
            w[(idx + 1) * n_bins + fi] = t;
        }
    }
    w
}

fn build_erb_ana(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    let mut w = build_erb_basis(n_bands, n_bins, fs_out, n_fft, f_lo, f_hi);
    let ana_max_f = (f_hi + 400.0).min(fs_out * 0.49);
    for b in 0..n_bands {
        let row = &mut w[b * n_bins..(b + 1) * n_bins];
        let mut s = 0.0;
        for fi in 0..n_bins {
            let f = (fi as f64) * fs_out / (n_fft as f64);
            if f > ana_max_f {
                row[fi] = 0.0;
            } else {
                s += row[fi];
            }
        }
        if s > 1e-8 {
            let inv = 1.0 / s;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    w
}

#[derive(Clone, Debug)]
struct CausalDwBlockI8 {
    dil: usize,
    k_size: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln: LayerNorm,
    pw1: QLinearI8,
    pw2: QLinearI8,
}

#[derive(Clone, Debug)]
pub(crate) struct ChcpWeights {
    pub dof_mode: u8,
    pub n_feat_erb: usize,
    pub n_dof: usize,
    pub n_out: usize,
    pub n_phys_ch: usize,
    pub d: usize,
    pub lookahead_hops: usize,
    pub hop_ms: f32,
    pub max_db: f32,
    pub c0_max_db: f32,
    pub tau_c0_s: f32,
    pub tau_shape_s: f32,
    pub band_f_lo: f32,
    pub band_f_hi: f32,
    inp: QLinearI8,
    blocks: Vec<CausalDwBlockI8>,
    gru: Option<GruWeightsI8>,
    out_ln: LayerNorm,
    out: QLinearI8,
}

impl ChcpWeights {
    pub fn parse_after_magic(r: &mut Reader<'_>) -> Result<Self, String> {
        let dof_mode = r.take(1)?[0];
        let use_gru_byte = r.take(1)?[0];
        if dof_mode != CEP_DOF_CEP && dof_mode != CEP_DOF_ERB {
            return Err(format!("CHCP0001 invalid dof_mode={dof_mode}"));
        }
        if use_gru_byte > 1 {
            return Err(format!("CHCP0001 invalid use_gru={use_gru_byte}"));
        }
        let use_gru = use_gru_byte == 1;
        let n_feat_erb = r.u16()? as usize;
        let n_dof = r.u16()? as usize;
        let n_phys_ch = r.u16()? as usize;
        let d = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let k_size = r.u16()? as usize;
        let lookahead_hops = r.u16()? as usize;
        let hop_ms = r.f32()?;
        let max_db = r.f32()?;
        let c0_max_db = r.f32()?;
        let tau_c0_s = r.f32()?;
        let tau_shape_s = r.f32()?;
        let band_f_lo = r.f32()?;
        let band_f_hi = r.f32()?;

        // Strict Route B structural validation
        if !(16..=96).contains(&n_feat_erb) {
            return Err(format!("CHCP0001 n_feat_erb={n_feat_erb} outside [16, 96]"));
        }
        let n_out = if dof_mode == CEP_DOF_CEP {
            if !(1..=CEP_MAX_ORDER).contains(&n_dof) {
                return Err(format!("CHCP0001 cepstral order={n_dof} outside [1, {CEP_MAX_ORDER}]"));
            }
            n_dof + 1
        } else {
            if !(16..=CEP_MAX_ERB_OUT).contains(&n_dof) {
                return Err(format!("CHCP0001 ERB n_dof={n_dof} outside [16, {CEP_MAX_ERB_OUT}]"));
            }
            n_dof
        };
        if !matches!(n_phys_ch, 0 | 6 | 14) {
            return Err(format!("CHCP0001 n_phys_ch={n_phys_ch} must be 0, 6, or 14"));
        }
        if !(16..=512).contains(&d) {
            return Err(format!("CHCP0001 d={d} outside [16, 512]"));
        }
        if n_blocks > 16 {
            return Err(format!("CHCP0001 n_blocks={n_blocks} exceeds 16"));
        }
        if n_blocks > 0 && !(1..=15).contains(&k_size) {
            return Err(format!("CHCP0001 k_size={k_size} outside [1, 15]"));
        }
        if lookahead_hops > CEP_MAX_LOOKAHEAD_HOPS {
            return Err(format!("CHCP0001 lookahead_hops={lookahead_hops} exceeds {CEP_MAX_LOOKAHEAD_HOPS}"));
        }
        if !hop_ms.is_finite() || !(2.0..=12.0).contains(&hop_ms) {
            return Err(format!("CHCP0001 hop_ms={hop_ms} outside [2.0, 12.0]"));
        }
        if !max_db.is_finite() || max_db < 0.1 || max_db > CEP_MAX_DB_LIMIT {
            return Err(format!("CHCP0001 max_db={max_db} outside [0.1, {CEP_MAX_DB_LIMIT}]"));
        }
        if !c0_max_db.is_finite() || c0_max_db < 0.0 || c0_max_db > CEP_MAX_C0_DB_LIMIT {
            return Err(format!("CHCP0001 c0_max_db={c0_max_db} outside [0.0, {CEP_MAX_C0_DB_LIMIT}]"));
        }
        if !tau_c0_s.is_finite() || tau_c0_s < 0.004 || tau_c0_s > 0.50 {
            return Err(format!("CHCP0001 tau_c0_s={tau_c0_s} outside [0.004, 0.50]"));
        }
        if !tau_shape_s.is_finite() || tau_shape_s < 0.001 || tau_shape_s > 0.25 {
            return Err(format!("CHCP0001 tau_shape_s={tau_shape_s} outside [0.001, 0.25]"));
        }
        if !band_f_lo.is_finite() || !band_f_hi.is_finite() || band_f_lo < 20.0 || band_f_hi <= band_f_lo || band_f_hi > 24000.0 {
            return Err(format!("CHCP0001 invalid band [{band_f_lo}, {band_f_hi}] Hz"));
        }

        let mut dils = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let dil = r.u16()? as usize;
            if dil == 0 || dil > 64 {
                return Err(format!("CHCP0001 invalid dilation={dil}"));
            }
            dils.push(dil);
        }

        let in_ch = 2 * n_feat_erb + 4 + n_phys_ch;
        let inp = QLinearI8::parse(r, d, in_ch)?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for &dil in &dils {
            let dw_w = r.f32_vec(d * k_size)?;
            let dw_b = r.f32_vec(d)?;
            let ln = r.layer_norm(d)?;
            let pw1 = QLinearI8::parse(r, 2 * d, d)?;
            let pw2 = QLinearI8::parse(r, d, d)?;
            blocks.push(CausalDwBlockI8 { dil, k_size, dw_w, dw_b, ln, pw1, pw2 });
        }
        let gru = if use_gru {
            let w_ih = QLinearI8::parse(r, 3 * d, d)?;
            let w_hh = QLinearI8::parse(r, 3 * d, d)?;
            Some(GruWeightsI8 { w_ih, w_hh })
        } else {
            None
        };
        let out_ln = r.layer_norm(d)?;
        let out = QLinearI8::parse(r, n_out, d)?;
        Ok(Self {
            dof_mode,
            n_feat_erb,
            n_dof,
            n_out,
            n_phys_ch,
            d,
            lookahead_hops,
            hop_ms,
            max_db,
            c0_max_db,
            tau_c0_s,
            tau_shape_s,
            band_f_lo,
            band_f_hi,
            inp,
            blocks,
            gru,
            out_ln,
            out,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChcpState {
    hop: usize,
    win: usize,
    n_fft: usize,
    n_bins: usize,
    fft: Fft,
    window: Vec<f64>,
    w_ana: Vec<f64>,
    w_syn: Vec<f64>, // only for ERB mode
    ema_a: f64,
    smooth_c0_a: f32,
    smooth_sh_a: f32,
    lookahead_hops: usize,
    delay_slots: usize,
    delay_pos: usize,
    in_ring: Vec<f64>,
    in_pos: usize,
    out_ring: Vec<f64>,
    out_pos: usize,
    hop_count: usize,
    spec_delay_re: Vec<f64>,
    spec_delay_im: Vec<f64>,
    fft_re: Vec<f64>,
    fft_im: Vec<f64>,
    mp_re: Vec<f64>,
    mp_im: Vec<f64>,
    db_buf: Vec<f64>,
    band_pwr: Vec<f64>,
    prev_rel: Vec<f32>,
    prev_rel_tot: f32,
    run_tot: f64,
    frame_started: bool,
    feat: Vec<f32>,
    phys_buf: [f32; 8],
    h_cur: Vec<f32>,
    h_dw: Vec<f32>,
    h_ln: Vec<f32>,
    h_pw1: Vec<f32>,
    h_pw2: Vec<f32>,
    dw_states: Vec<CausalDwState>,
    gru_h: Vec<f32>,
    gru_gi: Vec<f32>,
    gru_gh: Vec<f32>,
    x_q: Vec<i16>,
    coeff_raw: Vec<f32>,
    coeff_sm: Vec<f32>,
    c0_sm: f32,
}

impl ChcpState {
    pub fn new(fs_out: f64, w: &ChcpWeights) -> Self {
        let hop_ms = w.hop_ms as f64;
        let hop = (js_round((hop_ms * 1e-3) * fs_out) as usize).max(1);
        let win = 4 * hop;
        let mut n_fft = 1usize;
        while n_fft < win + hop {
            n_fft <<= 1;
        }
        let n_bins = n_fft / 2 + 1;
        let fft = Fft::new(n_fft);
        let mut window = vec![0.0f64; win];
        for n in 0..win {
            window[n] = sin(PI * (n as f64 + 0.5) / (win as f64));
        }
        let w_ana = build_erb_ana(w.n_feat_erb, n_bins, fs_out, n_fft, w.band_f_lo as f64, w.band_f_hi as f64);
        let w_syn = if w.dof_mode == CEP_DOF_ERB {
            build_erb_basis(w.n_dof, n_bins, fs_out, n_fft, w.band_f_lo as f64, w.band_f_hi as f64)
        } else {
            Vec::new()
        };
        let ema_a = exp(-(hop_ms * 1e-3) / CEP_EMA_TAU_S);
        let smooth_c0_a = exp(-(hop_ms * 1e-3) / (w.tau_c0_s.max(1e-4) as f64)) as f32;
        let smooth_sh_a = exp(-(hop_ms * 1e-3) / (w.tau_shape_s.max(1e-4) as f64)) as f32;
        let delay_slots = if w.lookahead_hops > 0 { w.lookahead_hops + 1 } else { 0 };
        let d = w.d;
        let nb = w.n_feat_erb;
        let in_ch = 2 * nb + 4 + w.n_phys_ch;
        let dw_states = w.blocks.iter().map(|b| CausalDwState::new(b.k_size, b.dil, d)).collect();
        Self {
            hop,
            win,
            n_fft,
            n_bins,
            fft,
            window,
            w_ana,
            w_syn,
            ema_a,
            smooth_c0_a,
            smooth_sh_a,
            lookahead_hops: w.lookahead_hops,
            delay_slots,
            delay_pos: 0,
            in_ring: vec![0.0; win],
            in_pos: 0,
            out_ring: vec![0.0; win],
            out_pos: 0,
            hop_count: 0,
            spec_delay_re: vec![0.0; delay_slots * n_bins],
            spec_delay_im: vec![0.0; delay_slots * n_bins],
            fft_re: vec![0.0; n_fft],
            fft_im: vec![0.0; n_fft],
            mp_re: vec![0.0; n_fft],
            mp_im: vec![0.0; n_fft],
            db_buf: vec![0.0; n_bins],
            band_pwr: vec![0.0; nb],
            prev_rel: vec![0.0; nb],
            prev_rel_tot: 0.0,
            run_tot: 0.0,
            frame_started: false,
            feat: vec![0.0; in_ch],
            phys_buf: [0.0; 8],
            h_cur: vec![0.0; d],
            h_dw: vec![0.0; d],
            h_ln: vec![0.0; d],
            h_pw1: vec![0.0; 2 * d],
            h_pw2: vec![0.0; d],
            dw_states,
            gru_h: vec![0.0; d],
            gru_gi: vec![0.0; 3 * d],
            gru_gh: vec![0.0; 3 * d],
            x_q: vec![0i16; in_ch.max(d)],
            coeff_raw: vec![0.0; w.n_out],
            coeff_sm: vec![0.0; w.n_out],
            c0_sm: 0.0,
        }
    }

    #[inline]
    pub fn set_live_phys(&mut self, phys: [f32; 8]) {
        self.phys_buf = phys;
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.in_pos = 0;
        self.out_ring.fill(0.0);
        self.out_pos = 0;
        self.hop_count = 0;
        self.spec_delay_re.fill(0.0);
        self.spec_delay_im.fill(0.0);
        self.delay_pos = 0;
        self.prev_rel.fill(0.0);
        self.prev_rel_tot = 0.0;
        self.run_tot = 0.0;
        self.frame_started = false;
        for st in &mut self.dw_states {
            st.reset();
        }
        self.gru_h.fill(0.0);
        self.coeff_raw.fill(0.0);
        self.coeff_sm.fill(0.0);
        self.c0_sm = 0.0;
        self.phys_buf = [0.0; 8];
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.win - 1 + self.lookahead_hops * self.hop
    }

    #[inline]
    pub fn step(&mut self, w: &ChcpWeights, x: f64, voice_cond_vec: &[f32; 6]) -> f64 {
        self.in_ring[self.in_pos] = x;
        self.in_pos += 1;
        if self.in_pos == self.win {
            self.in_pos = 0;
        }
        self.hop_count += 1;
        if self.hop_count == self.hop {
            self.hop_count = 0;
            self.process_frame(w, voice_cond_vec);
        }
        let y = self.out_ring[self.out_pos];
        self.out_ring[self.out_pos] = 0.0;
        self.out_pos += 1;
        if self.out_pos == self.win {
            self.out_pos = 0;
        }
        y
    }

    fn process_frame(&mut self, w: &ChcpWeights, voice_cond_vec: &[f32; 6]) {
        let win = self.win;
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let nb = w.n_feat_erb;
        let n_out = w.n_out;

        // 1. Causal sine window + forward FFT
        for i in 0..win {
            let idx = (self.in_pos + i) % win;
            self.fft_re[i] = self.in_ring[idx] * self.window[i];
        }
        for i in win..n_fft {
            self.fft_re[i] = 0.0;
        }
        self.fft_im.fill(0.0);
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);

        // 2. Smooth Glasberg-Moore ERB acoustic features (zero sub-bin harmonic aliasing!)
        let mut tot_p = 0.0;
        for b in 0..nb {
            let row = &self.w_ana[b * n_bins..(b + 1) * n_bins];
            let mut acc = 0.0;
            for fi in 0..n_bins {
                let wt = row[fi];
                if wt > 0.0 {
                    let re = self.fft_re[fi];
                    let im = self.fft_im[fi];
                    acc += wt * (re * re + im * im);
                }
            }
            self.band_pwr[b] = acc;
            tot_p += acc;
        }
        let tot_e = 10.0 * log10((tot_p / (nb as f64)).max(1e-8));
        if !self.frame_started {
            self.run_tot = tot_e;
        } else {
            self.run_tot = self.ema_a * self.run_tot + (1.0 - self.ema_a) * tot_e;
        }
        let rel_tot = (((tot_e - self.run_tot) / 15.0) as f32).clamp(-2.5, 1.5);
        let delta_tot = if self.frame_started {
            (rel_tot - self.prev_rel_tot).clamp(-2.5, 2.5)
        } else {
            0.0
        };
        self.prev_rel_tot = rel_tot;
        for b in 0..nb {
            let log_e = 10.0 * log10(self.band_pwr[b].max(1e-8));
            let rel = (((log_e - self.run_tot) / 15.0) as f32).clamp(-3.0, 1.8);
            let delta = if self.frame_started {
                (rel - self.prev_rel[b]).clamp(-2.5, 2.5)
            } else {
                0.0
            };
            self.feat[b] = rel;
            self.feat[nb + b] = delta;
            self.prev_rel[b] = rel;
        }
        let (i_lo, i_hi, i_m0, i_m1, i_vh) = super::spectral_split(nb);
        let mut s_hi = 0.0f32;
        for b in i_hi..nb { s_hi += self.feat[b]; }
        let mut s_lo = 0.0f32;
        for b in 0..i_lo { s_lo += self.feat[b]; }
        let tilt = s_hi / ((nb.saturating_sub(i_hi)).max(1) as f32) - s_lo / (i_lo.max(1) as f32);
        let mut s_mid = 0.0f32;
        for b in i_m0..i_m1 { s_mid += self.feat[b]; }
        let mut s_vh = 0.0f32;
        for b in i_vh..nb { s_vh += self.feat[b]; }
        let voic = s_mid / (i_m1.saturating_sub(i_m0).max(1) as f32) - s_vh / ((nb.saturating_sub(i_vh)).max(1) as f32);
        self.feat[2 * nb] = rel_tot;
        self.feat[2 * nb + 1] = delta_tot;
        self.feat[2 * nb + 2] = tilt;
        self.feat[2 * nb + 3] = voic;

        let off = 2 * nb + 4;
        if w.n_phys_ch >= 6 {
            self.feat[off..off + 6].copy_from_slice(voice_cond_vec);
        }
        if w.n_phys_ch == 14 {
            self.feat[off + 6..off + 14].copy_from_slice(&self.phys_buf);
        }

        // 3. INT8 SIMD forward pass (ZERO text, ZERO emotion)
        let d = w.d;
        w.inp.apply(&self.feat, &mut self.x_q, &mut self.h_cur);
        for v in self.h_cur.iter_mut() {
            *v = silu_f32(*v);
        }
        for (bi, blk) in w.blocks.iter().enumerate() {
            let st = &mut self.dw_states[bi];
            let slots = st.slots;
            let cur_slot = st.pos;
            st.hist[cur_slot * d..(cur_slot + 1) * d].copy_from_slice(&self.h_cur);
            let k_size = blk.k_size;
            let dil = blk.dil;
            for c in 0..d {
                let mut acc = blk.dw_b[c];
                let kw = &blk.dw_w[c * k_size..(c + 1) * k_size];
                for ki in 0..k_size {
                    let lag = (k_size - 1 - ki) * dil;
                    let slot = (cur_slot + slots - lag) % slots;
                    acc += kw[ki] * st.hist[slot * d + c];
                }
                self.h_dw[c] = acc;
            }
            st.pos = (cur_slot + 1) % slots;
            blk.ln.apply(&self.h_dw, &mut self.h_ln);
            blk.pw1.apply(&self.h_ln, &mut self.x_q, &mut self.h_pw1);
            for c in 0..d {
                self.h_dw[c] = self.h_pw1[c] * sigmoid_f32(self.h_pw1[d + c]);
            }
            blk.pw2.apply(&self.h_dw, &mut self.x_q, &mut self.h_pw2);
            for c in 0..d {
                self.h_cur[c] += self.h_pw2[c];
            }
        }
        if let Some(ref gru) = w.gru {
            gru_step_i8(gru, &self.h_cur, &mut self.gru_h, &mut self.x_q, &mut self.gru_gi, &mut self.gru_gh);
            for c in 0..d {
                self.h_cur[c] += self.gru_h[c];
            }
        }
        w.out_ln.apply(&self.h_cur, &mut self.h_ln);
        for v in self.h_ln.iter_mut() {
            *v = silu_f32(*v);
        }
        w.out.apply(&self.h_ln, &mut self.x_q, &mut self.coeff_raw);

        // 4. Streaming lookahead spectrum ring
        if self.lookahead_hops > 0 {
            let write_off = self.delay_pos * n_bins;
            let read_slot = (self.delay_pos + 1) % self.delay_slots;
            let read_off = read_slot * n_bins;
            self.spec_delay_re[write_off..write_off + n_bins].copy_from_slice(&self.fft_re[..n_bins]);
            self.spec_delay_im[write_off..write_off + n_bins].copy_from_slice(&self.fft_im[..n_bins]);
            self.fft_re[..n_bins].copy_from_slice(&self.spec_delay_re[read_off..read_off + n_bins]);
            self.fft_im[..n_bins].copy_from_slice(&self.spec_delay_im[read_off..read_off + n_bins]);
            self.delay_pos = read_slot;
        }

        // 5. Dual-rate temporal smoothing + 100% exact causal minimum-phase transfer H(f,t)
        let a_c0 = self.smooth_c0_a;
        let b_c0 = 1.0 - a_c0;
        let a_sh = self.smooth_sh_a;
        let b_sh = 1.0 - a_sh;
        let max_db = w.max_db;
        let c0_max = w.c0_max_db;
        let inv_max = 1.0 / max_db.max(0.1);
        let inv_c0 = if c0_max > 0.0 { 1.0 / c0_max } else { 0.0 };

        if w.dof_mode == CEP_DOF_CEP {
            // coeff_raw[0] is broadband c0 (dB); coeff_raw[1..=L] are natural-log cepstral coeffs c[k]
            let c0_db = if c0_max > 0.0 { c0_max * tanh_f32(self.coeff_raw[0] * inv_c0) } else { 0.0 };
            self.c0_sm = if !self.frame_started { c0_db } else { a_c0 * self.c0_sm + b_c0 * c0_db };
            for k in 1..n_out {
                let v = self.coeff_raw[k];
                self.coeff_sm[k] = if !self.frame_started { v } else { a_sh * self.coeff_sm[k] + b_sh * v };
            }
            self.frame_started = true;

            // 1-FFT exact causal minimum-phase synthesis: ln H(f) = rfft([c0, 2*c1, ..., 2*c_L, 0...])
            let l_eff = (n_out - 1).min(n_fft / 2 - 1);
            self.mp_re.fill(0.0);
            self.mp_im.fill(0.0);
            self.mp_re[0] = (self.c0_sm as f64) * DB_TO_LN;
            for k in 1..=l_eff {
                self.mp_re[k] = 2.0 * (self.coeff_sm[k] as f64);
            }
            self.fft.transform(&mut self.mp_re, &mut self.mp_im);

            // Preserve exact Hilbert causality if rare transient exceeds max_db by scaling c[1..] uniformly
            let c0_ln = (self.c0_sm as f64) * DB_TO_LN;
            let max_ln = (max_db as f64) * DB_TO_LN;
            let mut peak_shape = 0.0f64;
            for fi in 0..n_bins {
                let s = (self.mp_re[fi] - c0_ln).abs();
                if s > peak_shape { peak_shape = s; }
            }
            let sc = if peak_shape > max_ln && peak_shape > 1e-12 { max_ln / peak_shape } else { 1.0 };
            for fi in 0..n_bins {
                let lg = c0_ln + (self.mp_re[fi] - c0_ln) * sc;
                let phi = self.mp_im[fi] * sc;
                let mag = exp(lg);
                let hr = mag * cos(phi);
                let hi = mag * sin(phi);
                let xr = self.fft_re[fi];
                let xi = self.fft_im[fi];
                let re = xr * hr - xi * hi;
                let im = xr * hi + xi * hr;
                self.fft_re[fi] = re;
                self.fft_im[fi] = -im;
                if fi > 0 && fi < n_bins - 1 {
                    let m = n_fft - fi;
                    self.fft_re[m] = re;
                    self.fft_im[m] = im;
                }
            }
        } else {
            // ERB mode: decompose into slow bounded c0 + crisp zero-mean spectral shape
            let mut mean_db = 0.0f32;
            for i in 0..n_out {
                let v = max_db * tanh_f32(self.coeff_raw[i] * inv_max);
                self.coeff_raw[i] = v;
                mean_db += v;
            }
            mean_db /= n_out as f32;
            let c0_db = if c0_max > 0.0 { c0_max * tanh_f32(mean_db * inv_c0) } else { 0.0 };
            self.c0_sm = if !self.frame_started { c0_db } else { a_c0 * self.c0_sm + b_c0 * c0_db };
            for i in 0..n_out {
                let sh = self.coeff_raw[i] - mean_db;
                self.coeff_sm[i] = if !self.frame_started { sh } else { a_sh * self.coeff_sm[i] + b_sh * sh };
            }
            self.frame_started = true;

            let max_db_f64 = max_db as f64;
            let c0_f64 = self.c0_sm as f64;
            for fi in 0..n_bins {
                let mut db_f = c0_f64;
                for b in 0..n_out {
                    db_f += self.w_syn[b * n_bins + fi] * (self.coeff_sm[b] as f64);
                }
                let db_c = db_f.clamp(-(max_db_f64 + c0_max as f64), max_db_f64 + c0_max as f64);
                self.db_buf[fi] = db_c;
                let lg = db_c * DB_TO_LN;
                self.mp_re[fi] = lg;
                self.mp_im[fi] = 0.0;
                if fi > 0 && fi < n_bins - 1 {
                    let m = n_fft - fi;
                    self.mp_re[m] = lg;
                    self.mp_im[m] = 0.0;
                }
            }
            self.fft.transform(&mut self.mp_re, &mut self.mp_im);
            let inv_nf = 1.0 / (n_fft as f64);
            let half = n_fft / 2;
            self.mp_re[0] *= inv_nf;
            self.mp_im[0] = 0.0;
            for q in 1..half {
                self.mp_re[q] *= 2.0 * inv_nf;
                self.mp_im[q] = 0.0;
            }
            self.mp_re[half] *= inv_nf;
            self.mp_im[half] = 0.0;
            for q in (half + 1)..n_fft {
                self.mp_re[q] = 0.0;
                self.mp_im[q] = 0.0;
            }
            self.fft.transform(&mut self.mp_re, &mut self.mp_im);
            for fi in 0..n_bins {
                let mag = exp(self.mp_re[fi]);
                let phi = self.mp_im[fi];
                let hr = mag * cos(phi);
                let hi = mag * sin(phi);
                let xr = self.fft_re[fi];
                let xi = self.fft_im[fi];
                let re = xr * hr - xi * hi;
                let im = xr * hi + xi * hr;
                self.fft_re[fi] = re;
                self.fft_im[fi] = -im;
                if fi > 0 && fi < n_bins - 1 {
                    let m = n_fft - fi;
                    self.fft_re[m] = re;
                    self.fft_im[m] = im;
                }
            }
        }

        // 6. Inverse FFT + synthesis sine window + overlap-add (exact COLA = 1.0 when H = 1)
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);
        let inv_n = 0.5 / (n_fft as f64);
        for i in 0..win {
            let idx = (self.out_pos + i) % win;
            self.out_ring[idx] += self.fft_re[i] * inv_n * self.window[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::cavity::{CausalWolaCavity, CavityWeights};

    fn push_qlinear(buf: &mut Vec<u8>, rows: usize, cols: usize, q_fill: i8, scale: f32, bias: f32) {
        buf.extend_from_slice(&(rows as u32).to_le_bytes());
        buf.extend_from_slice(&(cols as u32).to_le_bytes());
        for _ in 0..rows {
            buf.extend_from_slice(&scale.to_le_bytes());
        }
        buf.extend(std::iter::repeat_n(q_fill as u8, rows * cols));
        for _ in 0..rows {
            buf.extend_from_slice(&bias.to_le_bytes());
        }
    }

    fn push_ln(buf: &mut Vec<u8>, d: usize) {
        for _ in 0..d { buf.extend_from_slice(&1.0f32.to_le_bytes()); }
        for _ in 0..d { buf.extend_from_slice(&0.0f32.to_le_bytes()); }
    }

    fn build_chcp(dof_mode: u8, n_feat: usize, n_dof: usize, n_phys: usize, d: usize, n_blk: usize, hop_ms: f32, max_db: f32, c0_max: f32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(CAVITY_MAGIC_CEP);
        b.push(dof_mode);
        b.push(1);
        b.extend_from_slice(&(n_feat as u16).to_le_bytes());
        b.extend_from_slice(&(n_dof as u16).to_le_bytes());
        b.extend_from_slice(&(n_phys as u16).to_le_bytes());
        b.extend_from_slice(&(d as u16).to_le_bytes());
        b.extend_from_slice(&(n_blk as u16).to_le_bytes());
        b.extend_from_slice(&5u16.to_le_bytes());
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(&hop_ms.to_le_bytes());
        b.extend_from_slice(&max_db.to_le_bytes());
        b.extend_from_slice(&c0_max.to_le_bytes());
        b.extend_from_slice(&0.032f32.to_le_bytes());
        b.extend_from_slice(&0.012f32.to_le_bytes());
        b.extend_from_slice(&65.0f32.to_le_bytes());
        b.extend_from_slice(&18000.0f32.to_le_bytes());
        for i in 0..n_blk {
            b.extend_from_slice(&((1u16 << (i % 4))).to_le_bytes());
        }
        let in_ch = 2 * n_feat + 4 + n_phys;
        let n_out = if dof_mode == CEP_DOF_CEP { n_dof + 1 } else { n_dof };
        push_qlinear(&mut b, d, in_ch, 0, 0.01, 0.0);
        for _ in 0..n_blk {
            for _ in 0..(d * 5) { b.extend_from_slice(&0.0f32.to_le_bytes()); }
            for _ in 0..d { b.extend_from_slice(&0.0f32.to_le_bytes()); }
            push_ln(&mut b, d);
            push_qlinear(&mut b, 2 * d, d, 0, 0.01, 0.0);
            push_qlinear(&mut b, d, d, 0, 0.01, 0.0);
        }
        push_qlinear(&mut b, 3 * d, d, 0, 0.01, 0.0);
        push_qlinear(&mut b, 3 * d, d, 0, 0.01, 0.0);
        push_ln(&mut b, d);
        push_qlinear(&mut b, n_out, d, 0, 0.01, 0.0);
        b
    }

    #[test]
    fn chcp0001_guardrails_cola_rates_and_block_invariance() {
        assert!(CavityWeights::from_bytes(&build_chcp(CEP_DOF_CEP, 64, 145, 14, 16, 1, 5.3333, 20.0, 6.0)).is_err());
        assert!(CavityWeights::from_bytes(&build_chcp(CEP_DOF_CEP, 64, 128, 15, 16, 1, 5.3333, 20.0, 6.0)).is_err());
        assert!(CavityWeights::from_bytes(&build_chcp(CEP_DOF_CEP, 64, 128, 14, 16, 1, 5.3333, 25.0, 6.0)).is_err());
        assert!(CavityWeights::from_bytes(&build_chcp(CEP_DOF_CEP, 64, 128, 14, 16, 1, 5.3333, 20.0, 15.0)).is_err());
        assert!(CavityWeights::from_bytes(&build_chcp(CEP_DOF_CEP, 64, 128, 14, 16, 1, 15.0, 20.0, 6.0)).is_err());

        for mode in [CEP_DOF_CEP, CEP_DOF_ERB] {
            let n_dof = if mode == CEP_DOF_CEP { 128 } else { 80 };
            let raw = build_chcp(mode, 64, n_dof, 14, 16, 2, 5.333333, 20.0, 6.0);
            let w = CavityWeights::from_bytes(&raw).expect("valid CHCP0001");
            assert!(!w.is_pure_linear_min_phase(), "high-DOF (>24) / >±6dB CHCP0001 must not pass strict low-DOF radiation guardrail");
            assert!(w.is_phys_rad());
            assert_eq!((w.n_text_ch, w.n_emo_ch, w.n_noise_bands, w.n_phase_bands), (0, 0, 0, 0));

            for fs in [16_000.0, 24_000.0, 44_100.0, 48_000.0, 96_000.0] {
                let mut cav = CausalWolaCavity::new(fs, w.clone(), true, 200.0);
                assert!(cav.wants_live_phys());
                assert!(!cav.is_pure_linear_min_phase());
                let lat = cav.latency_samples();
                let n = lat + 4096;
                let x: Vec<f64> = (0..n).map(|i| 0.3 * sin(2.0 * PI * 210.0 * (i as f64) / fs)).collect();
                let y: Vec<f64> = x.iter().map(|&v| cav.step(v)).collect();
                assert!(y.iter().all(|v| v.is_finite()), "non-finite at {fs}");
                let mut err = 0.0f64;
                for i in (lat + 1024)..n {
                    let e = (y[i] - x[i - lat]).abs();
                    if e > err { err = e; }
                }
                assert!(err < 1e-10, "mode={mode} fs={fs} COLA err={err}");

                let mut cav2 = CausalWolaCavity::new(fs, w.clone(), true, 200.0);
                cav2.set_text_spans(&[[0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]);
                let y2: Vec<f64> = x.iter().map(|&v| cav2.step(v)).collect();
                assert_eq!(y, y2, "CHCP0001 must ignore text spans");
            }
        }
    }
}
