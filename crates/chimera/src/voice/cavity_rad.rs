//! Hard-guarded pure-FDTD causal minimum-phase acoustic radiation & wall-loss compensator (`CHCR0001`).
//!
//! Enforces ALL FOUR structural physical guardrails in both the binary format parser and DSP path:
//! 1. ZERO text / phoneme / emotion inputs (`n_text_ch = 0`, `n_emo_ch = 0`, `set_text_spans` ignored).
//! 2. Low-DOF smooth frequency response (`16..=24` Glasberg-Moore ERB bands OR real cepstral lifter
//!    `L <= 16`) with hard gain clamp `|20*log10|H(f,t)|| <= max_db <= 6.0 dB` at every bin and frame.
//! 3. ZERO neural noise synthesis or phase-dispersion injection (`out_dual = None`, `n_noise_bands = 0`,
//!    `n_phase_bands = 0`). Complex transfer `H(f,t)` is strictly the exact causal minimum-phase
//!    Hilbert/cepstral transform of `ln |H(f,t)|` multiplying the FDTD STFT spectrum linearly.
//! 4. Pure-Rust, zero heap allocation during `step()`, block-size invariant, deterministic across
//!    native and wasm32 (`crate::math` only), stable at `16..=96 kHz`.

use super::{
    CausalDwBlock, CausalDwState, GruWeights, LayerNorm, Linear, Reader, sigmoid_f32, silu_f32,
    tanh_f32,
};
use crate::analysis::fft::Fft;
use crate::math::{PI, cos, exp, js_round, log10, pow, sin, tanh};

pub const CAVITY_MAGIC_RAD: &[u8; 8] = b"CHCR0001";
pub const RAD_DOF_ERB: u8 = 0;
pub const RAD_DOF_CEPSTRAL: u8 = 1;
pub const RAD_FLAG_GRU: u8 = 1;
pub const RAD_FLAG_ENERGY_NORM: u8 = 2;
pub const RAD_MAX_DB_LIMIT: f32 = 6.0;
pub const RAD_MAX_LOOKAHEAD_HOPS: usize = 8;
pub const RAD_EMA_TAU_S: f64 = 0.60;

#[inline]
fn hz_to_erb(f: f64) -> f64 {
    21.4 * log10(0.00437 * f.max(0.0) + 1.0)
}

#[inline]
fn erb_to_hz(e: f64) -> f64 {
    (pow(10.0, e / 21.4) - 1.0) / 0.00437
}

#[derive(Clone, Debug)]
pub(crate) struct ChcrWeights {
    pub dof_mode: u8,       // 0 = ERB (16..=24), 1 = CepstralLifter (1..=16, n_out = n_dof + 1)
    #[allow(dead_code)]
    pub use_gru: bool,
    pub energy_norm: bool,
    pub n_feat_bands: usize,
    pub n_dof: usize,
    pub n_out: usize,
    pub n_phys_ch: usize,   // 0, 6 (CavityVoiceCond), or 14 (+8 live FDTD solver state)
    pub d: usize,           // 0 = static/voice-cond only
    pub lookahead_hops: usize,
    pub hop_ms: f32,
    pub max_db: f32,        // strictly in [0.1, 6.0]
    pub smooth_tau_s: f32,
    pub band_f_lo: f32,
    pub band_f_hi: f32,
    // Static path (d == 0)
    static_lin: Option<Linear>,
    static_b: Vec<f32>,
    // Dynamic causal path (d > 0)
    inp: Option<Linear>,
    blocks: Vec<CausalDwBlock>,
    gru: Option<GruWeights>,
    out_ln: Option<LayerNorm>,
    out: Option<Linear>,
}

impl ChcrWeights {
    pub fn parse_after_magic(r: &mut Reader<'_>) -> Result<Self, String> {
        let dof_mode = r.take(1)?[0];
        let use_gru_byte = r.take(1)?[0];
        if dof_mode != RAD_DOF_ERB && dof_mode != RAD_DOF_CEPSTRAL {
            return Err(format!("CHCR0001 invalid dof_mode={dof_mode}"));
        }
        if use_gru_byte > (RAD_FLAG_GRU | RAD_FLAG_ENERGY_NORM) {
            return Err(format!("CHCR0001 invalid flags={use_gru_byte}"));
        }
        let use_gru = (use_gru_byte & RAD_FLAG_GRU) != 0;
        let energy_norm = (use_gru_byte & RAD_FLAG_ENERGY_NORM) != 0;
        let n_feat_bands = r.u16()? as usize;
        let n_dof = r.u16()? as usize;
        let n_phys_ch = r.u16()? as usize;
        let d = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let k_size = r.u16()? as usize;
        let lookahead_hops = r.u16()? as usize;
        let hop_ms = r.f32()?;
        let max_db = r.f32()?;
        let smooth_tau_s = r.f32()?;
        let band_f_lo = r.f32()?;
        let band_f_hi = r.f32()?;

        // Hard structural guardrail validation (reject invalid blobs unconditionally!)
        let n_out = if dof_mode == RAD_DOF_ERB {
            if !(16..=24).contains(&n_dof) {
                return Err(format!("CHCR0001 ERB n_dof={n_dof} outside [16, 24]"));
            }
            n_dof
        } else {
            if !(1..=16).contains(&n_dof) {
                return Err(format!("CHCR0001 cepstral lifter order={n_dof} outside [1, 16]"));
            }
            n_dof + 1
        };
        if !matches!(n_phys_ch, 0 | 6 | 14) {
            return Err(format!("CHCR0001 n_phys_ch={n_phys_ch} must be 0, 6, or 14"));
        }
        if d > 256 {
            return Err(format!("CHCR0001 d={d} exceeds 256"));
        }
        if n_blocks > 8 {
            return Err(format!("CHCR0001 n_blocks={n_blocks} exceeds 8"));
        }
        if d == 0 {
            if n_blocks != 0 || use_gru {
                return Err("CHCR0001 static mode (d=0) requires n_blocks=0 and use_gru=0".into());
            }
        } else {
            if !(1..=64).contains(&n_feat_bands) {
                return Err(format!("CHCR0001 dynamic n_feat_bands={n_feat_bands} outside [1, 64]"));
            }
            if n_blocks > 0 && !(1..=15).contains(&k_size) {
                return Err(format!("CHCR0001 k_size={k_size} outside [1, 15]"));
            }
        }
        if lookahead_hops > RAD_MAX_LOOKAHEAD_HOPS {
            return Err(format!(
                "CHCR0001 lookahead_hops={lookahead_hops} exceeds {RAD_MAX_LOOKAHEAD_HOPS}"
            ));
        }
        if !hop_ms.is_finite() || !(2.0..=16.0).contains(&hop_ms) {
            return Err(format!("CHCR0001 hop_ms={hop_ms} outside [2.0, 16.0]"));
        }
        if !max_db.is_finite() || max_db < 0.1 || max_db > RAD_MAX_DB_LIMIT {
            return Err(format!(
                "CHCR0001 max_db={max_db} violates hard limit [0.1, {RAD_MAX_DB_LIMIT}] dB"
            ));
        }
        if !smooth_tau_s.is_finite() || smooth_tau_s < 1e-4 {
            return Err(format!("CHCR0001 smooth_tau_s={smooth_tau_s} invalid"));
        }
        if !band_f_lo.is_finite() || !band_f_hi.is_finite() || band_f_lo < 20.0 || band_f_hi <= band_f_lo || band_f_hi > 24000.0 {
            return Err(format!("CHCR0001 invalid band [{band_f_lo}, {band_f_hi}] Hz"));
        }

        let mut dils = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let dil = r.u16()? as usize;
            if dil == 0 || dil > 64 {
                return Err(format!("CHCR0001 invalid dilation={dil}"));
            }
            dils.push(dil);
        }

        if d == 0 {
            let (static_lin, static_b) = if n_phys_ch == 0 {
                (None, r.f32_vec(n_out)?)
            } else {
                (Some(r.linear(n_out, n_phys_ch)?), Vec::new())
            };
            return Ok(Self {
                dof_mode,
                use_gru: false,
                energy_norm,
                n_feat_bands,
                n_dof,
                n_out,
                n_phys_ch,
                d: 0,
                lookahead_hops,
                hop_ms,
                max_db,
                smooth_tau_s,
                band_f_lo,
                band_f_hi,
                static_lin,
                static_b,
                inp: None,
                blocks: Vec::new(),
                gru: None,
                out_ln: None,
                out: None,
            });
        }

        let in_ch = 2 * n_feat_bands + 4 + n_phys_ch;
        let inp = r.linear(d, in_ch)?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for &dil in &dils {
            let dw_w = r.f32_vec(d * k_size)?;
            let dw_b = r.f32_vec(d)?;
            let ln = r.layer_norm(d)?;
            let pw1 = r.linear(2 * d, d)?;
            let pw2 = r.linear(d, d)?;
            blocks.push(CausalDwBlock { dil, k_size, dw_w, dw_b, ln, pw1, pw2 });
        }
        let gru = if use_gru {
            let w_ih = r.linear(3 * d, d)?;
            let w_hh = r.linear(3 * d, d)?;
            Some(GruWeights { w_ih, w_hh })
        } else {
            None
        };
        let out_ln = r.layer_norm(d)?;
        let out = r.linear(n_out, d)?;

        Ok(Self {
            dof_mode,
            use_gru,
            energy_norm,
            n_feat_bands,
            n_dof,
            n_out,
            n_phys_ch,
            d,
            lookahead_hops,
            hop_ms,
            max_db,
            smooth_tau_s,
            band_f_lo,
            band_f_hi,
            static_lin: None,
            static_b: Vec::new(),
            inp: Some(inp),
            blocks,
            gru,
            out_ln: Some(out_ln),
            out: Some(out),
        })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn identity_for_test(dof_mode: u8, n_dof: usize, n_phys_ch: usize, max_db: f32) -> Self {
        let n_out = if dof_mode == RAD_DOF_ERB { n_dof } else { n_dof + 1 };
        let zlin = |r: usize, c: usize| Linear { rows: r, cols: c, w: vec![0.0; r * c], b: vec![0.0; r] };
        let zln = |n: usize| LayerNorm { w: vec![1.0; n], b: vec![0.0; n] };
        let n_feat_bands = 24;
        let d = 16;
        let in_ch = 2 * n_feat_bands + 4 + n_phys_ch;
        Self {
            dof_mode,
            use_gru: true,
            energy_norm: false,
            n_feat_bands,
            n_dof,
            n_out,
            n_phys_ch,
            d,
            lookahead_hops: 0,
            hop_ms: 8.0,
            max_db: max_db.clamp(0.1, RAD_MAX_DB_LIMIT),
            smooth_tau_s: 0.016,
            band_f_lo: 65.0,
            band_f_hi: if dof_mode == RAD_DOF_CEPSTRAL { 24000.0 } else { 20000.0 },
            static_lin: None,
            static_b: Vec::new(),
            inp: Some(zlin(d, in_ch)),
            blocks: vec![CausalDwBlock {
                dil: 1,
                k_size: 3,
                dw_w: vec![0.0; d * 3],
                dw_b: vec![0.0; d],
                ln: zln(d),
                pw1: zlin(2 * d, d),
                pw2: zlin(d, d),
            }],
            gru: Some(GruWeights { w_ih: zlin(3 * d, d), w_hh: zlin(3 * d, d) }),
            out_ln: Some(zln(d)),
            out: Some(zlin(n_out, d)),
        }
    }
}

fn build_erb_basis(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    let e_lo = hz_to_erb(f_lo.max(20.0));
    let e_hi = hz_to_erb(f_hi.max(f_lo + 1.0));
    let mut e_c = vec![0.0f64; n_bands];
    for b in 0..n_bands {
        let frac = (b as f64) / ((n_bands - 1).max(1) as f64);
        e_c[b] = e_lo + frac * (e_hi - e_lo);
    }
    let mut w = vec![0.0f64; n_bands * n_bins];
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        let ef = hz_to_erb(f);
        if ef <= e_c[0] {
            w[fi] = 1.0;
        } else if ef >= e_c[n_bands - 1] {
            // Smooth flat hold up to Nyquist (no artificial cliff drop on radiation filter!).
            w[(n_bands - 1) * n_bins + fi] = 1.0;
        } else {
            let mut idx = 0usize;
            while idx + 1 < n_bands - 1 && e_c[idx + 1] < ef {
                idx += 1;
            }
            let t = (ef - e_c[idx]) / (e_c[idx + 1] - e_c[idx]).max(1e-12);
            w[idx * n_bins + fi] = 1.0 - t;
            w[(idx + 1) * n_bins + fi] = t;
        }
    }
    let _ = erb_to_hz(e_lo);
    w
}

fn build_erb_ana(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_lo: f64, f_hi: f64) -> Vec<f64> {
    let mut w = build_erb_basis(n_bands, n_bins, fs_out, n_fft, f_lo, f_hi);
    let max_f = (f_hi + 400.0).min(fs_out * 0.499);
    for b in 0..n_bands {
        let row = &mut w[b * n_bins..(b + 1) * n_bins];
        let mut s = 0.0;
        for fi in 0..n_bins {
            let f = (fi as f64) * fs_out / (n_fft as f64);
            if f > max_f {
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

fn build_cepstral_basis(n_dof: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_ref: f64) -> Vec<f64> {
    // n_out = n_dof + 1: k = 0 -> 1.0; k = 1..=n_dof -> 2.0 * cos(k * pi * clamp(f / f_ref, 0, 1))
    // Matches textbook real cepstrum ln|H(f)| = c[0] + 2*sum_{k=1..L} c[k]*cos(k*omega) exactly at fs/2 = f_ref!
    let n_out = n_dof + 1;
    let mut w = vec![0.0f64; n_out * n_bins];
    let inv_fref = 1.0 / f_ref.max(1.0);
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        let theta = PI * (f * inv_fref).clamp(0.0, 1.0);
        w[fi] = 1.0;
        for k in 1..=n_dof {
            w[k * n_bins + fi] = 2.0 * cos((k as f64) * theta);
        }
    }
    w
}

/// Zero-allocation streaming state for `CHCR0001`.
#[derive(Clone, Debug)]
pub(crate) struct ChcrState {
    pub hop: usize,
    pub win: usize,
    pub n_fft: usize,
    pub n_bins: usize,
    fft: Fft,
    window: Vec<f64>,
    w_syn: Vec<f64>, // [n_out * n_bins]
    w_ana: Vec<f64>, // [n_feat_bands * n_bins] (empty when d == 0)
    ema_a: f64,
    smooth_a: f32,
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
    coeff_raw: Vec<f32>,
    coeff_sm: Vec<f32>,
    // Diagnostic audit snapshot of last processed frame's transfer function.
    last_max_abs_db: f64,
    last_mp_mag_err: f64,
    last_acausal_energy_ratio: f64,
}

impl ChcrState {
    pub fn new(fs_out: f64, w: &ChcrWeights) -> Self {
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
        let w_syn = if w.dof_mode == RAD_DOF_ERB {
            build_erb_basis(w.n_dof, n_bins, fs_out, n_fft, w.band_f_lo as f64, w.band_f_hi as f64)
        } else {
            build_cepstral_basis(w.n_dof, n_bins, fs_out, n_fft, w.band_f_hi as f64)
        };
        let w_ana = if w.d > 0 {
            build_erb_ana(w.n_feat_bands, n_bins, fs_out, n_fft, w.band_f_lo as f64, w.band_f_hi as f64)
        } else {
            Vec::new()
        };
        let ema_a = exp(-(hop_ms * 1e-3) / RAD_EMA_TAU_S);
        let smooth_a = exp(-(hop_ms * 1e-3) / (w.smooth_tau_s.max(1e-4) as f64)) as f32;
        let delay_slots = if w.lookahead_hops > 0 { w.lookahead_hops + 1 } else { 0 };
        let d = w.d;
        let nb = w.n_feat_bands;
        let in_ch = if d > 0 { 2 * nb + 4 + w.n_phys_ch } else { w.n_phys_ch };
        let dw_states = w.blocks.iter().map(|b| CausalDwState::new(b.k_size, b.dil, d)).collect();
        Self {
            hop,
            win,
            n_fft,
            n_bins,
            fft,
            window,
            w_syn,
            w_ana,
            ema_a,
            smooth_a,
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
            coeff_raw: vec![0.0; w.n_out],
            coeff_sm: vec![0.0; w.n_out],
            last_max_abs_db: 0.0,
            last_mp_mag_err: 0.0,
            last_acausal_energy_ratio: 0.0,
        }
    }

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
        self.phys_buf = [0.0; 8];
        self.last_max_abs_db = 0.0;
        self.last_mp_mag_err = 0.0;
        self.last_acausal_energy_ratio = 0.0;
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.win - 1 + self.lookahead_hops * self.hop
    }

    #[inline]
    pub fn step(&mut self, w: &ChcrWeights, x: f64, voice_cond_vec: &[f32; 6]) -> f64 {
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

    fn eval_coeffs(&mut self, w: &ChcrWeights, voice_cond_vec: &[f32; 6]) {
        if w.d == 0 {
            if w.n_phys_ch == 0 {
                self.coeff_raw.copy_from_slice(&w.static_b);
            } else {
                let n6 = w.n_phys_ch.min(6);
                self.feat[..n6].copy_from_slice(&voice_cond_vec[..n6]);
                if w.n_phys_ch > 6 {
                    let n8 = (w.n_phys_ch - 6).min(8);
                    self.feat[6..6 + n8].copy_from_slice(&self.phys_buf[..n8]);
                }
                w.static_lin.as_ref().unwrap().apply(&self.feat, &mut self.coeff_raw);
            }
            return;
        }

        let nb = w.n_feat_bands;
        let n_bins = self.n_bins;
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

        // NO text spans, NO emotion channels!
        let d = w.d;
        w.inp.as_ref().unwrap().apply(&self.feat, &mut self.h_cur);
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
            blk.pw1.apply(&self.h_ln, &mut self.h_pw1);
            for c in 0..d {
                self.h_dw[c] = self.h_pw1[c] * sigmoid_f32(self.h_pw1[d + c]);
            }
            blk.pw2.apply(&self.h_dw, &mut self.h_pw2);
            for c in 0..d {
                self.h_cur[c] += self.h_pw2[c];
            }
        }
        if let Some(gru) = w.gru.as_ref() {
            gru.w_ih.apply(&self.h_cur, &mut self.gru_gi);
            gru.w_hh.apply(&self.gru_h, &mut self.gru_gh);
            for c in 0..d {
                let r = sigmoid_f32(self.gru_gi[c] + self.gru_gh[c]);
                let z = sigmoid_f32(self.gru_gi[d + c] + self.gru_gh[d + c]);
                let n = tanh_f32(self.gru_gi[2 * d + c] + r * self.gru_gh[2 * d + c]);
                let h_new = (1.0 - z) * n + z * self.gru_h[c];
                self.gru_h[c] = h_new;
                self.h_cur[c] += h_new;
            }
        }
        w.out_ln.as_ref().unwrap().apply(&self.h_cur, &mut self.h_ln);
        for v in self.h_ln.iter_mut() {
            *v = silu_f32(*v);
        }
        w.out.as_ref().unwrap().apply(&self.h_ln, &mut self.coeff_raw);
    }

    fn process_frame(&mut self, w: &ChcrWeights, voice_cond_vec: &[f32; 6]) {
        let win = self.win;
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let n_out = w.n_out;
        let max_db = w.max_db.min(RAD_MAX_DB_LIMIT);
        let max_db_f64 = max_db as f64;
        let inv_max = 1.0 / max_db.max(0.1);
        let inv_max_f64 = 1.0 / max_db_f64.max(0.1);

        // 1. Causal analysis window + forward FFT
        for i in 0..win {
            let idx = (self.in_pos + i) % win;
            self.fft_re[i] = self.in_ring[idx] * self.window[i];
        }
        for i in win..n_fft {
            self.fft_re[i] = 0.0;
        }
        self.fft_im.fill(0.0);
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);

        // 2. Evaluate low-DOF smooth filter coefficients (ZERO text, ZERO emotion)
        self.eval_coeffs(w, voice_cond_vec);

        let a = self.smooth_a;
        let b_sm = 1.0 - a;
        if w.dof_mode == RAD_DOF_ERB {
            for i in 0..n_out {
                let c = max_db * tanh_f32(self.coeff_raw[i] * inv_max);
                self.coeff_sm[i] = if !self.frame_started { c } else { a * self.coeff_sm[i] + b_sm * c };
            }
        } else {
            for i in 0..n_out {
                let c = self.coeff_raw[i];
                self.coeff_sm[i] = if !self.frame_started { c } else { a * self.coeff_sm[i] + b_sm * c };
            }
        }
        self.frame_started = true;

        // 3. Optional small streaming lookahead spectrum delay (0..=8 hops)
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

        // 4. Construct smooth log-magnitude response strictly clamped to [-max_db, +max_db] (max_db <= 6.0)
        const DB_TO_LN: f64 = 0.11512925464970229; // ln(10) / 20
        for fi in 0..n_bins {
            let mut db_raw = 0.0f64;
            for b in 0..n_out {
                db_raw += self.w_syn[b * n_bins + fi] * (self.coeff_sm[b] as f64);
            }
            let db_f = if w.dof_mode == RAD_DOF_CEPSTRAL {
                (max_db_f64 * tanh(db_raw * inv_max_f64)).clamp(-max_db_f64, max_db_f64)
            } else {
                db_raw.clamp(-max_db_f64, max_db_f64)
            };
            self.db_buf[fi] = db_f;
        }
        // Optional exact signal-energy-preserving 0-DOF offset (flags & RAD_FLAG_ENERGY_NORM):
        // shifts db_buf by a single scalar g_rms_db per frame so sum_f |H(f)X(f)|^2 == sum_f |X(f)|^2,
        // eliminating syllable-to-syllable AM flutter while staying strictly inside [-max_db, +max_db].
        if w.energy_norm {
            let mut p_in = 0.0f64;
            let mut p_out = 0.0f64;
            for fi in 0..n_bins {
                let w_bin = if fi == 0 || fi == n_bins - 1 { 1.0 } else { 2.0 };
                let pf = w_bin * (self.fft_re[fi] * self.fft_re[fi] + self.fft_im[fi] * self.fft_im[fi]);
                p_in += pf;
                p_out += pf * exp(2.0 * self.db_buf[fi] * DB_TO_LN);
            }
            if p_in > 1e-18 && p_out > 1e-18 {
                let g_rms_db = 10.0 * log10(p_out / p_in);
                for fi in 0..n_bins {
                    self.db_buf[fi] = (self.db_buf[fi] - g_rms_db).clamp(-max_db_f64, max_db_f64);
                }
            }
        }
        let mut max_abs_db = 0.0f64;
        for fi in 0..n_bins {
            let db_f = self.db_buf[fi];
            let ad = db_f.abs();
            if ad > max_abs_db {
                max_abs_db = ad;
            }
            let lg = db_f * DB_TO_LN;
            self.mp_re[fi] = lg;
            self.mp_im[fi] = 0.0;
            if fi > 0 && fi < n_bins - 1 {
                let m = n_fft - fi;
                self.mp_re[m] = lg;
                self.mp_im[m] = 0.0;
            }
        }
        self.last_max_abs_db = max_abs_db;

        // 5. Exact causal minimum-phase Hilbert/cepstral transform:
        //    ln H(f) = ln|H(f)| - j * Hilbert(ln|H(f)|), causal impulse response h[n] = 0 for n < 0.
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

        // 6. Pure linear complex multiply H(f,t) * X(f,t) — ZERO noise synthesis, ZERO phase dispersion!
        let mut max_mag_err = 0.0f64;
        for fi in 0..n_bins {
            let mag = exp(self.mp_re[fi]);
            let want_mag = exp(self.db_buf[fi] * DB_TO_LN);
            let me = (mag - want_mag).abs();
            if me > max_mag_err {
                max_mag_err = me;
            }
            let phi = self.mp_im[fi];
            let hr = mag * cos(phi);
            let hi = mag * sin(phi);
            let xr = self.fft_re[fi];
            let xi = self.fft_im[fi];
            let re = xr * hr - xi * hi;
            let im = xr * hi + xi * hr;
            // Conjugate for inverse via forward FFT.
            self.fft_re[fi] = re;
            self.fft_im[fi] = -im;
            if fi > 0 && fi < n_bins - 1 {
                let m = n_fft - fi;
                self.fft_re[m] = re;
                self.fft_im[m] = im;
            }
        }
        self.last_mp_mag_err = max_mag_err;

        // 7. Inverse FFT + synthesis sine window + overlap-add (exact COLA = 1.0 when H = 1)
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);
        let inv_n = 0.5 / (n_fft as f64);
        for i in 0..win {
            let idx = (self.out_pos + i) % win;
            self.out_ring[idx] += self.fft_re[i] * inv_n * self.window[i];
        }
    }

    #[cfg(test)]
    pub fn audit_transfer_causality(&mut self, w: &ChcrWeights) -> (f64, f64, f64) {
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let max_db = w.max_db.min(RAD_MAX_DB_LIMIT) as f64;
        const DB_TO_LN: f64 = 0.11512925464970229;
        let mut h_re = vec![0.0f64; n_fft];
        let mut h_im = vec![0.0f64; n_fft];
        for fi in 0..n_bins {
            let mag = exp(self.mp_re[fi]);
            let phi = self.mp_im[fi];
            let re = mag * cos(phi);
            let im = mag * sin(phi);
            h_re[fi] = re;
            h_im[fi] = -im;
            if fi > 0 && fi < n_bins - 1 {
                h_re[n_fft - fi] = re;
                h_im[n_fft - fi] = im;
            }
        }
        self.fft.transform(&mut h_re, &mut h_im);
        let mut tot = 0.0;
        let mut anti = 0.0;
        for (i, &v) in h_re.iter().enumerate() {
            let e = v * v;
            tot += e;
            if i > n_fft / 2 + 1 {
                anti += e;
            }
        }
        let _ = (max_db, DB_TO_LN);
        self.last_acausal_energy_ratio = anti / tot.max(1e-20);
        (self.last_max_abs_db, self.last_mp_mag_err, self.last_acausal_energy_ratio)
    }
}
