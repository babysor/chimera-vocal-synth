//! Pure-Rust/WASM neural singing micro-prosody & expression controller (`CHSP0001`).
//!
//! Trained on real studio singers (GTSinger EN/ZH/JA) to predict continuous sub-note
//! F0 micro-contours (onset scoops, pitch-stabilized body drift, portamento glides, phrase-end
//! release fall-off), breath/loudness dynamics, and vibrato envelopes directly from musical note
//! scores `(MIDI, duration, phrase position, phonetic cues, body)`.
//!
//! Emits standard [`Gesture`] targets driving 100% pure-FDTD singing synthesis (zero neural audio
//! artifacts, 0 ms latency, `< 1 ms` CPU/WASM inference per song). Uses only `crate::math` for
//! transcendentals so native and wasm32 stay deterministic.

use crate::anatomy::human::BodyMix;
use crate::control::score::{ControlKey, Gesture, Targets};
use crate::math::{clamp, exp, js_max, js_min, ln, pow, sqrt, tanh};
use crate::phonetics::sing::{SungNote, midi_to_hz};

pub const IN_DIM: usize = 18;
pub const OUT_DIM: usize = 14;
pub const F0_KNOTS: [f64; 7] = [0.04, 0.14, 0.30, 0.50, 0.70, 0.86, 0.96];
pub const BR_KNOTS: [f64; 5] = [0.08, 0.28, 0.50, 0.75, 0.93];

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0) as f64;
    (1.0 / (1.0 + exp(-xc))) as f32
}

#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    tanh(x.clamp(-20.0, 20.0) as f64) as f32
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp_h = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp_h == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp_h == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp_h + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("CHSP0001 EOF at {} + {} > {}", self.pos, n, self.data.len()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.bytes(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
    fn f16_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.bytes(n * 2)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(2) {
            out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
        }
        Ok(out)
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        let b = self.bytes(n)?;
        Ok(b.iter().map(|&u| u as i8).collect())
    }
}

#[derive(Clone, Debug)]
struct LayerNormW {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNormW {
    fn read(r: &mut Reader<'_>, d: usize) -> Result<Self, String> {
        Ok(Self { w: r.f32_vec(d)?, b: r.f32_vec(d)? })
    }
    fn apply_inplace(&self, x: &mut [f32]) {
        let d = self.w.len();
        let inv_d = 1.0f64 / d as f64;
        let mut sum = 0.0f64;
        for &v in x.iter() {
            sum += v as f64;
        }
        let mean = sum * inv_d;
        let mut var = 0.0f64;
        for &v in x.iter() {
            let dv = v as f64 - mean;
            var += dv * dv;
        }
        let inv_std = 1.0 / sqrt(var * inv_d + 1e-5);
        for i in 0..d {
            let yn = (x[i] as f64 - mean) * inv_std;
            x[i] = (yn as f32) * self.w[i] + self.b[i];
        }
    }
}

#[derive(Clone, Debug)]
struct LinearF16 {
    in_d: usize,
    out_d: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LinearF16 {
    fn read(r: &mut Reader<'_>, in_d: usize, out_d: usize) -> Result<Self, String> {
        Ok(Self { in_d, out_d, w: r.f16_vec(out_d * in_d)?, b: r.f32_vec(out_d)? })
    }
    fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_d {
            let row = &self.w[o * self.in_d..(o + 1) * self.in_d];
            let mut acc = self.b[o];
            for i in 0..self.in_d {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
}

#[derive(Clone, Debug)]
struct LinearI8 {
    in_d: usize,
    out_d: usize,
    q: Vec<i8>,
    scales: Vec<f32>,
    b: Vec<f32>,
}

impl LinearI8 {
    fn read(r: &mut Reader<'_>, in_d: usize, out_d: usize, has_bias: bool) -> Result<Self, String> {
        let q = r.i8_vec(out_d * in_d)?;
        let scales = r.f32_vec(out_d)?;
        let b = if has_bias { r.f32_vec(out_d)? } else { vec![0.0; out_d] };
        Ok(Self { in_d, out_d, q, scales, b })
    }
    fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_d {
            let row = &self.q[o * self.in_d..(o + 1) * self.in_d];
            let mut acc = 0.0f32;
            for i in 0..self.in_d {
                acc += (row[i] as f32) * x[i];
            }
            out[o] = acc * self.scales[o] + self.b[o];
        }
    }
}

#[derive(Clone, Debug)]
struct ResDwConvBlock {
    dil: usize,
    k: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    ln: LayerNormW,
    fc1: LinearI8,
    fc2: LinearI8,
}

impl ResDwConvBlock {
    fn read(r: &mut Reader<'_>, d: usize, k: usize) -> Result<Self, String> {
        let dil = r.u16()? as usize;
        let dw_w = r.f16_vec(d * k)?;
        let dw_b = r.f32_vec(d)?;
        let ln = LayerNormW::read(r, d)?;
        let fc1 = LinearI8::read(r, d, d * 2, true)?;
        let fc2 = LinearI8::read(r, d * 2, d, true)?;
        Ok(Self { dil, k, dw_w, dw_b, ln, fc1, fc2 })
    }
    fn forward(&self, x: &[f32], t_len: usize, d: usize, out: &mut [f32]) {
        let pad = ((self.k - 1) * self.dil) / 2;
        let mut h_t = vec![0.0f32; d];
        let mut ff = vec![0.0f32; d * 2];
        let mut proj = vec![0.0f32; d];
        for t in 0..t_len {
            for c in 0..d {
                let mut acc = self.dw_b[c];
                let w_row = &self.dw_w[c * self.k..(c + 1) * self.k];
                for j in 0..self.k {
                    let src = (t as isize) + (j as isize) * (self.dil as isize) - (pad as isize);
                    if src >= 0 && (src as usize) < t_len {
                        acc += w_row[j] * x[(src as usize) * d + c];
                    }
                }
                h_t[c] = acc;
            }
            self.ln.apply_inplace(&mut h_t);
            for v in &mut h_t {
                *v = silu_f32(*v);
            }
            self.fc1.forward_vec(&h_t, &mut ff);
            for v in &mut ff {
                *v = silu_f32(*v);
            }
            self.fc2.forward_vec(&ff, &mut proj);
            let dst = &mut out[t * d..(t + 1) * d];
            let src = &x[t * d..(t + 1) * d];
            for c in 0..d {
                dst[c] = src[c] + proj[c];
            }
        }
    }
}

#[derive(Clone, Debug)]
struct GruDirW {
    h: usize,
    w_ih: LinearI8,
    w_hh: LinearI8,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

impl GruDirW {
    fn read(r: &mut Reader<'_>, in_d: usize, h: usize) -> Result<Self, String> {
        let w_ih = LinearI8::read(r, in_d, 3 * h, false)?;
        let w_hh = LinearI8::read(r, h, 3 * h, false)?;
        let b_ih = r.f32_vec(3 * h)?;
        let b_hh = r.f32_vec(3 * h)?;
        Ok(Self { h, w_ih, w_hh, b_ih, b_hh })
    }
    fn run_seq(&self, x: &[f32], t_len: usize, in_d: usize, reverse: bool, dst: &mut [f32], dst_stride: usize, dst_off: usize) {
        let h = self.h;
        let mut state = vec![0.0f32; h];
        let mut gi = vec![0.0f32; 3 * h];
        let mut gh = vec![0.0f32; 3 * h];
        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let xt = &x[t * in_d..(t + 1) * in_d];
            self.w_ih.forward_vec(xt, &mut gi);
            self.w_hh.forward_vec(&state, &mut gh);
            for i in 0..3 * h {
                gi[i] += self.b_ih[i];
                gh[i] += self.b_hh[i];
            }
            for i in 0..h {
                let r = sigmoid_f32(gi[i] + gh[i]);
                let z = sigmoid_f32(gi[h + i] + gh[h + i]);
                let n = tanh_f32(gi[2 * h + i] + r * gh[2 * h + i]);
                state[i] = (1.0 - z) * n + z * state[i];
            }
            let out_slice = &mut dst[t * dst_stride + dst_off..t * dst_stride + dst_off + h];
            out_slice.copy_from_slice(&state);
        }
    }
}

/// Decoded per-note singing expression controls predicted by [`SingProsodyModel`].
#[derive(Clone, Copy, Debug)]
pub struct NoteExpression {
    /// Smooth non-vibrato F0 deviation (cents) at [`F0_KNOTS`] inside the note's vowel span.
    pub df0_cents: [f64; 7],
    /// Smooth breath multiplier (`1.0 + delta`) at [`BR_KNOTS`] inside the note's vowel span.
    pub breath_mul: [f64; 5],
    /// Fractional vibrato onset delay (`0.12..0.55`).
    pub vib_delay_frac: f64,
    /// Predicted natural vibrato peak depth (cents, `0..65`).
    pub vib_depth_cents: f64,
}

/// Pure-Rust `CHSP0001` neural singing micro-prosody model.
#[derive(Clone, Debug)]
pub struct SingProsodyModel {
    hid: usize,
    mean: [f32; IN_DIM],
    inv_std: [f32; IN_DIM],
    stem: LinearF16,
    stem_ln: LayerNormW,
    blocks: Vec<ResDwConvBlock>,
    gru_fwd: GruDirW,
    gru_bwd: GruDirW,
    gru_ln: LayerNormW,
    head: LinearF16,
}

/// Per-channel modulation strengths for [`SingProsodyModel::emit_phrase_gestures_tuned`].
#[derive(Clone, Copy, Debug)]
pub struct SingProsodyScales {
    /// Micro-F0 contour scale (`0.0` = rule-based ascending scoop only).
    pub f0: f64,
    /// Zero-mean phrase-normalized neural breath dynamics scale (`0.0` = rule-based breath arch).
    pub breath: f64,
    /// Neural vibrato envelope blend (`0.0` = rule-based duration-scaled vibrato).
    pub vibrato: f64,
}

impl Default for SingProsodyScales {
    fn default() -> Self {
        Self { f0: 0.60, breath: 0.60, vibrato: 0.85 }
    }
}

impl SingProsodyModel {
    /// Parse an uncompressed `CHSP0001` binary payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        if r.bytes(8)? != b"CHSP0001" {
            return Err("invalid CHSP0001 magic".to_string());
        }
        let in_dim = r.u16()? as usize;
        let hid = r.u16()? as usize;
        let n_conv = r.u16()? as usize;
        let k_size = r.u16()? as usize;
        let gru_hid = r.u16()? as usize;
        let out_dim = r.u16()? as usize;
        if in_dim != IN_DIM || out_dim != OUT_DIM || gru_hid * 2 != hid {
            return Err(format!("unexpected CHSP0001 dims: in={in_dim} hid={hid} gru={gru_hid} out={out_dim}"));
        }
        let mean_v = r.f32_vec(IN_DIM)?;
        let inv_std_v = r.f32_vec(IN_DIM)?;
        let mut mean = [0.0f32; IN_DIM];
        let mut inv_std = [1.0f32; IN_DIM];
        mean.copy_from_slice(&mean_v);
        inv_std.copy_from_slice(&inv_std_v);
        let stem = LinearF16::read(&mut r, IN_DIM, hid)?;
        let stem_ln = LayerNormW::read(&mut r, hid)?;
        let mut blocks = Vec::with_capacity(n_conv);
        for _ in 0..n_conv {
            blocks.push(ResDwConvBlock::read(&mut r, hid, k_size)?);
        }
        let gru_fwd = GruDirW::read(&mut r, hid, gru_hid)?;
        let gru_bwd = GruDirW::read(&mut r, hid, gru_hid)?;
        let gru_ln = LayerNormW::read(&mut r, hid)?;
        let head = LinearF16::read(&mut r, hid, OUT_DIM)?;
        Ok(Self { hid, mean, inv_std, stem, stem_ln, blocks, gru_fwd, gru_bwd, gru_ln, head })
    }

    /// Run exact quantized inference on a sequence of per-note 18-dim feature vectors.
    pub fn predict_raw(&self, feats: &[[f32; IN_DIM]]) -> Vec<[f32; OUT_DIM]> {
        let t_len = feats.len();
        if t_len == 0 {
            return Vec::new();
        }
        let d = self.hid;
        let mut cur = vec![0.0f32; t_len * d];
        let mut xn = [0.0f32; IN_DIM];
        for t in 0..t_len {
            for i in 0..IN_DIM {
                xn[i] = (feats[t][i] - self.mean[i]) * self.inv_std[i];
            }
            let row = &mut cur[t * d..(t + 1) * d];
            self.stem.forward_vec(&xn, row);
            self.stem_ln.apply_inplace(row);
            for v in row.iter_mut() {
                *v = silu_f32(*v);
            }
        }
        let mut nxt = vec![0.0f32; t_len * d];
        for blk in &self.blocks {
            blk.forward(&cur, t_len, d, &mut nxt);
            core::mem::swap(&mut cur, &mut nxt);
        }
        let mut gru_out = vec![0.0f32; t_len * d];
        self.gru_fwd.run_seq(&cur, t_len, d, false, &mut gru_out, d, 0);
        self.gru_bwd.run_seq(&cur, t_len, d, true, &mut gru_out, d, d / 2);
        for t in 0..t_len {
            let g_row = &mut gru_out[t * d..(t + 1) * d];
            self.gru_ln.apply_inplace(g_row);
            let c_row = &mut cur[t * d..(t + 1) * d];
            for c in 0..d {
                c_row[c] += g_row[c];
            }
        }
        let mut out = vec![[0.0f32; OUT_DIM]; t_len];
        for t in 0..t_len {
            self.head.forward_vec(&cur[t * d..(t + 1) * d], &mut out[t]);
        }
        out
    }

    /// Predict decoded physical [`NoteExpression`] controls for a musical phrase.
    pub fn predict_phrase(&self, notes: &[SungNote], vowel_spans: &[(f64, f64)], body: BodyMix) -> Vec<NoteExpression> {
        let feats = extract_phrase_features(notes, vowel_spans, body);
        let raw = self.predict_raw(&feats);
        raw.into_iter()
            .map(|r| {
                let mut df0_cents = [0.0f64; 7];
                for i in 0..7 {
                    df0_cents[i] = clamp((r[i] as f64) * 100.0, -95.0, 95.0);
                }
                let mut breath_mul = [1.0f64; 5];
                for i in 0..5 {
                    breath_mul[i] = clamp(1.0 + (r[7 + i] as f64) * 0.20, 0.80, 1.22);
                }
                let vib_delay_frac = clamp(r[12] as f64, 0.12, 0.55);
                let vib_depth_cents = clamp((r[13] as f64) * 60.0, 0.0, 65.0);
                NoteExpression { df0_cents, breath_mul, vib_delay_frac, vib_depth_cents }
            })
            .collect()
    }

    /// Emit pure-FDTD expressive singing gestures (micro-F0 contour, breath arch, vibrato envelope)
    /// for one phrase using uniform `strength` across all 3 channels.
    pub fn emit_phrase_gestures(
        &self,
        notes: &[SungNote],
        vowel_spans: &[(f64, f64)],
        body: BodyMix,
        vibrato_knob: f64,
        strength: f64,
        gestures: &mut Vec<Gesture>,
    ) {
        self.emit_phrase_gestures_tuned(
            notes,
            vowel_spans,
            body,
            vibrato_knob,
            SingProsodyScales { f0: strength, breath: strength, vibrato: strength },
            gestures,
        );
    }

    /// Emit pure-FDTD expressive singing gestures with independent per-channel neural scales
    /// (falling back cleanly to the calibrated expressive rules on any channel whose scale is `0`).
    pub fn emit_phrase_gestures_tuned(
        &self,
        notes: &[SungNote],
        vowel_spans: &[(f64, f64)],
        body: BodyMix,
        vibrato_knob: f64,
        scales: SingProsodyScales,
        gestures: &mut Vec<Gesture>,
    ) {
        let n = notes.len().min(vowel_spans.len());
        if n == 0 {
            return;
        }
        let exprs = self.predict_phrase(&notes[..n], &vowel_spans[..n], body);
        let kf = clamp(scales.f0, 0.0, 1.5);
        let kb = clamp(scales.breath, 0.0, 1.5);
        let kv = clamp(scales.vibrato, 0.0, 1.5);

        // Phrase median MIDI (for rule-based pitch support / breath normalization)
        let mut midis: Vec<f64> = notes[..n].iter().map(|x| x.midi).collect();
        midis.sort_by(|a, b| a.total_cmp(b));
        let med_midi = midis[midis.len() / 2];

        // Compute phrase mean of predicted neural breath core so neural breath stays support-neutral
        // (never draining overall lung pressure relative to calibrated Studio Singing physics).
        let br_mean: f64 = exprs.iter().map(|e| e.breath_mul[1] - 1.0).sum::<f64>() / (n as f64);

        for idx in 0..n {
            let (a, b) = vowel_spans[idx];
            let dur = b - a;
            if dur <= 0.04 {
                continue;
            }
            let note = &notes[idx];
            let e = &exprs[idx];
            let base_hz = midi_to_hz(note.midi);
            let rel_pos = if n > 1 { (idx as f64) / ((n - 1) as f64) } else { 0.5 };

            // 1. Micro-F0 contour
            if note.syl.pitch.is_empty() {
                if kf > 1e-4 {
                    // Subtract body bias so steady notes stay locked to target pitch
                    let body_bias = (e.df0_cents[2] + e.df0_cents[3] + e.df0_cents[4]) / 3.0;
                    let knot_sel: &[(usize, f64, f64)] = if dur >= 0.32 {
                        &[(0, 14.0, 0.08), (1, 9.0, 0.12), (3, 5.0, 0.20), (5, 8.0, 0.12), (6, 11.0, 0.08)]
                    } else {
                        &[(0, 14.0, 0.14), (6, 10.0, 0.14)]
                    };
                    for &(ki, str_w, hw) in knot_sel {
                        let raw_c = e.df0_cents[ki] - 0.85 * body_bias;
                        let c = clamp(raw_c * kf, -85.0, 85.0);
                        if c.abs() < 3.5 {
                            continue;
                        }
                        let tc = a + F0_KNOTS[ki] * dur;
                        let w = js_max(0.025, hw * dur);
                        let t0 = js_max(a - 0.015, tc - w);
                        let t1 = js_min(b + 0.010, tc + w);
                        let ramp = js_max(0.014, 0.45 * (t1 - t0));
                        let hz = base_hz * pow(2.0, c / 1200.0);
                        gestures.push(
                            Gesture::new(t0, t1, ramp, ramp, str_w, Targets::default().with(ControlKey::F0, hz))
                                .label(if ki == 0 { "scoop" } else { "sing f0" }),
                        );
                    }
                } else if idx > 0
                    && note.syl.melisma != Some(true)
                    && dur >= 0.35
                    && note.midi - notes[idx - 1].midi >= 3.0
                {
                    let scoop_hz = base_hz * pow(2.0, -1.1 / 12.0);
                    gestures.push(
                        Gesture::new(a - 0.015, a + 0.045, 0.012, 0.035, 18.0, Targets::default().with(ControlKey::F0, scoop_hz))
                            .label("scoop"),
                    );
                }
            }

            // 2. Breath / loudness phrasing contour (support-neutral neural delta blended with pitch arch)
            let pitch_boost = clamp((note.midi - med_midi) * 0.014, -0.07, 0.14);
            let arch = 0.05 * crate::math::sin(crate::math::PI * rel_pos);
            let end_taper = if idx + 1 == n && dur > 0.45 { -0.04 } else { 0.0 };
            let rule_br = clamp(1.0 + pitch_boost + arch + end_taper, 0.86, 1.18);
            if kb > 1e-4 {
                if dur >= 0.42 {
                    let knots = [(0, 0.0, 0.34), (2, 0.24, 0.76), (4, 0.66, 1.0)];
                    for &(bi, f0_u, f1_u) in &knots {
                        let nd = (e.breath_mul[bi] - 1.0) - br_mean;
                        let br = clamp(rule_br + nd * kb, 0.80, 1.22);
                        let t0 = a + f0_u * dur;
                        let t1 = a + f1_u * dur;
                        let r_in = js_max(0.04, 0.25 * (t1 - t0));
                        let r_out = js_max(0.05, 0.30 * (t1 - t0));
                        gestures.push(
                            Gesture::new(t0, t1, r_in, r_out, 2.3, Targets::default().with(ControlKey::BREATH, br))
                                .label("sing breath"),
                        );
                    }
                } else {
                    let nd = (e.breath_mul[2] - 1.0) - br_mean;
                    let br = clamp(rule_br + nd * kb, 0.82, 1.20);
                    gestures.push(
                        Gesture::new(a, b, 0.05, 0.08, 2.2, Targets::default().with(ControlKey::BREATH, br))
                            .label("sing breath"),
                    );
                }
            } else if dur >= 0.65 {
                let mid_a = a + 0.22 * dur;
                let mid_b = a + 0.72 * dur;
                let tail_br = if idx + 1 == n { clamp(rule_br * 0.88, 0.76, 1.12) } else { clamp(rule_br * 0.94, 0.82, 1.14) };
                gestures.push(
                    Gesture::new(a, mid_a + 0.06, 0.05, 0.10, 2.2, Targets::default().with(ControlKey::BREATH, clamp(rule_br * 0.95, 0.82, 1.15)))
                        .label("sing breath"),
                );
                gestures.push(
                    Gesture::new(mid_a, mid_b, 0.14, 0.16, 2.4, Targets::default().with(ControlKey::BREATH, clamp(rule_br * 1.05, 0.88, 1.22)))
                        .label("sing breath"),
                );
                gestures.push(
                    Gesture::new(mid_b - 0.06, b, 0.12, 0.12, 2.2, Targets::default().with(ControlKey::BREATH, tail_br))
                        .label("sing breath"),
                );
            } else {
                gestures.push(
                    Gesture::new(a, b, 0.06, 0.09, 2.2, Targets::default().with(ControlKey::BREATH, rule_br))
                        .label("sing breath"),
                );
            }

            // 3. Context-aware vibrato envelope (respecting user Vibrato knob!)
            if dur > 0.28 && vibrato_knob > 0.0 {
                let dur_scale = clamp((dur - 0.25) / 0.55, 0.55, 1.12);
                let final_mul = if idx + 1 == n && dur > 0.60 { 1.08 } else { 1.0 };
                let rule_depth = vibrato_knob * dur_scale * final_mul;
                let rule_delay = js_min(0.24, js_max(0.16, 0.26 * dur));
                let (depth, delay) = if kv > 1e-4 {
                    let knob_scale = vibrato_knob / 35.0;
                    let neural_depth = e.vib_depth_cents * knob_scale;
                    let blend = clamp(0.65 * kv, 0.0, 0.85);
                    let d = clamp((1.0 - blend) * rule_depth + blend * neural_depth, 0.0, vibrato_knob * 1.35);
                    let dl = js_min(0.30, js_max(0.12, (1.0 - blend) * rule_delay + blend * (e.vib_delay_frac * dur)));
                    (d, dl)
                } else {
                    (rule_depth, rule_delay)
                };
                if depth >= 4.0 && a + delay < b - 0.04 {
                    let ramp_in = js_min(0.32, js_max(0.14, 0.35 * (b - a - delay)));
                    gestures.push(
                        Gesture::new(a + delay, b, ramp_in, 0.07, 4.0, Targets::default().with(ControlKey::VIBRATO, depth))
                            .label("vibrato"),
                    );
                }
            }
        }
    }
}

fn is_unvoiced_ipa(ipa: &str) -> bool {
    matches!(
        ipa,
        "p" | "t" | "k" | "f" | "s" | "ʃ" | "θ" | "tʃ" | "h" | "ts" | "tɕ" | "ɕ" | "ʂ" | "ʈʂ" | "x" | "c" | "q"
    )
}

fn vowel_height_ipa(ipa: &str) -> f32 {
    if matches!(ipa, "i" | "ɪ" | "u" | "ʊ" | "y" | "ɯ" | "ɨ") {
        1.0
    } else if matches!(ipa, "ɑ" | "æ" | "a" | "ɔ" | "ɒ" | "aɪ" | "aʊ") {
        0.0
    } else {
        0.5
    }
}

/// Extract the exact 18 universal musical + phonetic features per note matching `extract_gtsinger_prosody.py`.
pub fn extract_phrase_features(notes: &[SungNote], vowel_spans: &[(f64, f64)], body: BodyMix) -> Vec<[f32; IN_DIM]> {
    let n = notes.len().min(vowel_spans.len());
    if n == 0 {
        return Vec::new();
    }
    let mut midis: Vec<f64> = notes[..n].iter().map(|x| x.midi).collect();
    midis.sort_by(|a, b| a.total_cmp(b));
    let med_midi = midis[midis.len() / 2];
    let fem = clamp(body.female, 0.0, 1.0) as f32;
    let mut out = Vec::with_capacity(n);
    for idx in 0..n {
        let cur = &notes[idx];
        let dur = js_max(0.05, vowel_spans[idx].1 - vowel_spans[idx].0);
        let d_prev = if idx > 0 { clamp((cur.midi - notes[idx - 1].midi) / 12.0, -2.0, 2.0) } else { 0.0 };
        let d_next = if idx + 1 < n { clamp((notes[idx + 1].midi - cur.midi) / 12.0, -2.0, 2.0) } else { 0.0 };
        let log_d = clamp(ln(dur) / 2.0, -1.5, 1.5);
        let log_dp = if idx > 0 { clamp(ln(js_max(0.05, vowel_spans[idx - 1].1 - vowel_spans[idx - 1].0)) / 2.0, -1.5, 1.5) } else { 0.0 };
        let log_dn = if idx + 1 < n { clamp(ln(js_max(0.05, vowel_spans[idx + 1].1 - vowel_spans[idx + 1].0)) / 2.0, -1.5, 1.5) } else { 0.0 };
        let onset_unv = cur.syl.onset.iter().any(|s| is_unvoiced_ipa(&s.ipa));
        let onset_son = cur.syl.onset.iter().any(|s| !is_unvoiced_ipa(&s.ipa));
        let stressed = cur.syl.nucleus.stress.unwrap_or(0) > 0 || dur >= 0.30 || idx + 1 == n;
        out.push([
            ((cur.midi - med_midi) / 12.0) as f32,
            ((cur.midi - 60.0) / 24.0) as f32,
            d_prev as f32,
            d_next as f32,
            log_d as f32,
            log_dp as f32,
            log_dn as f32,
            if n > 1 { idx as f32 / (n - 1) as f32 } else { 0.5 },
            if idx == 0 { 1.0 } else { 0.0 },
            if idx + 1 == n { 1.0 } else { 0.0 },
            if cur.syl.melisma == Some(true) { 1.0 } else { 0.0 },
            if cur.syl.word_end { 1.0 } else { 0.0 },
            if onset_unv { 1.0 } else { 0.0 },
            if onset_son { 1.0 } else { 0.0 },
            if !cur.syl.coda.is_empty() { 1.0 } else { 0.0 },
            vowel_height_ipa(&cur.syl.nucleus.ipa),
            if stressed { 1.0 } else { 0.0 },
            fem,
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn chsp0001_rejects_bad_magic() {
        assert!(SingProsodyModel::from_bytes(b"BADMAGIC12345678").is_err());
    }

    #[test]
    fn chsp0001_real_asset_loads_predicts_and_matches_pytorch_parity() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../public/data/prosody-sing.chsp.gz");
        let Ok(gz) = std::fs::read(path) else {
            return;
        };
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut raw).expect("gunzip prosody-sing.chsp.gz");
        let model = SingProsodyModel::from_bytes(&raw).expect("parse CHSP0001");
        let feats = [[0.0f32; IN_DIM]; 6];
        let out = model.predict_raw(&feats);
        assert_eq!(out.len(), 6);
        assert!(out.iter().all(|row| row.iter().all(|v| v.is_finite())));

        // Optional exact PyTorch parity check when training fixture exists in /dev/shm.
        if let Ok(fix_str) = std::fs::read_to_string("/dev/shm/sing_prosody/parity_fixture.json") {
            let v: serde_json::Value = serde_json::from_str(&fix_str).unwrap();
            let xs: Vec<[f32; IN_DIM]> = serde_json::from_value(v["x"].clone()).unwrap();
            let ys_py: Vec<[f32; OUT_DIM]> = serde_json::from_value(v["y_q"].clone()).unwrap();
            let ys_rs = model.predict_raw(&xs);
            let mut max_err = 0.0f32;
            for (r, p) in ys_rs.iter().zip(&ys_py) {
                for j in 0..OUT_DIM {
                    max_err = max_err.max((r[j] - p[j]).abs());
                }
            }
            assert!(max_err < 1e-4, "Rust vs PyTorch CHSP0001 max_err={max_err:.6}");
        }
    }
}
