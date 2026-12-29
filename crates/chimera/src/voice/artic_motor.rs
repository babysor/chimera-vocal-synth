//! Biomimetic Articulatory Motor Cortex (`CHAM0001`):
//! Pure-Rust, zero-audio-thread-allocation, `crate::math`-only temporal ConvNeXt that predicts
//! smooth continuous physical 1D FDTD vocal-tract area-field modes (`Δ log A(x,t)`), wall viscous
//! damping, acoustic tube lengths, and subglottal/glottal effort directly from the planned
//! articulatory gesture score and phoneme sequence.
//!
//! Runs ONCE at `plan()` time (off the audio thread) and uploads `[f64; 24]` frames at 5 ms
//! (200 Hz) to [`super::human_voice::HumanVoice::set_tract_field_track`].
//! Every sample of audio is still 100% solved by Chimera's physical 1D FDTD airway equations.

use std::sync::Arc;

use crate::anatomy::human::{ArticKey, BodyMix, N_ARTIC};
use crate::control::score::{Blended, ControlKey, GestureScore, N_CONTROL};
use crate::math::{PI, cos, js_max, log2, sin, sqrt, tanh};
use crate::phonetics::Plan;
use crate::phonetics::inventory::{Voicing, phoneme};

pub const ARTIC_IN_DIM: usize = 36;
pub const ARTIC_OUT_DIM: usize = 24;
pub const ARTIC_VOCAB: usize = 64;
pub const ARTIC_HOP_S: f64 = 0.005;

/// Fixed 64-symbol IPA vocabulary covering English + core IPA phonemes (0 = sil/unk).
pub const IPA_VOCAB: [&str; ARTIC_VOCAB] = [
    "",   "i",  "ɪ",  "e",  "ɛ",  "æ",  "ɑ",  "ɒ",
    "ɔ",  "o",  "ʊ",  "u",  "ʌ",  "ə",  "ɝ",  "ɚ",
    "a",  "ɐ",  "ɨ",  "ʉ",  "p",  "b",  "t",  "d",
    "k",  "g",  "ʔ",  "m",  "n",  "ŋ",  "f",  "v",
    "θ",  "ð",  "s",  "z",  "ʃ",  "ʒ",  "h",  "ɦ",
    "tʃ", "dʒ", "w",  "ɹ",  "ɻ",  "j",  "l",  "ɫ",
    "ɾ",  "r",  "ts", "dz", "x",  "ç",  "ɲ",  "ʎ",
    "aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ", "ɪə", "ɛə", "ʊə",
];

#[inline]
pub fn ipa_to_id(ipa: &str) -> u8 {
    for (idx, &sym) in IPA_VOCAB.iter().enumerate().skip(1) {
        if sym == ipa {
            return idx as u8;
        }
    }
    // Strip Unicode combining diacritics (\u{0300}..\u{036F}, e.g. English retracted/advanced
    // running-speech vowel marks \u{0320}, \u{031F}, \u{0318}) plus length/stress/aspiration marks.
    let mut cleaned = [0u8; 16];
    let mut len = 0usize;
    for ch in ipa.chars() {
        let cp = ch as u32;
        if (0x0300..=0x036F).contains(&cp) || matches!(ch, 'ː' | 'ˈ' | 'ˌ' | 'ʰ' | '͡' | '͜') {
            continue;
        }
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf).as_bytes();
        if len + s.len() <= cleaned.len() {
            cleaned[len..len + s.len()].copy_from_slice(s);
            len += s.len();
        }
    }
    if let Ok(base) = core::str::from_utf8(&cleaned[..len]) {
        for (idx, &sym) in IPA_VOCAB.iter().enumerate().skip(1) {
            if sym == base {
                return idx as u8;
            }
        }
        // Fallback: match first character if multi-char compound
        if let Some(first) = base.chars().next() {
            let mut buf = [0u8; 4];
            let fs = first.encode_utf8(&mut buf);
            for (idx, &sym) in IPA_VOCAB.iter().enumerate().skip(1) {
                if sym == fs {
                    return idx as u8;
                }
            }
        }
    }
    0
}

#[inline]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

/// Extract deterministic 5 ms (200 Hz) articulatory plan features (`[T, 36]` f32 + `[T]` IPA IDs)
/// used identically during training and pure-Rust inference.
pub fn extract_artic_features(
    plan: &Plan,
    tail: f64,
    mix: BodyMix,
    base_f0: f64,
    hop_s: f64,
) -> (Vec<[f32; ARTIC_IN_DIM]>, Vec<u8>) {
    let hop = clamp_f64(hop_s, 0.001, 0.050);
    let n_frames = ((plan.end + tail) / hop).ceil().max(1.0) as usize;
    let body = mix.body();
    let is_female = if mix.female >= 0.5 || base_f0 > 145.0 { 1.0 } else { 0.0 };
    let body_scale = body.scale;
    let log_f0_spk = log2(js_max(50.0, base_f0) / 140.0);

    let mut score = GestureScore::new();
    score.add_all(&plan.gestures);
    let mut blend = [Blended::default(); N_CONTROL];
    let segs = &plan.segments;
    let plan_t0 = segs.first().map_or(0.0, |s| s.t0);
    let span = js_max(1e-6, plan.end - plan_t0);

    let mut feats = Vec::with_capacity(n_frames);
    let mut ipa_ids = Vec::with_capacity(n_frames);
    let mut si = 0usize;

    for k in 0..n_frames {
        let t = k as f64 * hop;
        score.blend_all(t, &mut blend);
        let mut row = [0.0f64; ARTIC_IN_DIM];
        let pf = blend[ControlKey::F0.index()];
        let hz = if pf.weight > 0.0 { pf.value } else { base_f0 };
        row[0] = log2(js_max(0.25, hz / js_max(40.0, base_f0)));
        row[1] = blend[ControlKey::BREATH.index()].value;
        row[2] = blend[ControlKey::ABDUCTION.index()].value;
        row[3] = blend[ControlKey::CLOSURE.index()].value;
        for key in ArticKey::ALL {
            row[4 + key.index()] = blend[ControlKey::Artic(key).index()].value;
        }
        debug_assert_eq!(4 + N_ARTIC, 21);

        while si < segs.len() && t >= segs[si].t1 {
            si += 1;
        }
        let mut id = 0u8;
        if si < segs.len() && t >= segs[si].t0 {
            let s = &segs[si];
            let silent = matches!(s.kind.as_str(), "silence" | "pause" | "sil")
                || matches!(s.ipa.as_str(), "" | "_");
            if !silent {
                id = ipa_to_id(&s.ipa);
                let manner = match s.kind.as_str() {
                    "vowel" => 1,
                    "stop" => 2,
                    "nasal" => 3,
                    "fricative" => 4,
                    "affricate" => 5,
                    "approximant" => 6,
                    "lateral" => 7,
                    "tap" => 8,
                    "trill" => 9,
                    "glottal" if s.ipa == "h" => 4,
                    "glottal" => 10,
                    _ => 0,
                };
                let voiceless = phoneme(&s.ipa, mix).is_some_and(|d| d.voicing == Voicing::Voiceless);
                let dur = js_max(1e-4, s.t1 - s.t0);
                let u = clamp_f64((t - s.t0) / dur, 0.0, 1.0);
                row[21] = if manner == 1 { 1.0 } else { 0.0 };
                row[22] = if matches!(manner, 1 | 3 | 6 | 7) { 1.0 } else { 0.0 };
                row[23] = if voiceless { 1.0 } else { 0.0 };
                row[24] = manner as f64 / 10.0;
                row[25] = s.stress.unwrap_or(0) as f64 / 2.0;
                row[26] = u;
                row[27] = sin(PI * u);
                row[28] = cos(PI * u);
                row[29] = log2(clamp_f64(dur * 1000.0, 10.0, 600.0) / 80.0);
            }
        }
        row[30] = clamp_f64((t - plan_t0) / span, 0.0, 1.0);
        row[31] = if t >= plan.end - 0.16 && t <= plan.end + 0.05 { 1.0 } else { 0.0 };
        row[32] = body_scale;
        row[33] = is_female;
        row[34] = log_f0_spk;
        row[35] = 0.0;

        feats.push(row.map(|x| {
            let v = x as f32;
            if v.is_finite() { v } else { 0.0 }
        }));
        ipa_ids.push(id);
    }
    (feats, ipa_ids)
}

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
    dw_w: Vec<f32>,  // [d, kernel]
    dw_b: Vec<f32>,  // [d]
    ln: LayerNormW,
    pw1: QLinear,    // d -> h
    pw2: QLinear,    // h -> d
    gamma: Vec<f32>, // [d]
}

#[derive(Clone, Debug)]
pub struct ArticMotorWeights {
    pub d_model: usize,
    pub hidden: usize,
    pub hop_s: f64,
    in_mean: [f32; ARTIC_IN_DIM],
    in_inv_std: [f32; ARTIC_IN_DIM],
    stem: QLinear,
    ipa_emb: Vec<f32>, // [ARTIC_VOCAB * d_model]
    stem_ln: LayerNormW,
    blocks: Vec<ConvNeXtBlock>,
    head_ln: LayerNormW,
    head: QLinear,
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    let xd = x as f64;
    let inner = 0.7978845608028654 * (xd + 0.044715 * xd * xd * xd);
    (0.5 * xd * (1.0 + tanh(inner))) as f32
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("CHAM0001 truncated at byte {} (need {n})", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        let b = self.take(n)?;
        Ok(b.iter().map(|&x| x as i8).collect())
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

impl ArticMotorWeights {
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != b"CHAM0001" {
            return Err("invalid CHAM0001 magic".into());
        }
        let d_model = r.u32()? as usize;
        let hidden = r.u32()? as usize;
        let n_blocks = r.u32()? as usize;
        let in_dim = r.u32()? as usize;
        let out_dim = r.u32()? as usize;
        let vocab = r.u32()? as usize;
        let hop_ms = r.f32()? as f64;
        if in_dim != ARTIC_IN_DIM || out_dim != ARTIC_OUT_DIM || vocab != ARTIC_VOCAB {
            return Err(format!("CHAM0001 dim mismatch: in={in_dim} out={out_dim} vocab={vocab}"));
        }
        let mean_v = r.f32_vec(ARTIC_IN_DIM)?;
        let inv_v = r.f32_vec(ARTIC_IN_DIM)?;
        let mut in_mean = [0.0f32; ARTIC_IN_DIM];
        let mut in_inv_std = [1.0f32; ARTIC_IN_DIM];
        in_mean.copy_from_slice(&mean_v);
        in_inv_std.copy_from_slice(&inv_v);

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
        let head = r.qlinear(ARTIC_OUT_DIM, d_model)?;
        Ok(Arc::new(Self {
            d_model,
            hidden,
            hop_s: clamp_f64(hop_ms * 1e-3, 0.001, 0.050),
            in_mean,
            in_inv_std,
            stem,
            ipa_emb,
            stem_ln,
            blocks,
            head_ln,
            head,
        }))
    }

    /// Run offline/plan-time forward pass to predict `[T, 24]` smooth physical FDTD commands.
    pub fn predict(&self, feats: &[[f32; ARTIC_IN_DIM]], ipa_ids: &[u8]) -> Vec<[f64; ARTIC_OUT_DIM]> {
        let t_len = feats.len();
        if t_len == 0 {
            return Vec::new();
        }
        let d = self.d_model;
        let mut x = vec![0.0f32; t_len * d];
        let mut tmp_in = [0.0f32; ARTIC_IN_DIM];
        let mut tmp_d = vec![0.0f32; d];
        for t in 0..t_len {
            for c in 0..ARTIC_IN_DIM {
                tmp_in[c] = (feats[t][c] - self.in_mean[c]) * self.in_inv_std[c];
            }
            self.stem.matvec(&tmp_in, &mut tmp_d);
            let id = (ipa_ids.get(t).copied().unwrap_or(0) as usize).min(ARTIC_VOCAB - 1);
            let emb = &self.ipa_emb[id * d..(id + 1) * d];
            for c in 0..d {
                tmp_d[c] += emb[c];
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

        let mut raw = vec![[0.0f64; ARTIC_OUT_DIM]; t_len];
        let mut y_out = [0.0f32; ARTIC_OUT_DIM];
        for t in 0..t_len {
            self.head_ln.apply(&x[t * d..(t + 1) * d], &mut tmp_d);
            self.head.matvec(&tmp_d, &mut y_out);
            // Force ch[0] = 0.0 (zero-mean log-area perturbation -> invariant glottal impedance!)
            raw[t][0] = 0.0;
            for m in 1..16 {
                raw[t][m] = clamp_f64(y_out[m] as f64, -0.85, 0.85);
            }
            raw[t][16] = clamp_f64(y_out[16] as f64, -0.30, 0.65);
            raw[t][17] = clamp_f64(y_out[17] as f64, -0.25, 0.35);
            raw[t][18] = clamp_f64(y_out[18] as f64, -0.14, 0.14);
            raw[t][19] = clamp_f64(y_out[19] as f64, -0.14, 0.14);
            // Ch 20: dropout-free physiological vocal-fold vibratory amplitude (full -14..+4.8 dB dynamics!)
            raw[t][20] = clamp_f64(y_out[20] as f64, -1.60, 0.55);
            raw[t][21] = clamp_f64(y_out[21] as f64, -0.12, 0.14);
            raw[t][22] = clamp_f64(y_out[22] as f64, -0.45, 0.45);
            // Ch 23: physical aerodynamic turbulence & plosive burst drive
            raw[t][23] = clamp_f64(y_out[23] as f64, -1.05, 1.05);
        }

        // 5-tap binomial temporal smoothing [1, 4, 6, 4, 1]/16 (~7.5 ms) for click-free dV/dt
        if t_len >= 5 {
            let mut sm = raw.clone();
            const W: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
            for t in 0..t_len {
                for c in 0..ARTIC_OUT_DIM {
                    let mut acc = 0.0;
                    for (k, &wk) in W.iter().enumerate() {
                        let idx = (t as isize + k as isize - 2).clamp(0, (t_len - 1) as isize) as usize;
                        acc += wk * raw[idx][c];
                    }
                    sm[t][c] = acc;
                }
            }
            return sm;
        }
        raw
    }

    pub fn predict_from_plan(&self, plan: &Plan, tail: f64, mix: BodyMix, base_f0: f64) -> Vec<[f64; ARTIC_OUT_DIM]> {
        let (feats, ids) = extract_artic_features(plan, tail, mix, base_f0, self.hop_s);
        self.predict(&feats, &ids)
    }
}
