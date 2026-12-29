//! Pure-Rust, deterministic `V7 Unified` (`CHV70001`) motor planner and 36-cell closed-loop
//! 1D FDTD speech synthesizer (`0 B` neural post-filter).
//!
//! All transcendentals go through [`crate::math`] so native and `wasm32` SIMD128 render
//! deterministically. Runs in the dedicated Speak Web Worker (or CLI/tests), off the audio thread.

use std::sync::Arc;

use serde::Deserialize;

use crate::anatomy::human::{ArticKey, BodyMix, N_ARTIC};
use crate::control::score::{Blended, ControlKey, Gesture, GestureScore, N_CONTROL};
use crate::math::{self, PI, Rng, cos, erf, exp, expm1, ln, log2, sin, sqrt, tanh};
use crate::phonetics::inventory::{Voicing, phoneme};
use crate::phonetics::{Plan, PlannedSegment};
use crate::voice::human_voice::{HumanVoice, PhysicsTrace, SourcePatch, SpokenV2Tuning, oversample_for};
use crate::voice::profile::VoiceProfile;
use crate::voice::unified36::{BODY, CTRL, FS, SPEC, single as u36};

pub const CHV7_MAGIC: &[u8; 8] = b"CHV70001";
const CLOSED: f32 = 0.0002;
const CM_H2O: f64 = 980.665;
const MOTOR_DT: f64 = 0.01;
const PLAN_FEAT_DIM: usize = 30;
const BASE_DIM: usize = 29;
const SOURCE_END: usize = 35;
const EVENT_END: usize = 146;
const FULL_DIM: usize = 152;
const HOP_96K: usize = 480;

#[inline(always)]
fn f32_exp(x: f32) -> f32 {
    exp(x as f64) as f32
}
#[inline(always)]
fn f32_expm1(x: f32) -> f32 {
    expm1(x as f64) as f32
}
#[inline(always)]
fn f32_ln(x: f32) -> f32 {
    ln(x as f64) as f32
}
#[inline(always)]
fn f32_log2(x: f32) -> f32 {
    log2(x as f64) as f32
}
#[inline(always)]
fn f32_exp2(x: f32) -> f32 {
    exp((x as f64) * std::f64::consts::LN_2) as f32
}
#[inline(always)]
fn f32_tanh(x: f32) -> f32 {
    tanh(x as f64) as f32
}
#[inline(always)]
fn f32_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + f32_exp(-x))
    } else {
        let e = f32_exp(x);
        e / (1.0 + e)
    }
}
#[inline(always)]
fn f32_gelu(x: f32) -> f32 {
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * (x as f64) * (1.0 + erf((x as f64) * INV_SQRT2))) as f32
}
#[inline(always)]
fn f32_silu(x: f32) -> f32 {
    x * f32_sigmoid(x)
}
#[inline(always)]
fn smoothstep_f32(lo: f32, hi: f32, x: f32) -> f32 {
    let z = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    z * z * (3.0 - 2.0 * z)
}
#[inline(always)]
fn smoothstep_f64(lo: f64, hi: f64, x: f64) -> f64 {
    let z = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    z * z * (3.0 - 2.0 * z)
}

// ---- Compact little-endian binary reader ----

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "CHV7 overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!("CHV7 unexpected EOF at {} (need {n})", self.pos));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }
    fn f64_vec(&mut self, n: usize) -> Result<Vec<f64>, String> {
        let b = self.take(n * 8)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        let b = self.take(n)?;
        Ok(b.iter().map(|&u| u as i8).collect())
    }
    fn qlinear(&mut self, out_dim: usize, in_dim: usize) -> Result<QLinear, String> {
        let scales = self.f32_vec(out_dim)?;
        let weights = self.i8_vec(out_dim * in_dim)?;
        let bias = self.f32_vec(out_dim)?;
        Ok(QLinear { out_dim, in_dim, scales, weights, bias })
    }
    fn ln(&mut self, dim: usize) -> Result<LayerNorm, String> {
        let w = self.f32_vec(dim)?;
        let b = self.f32_vec(dim)?;
        Ok(LayerNorm { w, b })
    }
}

// ---- Quantized INT8 Linear with SIMD128 / AVX2 / SSE2 4-row unrolled kernels ----

#[derive(Clone, Debug)]
struct QLinear {
    out_dim: usize,
    in_dim: usize,
    scales: Vec<f32>,
    weights: Vec<i8>,
    bias: Vec<f32>,
}

#[inline(always)]
fn dot4_i8_i16(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], xq: &[i16]) -> [i32; 4] {
    let cols = xq.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        unsafe fn avx2_dot4(w0: *const i8, w1: *const i8, w2: *const i8, w3: *const i8, px: *const i16, cols: usize) -> [i32; 4] {
            unsafe {
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                let mut a2 = _mm256_setzero_si256();
                let mut a3 = _mm256_setzero_si256();
                let mut c = 0usize;
                while c + 16 <= cols {
                    let xv = _mm256_loadu_si256(px.add(c) as *const __m256i);
                    let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w0.add(c) as *const __m128i));
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(v0, xv));
                    let v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w1.add(c) as *const __m128i));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(v1, xv));
                    let v2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w2.add(c) as *const __m128i));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(v2, xv));
                    let v3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w3.add(c) as *const __m128i));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(v3, xv));
                    c += 16;
                }
                #[inline(always)]
                unsafe fn hsum256(v: __m256i) -> i32 {
                    unsafe {
                        let lo = _mm256_castsi256_si128(v);
                        let hi = _mm256_extracti128_si256(v, 1);
                        let s = _mm_add_epi32(lo, hi);
                        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
                        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
                        _mm_cvtsi128_si32(s)
                    }
                }
                let mut s0 = hsum256(a0);
                let mut s1 = hsum256(a1);
                let mut s2 = hsum256(a2);
                let mut s3 = hsum256(a3);
                while c < cols {
                    let xv = *px.add(c) as i32;
                    s0 += (*w0.add(c) as i32) * xv;
                    s1 += (*w1.add(c) as i32) * xv;
                    s2 += (*w2.add(c) as i32) * xv;
                    s3 += (*w3.add(c) as i32) * xv;
                    c += 1;
                }
                [s0, s1, s2, s3]
            }
        }

        if std::is_x86_feature_detected!("avx2") {
            return unsafe { avx2_dot4(w0.as_ptr(), w1.as_ptr(), w2.as_ptr(), w3.as_ptr(), xq.as_ptr(), cols) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let mut a0 = i32x4_splat(0);
            let mut a1 = i32x4_splat(0);
            let mut a2 = i32x4_splat(0);
            let mut a3 = i32x4_splat(0);
            let mut c = 0usize;
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px = xq.as_ptr();
            while c + 16 <= cols {
                let xlo = v128_load(px.add(c) as *const v128);
                let xhi = v128_load(px.add(c + 8) as *const v128);
                let v0 = v128_load(p0.add(c) as *const v128);
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v0), xlo));
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v0), xhi));
                let v1 = v128_load(p1.add(c) as *const v128);
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v1), xlo));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v1), xhi));
                let v2 = v128_load(p2.add(c) as *const v128);
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v2), xlo));
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v2), xhi));
                let v3 = v128_load(p3.add(c) as *const v128);
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v3), xlo));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v3), xhi));
                c += 16;
            }
            #[inline(always)]
            fn hsum(v: v128) -> i32 {
                i32x4_extract_lane::<0>(v)
                    + i32x4_extract_lane::<1>(v)
                    + i32x4_extract_lane::<2>(v)
                    + i32x4_extract_lane::<3>(v)
            }
            let mut s0 = hsum(a0);
            let mut s1 = hsum(a1);
            let mut s2 = hsum(a2);
            let mut s3 = hsum(a3);
            while c < cols {
                let xv = *px.add(c) as i32;
                s0 += (*p0.add(c) as i32) * xv;
                s1 += (*p1.add(c) as i32) * xv;
                s2 += (*p2.add(c) as i32) * xv;
                s3 += (*p3.add(c) as i32) * xv;
                c += 1;
            }
            return [s0, s1, s2, s3];
        }
    }
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    for c in 0..cols {
        let xv = xq[c] as i32;
        s0 += (w0[c] as i32) * xv;
        s1 += (w1[c] as i32) * xv;
        s2 += (w2[c] as i32) * xv;
        s3 += (w3[c] as i32) * xv;
    }
    [s0, s1, s2, s3]
}

impl QLinear {
    fn apply_frame(&self, x: &[f32], xq: &mut [i16], out: &mut [f32]) {
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let mut amax = 0.0f32;
        for &v in &x[..in_d] {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-12 {
            out[..out_d].copy_from_slice(&self.bias[..out_d]);
            return;
        }
        let x_scale = amax / 2048.0;
        let inv = 1.0 / x_scale;
        for c in 0..in_d {
            xq[c] = (x[c] * inv).round().clamp(-32767.0, 32767.0) as i16;
        }
        let xqs = &xq[..in_d];
        let mut r = 0usize;
        while r + 4 <= out_d {
            let b0 = r * in_d;
            let [s0, s1, s2, s3] = dot4_i8_i16(
                &self.weights[b0..b0 + in_d],
                &self.weights[b0 + in_d..b0 + 2 * in_d],
                &self.weights[b0 + 2 * in_d..b0 + 3 * in_d],
                &self.weights[b0 + 3 * in_d..b0 + 4 * in_d],
                xqs,
            );
            out[r] = (s0 as f32) * (self.scales[r] * x_scale) + self.bias[r];
            out[r + 1] = (s1 as f32) * (self.scales[r + 1] * x_scale) + self.bias[r + 1];
            out[r + 2] = (s2 as f32) * (self.scales[r + 2] * x_scale) + self.bias[r + 2];
            out[r + 3] = (s3 as f32) * (self.scales[r + 3] * x_scale) + self.bias[r + 3];
            r += 4;
        }
        while r < out_d {
            let row = &self.weights[r * in_d..(r + 1) * in_d];
            let mut acc = 0i32;
            for c in 0..in_d {
                acc += (row[c] as i32) * (xqs[c] as i32);
            }
            out[r] = (acc as f32) * (self.scales[r] * x_scale) + self.bias[r];
            r += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let d = self.w.len();
        let mut mean = 0.0f64;
        for &v in &x[..d] {
            mean += v as f64;
        }
        mean /= d as f64;
        let mut var = 0.0f64;
        for &v in &x[..d] {
            let dv = (v as f64) - mean;
            var += dv * dv;
        }
        let inv = 1.0 / sqrt(var / (d as f64) + 1e-5);
        for i in 0..d {
            let norm = (((x[i] as f64) - mean) * inv) as f32;
            out[i] = norm * self.w[i] + self.b[i];
        }
    }

    fn apply_group_norm(&self, x: &[f32], out: &mut [f32], n_groups: usize) {
        let d = self.w.len();
        let gsz = d / n_groups;
        for g in 0..n_groups {
            let off = g * gsz;
            let mut mean = 0.0f64;
            for i in off..off + gsz {
                mean += x[i] as f64;
            }
            mean /= gsz as f64;
            let mut var = 0.0f64;
            for i in off..off + gsz {
                let dv = (x[i] as f64) - mean;
                var += dv * dv;
            }
            let inv = 1.0 / sqrt(var / (gsz as f64) + 1e-5);
            for i in off..off + gsz {
                let norm = (((x[i] as f64) - mean) * inv) as f32;
                out[i] = norm * self.w[i] + self.b[i];
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ConformerBlock {
    film_bias: Vec<f32>,
    ffn1_ln: LayerNorm,
    ffn1_l1: QLinear,
    ffn1_l2: QLinear,
    attn_ln: LayerNorm,
    attn_qkv: QLinear,
    attn_out: QLinear,
    conv_ln: LayerNorm,
    conv_pw1: QLinear,
    conv_dw_w: Vec<f32>,
    conv_dw_b: Vec<f32>,
    conv_gn: LayerNorm,
    conv_pw2: QLinear,
    ffn2_ln: LayerNorm,
    ffn2_l1: QLinear,
    ffn2_l2: QLinear,
    out_ln: LayerNorm,
}

#[derive(Clone, Debug, Deserialize)]
struct RouteACfg {
    profile_male: VoiceProfile,
    v2_male: SpokenV2Tuning,
    profile_female: VoiceProfile,
    v2_female: SpokenV2Tuning,
}

/// Pure-Rust `CHV70001` V7 Unified motor planner + physical profile anchors.
#[derive(Clone, Debug)]
pub struct V7UnifiedModel {
    pub profile_mode_full: bool,
    pub dyn6_mode_wide: bool,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_mult: usize,
    pub kernel_sz: usize,
    pub gn_groups: usize,
    pub f0_scale: [f32; 2],
    pub base_f0: [f32; 2],
    pub spoken_level: [f32; 2],
    pub noise_scale: f32,
    pub tract_len_radius: f32,
    pub contact_bias: f32,
    pub oq_offset_bias: [f32; 2],
    pub sharp_offset_bias: [f32; 2],
    pub creak: [f32; 2],
    pub effort_sharp: [f32; 2],
    pub nasal_coupling: [f32; 2],
    pub body0: [[f32; BODY]; 2],
    pub body: [[f32; BODY]; 2],
    pub glot0: [[f32; 25]; 2],
    pub glot: [[f32; 25]; 2],
    pub prop: [[f64; 9]; 2],
    cfg: RouteACfg,
    feat_mean: [f32; 30],
    feat_std: [f32; 30],
    basis: [[f32; 16]; 36],
    gaussian: [f32; 13],
    cell_map: [[usize; 36]; 2],
    face_map: [[usize; 35]; 2],
    jet_map: [[usize; 35]; 2],
    motor_proj: QLinear,
    blocks: Vec<ConformerBlock>,
    slow_head: QLinear,
    fast_head: QLinear,
    source_head: QLinear,
    event_head: QLinear,
    dyn6_head: QLinear,
}

impl V7UnifiedModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        if bytes.len() < 40 || &bytes[0..8] != CHV7_MAGIC {
            return Err("Invalid CHV70001 magic".into());
        }
        let mut rd = Reader::new(&bytes[8..]);
        let version = rd.u32()?;
        if version != 1 {
            return Err(format!("Unsupported CHV70001 version {version}"));
        }
        let flags = rd.u32()?;
        let d_model = rd.u32()? as usize;
        let n_layers = rd.u32()? as usize;
        let n_heads = rd.u32()? as usize;
        let ffn_mult = rd.u32()? as usize;
        let kernel_sz = rd.u32()? as usize;
        let gn_groups = rd.u32()? as usize;
        if d_model == 0 || n_heads == 0 || d_model % (2 * n_heads) != 0 || kernel_sz % 2 == 0 {
            return Err("Invalid CHV70001 model dimensions".into());
        }

        let read_pair = |rd: &mut Reader<'_>| -> Result<[f32; 2], String> {
            let v = rd.f32_vec(2)?;
            Ok([v[0], v[1]])
        };
        let f0_scale = read_pair(&mut rd)?;
        let base_f0 = read_pair(&mut rd)?;
        let spoken_level = read_pair(&mut rd)?;
        let sc3 = rd.f32_vec(3)?;
        let (noise_scale, tract_len_radius, contact_bias) = (sc3[0], sc3[1], sc3[2]);
        let oq_offset_bias = read_pair(&mut rd)?;
        let sharp_offset_bias = read_pair(&mut rd)?;
        let creak = read_pair(&mut rd)?;
        let effort_sharp = read_pair(&mut rd)?;
        let nasal_coupling = read_pair(&mut rd)?;

        let read_2d_f32 = |rd: &mut Reader<'_>, cols: usize| -> Result<Vec<Vec<f32>>, String> {
            let raw = rd.f32_vec(2 * cols)?;
            Ok(vec![raw[..cols].to_vec(), raw[cols..].to_vec()])
        };
        let b0 = read_2d_f32(&mut rd, BODY)?;
        let b1 = read_2d_f32(&mut rd, BODY)?;
        let g0 = read_2d_f32(&mut rd, 25)?;
        let g1 = read_2d_f32(&mut rd, 25)?;
        let p_raw = rd.f64_vec(18)?;
        let mut body0 = [[0.0f32; BODY]; 2];
        let mut body = [[0.0f32; BODY]; 2];
        let mut glot0 = [[0.0f32; 25]; 2];
        let mut glot = [[0.0f32; 25]; 2];
        let mut prop = [[0.0f64; 9]; 2];
        for s in 0..2 {
            body0[s].copy_from_slice(&b0[s]);
            body[s].copy_from_slice(&b1[s]);
            glot0[s].copy_from_slice(&g0[s]);
            glot[s].copy_from_slice(&g1[s]);
            prop[s].copy_from_slice(&p_raw[s * 9..(s + 1) * 9]);
        }

        let cfg_len = rd.u32()? as usize;
        let cfg_bytes = rd.take(cfg_len)?;
        let cfg: RouteACfg = serde_json::from_slice(cfg_bytes)
            .map_err(|e| format!("CHV70001 invalid route_a cfg json: {e}"))?;

        let fm = rd.f32_vec(30)?;
        let fs = rd.f32_vec(30)?;
        let bas = rd.f32_vec(36 * 16)?;
        let gau = rd.f32_vec(13)?;
        let mut feat_mean = [0.0f32; 30];
        let mut feat_std = [0.0f32; 30];
        feat_mean.copy_from_slice(&fm);
        feat_std.copy_from_slice(&fs);
        let mut basis = [[0.0f32; 16]; 36];
        for i in 0..36 {
            basis[i].copy_from_slice(&bas[i * 16..(i + 1) * 16]);
        }
        let mut gaussian = [0.0f32; 13];
        gaussian.copy_from_slice(&gau);

        let cm = rd.take(72)?;
        let fmap = rd.take(70)?;
        let jmap = rd.take(70)?;
        let mut cell_map = [[0usize; 36]; 2];
        let mut face_map = [[0usize; 35]; 2];
        let mut jet_map = [[0usize; 35]; 2];
        for s in 0..2 {
            for i in 0..36 {
                cell_map[s][i] = cm[s * 36 + i] as usize;
            }
            for i in 0..35 {
                face_map[s][i] = fmap[s * 35 + i] as usize;
                jet_map[s][i] = jmap[s * 35 + i] as usize;
            }
        }

        let motor_proj = rd.qlinear(d_model, 78)?;
        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let film_bias = rd.f32_vec(2 * d_model)?;
            let ffn1_ln = rd.ln(d_model)?;
            let ffn1_l1 = rd.qlinear(d_model * ffn_mult, d_model)?;
            let ffn1_l2 = rd.qlinear(d_model, d_model * ffn_mult)?;
            let attn_ln = rd.ln(d_model)?;
            let attn_qkv = rd.qlinear(3 * d_model, d_model)?;
            let attn_out = rd.qlinear(d_model, d_model)?;
            let conv_ln = rd.ln(d_model)?;
            let conv_pw1 = rd.qlinear(2 * d_model, d_model)?;
            let conv_dw_w = rd.f32_vec(d_model * kernel_sz)?;
            let conv_dw_b = rd.f32_vec(d_model)?;
            let conv_gn = rd.ln(d_model)?;
            let conv_pw2 = rd.qlinear(d_model, d_model)?;
            let ffn2_ln = rd.ln(d_model)?;
            let ffn2_l1 = rd.qlinear(d_model * ffn_mult, d_model)?;
            let ffn2_l2 = rd.qlinear(d_model, d_model * ffn_mult)?;
            let out_ln = rd.ln(d_model)?;
            blocks.push(ConformerBlock {
                film_bias, ffn1_ln, ffn1_l1, ffn1_l2, attn_ln, attn_qkv, attn_out,
                conv_ln, conv_pw1, conv_dw_w, conv_dw_b, conv_gn, conv_pw2,
                ffn2_ln, ffn2_l1, ffn2_l2, out_ln,
            });
        }
        let slow_head = rd.qlinear(21, d_model)?;
        let fast_head = rd.qlinear(8, d_model)?;
        let source_head = rd.qlinear(6, d_model)?;
        let event_head = rd.qlinear(111, d_model)?;
        let dyn6_head = rd.qlinear(6, d_model)?;

        Ok(Arc::new(Self {
            profile_mode_full: (flags & 1) != 0,
            dyn6_mode_wide: (flags & 2) != 0,
            d_model, n_layers, n_heads, ffn_mult, kernel_sz, gn_groups,
            f0_scale, base_f0, spoken_level, noise_scale, tract_len_radius, contact_bias,
            oq_offset_bias, sharp_offset_bias, creak, effort_sharp, nasal_coupling,
            body0, body, glot0, glot, prop, cfg,
            feat_mean, feat_std, basis, gaussian, cell_map, face_map, jet_map,
            motor_proj, blocks, slow_head, fast_head, source_head, event_head, dyn6_head,
        }))
    }

    pub fn route_a_profile(&self, is_female: bool) -> (&VoiceProfile, SpokenV2Tuning) {
        if is_female {
            (&self.cfg.profile_female, self.cfg.v2_female)
        } else {
            (&self.cfg.profile_male, self.cfg.v2_male)
        }
    }

    /// Run full pure-physics V7 Unified synthesis for a scheduled speech plan.
    ///
    /// - `gestures`, `segments`, `end`, `src_spans`: the post-prosody planned utterance (t0 = 0).
    /// - `lead`: lead-in silence before t0 (e.g. `0.03` s in browser, `0.0` in CLI).
    /// - `tail`: release tail after `end` (e.g. `0.30` s).
    /// - `is_female`: `true` for female anatomy, `false` for male anatomy.
    /// - `user_f0_ratio`: optional pitch shift ratio relative to the sex's default speaking pitch (`1.0` = nominal).
    /// - `seed`: deterministic noise seed.
    /// - `on_tele`: optional callback invoked every `tele_hop_samples` (e.g. 768) during the base
    ///   750 Hz trace pass to capture synchronized 3D throat telemetry at 0 ms drift.
    pub fn synthesize_plan<F>(
        &self,
        gestures: &[Gesture],
        segments: &[PlannedSegment],
        end: f64,
        src_spans: &[[f64; 5]],
        lead: f64,
        tail: f64,
        is_female: bool,
        plan_f0_hz: f64,
        user_f0_ratio: f32,
        seed: u32,
        tele_hop_samples: usize,
        mut on_tele: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &mut HumanVoice),
    {
        let sex = if is_female { 1usize } else { 0usize };
        let base_f0 = self.base_f0[sex] as f64;
        let mix = if is_female { BodyMix::FEMALE } else { BodyMix::MALE };

        // 1. Build plan30 at 100 Hz on the exact shifted utterance timeline [0, lead + end + tail].
        let shifted_gestures: Vec<Gesture> = if lead.abs() > 1e-12 {
            gestures
                .iter()
                .map(|g| {
                    let mut c = g.clone();
                    c.t0 += lead;
                    c.t1 += lead;
                    c
                })
                .collect()
        } else {
            gestures.to_vec()
        };
        let shifted_segments: Vec<PlannedSegment> = if lead.abs() > 1e-12 {
            segments
                .iter()
                .map(|s| {
                    let mut c = s.clone();
                    c.t0 += lead;
                    c.t1 += lead;
                    c
                })
                .collect()
        } else {
            segments.to_vec()
        };
        let shifted_end = end + lead;

        // Rebase gesture F0 targets from the caller's planning base F0 (e.g. 110/205 Hz in GUI or
        // 84.5/168.0 Hz in CLI) to RouteA_v6_p3's training base F0 so the base trace stays exact.
        let eff_plan_f0 = if plan_f0_hz.is_finite() && plan_f0_hz > 40.0 {
            plan_f0_hz
        } else {
            estimate_plan_base_f0(&shifted_gestures, is_female)
        };
        let rebased_gestures = rebase_gesture_f0(&shifted_gestures, eff_plan_f0, base_f0);
        let plan30 = extract_plan_features_from_parts(
            &rebased_gestures,
            &shifted_segments,
            shifted_end,
            tail,
            mix,
            base_f0,
        );

        // 2. Run base RouteA_v6_p3 HumanVoice with `render_with_physics_trace` (captures both
        //    exact 750 Hz Trace v2 + synchronized 3D throat telemetry).
        let fs_out = 48_000.0;
        let total_48k = math::js_round(fs_out * (shifted_end + tail)).max(2.0) as usize;
        let mut voice = HumanVoice::new(fs_out, mix.body(), oversample_for(fs_out));
        voice.set_cavity_enabled(false);
        voice.set_source(&SourcePatch::f0(base_f0));
        voice.set_spoken_english(true);
        let (prof, v2) = self.route_a_profile(is_female);
        voice.apply_voice_profile(prof);
        voice.set_v2_tuning(v2);
        voice.schedule(&rebased_gestures);
        if !src_spans.is_empty() {
            let shifted_src: Vec<[f64; 5]> = src_spans
                .iter()
                .map(|sp| [sp[0] + lead, sp[1] + lead, sp[2], sp[3], sp[4]])
                .collect();
            voice.set_src_spans(&shifted_src);
        }

        let mut trace = PhysicsTrace::default();
        let mut scratch = vec![0.0f32; 128];
        let mut rendered = 0usize;
        let mut next_tele = 0usize;
        while rendered < total_48k {
            let n = (total_48k - rendered).min(128);
            voice.render_with_physics_trace(&mut scratch[..n], &mut trace);
            if tele_hop_samples > 0 && rendered >= next_tele {
                on_tele(rendered, &mut voice);
                next_tele += tele_hop_samples;
            }
            rendered += n;
        }

        // 3. Convert 750 Hz Trace v2 -> 200 Hz BasePhys200 and apply F0 alignment + user pitch ratio.
        let mut bp = prepare_base_phys_v5(
            &trace,
            &plan30,
            shifted_end,
            src_spans,
            lead,
            is_female,
            &self.body0[sex],
            &self.glot0[sex],
            self.nasal_coupling[sex],
            self.effort_sharp[sex],
        )?;
        let f0_mult = self.f0_scale[sex] * user_f0_ratio.clamp(0.70, 1.40);
        for row in &mut bp.f0 {
            *row *= f0_mult;
        }

        // 4. Run pure-Rust INT8 PlannerV7 (no_text_int8) + 36-cell closed-loop FDTD!
        self.synthesize_from_base_phys(&plan30, &bp, total_48k, is_female, seed)
    }

    /// Core pure-Rust forward pass from pre-extracted `plan30` (100 Hz) and `bp` (200 Hz)
    /// into 48 kHz PCM via INT8 `PlannerV7` + `unified36`. Exposed for exact parity testing.
    pub fn synthesize_from_base_phys(
        &self,
        plan30: &[[f32; PLAN_FEAT_DIM]],
        bp: &BasePhys200,
        total_48k: usize,
        is_female: bool,
        seed: u32,
    ) -> Result<Vec<f32>, String> {
        let sex = if is_female { 1usize } else { 0usize };
        let f_len = bp.frames();
        if f_len == 0 || plan30.is_empty() {
            return Err("V7 empty frame sequence".into());
        }
        let ticks_96k = total_48k * 2;
        if f_len != ticks_96k.div_ceil(HOP_96K) {
            return Err(format!(
                "V7 inconsistent 200 Hz frames {f_len} vs ticks_96k {ticks_96k}"
            ));
        }

        // Step A: Predict 152-dim motor residuals `u` at 200 Hz.
        let u = self.forward_brain(plan30, bp, sex);

        // Step B: Map motor residuals `u` + `bp` -> 36-cell `ctrl[f_len][136]` and `spec[n_spec][22]`.
        let (ctrl, spec) = self.build_physical_controls(&u, bp, ticks_96k, sex);

        // Step C: Deterministic 5-channel bipolar noise -> band-filtered white drive.
        let mut rng = Rng::new(if seed == 0 { 42 } else { seed });
        let mut noise = vec![[0.0f32; 5]; ticks_96k];
        for row in &mut noise {
            for ch in row.iter_mut() {
                *ch = (rng.next() * 2.0 - 1.0) as f32;
            }
        }
        let body = &self.body[sex];
        let fixed = u36::Fixed::from_body(body, is_female);
        let white = u36::filter_white(&noise, &spec, self.noise_scale, body[43], body[41]);

        // Step D: Zero-allocation 96 kHz 36-cell closed-loop FDTD forward pass.
        let inputs = u36::Inputs {
            ctrl: &ctrl,
            fixed: &fixed,
            glot_params: &self.glot[sex],
            spec: &spec,
            white: &white,
            hop: HOP_96K,
        };
        let mut q = vec![0.0f32; ticks_96k];
        let mut ag = vec![0.0f32; ticks_96k];
        u36::forward(&inputs, &mut q, &mut ag).map_err(|e| format!("unified36 forward: {e}"))?;

        // Step E: Causal 49-tap decimation, DC block, propagation biquads, reflections & limiter.
        Ok(u36::radiate_and_propagate_48k_f64(&q, self.prop[sex], self.spoken_level[sex]))
    }

    /// Predict `[f_len, 152]` motor residuals `u` (`no_text_int8` exact forward pass).
    pub fn forward_brain(
        &self,
        plan30: &[[f32; PLAN_FEAT_DIM]],
        bp: &BasePhys200,
        sex: usize,
    ) -> Vec<[f32; FULL_DIM]> {
        let f_len = bp.frames();
        let p_len = plan30.len();
        let d = self.d_model;
        let ffn_d = d * self.ffn_mult;
        let head_dim = d / self.n_heads;
        let half_hd = head_dim / 2;

        // 1. Build [f_len, 78] input features and project to [f_len, d_model].
        let mut x = vec![0.0f32; f_len * d];
        let mut feat = [0.0f32; 78];
        let mut xq = vec![0i16; ffn_d.max(78).max(3 * d)];
        let cmap = &self.cell_map[sex];
        let jmap = &self.jet_map[sex];

        for t in 0..f_len {
            let k = t / 2;
            let lo = k.min(p_len - 1);
            let hi = (k + 1).min(p_len - 1);
            let alpha = if (t & 1) == 1 { 0.5f32 } else { 0.0f32 };
            for j in 0..30 {
                let pv = plan30[lo][j] + alpha * (plan30[hi][j] - plan30[lo][j]);
                feat[j] = (pv - self.feat_mean[j]) / self.feat_std[j];
            }
            let mut a36 = [0.0f32; 36];
            let mut amin36 = [0.0f32; 36];
            for j in 0..36 {
                let src = cmap[j];
                let av = bp.a[t][src];
                let mv = bp.a_min[t][src];
                a36[j] = av;
                amin36[j] = av.min(mv);
                feat[30 + j] = f32_ln(av.max(1e-6));
            }
            for (idx_out, &face) in [17usize, 27, 32].iter().enumerate() {
                feat[66 + idx_out] = if amin36[face].min(amin36[face + 1]) >= CLOSED { 1.0 } else { 0.0 };
            }
            let (raw_jpos, jlev) = jet_site(&bp.jet[t]);
            let mapped_jpos = jmap[raw_jpos.round().clamp(0.0, 34.0) as usize] as f32;
            feat[69] = bp.av[t];
            feat[70] = bp.psub[t] / 8000.0;
            feat[71] = f32_log2(bp.f0[t].max(1e-6) / 150.0);
            feat[72] = bp.voicing[t];
            feat[73] = (bp.oq[t] - 0.55) * 4.0;
            feat[74] = (bp.skew[t] - 0.65) * 5.0;
            feat[75] = (mapped_jpos - 17.0) / 17.0;
            feat[76] = jlev;
            feat[77] = bp.art[t][7];

            self.motor_proj.apply_frame(&feat, &mut xq, &mut x[t * d..(t + 1) * d]);
        }

        // 2. Precompute RoPE tables [f_len, half_hd].
        let mut rope_cos = vec![0.0f32; f_len * half_hd];
        let mut rope_sin = vec![0.0f32; f_len * half_hd];
        let mut inv_freq = vec![0.0f64; half_hd];
        for i in 0..half_hd {
            inv_freq[i] = math::pow(10_000.0, -((2 * i) as f64) / (head_dim as f64));
        }
        for t in 0..f_len {
            let tf = t as f64;
            let row = t * half_hd;
            for i in 0..half_hd {
                let ang = tf * inv_freq[i];
                rope_cos[row + i] = cos(ang) as f32;
                rope_sin[row + i] = sin(ang) as f32;
            }
        }

        // Scratch buffers reused across all 6 Conformer blocks.
        let mut norm_buf = vec![0.0f32; d];
        let mut mid_buf = vec![0.0f32; ffn_d.max(3 * d)];
        let mut out_buf = vec![0.0f32; d];
        let mut q_all = vec![0.0f32; f_len * d];
        let mut k_all = vec![0.0f32; f_len * d];
        let mut v_all = vec![0.0f32; f_len * d];
        let mut attn_out_all = vec![0.0f32; f_len * d];
        let mut scores = vec![0.0f32; f_len];
        let mut glu_seq = vec![0.0f32; f_len * d];
        let mut dw_seq = vec![0.0f32; f_len * d];
        let attn_scale = 1.0f32 / (sqrt(head_dim as f64) as f32);
        let k_half = self.kernel_sz / 2;

        // 3. Six Conformer blocks.
        for blk in &self.blocks {
            // FiLM (z = 0 -> uses film_bias[0..d] as scale, film_bias[d..2d] as shift)
            for t in 0..f_len {
                let row = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    row[c] = row[c] * (1.0 + blk.film_bias[c]) + blk.film_bias[d + c];
                }
            }

            // FFN 1 (half-step residual)
            for t in 0..f_len {
                let row = &mut x[t * d..(t + 1) * d];
                blk.ffn1_ln.apply(row, &mut norm_buf);
                blk.ffn1_l1.apply_frame(&norm_buf, &mut xq, &mut mid_buf[..ffn_d]);
                for v in &mut mid_buf[..ffn_d] {
                    *v = f32_gelu(*v);
                }
                blk.ffn1_l2.apply_frame(&mid_buf[..ffn_d], &mut xq, &mut out_buf);
                for c in 0..d {
                    row[c] += 0.5 * out_buf[c];
                }
            }

            // Multi-head RoPE Self-Attention
            for t in 0..f_len {
                let row = &x[t * d..(t + 1) * d];
                blk.attn_ln.apply(row, &mut norm_buf);
                blk.attn_qkv.apply_frame(&norm_buf, &mut xq, &mut mid_buf[..3 * d]);
                // qkv layout matches PyTorch `.reshape(b, t, 3, heads, head_dim)`:
                // mid_buf[0..d] = Q, [d..2d] = K, [2d..3d] = V.
                let rc = &rope_cos[t * half_hd..(t + 1) * half_hd];
                let rs = &rope_sin[t * half_hd..(t + 1) * half_hd];
                let dst_q = &mut q_all[t * d..(t + 1) * d];
                let dst_k = &mut k_all[t * d..(t + 1) * d];
                let dst_v = &mut v_all[t * d..(t + 1) * d];
                for h_idx in 0..self.n_heads {
                    let ho = h_idx * head_dim;
                    for i in 0..half_hd {
                        let qa = mid_buf[ho + i];
                        let qb = mid_buf[ho + half_hd + i];
                        dst_q[ho + i] = qa * rc[i] - qb * rs[i];
                        dst_q[ho + half_hd + i] = qb * rc[i] + qa * rs[i];

                        let ka = mid_buf[d + ho + i];
                        let kb = mid_buf[d + ho + half_hd + i];
                        dst_k[ho + i] = ka * rc[i] - kb * rs[i];
                        dst_k[ho + half_hd + i] = kb * rc[i] + ka * rs[i];
                    }
                    dst_v[ho..ho + head_dim].copy_from_slice(&mid_buf[2 * d + ho..2 * d + ho + head_dim]);
                }
            }

            attn_out_all.fill(0.0);
            for h_idx in 0..self.n_heads {
                let ho = h_idx * head_dim;
                for tq in 0..f_len {
                    let qv = &q_all[tq * d + ho..tq * d + ho + head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for tk in 0..f_len {
                        let kv = &k_all[tk * d + ho..tk * d + ho + head_dim];
                        let mut dot = 0.0f32;
                        for i in 0..head_dim {
                            dot += qv[i] * kv[i];
                        }
                        let s = dot * attn_scale;
                        scores[tk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for tk in 0..f_len {
                        let e = f32_exp(scores[tk] - max_s);
                        scores[tk] = e;
                        sum_e += e;
                    }
                    let inv_s = 1.0 / sum_e.max(1e-12);
                    let dst = &mut attn_out_all[tq * d + ho..tq * d + ho + head_dim];
                    for tk in 0..f_len {
                        let w = scores[tk] * inv_s;
                        let vv = &v_all[tk * d + ho..tk * d + ho + head_dim];
                        for i in 0..head_dim {
                            dst[i] += w * vv[i];
                        }
                    }
                }
            }
            for t in 0..f_len {
                blk.attn_out.apply_frame(&attn_out_all[t * d..(t + 1) * d], &mut xq, &mut out_buf);
                let row = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    row[c] += out_buf[c];
                }
            }

            // Convolution module (LN -> PW1 -> GLU -> DW Conv1d -> GroupNorm -> SiLU -> PW2)
            for t in 0..f_len {
                let row = &x[t * d..(t + 1) * d];
                blk.conv_ln.apply(row, &mut norm_buf);
                blk.conv_pw1.apply_frame(&norm_buf, &mut xq, &mut mid_buf[..2 * d]);
                let dst = &mut glu_seq[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] = mid_buf[c] * f32_sigmoid(mid_buf[d + c]);
                }
            }
            for t in 0..f_len {
                let dst = &mut dw_seq[t * d..(t + 1) * d];
                for c in 0..d {
                    let mut acc = blk.conv_dw_b[c];
                    let wrow = &blk.conv_dw_w[c * self.kernel_sz..(c + 1) * self.kernel_sz];
                    for k_i in 0..self.kernel_sz {
                        let ts = t as isize + k_i as isize - k_half as isize;
                        if ts >= 0 && (ts as usize) < f_len {
                            acc += wrow[k_i] * glu_seq[(ts as usize) * d + c];
                        }
                    }
                    dst[c] = acc;
                }
            }
            for t in 0..f_len {
                blk.conv_gn.apply_group_norm(&dw_seq[t * d..(t + 1) * d], &mut norm_buf, self.gn_groups);
                for v in &mut norm_buf {
                    *v = f32_silu(*v);
                }
                blk.conv_pw2.apply_frame(&norm_buf, &mut xq, &mut out_buf);
                let row = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    row[c] += out_buf[c];
                }
            }

            // FFN 2 (half-step residual) + final LayerNorm
            for t in 0..f_len {
                let row = &mut x[t * d..(t + 1) * d];
                blk.ffn2_ln.apply(row, &mut norm_buf);
                blk.ffn2_l1.apply_frame(&norm_buf, &mut xq, &mut mid_buf[..ffn_d]);
                for v in &mut mid_buf[..ffn_d] {
                    *v = f32_gelu(*v);
                }
                blk.ffn2_l2.apply_frame(&mid_buf[..ffn_d], &mut xq, &mut out_buf);
                for c in 0..d {
                    row[c] += 0.5 * out_buf[c];
                }
                blk.out_ln.apply(row, &mut norm_buf);
                row.copy_from_slice(&norm_buf);
            }
        }

        // 4. Readout heads + replicate-padded 13-tap Gaussian smoothing on slow[0..21].
        let mut slow_raw = vec![[0.0f32; 21]; f_len];
        let mut u = vec![[0.0f32; FULL_DIM]; f_len];
        for t in 0..f_len {
            let h = &x[t * d..(t + 1) * d];
            self.slow_head.apply_frame(h, &mut xq, &mut slow_raw[t]);
            self.fast_head.apply_frame(h, &mut xq, &mut u[t][21..29]);
            self.source_head.apply_frame(h, &mut xq, &mut u[t][29..35]);
            self.event_head.apply_frame(h, &mut xq, &mut u[t][35..146]);
            self.dyn6_head.apply_frame(h, &mut xq, &mut u[t][146..152]);
        }
        for t in 0..f_len {
            for c in 0..21 {
                let mut acc = 0.0f32;
                for k_i in 0..13 {
                    let ts = (t as isize + k_i as isize - 6).clamp(0, (f_len - 1) as isize) as usize;
                    acc += self.gaussian[k_i] * slow_raw[ts][c];
                }
                u[t][c] = acc;
            }
        }
        u
    }

    fn build_physical_controls(
        &self,
        u: &[[f32; FULL_DIM]],
        bp: &BasePhys200,
        ticks_96k: usize,
        sex: usize,
    ) -> (Vec<[f32; CTRL]>, Vec<[f32; SPEC]>) {
        let f_len = bp.frames();
        let is_female = sex == 1;
        let body0 = &self.body0[sex];
        let body = &self.body[sex];
        let gp0 = &self.glot0[sex];
        let gp = &self.glot[sex];
        let k = body[2];
        let k2 = k * k;
        let cmap = &self.cell_map[sex];
        let fmap = &self.face_map[sex];
        let jmap = &self.jet_map[sex];

        // 1. Gather base 36-cell geometry via `cell_map[sex]` and compute open envelope.
        let mut b_a = vec![[0.0f32; 36]; f_len];
        let mut b_amin = vec![[0.0f32; 36]; f_len];
        let mut b_avol = vec![[0.0f32; 36]; f_len];
        let mut b_jpos = vec![0usize; f_len];
        let mut b_jlev = vec![0.0f32; f_len];
        for t in 0..f_len {
            for j in 0..36 {
                let src = cmap[j];
                b_a[t][j] = bp.a[t][src];
                b_amin[t][j] = bp.a_min[t][src];
                b_avol[t][j] = bp.a_vol[t][src];
            }
            let (jp, jl) = jet_site(&bp.jet[t]);
            b_jpos[t] = jmap[jp.round().clamp(0.0, 34.0) as usize];
            b_jlev[t] = jl;
        }
        let env_fallback = 0.25 * k2;
        let open_env = compute_open_envelope(&b_a, env_fallback);

        let mut ctrl = vec![[0.0f32; CTRL]; f_len];
        let mut spec_200 = vec![[0.0f32; SPEC]; f_len];
        let sig_65 = f32_sigmoid(6.5);
        let sub_offset = (body[18] - body0[18]) * k2;
        let ph_n = if is_female { 15.0f32 } else { 18.0f32 };
        let or_n = if is_female { 16.0f32 } else { 18.0f32 };
        let inv_k3 = 1.0 / (k * k * k);

        for t in 0..f_len {
            let ut = &u[t];
            // Coarse B-spline gain (36 cells)
            let mut coarse = [0.0f32; 36];
            for i in 0..36 {
                let mut acc = 0.0f32;
                for m in 0..16 {
                    acc += ut[m] * self.basis[i][m];
                }
                coarse[i] = acc;
            }
            let ph_len = bp.ph_len[t] * f32_exp(self.tract_len_radius * f32_tanh(ut[16]));
            let or_len = bp.or_len[t] * f32_exp(self.tract_len_radius * f32_tanh(ut[17]));

            // Source commands
            let (s_oq_u, s_sk_u, s_sh_u, s_abd_u, s_p_u, s_perm_u) =
                (ut[BASE_DIM], ut[BASE_DIM + 1], ut[BASE_DIM + 2], ut[BASE_DIM + 3], ut[BASE_DIM + 4], ut[BASE_DIM + 5]);
            let p_mult = f32_exp(0.25 * f32_tanh(ut[25]) + 0.35 * f32_tanh(s_p_u));
            let psub = bp.psub[t] * p_mult;
            let eff_p = bp.effort_pressure[t] * p_mult;

            let oq0 = oq_target(gp0, bp.effort_pressure[t], bp.vowel[t], is_female);
            let mut oq_shift = oq_target(gp, eff_p, bp.vowel[t], is_female) - oq0;
            let old_sh = pre_sharp(gp0, bp.effort_pressure[t], is_female, self.effort_sharp[sex]);
            let mut sh_shift = pre_sharp(gp, eff_p, is_female, self.effort_sharp[sex]) - old_sh;
            if self.profile_mode_full {
                oq_shift += self.oq_offset_bias[sex];
                sh_shift += self.sharp_offset_bias[sex];
            }
            let oq = bp.oq[t] + 0.06 * f32_tanh(ut[18]) + 0.12 * f32_tanh(s_oq_u) + oq_shift;
            let skew = bp.skew[t] + 0.05 * f32_tanh(ut[19]) + 0.10 * f32_tanh(s_sk_u);
            let closure_sharp = bp.closure_sharp[t] + sh_shift + 0.10 * f32_tanh(ut[20]) + 0.15 * f32_tanh(s_sh_u);
            let f0_hz = bp.f0[t] * f32_exp2(0.25 * f32_tanh(ut[21]));

            let permission = (f32_sigmoid(6.5 + s_perm_u) / sig_65).min(1.0);
            let voicing = convex_residual(bp.voicing[t], 0.45 * f32_tanh(ut[22]));
            let abduction = (bp.abduction[t] * f32_exp(0.45 * f32_tanh(ut[23]) + 0.50 * f32_tanh(s_abd_u)))
                .min(bp.abduction[t].max(0.5));
            let av_u = f32_tanh(ut[24]);
            let mut oral_min_b = f32::INFINITY;
            for j in 18..36 {
                if b_a[t][j] < oral_min_b {
                    oral_min_b = b_a[t][j];
                }
            }
            let opened_v = if oral_min_b > 0.35 { bp.voicing[t] } else { 0.0 };
            let av = bp.av[t] * f32_exp(0.50 * av_u) + 0.03 * opened_v * av_u.max(0.0);

            // Dynamic 6 channels
            let (d_sub, d_asp, d_gap, d_soq, d_asym, d_sheen) =
                (ut[EVENT_END], ut[EVENT_END + 1], ut[EVENT_END + 2], ut[EVENT_END + 3], ut[EVENT_END + 4], ut[EVENT_END + 5]);
            let sub_t = f32_tanh(d_sub);
            let sublingual_area = ((bp.sublingual_area[t] + sub_offset) * f32_exp(0.55 * sub_t) + 0.015 * k2 * sub_t).max(0.0);
            let (s_asp, d_gap_v, s_oq_v, s_asym_v) = if self.dyn6_mode_wide {
                (
                    (bp.s_asp[t] + 0.085 * f32_tanh(d_asp)).clamp(0.0, 0.085),
                    (bp.d_gap[t] + 0.20 * f32_tanh(d_gap)).clamp(-0.20, 0.20),
                    (bp.s_oq[t] + 0.24 * f32_tanh(d_soq)).clamp(-0.24, 0.28),
                    (bp.s_asym[t] + 0.48 * f32_tanh(d_asym)).clamp(-0.48, 0.48),
                )
            } else {
                (
                    (bp.s_asp[t] + 0.04 * f32_tanh(d_asp)).clamp(0.0, 0.085),
                    bp.d_gap[t] + 0.10 * f32_tanh(d_gap),
                    bp.s_oq[t] + 0.10 * f32_tanh(d_soq),
                    bp.s_asym[t] + 0.15 * f32_tanh(d_asym),
                )
            };
            let sheen_ctrl = compute_sheen(
                bp.s_asp[t], bp.d_gap[t], bp.son[t], bp.sheen_ctrl[t],
                s_asp, d_gap_v, is_female, body0, body, d_sheen,
            );

            // Contact + local + volume (gather by cell_map[sex]!)
            let mut local = [0.0f32; 36];
            let mut contact = [0.0f32; 36];
            let mut volume = [0.0f32; 36];
            for j in 0..36 {
                let src = cmap[j];
                local[j] = ut[SOURCE_END + 3 + src];
                contact[j] = ut[SOURCE_END + 3 + 36 + src];
                volume[j] = ut[SOURCE_END + 3 + 72 + src];
            }
            let mut c_a = [0.0f32; 36];
            let mut c_amin = [0.0f32; 36];
            let mut c_avol = [0.0f32; 36];
            for j in 0..36 {
                let left = if j > 0 && j != 18 { contact[j - 1] } else { 0.0 };
                let right = if j < 35 && j != 17 { contact[j + 1] } else { 0.0 };
                let delta = contact[j] + (7.0 / 54.0) * (left + right);
                let gain = 0.45 * f32_tanh(coarse[j]) + 0.60 * f32_tanh(local[j]);
                let env = open_env[t][j].max(2.0 * CLOSED);
                let span = f32_ln(env / (0.25 * CLOSED));
                let shape = |x: f32, sealed: bool| -> f32 {
                    let center = if sealed { self.contact_bias } else { -self.contact_bias };
                    let logit = center + delta;
                    let sig_l = f32_sigmoid(logit);
                    let sig_c = f32_sigmoid(center);
                    let off = sig_l - sig_c;
                    let mut coupling = 1.0 - sig_l;
                    if self.contact_bias < 6.5 && sealed {
                        coupling = (-off / sig_c).max(0.0);
                    }
                    let change = gain * coupling - span * off;
                    (x + (x + 0.25 * CLOSED) * f32_expm1(change)).max(0.0)
                };
                let ba = b_a[t][j];
                let bm = b_amin[t][j];
                c_a[j] = shape(ba, ba < CLOSED);
                c_amin[j] = shape(bm, ba.min(bm) < CLOSED);
                c_avol[j] = b_avol[t][j] * f32_exp(gain + 0.05 * f32_tanh(volume[j]));
            }

            // Pack CTRL[136]
            let row = &mut ctrl[t];
            row[0..36].copy_from_slice(&c_a);
            row[36..72].copy_from_slice(&c_avol);
            row[72..108].copy_from_slice(&c_amin);
            row[108] = ph_len;
            row[109] = or_len;
            row[110] = av;
            row[111] = sublingual_area;
            row[112] = psub;
            // GLOT_FRAME[23] at 113..136
            row[113] = f0_hz;
            row[114] = oq;
            row[115] = skew;
            row[116] = closure_sharp;
            row[117] = eff_p;
            row[118] = permission;
            row[119] = abduction;
            row[120] = bp.closure[t];
            row[121] = bp.d_asym[t];
            row[122] = d_gap_v;
            row[123] = bp.tail[t];
            row[124] = bp.contact[t];
            row[125] = bp.son[t];
            row[126] = bp.vowel[t];
            row[127] = s_oq_v;
            row[128] = s_asym_v;
            row[129] = s_asp;
            row[130] = 1.0; // period_scale
            row[131] = 1.0; // cycle_amp
            row[132] = 0.0; // source_drift
            row[133] = 0.0; // return_jitter
            row[134] = 0.0; // fry
            row[135] = self.creak[sex];

            // Jets + trace_spec (200 Hz)
            let mut face = [0.0f32; 35];
            let mut b_before_min = f32::INFINITY;
            for j in 0..36 {
                let bm = b_a[t][j].min(b_amin[t][j]);
                if bm < b_before_min {
                    b_before_min = bm;
                }
            }
            let mut gap_min = f32::INFINITY;
            let mut gap_idx = 0usize;
            for j in 0..35 {
                let fval = c_a[j].min(c_amin[j]).min(c_a[j + 1].min(c_amin[j + 1]));
                face[j] = fval;
                if j != 17 && fval >= CLOSED && fval < gap_min {
                    gap_min = fval;
                    gap_idx = j;
                }
            }
            let pos = b_jpos[t].min(34);
            let live = b_jlev[t] > 0.0 && bp.psub[t] > 0.0;
            let orig_ok = live && face[pos] >= CLOSED;
            let candidate = !orig_ok && gap_min < 0.9 * k2 && bp.psub[t] > 0.0;
            let b_face_pos = b_a[t][pos].min(b_amin[t][pos]).min(b_a[t][pos + 1].min(b_amin[t][pos + 1]));
            let was_open = b_face_pos >= CLOSED;
            let relocate = candidate && ((live && was_open) || (!live && gap_min < b_before_min));
            let j_shift = f32_tanh(ut[26]);
            let j_str = ut[27];
            let j_extra = ut[SOURCE_END + 1];
            let j_new = ut[SOURCE_END + 2];
            let j_level = if relocate {
                f32_sigmoid(j_new - 3.5)
            } else if orig_ok {
                b_jlev[t] * f32_exp(0.45 * f32_tanh(j_str) + 0.40 * f32_tanh(j_extra))
            } else {
                0.0
            };
            let site_idx = if relocate { gap_idx } else { pos };
            let site = (site_idx + 1) as f32;

            // `art` with updated voicing, abduction, burst
            let burst_u = ut[28] + ut[SOURCE_END];
            let ptk = convex_residual(bp.art[t][7], 0.35 * f32_tanh(burst_u));
            let teeth = bp.art[t][0];
            let lat = bp.art[t][1];
            let lab = bp.art[t][2];
            let mut gap = if relocate { gap_min } else { bp.art[t][8] };
            let enabled = gap > 0.0 && gap < 0.9 * k2 && j_level > 0.0;

            let sp = &mut spec_200[t];
            sp[0] = sheen_ctrl[0];
            sp[1] = sheen_ctrl[1];
            sp[2] = sheen_ctrl[2];
            if enabled {
                let norm = gap / k2;
                let dx = if site <= 18.0 { ph_len / 18.0 } else { or_len / 18.0 };
                let center = (if site <= 18.0 { 0.0 } else { ph_len })
                    + (site - 0.5 - if site > 18.0 { 18.0 } else { 0.0 }) * dx;
                let mut behind = if relocate {
                    (ph_len + teeth * or_len / or_n - center) / k
                } else {
                    bp.art[t][9]
                };
                behind -= 2.5 * j_shift * dx / k;
                let reach = (0.9 * k / dx + 0.5).floor().max(1.0);
                let map_f = |v: f32| fmap[v.round().clamp(0.0, 34.0) as usize] as f32;
                let target = if relocate { (site + reach).min(35.0) } else { map_f(bp.art[t][10]) };
                let back = if relocate { (site - reach).max(1.0) } else { map_f(bp.art[t][11]) };
                let abd_n = abduction / k2;
                let om_n = bp.art[t][12] / k2;
                let vf = smoothstep_f32(0.28, 0.58, voicing)
                    * (1.0 - smoothstep_f32(0.12, 0.22, abd_n))
                    * smoothstep_f32(0.02, 0.07, om_n)
                    * (1.0 - smoothstep_f32(0.85, 1.5, om_n));
                let active = ((1.0 - 0.5 * vf) * (1.0 + (body[38] - 1.0) * vf)).clamp(0.1, 1.25);
                let weight = smoothstep_f32(1.42, 1.58, behind)
                    * (1.0 - smoothstep_f32(2.6, 4.0, behind))
                    * (1.0 - smoothstep_f32(0.2, 0.5, norm))
                    * (1.0 - smoothstep_f32(0.15, 0.6, lat));
                let alv = if is_female && behind > 1.45 && behind < 2.1 && norm < 0.25 && lab < 0.30 && lat < 0.2 {
                    1.0f32
                } else {
                    0.0f32
                };
                let bright = if weight > 0.45 { alv } else { 0.0 };
                let burst = if abd_n > 0.06 && ptk > 0.01 { ptk } else { 0.0 };
                let wl = smoothstep_f32(0.15, 0.55, lab);
                let flat = (1.0 - smoothstep_f32(1.38, 1.55, behind))
                    * smoothstep_f32(0.02, 0.06, norm)
                    * (wl * (1.0 - smoothstep_f32(0.16, 0.20, norm))
                        + (1.0 - wl) * smoothstep_f32(-0.10, 0.1, behind));
                let mut comp = (0.75 / norm.max(0.04)).min(if lab > 0.5 { 3.2 } else { 2.8 }).max(1.0);
                if !(target == site && (lab > 0.5 || abd_n > 0.08)) {
                    comp = 1.0;
                }
                let sg = 1.364e-6 * 2.44474 * inv_k3
                    * (1.0 - smoothstep_f32(0.35, 0.9, norm))
                    * (1.0 - smoothstep_f32(0.65, 0.95, lat))
                    * comp
                    * (1.0 + 2.0 * burst)
                    * (1.0 - 0.80 * alv)
                    * (body[33] * j_level);
                let tg = 3.0e-6 * 1.59133 * inv_k3
                    * weight
                    * (1.0 + (1.65 * body[34] - 1.0) * bright)
                    * (1.0 + burst)
                    * (body[32] * j_level);
                let inc = ph_n + (teeth + 0.5).floor().max(0.0);
                let max_br = ph_n + or_n - 2.0;
                let tf_c = (inc + bright).min(max_br);
                let tf0 = map_f(tf_c.floor());
                let tf1 = map_f(tf_c.ceil().min(max_br));
                let blend = tf_c - tf_c.floor();
                let tooth = map_f(inc.min(max_br));
                let switch = if lab < 0.3 && behind > 0.25 && behind < 1.45 { 1.0 } else { 0.0 };
                let count = if weight > 0.001 { 2.0 } else { 1.0 };
                if !gap.is_finite() {
                    gap = 0.0;
                }
                sp[3] = site;
                sp[4] = back;
                sp[5] = target;
                sp[6] = tooth;
                sp[7] = tf0;
                sp[8] = tf1;
                sp[9] = blend;
                sp[10] = switch;
                sp[11] = count;
                sp[12] = bright;
                sp[13] = gap;
                sp[14] = flat;
                sp[15] = wl;
                sp[16] = burst;
                sp[17] = behind;
                sp[18] = active;
                sp[19] = sg;
                sp[20] = tg;
                sp[21] = body[15];
            }
        }

        // Lift 200 Hz spec to 750 Hz (128-tick) clock.
        let n_spec = ticks_96k.div_ceil(128);
        let mut spec = Vec::with_capacity(n_spec);
        for i in 0..n_spec {
            let src = ((i * 128) / HOP_96K).min(f_len - 1);
            spec.push(spec_200[src]);
        }
        (ctrl, spec)
    }
}

// ---- Exact helpers matching brain_v7.py ----

#[inline]
fn jet_site(jet: &[f32; 35]) -> (f32, f32) {
    let mut lev = 0.0f32;
    let mut weighted = 0.0f32;
    for i in 0..35 {
        lev += jet[i];
        weighted += (i as f32) * jet[i];
    }
    (weighted / lev.max(1e-12), lev)
}

#[inline]
fn convex_residual(base: f32, delta: f32) -> f32 {
    if delta >= 0.0 {
        base + delta * (1.0 - base)
    } else {
        base * (1.0 + delta)
    }
}

fn oq_target(gp: &[f32; 25], effort: f32, gate: f32, female: bool) -> f32 {
    let bias = gp[15];
    let phase = (gp[23] + bias).clamp(-0.05, 0.25);
    let offset = (gp[14] - 0.10 - if female { 0.02 } else { 0.0 }).clamp(-0.26, 0.26);
    let base = (0.78 - 0.36 * gp[10] + phase + offset).clamp(0.25, 0.95);
    let delta = ((effort.abs() - 2.2) / 10.0).clamp(0.0, 1.0) - 0.5;
    let cut = bias.max(0.0) * gp[16] * (1.0 - gate.clamp(0.0, 1.0));
    ((base - 0.07 * delta).clamp(0.25, 0.95) - cut).clamp(0.25, 0.95)
}

fn pre_sharp(gp: &[f32; 25], effort: f32, female: bool, effort_sharp: f32) -> f32 {
    let t = gp[10];
    let b = gp[11];
    let shape = (0.4 * t + 1.375 * (t - 0.60).max(0.0) + 0.8 * (b - 0.25)).clamp(0.0, 1.0);
    let delta = ((effort.abs() - 2.2) / 10.0).clamp(0.0, 1.0) - 0.5;
    let d_eff = if female { delta } else { delta.max(0.0) };
    (shape + if female { 0.0 } else { 0.09 } + effort_sharp * d_eff).clamp(0.0, 1.0)
}

fn compute_sheen(
    b_s_asp: f32,
    b_d_gap: f32,
    son: f32,
    trace: [f32; 3],
    c_s_asp: f32,
    c_d_gap: f32,
    is_female: bool,
    body0: &[f32; BODY],
    body: &[f32; BODY],
    residual: f32,
) -> [f32; 3] {
    let gains = |s_asp: f32, d_gap: f32, bd: &[f32; BODY]| -> [f32; 3] {
        let dyn_v = s_asp * if is_female { 1.0 } else { 0.65 } + 0.08 * d_gap.clamp(-0.2, 0.2);
        let shade = 1.0 - 0.30 * bd[44] * son;
        [
            bd[46] * bd[42] * shade,
            bd[46] * (bd[39] + 16.0 * dyn_v).max(0.0) * shade,
            900.0 * (bd[40] + 22.0 * dyn_v).max(0.0) * shade,
        ]
    };
    let before = gains(b_s_asp, b_d_gap, body0);
    let after = gains(c_s_asp, c_d_gap, body);
    let mult = f32_exp(0.6 * f32_tanh(residual));
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let sc = if before[i] > 0.0 { after[i] / before[i].max(1e-12) } else { 1.0 };
        out[i] = trace[i] * sc * mult;
    }
    out
}

fn compute_open_envelope(a: &[[f32; 36]], fallback: f32) -> Vec<[f32; 36]> {
    let f = a.len();
    let mut left = vec![[-1isize; 36]; f];
    let mut right = vec![[f as isize; 36]; f];
    for t in 0..f {
        for j in 0..36 {
            let ok = a[t][j] >= 2.0 * CLOSED;
            let prev = if t > 0 { left[t - 1][j] } else { -1 };
            left[t][j] = if ok { t as isize } else { prev };
        }
    }
    for t in (0..f).rev() {
        for j in 0..36 {
            let ok = a[t][j] >= 2.0 * CLOSED;
            let next = if t + 1 < f { right[t + 1][j] } else { f as isize };
            right[t][j] = if ok { t as isize } else { next };
        }
    }
    let mut out = vec![[fallback; 36]; f];
    for t in 0..f {
        let ti = t as isize;
        for j in 0..36 {
            let l = left[t][j];
            let r = right[t][j];
            let idx = if l >= 0 && (ti - l <= r - ti || r == f as isize) { l } else { r };
            if idx >= 0 && (idx as usize) < f {
                out[t][j] = a[idx as usize][j];
            }
        }
    }
    out
}

// ---- Plan30 extraction & 750 Hz Trace v2 -> 200 Hz BasePhys200 ----

#[derive(Clone, Debug)]
pub struct BasePhys200 {
    pub a: Vec<[f32; 36]>,
    pub jet: Vec<[f32; 35]>,
    pub av: Vec<f32>,
    pub psub: Vec<f32>,
    pub f0: Vec<f32>,
    pub voicing: Vec<f32>,
    pub oq: Vec<f32>,
    pub skew: Vec<f32>,
    pub abduction: Vec<f32>,
    pub ph_len: Vec<f32>,
    pub or_len: Vec<f32>,
    pub art: Vec<[f32; 13]>,
    pub son: Vec<f32>,
    pub vowel: Vec<f32>,
    pub effort_pressure: Vec<f32>,
    pub d_asym: Vec<f32>,
    pub d_gap: Vec<f32>,
    pub closure: Vec<f32>,
    pub contact: Vec<f32>,
    pub tail: Vec<f32>,
    pub closure_sharp: Vec<f32>,
    pub s_oq: Vec<f32>,
    pub s_asym: Vec<f32>,
    pub s_asp: Vec<f32>,
    pub sublingual_area: Vec<f32>,
    pub a_vol: Vec<[f32; 36]>,
    pub a_min: Vec<[f32; 36]>,
    pub sheen_ctrl: Vec<[f32; 3]>,
}

impl BasePhys200 {
    pub fn frames(&self) -> usize {
        self.a.len()
    }
}

fn estimate_plan_base_f0(gestures: &[Gesture], is_female: bool) -> f64 {
    let mut vals = Vec::new();
    for g in gestures {
        let f = g.targets.0[ControlKey::F0.index()];
        if f.is_finite() && f > 40.0 && f < 500.0 {
            vals.push(f);
        }
    }
    if vals.is_empty() {
        return if is_female { 205.0 } else { 110.0 };
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Speaking English baseline F0 is close to the 20th–30th percentile of phrase F0 targets
    // (male default 110 Hz has targets ~100–150 Hz; female 205 Hz has targets ~185–260 Hz).
    vals[vals.len() / 3]
}

fn rebase_gesture_f0(gestures: &[Gesture], from_f0: f64, to_f0: f64) -> Vec<Gesture> {
    let ratio = if from_f0 > 40.0 { to_f0 / from_f0 } else { 1.0 };
    let f0_idx = ControlKey::F0.index();
    gestures
        .iter()
        .map(|g| {
            let mut c = g.clone();
            let v = c.targets.0[f0_idx];
            if v.is_finite() && v > 0.0 {
                c.targets.0[f0_idx] = (v * ratio).clamp(50.0, 420.0);
            }
            c
        })
        .collect()
}

/// Extract 100 Hz `[n_frames, 30]` planner features matching `chimera render plan_features`.
pub fn extract_plan_features_from_parts(
    gestures: &[Gesture],
    segs: &[PlannedSegment],
    end: f64,
    tail: f64,
    mix: BodyMix,
    base_f0: f64,
) -> Vec<[f32; PLAN_FEAT_DIM]> {
    let n_frames = ((end + tail) / MOTOR_DT).ceil().max(1.0) as usize;
    let is_female = mix.female >= 0.5 || base_f0 > 145.0;
    let anatomy = if is_female { 1.0 } else { 0.0 };
    let mut score = GestureScore::new();
    score.add_all(gestures);
    let mut blend = [Blended::default(); N_CONTROL];
    let mut features = Vec::with_capacity(n_frames);
    let plan_t0 = segs.first().map_or(0.0, |s| s.t0);
    let span = (end - plan_t0).max(1e-9);

    let silent = |s: &PlannedSegment| {
        matches!(s.kind.as_str(), "silence" | "pause" | "sil") || matches!(s.ipa.as_str(), "" | "_")
    };
    let mut last = segs.len().saturating_sub(1);
    let mut segment_data: Vec<Option<([f64; 5], usize)>> = vec![None; segs.len()];
    for (i, s) in segs.iter().enumerate().rev() {
        if silent(s) {
            continue;
        }
        if segs.get(i + 1).is_none_or(|next| silent(next) || next.t0 > s.t1 + 1e-9) {
            last = i;
        }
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
        let fixed = [
            if manner == 1 { 1.0 } else { 0.0 },
            if matches!(manner, 1 | 3 | 6 | 7) { 1.0 } else { 0.0 },
            if voiceless { 1.0 } else { 0.0 },
            manner as f64 / 10.0,
            s.stress.unwrap_or(0) as f64 / 2.0,
        ];
        segment_data[i] = Some((fixed, last));
    }

    let mut si = 0usize;
    for k in 0..n_frames {
        let t = k as f64 * MOTOR_DT;
        score.blend_all(t, &mut blend);
        let mut row = [0.0f64; PLAN_FEAT_DIM + 1];
        let pitch = blend[ControlKey::F0.index()];
        let hz = if pitch.weight > 0.0 { pitch.value } else { base_f0 };
        row[0] = log2((hz / base_f0).max(0.25));
        row[1] = blend[ControlKey::BREATH.index()].value;
        row[2] = blend[ControlKey::ABDUCTION.index()].value;
        row[3] = blend[ControlKey::CLOSURE.index()].value;
        for key in ArticKey::ALL {
            row[4 + key.index()] = blend[ControlKey::Artic(key).index()].value;
        }
        while si < segs.len() && t >= segs[si].t1 {
            si += 1;
        }
        let j = 4 + N_ARTIC;
        if si < segs.len() && t >= segs[si].t0 {
            if let Some((fixed, last_i)) = segment_data[si] {
                let seg = &segs[si];
                let dur = seg.t1 - seg.t0;
                row[j..j + 5].copy_from_slice(&fixed);
                row[j + 5] = if dur > 1e-9 { ((t - seg.t0) / dur).clamp(0.0, 1.0) } else { 0.0 };
                row[j + 6] = dur.clamp(0.0, 0.5);
                row[j + 8] = if si == last_i || t >= segs[last_i].t1 - 0.15 { 1.0 } else { 0.0 };
            }
        }
        row[j + 7] = ((t - plan_t0) / span).clamp(0.0, 1.0);
        row[j + 9] = anatomy;
        let mut out = [0.0f32; PLAN_FEAT_DIM];
        for c in 0..PLAN_FEAT_DIM {
            let v = row[c] as f32;
            out[c] = if v.is_finite() { v } else { 0.0 };
        }
        features.push(out);
    }
    features
}

/// Exact Rust port of `step0_parity_gate_v4.py::_prepare_controls` (750 Hz Trace v2 -> 200 Hz).
#[allow(clippy::too_many_arguments)]
pub fn prepare_base_phys_v5(
    trace: &PhysicsTrace,
    plan30: &[[f32; PLAN_FEAT_DIM]],
    plan_end: f64,
    src_spans: &[[f64; 5]],
    lead: f64,
    is_female: bool,
    body0: &[f32; BODY],
    glot0: &[f32; 25],
    nasal_coupling: f32,
    effort_sharp: f32,
) -> Result<BasePhys200, String> {
    let n_ctrl = trace.n_ctrl;
    let n_ph = trace.n_ph;
    let n_or = trace.n_or;
    let t_len = trace.ag_96k.len();
    if n_ctrl == 0 || t_len == 0 {
        return Err("empty physics trace".into());
    }
    let stride = 128usize;
    let hop = HOP_96K;
    let f_len = t_len.div_ceil(hop);
    let rw = trace.row_width();
    let aw = trace.aux_width();
    let aux_prefix = 2 * (n_ph + n_or);
    let k = body0[2] as f64;
    let k2 = k * k;

    let ctrl_row = |i: usize| &trace.ctrl_rows[i * rw..(i + 1) * rw];
    let aux_row = |i: usize| &trace.aux_rows[i * aw..(i + 1) * aw];

    // Window [start, end) in 96 kHz samples for centered 200 Hz decimation.
    let mut starts = Vec::with_capacity(f_len);
    let mut ends = Vec::with_capacity(f_len);
    let mut idx = Vec::with_capacity(f_len);
    let mut win_first = Vec::with_capacity(f_len);
    let mut win_last = Vec::with_capacity(f_len);
    for m in 0..f_len {
        let t = m * hop;
        let centre = t + stride / 2;
        let s = centre.saturating_sub(hop / 2);
        let e = (centre + hop / 2).min(t_len);
        starts.push(s);
        ends.push(e);
        idx.push((t / stride).min(n_ctrl - 1));
        win_first.push((s / stride).min(n_ctrl - 1));
        win_last.push(((e.saturating_sub(1)) / stride).min(n_ctrl - 1));
    }

    // Exact block mean helper over a 750 Hz scalar column.
    let block_mean_1d = |vals: &[f64]| -> Vec<f32> {
        let mut pref = Vec::with_capacity(n_ctrl);
        let mut acc = 0.0f64;
        for &v in vals {
            acc += v * (stride as f64);
            pref.push(acc);
        }
        let integral = |t_pos: usize| -> f64 {
            let i = t_pos.saturating_sub(1) / stride;
            let i = i.min(n_ctrl - 1);
            let rem = ((i + 1) * stride) as f64 - (t_pos as f64);
            pref[i] - rem * vals[i]
        };
        let mut out = Vec::with_capacity(f_len);
        for m in 0..f_len {
            let w = (ends[m] - starts[m]).max(1) as f64;
            out.push(((integral(ends[m]) - integral(starts[m])) / w) as f32);
        }
        out
    };

    // Extract native 750 Hz scalar columns.
    let mut c_ph_len = vec![0.0f64; n_ctrl];
    let mut c_or_len = vec![0.0f64; n_ctrl];
    let mut c_av = vec![0.0f64; n_ctrl];
    let mut c_f0_after = vec![0.0f64; n_ctrl];
    let mut c_voice = vec![0.0f64; n_ctrl];
    let mut c_abd = vec![0.0f64; n_ctrl];
    let mut c_plung = vec![0.0f64; n_ctrl];
    let mut c_teeth_s = vec![0.0f64; n_ctrl];
    let mut c_labio = vec![0.0f64; n_ctrl];
    let mut c_lat = vec![0.0f64; n_ctrl];
    let mut c_sub = vec![0.0f64; n_ctrl];
    let mut c_sh0 = vec![0.0f64; n_ctrl];
    let mut c_sh1 = vec![0.0f64; n_ctrl];
    let mut c_sh2 = vec![0.0f64; n_ctrl];
    let mut c_ph_sim = vec![0.0f64; n_ctrl];
    let mut c_or_sim = vec![0.0f64; n_ctrl];
    let mut raw_min_all = vec![0.0f64; n_ctrl];
    let mut raw_min_norm = vec![0.0f64; n_ctrl];

    for i in 0..n_ctrl {
        let cr = ctrl_row(i);
        let cr_next = ctrl_row((i + 1).min(n_ctrl - 1));
        let ar = aux_row(i);
        let ex = &cr[n_ph + n_or..];
        let ex_next = &cr_next[n_ph + n_or..];
        let ax = &ar[aux_prefix..];
        c_ph_len[i] = ex[0] as f64;
        c_or_len[i] = ex[1] as f64;
        c_av[i] = ex[2] as f64;
        c_f0_after[i] = ex_next[5] as f64;
        c_voice[i] = ex[6] as f64;
        c_abd[i] = ex[9] as f64;
        c_plung[i] = ax[0] as f64;
        c_teeth_s[i] = ax[1] as f64;
        c_labio[i] = ax[2] as f64;
        c_lat[i] = ax[3] as f64;
        c_sub[i] = ax[4] as f64;
        c_sh0[i] = ax[5] as f64;
        c_sh1[i] = ax[6] as f64;
        c_sh2[i] = ax[7] as f64;
        c_ph_sim[i] = ax[8] as f64;
        c_or_sim[i] = ax[9] as f64;
        let or_min_slice = &ar[n_ph + n_or + n_ph..aux_prefix];
        let mut mn = f64::INFINITY;
        for &v in or_min_slice {
            if (v as f64) < mn {
                mn = v as f64;
            }
        }
        raw_min_all[i] = mn;
        raw_min_norm[i] = mn / k2;
    }

    let ph_len_200 = block_mean_1d(&c_ph_len);
    let or_len_200 = block_mean_1d(&c_or_len);
    let av_raw_200 = block_mean_1d(&c_av);
    let psub_200 = block_mean_1d(&c_plung);
    let f0_200 = block_mean_1d(&c_f0_after);
    let voice_200 = block_mean_1d(&c_voice);
    let ph_sim_200 = block_mean_1d(&c_ph_sim);
    let or_sim_200 = block_mean_1d(&c_or_sim);
    let teeth_s_200 = block_mean_1d(&c_teeth_s);
    let labio_200 = block_mean_1d(&c_labio);
    let lat_200 = block_mean_1d(&c_lat);
    let sub_200 = block_mean_1d(&c_sub);
    let sh0_200 = block_mean_1d(&c_sh0);
    let sh1_200 = block_mean_1d(&c_sh1);
    let sh2_200 = block_mean_1d(&c_sh2);

    // 36-cell areas (A, A_vol, A_min) at 200 Hz.
    let mut a_200 = vec![[1.0f32; 36]; f_len];
    let mut avol_200 = vec![[1.0f32; 36]; f_len];
    let mut amin_200 = vec![[1.0f32; 36]; f_len];
    let mut col_buf = vec![0.0f64; n_ctrl];
    for (tube_idx, count, off_dst) in [(0usize, n_ph, 0usize), (1usize, n_or, 18usize)] {
        for c in 0..count {
            let src_c = if tube_idx == 0 { c } else { n_ph + c };
            for i in 0..n_ctrl {
                col_buf[i] = ctrl_row(i)[src_c] as f64;
            }
            let bm = block_mean_1d(&col_buf);
            for m in 0..f_len {
                a_200[m][off_dst + c] = bm[m];
            }
            for i in 0..n_ctrl {
                col_buf[i] = aux_row(i)[src_c] as f64;
            }
            let bm_v = block_mean_1d(&col_buf);
            for m in 0..f_len {
                avol_200[m][off_dst + c] = bm_v[m];
            }
            for i in 0..n_ctrl {
                col_buf[i] = aux_row(i)[n_ph + n_or + src_c] as f64;
            }
            let bm_m = block_mean_1d(&col_buf);
            for m in 0..f_len {
                amin_200[m][off_dst + c] = bm_m[m].min(a_200[m][off_dst + c]);
                // Preserve brief closures in each overlap window.
                let mut lo = f32::INFINITY;
                for w_i in win_first[m]..=win_last[m] {
                    let pv = ctrl_row(w_i)[src_c].min(aux_row(w_i)[n_ph + n_or + src_c]);
                    if pv < lo {
                        lo = pv;
                    }
                }
                if lo < CLOSED {
                    amin_200[m][off_dst + c] = lo;
                }
            }
        }
    }

    // PTK envelope at 750 Hz.
    let mut ptk_750 = vec![0.0f32; n_ctrl];
    {
        let mut armed = 0.0f64;
        let mut env = 0.0f64;
        let decay = exp(-1.0 / (750.0 * 0.018));
        let forget = exp(-1.0 / (750.0 * 0.08));
        for i in 0..n_ctrl {
            if raw_min_norm[i] < 0.025 && c_abd[i] > 0.08 * k2 {
                armed = 1.0;
                env = 0.0;
            } else if armed > 0.2 && raw_min_norm[i] >= 0.008 {
                armed = 0.0;
                env = 1.0;
            } else {
                armed *= forget;
                env *= decay;
            }
            ptk_750[i] = env as f32;
        }
    }

    // Source controls at 750 Hz (zero P2 track).
    let mut spans: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut closures: Vec<(f64, f64, f64, f64)> = Vec::new();
    {
        let n_p = plan30.len();
        let mut prev_phase = 1.0f64;
        let mut prev_dur = 0.0f64;
        for i in 0..n_p {
            let cl = plan30[i][3] as f64;
            let vowel = plan30[i][21] as f64;
            let manner = plan30[i][24] as f64;
            let phase = plan30[i][26] as f64;
            let dur = plan30[i][27] as f64;
            let first = dur > 0.0 && (i == 0 || phase <= prev_phase || prev_dur == 0.0 || (dur - prev_dur).abs() > 1e-9);
            if first {
                let a = (i as f64) * 0.01 - phase * dur;
                let b = a + dur;
                if vowel > 0.5 && dur > 0.010 {
                    spans.push((a, b, 0.0, 0.0, 0.0));
                }
                if cl > 0.0 && (manner - 1.0).abs() < 1e-4 {
                    closures.push((a, b, cl, if cl < 0.8 { 4.0 } else { 8.0 }));
                }
                if (manner - 0.5).abs() < 1e-4 {
                    let hit = (0..n_p).any(|j| {
                        let tj = (j as f64) * 0.01;
                        (tj - b).abs() < 0.015 && (plan30[j][3] as f64 - 0.90).abs() < 1e-3
                    });
                    if hit {
                        closures.push((b - 0.005, b + 0.015, 0.90, 8.0));
                    }
                }
            }
            prev_phase = phase;
            prev_dur = dur;
        }
    }
    let use_src_spans: Vec<(f64, f64, f64, f64, f64)> = if !src_spans.is_empty() {
        src_spans
            .iter()
            .map(|sp| (sp[0] + lead, sp[1] + lead, sp[2], sp[3], sp[4]))
            .collect()
    } else {
        spans
    };

    let pb_start = 0.05 + lead;
    let pb_span = plan_end - pb_start;
    let mut eff_p_750 = vec![0.0f64; n_ctrl];
    let mut tail_750 = vec![0.0f32; n_ctrl];
    let mut closure_750 = vec![0.0f32; n_ctrl];
    let mut contact_750 = vec![0.0f32; n_ctrl];
    let mut s_oq_750 = vec![0.0f32; n_ctrl];
    let mut s_asym_750 = vec![0.0f32; n_ctrl];
    let mut s_asp_750 = vec![0.0f32; n_ctrl];
    let mut csharp_750 = vec![0.0f32; n_ctrl];

    let tension = glot0[10] as f64;
    let brightness = glot0[11] as f64;
    let base_sh = (0.4 * tension + 1.375 * (tension - 0.6).max(0.0) + 0.8 * (brightness - 0.25)).clamp(0.0, 1.0);
    let has_explicit_src = !src_spans.is_empty();

    for i in 0..n_ctrl {
        let t = (i as f64) / 750.0;
        let tail = if pb_span > 0.05 { smoothstep_f64(0.72, 0.90, (t - pb_start) / pb_span) } else { 0.0 };
        tail_750[i] = tail as f32;
        let taper = if is_female && pb_span > 0.20 {
            1.0 - 0.09 * smoothstep_f64(0.84, 1.0, (t - pb_start) / pb_span)
        } else {
            1.0
        };
        let eff = c_plung[i] / CM_H2O / taper;
        eff_p_750[i] = eff;

        let mut cw = 0.0f64;
        let mut csum = 0.0f64;
        for &(a, b, val, strength) in &closures {
            let ph = ((1.0 + (t - a) / 0.012).min(1.0 + (b - t) / 0.015)).clamp(0.0, 1.0);
            let act = strength * (0.5 - 0.5 * cos(PI * ph));
            cw += act;
            csum += val * act;
        }
        closure_750[i] = (csum / cw.max(2.0)) as f32;

        let mut mass = 0.0f64;
        let mut sr0 = 0.0f64;
        let mut sr1 = 0.0f64;
        let mut sr2 = 0.0f64;
        let mut past = false;
        let mut future = false;
        for &(a, b, doq, das, dap) in &use_src_spans {
            if b - a <= 0.006 {
                continue;
            }
            if b <= t {
                past = true;
            }
            if t <= a {
                future = true;
            }
            let r = (0.32 * (b - a)).clamp(0.012, 0.036);
            let u = (1.0 - (a - t).max(t - b) / r).clamp(0.0, 1.0);
            let ramp = 0.5 - 0.5 * cos(PI * u);
            mass += ramp;
            sr0 += ramp * doq;
            sr1 += ramp * das;
            sr2 += ramp * dap;
        }
        let mut cont = mass.min(1.0);
        if past && future {
            cont += (1.0 - cont) * c_voice[i];
        }
        contact_750[i] = cont as f32;
        if mass > 1e-6 {
            let denom = mass.max(1.0);
            s_oq_750[i] = (sr0 / denom) as f32;
            s_asym_750[i] = (sr1 / denom) as f32;
            s_asp_750[i] = (sr2 / denom) as f32;
        }
        if !has_explicit_src && c_sh0[i] > 0.0 && (c_sh2[i] > 0.0 || c_sh1[i] > 0.0) {
            let sc = (body0[42] as f64) / c_sh0[i];
            let dyn_v = if c_sh2[i] > 0.0 {
                (c_sh2[i] * sc * ((body0[46] as f64) / 900.0) - (body0[40] as f64)) / 22.0
            } else {
                (c_sh1[i] * sc - (body0[39] as f64)) / 16.0
            };
            let asp = dyn_v / if is_female { 1.0 } else { 0.65 };
            s_asp_750[i] = asp.clamp(0.0, 0.085) as f32;
        }
        let delta = ((eff.abs() - 2.2) / 10.0).clamp(0.0, 1.0) - 0.5;
        let d_eff = if is_female { delta } else { delta.max(0.0) };
        csharp_750[i] = (base_sh + if is_female { 0.0 } else { 0.09 } + (effort_sharp as f64) * d_eff)
            .clamp(0.0, 1.0) as f32;
    }
    let eff_p_200 = block_mean_1d(&eff_p_750);

    // Assemble 200 Hz arrays + legacy jet sites + art[13].
    let mut jet_200 = vec![[0.0f32; 35]; f_len];
    let mut av_200 = vec![0.0f32; f_len];
    let mut oq_200 = vec![0.0f32; f_len];
    let mut skew_200 = vec![0.0f32; f_len];
    let mut abd_200 = vec![0.0f32; f_len];
    let mut art_200 = vec![[0.0f32; 13]; f_len];
    let mut son_200 = vec![0.0f32; f_len];
    let mut vowel_200 = vec![0.0f32; f_len];
    let mut closure_200 = vec![0.0f32; f_len];
    let mut contact_200 = vec![0.0f32; f_len];
    let mut tail_200 = vec![0.0f32; f_len];
    let mut csharp_200 = vec![0.0f32; f_len];
    let mut s_oq_200 = vec![0.0f32; f_len];
    let mut s_asym_200 = vec![0.0f32; f_len];
    let mut s_asp_200 = vec![0.0f32; f_len];
    let mut sheen_200 = vec![[0.0f32; 3]; f_len];

    for m in 0..f_len {
        let j = idx[m];
        let cr = ctrl_row(j);
        let ex = &cr[n_ph + n_or..];
        let ar = aux_row(j);
        let ph_min = &ar[n_ph + n_or..n_ph + n_or + n_ph];
        let or_min = &ar[n_ph + n_or + n_ph..aux_prefix];

        let av_v = av_raw_200[m].max(0.0) * nasal_coupling;
        av_200[m] = av_v;
        oq_200[m] = ex[7];
        skew_200[m] = ex[8];
        abd_200[m] = ex[9];
        closure_200[m] = closure_750[j];
        contact_200[m] = contact_750[j];
        tail_200[m] = tail_750[j];
        csharp_200[m] = csharp_750[j];
        s_oq_200[m] = s_oq_750[j];
        s_asym_200[m] = s_asym_750[j];
        s_asp_200[m] = s_asp_750[j];
        sheen_200[m] = [sh0_200[m], sh1_200[m], sh2_200[m]];

        let ph_l = ph_len_200[m] as f64;
        let or_l = or_len_200[m] as f64;
        let teeth = ((teeth_s_200[m] as f64) - ph_l) / (or_l / (n_or as f64));
        let lab = (labio_200[m] as f64).clamp(0.0, 1.0);
        let lat = (lat_200[m] as f64).clamp(0.0, 1.0);
        let voice = voice_200[m] as f64;
        let amin = raw_min_norm[j];
        let son = smoothstep_f64(0.35, 0.70, voice)
            * smoothstep_f64(0.04, 0.18, (av_raw_200[m] as f64) / k2)
                .max(smoothstep_f64(0.04, 0.09, amin) * (1.0 - smoothstep_f64(1.40, 2.10, amin)));
        let vowel = smoothstep_f64(0.18, 0.52, amin) * smoothstep_f64(0.55, 0.90, voice);
        son_200[m] = son as f32;
        vowel_200[m] = vowel as f32;

        let onset = smoothstep_f64(0.045, 0.09, ((m * hop) as f64) / (FS as f64));
        let mut ptk_max = 0.0f32;
        for w_i in win_first[m]..=win_last[m] {
            if ptk_750[w_i] > ptk_max {
                ptk_max = ptk_750[w_i];
            }
        }

        // Legacy single-site jet (matches `_legacy_sites` in step0_parity_gate_v4.py).
        let total_cells = n_ph + n_or;
        let mut best_i = 0usize;
        let mut best_a = f64::INFINITY;
        let mut oral_min_pos = f64::INFINITY;
        for c in 0..total_cells {
            let v = if c < n_ph { ph_min[c] as f64 } else { or_min[c - n_ph] as f64 };
            if v > 0.0 && v < best_a {
                best_a = v;
                best_i = c;
            }
            if c >= n_ph && v > 0.0 && v < oral_min_pos {
                oral_min_pos = v;
            }
        }
        let in_ph = best_i < n_ph;
        let local = if in_ph { best_i } else { best_i - n_ph };
        let dx_o = or_l / (n_or as f64);
        let dx = if in_ph { ph_l / (n_ph as f64) } else { dx_o };
        let centre = (if in_ph { 0.0 } else { ph_l }) + ((local as f64) + 0.5) * dx;
        let teeth_s_val = ph_l + teeth * dx_o;
        let cell_at = |ci: usize| -> f64 {
            if ci < n_ph { ph_min[ci] as f64 } else { or_min[ci - n_ph] as f64 }
        };
        let y_a = cell_at(best_i);
        let l_raw = if local == 0 { y_a } else { cell_at(best_i - 1) };
        let r_raw = if local + 1 == if in_ph { n_ph } else { n_or } { y_a } else { cell_at(best_i + 1) };
        let l_a = if l_raw > 0.0 { l_raw } else { y_a };
        let r_a = if r_raw > 0.0 { r_raw } else { y_a };
        let curv = 0.5 * (l_a + r_a) - y_a;
        let off = if curv > 1e-12 { ((l_a - r_a) / (4.0 * curv)).clamp(-0.5, 0.5) } else { 0.0 };
        let bc = (teeth_s_val - centre) / k;
        let bp_v = (teeth_s_val - (centre + off * dx)) / k;
        let w_fn = |b: f64| smoothstep_f64(1.42, 1.58, b) * (1.0 - smoothstep_f64(2.6, 4.0, b));
        let wp = w_fn(bp_v);
        let behind = if bc > bp_v && wp >= 0.9 && w_fn(bc) < wp { bp_v } else { bc };
        let branch = |j_in: isize| -> usize {
            if j_in < (n_ph as isize) {
                j_in.clamp(0, (n_ph as isize) - 2) as usize
            } else {
                (j_in as usize).min(total_cells - 2)
            }
        };
        let reach = ((0.9 * k / dx + 0.5).floor() as isize).max(1);
        let src_b = branch(best_i as isize);
        let fwd_b = branch(best_i as isize + reach);
        let bwd_b = branch(best_i as isize - reach);
        let jet_slot = if in_ph { src_b } else { 18 + src_b - n_ph };
        if best_a.is_finite() && best_a < 0.9 * k2 && jet_slot < 35 {
            jet_200[m][jet_slot] = 1.0;
        }
        let gap_out = if best_a.is_finite() { best_a as f32 } else { -1.0 };
        let om_out = if oral_min_pos.is_finite() { oral_min_pos as f32 } else { 0.0 };
        art_200[m] = [
            teeth as f32,
            lat as f32,
            lab as f32,
            voice_200[m],
            abd_200[m],
            son as f32,
            onset as f32,
            ptk_max,
            gap_out,
            behind as f32,
            fwd_b as f32,
            bwd_b as f32,
            om_out,
        ];
    }

    Ok(BasePhys200 {
        a: a_200,
        jet: jet_200,
        av: av_200,
        psub: psub_200,
        f0: f0_200,
        voicing: voice_200,
        oq: oq_200,
        skew: skew_200,
        abduction: abd_200,
        ph_len: ph_sim_200,
        or_len: or_sim_200,
        art: art_200,
        son: son_200,
        vowel: vowel_200,
        effort_pressure: eff_p_200,
        d_asym: vec![0.0; f_len],
        d_gap: vec![0.0; f_len],
        closure: closure_200,
        contact: contact_200,
        tail: tail_200,
        closure_sharp: csharp_200,
        s_oq: s_oq_200,
        s_asym: s_asym_200,
        s_asp: s_asp_200,
        sublingual_area: sub_200,
        a_vol: avol_200,
        a_min: amin_200,
        sheen_ctrl: sheen_200,
    })
}

/// Convenience helper for CLI / tests: synthesize an already-planned `Plan`.
pub fn synthesize_v7_plan(
    model: &V7UnifiedModel,
    plan: &Plan,
    tail: f64,
    is_female: bool,
    plan_f0_hz: f64,
    user_f0_ratio: f32,
    seed: u32,
) -> Result<Vec<f32>, String> {
    model.synthesize_plan(
        &plan.gestures,
        &plan.segments,
        plan.end,
        &plan.src_spans,
        0.0,
        tail,
        is_female,
        plan_f0_hz,
        user_f0_ratio,
        seed,
        0,
        |_, _| {},
    )
}
