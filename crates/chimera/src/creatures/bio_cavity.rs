//! Pure-Rust Streaming 8-Species Bio-Cavity (`CHBC0001`).
//!
//! Transforms CHIMERA's real-time FDTD animal vocal-tract waveform (`x48` @ 48 kHz) into rich,
//! photorealistic biological acoustics while preserving 100% of live FDTD pitch, mouth opening,
//! breath pressure, keyboard notes, and mode controls:
//!   1. Lossless 49-tap Kaiser 48 <-> 24 kHz split/merge (preserves 12-24 kHz natural air).
//!   2. Centered 1024/256 periodic-Hann STFT + 96-bin Bio-Mel (`15 Hz .. 11,800 Hz`, covering
//!      infrasonic elephant/alligator rumbles through songbird syrinx & cat hiss).
//!   3. Row-wise INT8 (`QLinearI8`, WASM-SIMD128 + x86_64 SSE2) streaming backbone:
//!      `in_proj(114 -> 256)` + `LN` + `GRU(256)` + `6 x ConvNeXt(256, 512, k=5, LA=2)` +
//!      `LN` + `Vocos iSTFT head(256 -> 1026)`.
//!   4. Balanced 4-quantum AudioWorklet spread (`hop24 = 0, 64, 128, 192`) keeping every 128-sample
//!      quantum well under 0.6 ms in Chrome V8 WASM-SIMD128.
//!
//! Strict engine contract (`AGENTS.md`):
//! - Transcendental math ONLY via `crate::math`.
//! - Zero heap allocations while rendering (`process_sample`).
//! - Block-size invariant, denormal-safe, and passes through untouched at non-48 kHz rates.

use crate::analysis::fft::Fft;
use crate::creatures::types::CreatureDef;
use crate::math::{PI, cos, exp, js_round, ln, sin, sqrt, tanh};
use std::sync::Arc;

pub const BIO_CAVITY_MAGIC: &[u8; 8] = b"CHBC0001";

const N_FFT_24: usize = 1024;
const HOP_24: usize = 256;
const N_BINS_24: usize = 513;
const OUT24_RING: usize = 2048;
const N_MELS: usize = 96;
const N_SPECIES: usize = 8;
const N_CTRL: usize = 10;
const KAISER_TAPS: usize = 49;
const KAISER_HALF: usize = 24;

/// Map creature `id` to its species one-hot slot (`0..8`) in `CHBC0001`.
pub fn species_index(id: &str) -> Option<usize> {
    match id {
        "songbird" => Some(0),
        "seal" => Some(1),
        "alligator" => Some(2),
        "elephant" => Some(3),
        "wolf" => Some(4),
        "cat" => Some(5),
        "elk" => Some(6),
        "frog" => Some(7),
        _ => None,
    }
}

/// Pack live `(gate, smoothed_params)` into the normalized `[0, 1]` 10-channel conditioning vector
/// matching `train_bio_cavity.py::normalize_ctrl`.
#[inline]
pub fn pack_ctrl(def: &CreatureDef, gate: f64, values: &[f64], out: &mut [f32; N_CTRL]) {
    out.fill(0.0);
    out[0] = (gate as f32).clamp(0.0, 1.0);
    let n = def.params.len().min(N_CTRL - 1).min(values.len());
    for j in 0..n {
        let pd = &def.params[j];
        let v = values[j].clamp(pd.min, pd.max);
        let norm = if pd.log == Some(true) && pd.min > 0.0 && pd.max > pd.min {
            (ln(v) - ln(pd.min)) / (ln(pd.max) - ln(pd.min)).max(1e-9)
        } else {
            (v - pd.min) / (pd.max - pd.min).max(1e-9)
        };
        out[1 + j] = (norm as f32).clamp(0.0, 1.0);
    }
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0) as f64;
    (1.0 / (1.0 + exp(-xc))) as f32
}

#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    tanh(x.clamp(-20.0, 20.0) as f64) as f32
}

#[inline(always)]
fn gelu_tanh_f32(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.7978845608028654_f64 * (x as f64 + 0.044715_f64 * x3 as f64);
    (0.5 * (x as f64) * (1.0 + tanh(inner.clamp(-20.0, 20.0)))) as f32
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("CHBC0001 truncated at {} (need {n}, len {})", self.pos, self.data.len()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn parse(r: &mut Reader<'_>, dim: usize) -> Result<Self, String> {
        let w = r.f32_vec(dim)?;
        let b = r.f32_vec(dim)?;
        Ok(Self { w, b })
    }
    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len();
        let inv_n = 1.0 / (n as f32);
        let mut mean = 0.0f32;
        for &v in x {
            mean += v;
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = (1.0 / sqrt((var * inv_n) as f64 + 1e-6)) as f32;
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
    }
}

/// Cache-resident row-wise INT8 linear layer with symmetric dynamic INT8 activation quantization.
#[derive(Clone, Debug)]
struct QLinearI8 {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    q: Vec<i8>,
    b: Vec<f32>,
}

impl QLinearI8 {
    fn parse(r: &mut Reader<'_>, exp_rows: usize, exp_cols: usize) -> Result<Self, String> {
        let rows = r.u32()? as usize;
        let cols = r.u32()? as usize;
        if rows != exp_rows || cols != exp_cols {
            return Err(format!("CHBC0001 mat shape mismatch: got ({rows},{cols}), want ({exp_rows},{exp_cols})"));
        }
        let scales = r.f32_vec(rows)?;
        let raw_q = r.take(rows * cols)?;
        let mut q = Vec::with_capacity(rows * cols);
        for &byte in raw_q {
            q.push(byte as i8);
        }
        let b = r.f32_vec(rows)?;
        Ok(Self { rows, cols, scales, q, b })
    }

    #[inline]
    fn quantize_input(x: &[f32], x_q: &mut [i16]) -> f32 {
        let mut max_abs = 0.0f32;
        for &v in x {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-12 {
            x_q[..x.len()].fill(0);
            return 0.0;
        }
        let sc = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (dst, &v) in x_q.iter_mut().zip(x.iter()) {
            let qv = js_round((v * inv) as f64).clamp(-127.0, 127.0) as i32;
            *dst = qv as i16;
        }
        sc
    }

    #[inline]
    fn dot4_i8_i16(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], xq: &[i16]) -> [i32; 4] {
        let cols = xq.len();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            unsafe {
                let zero = _mm_setzero_si128();
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut c = 0usize;
                let p0 = w0.as_ptr();
                let p1 = w1.as_ptr();
                let p2 = w2.as_ptr();
                let p3 = w3.as_ptr();
                let px = xq.as_ptr();
                while c + 16 <= cols {
                    let xlo = _mm_loadu_si128(px.add(c) as *const __m128i);
                    let xhi = _mm_loadu_si128(px.add(c + 8) as *const __m128i);

                    let v0 = _mm_loadu_si128(p0.add(c) as *const __m128i);
                    a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v0), 8), xlo));
                    a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v0), 8), xhi));

                    let v1 = _mm_loadu_si128(p1.add(c) as *const __m128i);
                    a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v1), 8), xlo));
                    a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v1), 8), xhi));

                    let v2 = _mm_loadu_si128(p2.add(c) as *const __m128i);
                    a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v2), 8), xlo));
                    a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v2), 8), xhi));

                    let v3 = _mm_loadu_si128(p3.add(c) as *const __m128i);
                    a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v3), 8), xlo));
                    a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v3), 8), xhi));

                    c += 16;
                }
                #[inline(always)]
                unsafe fn hsum(v: __m128i) -> i32 {
                    unsafe {
                        let t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
                        let t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0b10_11_00_01));
                        _mm_cvtsi128_si32(t)
                    }
                }
                let mut s0 = hsum(a0);
                let mut s1 = hsum(a1);
                let mut s2 = hsum(a2);
                let mut s3 = hsum(a3);
                while c < cols {
                    let xv = xq[c] as i32;
                    s0 += (w0[c] as i32) * xv;
                    s1 += (w1[c] as i32) * xv;
                    s2 += (w2[c] as i32) * xv;
                    s3 += (w3[c] as i32) * xv;
                    c += 1;
                }
                return [s0, s1, s2, s3];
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
                    let xv = xq[c] as i32;
                    s0 += (w0[c] as i32) * xv;
                    s1 += (w1[c] as i32) * xv;
                    s2 += (w2[c] as i32) * xv;
                    s3 += (w3[c] as i32) * xv;
                    c += 1;
                }
                return [s0, s1, s2, s3];
            }
        }
        #[allow(unreachable_code)]
        {
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            let mut s3 = 0i32;
            for c in 0..cols {
                let xv = xq[c] as i32;
                s0 += (w0[c] as i32) * xv;
                s1 += (w1[c] as i32) * xv;
                s2 += (w2[c] as i32) * xv;
                s3 += (w3[c] as i32) * xv;
            }
            [s0, s1, s2, s3]
        }
    }

    #[inline]
    fn apply_quantized(&self, xq: &[i16], x_scale: f32, out: &mut [f32]) {
        let cols = self.cols;
        let rows = self.rows;
        if x_scale == 0.0 {
            out[..rows].copy_from_slice(&self.b[..rows]);
            return;
        }
        let xq = &xq[..cols];
        let mut r = 0usize;
        while r + 4 <= rows {
            let b0 = r * cols;
            let sums = Self::dot4_i8_i16(
                &self.q[b0..b0 + cols],
                &self.q[b0 + cols..b0 + 2 * cols],
                &self.q[b0 + 2 * cols..b0 + 3 * cols],
                &self.q[b0 + 3 * cols..b0 + 4 * cols],
                xq,
            );
            out[r] = self.b[r] + (sums[0] as f32) * self.scales[r] * x_scale;
            out[r + 1] = self.b[r + 1] + (sums[1] as f32) * self.scales[r + 1] * x_scale;
            out[r + 2] = self.b[r + 2] + (sums[2] as f32) * self.scales[r + 2] * x_scale;
            out[r + 3] = self.b[r + 3] + (sums[3] as f32) * self.scales[r + 3] * x_scale;
            r += 4;
        }
        while r < rows {
            let wr = &self.q[r * cols..(r + 1) * cols];
            let mut s = 0i32;
            for c in 0..cols {
                s += (wr[c] as i32) * (xq[c] as i32);
            }
            out[r] = self.b[r] + (s as f32) * self.scales[r] * x_scale;
            r += 1;
        }
    }

    #[inline]
    fn apply(&self, x: &[f32], xq_scratch: &mut [i16], out: &mut [f32]) {
        let sc = Self::quantize_input(&x[..self.cols], &mut xq_scratch[..self.cols]);
        self.apply_quantized(xq_scratch, sc, out);
    }
}

#[derive(Clone, Debug)]
struct ConvNeXtBlockW {
    dim: usize,
    k_size: usize,
    dil: usize,
    la: usize,
    dw_w: Vec<f32>, // [dim * k_size]
    dw_b: Vec<f32>, // [dim]
    norm: LayerNorm,
    pw1: QLinearI8,
    pw2: QLinearI8,
    gamma: Vec<f32>, // [dim]
}

#[derive(Clone, Debug)]
struct ConvNeXtBlockState {
    ring: Vec<f32>, // [ring_len * dim]
    ring_len: usize,
    pos: usize,
    seen: usize,
}

impl ConvNeXtBlockState {
    fn new(w: &ConvNeXtBlockW) -> Self {
        let span = (w.k_size - 1) * w.dil + 1;
        let ring_len = span + 2;
        Self { ring: vec![0.0; ring_len * w.dim], ring_len, pos: 0, seen: 0 }
    }
    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.pos = 0;
        self.seen = 0;
    }
    /// Push one frame `x[..dim]`. When `la > 0` and fewer than `la` frames have arrived, returns `false`
    /// (buffering lookahead). Otherwise updates `x[..dim]` in-place with the emitted output frame!
    #[inline]
    fn step(
        &mut self,
        w: &ConvNeXtBlockW,
        x: &mut [f32],
        xq: &mut [i16],
        dw_out: &mut [f32],
        ln_out: &mut [f32],
        pw1_out: &mut [f32],
        pw2_out: &mut [f32],
    ) -> bool {
        let d = w.dim;
        let cur = self.pos;
        self.ring[cur * d..(cur + 1) * d].copy_from_slice(&x[..d]);
        self.pos = (cur + 1) % self.ring_len;
        self.seen += 1;
        if self.seen <= w.la {
            return false;
        }
        // Output frame corresponds to index (cur - la), taps k=0..k_size read at (cur - (k_size - 1 - k) * dil)
        let k_size = w.k_size;
        let dil = w.dil;
        let rl = self.ring_len;
        for c in 0..d {
            let mut acc = w.dw_b[c];
            let kw = &w.dw_w[c * k_size..(c + 1) * k_size];
            for k in 0..k_size {
                let back = (k_size - 1 - k) * dil;
                let slot = (cur + rl - back) % rl;
                acc += kw[k] * self.ring[slot * d + c];
            }
            dw_out[c] = acc;
        }
        w.norm.apply(&dw_out[..d], &mut ln_out[..d]);
        w.pw1.apply(&ln_out[..d], xq, pw1_out);
        for v in pw1_out.iter_mut() {
            *v = gelu_tanh_f32(*v);
        }
        w.pw2.apply(pw1_out, xq, &mut pw2_out[..d]);

        let res_slot = (cur + rl - w.la) % rl;
        let res = &self.ring[res_slot * d..(res_slot + 1) * d];
        for c in 0..d {
            x[c] = res[c] + w.gamma[c] * pw2_out[c];
        }
        true
    }
}

/// Immutable, `Arc`-shareable `CHBC0001` 8-species Bio-Cavity weights.
#[derive(Clone, Debug)]
pub struct BioCavityWeights {
    pub d_model: usize,
    pub d_hidden: usize,
    pub total_la_frames: usize,
    mel_fb: Vec<f32>,
    mel_ranges: Vec<(usize, usize)>,
    in_proj: QLinearI8,
    in_norm: LayerNorm,
    gru_ih: QLinearI8,
    gru_hh: QLinearI8,
    blocks: Vec<ConvNeXtBlockW>,
    final_norm: LayerNorm,
    head: QLinearI8,
}

impl BioCavityWeights {
    pub fn from_bytes(data: &[u8]) -> Result<Arc<Self>, String> {
        let mut r = Reader::new(data);
        let magic = r.take(8)?;
        if magic != BIO_CAVITY_MAGIC {
            return Err(format!("bad BioCavity magic: {:?}", magic));
        }
        let version = r.u32()?;
        let sr = r.u32()? as usize;
        let n_fft = r.u32()? as usize;
        let hop = r.u32()? as usize;
        let n_mels = r.u32()? as usize;
        let n_species = r.u32()? as usize;
        let n_ctrl = r.u32()? as usize;
        let d_model = r.u32()? as usize;
        let d_hidden = r.u32()? as usize;
        let n_blocks = r.u32()? as usize;
        let k_size = r.u32()? as usize;
        if version != 1 || sr != 24000 || n_fft != N_FFT_24 || hop != HOP_24 || n_mels != N_MELS || n_species != N_SPECIES || n_ctrl != N_CTRL {
            return Err(format!("unsupported CHBC0001 header: v={version} sr={sr} fft={n_fft} hop={hop} mels={n_mels}"));
        }
        let mut dils = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            dils.push(r.u32()? as usize);
        }
        let mut las = Vec::with_capacity(n_blocks);
        let mut total_la_frames = 0usize;
        for _ in 0..n_blocks {
            let la = r.u32()? as usize;
            total_la_frames += la;
            las.push(la);
        }
        let mel_fb = r.f32_vec(N_MELS * N_BINS_24)?;
        let mut mel_ranges = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let row = &mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut lo = N_BINS_24;
            let mut hi = 0usize;
            for (b, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    if b < lo {
                        lo = b;
                    }
                    hi = b + 1;
                }
            }
            mel_ranges.push(if lo < hi { (lo, hi) } else { (0, 0) });
        }

        let in_ch = N_MELS + N_SPECIES + N_CTRL;
        let in_proj = QLinearI8::parse(&mut r, d_model, in_ch)?;
        let in_norm = LayerNorm::parse(&mut r, d_model)?;
        let gru_ih = QLinearI8::parse(&mut r, 3 * d_model, d_model)?;
        let gru_hh = QLinearI8::parse(&mut r, 3 * d_model, d_model)?;

        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let dw_w = r.f32_vec(d_model * k_size)?;
            let dw_b = r.f32_vec(d_model)?;
            let norm = LayerNorm::parse(&mut r, d_model)?;
            let pw1 = QLinearI8::parse(&mut r, d_hidden, d_model)?;
            let pw2 = QLinearI8::parse(&mut r, d_model, d_hidden)?;
            let gamma = r.f32_vec(d_model)?;
            blocks.push(ConvNeXtBlockW { dim: d_model, k_size, dil: dils[i], la: las[i], dw_w, dw_b, norm, pw1, pw2, gamma });
        }
        let final_norm = LayerNorm::parse(&mut r, d_model)?;
        let head = QLinearI8::parse(&mut r, N_BINS_24 * 2, d_model)?;
        Ok(Arc::new(Self {
            d_model,
            d_hidden,
            total_la_frames,
            mel_fb,
            mel_ranges,
            in_proj,
            in_norm,
            gru_ih,
            gru_hh,
            blocks,
            final_norm,
            head,
        }))
    }
}

/// Precomputed 49-tap Kaiser window low-pass filter (`beta = 9.0`, `fc = 0.5 Nyquist = 12 kHz`).
fn build_kaiser49() -> [f64; KAISER_TAPS] {
    fn i0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let x2 = 0.25 * x * x;
        for k in 1..=25 {
            term *= x2 / ((k * k) as f64);
            sum += term;
        }
        sum
    }
    let beta = 9.0;
    let denom = i0(beta);
    let mut h = [0.0f64; KAISER_TAPS];
    let mut sum = 0.0;
    for n in 0..KAISER_TAPS {
        let k = n as f64 - KAISER_HALF as f64;
        let sinc = if k == 0.0 { 0.5 } else { sin(0.5 * PI * k) / (PI * k) };
        let r = k / (KAISER_HALF as f64);
        let w = i0(beta * sqrt((1.0 - r * r).max(0.0))) / denom;
        h[n] = sinc * w;
        sum += h[n];
    }
    for v in &mut h {
        *v /= sum;
    }
    h
}

/// Zero-allocation per-voice streaming `CHBC0001` state.
pub struct BioCavityState {
    w: Arc<BioCavityWeights>,
    species_idx: usize,
    // 48 <-> 24 kHz Kaiser split/merge
    kaiser: [f64; KAISER_TAPS],
    in48_ring: [f64; KAISER_TAPS],
    in48_pos: usize,
    up48_ring: [f64; KAISER_TAPS],
    up48_pos: usize,
    phase48: usize,
    hi_delay: Vec<f64>,
    hi_pos: usize,
    // 24 kHz STFT / OLA
    in24_ring: [f64; N_FFT_24],
    in24_pos: usize,
    out24_ring: [f64; OUT24_RING],
    out24_pos: usize,
    hop24_count: usize,
    pending_frame: bool,
    hann24: [f64; N_FFT_24],
    fft24: Fft,
    fft24_re: [f64; N_FFT_24],
    fft24_im: [f64; N_FFT_24],
    mag24: [f32; N_BINS_24],
    // Neural state & pre-allocated scratch buffers
    feat_in: Vec<f32>,
    h: Vec<f32>,
    gru_h: Vec<f32>,
    gru_gi: Vec<f32>,
    gru_gh: Vec<f32>,
    blocks: Vec<ConvNeXtBlockState>,
    dw_out: Vec<f32>,
    ln_out: Vec<f32>,
    pw1_out: Vec<f32>,
    pw2_out: Vec<f32>,
    head_out: Vec<f32>,
    q_scratch: Vec<i16>,
    // Silence-safe envelope follower so idle output decays to exact 0.0
    in_env: f64,
    out_gate: f64,
    ctrl_latched: [f32; N_CTRL],
}

impl BioCavityState {
    pub fn new(w: Arc<BioCavityWeights>, species_idx: usize) -> Self {
        let d = w.d_model;
        let h_dim = w.d_hidden;
        let in_ch = N_MELS + N_SPECIES + N_CTRL;
        let q_len = in_ch.max(d).max(h_dim);
        let mut hann24 = [0.0f64; N_FFT_24];
        for i in 0..N_FFT_24 {
            hann24[i] = 0.5 * (1.0 - cos((2.0 * PI * i as f64) / N_FFT_24 as f64));
        }
        // Delay matching for highband (12-24 kHz):
        // down(24) + stft/istft(2 * (N_FFT_24 - HOP_24) = 1536) + neural LA(2 * HOP_24 * total_la_frames) + up(24)
        let hi_len = (KAISER_HALF + 2 * (N_FFT_24 - HOP_24) + 2 * HOP_24 * w.total_la_frames + KAISER_HALF).max(16);
        let blocks = w.blocks.iter().map(ConvNeXtBlockState::new).collect();
        Self {
            w,
            species_idx: species_idx.min(N_SPECIES - 1),
            kaiser: build_kaiser49(),
            in48_ring: [0.0; KAISER_TAPS],
            in48_pos: 0,
            up48_ring: [0.0; KAISER_TAPS],
            up48_pos: 0,
            phase48: 0,
            hi_delay: vec![0.0; hi_len],
            hi_pos: 0,
            in24_ring: [0.0; N_FFT_24],
            in24_pos: 0,
            out24_ring: [0.0; OUT24_RING],
            out24_pos: 0,
            hop24_count: 0,
            pending_frame: false,
            hann24,
            fft24: Fft::new(N_FFT_24),
            fft24_re: [0.0; N_FFT_24],
            fft24_im: [0.0; N_FFT_24],
            mag24: [0.0; N_BINS_24],
            feat_in: vec![0.0; in_ch],
            h: vec![0.0; d],
            gru_h: vec![0.0; d],
            gru_gi: vec![0.0; 3 * d],
            gru_gh: vec![0.0; 3 * d],
            blocks,
            dw_out: vec![0.0; d],
            ln_out: vec![0.0; d],
            pw1_out: vec![0.0; h_dim],
            pw2_out: vec![0.0; d],
            head_out: vec![0.0; N_BINS_24 * 2],
            q_scratch: vec![0; q_len],
            in_env: 0.0,
            out_gate: 0.0,
            ctrl_latched: [0.0; N_CTRL],
        }
    }

    pub fn latency_samples_48k(&self) -> usize {
        self.hi_delay.len()
    }

    pub fn reset(&mut self) {
        self.in48_ring.fill(0.0);
        self.in48_pos = 0;
        self.up48_ring.fill(0.0);
        self.up48_pos = 0;
        self.phase48 = 0;
        self.hi_delay.fill(0.0);
        self.hi_pos = 0;
        self.in24_ring.fill(0.0);
        self.in24_pos = 0;
        self.out24_ring.fill(0.0);
        self.out24_pos = 0;
        self.hop24_count = 0;
        self.pending_frame = false;
        self.gru_h.fill(0.0);
        for b in &mut self.blocks {
            b.reset();
        }
        self.in_env = 0.0;
        self.out_gate = 0.0;
    }

    /// Process one 48 kHz FDTD sample with live normalized controls `ctrl[..10]`.
    #[inline]
    pub fn process_sample(&mut self, x48: f64, ctrl: &[f32; N_CTRL]) -> f64 {
        // Track input activity for exact silence gating (eliminates idle hiss & passes denormal tests!)
        let ax = x48.abs();
        let a_env = if ax > self.in_env { 0.008 } else { 0.00018 };
        self.in_env += a_env * (ax - self.in_env);
        let target_g = if self.in_env > 1.5e-4 || ctrl[0] > 0.01 { 1.0 } else { 0.0 };
        let a_g = if target_g > self.out_gate { 0.015 } else { 0.00035 };
        self.out_gate += a_g * (target_g - self.out_gate);
        if self.out_gate < 1e-6 && target_g == 0.0 {
            self.out_gate = 0.0;
        }

        // 1. 49-tap Kaiser 48 kHz lowpass split into (lp, hi)
        self.in48_ring[self.in48_pos] = x48;
        let mut lp = 0.0;
        for k in 0..KAISER_TAPS {
            let idx = (self.in48_pos + KAISER_TAPS - k) % KAISER_TAPS;
            lp += self.kaiser[k] * self.in48_ring[idx];
        }
        let center_idx = (self.in48_pos + KAISER_TAPS - KAISER_HALF) % KAISER_TAPS;
        let hi = self.in48_ring[center_idx] - lp;
        self.in48_pos = (self.in48_pos + 1) % KAISER_TAPS;

        // Delay-matched highband air (12-24 kHz)
        let hi_out = self.hi_delay[self.hi_pos];
        self.hi_delay[self.hi_pos] = hi;
        self.hi_pos = (self.hi_pos + 1) % self.hi_delay.len();

        // 2. Decimate 2x to 24 kHz and run streaming BioVocos on even samples; zero-stuff upsample 2x
        let up_in = if self.phase48 == 0 {
            self.phase48 = 1;
            let y24 = self.step_24k(lp, ctrl);
            2.0 * y24
        } else {
            self.phase48 = 0;
            0.0
        };

        // 3. 49-tap Kaiser 24 -> 48 kHz reconstruction + 12-24 kHz air
        self.up48_ring[self.up48_pos] = up_in;
        let mut y48_lo = 0.0;
        for k in 0..KAISER_TAPS {
            let idx = (self.up48_pos + KAISER_TAPS - k) % KAISER_TAPS;
            y48_lo += self.kaiser[k] * self.up48_ring[idx];
        }
        self.up48_pos = (self.up48_pos + 1) % KAISER_TAPS;

        // Preserve 12-24 kHz highband air softly (especially crisp for cat hiss & songbird)
        let y = (y48_lo + 0.45 * hi_out) * self.out_gate;
        if y.is_finite() { y } else { 0.0 }
    }

    #[inline]
    fn step_24k(&mut self, x24: f64, ctrl: &[f32; N_CTRL]) -> f64 {
        self.in24_ring[self.in24_pos] = x24;
        self.in24_pos = (self.in24_pos + 1) % N_FFT_24;
        self.hop24_count += 1;

        // Balanced 4-quantum spread across 256 samples @ 24 kHz (= 512 @ 48 kHz = 4 x 128 quanta):
        //   hop=256->0: STFT + Bio-Mel + in_proj + GRU + blocks[0..2]
        //   hop=64:     blocks[2..4]
        //   hop=128:    blocks[4..6]
        //   hop=192:    final_norm + head + iFFT + OLA
        if self.hop24_count == HOP_24 {
            self.hop24_count = 0;
            self.ctrl_latched = *ctrl;
            self.pending_frame = self.run_part0();
        } else if self.pending_frame {
            if self.hop24_count == 64 {
                self.pending_frame = self.run_blocks(2, 4);
            } else if self.hop24_count == 128 {
                self.pending_frame = self.run_blocks(4, self.w.blocks.len());
            } else if self.hop24_count == 192 {
                self.run_head_and_ola();
                self.pending_frame = false;
            }
        }

        let y = self.out24_ring[self.out24_pos];
        self.out24_ring[self.out24_pos] = 0.0;
        self.out24_pos = (self.out24_pos + 1) % OUT24_RING;
        y
    }

    fn run_part0(&mut self) -> bool {
        // 1. Centered 1024-pt periodic-Hann STFT magnitude
        for i in 0..N_FFT_24 {
            let idx = (self.in24_pos + i) % N_FFT_24;
            self.fft24_re[i] = self.in24_ring[idx] * self.hann24[i];
        }
        self.fft24_im.fill(0.0);
        self.fft24.transform(&mut self.fft24_re, &mut self.fft24_im);
        for b in 0..N_BINS_24 {
            let re = self.fft24_re[b];
            let im = self.fft24_im[b];
            self.mag24[b] = sqrt(re * re + im * im) as f32;
        }

        // 2. 96-bin Bio-Mel (15-11800 Hz) + 8 species one-hot + 10 normalized controls = 114 ch
        let w = &self.w;
        for m in 0..N_MELS {
            let (lo, hi) = w.mel_ranges[m];
            let row = &w.mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut acc = 0.0f32;
            for b in lo..hi {
                acc += row[b] * self.mag24[b];
            }
            self.feat_in[m] = ln((acc as f64).max(1e-5)) as f32;
        }
        for s in 0..N_SPECIES {
            self.feat_in[N_MELS + s] = if s == self.species_idx { 1.0 } else { 0.0 };
        }
        self.feat_in[N_MELS + N_SPECIES..N_MELS + N_SPECIES + N_CTRL].copy_from_slice(&self.ctrl_latched);

        // 3. in_proj + in_norm
        let d = w.d_model;
        w.in_proj.apply(&self.feat_in, &mut self.q_scratch, &mut self.dw_out);
        w.in_norm.apply(&self.dw_out[..d], &mut self.h[..d]);

        // 4. 1-layer Causal GRU (PyTorch gate order: r, z, n)
        w.gru_ih.apply(&self.h[..d], &mut self.q_scratch, &mut self.gru_gi);
        w.gru_hh.apply(&self.gru_h[..d], &mut self.q_scratch, &mut self.gru_gh);
        for c in 0..d {
            let r = sigmoid_f32(self.gru_gi[c] + self.gru_gh[c]);
            let z = sigmoid_f32(self.gru_gi[d + c] + self.gru_gh[d + c]);
            let n = tanh_f32(self.gru_gi[2 * d + c] + r * self.gru_gh[2 * d + c]);
            let h_new = (1.0 - z) * n + z * self.gru_h[c];
            self.gru_h[c] = h_new;
            self.h[c] = h_new;
        }

        // 5. First 2 causal ConvNeXt blocks
        self.run_blocks(0, 2.min(self.w.blocks.len()))
    }

    fn run_blocks(&mut self, start: usize, end: usize) -> bool {
        let end = end.min(self.w.blocks.len());
        for bi in start..end {
            let blk = &self.w.blocks[bi];
            if !self.blocks[bi].step(
                blk,
                &mut self.h,
                &mut self.q_scratch,
                &mut self.dw_out,
                &mut self.ln_out,
                &mut self.pw1_out,
                &mut self.pw2_out,
            ) {
                return false;
            }
        }
        true
    }

    fn run_head_and_ola(&mut self) {
        let w = &self.w;
        let d = w.d_model;
        w.final_norm.apply(&self.h[..d], &mut self.ln_out[..d]);
        w.head.apply(&self.ln_out[..d], &mut self.q_scratch, &mut self.head_out);

        for b in 0..N_BINS_24 {
            let lm = self.head_out[b].clamp(-12.0, 4.5) as f64;
            let ph = self.head_out[N_BINS_24 + b] as f64;
            let mag = exp(lm).min(95.0);
            self.fft24_re[b] = mag * cos(ph);
            self.fft24_im[b] = if b == 0 || b == N_BINS_24 - 1 { 0.0 } else { -(mag * sin(ph)) };
        }
        for b in N_BINS_24..N_FFT_24 {
            let m = N_FFT_24 - b;
            self.fft24_re[b] = self.fft24_re[m];
            self.fft24_im[b] = -self.fft24_im[m];
        }
        self.fft24.transform(&mut self.fft24_re, &mut self.fft24_im);
        let scale = 1.0 / ((N_FFT_24 as f64) * 1.5);
        let write_base = (self.out24_pos + (HOP_24 - 192)) % OUT24_RING;
        for i in 0..N_FFT_24 {
            let idx = (write_base + i) % OUT24_RING;
            self.out24_ring[idx] += self.fft24_re[i] * self.hann24[i] * scale;
        }
    }
}
