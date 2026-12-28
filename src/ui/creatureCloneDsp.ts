/**
 * Pure-browser DSP analyzer for simple animal voice & call cloning (`wolf`/Dog, `cat`, `songbird`).
 *
 * Extracts BOTH:
 *   1. Static individual timbre/anatomy (`CreatureBodyProfile`: tract scale, pitch register,
 *      brightness shelf, roughness bias, bounded 6-band LTAS residual EQ) for keyboard play and
 *      built-in calls.
 *   2. Editable keyframed call trajectory (`CallKey[]` + `pitchRef` + compact envelope preview)
 *      via multi-channel Douglas-Peucker simplification so users can replay, transpose, and edit
 *      cloned calls on a visual timeline.
 *
 * Zero external dependencies, zero raw audio retained, runs in <50 ms on CPU.
 */

import type { CallKey, CreatureBodyProfile } from "../wasm/types.ts";

export type CloneSpeciesId = "wolf" | "cat" | "songbird";

export const CLONE_SPECIES_IDS: readonly CloneSpeciesId[] = ["wolf", "cat", "songbird"] as const;

export function isCloneSpecies(id: string): id is CloneSpeciesId {
  return id === "wolf" || id === "cat" || id === "songbird";
}

export const CREATURE_EQ_BANDS_HZ = [120, 350, 900, 2200, 4800, 8500] as const;

export interface ExtractedAnimalClone {
  speciesId: CloneSpeciesId;
  body: CreatureBodyProfile;
  call: {
    pitchRef: number;
    duration: number;
    keys: CallKey[];
    wavePeaks: number[];
  };
  diagnostics: {
    voicedRatio: number;
    medianF0Hz: number;
    centroidHz: number;
    trimmedDurationSec: number;
    detectedRegime: string;
  };
}

interface SpeciesRef {
  f0Min: number;
  f0Max: number;
  nominalPitch: number;
  nominalCentroid: number;
  nominalRough: number;
  /** Nominal relative 6-band LTAS profile (dB, zero-mean) at CREATURE_EQ_BANDS_HZ */
  nominalLtas: [number, number, number, number, number, number];
  /** Primary & secondary editable parameter keys for the visual curve editor */
  primaryParam: string;
  secondaryParam: string;
  /** Default pressure range [min, max] */
  pressureLo: number;
  pressureHi: number;
}

const SPECIES_REFS: Record<CloneSpeciesId, SpeciesRef> = {
  // Calibrated directly against 48 kHz WASM + CHBC0001 Bio-Cavity canonical renders
  // via `bun tools/creature-clone-eval.ts` (zero-offset self-reconstruction baselines).
  wolf: {
    f0Min: 75,
    f0Max: 1150,
    nominalPitch: 420,
    nominalCentroid: 1150,
    nominalRough: 0.30,
    nominalLtas: [0.96, 22.84, 17.66, -1.14, -14.77, -25.56],
    primaryParam: "mouth",
    secondaryParam: "rough",
    pressureLo: 6.5,
    pressureHi: 25.0,
  },
  cat: {
    f0Min: 185,
    f0Max: 1550,
    nominalPitch: 670,
    nominalCentroid: 2230,
    nominalRough: 0.28,
    nominalLtas: [2.91, 4.77, 12.74, 10.82, -11.98, -19.24],
    primaryParam: "mouth",
    secondaryParam: "vowel",
    pressureLo: 4.5,
    pressureHi: 10.4,
  },
  songbird: {
    f0Min: 900,
    f0Max: 8800,
    nominalPitch: 3500,
    nominalCentroid: 4730,
    nominalRough: 0.32,
    nominalLtas: [-10.41, -13.61, -13.10, 16.79, 17.28, 3.06],
    primaryParam: "gape",
    secondaryParam: "drive",
    pressureLo: 0.35,
    pressureHi: 1.65,
  },
};

export function speciesTimelineMeta(speciesId: CloneSpeciesId): {
  f0Min: number;
  f0Max: number;
  primaryParam: string;
  secondaryParam: string;
} {
  const r = SPECIES_REFS[speciesId];
  return {
    f0Min: r.f0Min,
    f0Max: r.f0Max,
    primaryParam: r.primaryParam,
    secondaryParam: r.secondaryParam,
  };
}

export function defaultCreatureBody(): CreatureBodyProfile {
  return {
    tractScale: 1.0,
    pitchScale: 1.0,
    brightnessDb: 0.0,
    roughnessBias: 0.0,
    eqGainsDb: [0, 0, 0, 0, 0, 0],
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function roundN(v: number, digits = 3): number {
  const p = Math.pow(10, digits);
  return Math.round(v * p) / p;
}

/** Linear-interpolated resampling to 24 kHz mono (covers 15 Hz .. 11.8 kHz biological band). */
export function resampleTo24k(samples: Float32Array, srcRate: number): Float32Array {
  const targetRate = 24000;
  if (samples.length === 0) return new Float32Array(0);
  if (Math.abs(srcRate - targetRate) < 1) {
    return samples.slice();
  }
  const ratio = srcRate / targetRate;
  const outLen = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = samples[idx] ?? 0;
    const b = samples[Math.min(samples.length - 1, idx + 1)] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/** In-place iterative radix-2 Cooley-Tukey FFT. */
function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1;
      let curIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

/** YIN cumulative mean normalized difference pitch detector for mammals (75..1550 Hz). */
function detectPitchYin(
  buf: Float32Array,
  offset: number,
  winSize: number,
  fs: number,
  fMin: number,
  fMax: number,
): { hz: number; voicing: number } {
  const maxLag = Math.min(winSize >> 1, Math.floor(fs / fMin));
  const minLag = Math.max(2, Math.floor(fs / fMax));
  if (maxLag <= minLag + 2 || offset + winSize > buf.length) {
    return { hz: 0, voicing: 0 };
  }
  const diff = new Float32Array(maxLag + 1);
  const cmnd = new Float32Array(maxLag + 1);
  const half = winSize >> 1;
  let running = 0;
  cmnd[0] = 1;
  for (let tau = 1; tau <= maxLag; tau++) {
    let s = 0;
    for (let i = 0; i < half; i++) {
      const d = buf[offset + i] - buf[offset + i + tau];
      s += d * d;
    }
    diff[tau] = s;
    running += s;
    cmnd[tau] = running > 1e-12 ? (s * tau) / running : 1;
  }

  // Prefer a crisp fundamental dip (<0.12) while rejecting shallow harmonic/formant sub-dips
  // when a deeper longer-period minimum exists within [minLag, maxLag].
  let firstTau = -1;
  let firstVal = 1.0;
  let globTau = -1;
  let globVal = 1.0;
  for (let tau = minLag; tau <= maxLag; tau++) {
    const v = cmnd[tau];
    if (v < globVal) {
      globVal = v;
      globTau = tau;
    }
    if (firstTau < 0 && v < 0.12) {
      while (tau + 1 <= maxLag && cmnd[tau + 1] < cmnd[tau]) tau++;
      firstTau = tau;
      firstVal = cmnd[tau];
      if (firstVal < globVal) {
        globVal = firstVal;
        globTau = firstTau;
      }
    }
  }
  let bestTau = firstTau;
  let bestVal = firstVal;
  if (bestTau < 0 || (globTau > bestTau && globVal < bestVal * 0.62)) {
    bestTau = globTau;
    bestVal = globVal;
  }
  if (bestTau <= minLag || bestTau >= maxLag) {
    const hz = bestTau > 0 ? fs / bestTau : 0;
    return { hz, voicing: clamp(1 - bestVal, 0, 1) };
  }
  // Parabolic interpolation around bestTau
  const y0 = cmnd[bestTau - 1];
  const y1 = cmnd[bestTau];
  const y2 = cmnd[bestTau + 1];
  const denom = y0 - 2 * y1 + y2;
  const shift = Math.abs(denom) > 1e-9 ? clamp((0.5 * (y0 - y2)) / denom, -0.5, 0.5) : 0;
  const tauRefined = bestTau + shift;
  return {
    hz: fs / Math.max(1, tauRefined),
    voicing: clamp(1 - bestVal, 0, 1),
  };
}

/** Spectral-peak pitch tracker for high-frequency songbird syrinx calls (900..8800 Hz). */
function detectPitchSpectral(
  mag: Float32Array,
  fs: number,
  nFft: number,
  fMin: number,
  fMax: number,
): { hz: number; voicing: number; biphonic: number } {
  const binHz = fs / nFft;
  const bLo = Math.max(1, Math.floor(fMin / binHz));
  const bHi = Math.min((nFft >> 1) - 2, Math.ceil(fMax / binHz));
  let peakBin = bLo;
  let peakMag = 0;
  const bandMags: number[] = [];
  for (let b = bLo; b <= bHi; b++) {
    const m = mag[b];
    bandMags.push(m);
    if (m > peakMag) {
      peakMag = m;
      peakBin = b;
    }
  }
  if (peakMag <= 1e-8 || bandMags.length === 0) return { hz: 0, voicing: 0, biphonic: 0 };

  // Check if half-frequency subharmonic is strong (avoid tracking 2nd harmonic on buzzy bird calls)
  const halfBin = Math.round(peakBin / 2);
  if (halfBin >= bLo && mag[halfBin] > peakMag * 0.42) {
    peakBin = halfBin;
    peakMag = mag[halfBin];
  }

  // Parabolic interpolation in log-magnitude domain
  const m0 = Math.log(mag[Math.max(1, peakBin - 1)] + 1e-9);
  const m1 = Math.log(peakMag + 1e-9);
  const m2 = Math.log(mag[Math.min((nFft >> 1) - 1, peakBin + 1)] + 1e-9);
  const denom = m0 - 2 * m1 + m2;
  const shift = Math.abs(denom) > 1e-9 ? clamp((0.5 * (m0 - m2)) / denom, -0.5, 0.5) : 0;
  const hz = (peakBin + shift) * binHz;

  // Sweep-invariant tonal SNR: peak magnitude vs median background magnitude in the syrinx band
  bandMags.sort((a, b) => a - b);
  const medMag = bandMags[bandMags.length >> 1] + 1e-9;
  const snrDb = 20 * Math.log10(peakMag / medMag);
  const voicing = clamp((snrDb - 8) / 22, 0, 1);

  // Detect secondary independent peak (for two-voice songbird biphony)
  let secondMag = 0;
  for (let b = bLo; b <= bHi; b++) {
    if (Math.abs(b - peakBin) < 3 || Math.abs(b - peakBin * 2) < 3) continue;
    if (mag[b] > secondMag) secondMag = mag[b];
  }
  const biphonic = clamp(secondMag / Math.max(1e-9, peakMag), 0, 1);
  return { hz, voicing, biphonic };
}

function median3(arr: Float32Array): Float32Array {
  const n = arr.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = arr[Math.max(0, i - 1)];
    const b = arr[i];
    const c = arr[Math.min(n - 1, i + 1)];
    out[i] = a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
  }
  return out;
}

function weightedMedian(values: number[], weights: number[], fallback: number): number {
  if (values.length === 0) return fallback;
  const pairs = values
    .map((v, i) => ({ v, w: Math.max(0, weights[i] ?? 0) }))
    .filter((p) => Number.isFinite(p.v) && p.w > 0)
    .sort((a, b) => a.v - b.v);
  if (pairs.length === 0) return fallback;
  const total = pairs.reduce((s, p) => s + p.w, 0);
  let acc = 0;
  for (const p of pairs) {
    acc += p.w;
    if (acc >= total * 0.5) return p.v;
  }
  return pairs[pairs.length - 1].v;
}

/** Detect 18..36 Hz purr amplitude modulation in frame RMS envelope (100 Hz frame rate). */
function detectPurrModulation(rms: Float32Array, frameHz: number): { strength: number; rateHz: number } {
  if (rms.length < 24) return { strength: 0, rateHz: 26 };
  let mean = 0;
  for (let i = 0; i < rms.length; i++) mean += rms[i];
  mean /= rms.length;
  let denom = 0;
  for (let i = 0; i < rms.length; i++) {
    const d = rms[i] - mean;
    denom += d * d;
  }
  if (denom < 1e-10) return { strength: 0, rateHz: 26 };
  const minLag = Math.max(2, Math.floor(frameHz / 36));
  const maxLag = Math.min(rms.length >> 1, Math.ceil(frameHz / 18));
  let bestCorr = 0;
  let bestLag = 4;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let s = 0;
    for (let i = 0; i < rms.length - lag; i++) {
      s += (rms[i] - mean) * (rms[i + lag] - mean);
    }
    const c = s / denom;
    if (c > bestCorr) {
      bestCorr = c;
      bestLag = lag;
    }
  }
  return { strength: clamp(bestCorr, 0, 1), rateHz: clamp(frameHz / bestLag, 18, 36) };
}

interface DenseFrame {
  t: number;
  gate: number;
  pitch: number;
  primary: number;
  secondary: number;
  extra: Record<string, number>;
}

/** Multi-channel Douglas-Peucker simplification keeping sharpest pitch/gate/articulation points. */
function simplifyFrames(frames: DenseFrame[], logF0Min: number, logF0Span: number, maxKeys = 20): DenseFrame[] {
  const n = frames.length;
  if (n <= 2) return frames.slice();

  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;

  // Always preserve sharp gate onset/offset transitions so multi-bark / multi-chirp gaps stay crisp
  for (let i = 1; i < n - 1; i++) {
    const prev = frames[i - 1].gate;
    const cur = frames[i].gate;
    const next = frames[i + 1].gate;
    if ((prev < 0.08 && cur >= 0.16) || (cur >= 0.16 && next < 0.08)) {
      keep[i] = 1;
    }
  }

  const dist = (i: number, a: number, b: number): number => {
    const fa = frames[a];
    const fb = frames[b];
    const fi = frames[i];
    const span = Math.max(1e-6, fb.t - fa.t);
    const u = (fi.t - fa.t) / span;
    const dGate = Math.abs(fi.gate - (fa.gate + (fb.gate - fa.gate) * u)) * 1.45;
    const la = Math.log(Math.max(20, fa.pitch));
    const lb = Math.log(Math.max(20, fb.pitch));
    const li = Math.log(Math.max(20, fi.pitch));
    const dPitch = (Math.abs(li - (la + (lb - la) * u)) / Math.max(0.25, logF0Span)) * (0.4 + 1.4 * fi.gate);
    const dPrim = Math.abs(fi.primary - (fa.primary + (fb.primary - fa.primary) * u)) * 0.75;
    const dSec = Math.abs(fi.secondary - (fa.secondary + (fb.secondary - fa.secondary) * u)) * 0.65;
    return Math.max(dGate, dPitch, dPrim, dSec);
  };

  let keptCount = 0;
  for (let i = 0; i < n; i++) keptCount += keep[i];

  // Iteratively insert the point with maximum deviation across all intervals up to maxKeys
  while (keptCount < maxKeys) {
    let bestIdx = -1;
    let bestErr = 0.065; // stop early once curve fits within ~6.5%
    let a = 0;
    for (let b = 1; b < n; b++) {
      if (!keep[b]) continue;
      for (let i = a + 1; i < b; i++) {
        const e = dist(i, a, b);
        if (e > bestErr) {
          bestErr = e;
          bestIdx = i;
        }
      }
      a = b;
    }
    if (bestIdx < 0) break;
    keep[bestIdx] = 1;
    keptCount++;
  }

  const out: DenseFrame[] = [];
  for (let i = 0; i < n; i++) {
    if (keep[i]) out.push(frames[i]);
  }
  // If onset detection created more than maxKeys + 6 points, subsample smoothly
  if (out.length > maxKeys + 6) {
    const step = (out.length - 1) / (maxKeys - 1);
    const trimmed: DenseFrame[] = [];
    for (let k = 0; k < maxKeys; k++) {
      trimmed.push(out[Math.round(k * step)]);
    }
    return trimmed;
  }
  void logF0Min;
  return out;
}

/**
 * Analyze a real animal recording (`samples` @ `sampleRate`) for the chosen species (`wolf`, `cat`,
 * or `songbird`), returning BOTH a static `CreatureBodyProfile` and an editable `CallKey[]` plan.
 */
export function extractAnimalClone(
  rawSamples: Float32Array,
  sampleRate: number,
  speciesId: CloneSpeciesId,
): ExtractedAnimalClone {
  const ref = SPECIES_REFS[speciesId];
  const fs = 24000;
  const xFull = resampleTo24k(rawSamples, sampleRate);

  // DC remove + peak normalize
  let mean = 0;
  for (let i = 0; i < xFull.length; i++) mean += xFull[i];
  mean /= Math.max(1, xFull.length);
  let peak = 0;
  for (let i = 0; i < xFull.length; i++) {
    const v = xFull[i] - mean;
    xFull[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  if (peak > 1e-6) {
    const inv = 0.92 / peak;
    for (let i = 0; i < xFull.length; i++) xFull[i] *= inv;
  }

  // Coarse 10 ms RMS for active region trimming (VAD), capped at 4.0 s
  const hop = 240; // 10 ms @ 24 kHz
  // Songbird rapid FM chirps (45 ms) need a sharper 512-pt (21 ms) window; mammals use 1024-pt (43 ms)
  const nFft = speciesId === "songbird" ? 512 : 1024;
  const nRawFrames = Math.max(1, Math.floor((xFull.length - hop) / hop));
  const rawRms = new Float32Array(nRawFrames);
  let maxRms = 1e-6;
  for (let f = 0; f < nRawFrames; f++) {
    const s0 = f * hop;
    let e = 0;
    for (let k = 0; k < hop && s0 + k < xFull.length; k++) {
      const v = xFull[s0 + k];
      e += v * v;
    }
    const r = Math.sqrt(e / hop);
    rawRms[f] = r;
    if (r > maxRms) maxRms = r;
  }

  const vadThresh = maxRms * 0.045;
  let firstActive = 0;
  let lastActive = nRawFrames - 1;
  while (firstActive < nRawFrames - 1 && rawRms[firstActive] < vadThresh) firstActive++;
  while (lastActive > firstActive && rawRms[lastActive] < vadThresh) lastActive--;
  const padFrames = 4; // 40 ms lead/tail
  const trimStart = Math.max(0, (firstActive - padFrames) * hop);
  const maxSamples = Math.floor(4.0 * fs);
  const trimEnd = Math.min(xFull.length, Math.max(trimStart + nFft, Math.min((lastActive + padFrames + 1) * hop, trimStart + maxSamples)));
  const x = xFull.subarray(trimStart, trimEnd);
  const duration = Math.max(0.12, x.length / fs);

  // Build Hann window + frame analysis
  const hann = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (nFft - 1)));
  const nFrames = Math.max(3, Math.floor(Math.max(1, x.length - nFft) / hop) + 1);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const mag = new Float32Array((nFft >> 1) + 1);

  const fRms = new Float32Array(nFrames);
  const fPitch = new Float32Array(nFrames);
  const fVoicing = new Float32Array(nFrames);
  const fCentroid = new Float32Array(nFrames);
  const fFlatness = new Float32Array(nFrames);
  const fHiRatio = new Float32Array(nFrames);
  const fBiphonic = new Float32Array(nFrames);

  const ltasPower = new Float64Array(6);
  let ltasWeightSum = 0;
  const binHz = fs / nFft;
  const bandEdges = [
    [60, 220],
    [220, 580],
    [580, 1450],
    [1450, 3300],
    [3300, 6400],
    [6400, 11200],
  ];

  let frameMaxRms = 1e-6;
  for (let fi = 0; fi < nFrames; fi++) {
    const s0 = fi * hop;
    let e = 0;
    for (let k = 0; k < nFft; k++) {
      const sample = s0 + k < x.length ? x[s0 + k] : 0;
      e += sample * sample;
      re[k] = sample * hann[k];
      im[k] = 0;
    }
    const rms = Math.sqrt(e / nFft);
    fRms[fi] = rms;
    if (rms > frameMaxRms) frameMaxRms = rms;

    fftRadix2(re, im);
    let sumMag = 0;
    let sumFreqMag = 0;
    let sumLog = 0;
    let hiMag = 0;
    const half = nFft >> 1;
    for (let b = 1; b <= half; b++) {
      const m = Math.hypot(re[b], im[b]);
      mag[b] = m;
      sumMag += m;
      const hz = b * binHz;
      sumFreqMag += hz * m;
      sumLog += Math.log(m + 1e-9);
      if (hz >= 2500) hiMag += m;
    }
    fCentroid[fi] = sumMag > 1e-8 ? sumFreqMag / sumMag : ref.nominalCentroid;
    const geomMean = Math.exp(sumLog / half);
    const arithMean = sumMag / half;
    fFlatness[fi] = arithMean > 1e-9 ? clamp(geomMean / arithMean, 0, 1) : 0;
    fHiRatio[fi] = sumMag > 1e-8 ? clamp(hiMag / sumMag, 0, 1) : 0;

    if (speciesId === "songbird") {
      const sp = detectPitchSpectral(mag, fs, nFft, ref.f0Min, ref.f0Max);
      fPitch[fi] = sp.hz;
      fVoicing[fi] = sp.voicing;
      fBiphonic[fi] = sp.biphonic;
    } else {
      const yp = detectPitchYin(x, s0, Math.min(nFft, x.length - s0), fs, ref.f0Min, ref.f0Max);
      fPitch[fi] = yp.hz;
      fVoicing[fi] = yp.voicing;
    }

    // Accumulate energy-weighted 6-band LTAS
    const w = rms * rms;
    if (w > 1e-8) {
      ltasWeightSum += w;
      for (let bi = 0; bi < 6; bi++) {
        const bLo = Math.max(1, Math.floor(bandEdges[bi][0] / binHz));
        const bHi = Math.min(half, Math.ceil(bandEdges[bi][1] / binHz));
        let bp = 0;
        for (let b = bLo; b <= bHi; b++) bp += mag[b] * mag[b];
        ltasPower[bi] += w * (bp / Math.max(1, bHi - bLo + 1));
      }
    }
  }

  // Smooth pitch contour (3-frame median) + harmonic de-glitching around medianF0
  const pitchMed = median3(fPitch);
  const fGate = new Float32Array(nFrames);
  const activeF0s: number[] = [];
  const activeWeights: number[] = [];
  const activeCentroids: number[] = [];
  let voicedFrames = 0;
  let activeFrames = 0;
  let roughnessSum = 0;
  let hiHissFrames = 0;

  for (let fi = 0; fi < nFrames; fi++) {
    const gRaw = clamp((fRms[fi] / frameMaxRms - 0.04) / 0.92, 0, 1);
    fGate[fi] = Math.pow(gRaw, 0.72);
    if (fGate[fi] > 0.14) {
      activeFrames++;
      activeCentroids.push(fCentroid[fi]);
      const aper = clamp(1 - fVoicing[fi] + 0.5 * fFlatness[fi], 0, 1);
      roughnessSum += aper;
      if (fVoicing[fi] > 0.30 && pitchMed[fi] >= ref.f0Min && pitchMed[fi] <= ref.f0Max) {
        voicedFrames++;
        activeF0s.push(pitchMed[fi]);
        activeWeights.push(fGate[fi] * fVoicing[fi]);
      }
      if (fHiRatio[fi] > 0.42 && fVoicing[fi] < 0.35) hiHissFrames++;
    }
  }

  const medianF0 = clamp(weightedMedian(activeF0s, activeWeights, ref.nominalPitch), ref.f0Min, ref.f0Max);
  const medianCentroid = weightedMedian(
    activeCentroids,
    activeCentroids.map(() => 1),
    ref.nominalCentroid,
  );
  const voicedRatio = activeFrames > 0 ? voicedFrames / activeFrames : 0;
  const meanRough = activeFrames > 0 ? roughnessSum / activeFrames : ref.nominalRough;
  const purrDet = speciesId === "cat" ? detectPurrModulation(fRms, fs / hop) : { strength: 0, rateHz: 26 };
  const isCatHiss = speciesId === "cat" && activeFrames > 0 && hiHissFrames / activeFrames > 0.55 && voicedRatio < 0.35;
  const isCatPurr = speciesId === "cat" && purrDet.strength > 0.38 && medianCentroid < 1050 && voicedRatio < 0.45;

  // Fold occasional 2x/3x harmonic lock-ons back toward medianF0 on mammals
  if (speciesId !== "songbird") {
    for (let fi = 0; fi < nFrames; fi++) {
      let p = pitchMed[fi];
      if (p > medianF0 * 1.75) {
        const halfP = p * 0.5;
        const thirdP = p / 3;
        if (Math.abs(Math.log2(halfP / medianF0)) < 0.48 && halfP >= ref.f0Min) p = halfP;
        else if (Math.abs(Math.log2(thirdP / medianF0)) < 0.48 && thirdP >= ref.f0Min) p = thirdP;
        pitchMed[fi] = p;
      }
    }
  }

  // Fill unvoiced/silent frame pitches smoothly from neighbors or medianF0
  const cleanPitch = new Float32Array(nFrames);
  let lastGood = medianF0;
  for (let fi = 0; fi < nFrames; fi++) {
    if (fGate[fi] > 0.12 && fVoicing[fi] > 0.28 && pitchMed[fi] >= ref.f0Min && pitchMed[fi] <= ref.f0Max) {
      lastGood = pitchMed[fi];
    }
    cleanPitch[fi] = lastGood;
  }
  // Backward fill leading frames before first voiced frame
  let nextGood = medianF0;
  for (let fi = nFrames - 1; fi >= 0; fi--) {
    if (fGate[fi] > 0.12 && fVoicing[fi] > 0.28 && pitchMed[fi] >= ref.f0Min && pitchMed[fi] <= ref.f0Max) {
      nextGood = pitchMed[fi];
    } else if (fi < nFrames / 3) {
      cleanPitch[fi] = nextGood;
    }
  }

  // ── 1. Estimate Static CreatureBodyProfile ──────────────────────────────────────────────
  const tractScale = roundN(clamp(Math.pow(ref.nominalCentroid / Math.max(200, medianCentroid), 0.62), 0.52, 1.45), 3);
  const pitchScale = roundN(clamp(medianF0 / ref.nominalPitch, 0.50, 1.90), 3);

  const ltasDb = [0, 0, 0, 0, 0, 0];
  if (ltasWeightSum > 0) {
    let avgDb = 0;
    for (let bi = 0; bi < 6; bi++) {
      ltasDb[bi] = 10 * Math.log10(ltasPower[bi] / ltasWeightSum + 1e-12);
      avgDb += ltasDb[bi];
    }
    avgDb /= 6;
    for (let bi = 0; bi < 6; bi++) ltasDb[bi] -= avgDb;
  }
  // Orthogonal decomposition: extract smooth 1.8 kHz high-shelf tilt first, then bounded 6-band residual EQ
  const rawDiff = ltasDb.map((v, bi) => v - ref.nominalLtas[bi]);
  const hiMean = (rawDiff[3] + rawDiff[4] + rawDiff[5]) / 3;
  const loMean = (rawDiff[0] + rawDiff[1] + rawDiff[2]) / 3;
  const brightnessDb = roundN(clamp((hiMean - loMean) * 0.22, -4.5, 4.5), 2);
  // Approximate zero-mean shelf response across the 6 bands (120, 350, 900, 2200, 4800, 8500 Hz)
  const shelfShape = [-0.45, -0.40, -0.20, 0.15, 0.42, 0.48];
  const eqGainsDb: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (let bi = 0; bi < 6; bi++) {
    const residual = rawDiff[bi] - brightnessDb * shelfShape[bi];
    eqGainsDb[bi] = roundN(clamp(residual * 0.36, -4.0, 4.0), 2);
  }
  const roughnessBias = roundN(
    speciesId === "cat" ? 0 : clamp((meanRough - ref.nominalRough) * 0.55, -0.25, 0.30),
    3,
  );

  const body: CreatureBodyProfile = {
    tractScale,
    pitchScale,
    brightnessDb,
    roughnessBias,
    eqGainsDb,
  };

  // ── 2. Build Dense Time-Varying Parameter Frames → Simplify to Editable CallKey[] ───────
  const dense: DenseFrame[] = [];
  for (let fi = 0; fi < nFrames; fi++) {
    const t = (fi * hop) / fs;
    const g = fGate[fi];
    const p = clamp(cleanPitch[fi], ref.f0Min, ref.f0Max);
    const cent = fCentroid[fi];
    const flat = fFlatness[fi];
    const voic = fVoicing[fi];

    if (speciesId === "wolf") {
      const mouth = clamp(0.18 + 0.55 * g + 0.30 * clamp((cent - 600) / 2200, 0, 1), 0.08, 0.98);
      const rough = clamp(0.05 + 0.78 * clamp(1 - voic + 0.35 * flat, 0, 1), 0.04, 0.92);
      const tongue = clamp(0.15 + 0.72 * clamp((cent - 700) / 1800, 0, 1), 0.08, 0.92);
      const nasal = clamp(0.08 + 0.42 * (1 - rough) * clamp((p - 420) / 550, 0, 1), 0.04, 0.65);
      const pressure = ref.pressureLo + (ref.pressureHi - ref.pressureLo) * g;
      dense.push({
        t,
        gate: g,
        pitch: p,
        primary: mouth,
        secondary: rough,
        extra: { mouth, rough, tongue, nasal, pressure },
      });
    } else if (speciesId === "cat") {
      const hissFrame = isCatHiss || (fHiRatio[fi] > 0.46 && voic < 0.30 && g > 0.15) ? clamp(0.65 + 0.35 * fHiRatio[fi], 0, 1) : 0;
      const purrFrame = isCatPurr ? 0.95 : purrDet.strength > 0.45 && cent < 1350 && g > 0.15 ? 0.48 : 0;
      const vowel = clamp(0.92 - (cent - 900) / 2600, 0.22, 0.92);
      const mouth = hissFrame > 0.4 ? 0.90 : purrFrame > 0.7 ? 0.04 : clamp(0.05 + 0.62 * g + 0.12 * (1 - vowel), 0.04, 0.76);
      const nasal = hissFrame > 0.4 ? 0.02 : purrFrame > 0.7 ? 0.85 : clamp(0.10 + 0.65 * (1 - mouth), 0.08, 0.90);
      const pressure = ref.pressureLo + (ref.pressureHi - ref.pressureLo) * g;
      dense.push({
        t,
        gate: g,
        pitch: p,
        primary: mouth,
        secondary: vowel,
        extra: {
          mouth,
          vowel,
          nasal,
          hiss: hissFrame,
          purr: purrFrame,
          purrRate: purrFrame > 0.05 ? purrDet.rateHz : 26.0,
          pressure,
        },
      });
    } else {
      // songbird
      const drive = clamp(0.16 + 0.76 * clamp(1 - voic + 0.75 * flat, 0, 1), 0.12, 0.96);
      const purity = clamp(1 - drive * 0.85, 0.08, 0.96);
      const gape = clamp(0.24 + 0.52 * g + 0.24 * clamp((p - 1200) / 4800, 0, 1), 0.12, 0.96);
      const voices = fBiphonic[fi] > 0.36 ? 0.5 : 0.12;
      const pressure = ref.pressureLo + (ref.pressureHi - ref.pressureLo) * g;
      dense.push({
        t,
        gate: g,
        pitch: p,
        primary: gape,
        secondary: drive,
        extra: {
          gape,
          drive,
          purity,
          voices,
          tension: clamp(0.30 + 0.35 * purity, 0.12, 0.82),
          pressure,
        },
      });
    }
  }

  const simplified = simplifyFrames(
    dense,
    Math.log(ref.f0Min),
    Math.log(ref.f0Max / ref.f0Min),
    speciesId === "songbird" ? 24 : 18,
  );

  const keys: CallKey[] = simplified.map((f, idx) => {
    const gVal = roundN(idx === 0 || idx === simplified.length - 1 ? 0 : f.gate, 3);
    const v: Record<string, number> = {
      gate: gVal,
      pitch: roundN(f.pitch, 1),
    };
    for (const [k, val] of Object.entries(f.extra)) {
      v[k] = roundN(val, 3);
    }
    // Use linear ramp across silence boundaries so swells/decays stay faithful instead of lagging concavely
    const prevGate = idx > 0 ? (idx - 1 === 0 ? 0 : simplified[idx - 1].gate) : 0;
    const curve = idx === 0 ? undefined : prevGate < 0.08 || gVal < 0.08 ? ("lin" as const) : ("exp" as const);
    return {
      t: roundN(f.t, 3),
      v,
      ...(curve ? { curve } : {}),
    };
  });

  // Ensure clean start at t=0 and clean gate=0 release tail
  if (keys.length > 0) {
    keys[0].t = 0;
    keys[0].v.gate = 0;
    const last = keys[keys.length - 1];
    if (last.v.gate > 0.02) {
      keys.push({
        t: roundN(last.t + 0.05, 3),
        v: { ...last.v, gate: 0 },
        curve: "exp",
      });
    }
  }

  // Compact 96-bar waveform amplitude preview for the visual timeline backdrop (zero raw audio!)
  const peakBars = 96;
  const wavePeaks: number[] = new Array(peakBars);
  for (let i = 0; i < peakBars; i++) {
    const a = Math.floor((i * x.length) / peakBars);
    const b = Math.max(a + 1, Math.floor(((i + 1) * x.length) / peakBars));
    let m = 0;
    for (let k = a; k < b && k < x.length; k++) {
      const av = Math.abs(x[k]);
      if (av > m) m = av;
    }
    wavePeaks[i] = roundN(m, 3);
  }

  const detectedRegime = isCatHiss
    ? "hiss"
    : isCatPurr
      ? "purr"
      : speciesId === "wolf"
        ? meanRough > 0.45
          ? "bark/growl"
          : "howl/whine"
        : speciesId === "songbird"
          ? meanRough > 0.48
            ? "buzz"
            : "chirp/flute"
          : "meow";

  return {
    speciesId,
    body,
    call: {
      pitchRef: roundN(medianF0, 1),
      duration: roundN(keys.length > 0 ? keys[keys.length - 1].t : duration, 3),
      keys,
      wavePeaks,
    },
    diagnostics: {
      voicedRatio: roundN(voicedRatio, 2),
      medianF0Hz: roundN(medianF0, 1),
      centroidHz: roundN(medianCentroid, 0),
      trimmedDurationSec: roundN(duration, 2),
      detectedRegime,
    },
  };
}
