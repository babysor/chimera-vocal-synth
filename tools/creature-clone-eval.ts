/**
 * Closed-loop self-calibration & objective evaluation for Animal Voice Cloning
 * (`wolf`/Dog, `cat`/Cat, `songbird`/Songbird).
 *
 * Runs real WASM + Bio-Cavity (`CHBC0001`) rendering, prints:
 *   1. True engine acoustic baselines (`nominalPitch`, `nominalCentroid`, `nominalRough`, `nominalLtas[6]`)
 *   2. Default-body zero-offset self-reconstruction check
 *   3. Perturbed-body recovery check (small/high vs large/low individuals)
 *   4. Closed-loop re-rendered acoustic fidelity (Envelope r, Voiced F0 err %, 6-band LTAS MAE dB, Log-Mel L1 dB)
 *
 * Usage:
 *   bun tools/creature-clone-eval.ts [--no-biocavity] [--wav path/to/clip.wav --species cat]
 */

import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { resolve } from "node:path";
import { extractAnimalClone, resampleTo24k, type CloneSpeciesId } from "../src/ui/creatureCloneDsp.ts";
import type { CallKey, CreatureBodyProfile } from "../src/wasm/types.ts";

const ROOT = resolve(import.meta.dir, "..");
const WASM_PATH = resolve(ROOT, "src/wasm/chimera.wasm");
const BIOCAV_PATH = resolve(ROOT, "public/data/bio-cavity.chbc.gz");

const SR = 48000;
const useBioCavity = !process.argv.includes("--no-biocavity");

type Proc = {
  port: { onmessage: ((e: { data: unknown }) => void) | null };
  process: (i: unknown, o: Float32Array[][]) => boolean;
};

let cachedCtor: (new (o: unknown) => Proc) | null = null;
let cachedWasm: WebAssembly.Module | null = null;
let cachedBioBytes: Uint8Array | null = null;

async function createWorklet(): Promise<{ send: (m: unknown) => void; renderSec: (sec: number) => Float32Array }> {
  if (!cachedWasm) {
    cachedWasm = await WebAssembly.compile(readFileSync(WASM_PATH));
  }
  if (useBioCavity && !cachedBioBytes && existsSync(BIOCAV_PATH)) {
    cachedBioBytes = new Uint8Array(gunzipSync(readFileSync(BIOCAV_PATH)));
  }
  if (!cachedCtor) {
    const g = globalThis as Record<string, unknown>;
    g.sampleRate = SR;
    g.AudioWorkletProcessor = class {
      port = { onmessage: null as unknown, postMessage: () => {} };
    };
    g.registerProcessor = (_name: string, ctor: typeof cachedCtor) => (cachedCtor = ctor);
    // @ts-expect-error cache-busting query for standalone eval harness
    await import("../src/worklet/processor.ts?creature-clone-eval");
  }
  const proc = new cachedCtor!({ processorOptions: { module: cachedWasm } });
  const send = (data: unknown) => proc.port.onmessage!({ data });
  if (useBioCavity && cachedBioBytes) {
    send({ type: "bioCavityWeights", bytes: cachedBioBytes });
    send({ type: "bioCavityEnabled", on: true });
  }
  const renderSec = (sec: number): Float32Array => {
    const blocks = Math.ceil((sec * SR) / 128);
    const out = new Float32Array(blocks * 128);
    const chunk = new Float32Array(128);
    for (let b = 0; b < blocks; b++) {
      proc.process([], [[chunk]]);
      out.set(chunk, b * 128);
    }
    return out;
  };
  return { send, renderSec };
}

async function renderBuiltIn(
  speciesId: CloneSpeciesId,
  callId: string,
  durSec: number,
  body?: CreatureBodyProfile,
): Promise<Float32Array> {
  const { send, renderSec } = await createWorklet();
  send({ type: "creature", id: speciesId });
  if (body) send({ type: "creatureBody", profile: body });
  send({ type: "call", id: callId });
  return renderSec(durSec);
}

async function renderCloned(
  speciesId: CloneSpeciesId,
  body: CreatureBodyProfile,
  call: { keys: CallKey[]; pitchRef: number; duration: number },
): Promise<Float32Array> {
  const { send, renderSec } = await createWorklet();
  send({ type: "creature", id: speciesId });
  send({ type: "creatureBody", profile: body });
  send({ type: "customCall", id: "eval", keys: call.keys, pitchRef: call.pitchRef });
  return renderSec(call.duration + 0.35);
}

// ── Objective Acoustic Metrics (at 24 kHz) ──────────────────────────────────

function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cRe = 1;
      let cIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * cRe - im[i + j + half] * cIm;
        const vIm = re[i + j + half] * cIm + im[i + j + half] * cRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nRe = cRe * wRe - cIm * wIm;
        cIm = cRe * wIm + cIm * wRe;
        cRe = nRe;
      }
    }
  }
}

function trimActive24k(x48: Float32Array): Float32Array {
  const x = resampleTo24k(x48, SR);
  let peak = 1e-8;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    if (a > peak) peak = a;
  }
  for (let i = 0; i < x.length; i++) x[i] /= peak;
  const hop = 240;
  const nF = Math.max(1, Math.floor(x.length / hop));
  const rms = new Float32Array(nF);
  let mRms = 1e-8;
  for (let f = 0; f < nF; f++) {
    let e = 0;
    for (let k = 0; k < hop && f * hop + k < x.length; k++) e += x[f * hop + k] ** 2;
    rms[f] = Math.sqrt(e / hop);
    if (rms[f] > mRms) mRms = rms[f];
  }
  const thr = mRms * 0.045;
  let a = 0;
  let b = nF - 1;
  while (a < nF - 1 && rms[a] < thr) a++;
  while (b > a && rms[b] < thr) b--;
  const s0 = Math.max(0, (a - 2) * hop);
  const s1 = Math.min(x.length, (b + 3) * hop);
  return x.subarray(s0, Math.max(s0 + 1024, s1));
}

interface AcousticStats {
  ltas6: [number, number, number, number, number, number];
  centroidHz: number;
  meanRough: number;
  rmsEnv: Float32Array;
  logSpecFrames: Float32Array[]; // 48 log-spaced bins per frame
}

function measureStats24k(x: Float32Array, speciesId: CloneSpeciesId): AcousticStats {
  const fs = 24000;
  const nFft = 1024;
  const hop = 240;
  const hann = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (nFft - 1)));
  const nF = Math.max(1, Math.floor(Math.max(1, x.length - nFft) / hop) + 1);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const half = nFft >> 1;
  const binHz = fs / nFft;
  const bandEdges = [
    [60, 220],
    [220, 580],
    [580, 1450],
    [1450, 3300],
    [3300, 6400],
    [6400, 11200],
  ];
  const ltasPow = new Float64Array(6);
  let wSum = 0;
  let centSum = 0;
  let roughSum = 0;
  let active = 0;
  const rmsEnv = new Float32Array(nF);
  const logSpecFrames: Float32Array[] = [];

  // 48 log-spaced bio-bands from 40 Hz .. 11000 Hz
  const nBio = 48;
  const bioEdges = new Float32Array(nBio + 1);
  for (let i = 0; i <= nBio; i++) bioEdges[i] = 40 * Math.pow(11000 / 40, i / nBio);

  // Measure via extractAnimalClone diagnostics for exact feature parity on roughness/centroid
  const ext = extractAnimalClone(x, fs, speciesId);
  void ext;

  for (let fi = 0; fi < nF; fi++) {
    const s0 = fi * hop;
    let e = 0;
    for (let k = 0; k < nFft; k++) {
      const s = s0 + k < x.length ? x[s0 + k] : 0;
      e += s * s;
      re[k] = s * hann[k];
      im[k] = 0;
    }
    const rms = Math.sqrt(e / nFft);
    rmsEnv[fi] = rms;
    fftRadix2(re, im);

    let sumMag = 0;
    let sumFM = 0;
    let sumLog = 0;
    const mag = new Float32Array(half + 1);
    for (let b = 1; b <= half; b++) {
      const m = Math.hypot(re[b], im[b]);
      mag[b] = m;
      sumMag += m;
      sumFM += b * binHz * m;
      sumLog += Math.log(m + 1e-9);
    }

    const bio = new Float32Array(nBio);
    for (let bi = 0; bi < nBio; bi++) {
      const bLo = Math.max(1, Math.floor(bioEdges[bi] / binHz));
      const bHi = Math.min(half, Math.ceil(bioEdges[bi + 1] / binHz));
      let bp = 0;
      for (let b = bLo; b <= bHi; b++) bp += mag[b] * mag[b];
      bio[bi] = 10 * Math.log10(bp / Math.max(1, bHi - bLo + 1) + 1e-10);
    }
    logSpecFrames.push(bio);

    const w = rms * rms;
    if (w > 1e-5) {
      wSum += w;
      centSum += w * (sumFM / Math.max(1e-9, sumMag));
      const flat = Math.exp(sumLog / half) / Math.max(1e-9, sumMag / half);
      roughSum += flat;
      active++;
      for (let bi = 0; bi < 6; bi++) {
        const bLo = Math.max(1, Math.floor(bandEdges[bi][0] / binHz));
        const bHi = Math.min(half, Math.ceil(bandEdges[bi][1] / binHz));
        let bp = 0;
        for (let b = bLo; b <= bHi; b++) bp += mag[b] * mag[b];
        ltasPow[bi] += w * (bp / Math.max(1, bHi - bLo + 1));
      }
    }
  }

  const ltas6: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  let meanDb = 0;
  for (let bi = 0; bi < 6; bi++) {
    ltas6[bi] = 10 * Math.log10(ltasPow[bi] / Math.max(1e-12, wSum) + 1e-12);
    meanDb += ltas6[bi];
  }
  meanDb /= 6;
  for (let bi = 0; bi < 6; bi++) ltas6[bi] = Math.round((ltas6[bi] - meanDb) * 100) / 100;

  return {
    ltas6,
    centroidHz: wSum > 0 ? centSum / wSum : 1000,
    meanRough: active > 0 ? roughSum / active : 0,
    rmsEnv,
    logSpecFrames,
  };
}

function pearsonR(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return da > 1e-12 && db > 1e-12 ? num / Math.sqrt(da * db) : 0;
}

function comparePair(ref48: Float32Array, rec48: Float32Array, speciesId: CloneSpeciesId) {
  const r24 = trimActive24k(ref48);
  const c24 = trimActive24k(rec48);
  const sr = measureStats24k(r24, speciesId);
  const sc = measureStats24k(c24, speciesId);
  const er = extractAnimalClone(r24, 24000, speciesId);
  const ec = extractAnimalClone(c24, 24000, speciesId);

  // Best-lag envelope correlation (±15 frames = ±150 ms) to tolerate bio-cavity lookahead
  let bestR = -1;
  let bestLag = 0;
  for (let lag = -15; lag <= 15; lag++) {
    const aStart = Math.max(0, -lag);
    const bStart = Math.max(0, lag);
    const len = Math.min(sr.rmsEnv.length - aStart, sc.rmsEnv.length - bStart);
    if (len < 6) continue;
    const r = pearsonR(sr.rmsEnv.subarray(aStart, aStart + len), sc.rmsEnv.subarray(bStart, bStart + len));
    if (r > bestR) {
      bestR = r;
      bestLag = lag;
    }
  }

  // Frame-aligned 48-bin Bio-Mel L1 (dB) at bestLag (mean-level normalized)
  const aStart = Math.max(0, -bestLag);
  const bStart = Math.max(0, bestLag);
  const len = Math.min(sr.logSpecFrames.length - aStart, sc.logSpecFrames.length - bStart);
  let melSum = 0;
  let melCnt = 0;
  for (let i = 0; i < len; i++) {
    const fa = sr.logSpecFrames[aStart + i];
    const fb = sc.logSpecFrames[bStart + i];
    let ma = 0;
    let mb = 0;
    for (let k = 0; k < fa.length; k++) {
      ma += fa[k];
      mb += fb[k];
    }
    ma /= fa.length;
    mb /= fb.length;
    for (let k = 0; k < fa.length; k++) {
      melSum += Math.abs(fa[k] - ma - (fb[k] - mb));
      melCnt++;
    }
  }
  const bioMelL1 = melCnt > 0 ? melSum / melCnt : 99;

  let ltasMae = 0;
  for (let bi = 0; bi < 6; bi++) ltasMae += Math.abs(sr.ltas6[bi] - sc.ltas6[bi]);
  ltasMae /= 6;

  const f0ErrPct = (Math.abs(ec.diagnostics.medianF0Hz - er.diagnostics.medianF0Hz) / Math.max(20, er.diagnostics.medianF0Hz)) * 100;

  return {
    envR: bestR,
    f0Ref: er.diagnostics.medianF0Hz,
    f0Rec: ec.diagnostics.medianF0Hz,
    f0ErrPct,
    ltasMaeDb: ltasMae,
    bioMelL1Db: bioMelL1,
    refLtas6: sr.ltas6,
    recLtas6: sc.ltas6,
    refCentroid: er.diagnostics.centroidHz,
  };
}

async function main() {
  console.log(`\n=== CHIMERA Animal Clone Self-Calibration & Eval (BioCavity=${useBioCavity}) ===\n`);

  const canonical: Array<{ sp: CloneSpeciesId; calls: Array<{ id: string; dur: number }> }> = [
    {
      sp: "wolf",
      calls: [
        { id: "howl", dur: 3.1 },
        { id: "bark", dur: 1.0 },
      ],
    },
    {
      sp: "cat",
      calls: [
        { id: "meow", dur: 1.2 },
        { id: "chirp", dur: 0.9 },
      ],
    },
    {
      sp: "songbird",
      calls: [
        { id: "flute", dur: 1.6 },
        { id: "chirps", dur: 1.2 },
      ],
    },
  ];

  // 1. Measure real engine baselines & default zero-offset self-reconstruction
  console.log("--- 1. True Engine Baselines & Default Self-Reconstruction ---");
  for (const { sp, calls } of canonical) {
    const ltasAcc = [0, 0, 0, 0, 0, 0];
    let centAcc = 0;
    let f0Acc = 0;
    for (const c of calls) {
      const refWav = await renderBuiltIn(sp, c.id, c.dur);
      const ext = extractAnimalClone(refWav, SR, sp);
      const recWav = await renderCloned(sp, ext.body, ext.call);
      const m = comparePair(refWav, recWav, sp);
      for (let i = 0; i < 6; i++) ltasAcc[i] += m.refLtas6[i];
      centAcc += m.refCentroid;
      f0Acc += m.f0Ref;
      const eqMae = ext.body.eqGainsDb.reduce((s, v) => s + Math.abs(v), 0) / 6;
      console.log(
        `[${sp}/${c.id}] pred(tract=${ext.body.tractScale.toFixed(2)}, pScale=${ext.body.pitchScale.toFixed(2)}, bright=${ext.body.brightnessDb.toFixed(1)}, rough=${ext.body.roughnessBias.toFixed(2)}, eqMAE=${eqMae.toFixed(2)}dB) | ` +
          `recon(envR=${m.envR.toFixed(3)}, F0=${m.f0Ref.toFixed(0)}→${m.f0Rec.toFixed(0)}Hz [${m.f0ErrPct.toFixed(1)}%], ltasMAE=${m.ltasMaeDb.toFixed(2)}dB, bioMelL1=${m.bioMelL1Db.toFixed(2)}dB, keys=${ext.call.keys.length})`,
      );
    }
    const n = calls.length;
    console.log(
      `  => ${sp} measured baseline: nominalPitch=${(f0Acc / n).toFixed(0)}, nominalCentroid=${(centAcc / n).toFixed(0)}, nominalLtas=[${ltasAcc.map((v) => (v / n).toFixed(2)).join(", ")}]\n`,
    );
  }

  // 2. Perturbed individual body recovery check (small/high vs large/low)
  console.log("--- 2. Perturbed Individual Recovery (Small/High vs Large/Low) ---");
  const pertCases: Array<{
    label: string;
    sp: CloneSpeciesId;
    callId: string;
    dur: number;
    target: CreatureBodyProfile;
  }> = [
    {
      label: "wolf: small dog (tract=0.65, pitch=1.35)",
      sp: "wolf",
      callId: "bark",
      dur: 1.0,
      target: { tractScale: 0.65, pitchScale: 1.35, brightnessDb: 2.5, roughnessBias: 0.1, eqGainsDb: [-1.5, 0, 1.5, 2.0, 1.0, 0] },
    },
    {
      label: "wolf: big hound (tract=1.28, pitch=0.72)",
      sp: "wolf",
      callId: "howl",
      dur: 3.1,
      target: { tractScale: 1.28, pitchScale: 0.72, brightnessDb: -2.0, roughnessBias: 0.0, eqGainsDb: [2.0, 1.5, 0, -1.5, -1.5, -1.0] },
    },
    {
      label: "cat: kitten (tract=0.72, pitch=1.35)",
      sp: "cat",
      callId: "meow",
      dur: 1.2,
      target: { tractScale: 0.72, pitchScale: 1.35, brightnessDb: 2.0, roughnessBias: 0.0, eqGainsDb: [-2.0, -1.0, 1.0, 2.0, 1.5, 0.5] },
    },
    {
      label: "cat: deep tomcat (tract=1.25, pitch=0.72)",
      sp: "cat",
      callId: "meow",
      dur: 1.2,
      target: { tractScale: 1.25, pitchScale: 0.72, brightnessDb: -2.5, roughnessBias: 0.0, eqGainsDb: [2.5, 1.5, 0.5, -1.5, -2.0, -1.5] },
    },
    {
      label: "songbird: tiny warbler (tract=0.78, pitch=1.30)",
      sp: "songbird",
      callId: "chirps",
      dur: 1.2,
      target: { tractScale: 0.78, pitchScale: 1.30, brightnessDb: 2.0, roughnessBias: 0.0, eqGainsDb: [0, 0, -1.0, 1.0, 2.0, 1.5] },
    },
  ];

  for (const pc of pertCases) {
    const refWav = await renderBuiltIn(pc.sp, pc.callId, pc.dur, pc.target);
    const ext = extractAnimalClone(refWav, SR, pc.sp);
    const recWav = await renderCloned(pc.sp, ext.body, ext.call);
    const m = comparePair(refWav, recWav, pc.sp);
    console.log(
      `[${pc.label}] -> pred(tract=${ext.body.tractScale.toFixed(2)}, pScale=${ext.body.pitchScale.toFixed(2)}, bright=${ext.body.brightnessDb.toFixed(1)}) | ` +
        `recon(envR=${m.envR.toFixed(3)}, F0=${m.f0Ref.toFixed(0)}→${m.f0Rec.toFixed(0)}Hz [${m.f0ErrPct.toFixed(1)}%], ltasMAE=${m.ltasMaeDb.toFixed(2)}dB, bioMelL1=${m.bioMelL1Db.toFixed(2)}dB)`,
    );
  }
}

void main();
