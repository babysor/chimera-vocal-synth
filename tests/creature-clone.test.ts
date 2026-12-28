/**
 * Animal Voice & Call Cloning tests:
 *  1. Pure-browser DSP extraction (`extractAnimalClone`) for Dog (`wolf`), Cat (`cat`), and Songbird (`songbird`).
 *  2. Full AudioWorklet + WASM round-trip for `creatureBody` (`CreatureBodyProfile`) and `customCall` (`CallKey[]`).
 */
import { describe, expect, test } from "bun:test";
import { extractAnimalClone } from "../src/ui/creatureCloneDsp.ts";
import { initEngine, wasmModule } from "./harness.ts";

function makeSweptTone(fs: number, durSec: number, f0Start: number, f0End: number, harmonics = 3): Float32Array {
  const n = Math.floor(fs * durSec);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const u = i / Math.max(1, n - 1);
    const env = Math.sin(Math.PI * u);
    const f = f0Start * Math.pow(f0End / f0Start, u);
    phase += (2 * Math.PI * f) / fs;
    let s = 0;
    for (let h = 1; h <= harmonics; h++) {
      s += Math.sin(phase * h) / (h * h);
    }
    out[i] = env * s * 0.7;
  }
  return out;
}

describe("animal clone DSP extractor (wolf/dog, cat, songbird)", () => {
  test("extracts dog/canine body profile and editable call keys", () => {
    const pcm = makeSweptTone(24000, 0.75, 240, 420, 4);
    const res = extractAnimalClone(pcm, 24000, "wolf");
    expect(res.speciesId).toBe("wolf");
    expect(res.diagnostics.medianF0Hz).toBeGreaterThan(200);
    expect(res.diagnostics.medianF0Hz).toBeLessThan(480);
    expect(res.body.tractScale).toBeGreaterThanOrEqual(0.5);
    expect(res.body.tractScale).toBeLessThanOrEqual(1.5);
    expect(res.body.eqGainsDb.length).toBe(6);
    for (const g of res.body.eqGainsDb) {
      expect(Math.abs(g)).toBeLessThanOrEqual(4.01);
    }
    expect(res.call.keys.length).toBeGreaterThanOrEqual(3);
    expect(res.call.keys[0].t).toBe(0);
    expect(res.call.keys[0].v.gate).toBe(0);
    expect(res.call.keys.at(-1)!.v.gate).toBe(0);
    expect(res.call.wavePeaks.length).toBe(96);
  });

  test("extracts cat meow contour & pitch accurately", () => {
    const pcm = makeSweptTone(48000, 0.9, 520, 780, 3);
    const res = extractAnimalClone(pcm, 48000, "cat");
    expect(res.speciesId).toBe("cat");
    expect(res.diagnostics.medianF0Hz).toBeGreaterThan(480);
    expect(res.diagnostics.medianF0Hz).toBeLessThan(820);
    expect(res.call.keys.length).toBeGreaterThanOrEqual(3);
    expect(res.call.keys.some((k) => (k.v.gate ?? 0) > 0.5)).toBe(true);
  });

  test("extracts songbird high-frequency chirp contour via spectral tracker", () => {
    const pcm = makeSweptTone(48000, 0.45, 4200, 2600, 1);
    const res = extractAnimalClone(pcm, 48000, "songbird");
    expect(res.speciesId).toBe("songbird");
    expect(res.diagnostics.medianF0Hz).toBeGreaterThan(2400);
    expect(res.diagnostics.medianF0Hz).toBeLessThan(4400);
    expect(res.call.keys.length).toBeGreaterThanOrEqual(3);
    expect(res.call.keys.some((k) => (k.v.gape ?? 0) > 0.2)).toBe(true);
  });
});

await initEngine();

describe("animal clone worklet + WASM round-trip", () => {
  test("creatureBody and customCall render cleanly for wolf, cat, and songbird", async () => {
    type Proc = { port: { onmessage: ((e: { data: unknown }) => void) | null }; process: (i: unknown, o: Float32Array[][]) => boolean };
    let Ctor: (new (o: unknown) => Proc) | null = null;
    const posted: { type: string; t?: unknown; message?: string }[] = [];
    const g = globalThis as Record<string, unknown>;
    g.sampleRate = 48000;
    g.AudioWorkletProcessor = class {
      port = { onmessage: null as unknown, postMessage: (m: { type: string }) => posted.push(m) };
    };
    g.registerProcessor = (_name: string, ctor: typeof Ctor) => (Ctor = ctor);
    // @ts-expect-error cache-busting query so this test gets its own processor registration
    await import("../src/worklet/processor.ts?creature-clone");
    const p = new Ctor!({ processorOptions: { module: wasmModule } });
    const send = (data: unknown) => p.port.onmessage!({ data });

    const cases: Array<{ id: "wolf" | "cat" | "songbird"; f0A: number; f0B: number }> = [
      { id: "wolf", f0A: 260, f0B: 410 },
      { id: "cat", f0A: 560, f0B: 820 },
      { id: "songbird", f0A: 3600, f0B: 2400 },
    ];

    for (const c of cases) {
      const extracted = extractAnimalClone(makeSweptTone(24000, 0.5, c.f0A, c.f0B, 2), 24000, c.id);
      send({ type: "creature", id: c.id });
      send({ type: "creatureBody", profile: extracted.body });
      send({
        type: "customCall",
        id: `clone:test:${c.id}`,
        keys: extracted.call.keys,
        pitchRef: extracted.call.pitchRef,
        pitch: extracted.call.pitchRef * 1.12,
      });

      posted.length = 0;
      let maxAbs = 0;
      for (let i = 0; i < 48; i++) {
        const buf = new Float32Array(128);
        p.process([], [[buf]]);
        for (let k = 0; k < buf.length; k++) {
          expect(Number.isFinite(buf[k])).toBe(true);
          const a = Math.abs(buf[k]);
          if (a > maxAbs) maxAbs = a;
        }
      }
      expect(maxAbs).toBeGreaterThan(1e-4);
      const tele = posted
        .filter((m) => m.type === "ctelemetry")
        .map((m) => m.t as import("../src/wasm/types.ts").CreatureTelemetry);
      expect(tele.length).toBeGreaterThan(0);
      expect(tele.some((t) => t.call === `clone:test:${c.id}`)).toBe(true);
      expect(tele.some((t) => t.outRms > 0)).toBe(true);
      // Reset back to default body
      send({ type: "creatureBody", profile: null });
      send({ type: "stopCall" });
    }
    expect(posted.filter((m) => m.type === "error")).toEqual([]);
  });

  test("closed-loop self-reconstruction holds calibrated zero-offset & pitch fidelity", async () => {
    const { existsSync, readFileSync } = await import("node:fs");
    const { gunzipSync } = await import("node:zlib");
    const { resolve } = await import("node:path");
    const bioPath = resolve(import.meta.dir, "../public/data/bio-cavity.chbc.gz");
    const bioBytes = existsSync(bioPath) ? new Uint8Array(gunzipSync(readFileSync(bioPath))) : null;

    type Proc = { port: { onmessage: ((e: { data: unknown }) => void) | null }; process: (i: unknown, o: Float32Array[][]) => boolean };
    let Ctor: (new (o: unknown) => Proc) | null = null;
    const g = globalThis as Record<string, unknown>;
    g.sampleRate = 48000;
    g.AudioWorkletProcessor = class {
      port = { onmessage: null as unknown, postMessage: () => {} };
    };
    g.registerProcessor = (_name: string, ctor: typeof Ctor) => (Ctor = ctor);
    // @ts-expect-error cache-busting query for self-reconstruction test
    await import("../src/worklet/processor.ts?creature-clone-self");

    const render = (speciesId: "wolf" | "cat" | "songbird", msg: unknown, sec: number, body?: unknown): Float32Array => {
      const proc = new Ctor!({ processorOptions: { module: wasmModule } });
      const send = (d: unknown) => proc.port.onmessage!({ data: d });
      if (bioBytes) {
        send({ type: "bioCavityWeights", bytes: bioBytes });
        send({ type: "bioCavityEnabled", on: true });
      }
      send({ type: "creature", id: speciesId });
      if (body) send({ type: "creatureBody", profile: body });
      send(msg);
      const blocks = Math.ceil((sec * 48000) / 128);
      const out = new Float32Array(blocks * 128);
      const ch = new Float32Array(128);
      for (let b = 0; b < blocks; b++) {
        proc.process([], [[ch]]);
        out.set(ch, b * 128);
      }
      return out;
    };

    const checks: Array<{ sp: "wolf" | "cat" | "songbird"; call: string; sec: number; maxF0ErrPct: number }> = [
      { sp: "wolf", call: "howl", sec: 3.0, maxF0ErrPct: 10 },
      { sp: "cat", call: "meow", sec: 1.2, maxF0ErrPct: 10 },
      { sp: "songbird", call: "flute", sec: 1.6, maxF0ErrPct: 10 },
    ];

    for (const c of checks) {
      const refWav = render(c.sp, { type: "call", id: c.call }, c.sec);
      const ext = extractAnimalClone(refWav, 48000, c.sp);
      // Calibrated zero-offset bounds on default species voice
      expect(ext.body.tractScale).toBeGreaterThanOrEqual(0.75);
      expect(ext.body.tractScale).toBeLessThanOrEqual(1.25);
      const eqMae = ext.body.eqGainsDb.reduce((s, v) => s + Math.abs(v), 0) / 6;
      if (bioBytes) {
        expect(eqMae).toBeLessThanOrEqual(1.8);
      }
      // Re-render cloned body + call and verify median F0 tracks reference closely
      const recWav = render(
        c.sp,
        { type: "customCall", id: `self:${c.sp}`, keys: ext.call.keys, pitchRef: ext.call.pitchRef },
        ext.call.duration + 0.35,
        ext.body,
      );
      const extRec = extractAnimalClone(recWav, 48000, c.sp);
      const f0ErrPct = (Math.abs(extRec.diagnostics.medianF0Hz - ext.diagnostics.medianF0Hz) / ext.diagnostics.medianF0Hz) * 100;
      expect(f0ErrPct).toBeLessThanOrEqual(c.maxF0ErrPct);
    }

    // Perturbed-body discrimination: deep tomcat vs kitten must recover opposite tractScale & pitchScale directions
    const kittenWav = render("cat", { type: "call", id: "meow" }, 1.2, {
      tractScale: 0.72,
      pitchScale: 1.35,
      brightnessDb: 2.0,
      roughnessBias: 0,
      eqGainsDb: [-2, -1, 1, 2, 1.5, 0.5],
    });
    const tomcatWav = render("cat", { type: "call", id: "meow" }, 1.2, {
      tractScale: 1.25,
      pitchScale: 0.72,
      brightnessDb: -2.5,
      roughnessBias: 0,
      eqGainsDb: [2.5, 1.5, 0.5, -1.5, -2, -1.5],
    });
    const extKitten = extractAnimalClone(kittenWav, 48000, "cat");
    const extTomcat = extractAnimalClone(tomcatWav, 48000, "cat");
    expect(extKitten.body.pitchScale).toBeGreaterThan(extTomcat.body.pitchScale + 0.4);
    expect(extKitten.body.tractScale).toBeLessThan(extTomcat.body.tractScale);
  });
});
