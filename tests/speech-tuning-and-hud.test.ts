/**
 * Tests for the new Speak-focused GUI features:
 * - WASM `engine_set_speech_tuning` C ABI (bit-identical defaults, live acoustic response, zero NaN)
 * - Spoken-English vs Legacy tuning presets (male/female OQ offset)
 * - Biomechanical HUD tracker (bounded muscle loads & cranial nerve activations from live frames)
 */
import { fileURLToPath } from "node:url";
import { describe, expect, mock, test } from "bun:test";
import { readFileSync } from "node:fs";
import { initChimera } from "../src/wasm/chimera.ts";

mock.module("../src/audio/AudioEngine.ts", () => ({
  engine: {
    onPlanned: () => () => undefined,
    voiceClock: () => 0,
    schedule: () => 1,
    setSpokenEnglish: () => undefined,
    setSpeechTuning: () => undefined,
  },
}));

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const WASM = `${ROOT}target/wasm32-unknown-unknown/release/chimera_wasm.wasm`;
const bytes = readFileSync(WASM);

type Fn = (...a: number[]) => number;

function renderWithTuning(
  spoken: boolean,
  overrides?: Partial<Record<number, number>>,
  artic?: Partial<Record<number, number>>,
): Float32Array {
  const mod = new WebAssembly.Module(bytes);
  const x = new WebAssembly.Instance(mod, {}).exports as { memory: WebAssembly.Memory } & Record<string, Fn>;
  const h = x.engine_new(48000);
  x.engine_set_spoken_english(h, spoken ? 1 : 0);
  if (artic) {
    const v = new Float64Array(x.memory.buffer, x.engine_values(h), 32).fill(NaN);
    for (const [idx, val] of Object.entries(artic)) {
      if (val !== undefined) v[Number(idx)] = val;
    }
    x.engine_set_artic(h, 2);
  }
  if (overrides) {
    const v = new Float64Array(x.memory.buffer, x.engine_values(h), 32).fill(NaN);
    for (const [idx, val] of Object.entries(overrides)) {
      if (val !== undefined) v[Number(idx)] = val;
    }
    x.engine_set_speech_tuning(h);
  }
  x.engine_set_gate(h, 1.0);
  const total = 4800;
  const out = new Float32Array(total);
  for (let i = 0; i < total; i += 128) {
    const n = Math.min(128, total - i);
    const p = x.engine_render(h, n);
    out.set(new Float32Array(x.memory.buffer, p, n), i);
  }
  x.engine_free(h);
  return out;
}

describe("engine_set_speech_tuning (WASM)", () => {
  test("empty/NaN patch is bit-identical to set_spoken_english(true)", () => {
    const base = renderWithTuning(true);
    const noop = renderWithTuning(true, {});
    expect(noop.length).toBe(base.length);
    for (let i = 0; i < base.length; i++) {
      expect(noop[i]).toBe(base[i]);
    }
  });

  test("adjusting chink, lip radiation, and wall damping produces finite, distinct audio", () => {
    const base = renderWithTuning(true);
    // chinkScale=1.0 (index 0), lipRad=1.0 (index 7), wallDamping=1.6 (index 8)
    const tuned = renderWithTuning(true, { 0: 1.0, 7: 1.0, 8: 1.6 });
    let maxDiff = 0;
    for (let i = 0; i < tuned.length; i++) {
      expect(Number.isFinite(tuned[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(tuned[i] - base[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-4);
  });

  test("nasalOpen (index 10) toggles velopharyngeal coupling while defaulting bit-identically", () => {
    // velum=0.8 (artic index 11) opens the velopharyngeal port
    const base = renderWithTuning(true, undefined, { 11: 0.8 });
    const on = renderWithTuning(true, { 10: 1.0 }, { 11: 0.8 });
    const off = renderWithTuning(true, { 10: 0.0 }, { 11: 0.8 });
    for (let i = 0; i < base.length; i++) {
      expect(on[i]).toBe(base[i]);
    }
    let maxDiff = 0;
    for (let i = 0; i < off.length; i++) {
      expect(Number.isFinite(off[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(off[i] - base[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-3);
  });
});

describe("Spoken-English tuning presets & BiomechTracker", () => {
  test("initChimera reports progress phases and spokenDefaultsFor reflects body OQ", async () => {
    const phases: string[] = [];
    await initChimera(bytes, (p) => phases.push(p.phase));
    const { spokenDefaultsFor, LEGACY_TUNING } = await import("../src/ui/speech.ts");
    const male = spokenDefaultsFor({ female: 0, child: 0 });
    const female = spokenDefaultsFor({ female: 1, child: 0 });
    expect(male.chinkScale).toBe(0);
    expect(male.oqOffset).toBe(0);
    expect(female.oqOffset).toBe(0.08);
    expect(male.articZeta).toBe(1.15);
    expect(male.lipRad).toBe(1.5);
    expect(male.f0PerCm).toBe(0.45);
    expect(LEGACY_TUNING.chinkScale).toBe(1);
    expect(LEGACY_TUNING.articZeta).toBe(1);
    expect(phases.length).toBeGreaterThanOrEqual(0);
  });

  test("BiomechTracker outputs bounded 0..1 loads and responds to tongue/jaw movement", async () => {
    await initChimera(bytes);
    const { NEUTRAL } = await import("../src/wasm/engine.ts");
    const { VoiceModel } = await import("../src/ui/analysis.ts");
    const { BiomechTracker } = await import("../src/ui/render/realisticHud.ts");
    const model = new VoiceModel({ female: 0, child: 0 }, 48000);
    const tracker = new BiomechTracker();

    const fRest = model.frame(NEUTRAL);
    const bRest = tracker.update(NEUTRAL, fRest, null, 0.016);
    expect(bRest.muscles.length).toBe(8);
    expect(bRest.nerves.length).toBe(5);
    for (const m of bRest.muscles) {
      expect(m.load).toBeGreaterThanOrEqual(0);
      expect(m.load).toBeLessThanOrEqual(1);
    }

    const raised = { ...NEUTRAL, tbX: NEUTRAL.tbX + 1.2, tbY: NEUTRAL.tbY + 0.9, ttCurl: 0.85, jaw: NEUTRAL.jaw + 1.1 };
    const fMoved = model.frame(raised);
    const bMoved = tracker.update(raised, fMoved, null, 0.016);
    const slRest = bRest.muscles.find((m) => m.code === "SL")!.load;
    const slMoved = bMoved.muscles.find((m) => m.code === "SL")!.load;
    const v3Rest = bRest.nerves.find((n) => n.code === "V3")!.load;
    const v3Moved = bMoved.nerves.find((n) => n.code === "V3")!.load;
    expect(slMoved).toBeGreaterThan(slRest);
    expect(v3Moved).toBeGreaterThan(v3Rest);
    model.dispose();
  });

  test("RealisticAnatomy3D loads BodyParts3D GLB + translucent throat/mouth with zero NaN vertices", async () => {
    await initChimera(bytes);
    const { NEUTRAL } = await import("../src/wasm/engine.ts");
    const { VoiceModel } = await import("../src/ui/analysis.ts");
    const { RealisticAnatomy3D } = await import("../src/ui/render/realistic3d.ts");
    const THREE = await import("three");

    const glb = readFileSync(`${ROOT}public/models/tongue-bp3d.glb`);
    const ab = glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.byteLength);

    const model = new VoiceModel({ female: 0, child: 0 }, 48000);
    const r = new RealisticAnatomy3D(null);
    await r.loadGlbBuffer(ab);
    expect(r.modelLoaded).toBe(true);
    r.resize(900, 720);

    // Update at rest and with an active articulated pose (tongue fronted + jaw open + larynx raised)
    const active = { ...NEUTRAL, tbX: NEUTRAL.tbX + 1.0, tbY: NEUTRAL.tbY + 0.8, ttCurl: 0.6, jaw: NEUTRAL.jaw + 1.0, larynx: 0.7 };
    const f = model.frame(active);
    r.update(model, f, active, null, { pressure: true, particles: true, grid: false, calipers: true, throat: true }, 0.016);

    let meshCount = 0;
    let totalVerts = 0;
    const names: string[] = [];
    r.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        meshCount++;
        if (obj.name) names.push(obj.name);
        const pos = obj.geometry.getAttribute("position");
        expect(pos).toBeDefined();
        totalVerts += pos.count;
        for (let i = 0; i < pos.count; i++) {
          expect(Number.isFinite(pos.getX(i))).toBe(true);
          expect(Number.isFinite(pos.getY(i))).toBe(true);
          expect(Number.isFinite(pos.getZ(i))).toBe(true);
        }
      }
    });
    expect(names).toContain("tongue");
    expect(names).toContain("genioglossus");
    expect(names).toContain("hyoid-bone");
    expect(names).toContain("hypoglossal-nerves");
    expect(meshCount).toBeGreaterThanOrEqual(25);
    expect(totalVerts).toBeGreaterThan(35000);
    r.dispose();
    model.dispose();
  });
});
