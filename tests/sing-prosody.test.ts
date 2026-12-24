import { describe, expect, test } from "bun:test";
import { gunzipSync } from "node:zlib";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { initChimera } from "../src/wasm/chimera.ts";
import { lyricsToSyllables, planSong, loadSingProsodyBytes, clearSingProsody } from "../src/wasm/engine.ts";

describe("Pure-Rust/WASM CHSP0001 neural singing prosody", () => {
  test("loads public/data/prosody-sing.chsp.gz, shapes expressive F0/breath/vibrato, and keeps legacy expressive=false bit-identical", async () => {
    await initChimera();
    const raw = gunzipSync(readFileSync(resolve("public/data/prosody-sing.chsp.gz")));
    const syls = lyricsToSyllables("breathe in breathe out I am made of air");
    const midiSeq = [60, 62, 64, 67, 65, 64, 62, 60, 64];
    const beatsSeq = [1, 1, 1.5, 2, 1, 1, 1, 1.5, 2.5];
    const notes = midiSeq.map((midi, i) => ({ midi, beats: beatsSeq[i], syl: syls[i % syls.length] }));
    const body = { female: 1, child: 0 };

    clearSingProsody();
    const legacyBefore = planSong(notes, { body, bpm: 88, t0: 0.3, vibrato: 35, expressive: false });
    const ruleExpr = planSong(notes, { body, bpm: 88, t0: 0.3, vibrato: 35, expressive: true });

    loadSingProsodyBytes(new Uint8Array(raw));
    const legacyAfter = planSong(notes, { body, bpm: 88, t0: 0.3, vibrato: 35, expressive: false });
    const neuralExpr = planSong(notes, { body, bpm: 88, t0: 0.3, vibrato: 35, expressive: true });
    clearSingProsody();

    // Legacy planSong (expressive: false) stays 100% bit-identical with CHSP0001 loaded.
    expect(legacyAfter).toEqual(legacyBefore);

    // Neural plan emits micro-F0 ("sing f0" / "scoop"), "sing breath", and "vibrato" gestures.
    expect(neuralExpr.gestures.some((g) => g.label === "sing f0" || g.label === "scoop")).toBe(true);
    expect(neuralExpr.gestures.some((g) => g.label === "sing breath")).toBe(true);
    expect(neuralExpr.gestures.some((g) => g.label === "vibrato")).toBe(true);
    expect(neuralExpr.gestures).not.toEqual(ruleExpr.gestures);

    // Every gesture target stays finite and within safe singing bounds.
    for (const g of neuralExpr.gestures) {
      if (g.targets.f0 !== undefined) {
        expect(Number.isFinite(g.targets.f0)).toBe(true);
        expect(g.targets.f0).toBeGreaterThan(50);
        expect(g.targets.f0).toBeLessThan(2000);
      }
      if (g.targets.breath !== undefined) {
        expect(g.targets.breath).toBeGreaterThanOrEqual(0);
        expect(g.targets.breath).toBeLessThanOrEqual(1.3);
      }
    }
  });
});
