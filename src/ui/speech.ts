/**
 * Main-thread speech planning: text/IPA → phrases → gestural plan → worklet. In the plugin Rust plans
 * and plays, and this follows what it says (docs/plugin.md, "Speak").
 */
import { create } from "zustand";
import { inPlugin } from "../audio/pluginBridge.ts";
import type { BodyMix, Intonation, SpeechTuning, VoiceProfile } from "../wasm/types.ts";
import { EnglishG2P, MandarinLexicon, applyEmotion, finnishPhrases, hasHan, hasKana, jaSeg, japanesePhrases, mandarinPhrases, planEnglishWithG384, planJapaneseWithProsodyJa, planMandarinWithProsodyZh, planPhrases, rephraseEnglishRaw, tokenizeIpa, turkishPhrases, type Emotion, type Lang, type Phrase, type Plan, type Segment } from "../wasm/engine.ts";
import { engine } from "../audio/AudioEngine.ts";
import type { Gesture } from "../wasm/types.ts";
import { ipaPhraseTexts } from "./skipped.ts";
import { wordSpans, type WordSpan } from "./words.ts";
import { profilePlanExtras, speakViaChcvV7, voicePresetById } from "./voicePresets.ts";

/** English reading rate from the CLI (`READING_RATE`). The Speak slider starts here; a later move is kept. */
export const READING_RATE = 1.02;

export const g2p = new EnglishG2P();
/** the Mandarin front end's lexicon, loaded when lyrics first have Han characters */
export const zh = new MandarinLexicon();

/** Speak's language. `zh` is Han/toned pinyin, `ja` is kana; Sing keeps en/tr/fi for Latin script. */
export type SpeakLang = Lang | "zh" | "ja";

/** Spoken-English baseline tuning for a body (Wave 3.2b: Holmberg modal OQ −0.10 male / −0.08 female, 3D lip rad 1.35). */
export function spokenDefaultsFor(body: BodyMix): SpeechTuning {
  const male = body.female < 0.15 && body.child < 0.15;
  return {
    chinkScale: 0.0,
    oqOffset: male ? -0.10 : -0.08,
    f0PerCm: 0.525,
    effortSharp: 0.4,
    sheenScale: 1.0,
    phraseRough: 0.15,
    articZeta: 1.10,
    lipRad: 1.35,
    wallDamping: 1.0,
    turbScale: 1.0,
    nasalOpen: 1,
  };
}

/** Legacy constructor voice baseline for A/B comparison against the Spoken-English stack. */
export const LEGACY_TUNING: SpeechTuning = {
  chinkScale: 1.0,
  oqOffset: 0.0,
  f0PerCm: 0.0,
  effortSharp: 0.0,
  sheenScale: 0.0,
  phraseRough: 0.0,
  articZeta: 1.0,
  lipRad: 1.0,
  wallDamping: 1.0,
  turbScale: 1.0,
  nasalOpen: 1,
};

export const DEFAULT_PLANNER_TUNING = {
  accent: 0.26,
  overlap: 0.75,
  phraseTaper: 0.025,
};

interface SpeechState {
  text: string;
  /** the text is IPA */
  ipa: boolean;
  /** which front end reads the box. Han/kana are still detected automatically. */
  lang: SpeakLang;
  rate: number;
  /** Spoken-English profile (Exps 200–239+); false compares against legacy constructor voice */
  spokenProfile: boolean;
  /** Optional cloned physical speaker preset id ("default" = baseline stock voice) */
  voicePresetId: string;
  /** Path A CHCV-v8 (16L pitch-sync gated WaveNet refiner over CHIMERA native airway) via local GPU server */
  chcvV7: boolean;
  /** Pure-physical English spoken emotion overlay */
  emotion: Emotion;
  /** live engine tuning variables */
  tuning: SpeechTuning;
  /** whether the user manually customized oqOffset (otherwise tracks Male -0.10 / Female -0.08) */
  customOq: boolean;
  /** planner prosody variables: pitch excursion, gesture overlap, phrase-final taper (cm²) */
  accent: number;
  overlap: number;
  phraseTaper: number;
  /** in the plugin: the lines a note says, and the next one */
  lines: string[];
  cursor: number;
  edit: (e: { text?: string; ipa?: boolean; lang?: SpeakLang; rate?: number }) => void;
  setSpokenProfile: (on: boolean, body?: BodyMix) => void;
  setVoicePreset: (id: string) => void;
  setChcvV7: (on: boolean) => void;
  setEmotion: (e: Emotion) => void;
  setTuning: (v: Partial<SpeechTuning>) => void;
  setPlanner: (v: { accent?: number; overlap?: number; phraseTaper?: number }) => void;
  syncBodyOq: (body: BodyMix) => void;
  resetTuning: (body: BodyMix) => void;
  setCursor: (i: number) => void;
}

export const useSpeech = create<SpeechState>((set, get) => ({
  text: "Hello. Can you hear me?",
  ipa: false,
  lang: "en",
  rate: READING_RATE,
  spokenProfile: true,
  voicePresetId: "default",
  chcvV7: true,
  emotion: "neutral",
  tuning: spokenDefaultsFor({ female: 0, child: 0 }),
  customOq: false,
  accent: DEFAULT_PLANNER_TUNING.accent,
  overlap: DEFAULT_PLANNER_TUNING.overlap,
  phraseTaper: DEFAULT_PLANNER_TUNING.phraseTaper,
  lines: [],
  cursor: 0,
  edit: (e) => {
    set(e);
    if (inPlugin) engine.pluginSpeech(e);
  },
  setSpokenProfile: (on, body = { female: 0, child: 0 }) => {
    const next = on ? spokenDefaultsFor(body) : { ...LEGACY_TUNING };
    const pid = get().voicePresetId;
    const preset = pid !== "default" ? voicePresetById(pid) : undefined;
    set({
      spokenProfile: on,
      emotion: "neutral",
      tuning: next,
      customOq: false,
      accent: on ? DEFAULT_PLANNER_TUNING.accent : 0.14,
      overlap: on ? DEFAULT_PLANNER_TUNING.overlap : 1.0,
      phraseTaper: on ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0,
    });
    engine.clearVoiceProfile?.();
    engine.setSpokenEnglish(on);
    engine.setSpeechTuning?.(next);
    if (preset) engine.setVoiceProfile?.(preset.profile);
  },
  setVoicePreset: (id) => {
    set({ voicePresetId: id });
    if (id === "default") {
      engine.clearVoiceProfile?.();
    } else {
      const preset = voicePresetById(id);
      if (preset) engine.setVoiceProfile?.(preset.profile);
    }
  },
  setChcvV7: (chcvV7) => set({ chcvV7 }),
  setEmotion: (emotion) => set({ emotion }),
  setTuning: (v) => {
    const next = { ...get().tuning, ...v };
    set({ tuning: next, customOq: get().customOq || v.oqOffset !== undefined });
    engine.setSpeechTuning?.(v);
  },
  setPlanner: (v) => set(v),
  syncBodyOq: (body) => {
    if (!get().spokenProfile || get().customOq) return;
    const oqOffset = spokenDefaultsFor(body).oqOffset;
    if (get().tuning.oqOffset !== oqOffset) {
      set((s) => ({ tuning: { ...s.tuning, oqOffset } }));
    }
  },
  resetTuning: (body) => {
    const on = get().spokenProfile;
    const next = on ? spokenDefaultsFor(body) : { ...LEGACY_TUNING };
    const pid = get().voicePresetId;
    const preset = pid !== "default" ? voicePresetById(pid) : undefined;
    set({
      emotion: "neutral",
      tuning: next,
      customOq: false,
      accent: on ? DEFAULT_PLANNER_TUNING.accent : 0.14,
      overlap: on ? DEFAULT_PLANNER_TUNING.overlap : 1.0,
      phraseTaper: on ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0,
    });
    engine.clearVoiceProfile?.();
    engine.setSpokenEnglish(on);
    engine.setSpeechTuning?.(next);
    if (preset) engine.setVoiceProfile?.(preset.profile);
  },
  setCursor: (i) => {
    set({ cursor: i });
    engine.pluginSpeechCursor(i);
  },
}));

/** Warm CMUdict in idle time after Speak mounts so the first Speak click does not stall. */
export function preloadEnglishDict(): void {
  if (inPlugin || g2p.loaded) return;
  const run = () => {
    if (!g2p.loaded) void g2p.load().catch(() => {});
  };
  if (typeof requestIdleCallback === "function") requestIdleCallback(run, { timeout: 1500 });
  else setTimeout(run, 300);
}

export interface SpokenPlan {
  plan: Plan;
  /** worklet-clock offset of the plan's time 0 (set when the worklet confirms) */
  offset: number | null;
  id: number;
  transcription: string;
  /** detected phrase intonations (statement, question, continuation, exclamation, alternative, flat) */
  intonations: Intonation[];
  /** whether explicit *focus* prominence was marked in any segment */
  hasFocus: boolean;
  /** each word's span in the plan */
  words: WordSpan[];
}

let current: SpokenPlan | null = null;
/** the plan a stop cut short: its words are no longer being said */
let cutId = -1;
/** Path A CHCV-v7 server playback state (gracefully falls back to WASM when offline or disabled). */
let v7Audio: HTMLAudioElement | null = null;
let v7AudioUrl: string | null = null;
let v7Playing = false;
let v7Seq = 0;

function stopChcvV7Audio(): void {
  v7Seq++;
  v7Playing = false;
  engine.stopExternalAudio?.();
  if (v7Audio) {
    try {
      v7Audio.pause();
      v7Audio.currentTime = 0;
    } catch {
      // ignore
    }
  }
  if (v7AudioUrl) {
    try {
      URL.revokeObjectURL(v7AudioUrl);
    } catch {
      // ignore
    }
    v7AudioUrl = null;
  }
}

function decodeBase64Bytes(b64: string): Uint8Array | null {
  if (typeof atob === "undefined") return null;
  try {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  } catch {
    return null;
  }
}

function scalePlanToDuration(plan: Plan, targetSec: number): Plan {
  if (!Number.isFinite(targetSec) || targetSec <= 0.05 || !Number.isFinite(plan.end) || plan.end <= 0.05) {
    return plan;
  }
  const s = Math.max(0.65, Math.min(1.5, targetSec / plan.end));
  if (Math.abs(s - 1.0) < 0.015) return plan;
  return {
    gestures: plan.gestures.map((g) => ({
      ...g,
      t0: g.t0 * s,
      t1: g.t1 * s,
      rampIn: g.rampIn * s,
      rampOut: g.rampOut * s,
      ...(g.releaseHold !== undefined ? { releaseHold: g.releaseHold * s } : {}),
    })),
    segments: plan.segments.map((seg) => ({ ...seg, t0: seg.t0 * s, t1: seg.t1 * s })),
    end: plan.end * s,
    ...(plan.srcSpans ? { srcSpans: plan.srcSpans.map((sp) => [sp[0] * s, sp[1] * s, ...sp.slice(2)]) } : {}),
    ...(plan.cavitySpans ? { cavitySpans: plan.cavitySpans.map((sp) => [sp[0] * s, sp[1] * s, ...sp.slice(2)]) } : {}),
  };
}

function playChcvV7WavBase64(b64: string): boolean {
  if (typeof Audio === "undefined") return false;
  const bytes = decodeBase64Bytes(b64);
  if (!bytes) return false;
  try {
    const blob = new Blob([bytes.buffer as ArrayBuffer], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    if (!v7Audio) v7Audio = new Audio();
    if (v7AudioUrl) URL.revokeObjectURL(v7AudioUrl);
    v7AudioUrl = url;
    v7Audio.src = url;
    v7Audio.currentTime = 0;
    v7Playing = true;
    v7Audio.onended = () => {
      v7Playing = false;
    };
    v7Audio.onerror = () => {
      v7Playing = false;
    };
    void v7Audio.play().catch(() => {
      v7Playing = false;
    });
    return true;
  } catch {
    v7Playing = false;
    return false;
  }
}
const listeners = new Set<(p: SpokenPlan | null) => void>();
engine.onPlanned((m) => {
  if (current && m.id === current.id) {
    current = { ...current, offset: m.t0 };
    for (const l of listeners) l(current);
  }
});

export function onPlan(l: (p: SpokenPlan | null) => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function currentPlan(): SpokenPlan | null {
  return current;
}

export function ipaToPhrases(text: string): Phrase[] {
  return ipaPhraseTexts(text).map((p) => ({ segments: tokenizeIpa(p), intonation: "statement" as const, pause: 0.3, words: [] }));
}

export function transcribe(phrases: { segments: Segment[]; intonation?: string }[]): string {
  return phrases.map((p) => p.segments.map((s) => (s.stress === 1 ? "ˈ" : s.stress === 2 ? "ˌ" : "") + s.ipa + (s.wordEnd ? " " : "")).join("").trim() + (p.intonation === "question" || p.intonation === "alternative" ? "?" : "")).join(" | ");
}

const EMO_IDS: Record<Emotion, number> = { neutral: 0, happy: 1, angry: 2, sad: 3, surprise: 4 };

let activeBodyOverride: BodyMix | null = null;

export function speakPhrases(
  phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[],
  o: {
    body: BodyMix;
    rate: number;
    f0: number;
    englishSpeech?: boolean;
    spokenVoice?: boolean;
    ipaInput?: boolean;
    accent?: number;
    overlap?: number;
    phraseTaper?: number;
    tuning?: SpeechTuning;
    preplanned?: Plan;
    profilePatch?: Partial<VoiceProfile>;
    bodyOverride?: BodyMix;
    emotion?: Emotion;
    /** Internal: keep active external CHCV-v8 audio running while scheduling muted WASM shadow physics */
    keepExternalAudio?: boolean;
  },
): SpokenPlan {
  if (!o.keepExternalAudio) stopChcvV7Audio();
  const st = useSpeech.getState();
  const useSpoken = o.englishSpeech === true && st.spokenProfile;
  const useSpokenVoice = o.spokenVoice !== undefined ? (o.spokenVoice && st.spokenProfile) : useSpoken;
  const applyWordTuning = useSpoken && !o.ipaInput;
  const wantBodyOverride = st.voicePresetId === "default" && o.bodyOverride && o.body.child === 0 ? o.bodyOverride : null;
  if (wantBodyOverride) {
    if (!activeBodyOverride || activeBodyOverride.female !== wantBodyOverride.female || activeBodyOverride.child !== wantBodyOverride.child) {
      engine.setBody(wantBodyOverride);
      activeBodyOverride = wantBodyOverride;
    }
  } else if (activeBodyOverride) {
    engine.setBody(o.body);
    activeBodyOverride = null;
  }
  engine.setSpokenEnglish(useSpokenVoice);
  engine.setCavityWeights?.(applyWordTuning ? g2p.cavityBytes : null);
  engine.setCavityEmotion?.(applyWordTuning && o.emotion ? EMO_IDS[o.emotion] : 0);
  engine.setSpeechTuning?.(o.tuning ?? st.tuning);
  let baseProfile: Partial<VoiceProfile> | undefined;
  const preset = st.voicePresetId !== "default" ? voicePresetById(st.voicePresetId) : undefined;
  if (preset) baseProfile = o.profilePatch ? { ...o.profilePatch, ...preset.profile } : preset.profile;
  else if (o.profilePatch) baseProfile = o.profilePatch;
  const female = (o.body.female ?? 0) >= 0.5 || o.f0 > 145;
  const activeProfile =
    applyWordTuning && o.emotion && o.emotion !== "neutral"
      ? applyEmotion(baseProfile ? ({ ...baseProfile, f0Hz: o.f0 } as VoiceProfile) : undefined, o.emotion, female)
      : baseProfile;
  if (activeProfile) {
    if (o.profilePatch || (o.emotion && o.emotion !== "neutral")) engine.clearVoiceProfile?.();
    engine.setVoiceProfile?.(activeProfile);
  } else {
    engine.clearVoiceProfile?.();
  }
  const readingDefaults = applyWordTuning
    ? { f0Decl: 0.20932, vowelDurScale: 0.99, breathDyn: 0.05598, breathSpan: 1.09243 }
    : {};
  const profileExtras = applyWordTuning && activeProfile ? profilePlanExtras(activeProfile) : {};
  const effRate = applyWordTuning && o.emotion && o.emotion !== "neutral" && activeProfile?.rate !== undefined
    ? o.rate * activeProfile.rate
    : o.rate;
  const effF0 = applyWordTuning && o.emotion && o.emotion !== "neutral" && activeProfile?.f0Hz !== undefined
    ? activeProfile.f0Hz
    : o.f0;
  const plan = o.preplanned ?? planPhrases(phrases, {
    ...o,
    rate: effRate,
    f0: effF0,
    englishSpeech: o.ipaInput ? o.englishSpeech : useSpoken,
    accent: o.accent ?? (applyWordTuning ? st.accent : undefined),
    overlap: o.overlap ?? (applyWordTuning ? st.overlap : undefined),
    phraseTaper: o.phraseTaper ?? (applyWordTuning ? st.phraseTaper : undefined),
    ...readingDefaults,
    ...profileExtras,
    ...(applyWordTuning && o.emotion && o.emotion !== "neutral" ? { emotion: o.emotion } : {}),
    t0: 0,
  });
  const id = engine.schedule({
    gestures: plan.gestures.map((g: Gesture) => ({ ...g, targets: { ...g.targets } })),
    segments: plan.segments,
    end: plan.end,
    srcSpans: plan.srcSpans,
    cavitySpans: plan.cavitySpans,
  });
  const intonations = phrases.map((p) => p.intonation ?? "statement");
  const hasFocus = phrases.some((p) => p.segments.some((s) => s.pitchRole === 1));
  current = { plan, offset: null, id, transcription: transcribe(phrases), intonations, hasFocus, words: wordSpans(phrases, plan) };
  for (const l of listeners) l(current);
  return current;
}

/** Say text: IPA, Chinese (Han or the ZH chip), Japanese (kana or JA chip), or words read as `lang`. */
export async function speakText(text: string, o: { ipa: boolean; lang?: SpeakLang; body: BodyMix; rate: number; f0: number; emotion?: Emotion }): Promise<SpokenPlan | null> {
  if (!text.trim()) return null;
  let phrases: Phrase[];
  const japanese = !o.ipa && (o.lang === "ja" || (hasKana(text) && !/[A-Za-z]/.test(text)));
  const chinese = !o.ipa && !japanese && (o.lang === "zh" || hasHan(text));
  if (o.ipa) phrases = ipaToPhrases(text);
  else if (japanese) {
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      const jaRate = Math.max(0.65, Math.min(1.5, o.rate / READING_RATE));
      const pja = await planJapaneseWithProsodyJa(text, { ...o, englishSpeech: false, rate: jaRate, t0: 0 });
      if (pja) {
        return speakPhrases(pja.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, preplanned: pja.plan });
      }
    }
    try {
      await jaSeg.load();
    } catch {
      // no segmenter: the line is still one heiban phrase
    }
    phrases = japanesePhrases(text, o.f0);
  } else if (chinese) {
    try {
      await zh.load();
    } catch {
      return null;
    }
    try {
      await zh.loadSegmenter();
    } catch {
      // the lexicon still reads; sandhi stays on the whole run
    }
    if (o.lang !== "zh") {
      try {
        await g2p.load();
      } catch {
        // an English word in the line still falls through to letter-to-sound
      }
    }
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      const zhRate = Math.max(0.65, Math.min(1.5, o.rate / READING_RATE));
      const pzh = await planMandarinWithProsodyZh(text, { ...o, englishSpeech: false, rate: zhRate, t0: 0 }, "/api/prosody-zh", st.voicePresetId === "default");
      if (pzh) {
        return speakPhrases(pzh.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, preplanned: pzh.plan, profilePatch: pzh.profilePatch, bodyOverride: pzh.bodyMix });
      }
    }
    phrases = mandarinPhrases(text, o.f0);
  } else if (o.lang === "tr") phrases = turkishPhrases(text);
  else if (o.lang === "fi") phrases = finnishPhrases(text);
  else {
    try {
      await g2p.load();
    } catch {
      // dictionary unavailable: the letter-to-sound rules still work
    }
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      const preset = st.voicePresetId !== "default" ? voicePresetById(st.voicePresetId) : undefined;
      if (!inPlugin && st.chcvV7 && preset?.chcvVoiceId && (!o.emotion || o.emotion === "neutral")) {
        stopChcvV7Audio();
        engine.stopSpeech();
        const mySeq = ++v7Seq;
        const v7Res = await speakViaChcvV7({
          text,
          voiceId: preset.chcvVoiceId,
          f0Hz: o.f0,
          rate: o.rate,
          useChcf0003: true,
        });
        if (mySeq !== v7Seq) return null;
        if (v7Res) {
          const bytes = decodeBase64Bytes(v7Res.audioBase64);
          const ext = bytes && engine.playExternalWav
            ? await engine.playExternalWav(bytes.buffer as ArrayBuffer, () => {
                if (mySeq === v7Seq) v7Playing = false;
              })
            : null;
          if (mySeq !== v7Seq) {
            if (ext) engine.stopExternalAudio?.();
            return null;
          }
          if (ext) {
            v7Playing = true;
            // Drive 3D/2D tongue, lips, jaw, airway tube, glottal stroboscope & phoneme score via muted WASM shadow plan
            const rawShadow = g2p.toPhrasesRaw(text);
            const female = (o.body.female ?? 0) >= 0.5 || o.f0 > 145;
            const shadowPhrases =
              rawShadow.length && g2p.prosodyLoaded
                ? (rephraseEnglishRaw(rawShadow, female) ?? g2p.toPhrases(text))
                : g2p.toPhrases(text);
            if (shadowPhrases.length) {
              const profileExtras = preset ? profilePlanExtras(preset.profile) : {};
              const rawPlan = planPhrases(shadowPhrases, {
                ...o,
                englishSpeech: true,
                accent: st.accent,
                overlap: st.overlap,
                phraseTaper: st.phraseTaper,
                f0Decl: 0.20932,
                vowelDurScale: 0.99,
                breathDyn: 0.05598,
                breathSpan: 1.09243,
                ...profileExtras,
                t0: 0,
              });
              const alignedPlan = scalePlanToDuration(rawPlan, Math.max(0.05, ext.duration - 0.04));
              return speakPhrases(shadowPhrases, {
                ...o,
                ipaInput: false,
                englishSpeech: true,
                preplanned: alignedPlan,
                keepExternalAudio: true,
              });
            }
          }
          if (playChcvV7WavBase64(v7Res.audioBase64)) {
            const ph = g2p.toPhrases(text);
            const sp: SpokenPlan = {
              plan: { gestures: [], segments: [], end: v7Res.durationSec },
              offset: null,
              id: -1000 - mySeq,
              transcription: transcribe(ph),
              intonations: ph.map((p) => p.intonation ?? "statement"),
              hasFocus: false,
              words: [],
            };
            current = sp;
            for (const l of listeners) l(current);
            return sp;
          }
        }
      }
      const rawPhrases = g2p.toPhrasesRaw(text);
      if (rawPhrases.length) {
        const preset = st.voicePresetId !== "default" ? voicePresetById(st.voicePresetId) : undefined;
        const female = (o.body.female ?? 0) >= 0.5 || o.f0 > 145;
        // Primary path: Pure-Rust CHCF0002 (zero-auto-cut HeadPause + UTMOST 6-head incl. head_src + CHCV0002 hybrid WOLA)!
        if (g2p.prosodyLoaded) {
          const rustNeural = rephraseEnglishRaw(rawPhrases, female);
          if (rustNeural && rustNeural.length) {
            return speakPhrases(rustNeural, { ...o, ipaInput: false, englishSpeech: true });
          }
        }
        // Fallback when local CHCF weights are unavailable: local GPU G384 server (/api/prosody-g384)
        const activeProfile =
          o.emotion && o.emotion !== "neutral"
            ? applyEmotion(preset?.profile ? { ...preset.profile, f0Hz: o.f0 } : undefined, o.emotion, female)
            : preset?.profile;
        const profileExtras = activeProfile ? profilePlanExtras(activeProfile) : {};
        const effRate = o.emotion && o.emotion !== "neutral" && activeProfile?.rate !== undefined ? o.rate * activeProfile.rate : o.rate;
        const effF0 = o.emotion && o.emotion !== "neutral" && activeProfile?.f0Hz !== undefined ? activeProfile.f0Hz : o.f0;
        const g384 = await planEnglishWithG384(text, rawPhrases, {
          ...o,
          rate: effRate,
          f0: effF0,
          englishSpeech: true,
          accent: st.accent,
          overlap: st.overlap,
          phraseTaper: st.phraseTaper,
          f0Decl: 0.20932,
          vowelDurScale: 0.99,
          breathDyn: 0.05598,
          breathSpan: 1.09243,
          ...profileExtras,
          ...(o.emotion && o.emotion !== "neutral" ? { emotion: o.emotion } : {}),
          t0: 0,
        });
        if (g384) {
          return speakPhrases(g384.phrases, { ...o, ipaInput: false, englishSpeech: true, preplanned: g384.plan });
        }
      }
    }
    phrases = g2p.toPhrases(text);
  }
  if (!phrases.length) return null;
  return speakPhrases(phrases, { ...o, ipaInput: o.ipa, englishSpeech: !chinese && !japanese && (o.ipa || (o.lang ?? "en") === "en") });
}

export function stopSpeaking(): void {
  stopChcvV7Audio();
  engine.setSpokenEnglish(false);
  engine.stopSpeech();
  if (current) cutId = current.id;
}

/** Whether an utterance is sounding: scheduled (or waiting for the worklet) and not over or stopped. */
export function speakingNow(): boolean {
  if (v7Playing) return true;
  const p = current;
  if (!p || p.id === cutId || p.id < -999) return false;
  const t = engine.voiceClock();
  if (p.offset === null || t === null) return true;
  return t - p.offset < p.plan.end;
}

/** The word being spoken now (null between words and once the speech is over or stopped). */
export function spokenWordNow(): { key: string; text: string } | null {
  const p = current;
  const t = engine.voiceClock();
  if (!p || p.offset === null || t === null || p.id === cutId) return null;
  const pt = t - p.offset;
  const i = p.words.findIndex((w) => pt >= w.t0 && pt < w.t1 + 0.05);
  return i < 0 ? null : { key: `${p.id}:${i}`, text: p.words[i].text };
}

// ---- in the plugin: what Rust is saying

/** `spokenLine` values: bridge's NOT_SPEAKING and SAYING_PAD. */
const NOT_SPEAKING = -1, SAYING_PAD = -2;
let spokenSerial = -1;

/** Rust's spoken serial changed: fetch that plan, unless it has been replaced since it started. */
export async function followSpoken(serial: number, line: number, generation: number, t0: number): Promise<void> {
  if (serial === spokenSerial) return;
  spokenSerial = serial;
  // what was sounding has stopped, whether or not the reply below is usable
  if (current) cutId = current.id;
  if (line === NOT_SPEAKING) return;
  const r = await fetch(line === SAYING_PAD ? "/speech/pad" : `/speech/${line}`, { cache: "no-store" });
  if (!r.ok) return;
  const got = (await r.json()) as { generation: number; phrases: Phrase[]; plan: Plan };
  // a plan from another generation isn't what's sounding, and another line may have started by now
  if (got.generation !== generation || serial !== spokenSerial) return;
  const intonations = got.phrases.map((p) => p.intonation ?? "statement");
  const hasFocus = got.phrases.some((p) => p.segments.some((s) => s.pitchRole === 1));
  current = { plan: got.plan, offset: t0, id: serial, transcription: transcribe(got.phrases), intonations, hasFocus, words: wordSpans(got.phrases, got.plan) };
  for (const l of listeners) l(current);
}
