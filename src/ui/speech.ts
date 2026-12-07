/**
 * Main-thread speech planning: text/IPA → phrases → gestural plan → worklet. In the plugin Rust plans
 * and plays, and this follows what it says (docs/plugin.md, "Speak").
 */
import { create } from "zustand";
import { inPlugin } from "../audio/pluginBridge.ts";
import type { BodyMix, Intonation } from "../wasm/types.ts";
import { EnglishG2P, MandarinLexicon, finnishPhrases, hasHan, hasKana, jaSeg, japanesePhrases, mandarinPhrases, turkishPhrases, type Lang, type Phrase } from "../wasm/engine.ts";
import { tokenizeIpa } from "../wasm/engine.ts";
import { planPhrases, type Plan, type Segment } from "../wasm/engine.ts";
import { engine } from "../audio/AudioEngine.ts";
import type { Gesture } from "../wasm/types.ts";
import { ipaPhraseTexts } from "./skipped.ts";
import { wordSpans, type WordSpan } from "./words.ts";

/** English reading rate from the CLI (`READING_RATE`). The Speak slider starts here; a later move is kept. */
export const READING_RATE = 0.86;

export const g2p = new EnglishG2P();
/** the Mandarin front end's lexicon, loaded when lyrics first have Han characters */
export const zh = new MandarinLexicon();

/** Speak's language. `zh` is Han and toned pinyin; Sing keeps en/tr/fi for Latin script. */
export type SpeakLang = Lang | "zh";

interface SpeechState {
  text: string;
  /** the text is IPA */
  ipa: boolean;
  /** which front end reads the box. Han is read even while this is en/tr/fi. */
  lang: SpeakLang;
  rate: number;
  /** in the plugin: the lines a note says, and the next one */
  lines: string[];
  cursor: number;
  edit: (e: { text?: string; ipa?: boolean; lang?: SpeakLang; rate?: number }) => void;
  setCursor: (i: number) => void;
}

export const useSpeech = create<SpeechState>((set) => ({
  text: "Hello. Can you hear me?",
  ipa: false,
  lang: "en",
  rate: READING_RATE,
  lines: [],
  cursor: 0,
  edit: (e) => {
    set(e);
    if (inPlugin) engine.pluginSpeech(e);
  },
  setCursor: (i) => {
    set({ cursor: i });
    engine.pluginSpeechCursor(i);
  },
}));

export interface SpokenPlan {
  plan: Plan;
  /** worklet-clock offset of the plan's time 0 (set when the worklet confirms) */
  offset: number | null;
  id: number;
  transcription: string;
  /** each word's span in the plan */
  words: WordSpan[];
}

let current: SpokenPlan | null = null;
/** the plan a stop cut short: its words are no longer being said */
let cutId = -1;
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

export function speakPhrases(phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[], o: { body: BodyMix; rate: number; f0: number; englishSpeech?: boolean; ipaInput?: boolean }): SpokenPlan {
  engine.setSpokenEnglish(o.englishSpeech === true);
  const plan = planPhrases(phrases, { ...o, t0: 0 });
  const id = engine.schedule({ gestures: plan.gestures.map((g: Gesture) => ({ ...g, targets: { ...g.targets } })), segments: plan.segments, end: plan.end });
  current = { plan, offset: null, id, transcription: transcribe(phrases), words: wordSpans(phrases, plan) };
  for (const l of listeners) l(current);
  return current;
}

/** Say text: IPA, Chinese (Han or the ZH chip), or words read as `lang`. */
export async function speakText(text: string, o: { ipa: boolean; lang?: SpeakLang; body: BodyMix; rate: number; f0: number }): Promise<SpokenPlan | null> {
  if (!text.trim()) return null;
  let phrases: Phrase[];
  const chinese = !o.ipa && (o.lang === "zh" || hasHan(text));
  const japanese = !o.ipa && !chinese && hasKana(text) && !/[A-Za-z]/.test(text);
  if (o.ipa) phrases = ipaToPhrases(text);
  else if (japanese) {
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
    phrases = mandarinPhrases(text, o.f0);
  } else if (o.lang === "tr") phrases = turkishPhrases(text);
  else if (o.lang === "fi") phrases = finnishPhrases(text);
  else {
    try {
      await g2p.load();
    } catch {
      // dictionary unavailable: the letter-to-sound rules still work
    }
    phrases = g2p.toPhrases(text);
  }
  if (!phrases.length) return null;
  return speakPhrases(phrases, { ...o, ipaInput: o.ipa, englishSpeech: !chinese && !japanese && (o.ipa || (o.lang ?? "en") === "en") });
}

export function stopSpeaking(): void {
  engine.setSpokenEnglish(false);
  engine.stopSpeech();
  if (current) cutId = current.id;
}

/** Whether an utterance is sounding: scheduled (or waiting for the worklet) and not over or stopped. */
export function speakingNow(): boolean {
  const p = current;
  if (!p || p.id === cutId) return false;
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
  current = { plan: got.plan, offset: t0, id: serial, transcription: transcribe(got.phrases), words: wordSpans(got.phrases, got.plan) };
  for (const l of listeners) l(current);
}
