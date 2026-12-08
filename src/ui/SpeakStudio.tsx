/**
 * CHIMERA // SPEAK — dedicated anatomical speech studio UI (crzytooth-inspired).
 * Replaces the legacy WarGames multi-tab UI (Sing / Play / Beatbox / Bestiary) for standalone browser use:
 * - Left hero stage: real BodyParts3D CT 3D anatomy + translucent throat/mouth + 6 draggable handles + biomechanical HUD
 * - Right console: Speak text/IPA input, ALL 12 newly introduced Spoken-English variables visible & tunable live,
 *   and a compact switchable diagnostics strip (Gestural Score / Tube & Folds / Quick IPA Pad).
 */
import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import "./speakStudio.css";
import { useStore } from "./store.ts";
import { engine } from "../audio/AudioEngine.ts";
import { presetOf, PRESETS } from "./body.ts";
import type { BodyName } from "../worklet/protocol.ts";
import { BodyPad } from "./components/BodyPad.tsx";
import { AnatomyView } from "./components/AnatomyView.tsx";
import { ScoreView } from "./components/ScoreView.tsx";
import { TubeView } from "./components/TubeView.tsx";
import { Stroboscope } from "./components/Stroboscope.tsx";
import { speechInfo, speechSlots, speechWords } from "./components/SpeakPanel.tsx";
import {
  currentPlan,
  onPlan,
  preloadEnglishDict,
  READING_RATE,
  speakingNow,
  speakPhrases,
  speakText,
  stopSpeaking,
  useSpeech,
  type SpeakLang,
} from "./speech.ts";
import { skippedLines } from "./skipped.ts";
import { tokenizeIpa } from "../wasm/engine.ts";

const AnatomyView3D = lazy(() => import("./components/AnatomyView3D.tsx").then((m) => ({ default: m.AnatomyView3D })));

const EXAMPLES: Record<SpeakLang, string[]> = {
  en: [
    "Hello. Can you hear me?",
    "She *really* meant it, didn't she?",
    "The bright, clear river runs over there!",
    "She sells sea shells by the sea shore.",
    "Every sound here is air moving through a throat.",
  ],
  zh: ["你好，听得见吗？", "今天天气真不错。", "她在海边卖贝壳。", "nǐhǎo, xièxie."],
  ja: ["こんにちは、聞こえますか？", "今日はいい天気ですね。", "海辺で貝殻を売っています。"],
  tr: ["Merhaba, nasılsın?", "Bugün hava çok güzel."],
  fi: ["Hei, kuuletko minua?", "Yöllä Suomi soi hiljaa."],
};

const QUICK_CONSONANTS = ["p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j", "h"];

function useSpeaking(): boolean {
  const [on, setOn] = useState(false);
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      setOn(speakingNow());
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return on;
}

interface VarSliderProps {
  label: string;
  title: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (v: number) => void;
}

function VarSlider({ label, title, value, min, max, step, display, onChange }: VarSliderProps) {
  return (
    <label className="st-var" title={title}>
      <span className="st-var-name">{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="st-var-val">{display}</span>
    </label>
  );
}

export function SpeakStudio() {
  const started = useStore((s) => s.started);
  const volume = useStore((s) => s.volume);
  const setVolume = useStore((s) => s.setVolume);
  const body = useStore((s) => s.body);
  const setBody = useStore((s) => s.setBody);
  const f0 = useStore((s) => s.source.f0);
  const setSource = useStore((s) => s.setSource);
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const start = useStore((s) => s.start);

  const { text, ipa, lang, rate, spokenProfile, tuning, accent, phraseTaper, edit, setSpokenProfile, setTuning, setPlanner, resetTuning } = useSpeech();

  const speaking = useSpeaking();
  const [busy, setBusy] = useState(false);
  const [load, setLoad] = useState(0);
  const [trans, setTrans] = useState(currentPlan()?.transcription ?? "");
  const [tags, setTags] = useState<string[]>([]);
  const [monitor, setMonitor] = useState<"score" | "code" | "airway" | "ipa">("score");
  const [padVowel, setPadVowel] = useState("ɑ");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    preloadEnglishDict();
    edit({ text: EXAMPLES.en[0], ipa: false, lang: "en", rate: READING_RATE });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const id = setInterval(() => setLoad(engine.load), 500);
    return () => clearInterval(id);
  }, []);

  useEffect(
    () =>
      onPlan((p) => {
        setTrans(p?.transcription ?? "");
        if (!p) {
          setTags([]);
          return;
        }
        const t = Array.from(new Set(p.intonations.map((x) => x.toUpperCase())));
        if (p.hasFocus) t.unshift("FOCUS");
        setTags(t.slice(0, 4));
      }),
    [],
  );

  const skipped = useMemo(() => (ipa ? skippedLines(text) : []), [ipa, text]);
  const realistic = view.style === "realistic";
  const bodyKey = presetOf(body);

  const liveCode = useMemo(() => {
    const profile = spokenProfile ? "spoken_en" : "legacy";
    const safeText = JSON.stringify(text);
    return [
      `// MYOCODE · Code Audio Model (声音即代码)`,
      `const voice = airway({ body: "${bodyKey}", profile: "${profile}", f0: ${Math.round(f0)}, rate: ${rate.toFixed(2)} });`,
      `voice.glottis({ chink: ${tuning.chinkScale.toFixed(2)}, oqOffset: ${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}, pToF0: ${tuning.f0PerCm.toFixed(2)}, sheen: ${tuning.sheenScale.toFixed(2)} });`,
      `voice.tract({ zeta: ${tuning.articZeta.toFixed(2)}, lipRad: ${tuning.lipRad.toFixed(2)}, wallDamp: ${tuning.wallDamping.toFixed(2)}, turb: ${tuning.turbScale.toFixed(2)} });`,
      `voice.prosody({ accent: ${accent.toFixed(2)}, endTaper: ${phraseTaper.toFixed(3)}, endRough: ${tuning.phraseRough.toFixed(2)} });`,
      `voice.speak(${safeText}, { lang: "${ipa ? "ipa" : lang}" });`,
    ].join("\n");
  }, [bodyKey, spokenProfile, f0, rate, tuning, accent, phraseTaper, text, ipa, lang]);

  const speak = async () => {
    setBusy(true);
    try {
      await start();
      if (!useStore.getState().started) return;
      await speakText(text, { ipa, lang, body, rate, f0 });
    } finally {
      setBusy(false);
    }
  };

  const toggleSpeak = () => (speaking ? stopSpeaking() : void speak());

  const pickLang = (l: SpeakLang) => {
    if (l === lang && !ipa) return;
    if (l !== lang && EXAMPLES[lang].includes(text)) edit({ text: EXAMPLES[l][0], lang: l, ipa: false });
    else edit({ lang: l, ipa: false });
  };

  const sayPad = async (c: string) => {
    await start();
    if (!useStore.getState().started) return;
    speakPhrases([{ segments: tokenizeIpa(`ˈ${padVowel}${c}${padVowel}`), intonation: "flat" }], { body, rate, f0, ipaInput: true });
  };

  const Face = view.threeD ? AnatomyView3D : AnatomyView;

  return (
    <div className={`studio${realistic ? " style-realistic" : " is-vector"}`}>
      {/* ---- Slim Top Telemetry Bar */}
      <header className="st-bar">
        <div className="st-brand">
          <span className="st-title">
            MYOCODE <span>// CODE AUDIO</span>
          </span>
          <span className="st-sub">声音即代码</span>
          <span className={`st-live${speaking ? " on" : ""}`}>
            <span className="st-dot" />
            {speaking ? "LIVE" : started ? `READY · ${Math.round(load * 100)}%` : "IDLE"}
          </span>
        </div>

        <div className="st-body-group" role="group" aria-label="Voice body">
          {(["male", "female", "child"] as BodyName[]).map((b) => (
            <button key={b} className={`st-pill${bodyKey === b ? " on" : ""}`} onClick={() => setBody(PRESETS[b])}>
              {b}
            </button>
          ))}
          <BodyPad />
        </div>

        <div className="st-right-bar">
          <div className="st-pills" role="group" aria-label="Anatomy view options">
            <button
              className={`st-pill${realistic ? " on" : ""}`}
              onClick={() => setView(realistic ? { style: "vector" } : { style: "realistic", threeD: true })}
              title="Switch between Realistic BodyParts3D CT style and classic Vector wireframe"
            >
              {realistic ? "Realistic" : "Vector"}
            </button>
            <button className={`st-pill${view.threeD ? " on" : ""}`} onClick={() => setView({ threeD: !view.threeD })}>
              3D
            </button>
            {realistic && view.threeD && (
              <button className={`st-pill${view.throat ? " on" : ""}`} onClick={() => setView({ throat: !view.throat })} title="Translucent throat, pharynx, palate, teeth & lips cutaway">
                Throat
              </button>
            )}
            <button className={`st-pill violet${view.handles ? " on" : ""}`} onClick={() => setView({ handles: !view.handles })} title="Interactive draggable articulator control handles">
              Handles
            </button>
            <button className={`st-pill${view.particles ? " on" : ""}`} onClick={() => setView({ particles: !view.particles })}>
              Flow
            </button>
            <button className={`st-pill${view.pressure ? " on" : ""}`} onClick={() => setView({ pressure: !view.pressure })}>
              Pressure
            </button>
            <button className={`st-pill${view.calipers ? " on" : ""}`} onClick={() => setView({ calipers: !view.calipers })} title="Muscle load, cranial nerves & telemetry HUD">
              HUD
            </button>
          </div>

          <label className="st-vol">
            <span>Vol</span>
            <input type="range" min={0} max={1} step={0.01} value={volume} onChange={(e) => setVolume(Number(e.target.value))} />
          </label>
        </div>
      </header>

      {/* ---- Main 2-Column Stage */}
      <main className="st-main">
        {/* Left: Full-bleed 3D Real CT Anatomy + Translucent Throat & Mouth */}
        <section className="st-stage" aria-label="Live 3D vocal anatomy">
          <Suspense fallback={null}>
            <Face slots={speechSlots} info={speechInfo} overlay={speechWords} />
          </Suspense>
          {realistic && view.threeD && (
            <span className="st-stage-credit">Drag handles to move organs · Drag space to orbit · BodyParts3D CC BY-SA</span>
          )}
        </section>

        {/* Right: Clean Speak & New Variables Console */}
        <aside className="st-console">
          {/* 1. Speak Input Card */}
          <section className="st-card" aria-label="Speak utterance">
            <div className="st-card-head">
              <span className="st-card-title">Utterance</span>
              <div className="st-pills">
                {(["en", "zh", "ja", "tr", "fi"] as SpeakLang[]).map((l) => (
                  <button key={l} className={`st-pill${!ipa && lang === l ? " on" : ""}`} onClick={() => pickLang(l)}>
                    {l.toUpperCase()}
                  </button>
                ))}
                <button className={`st-pill violet${ipa ? " on" : ""}`} onClick={() => edit({ ipa: !ipa })}>
                  IPA
                </button>
              </div>
            </div>
            <div className="st-card-body">
              <textarea
                className="st-textarea"
                value={text}
                onChange={(e) => edit({ text: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void speak();
                  e.stopPropagation();
                }}
                rows={2}
                spellCheck={!ipa}
                lang={ipa ? undefined : lang === "zh" ? "zh-CN" : lang === "ja" ? "ja" : lang}
                placeholder={ipa ? "Type IPA, e.g. ˈhɛloʊ" : "Type text to speak (use *word* for focus, Ctrl+Enter to speak)"}
              />
              <div className="st-speak-controls">
                <button className={`st-speak-btn${speaking ? " playing" : ""}`} onClick={toggleSpeak}>
                  {busy ? "Preparing…" : speaking ? "■ Stop" : "▶ Speak"}
                </button>
                <select
                  className="st-select"
                  aria-label="Examples"
                  value=""
                  onChange={(e) => {
                    if (e.target.value) edit({ text: e.target.value, ipa: false });
                  }}
                >
                  <option value="" disabled>
                    Examples…
                  </option>
                  {EXAMPLES[lang].map((ex) => (
                    <option key={ex} value={ex}>
                      {ex}
                    </option>
                  ))}
                </select>
                <label className="st-rate">
                  <span>Rate</span>
                  <input type="range" min={0.5} max={1.8} step={0.01} value={rate} onChange={(e) => edit({ rate: Number(e.target.value) })} />
                  <span className="st-rate-val">{rate.toFixed(2)}×</span>
                </label>
              </div>
              <div className="st-trans-row">
                <p className="st-trans" aria-live="polite" title={trans ? `/${trans}/` : ""}>
                  {trans ? `/${trans}/` : "Ready — press Speak or Ctrl+Enter"}
                </p>
                {tags.length > 0 && (
                  <div className="st-tags">
                    {tags.map((t) => (
                      <span key={t} className="st-tag">
                        {t}
                      </span>
                    ))}
                  </div>
                )}
              </div>
              {skipped.map((l) => (
                <p key={l.what} className="st-skipped">
                  {l.what}: {l.symbols.join(" ")}
                </p>
              ))}
            </div>
          </section>

          {/* 2. New Spoken-English Variables Card (All 12 Visible At Once) */}
          <section className="st-card" aria-label="Speech engine variables">
            <div className="st-card-head">
              <span className="st-card-title">Speech Engine Variables</span>
              <div className="st-pills">
                <button
                  className={`st-pill${tuning.nasalOpen >= 0.5 ? " on" : ""}`}
                  onClick={() => setTuning({ nasalOpen: tuning.nasalOpen >= 0.5 ? 0 : 1 })}
                  title="Open or close velopharyngeal nasal-cavity coupling"
                >
                  {tuning.nasalOpen >= 0.5 ? "Nasal ON" : "Nasal OFF"}
                </button>
                <button
                  className={`st-pill${spokenProfile ? " on" : ""}`}
                  onClick={() => setSpokenProfile(!spokenProfile, body)}
                  title="A/B compare the Spoken-English Exp 200–239+ stack vs legacy constructor voice"
                >
                  {spokenProfile ? "Spoken EN" : "Legacy"}
                </button>
                <button className="st-pill" onClick={() => resetTuning(body)}>
                  Reset
                </button>
              </div>
            </div>
            <div className="st-card-body">
              <div className="st-var-groups">
                <div className="st-var-group">
                  <div className="st-var-group-label">Glottis · Source</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Chink"
                      title="Posterior glottal chink scale (0.00 = sealed closed phase in Spoken EN; 1.00 = legacy)"
                      value={tuning.chinkScale}
                      min={0}
                      max={1.5}
                      step={0.01}
                      display={`${tuning.chinkScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ chinkScale: v })}
                    />
                    <VarSlider
                      label="OQ offset"
                      title="Holmberg modal open-quotient offset (0.00 male / +0.08 female in Spoken EN)"
                      value={tuning.oqOffset}
                      min={-0.15}
                      max={0.2}
                      step={0.01}
                      display={`${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}`}
                      onChange={(v) => setTuning({ oqOffset: v })}
                    />
                    <VarSlider
                      label="P→F0"
                      title="Titze passive subglottal-pressure → F0 coupling (0.45 st/cmH₂O in Spoken EN)"
                      value={tuning.f0PerCm}
                      min={0}
                      max={1.2}
                      step={0.01}
                      display={`${tuning.f0PerCm.toFixed(2)} st`}
                      onChange={(v) => setTuning({ f0PerCm: v })}
                    />
                    <VarSlider
                      label="Sheen"
                      title="Closed-phase 1.5–4.5 kHz glottal sheen multiplier (Exp 235)"
                      value={tuning.sheenScale}
                      min={0}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.sheenScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ sheenScale: v })}
                    />
                  </div>
                </div>

                <div className="st-var-group">
                  <div className="st-var-group-label">Tract · Walls · Turbulence</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Damping ζ"
                      title="Articulator damping ratio ζ (1.15 overdamped in Spoken EN vs 1.00 critical)"
                      value={tuning.articZeta}
                      min={0.8}
                      max={1.5}
                      step={0.01}
                      display={`${tuning.articZeta.toFixed(2)} ζ`}
                      onChange={(v) => setTuning({ articZeta: v })}
                    />
                    <VarSlider
                      label="Lip rad"
                      title="Flanagan lip radiation aperture scale (1.50× in Spoken EN vs 1.00× geometric)"
                      value={tuning.lipRad}
                      min={0.8}
                      max={2.2}
                      step={0.02}
                      display={`${tuning.lipRad.toFixed(2)}×`}
                      onChange={(v) => setTuning({ lipRad: v })}
                    />
                    <VarSlider
                      label="Wall damp"
                      title="Ishizaka neck (2320) & tensed cheek (1060) wall damping resistance multiplier"
                      value={tuning.wallDamping}
                      min={0.4}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.wallDamping.toFixed(2)}×`}
                      onChange={(v) => setTuning({ wallDamping: v })}
                    />
                    <VarSlider
                      label="Turbulence"
                      title="Spoken-English frication & glottal jet turbulence gain multiplier"
                      value={tuning.turbScale}
                      min={0.3}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.turbScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ turbScale: v })}
                    />
                  </div>
                </div>

                <div className="st-var-group">
                  <div className="st-var-group-label">Prosody · Phrase Dynamics</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Pitch F0"
                      title="Speaking register baseline pitch (Hz)"
                      value={f0}
                      min={55}
                      max={340}
                      step={1}
                      display={`${Math.round(f0)} Hz`}
                      onChange={(v) => setSource({ f0: v })}
                    />
                    <VarSlider
                      label="Accent"
                      title="Stressed-syllable pitch excursion (22% default in Spoken EN)"
                      value={accent}
                      min={0}
                      max={0.45}
                      step={0.01}
                      display={`${Math.round(accent * 100)}%`}
                      onChange={(v) => setPlanner({ accent: v })}
                    />
                    <VarSlider
                      label="End taper"
                      title="Phrase-final breathy taper glottal abduction (25 mm² default, Exp 226)"
                      value={phraseTaper}
                      min={0}
                      max={0.06}
                      step={0.001}
                      display={`${Math.round(phraseTaper * 1000)} mm²`}
                      onChange={(v) => setPlanner({ phraseTaper: v })}
                    />
                    <VarSlider
                      label="End rough"
                      title="Phrase-final roughness ramp over last quarter (15% default, Exp 235)"
                      value={tuning.phraseRough}
                      min={0}
                      max={0.45}
                      step={0.01}
                      display={`${Math.round(tuning.phraseRough * 100)}%`}
                      onChange={(v) => setTuning({ phraseRough: v })}
                    />
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* 3. Compact Switchable Live Diagnostics */}
          <section className="st-card st-monitor" aria-label="Live speech diagnostics">
            <div className="st-card-head">
              <span className="st-card-title">Live Monitor</span>
              <div className="st-pills">
                <button className={`st-pill${monitor === "score" ? " on" : ""}`} onClick={() => setMonitor("score")}>
                  Score
                </button>
                <button className={`st-pill violet${monitor === "code" ? " on" : ""}`} onClick={() => setMonitor("code")}>
                  Code
                </button>
                <button className={`st-pill${monitor === "airway" ? " on" : ""}`} onClick={() => setMonitor("airway")}>
                  Tube &amp; Folds
                </button>
                <button className={`st-pill${monitor === "ipa" ? " on" : ""}`} onClick={() => setMonitor("ipa")}>
                  IPA Pad
                </button>
              </div>
            </div>
            <div className="st-card-body">
              {monitor === "score" && (
                <div className="st-monitor-canvas">
                  <ScoreView />
                </div>
              )}
              {monitor === "code" && (
                <div className="st-code-wrap">
                  <pre className="st-code">{liveCode}</pre>
                  <button
                    className="st-pill st-code-copy"
                    onClick={() => {
                      void navigator.clipboard?.writeText(liveCode);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 1200);
                    }}
                  >
                    {copied ? "Copied" : "Copy"}
                  </button>
                </div>
              )}
              {monitor === "airway" && (
                <div className="st-airway-split">
                  <div className="st-mini-pane">
                    <span className="st-mini-label">Area Tube</span>
                    <div className="st-monitor-canvas">
                      <TubeView />
                    </div>
                  </div>
                  <div className="st-mini-pane">
                    <span className="st-mini-label">Vocal Folds (100×)</span>
                    <div className="st-monitor-canvas">
                      <Stroboscope />
                    </div>
                  </div>
                </div>
              )}
              {monitor === "ipa" && (
                <>
                  <div className="st-pills">
                    {["ɑ", "i", "u", "ə"].map((v) => (
                      <button key={v} className={`st-pill violet${padVowel === v ? " on" : ""}`} onClick={() => setPadVowel(v)}>
                        {v}C{v}
                      </button>
                    ))}
                  </div>
                  <div className="st-ipa-pad">
                    {QUICK_CONSONANTS.map((c) => (
                      <button key={c} className="st-ipa-btn" onClick={() => void sayPad(c)} title={`Say ${padVowel}${c}${padVowel}`}>
                        {c}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          </section>
        </aside>
      </main>
    </div>
  );
}
