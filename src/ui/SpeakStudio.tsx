/**
 * MYOCODE // CODE AUDIO (声音即代码)
 * Precision bio-acoustic speech studio fusing @crzytooth dark-room CT anatomy with
 * live oscilloscope, 14-segment acoustic VU meter, custom hairline glowing-ring controls,
 * and a syntax-highlighted live `myocode.ts` Code Audio terminal.
 */
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import "./speakStudio.css";
import { useStore } from "./store.ts";
import { engine } from "../audio/AudioEngine.ts";
import { presetOf, PRESETS, speakingF0 } from "./body.ts";
import type { BodyName } from "../worklet/protocol.ts";
import {
  CLONED_VOICE_PRESETS,
  addCustomVoicePreset,
  cloneVoiceFromAudio,
  formatCloneDiagnostics,
  getCustomVoicePresets,
  parseVoiceProfileJson,
  removeCustomVoicePreset,
  subscribeCustomVoices,
  voicePresetById,
  type VoicePresetItem,
} from "./voicePresets.ts";
import { BodyPad } from "./components/BodyPad.tsx";
import { AnatomyView } from "./components/AnatomyView.tsx";
import { ScoreView } from "./components/ScoreView.tsx";
import { TubeView } from "./components/TubeView.tsx";
import { Stroboscope } from "./components/Stroboscope.tsx";
import { speechInfo, speechSlots, speechWords } from "./components/SpeakPanel.tsx";
import {
  currentPlan,
  DEFAULT_PLANNER_TUNING,
  LEGACY_TUNING,
  onPlan,
  preloadEnglishDict,
  READING_RATE,
  speakingNow,
  speakPhrases,
  speakText,
  spokenDefaultsFor,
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
const LED_COUNT = 14;

/** Live glowing coral waveform oscilloscope reading real-time audio from `engine.analyserScope`. */
function LiveWaveCanvas({ color }: { color: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d")!;
    const buf = new Float32Array(1024);
    let raf = 0;
    let phase = 0;
    const draw = (now: number) => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = Math.max(1, Math.round(rect.width * dpr));
      const ch = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const w = rect.width, h = rect.height;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // Faint zero-crossing gridline
      ctx.strokeStyle = "rgba(255, 107, 129, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const analyser = engine.analyserScope;
      let rms = 0;
      if (analyser) {
        analyser.getFloatTimeDomainData(buf);
        for (let i = 0; i < 512; i++) rms += buf[i] * buf[i];
        rms = Math.sqrt(rms / 512);
      }

      ctx.strokeStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = rms > 0.004 ? 8 : 3;
      ctx.lineWidth = 1.6;
      ctx.beginPath();

      if (analyser && rms > 0.003) {
        // Trigger on rising zero-crossing for a rock-steady oscilloscope lock
        let start = 0;
        for (let i = 1; i < 512; i++) {
          if (buf[i - 1] <= 0 && buf[i] > 0) {
            start = i;
            break;
          }
        }
        const span = 320;
        const gain = Math.min(2.6, 0.44 / Math.max(0.08, rms));
        for (let i = 0; i < span; i++) {
          const x = (i / (span - 1)) * w;
          const y = h * 0.5 - Math.max(-0.92, Math.min(0.92, buf[start + i] * gain)) * (h * 0.44);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
      } else {
        // Gentle resting biological carrier pulse when idle
        phase = now * 0.0022;
        const steps = 90;
        for (let i = 0; i <= steps; i++) {
          const u = i / steps;
          const env = Math.sin(u * Math.PI);
          const y = h * 0.5 + Math.sin(u * Math.PI * 10 - phase) * env * 2.2;
          if (i === 0) ctx.moveTo(u * w, y);
          else ctx.lineTo(u * w, y);
        }
      }
      ctx.stroke();

      // Glowing leading dot at the right edge (echoing @crzytooth waveform trace!)
      ctx.shadowBlur = 10;
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(w - 2, h * 0.5, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [color]);

  return <canvas ref={ref} className="st-wave-canvas" aria-label="Live audio waveform oscilloscope" />;
}

interface VarSliderProps {
  label: string;
  title: string;
  value: number;
  defaultVal: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (v: number) => void;
}

function VarSlider({ label, title, value, defaultVal, min, max, step, display, onChange }: VarSliderProps) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  const defPct = Math.max(0, Math.min(100, ((defaultVal - min) / (max - min)) * 100));
  const modified = Math.abs(value - defaultVal) > step * 1.5;
  return (
    <label
      className={`st-var${modified ? " modified" : ""}`}
      title={`${title} (double-click to reset)`}
      onDoubleClick={() => onChange(defaultVal)}
    >
      <span className="st-var-name">{label}</span>
      <span className="st-var-track">
        <span className="st-var-notch" style={{ left: `${defPct}%` }} />
        <input
          className="st-slider"
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          style={{ "--pct": `${pct}%` } as React.CSSProperties}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </span>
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

  const { text, ipa, lang, rate, spokenProfile, voicePresetId, tuning, accent, phraseTaper, edit, setSpokenProfile, setVoicePreset, setTuning, setPlanner, resetTuning } = useSpeech();

  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState({ speaking: false, rms: 0, f0: 0, voicing: 0, clock: 0, load: 0 });
  const [trans, setTrans] = useState(currentPlan()?.transcription ?? "");
  const [tags, setTags] = useState<string[]>([]);
  const [customVoices, setCustomVoices] = useState<readonly VoicePresetItem[]>(() => getCustomVoicePresets());
  const [cloneOpen, setCloneOpen] = useState(false);
  const [cloneBusy, setCloneBusy] = useState(false);
  const [cloneMode, setCloneMode] = useState<"fast" | "refine">("fast");
  const [cloneSex, setCloneSex] = useState<"auto" | "female" | "male">("auto");
  const [cloneStatus, setCloneStatus] = useState<string>("");
  const [cloneMeta, setCloneMeta] = useState<{ id: string; durationSec: number; elapsedSec: number } | null>(null);
  const [cloneErr, setCloneErr] = useState<string>("");
  const [cloneDrag, setCloneDrag] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recRef = useRef<{ recorder: MediaRecorder; stream: MediaStream; chunks: Blob[]; timer: number; t0: number } | null>(null);

  useEffect(() => subscribeCustomVoices(() => setCustomVoices(getCustomVoicePresets())), []);
  useEffect(() => () => {
    const r = recRef.current;
    if (r) {
      window.clearInterval(r.timer);
      r.stream.getTracks().forEach((t) => t.stop());
      recRef.current = null;
    }
  }, []);
  // Default to `code` so "MYOCODE · 声音即代码" shines immediately right beside the 3D wet CT anatomy!
  const [monitor, setMonitor] = useState<"code" | "score" | "airway" | "ipa">("code");
  const [padVowel, setPadVowel] = useState("ɑ");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    preloadEnglishDict();
    edit({ text: EXAMPLES.en[0], ipa: false, lang: "en", rate: READING_RATE });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Poll live telemetry at 20 Hz for smooth VU LED bar, F0 readout & voice clock
  useEffect(() => {
    const id = setInterval(() => {
      const t = engine.latest?.t;
      setLive({
        speaking: speakingNow(),
        rms: t ? t.outRms : 0,
        f0: t ? t.f0 : 0,
        voicing: t ? t.voicing : 0,
        clock: t ? t.clock : 0,
        load: engine.load,
      });
    }, 50);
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
  const baseTuning = useMemo(() => (spokenProfile ? spokenDefaultsFor(body) : LEGACY_TUNING), [spokenProfile, body]);
  const baseAccent = spokenProfile ? DEFAULT_PLANNER_TUNING.accent : 0.14;
  const baseTaper = spokenProfile ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0;

  const profileTag =
    voicePresetId === "default" ? (spokenProfile ? "spoken_en" : "legacy") : `spoken_en:${voicePresetId}`;

  const plainCode = useMemo(() => {
    return [
      `// MYOCODE · Code Audio Model (声音即代码)`,
      `const voice = airway({ body: "${bodyKey}", profile: "${profileTag}", f0: ${Math.round(f0)}, rate: ${rate.toFixed(2)} });`,
      `voice.glottis({ chink: ${tuning.chinkScale.toFixed(2)}, oqOffset: ${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}, pToF0: ${tuning.f0PerCm.toFixed(2)}, sheen: ${tuning.sheenScale.toFixed(2)} });`,
      `voice.tract({ zeta: ${tuning.articZeta.toFixed(2)}, lipRad: ${tuning.lipRad.toFixed(2)}, wallDamp: ${tuning.wallDamping.toFixed(2)}, turb: ${tuning.turbScale.toFixed(2)} });`,
      `voice.prosody({ accent: ${accent.toFixed(2)}, endTaper: ${phraseTaper.toFixed(3)}, endRough: ${tuning.phraseRough.toFixed(2)} });`,
      `voice.speak(${JSON.stringify(text)}, { lang: "${ipa ? "ipa" : lang}" });`,
    ].join("\n");
  }, [bodyKey, profileTag, f0, rate, tuning, accent, phraseTaper, text, ipa, lang]);

  const pickVoicePreset = (id: string) => {
    if (id === "default") {
      setVoicePreset("default");
      setSource({ f0: speakingF0(body) });
      setPlanner({ accent: baseAccent });
      return;
    }
    const preset = voicePresetById(id);
    if (!preset) return;
    setBody(PRESETS[preset.body]);
    setVoicePreset(preset.id);
    setSource({ f0: preset.f0Hz });
    setPlanner({ accent: preset.accent });
    if (started) engine.setVoiceProfile(preset.profile);
  };

  const activeCustomPreset = useMemo(
    () => customVoices.find((p) => p.id === voicePresetId),
    [customVoices, voicePresetId],
  );
  const activePresetItem = useMemo(
    () => (voicePresetId !== "default" ? voicePresetById(voicePresetId) : undefined),
    [voicePresetId, customVoices],
  );
  const activeCloneDiag = useMemo(() => {
    if (!activePresetItem) return "";
    const meta = cloneMeta && cloneMeta.id === activePresetItem.id ? cloneMeta : undefined;
    return formatCloneDiagnostics(activePresetItem, meta);
  }, [activePresetItem, cloneMeta]);

  const handleCloneBlob = async (blob: Blob, filename: string) => {
    setCloneErr("");
    if (filename.toLowerCase().endsWith(".json")) {
      try {
        const textJson = await blob.text();
        const preset = addCustomVoicePreset(parseVoiceProfileJson(textJson, filename));
        pickVoicePreset(preset.id);
        setCloneStatus(`Imported ${preset.label}`);
      } catch (e) {
        setCloneErr(e instanceof Error ? e.message : "Failed to import JSON");
      }
      return;
    }
    setCloneBusy(true);
    setCloneStatus(`Cloning ${filename} (${cloneMode === "refine" ? "refine ~20s" : "fast ~2s"})…`);
    try {
      const res = await cloneVoiceFromAudio(blob, { filename, mode: cloneMode, sex: cloneSex });
      const saved = addCustomVoicePreset(res.preset);
      pickVoicePreset(saved.id);
      setCloneMeta({ id: saved.id, durationSec: res.durationSec, elapsedSec: res.elapsedSec });
      setCloneStatus(`Cloned ${saved.label} · ${res.durationSec.toFixed(1)}s audio in ${res.elapsedSec.toFixed(1)}s`);
    } catch (e) {
      setCloneStatus("");
      setCloneErr(e instanceof Error ? e.message : "Voice cloning failed");
    } finally {
      setCloneBusy(false);
    }
  };

  const toggleMicRecord = async () => {
    if (recording && recRef.current) {
      recRef.current.recorder.stop();
      return;
    }
    setCloneErr("");
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setCloneErr("Microphone recording is not supported in this browser; upload an audio file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
      const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      const chunks: Blob[] = [];
      const t0 = performance.now();
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = () => {
        const cur = recRef.current;
        if (cur) {
          window.clearInterval(cur.timer);
          cur.stream.getTracks().forEach((t) => t.stop());
          recRef.current = null;
        }
        setRecording(false);
        setRecSec(0);
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        const ext = (recorder.mimeType || "").includes("ogg") ? "ogg" : "webm";
        if (blob.size > 0) void handleCloneBlob(blob, `mic_${Math.round(Date.now() / 1000) % 10000}.${ext}`);
      };
      const timer = window.setInterval(() => setRecSec((performance.now() - t0) / 1000), 100);
      recRef.current = { recorder, stream, chunks, timer, t0 };
      setRecording(true);
      setRecSec(0);
      setCloneStatus("Recording… speak 3–10 s then press Stop");
      recorder.start();
    } catch (e) {
      setCloneErr(e instanceof Error ? e.message : "Microphone permission denied");
    }
  };

  const exportActiveCustom = () => {
    if (!activeCustomPreset) return;
    const blob = new Blob([JSON.stringify(activeCustomPreset.profile, null, 2) + "\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeCustomPreset.id}.voice.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const deleteActiveCustom = () => {
    if (!activeCustomPreset) return;
    removeCustomVoicePreset(activeCustomPreset.id);
    pickVoicePreset("default");
    setCloneStatus("Removed custom voice");
  };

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

  const toggleSpeak = () => (live.speaking ? stopSpeaking() : void speak());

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
  const activeF0 = live.voicing > 0.25 && live.f0 > 30 ? live.f0 : f0;
  const litLeds = Math.min(LED_COUNT, Math.round(Math.pow(Math.min(1, live.rms * 4.2), 0.65) * LED_COUNT));
  const ratePct = ((rate - 0.5) / (1.8 - 0.5)) * 100;

  return (
    <div className={`studio${realistic ? " style-realistic" : " is-vector"}`}>
      {/* ---- Editorial Bio-Telemetry Top Header */}
      <header className="st-bar">
        <div className="st-brand">
          <div className="st-brand-top">
            <span className="st-title">
              MYOCODE<span className="st-title-slash">//</span>
              <span className="st-title-accent">CODE AUDIO</span>
            </span>
          </div>
          <div className="st-brand-sub">
            <strong>声音即代码</strong>
            <span>·</span>
            <span>biomimetic airway synthesis</span>
          </div>
        </div>

        {/* Center: Live F0 readout + 14-segment glowing LED meter + Voice Body */}
        <div className="st-meter-strip">
          <div className="st-readout-block">
            <span className="st-readout-cap">PITCH F0</span>
            <span className="st-readout-num">{String(Math.round(activeF0)).padStart(3, "0")} Hz</span>
          </div>
          <div className="st-led-bar" aria-label="Live acoustic output meter">
            {Array.from({ length: LED_COUNT }, (_, i) => (
              <span key={i} className={`st-led${i < litLeds ? " lit" : ""}${i >= LED_COUNT - 3 ? " peak" : ""}`} />
            ))}
          </div>
          <div className="st-body-group" role="group" aria-label="Voice body">
            {(["male", "female", "child"] as BodyName[]).map((b) => (
              <button key={b} className={`st-pill${bodyKey === b ? " on" : ""}`} onClick={() => setBody(PRESETS[b])}>
                {b}
              </button>
            ))}
            <BodyPad />
          </div>
        </div>

        {/* Right: LIVE status + Voice Clock + Volume */}
        <div className="st-right-bar">
          <div className="st-live-meta">
            <span className={`st-live-row${live.speaking ? " on" : ""}`}>
              <span className="st-dot" />
              {live.speaking ? "LIVE" : started ? `READY · ${Math.round(live.load * 100)}%` : "IDLE"}
            </span>
            <span className="st-clock">{live.clock.toFixed(2)} s · 48 kHz</span>
          </div>
          <label className="st-vol">
            <span>Vol</span>
            <input
              className="st-slider"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={volume}
              style={{ "--pct": `${volume * 100}%` } as React.CSSProperties}
              onChange={(e) => setVolume(Number(e.target.value))}
            />
          </label>
        </div>
      </header>

      {/* ---- Main 2-Column Cinema Stage & Bio-Code Instrument Rack */}
      <main className="st-main">
        {/* Left: Full-bleed 3D Real CT Anatomy + Translucent Throat & Clean Stage Toolbar */}
        <section className="st-stage" aria-label="Live 3D vocal anatomy">
          <div className="st-stage-toolbar">
            <span className="st-stage-meta">ANATOMY IN MOTION · CT MESH + TRANSLUCENT TRACT</span>
            <div className="st-pills" role="group" aria-label="Anatomy view options">
              <button
                className={`st-pill${realistic ? " on" : ""}`}
                onClick={() => setView(realistic ? { style: "vector" } : { style: "realistic", threeD: true })}
                title="Toggle Realistic BodyParts3D CT style vs classic Vector wireframe"
              >
                {realistic ? "Realistic" : "Vector"}
              </button>
              <button className={`st-pill${view.threeD ? " on" : ""}`} onClick={() => setView({ threeD: !view.threeD })}>
                3D
              </button>
              {realistic && view.threeD && (
                <button className={`st-pill${view.throat ? " on" : ""}`} onClick={() => setView({ throat: !view.throat })} title="Translucent throat, pharynx, palate, teeth & lips">
                  Throat
                </button>
              )}
              {view.threeD && (
                <>
                  <button
                    className={`st-pill emerald${view.partsMap !== "off" ? " on" : ""}`}
                    onClick={() => setView({ partsMap: view.partsMap === "off" ? "all" : "off" })}
                    title="Annotate New (emerald) vs Old (blue) physical anatomical parts on the 3D model"
                  >
                    新旧部位
                  </button>
                  {view.partsMap !== "off" && (
                    <>
                      <button
                        className={`st-pill emerald${view.partsMap === "all" ? " on" : ""}`}
                        onClick={() => setView({ partsMap: "all" })}
                        title="Show both New/Upgraded and Old baseline parts"
                      >
                        全部
                      </button>
                      <button
                        className={`st-pill emerald${view.partsMap === "new" ? " on" : ""}`}
                        onClick={() => setView({ partsMap: "new" })}
                        title="Highlight only New / Upgraded Spoken-EN physical parts"
                      >
                        新
                      </button>
                      <button
                        className={`st-pill sky${view.partsMap === "old" ? " on" : ""}`}
                        onClick={() => setView({ partsMap: "old" })}
                        title="Highlight only Old baseline constructor parts"
                      >
                        旧
                      </button>
                    </>
                  )}
                </>
              )}
              <button className={`st-pill violet${view.handles ? " on" : ""}`} onClick={() => setView({ handles: !view.handles })} title="Interactive draggable organ handles">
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
          </div>

          <div className="st-stage-viewport">
            <Suspense fallback={null}>
              <Face slots={speechSlots} info={speechInfo} overlay={speechWords} />
            </Suspense>
            {realistic && view.threeD && (
              <span className="st-stage-credit">Drag handles · Orbit space · BodyParts3D CC BY-SA</span>
            )}
          </div>
        </section>

        {/* Right: Precision Bio-Code Instrument Rack */}
        <aside className="st-console">
          {/* 1. Live Oscilloscope + Utterance Deck */}
          <section className="st-card st-frame" aria-label="Speak utterance">
            <div className="st-card-head">
              <span className="st-card-title">Speech Synthesizer</span>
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
              {/* Live glowing waveform strip */}
              <div className="st-wave-strip">
                <div className="st-wave-stats">
                  <span className="st-wave-hz">{activeF0.toFixed(1)} Hz</span>
                  <span className="st-wave-sub">{(1000 / Math.max(40, activeF0)).toFixed(1)} ms / cycle</span>
                </div>
                <LiveWaveCanvas color={realistic ? "#ff6b81" : "#4fb6f2"} />
              </div>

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
                <button className={`st-speak-btn${live.speaking ? " playing" : ""}`} onClick={toggleSpeak}>
                  {busy ? "Preparing…" : live.speaking ? "■ Stop" : "▶ Speak"}
                </button>
                <select
                  className="st-select"
                  aria-label="Voice preset"
                  value={voicePresetId}
                  onChange={(e) => pickVoicePreset(e.target.value)}
                >
                  <option value="default">Voice: Default</option>
                  {customVoices.length > 0 && (
                    <optgroup label="Custom Cloned">
                      {customVoices.map((p) => (
                        <option key={p.id} value={p.id}>
                          ★ {p.label}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label="Built-in Clones">
                    {CLONED_VOICE_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </optgroup>
                </select>
                <button
                  type="button"
                  className={`st-clone-toggle${cloneOpen ? " active" : ""}`}
                  onClick={() => setCloneOpen((v) => !v)}
                  title="Clone a speaker timbre from a reference audio file or microphone"
                >
                  {cloneBusy ? "Cloning…" : "+ Clone"}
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
                  <input
                    className="st-slider"
                    type="range"
                    min={0.5}
                    max={1.8}
                    step={0.01}
                    value={rate}
                    style={{ "--pct": `${ratePct}%` } as React.CSSProperties}
                    onChange={(e) => edit({ rate: Number(e.target.value) })}
                  />
                  <span className="st-rate-val">{rate.toFixed(2)}×</span>
                </label>
              </div>

              {cloneOpen && (
                <div
                  className={`st-clone-bar${cloneDrag ? " drag" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setCloneDrag(true);
                  }}
                  onDragLeave={() => setCloneDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setCloneDrag(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f && !cloneBusy) void handleCloneBlob(f, f.name);
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm,.json"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (f) void handleCloneBlob(f, f.name);
                    }}
                  />
                  <div className="st-clone-row">
                    <button
                      type="button"
                      className="st-clone-btn primary"
                      disabled={cloneBusy || recording}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      Upload Audio
                    </button>
                    <button
                      type="button"
                      className={`st-clone-btn${recording ? " rec" : ""}`}
                      disabled={cloneBusy}
                      onClick={() => void toggleMicRecord()}
                    >
                      {recording ? `■ Stop (${recSec.toFixed(1)}s)` : "● Mic"}
                    </button>
                    <select
                      className="st-select st-clone-sel"
                      aria-label="Clone speed mode"
                      value={cloneMode}
                      disabled={cloneBusy}
                      onChange={(e) => setCloneMode(e.target.value as "fast" | "refine")}
                    >
                      <option value="fast">Fast (~2s)</option>
                      <option value="refine">Refine (~20s)</option>
                    </select>
                    <select
                      className="st-select st-clone-sel"
                      aria-label="Speaker sex hint"
                      value={cloneSex}
                      disabled={cloneBusy}
                      onChange={(e) => setCloneSex(e.target.value as "auto" | "female" | "male")}
                    >
                      <option value="auto">Sex: Auto</option>
                      <option value="female">Female</option>
                      <option value="male">Male</option>
                    </select>
                    {activeCustomPreset && (
                      <>
                        <button type="button" className="st-clone-btn" onClick={exportActiveCustom} title="Download .voice.json">
                          ↓ JSON
                        </button>
                        <button type="button" className="st-clone-btn danger" onClick={deleteActiveCustom} title="Remove custom voice">
                          ×
                        </button>
                      </>
                    )}
                  </div>
                  <div className={`st-clone-msg${cloneErr ? " err" : ""}`} aria-live="polite">
                    {cloneErr || cloneStatus || "Upload / drop 2–15 s speech audio (WAV/MP3/M4A/WebM) or .voice.json — 100% pure-physical parameter inversion."}
                  </div>
                  {activeCloneDiag && !cloneErr && (
                    <div className="st-clone-diag" aria-live="polite">
                      {activeCloneDiag}
                    </div>
                  )}
                </div>
              )}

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

          {/* 2. All 12 New Physics & Speech Engine Variables (Custom Hairline Sliders + Baseline Notches) */}
          <section className="st-card st-frame" aria-label="Speech engine variables">
            <div className="st-card-head">
              <span className="st-card-title">Airway Physics · Variables</span>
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
                  <div className="st-var-group-label">01 · Glottis &amp; Source</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Chink"
                      title="Posterior glottal chink scale (0.00 sealed in Spoken EN)"
                      value={tuning.chinkScale}
                      defaultVal={baseTuning.chinkScale}
                      min={0}
                      max={1.5}
                      step={0.01}
                      display={`${tuning.chinkScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ chinkScale: v })}
                    />
                    <VarSlider
                      label="OQ offset"
                      title="Holmberg modal open-quotient offset (-0.10 male / -0.08 female)"
                      value={tuning.oqOffset}
                      defaultVal={baseTuning.oqOffset}
                      min={-0.15}
                      max={0.2}
                      step={0.01}
                      display={`${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}`}
                      onChange={(v) => setTuning({ oqOffset: v })}
                    />
                    <VarSlider
                      label="P→F0"
                      title="Titze passive subglottal-pressure → F0 coupling (st/cmH₂O)"
                      value={tuning.f0PerCm}
                      defaultVal={baseTuning.f0PerCm}
                      min={0}
                      max={1.2}
                      step={0.01}
                      display={`${tuning.f0PerCm.toFixed(2)} st`}
                      onChange={(v) => setTuning({ f0PerCm: v })}
                    />
                    <VarSlider
                      label="Sheen"
                      title="Closed-phase 1.5–4.5 kHz glottal sheen multiplier"
                      value={tuning.sheenScale}
                      defaultVal={baseTuning.sheenScale}
                      min={0}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.sheenScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ sheenScale: v })}
                    />
                  </div>
                </div>

                <div className="st-var-group">
                  <div className="st-var-group-label">02 · Tract, Walls &amp; Turbulence</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Damping ζ"
                      title="Articulator damping ratio ζ (1.15 overdamped in Spoken EN)"
                      value={tuning.articZeta}
                      defaultVal={baseTuning.articZeta}
                      min={0.8}
                      max={1.5}
                      step={0.01}
                      display={`${tuning.articZeta.toFixed(2)} ζ`}
                      onChange={(v) => setTuning({ articZeta: v })}
                    />
                    <VarSlider
                      label="Lip rad"
                      title="Flanagan lip radiation aperture scale (1.50× in Spoken EN)"
                      value={tuning.lipRad}
                      defaultVal={baseTuning.lipRad}
                      min={0.8}
                      max={2.2}
                      step={0.02}
                      display={`${tuning.lipRad.toFixed(2)}×`}
                      onChange={(v) => setTuning({ lipRad: v })}
                    />
                    <VarSlider
                      label="Wall damp"
                      title="Ishizaka neck (2320) & tensed cheek (1060) wall resistance scale"
                      value={tuning.wallDamping}
                      defaultVal={baseTuning.wallDamping}
                      min={0.4}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.wallDamping.toFixed(2)}×`}
                      onChange={(v) => setTuning({ wallDamping: v })}
                    />
                    <VarSlider
                      label="Turbulence"
                      title="Spoken-English frication & glottal jet turbulence gain scale"
                      value={tuning.turbScale}
                      defaultVal={baseTuning.turbScale}
                      min={0.3}
                      max={2.0}
                      step={0.02}
                      display={`${tuning.turbScale.toFixed(2)}×`}
                      onChange={(v) => setTuning({ turbScale: v })}
                    />
                  </div>
                </div>

                <div className="st-var-group">
                  <div className="st-var-group-label">03 · Prosody &amp; Phrase Dynamics</div>
                  <div className="st-var-grid">
                    <VarSlider
                      label="Pitch F0"
                      title="Speaking register baseline pitch (Hz)"
                      value={f0}
                      defaultVal={bodyKey === "female" ? 168 : bodyKey === "child" ? 235 : 85}
                      min={55}
                      max={340}
                      step={1}
                      display={`${Math.round(f0)} Hz`}
                      onChange={(v) => setSource({ f0: v })}
                    />
                    <VarSlider
                      label="Accent"
                      title="Stressed-syllable pitch excursion (22% default)"
                      value={accent}
                      defaultVal={baseAccent}
                      min={0}
                      max={0.45}
                      step={0.01}
                      display={`${Math.round(accent * 100)}%`}
                      onChange={(v) => setPlanner({ accent: v })}
                    />
                    <VarSlider
                      label="End taper"
                      title="Phrase-final breathy taper glottal abduction (mm²)"
                      value={phraseTaper}
                      defaultVal={baseTaper}
                      min={0}
                      max={0.06}
                      step={0.001}
                      display={`${Math.round(phraseTaper * 1000)} mm²`}
                      onChange={(v) => setPlanner({ phraseTaper: v })}
                    />
                    <VarSlider
                      label="End rough"
                      title="Phrase-final roughness ramp over last quarter (%)"
                      value={tuning.phraseRough}
                      defaultVal={baseTuning.phraseRough}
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

          {/* 3. Live `myocode.ts` Code Audio Terminal & Diagnostics Deck */}
          <section className="st-card st-frame st-monitor" aria-label="Live code audio and diagnostics">
            <div className="st-card-head">
              <span className="st-card-title violet">Code Audio · 声音即代码</span>
              <div className="st-pills">
                <button className={`st-pill violet${monitor === "code" ? " on" : ""}`} onClick={() => setMonitor("code")}>
                  myocode.ts
                </button>
                <button className={`st-pill${monitor === "score" ? " on" : ""}`} onClick={() => setMonitor("score")}>
                  Score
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
              {monitor === "code" && (
                <div className="st-code-wrap">
                  <div className="st-code-bar">
                    <span>myocode.ts · live compiled airway spec</span>
                    <button
                      className="st-pill violet"
                      onClick={() => {
                        void navigator.clipboard?.writeText(plainCode);
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1200);
                      }}
                    >
                      {copied ? "Copied" : "Copy"}
                    </button>
                  </div>
                  <div className="st-code-lines" role="region" aria-label="Live MYOCODE audio code">
                    <div className="st-code-line">
                      <span className="st-ln">01</span>
                      <span className="tok-cm">{"// MYOCODE · Code Audio Model (声音即代码)"}</span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">02</span>
                      <span>
                        <span className="tok-kw">const</span> voice <span className="tok-punc">=</span> <span className="tok-fn">airway</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">body</span>: <span className="tok-str">"{bodyKey}"</span>,{" "}
                        <span className="tok-key">profile</span>: <span className="tok-str">"{profileTag}"</span>,{" "}
                        <span className="tok-key">f0</span>: <span className="tok-num">{Math.round(f0)}</span>, <span className="tok-key">rate</span>:{" "}
                        <span className="tok-num">{rate.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">03</span>
                      <span>
                        voice.<span className="tok-fn">glottis</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">chink</span>: <span className="tok-num">{tuning.chinkScale.toFixed(2)}</span>,{" "}
                        <span className="tok-key">oq</span>: <span className="tok-num">{`${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}`}</span>,{" "}
                        <span className="tok-key">pToF0</span>: <span className="tok-num">{tuning.f0PerCm.toFixed(2)}</span>,{" "}
                        <span className="tok-key">sheen</span>: <span className="tok-num">{tuning.sheenScale.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">04</span>
                      <span>
                        voice.<span className="tok-fn">tract</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">zeta</span>: <span className="tok-num">{tuning.articZeta.toFixed(2)}</span>,{" "}
                        <span className="tok-key">lipRad</span>: <span className="tok-num">{tuning.lipRad.toFixed(2)}</span>,{" "}
                        <span className="tok-key">wallDamp</span>: <span className="tok-num">{tuning.wallDamping.toFixed(2)}</span>,{" "}
                        <span className="tok-key">turb</span>: <span className="tok-num">{tuning.turbScale.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">05</span>
                      <span>
                        voice.<span className="tok-fn">prosody</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">accent</span>: <span className="tok-num">{accent.toFixed(2)}</span>,{" "}
                        <span className="tok-key">endTaper</span>: <span className="tok-num">{phraseTaper.toFixed(3)}</span>,{" "}
                        <span className="tok-key">endRough</span>: <span className="tok-num">{tuning.phraseRough.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">06</span>
                      <span>
                        voice.<span className="tok-fn">speak</span>
                        <span className="tok-punc">(</span>
                        <span className="tok-str">{JSON.stringify(text)}</span>, <span className="tok-punc">{"{"}</span> <span className="tok-key">lang</span>:{" "}
                        <span className="tok-str">"{ipa ? "ipa" : lang}"</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                  </div>
                </div>
              )}
              {monitor === "score" && (
                <div className="st-monitor-canvas">
                  <ScoreView />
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
