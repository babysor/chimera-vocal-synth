/**
 * Animal Voice & Call Clone Studio (Dog/`wolf`, Cat/`cat`, Songbird/`songbird`) with an
 * interactive SVG visual timeline curve editor (Pitch / Gate / Articulation) and live physical
 * body/timbre sculpting.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { engine } from "../../audio/AudioEngine.ts";
import { creatureById } from "../../wasm/engine.ts";
import type { CallKey, CreatureBodyProfile } from "../../wasm/types.ts";
import { useLiveCreature } from "../creatureLive.ts";
import { useUiLang, type UiLang } from "../i18n.ts";
import { useStore } from "../store.ts";
import {
  CLONE_SPECIES_IDS,
  CREATURE_EQ_BANDS_HZ,
  defaultCreatureBody,
  extractAnimalClone,
  isCloneSpecies,
  speciesTimelineMeta,
  type CloneSpeciesId,
} from "../creatureCloneDsp.ts";
import {
  deleteCreatureClone,
  listCreatureClones,
  saveCreatureClone,
  type CreatureClonePack,
} from "../creatureCloneStore.ts";

type TrackKey = "pitch" | "gate" | "primary" | "secondary";

interface CloneUiCopy {
  title: string;
  subtitle: string;
  species: Record<CloneSpeciesId, { label: string; emoji: string }>;
  uploadBtn: string;
  recordBtn: string;
  stopRecBtn: string;
  templateBtn: string;
  namePlaceholder: string;
  analyzing: string;
  defaultBody: string;
  activeBodyBadge: string;
  playClone: string;
  stop: string;
  transposeLabel: string;
  timelineTitle: string;
  timelineHint: string;
  addHint: string;
  deletePoint: string;
  curveLabel: string;
  tracks: { pitch: string; gate: string; mouth: string; gape: string; rough: string; vowel: string; drive: string };
  bodyTitle: string;
  tractScale: string;
  pitchScale: string;
  brightness: string;
  roughness: string;
  eqLabel: string;
  resetBody: string;
  deleteClone: string;
  exportJson: string;
  emptyHint: string;
  errDecode: string;
  errMic: string;
}

const COPY: Record<UiLang, CloneUiCopy> = {
  zh: {
    title: "动物声音克隆（狗 · 猫 · 鸟）",
    subtitle: "上传或录制 1–5 秒叫声，同时提取个体声道音色（可弹键盘）与可编辑叫声曲线",
    species: {
      wolf: { label: "狗 / 犬科", emoji: "🐶" },
      cat: { label: "猫", emoji: "🐱" },
      songbird: { label: "鸣禽 / 鸟", emoji: "🐦" },
    },
    uploadBtn: "上传音频",
    recordBtn: "麦克风录制",
    stopRecBtn: "停止录制",
    templateBtn: "从内置叫声新建",
    namePlaceholder: "克隆名称（可选）",
    analyzing: "正在分析音色与曲线…",
    defaultBody: "默认声道",
    activeBodyBadge: "个体音色已生效（键盘/内置叫声同步）",
    playClone: "播放克隆叫声",
    stop: "停止",
    transposeLabel: "移调试听",
    timelineTitle: "可视化叫声曲线编辑器",
    timelineHint: "拖动控制点改时间与数值 · 双击空白处加点 · 选中点可切换曲线或删除",
    addHint: "双击空白加点",
    deletePoint: "删点",
    curveLabel: "曲线",
    tracks: {
      pitch: "音高 Pitch",
      gate: "气息 Gate",
      mouth: "张嘴 Mouth",
      gape: "喙开度 Gape",
      rough: "粗糙 Rough",
      vowel: "元音 Vowel",
      drive: "张力 Drive",
    },
    bodyTitle: "个体物理声道微调（实时生效）",
    tractScale: "体型 / 声道长度",
    pitchScale: "音域中心",
    brightness: "明亮度",
    roughness: "沙哑 / 粗糙度",
    eqLabel: "6 段个体共鸣残差 (±5 dB)",
    resetBody: "重置音色",
    deleteClone: "删除克隆",
    exportJson: "导出 JSON",
    emptyHint: "支持 WAV / MP3 / M4A / OGG 或直接录音，也可先点“从内置叫声新建”体验曲线编辑。",
    errDecode: "音频解码失败，请换一个常见音频文件重试。",
    errMic: "无法访问麦克风，请检查浏览器权限。",
  },
  en: {
    title: "Animal Voice Clone (Dog · Cat · Bird)",
    subtitle: "Upload or record 1–5 s to extract both playable body timbre and an editable call curve",
    species: {
      wolf: { label: "Dog / Canine", emoji: "🐶" },
      cat: { label: "Cat", emoji: "🐱" },
      songbird: { label: "Songbird", emoji: "🐦" },
    },
    uploadBtn: "Upload Audio",
    recordBtn: "Record Mic",
    stopRecBtn: "Stop Rec",
    templateBtn: "New from Built-in",
    namePlaceholder: "Clone name (optional)",
    analyzing: "Analyzing timbre & contour…",
    defaultBody: "Default Body",
    activeBodyBadge: "Cloned body active on keys & built-in calls",
    playClone: "Play Cloned Call",
    stop: "Stop",
    transposeLabel: "Transpose",
    timelineTitle: "Visual Call Curve Editor",
    timelineHint: "Drag dots to edit time & value · Double-click to add point · Select point to change curve or delete",
    addHint: "Double-click to add",
    deletePoint: "Delete pt",
    curveLabel: "Curve",
    tracks: {
      pitch: "Pitch",
      gate: "Gate",
      mouth: "Mouth",
      gape: "Gape",
      rough: "Rough",
      vowel: "Vowel",
      drive: "Drive",
    },
    bodyTitle: "Individual Body Sculpting (Live)",
    tractScale: "Body / Tract Size",
    pitchScale: "Pitch Register",
    brightness: "Brightness",
    roughness: "Roughness",
    eqLabel: "6-Band Timbre Residual (±5 dB)",
    resetBody: "Reset Body",
    deleteClone: "Delete Clone",
    exportJson: "Export JSON",
    emptyHint: "Upload WAV/MP3/M4A/OGG or record via mic — or click New from Built-in to test the curve editor right away.",
    errDecode: "Could not decode this audio file. Try WAV/MP3/M4A/OGG.",
    errMic: "Microphone unavailable. Check browser permissions.",
  },
  ja: {
    title: "動物ボイスクローン（犬・猫・鳥）",
    subtitle: "1〜5秒の録音から個体声道（演奏可能）と編集可能な鳴き声カーブを同時抽出",
    species: {
      wolf: { label: "犬 / イヌ科", emoji: "🐶" },
      cat: { label: "猫", emoji: "🐱" },
      songbird: { label: "鳴禽 / 鳥", emoji: "🐦" },
    },
    uploadBtn: "音声読込",
    recordBtn: "マイク録音",
    stopRecBtn: "録音停止",
    templateBtn: "内蔵コールから作成",
    namePlaceholder: "クローン名（任意）",
    analyzing: "声道とカーブを解析中…",
    defaultBody: "標準声道",
    activeBodyBadge: "個体声道が有効（鍵盤・内蔵コールに反映）",
    playClone: "クローン鳴き声を再生",
    stop: "停止",
    transposeLabel: "移調試聴",
    timelineTitle: "鳴き声カーブエディタ",
    timelineHint: "点をドラッグで編集・空白ダブルクリックで追加・選択点のカーブ切替/削除",
    addHint: "ダブルクリックで追加",
    deletePoint: "点削除",
    curveLabel: "補間",
    tracks: {
      pitch: "音高 Pitch",
      gate: "息 Gate",
      mouth: "口開き Mouth",
      gape: "くちばし Gape",
      rough: "粗さ Rough",
      vowel: "母音 Vowel",
      drive: "ドライブ Drive",
    },
    bodyTitle: "個体声道の微調整（リアルタイム）",
    tractScale: "体格 / 声道長",
    pitchScale: "音域中心",
    brightness: "明るさ",
    roughness: "かすれ / 粗さ",
    eqLabel: "6バンド個体共鳴補正 (±5 dB)",
    resetBody: "初期化",
    deleteClone: "削除",
    exportJson: "JSON 出力",
    emptyHint: "WAV/MP3/M4A/OGG 読込やマイク録音のほか、「内蔵コールから作成」ですぐに編集を試せます。",
    errDecode: "音声をデコードできませんでした。",
    errMic: "マイクにアクセスできませんでした。",
  },
};

const TRACK_COLORS: Record<TrackKey, string> = {
  pitch: "#ff6b81",
  gate: "#34d399",
  primary: "#60a5fa",
  secondary: "#fbbf24",
};

const SVG_W = 460;
const SVG_H = 186;
const PAD_L = 44;
const PAD_R = 14;
const PAD_T = 14;
const PAD_B = 26;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function roundN(v: number, digits = 3): number {
  const p = Math.pow(10, digits);
  return Math.round(v * p) / p;
}

/** Mix an AudioBuffer to mono Float32Array. */
function audioBufferToMono(buf: AudioBuffer): Float32Array {
  const ch = buf.numberOfChannels;
  const len = buf.length;
  if (ch === 1) return buf.getChannelData(0).slice();
  const out = new Float32Array(len);
  const inv = 1 / ch;
  for (let c = 0; c < ch; c++) {
    const data = buf.getChannelData(c);
    for (let i = 0; i < len; i++) out[i] += data[i] * inv;
  }
  return out;
}

async function decodeBlobToPcm(blob: Blob): Promise<{ samples: Float32Array; sampleRate: number }> {
  const arr = await blob.arrayBuffer();
  const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arr.slice(0));
    return { samples: audioBufferToMono(decoded), sampleRate: decoded.sampleRate };
  } finally {
    await ctx.close();
  }
}

/** Build a ready-to-edit clone pack from a species' built-in call (bark / meow / flute). */
function createTemplatePack(speciesId: CloneSpeciesId, name: string): CreatureClonePack {
  const def = creatureById(speciesId);
  const preferredCall = speciesId === "wolf" ? "bark" : speciesId === "cat" ? "meow" : "chirps";
  const builtIn = def?.calls.find((c) => c.id === preferredCall) ?? def?.calls[0];
  const rawKeys = builtIn?.keys ?? [];
  const meta = speciesTimelineMeta(speciesId);
  // Ensure every key carries gate, pitch, primary & secondary so all visual tracks are draggable
  let curGate = 0;
  let curPitch = builtIn?.pitchRef ?? (speciesId === "wolf" ? 280 : speciesId === "cat" ? 640 : 2800);
  let curPrim = 0.5;
  let curSec = 0.35;
  const keys: CallKey[] = rawKeys.slice(0, 24).map((k, idx) => {
    if (k.v.gate !== undefined) curGate = k.v.gate;
    if (k.v.pitch !== undefined) curPitch = k.v.pitch;
    if (k.v[meta.primaryParam] !== undefined) curPrim = k.v[meta.primaryParam];
    if (k.v[meta.secondaryParam] !== undefined) curSec = k.v[meta.secondaryParam];
    return {
      t: roundN(k.t, 3),
      v: {
        ...k.v,
        gate: roundN(curGate, 3),
        pitch: roundN(curPitch, 1),
        [meta.primaryParam]: roundN(curPrim, 3),
        [meta.secondaryParam]: roundN(curSec, 3),
      },
      ...(k.curve ? { curve: k.curve } : idx > 0 ? { curve: "exp" as const } : {}),
    };
  });
  const dur = keys.length > 0 ? Math.max(0.2, keys[keys.length - 1].t) : 0.8;
  const id = `cc_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const body = defaultCreatureBody();
  if (speciesId === "wolf") {
    // Dog-sized template: slightly shorter muzzle & livelier register than timber wolf
    body.tractScale = 0.72;
    body.pitchScale = 1.22;
    body.brightnessDb = 1.2;
  }
  return {
    id,
    name,
    speciesId,
    createdAt: Date.now(),
    body,
    call: {
      id: `clone:${id}`,
      name,
      pitchRef: builtIn?.pitchRef ?? curPitch,
      duration: dur,
      keys,
    },
  };
}

/** Interactive SVG curve editor for a cloned animal's CallKey timeline. */
function CallTimelineEditor({
  pack,
  copy,
  onChange,
  onCommit,
}: {
  pack: CreatureClonePack;
  copy: CloneUiCopy;
  onChange: (nextKeys: CallKey[], nextDuration: number) => void;
  onCommit: (nextKeys: CallKey[], nextDuration: number) => void;
}) {
  const [activeTrack, setActiveTrack] = useState<TrackKey>("pitch");
  const [selectedIdx, setSelectedIdx] = useState<number>(1);
  const dragRef = useRef<{ idx: number; pointerId: number } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const meta = speciesTimelineMeta(pack.speciesId);
  const keys = pack.call.keys;
  const duration = Math.max(0.25, pack.call.duration, keys.length > 0 ? keys[keys.length - 1].t : 0.25);

  const safeIdx = clamp(selectedIdx, 0, Math.max(0, keys.length - 1));
  const selectedKey = keys[safeIdx];

  const paramForTrack = (track: TrackKey): string =>
    track === "pitch"
      ? "pitch"
      : track === "gate"
        ? "gate"
        : track === "primary"
          ? meta.primaryParam
          : meta.secondaryParam;

  const trackLabel = (track: TrackKey): string => {
    const key = paramForTrack(track) as keyof CloneUiCopy["tracks"];
    return copy.tracks[key] ?? key;
  };

  const getTrackVal = (k: CallKey, track: TrackKey): number => {
    const p = paramForTrack(track);
    const v = k.v[p];
    if (v !== undefined && Number.isFinite(v)) return v;
    if (track === "pitch") return pack.call.pitchRef;
    return 0;
  };

  const valToNorm = (val: number, track: TrackKey): number => {
    if (track === "pitch") {
      const lo = Math.log(meta.f0Min);
      const hi = Math.log(meta.f0Max);
      return clamp((Math.log(clamp(val, meta.f0Min, meta.f0Max)) - lo) / Math.max(1e-6, hi - lo), 0, 1);
    }
    return clamp(val, 0, 1);
  };

  const normToVal = (norm: number, track: TrackKey): number => {
    const n = clamp(norm, 0, 1);
    if (track === "pitch") {
      return roundN(meta.f0Min * Math.pow(meta.f0Max / meta.f0Min, n), 1);
    }
    return roundN(n, 3);
  };

  const tToX = (t: number) => PAD_L + (clamp(t, 0, duration) / duration) * PLOT_W;
  const yOfNorm = (norm: number) => PAD_T + (1 - clamp(norm, 0, 1)) * PLOT_H;

  const clientToPlot = (clientX: number, clientY: number): { t: number; norm: number } | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const sx = ((clientX - rect.left) / rect.width) * SVG_W;
    const sy = ((clientY - rect.top) / rect.height) * SVG_H;
    const t = clamp((sx - PAD_L) / PLOT_W, 0, 1) * duration;
    const norm = clamp(1 - (sy - PAD_T) / PLOT_H, 0, 1);
    return { t, norm };
  };

  const buildPath = (track: TrackKey): string => {
    if (keys.length === 0) return "";
    let d = "";
    for (let i = 0; i < keys.length; i++) {
      const x = tToX(keys[i].t);
      const y = yOfNorm(valToNorm(getTrackVal(keys[i], track), track));
      if (i === 0) {
        d += `M ${x.toFixed(1)} ${y.toFixed(1)}`;
      } else if (keys[i].curve === "step") {
        const prevY = yOfNorm(valToNorm(getTrackVal(keys[i - 1], track), track));
        d += ` L ${x.toFixed(1)} ${prevY.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)}`;
      } else {
        d += ` L ${x.toFixed(1)} ${y.toFixed(1)}`;
      }
    }
    return d;
  };

  const updateKeyAt = (idx: number, tNew: number, normNew: number, commit: boolean) => {
    if (idx < 0 || idx >= keys.length) return;
    const next = keys.map((k) => ({ ...k, v: { ...k.v } }));
    const minT = idx === 0 ? 0 : next[idx - 1].t + 0.015;
    const maxT = idx === keys.length - 1 ? Math.max(duration, minT + 0.05) : next[idx + 1].t - 0.015;
    const clampedT = idx === 0 ? 0 : roundN(clamp(tNew, minT, Math.max(minT, maxT)), 3);
    const param = paramForTrack(activeTrack);
    next[idx].t = clampedT;
    next[idx].v[param] = normToVal(normNew, activeTrack);
    const nextDur = Math.max(0.25, next[next.length - 1].t);
    if (commit) onCommit(next, nextDur);
    else onChange(next, nextDur);
  };

  const handleDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const pt = clientToPlot(e.clientX, e.clientY);
    if (!pt || keys.length >= 28) return;
    // Find insertion index
    let insertIdx = keys.findIndex((k) => k.t > pt.t);
    if (insertIdx <= 0) insertIdx = Math.max(1, keys.length - 1);
    const prev = keys[insertIdx - 1];
    const nextK = keys[insertIdx] ?? prev;
    const u = nextK.t > prev.t ? clamp((pt.t - prev.t) / (nextK.t - prev.t), 0, 1) : 0;
    const merged: Record<string, number> = {};
    const allKeys = new Set([...Object.keys(prev.v), ...Object.keys(nextK.v)]);
    for (const key of allKeys) {
      const a = prev.v[key] ?? nextK.v[key] ?? 0;
      const b = nextK.v[key] ?? a;
      merged[key] = roundN(a + (b - a) * u, key === "pitch" ? 1 : 3);
    }
    merged[paramForTrack(activeTrack)] = normToVal(pt.norm, activeTrack);
    const newKey: CallKey = { t: roundN(pt.t, 3), v: merged, curve: "exp" };
    const updated = [...keys.slice(0, insertIdx), newKey, ...keys.slice(insertIdx)];
    const nextDur = Math.max(0.25, updated[updated.length - 1].t);
    setSelectedIdx(insertIdx);
    onCommit(updated, nextDur);
  };

  const handleDeleteSelected = () => {
    if (keys.length <= 3 || safeIdx <= 0 || safeIdx >= keys.length - 1) return;
    const updated = keys.filter((_, i) => i !== safeIdx);
    const nextDur = Math.max(0.25, updated[updated.length - 1].t);
    setSelectedIdx(Math.max(0, safeIdx - 1));
    onCommit(updated, nextDur);
  };

  const handleCurveChange = (curve: "exp" | "lin" | "step") => {
    if (!selectedKey || safeIdx === 0) return;
    const updated = keys.map((k, i) => (i === safeIdx ? { ...k, curve } : k));
    onCommit(updated, duration);
  };

  // Y-axis ticks for the currently active track
  const yTicks = useMemo(() => {
    if (activeTrack === "pitch") {
      return [0, 0.5, 1].map((n) => ({
        y: yOfNorm(n),
        label: `${Math.round(meta.f0Min * Math.pow(meta.f0Max / meta.f0Min, n))}`,
      }));
    }
    return [0, 0.5, 1].map((n) => ({ y: yOfNorm(n), label: n.toFixed(1) }));
  }, [activeTrack, meta.f0Min, meta.f0Max]);

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((u) => ({
    x: PAD_L + u * PLOT_W,
    label: `${(u * duration).toFixed(2)}s`,
  }));

  const tracks: TrackKey[] = ["pitch", "gate", "primary", "secondary"];
  const inactiveTracks = tracks.filter((tr) => tr !== activeTrack);

  return (
    <div className="st-cc-editor">
      <div className="st-cc-editor-head">
        <span className="st-cc-editor-title">{copy.timelineTitle}</span>
        <div className="st-cc-track-tabs" role="tablist" aria-label={copy.timelineTitle}>
          {tracks.map((tr) => (
            <button
              key={tr}
              type="button"
              role="tab"
              aria-selected={activeTrack === tr}
              className={`st-cc-track-tab${activeTrack === tr ? " active" : ""}`}
              style={{ "--track-c": TRACK_COLORS[tr] } as React.CSSProperties}
              onClick={() => setActiveTrack(tr)}
            >
              <span className="st-cc-track-dot" aria-hidden="true" />
              <span>{trackLabel(tr)}</span>
            </button>
          ))}
        </div>
      </div>

      <svg
        ref={svgRef}
        className="st-cc-svg"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label={copy.timelineTitle}
        onDoubleClick={handleDoubleClick}
        onPointerMove={(e) => {
          const d = dragRef.current;
          if (!d || d.pointerId !== e.pointerId) return;
          const pt = clientToPlot(e.clientX, e.clientY);
          if (pt) updateKeyAt(d.idx, pt.t, pt.norm, false);
        }}
        onPointerUp={(e) => {
          const d = dragRef.current;
          if (!d || d.pointerId !== e.pointerId) return;
          const pt = clientToPlot(e.clientX, e.clientY);
          dragRef.current = null;
          try {
            (e.currentTarget as SVGSVGElement).releasePointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          if (pt) updateKeyAt(d.idx, pt.t, pt.norm, true);
        }}
      >
        {/* Plot backdrop */}
        <rect x={PAD_L} y={PAD_T} width={PLOT_W} height={PLOT_H} rx={6} className="st-cc-plot-bg" />

        {/* Horizontal grid + Y labels */}
        {yTicks.map((tk, i) => (
          <g key={i}>
            <line x1={PAD_L} y1={tk.y} x2={PAD_L + PLOT_W} y2={tk.y} className="st-cc-grid" />
            <text x={PAD_L - 6} y={tk.y + 4} textAnchor="end" className="st-cc-axis-txt">
              {tk.label}
            </text>
          </g>
        ))}

        {/* Vertical grid + X labels */}
        {xTicks.map((tk, i) => (
          <g key={i}>
            <line x1={tk.x} y1={PAD_T} x2={tk.x} y2={PAD_T + PLOT_H} className="st-cc-grid" />
            <text x={tk.x} y={SVG_H - 7} textAnchor="middle" className="st-cc-axis-txt">
              {tk.label}
            </text>
          </g>
        ))}

        {/* Reference waveform silhouette backdrop (when extracted from audio) */}
        {pack.call.wavePeaks && pack.call.wavePeaks.length > 0 && (
          <g className="st-cc-wave" aria-hidden="true">
            {pack.call.wavePeaks.map((amp, i) => {
              const barW = PLOT_W / pack.call.wavePeaks!.length;
              const x = PAD_L + i * barW;
              const h = Math.max(1, amp * PLOT_H * 0.84);
              return (
                <rect
                  key={i}
                  x={x}
                  y={PAD_T + (PLOT_H - h) * 0.5}
                  width={Math.max(1, barW - 0.8)}
                  height={h}
                  rx={1}
                />
              );
            })}
          </g>
        )}

        {/* Background (inactive) curves */}
        {inactiveTracks.map((tr) => (
          <path
            key={tr}
            d={buildPath(tr)}
            fill="none"
            stroke={TRACK_COLORS[tr]}
            strokeWidth={1.35}
            strokeOpacity={0.34}
            strokeLinejoin="round"
          />
        ))}

        {/* Active curve */}
        <path
          d={buildPath(activeTrack)}
          fill="none"
          stroke={TRACK_COLORS[activeTrack]}
          strokeWidth={2.4}
          strokeLinejoin="round"
        />

        {/* Draggable keyframe handles on active track */}
        {keys.map((k, i) => {
          const x = tToX(k.t);
          const y = yOfNorm(valToNorm(getTrackVal(k, activeTrack), activeTrack));
          const isSel = i === safeIdx;
          return (
            <g
              key={i}
              className="st-cc-handle"
              onPointerDown={(e) => {
                e.stopPropagation();
                setSelectedIdx(i);
                dragRef.current = { idx: i, pointerId: e.pointerId };
                try {
                  svgRef.current?.setPointerCapture(e.pointerId);
                } catch {
                  // ignore
                }
              }}
            >
              <circle cx={x} cy={y} r={11} fill="transparent" />
              <circle
                cx={x}
                cy={y}
                r={isSel ? 5.6 : 4.2}
                fill={isSel ? "#ffffff" : TRACK_COLORS[activeTrack]}
                stroke={TRACK_COLORS[activeTrack]}
                strokeWidth={isSel ? 2.4 : 1.5}
              />
            </g>
          );
        })}
      </svg>

      {/* Selected point readout + curve type + delete */}
      {selectedKey && (
        <div className="st-cc-pt-bar">
          <span className="st-cc-pt-info">
            #{safeIdx + 1} · {selectedKey.t.toFixed(2)}s · {Math.round(getTrackVal(selectedKey, "pitch"))} Hz ·{" "}
            {copy.tracks.gate.split(" ")[0]} {getTrackVal(selectedKey, "gate").toFixed(2)}
          </span>
          <div className="st-cc-pt-actions">
            {safeIdx > 0 && (
              <select
                className="st-cc-curve-sel"
                aria-label={copy.curveLabel}
                value={selectedKey.curve ?? "exp"}
                onChange={(e) => handleCurveChange(e.target.value as "exp" | "lin" | "step")}
              >
                <option value="exp">Exp</option>
                <option value="lin">Lin</option>
                <option value="step">Step</option>
              </select>
            )}
            <button
              type="button"
              className="st-cc-mini-btn"
              disabled={keys.length <= 3 || safeIdx <= 0 || safeIdx >= keys.length - 1}
              onClick={handleDeleteSelected}
            >
              {copy.deletePoint}
            </button>
          </div>
        </div>
      )}
      <p className="st-cc-hint">{copy.timelineHint}</p>
    </div>
  );
}

export function CreatureCloneStudio() {
  const uiLang = useUiLang();
  const copy = COPY[uiLang];

  const creature = useStore((s) => s.creature);
  const setCreature = useStore((s) => s.setCreature);
  const setCreatureBody = useStore((s) => s.setCreatureBody);
  const playCustomCall = useStore((s) => s.playCustomCall);
  const live = useLiveCreature(creature);

  const [species, setSpecies] = useState<CloneSpeciesId>(() => (isCloneSpecies(creature) ? creature : "cat"));
  const [packs, setPacks] = useState<CreatureClonePack[]>([]);
  const [activePackId, setActivePackId] = useState<string | null>(null);
  const [nameInput, setNameInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [diagText, setDiagText] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const recorderRef = useRef<{ mr: MediaRecorder; chunks: Blob[]; stream: MediaStream; timer: number } | null>(null);

  // Sync species tab when user clicks wolf / cat / songbird in the main species gallery
  useEffect(() => {
    if (isCloneSpecies(creature)) {
      setSpecies(creature);
    }
  }, [creature]);

  // Load saved clone packs from IndexedDB on mount
  useEffect(() => {
    let alive = true;
    void listCreatureClones().then((list) => {
      if (alive) setPacks(list);
    });
    return () => {
      alive = false;
    };
  }, []);

  // Cleanup active recorder on unmount
  useEffect(() => {
    return () => {
      const r = recorderRef.current;
      if (r) {
        window.clearInterval(r.timer);
        try {
          r.mr.stop();
        } catch {
          // ignore
        }
        for (const tr of r.stream.getTracks()) tr.stop();
      }
    };
  }, []);

  const activePack = useMemo(
    () => packs.find((p) => p.id === activePackId) ?? null,
    [packs, activePackId],
  );

  const selectSpecies = (sp: CloneSpeciesId) => {
    setSpecies(sp);
    if (creature !== sp) setCreature(sp);
  };

  const activatePack = (pack: CreatureClonePack | null) => {
    setActivePackId(pack ? pack.id : null);
    if (!pack) {
      setCreatureBody(null, species);
      return;
    }
    setSpecies(pack.speciesId);
    if (creature !== pack.speciesId) setCreature(pack.speciesId);
    setCreatureBody(pack.body, pack.speciesId);
  };

  const enrollFromPcm = async (samples: Float32Array, sampleRate: number, fallbackLabel: string) => {
    setBusy(true);
    setError(null);
    try {
      const sp = species;
      const res = extractAnimalClone(samples, sampleRate, sp);
      const id = `cc_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      const cleanName = nameInput.trim() || fallbackLabel;
      const pack: CreatureClonePack = {
        id,
        name: cleanName,
        speciesId: sp,
        createdAt: Date.now(),
        body: res.body,
        call: {
          id: `clone:${id}`,
          name: cleanName,
          pitchRef: res.call.pitchRef,
          duration: res.call.duration,
          keys: res.call.keys,
          wavePeaks: res.call.wavePeaks,
        },
      };
      await saveCreatureClone(pack);
      setPacks((prev) => [pack, ...prev.filter((p) => p.id !== pack.id)]);
      setNameInput("");
      setDiagText(
        `${res.diagnostics.detectedRegime} · F0 ${Math.round(res.diagnostics.medianF0Hz)} Hz · ${res.diagnostics.trimmedDurationSec}s · ${res.call.keys.length} pts`,
      );
      activatePack(pack);
      // Audition immediately
      playCustomCall(pack.call);
    } catch {
      setError(copy.errDecode);
    } finally {
      setBusy(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const { samples, sampleRate } = await decodeBlobToPcm(file);
      const base = file.name.replace(/\.[^.]+$/, "").slice(0, 22) || copy.species[species].label;
      await enrollFromPcm(samples, sampleRate, base);
    } catch {
      setError(copy.errDecode);
      setBusy(false);
    }
  };

  const toggleRecording = async () => {
    if (recording && recorderRef.current) {
      recorderRef.current.mr.stop();
      return;
    }
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(copy.errMic);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      const startedAt = Date.now();
      const timer = window.setInterval(() => {
        const s = (Date.now() - startedAt) / 1000;
        setRecSec(s);
        if (s >= 5.0 && mr.state === "recording") mr.stop();
      }, 100);
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      mr.onstop = () => {
        window.clearInterval(timer);
        for (const tr of stream.getTracks()) tr.stop();
        recorderRef.current = null;
        setRecording(false);
        setRecSec(0);
        const blob = new Blob(chunks, { type: mr.mimeType || "audio/webm" });
        if (blob.size > 0) {
          void decodeBlobToPcm(blob)
            .then(({ samples, sampleRate }) =>
              enrollFromPcm(samples, sampleRate, `${copy.species[species].label} #${packs.length + 1}`),
            )
            .catch(() => setError(copy.errDecode));
        }
      };
      recorderRef.current = { mr, chunks, stream, timer };
      setRecording(true);
      setRecSec(0);
      mr.start();
    } catch {
      setError(copy.errMic);
    }
  };

  const handleNewTemplate = async () => {
    const label = nameInput.trim() || `${copy.species[species].label} #${packs.length + 1}`;
    const pack = createTemplatePack(species, label);
    await saveCreatureClone(pack);
    setPacks((prev) => [pack, ...prev]);
    setNameInput("");
    setDiagText(null);
    activatePack(pack);
    playCustomCall(pack.call);
  };

  const updateActivePack = (updater: (p: CreatureClonePack) => CreatureClonePack, persist: boolean) => {
    if (!activePack) return;
    const next = updater(activePack);
    setPacks((prev) => prev.map((p) => (p.id === next.id ? next : p)));
    if (next.body !== activePack.body) {
      setCreatureBody(next.body, next.speciesId);
    }
    if (persist) void saveCreatureClone(next);
  };

  const updateBodyField = (patch: Partial<CreatureBodyProfile>) => {
    updateActivePack((p) => ({ ...p, body: { ...p.body, ...patch } }), true);
  };

  const handleDeletePack = async (id: string) => {
    await deleteCreatureClone(id);
    setPacks((prev) => prev.filter((p) => p.id !== id));
    if (activePackId === id) {
      activatePack(null);
    }
  };

  const handleExportJson = (pack: CreatureClonePack) => {
    const blob = new Blob([JSON.stringify(pack, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${pack.name.replace(/[^\w\u4e00-\u9fa5-]+/g, "_")}.animal-clone.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const isPlayingClone = Boolean(activePack && live?.call === activePack.call.id);
  const transposeSteps = [-7, -3, 0, 4, 7, 12];

  return (
    <section className="st-card st-cc-card" aria-label={copy.title}>
      <div className="st-section-head">
        <div className="st-section-title-group">
          <h2 className="st-section-title">{copy.title}</h2>
        </div>
      </div>
      <p className="st-cc-sub">{copy.subtitle}</p>

      {/* 1. Target Species Selector (Dog / Cat / Songbird) */}
      <div className="st-cc-species-row" role="group" aria-label={copy.title}>
        {CLONE_SPECIES_IDS.map((sp) => (
          <button
            key={sp}
            type="button"
            className={`st-cc-species-btn${species === sp ? " active" : ""}`}
            aria-pressed={species === sp}
            onClick={() => selectSpecies(sp)}
          >
            <span aria-hidden="true">{copy.species[sp].emoji}</span>
            <span>{copy.species[sp].label}</span>
          </button>
        ))}
      </div>

      {/* 2. Capture / Upload Controls */}
      <div className="st-cc-capture">
        <input
          className="st-cc-name-input"
          type="text"
          value={nameInput}
          placeholder={copy.namePlaceholder}
          onChange={(e) => setNameInput(e.target.value)}
        />
        <div className="st-cc-capture-btns">
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            className="st-cc-file-hidden"
            onChange={(e) => void handleFileChange(e)}
          />
          <button
            type="button"
            className="st-cc-act-btn primary"
            disabled={busy || recording}
            onClick={() => fileInputRef.current?.click()}
          >
            {busy ? copy.analyzing : copy.uploadBtn}
          </button>
          <button
            type="button"
            className={`st-cc-act-btn${recording ? " recording" : ""}`}
            disabled={busy}
            onClick={() => void toggleRecording()}
          >
            {recording ? `${copy.stopRecBtn} (${recSec.toFixed(1)}s)` : copy.recordBtn}
          </button>
          <button
            type="button"
            className="st-cc-act-btn"
            disabled={busy || recording}
            onClick={() => void handleNewTemplate()}
          >
            {copy.templateBtn}
          </button>
        </div>
      </div>

      {error && <p className="st-cc-error">{error}</p>}
      {diagText && <p className="st-cc-diag">{diagText}</p>}

      {/* 3. Saved Clone Packs Strip */}
      <div className="st-cc-pack-strip">
        <button
          type="button"
          className={`st-cc-pack-chip${activePack === null ? " active" : ""}`}
          onClick={() => activatePack(null)}
        >
          {copy.defaultBody}
        </button>
        {packs.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`st-cc-pack-chip${activePack?.id === p.id ? " active" : ""}`}
            onClick={() => activatePack(p)}
          >
            <span aria-hidden="true">{copy.species[p.speciesId].emoji}</span>
            <span>{p.name}</span>
          </button>
        ))}
      </div>

      {!activePack ? (
        <p className="st-cc-empty">{copy.emptyHint}</p>
      ) : (
        <div className="st-cc-active">
          <div className="st-cc-active-bar">
            <span className="st-cc-badge">{copy.activeBodyBadge}</span>
            <div className="st-cc-active-utils">
              <button type="button" className="st-cc-mini-btn" onClick={() => handleExportJson(activePack)}>
                {copy.exportJson}
              </button>
              <button type="button" className="st-cc-mini-btn danger" onClick={() => void handleDeletePack(activePack.id)}>
                {copy.deleteClone}
              </button>
            </div>
          </div>

          {/* 4. Play Cloned Call + Musical Transpose Audition */}
          <div className="st-cc-play-row">
            <button
              type="button"
              className={`st-call-btn${isPlayingClone ? " playing" : ""}`}
              onClick={() => {
                if (isPlayingClone) engine.stopCall();
                else {
                  if (creature !== activePack.speciesId) setCreature(activePack.speciesId);
                  setCreatureBody(activePack.body, activePack.speciesId);
                  playCustomCall(activePack.call);
                }
              }}
            >
              {isPlayingClone ? copy.stop : copy.playClone}
            </button>
            <div className="st-cc-transpose" role="group" aria-label={copy.transposeLabel}>
              {transposeSteps.map((st) => (
                <button
                  key={st}
                  type="button"
                  className="st-cc-st-btn"
                  onClick={() => {
                    if (creature !== activePack.speciesId) setCreature(activePack.speciesId);
                    setCreatureBody(activePack.body, activePack.speciesId);
                    const targetHz = activePack.call.pitchRef * Math.pow(2, st / 12);
                    playCustomCall(activePack.call, targetHz);
                  }}
                >
                  {st === 0 ? "0" : st > 0 ? `+${st}` : st}
                </button>
              ))}
            </div>
          </div>

          {/* 5. Interactive Visual Curve Editor */}
          <CallTimelineEditor
            pack={activePack}
            copy={copy}
            onChange={(keys, dur) =>
              updateActivePack((p) => ({ ...p, call: { ...p.call, keys, duration: dur } }), false)
            }
            onCommit={(keys, dur) =>
              updateActivePack((p) => ({ ...p, call: { ...p.call, keys, duration: dur } }), true)
            }
          />

          {/* 6. Live Individual Body / Timbre Sliders */}
          <div className="st-cc-body-box">
            <div className="st-cc-body-head">
              <span className="st-cc-editor-title">{copy.bodyTitle}</span>
              <button
                type="button"
                className="st-cc-mini-btn"
                onClick={() => updateBodyField(defaultCreatureBody())}
              >
                {copy.resetBody}
              </button>
            </div>
            <div className="st-cc-body-grid">
              <label className="st-creature-param-row">
                <div className="st-creature-param-head">
                  <span>{copy.tractScale}</span>
                  <span className="st-rate-val">{activePack.body.tractScale.toFixed(2)}×</span>
                </div>
                <input
                  className="st-slider"
                  type="range"
                  min={0.5}
                  max={1.5}
                  step={0.01}
                  value={activePack.body.tractScale}
                  style={{ "--pct": `${((activePack.body.tractScale - 0.5) / 1.0) * 100}%` } as React.CSSProperties}
                  onChange={(e) => updateBodyField({ tractScale: Number(e.target.value) })}
                />
              </label>

              <label className="st-creature-param-row">
                <div className="st-creature-param-head">
                  <span>{copy.pitchScale}</span>
                  <span className="st-rate-val">{activePack.body.pitchScale.toFixed(2)}×</span>
                </div>
                <input
                  className="st-slider"
                  type="range"
                  min={0.5}
                  max={1.9}
                  step={0.01}
                  value={activePack.body.pitchScale}
                  style={{ "--pct": `${((activePack.body.pitchScale - 0.5) / 1.4) * 100}%` } as React.CSSProperties}
                  onChange={(e) => updateBodyField({ pitchScale: Number(e.target.value) })}
                />
              </label>

              <label className="st-creature-param-row">
                <div className="st-creature-param-head">
                  <span>{copy.brightness}</span>
                  <span className="st-rate-val">
                    {activePack.body.brightnessDb >= 0 ? "+" : ""}
                    {activePack.body.brightnessDb.toFixed(1)} dB
                  </span>
                </div>
                <input
                  className="st-slider"
                  type="range"
                  min={-6}
                  max={6}
                  step={0.2}
                  value={activePack.body.brightnessDb}
                  style={{ "--pct": `${((activePack.body.brightnessDb + 6) / 12) * 100}%` } as React.CSSProperties}
                  onChange={(e) => updateBodyField({ brightnessDb: Number(e.target.value) })}
                />
              </label>

              <label className="st-creature-param-row">
                <div className="st-creature-param-head">
                  <span>{copy.roughness}</span>
                  <span className="st-rate-val">
                    {activePack.body.roughnessBias >= 0 ? "+" : ""}
                    {activePack.body.roughnessBias.toFixed(2)}
                  </span>
                </div>
                <input
                  className="st-slider"
                  type="range"
                  min={-0.35}
                  max={0.4}
                  step={0.01}
                  value={activePack.body.roughnessBias}
                  style={{ "--pct": `${((activePack.body.roughnessBias + 0.35) / 0.75) * 100}%` } as React.CSSProperties}
                  onChange={(e) => updateBodyField({ roughnessBias: Number(e.target.value) })}
                />
              </label>
            </div>

            {/* 6-Band Bounded Timbre EQ */}
            <div className="st-cc-eq-block">
              <span className="st-cc-eq-label">{copy.eqLabel}</span>
              <div className="st-cc-eq-grid">
                {CREATURE_EQ_BANDS_HZ.map((hz, bi) => {
                  const g = activePack.body.eqGainsDb[bi] ?? 0;
                  return (
                    <label key={hz} className="st-cc-eq-col">
                      <span className="st-cc-eq-val">{g >= 0 ? `+${g.toFixed(1)}` : g.toFixed(1)}</span>
                      <input
                        className="st-slider st-cc-eq-slider"
                        type="range"
                        min={-5}
                        max={5}
                        step={0.2}
                        value={g}
                        style={{ "--pct": `${((g + 5) / 10) * 100}%` } as React.CSSProperties}
                        onChange={(e) => {
                          const nextEq = [...activePack.body.eqGainsDb] as [number, number, number, number, number, number];
                          nextEq[bi] = Number(e.target.value);
                          updateBodyField({ eqGainsDb: nextEq });
                        }}
                      />
                      <span className="st-cc-eq-hz">{hz >= 1000 ? `${(hz / 1000).toFixed(1)}k` : hz}</span>
                    </label>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
