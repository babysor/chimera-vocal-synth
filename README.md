<div align="center">

# CHIMERA

**A first-principles physical-modeling voice synthesizer in the browser, DAW, and CLI—built on a real-time Rust/WASM branched FDTD vocal tract that speaks English, Mandarin, Japanese, Turkish, Finnish & IPA, sings any melody, beatboxes, clones voices, and morphs across human bodies and animal species.**

*100% pure-FDTD across the board—including the default English spoken mode (`V7 Unified`: pure-Rust `CHV70001` motor planner + 36-cell closed-loop 1D FDTD, **0 B neural post-filter**, **~12 MB** prosody+motor download), singing, beatbox, creatures, and live organ play—with one-click switching to the legacy SOTA `CHCV0008` RFM/Vocos-24k neural cavity, `EMOF0001-Gold` 5-emotion FiLM, and `CHCL0003` CJK LoRA.*

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Engine: Rust + WASM](https://img.shields.io/badge/Engine-Rust%20%2B%20WASM%20SIMD128%20%2B%20WebGPU-000000.svg)](#architecture)
[![Pure-Physics V7 (0 B)](https://img.shields.io/badge/Pure--Physics%20V7%20(0B)-3.59%20MOS%20%7C%200.42%25%20WER-10b981.svg)](#benchmarks)
[![Legacy SOTA CHCV0008](https://img.shields.io/badge/Legacy%20SOTA%20CHCV8-3.693%20UTMOSv2%20%7C%202.41%25%20Seed%20WER-3b82f6.svg)](#benchmarks)
[![CJK LoRA Blind A/B](https://img.shields.io/badge/CHCL0003%20ZH%2FJA%20Blind-16--0--0%20Sweep-10b981.svg)](#benchmarks)
[![Audio Thread](https://img.shields.io/badge/Audio%20Thread-0%20Alloc%20%7C%2016--96%20kHz-3b82f6.svg)](#3-engine-contract--real-time-footprint)

</div>

---

## Vision & scope

1. **One physical instrument**: every sound starts from a simulated airway (lungs, dynamic vocal folds or dual-voice syrinx, branched vocal tract, lips, nose)—never from sample playback. English reading defaults to **100% pure-FDTD `V7 Unified` (`0 B` neural post-filter)**—a 6.15 MB pure-Rust INT8 articulatory motor planner (`CHV70001`) driving a 36-cell closed-loop 96 kHz 1D FDTD vocal tract (`unified36`). Users can switch in one click to the legacy SOTA `CHCV0008` WebGPU/WASM neural acoustic cavity (which also powers Mandarin, Japanese, and custom Voice Cloning).
2. **The web app is the primary surface**: a clean dark Voice Studio (`SpeakStudio`) with an uncluttered 3D translucent vocal anatomy hero, hover-triggered View & Advanced/Lab panels, a **Pure Physics V7 (default) / Legacy SOTA (CHCV8)** engine switcher, language-grouped voice cards, Vocal Age (`6–30 yrs`), and drag-and-drop voice cloning. Mobile is supported via responsive layout; the CLAP/VST3/AU DAW plugin ships alongside it.
3. **As realistic as we can make it**: continuous hill-climbing toward real human speech—both on **100% pure 1D FDTD (`0 B` post-filter)** (`3.588` strict 3-arm blind MOS anchored against `CHCV0008 = 4.50` on unseen `held16`, **`0.42%` WER** & **`3.358` UTMOSv2** in pure Rust) and on the optional legacy SOTA `CHCV0008` neural cavity (`3.693` `UTMOSv2` / `4.187–4.212` Official UTMOST qMOS on 80 clips, `2.413%` Official `Seed-TTS-Eval EN` WER across 1,088 utterances)—while keeping raw FDTD and the robotic/Vocaloid-like sound playable as presets ([#93](https://github.com/jamesondh/chimera-vocal-synth/issues/93)).
4. **Languages enter through one shared front-end design**, not one-off hacks. Mandarin and Japanese adapt the frozen `CHCV0008` backbone via an independent `CHCL0003` CJK LoRA blob while keeping English 100% bit-identical.
5. **Nothing copyrighted in git**; MIT; a deterministic, real-time-safe engine across 16–96 kHz device sample rates.
6. **The 3D head can be worn by a body** ([docs/rig.md](docs/rig.md)), posed by joint angles or driven by Mixamo/BVH/glTF motion.

---

## What it does

- **Speak Studio (Dark Voice Studio, `中 / EN / 日本語`)**:
  - Clean dark studio interface with a unified top-bar language switcher (`中 / EN / 日本語` with browser-language auto-detection) and an uncluttered 3D translucent BodyParts3D CT vocal anatomy hero (parts map, calipers HUD, and organ handles in a hover-triggered **View** popover; 12 physics sliders, transcription, gestural score, area tube, vocal folds, and IPA pad in a hover-triggered **Advanced/Lab** panel).
  - Visual language-grouped voice cards (curated English studio voices `ML/MF/MH/FI/FA/FC`, Mandarin `zh_*`, Japanese `ja_*`), intuitive **Vocal Age** slider (`6–30 yrs` mapped to `body.child` with live 3D preview), 5 emotions (`Neutral`, `Happy`, `Angry`, `Sad`, `Surprise`) with continuous `0–150%` intensity, and drag-and-drop voice cloning.
  - **English (Default: Pure Physics V7 · 0 B post-filter)**: `CMUdict` (0.85 MB) + 90 KB POS tagger + 1.0 MB `CHGP0001` Neural G2P + 7.8 MB `CHSM0001` Semantic Encoder + 6.0 MB `prosody-en-phys.chcf.gz` (`CHCF0002` + `ProsodyBrainV6` + `SemGate`, cavity stripped) + 5.9 MB `v7-unified-en.chv7.gz` (`CHV70001` INT8 200 Hz motor planner driving the 36-cell 96 kHz closed-loop 1D FDTD tract), **~21.6 MB total EN download**. One-click switch to **Legacy SOTA (`CHCV0008` INT8 44.5 MB / FP16 80 MB)** + `EMOF0001-Gold` remains available in the Voice Engine toggle; Mandarin & Japanese (`CHCL0003` / native `CHCV0008`), Turkish, Finnish, and arbitrary IPA all stay supported.
- **Play**: drag the tongue, lips, and jaw in a live cutaway of the head; vowel pad, encoders, computer keyboard, and Web MIDI.
- **Sing**: type words and fit lyrics to a tune or live MIDI across EN, TR, FI, KO (Hangul), JA (kana), and RU; **Record video** exports a 9:16 clip; runs 100% pure-FDTD ([docs/language-front-ends.md](docs/language-front-ends.md)).
- **Beatbox**: pads and step sequencer where every drum is an articulatory gesture.
- **Bestiary (8 Pure-FDTD Species)**: songbird (closed-loop dual-voice Gardner–Mindlin syrinx + OEC), domestic cat (25 Hz bidirectional purr + feline meow/hiss), American alligator (Steinecke–Herzel asymmetric 4-mass chaos + body radiation), African elephant (pharyngeal pouch infrasonic rumble + flared trunk brass valve), grey wolf (rounded-muzzle howl + subharmonic growl), American bullfrog (compliant elastic gular-sac membrane), Rocky Mountain elk (flow-coupled biphonic bugle + descending larynx), and Weddell seal (jittered underwater pulse trills).
- **Voice Cloning**: invert 2–15 s reference audio into an **87-parameter physical anatomy `.voice.json` (~700 B)** plus an optional single-stage native 24 kHz `CHCV8` speaker-adaptation runtime.
- **Duet** (`?show=<id>`): two 3D heads replay a pre-rendered song.

---

## Architecture

```mermaid
flowchart LR
    subgraph Frontends["Control & Articulatory Front-Ends (Off Audio Thread)"]
        Text["Text / IPA / Lyrics\nEN · ZH · JA · TR · FI · KO · RU"]
        Prosody["Pure-Rust CHCF0002 + ProsodyBrainV6 (sem_dim=72) + CHSM0001 (7.8 MB)\n+ flags&64 SemGate + CHGP0001 G2P (1.0 MB) + CHV70001 Motor Planner (5.9 MB)"]
        Clone["Voice Cloner\n2–15 s Audio → 87-dim .voice.json (~700 B) + optional 24 kHz CHCV8"]
        Live["3D CT Cutaway / MIDI / Beatbox"]
    end

    subgraph Engine["CHIMERA Core · Rust / WASM SIMD128 / WebGPU"]
        Plan["Gestural Score & Articulator Dynamics"]
        Anat["2D/3D Anatomical Geometry → Area Function"]
        Src["Sources\nPlan-A Velvet / Birkholz–Titze Dynamic Zipper Glottis\nAsymmetric 4-Mass Larynx · Closed-Loop Syrinx · Flow Valves"]
        FDTD["Branched Staggered-Grid FDTD Airway (Default EN: Unified 36-Cell 96 kHz)\nBorda–Carnot · Kolmogorov Jet · Soft Walls · 650 Hz Mucosa · Side Cavities"]
        Prop["Default EN: 0 B Post-Filter Pure Flanagan Radiation + 3D Baffle/Torso\nOptional Legacy SOTA / CJK: CHCV0008 (S1-V9 + RFM + Vocos-24k) + EMOF0001 + CHCL0003"]
    end

    subgraph Surfaces["Surfaces & Telemetry (~60 Hz)"]
        Web["Browser Speak Studio (中 / EN / 日)\n48 kHz Web Worker + WebGPU · 3D CT Translucent Throat"]
        DAW["CLAP · VST3 · AU Plugin"]
        CLI["Native CLI, Batch Daemon & FastAPI Server"]
    end

    Text --> Prosody --> Plan
    Clone --> Anat
    Clone --> Src
    Live --> Plan
    Plan --> Anat --> FDTD
    Src --> FDTD --> Prop
    Prop --> Web
    Prop --> DAW
    Prop --> CLI
```

### Physical Stack & Spoken Cavity Pipeline

- **Branched 1D FDTD Airway (96–192 kHz internal rate)**: Implicit quadratic Borda–Carnot nonlinear kinetic loss per branch, bit-exact FDTD caching, Ishizaka–Flanagan soft-tissue + rigid-palate walls, passive RC viscothermal wall loss (`>2.8 kHz`), 650 Hz non-radiated pharyngeal mucosal resonator, 4th-order Kolmogorov turbulence + lower-incisor sibilant source, bilateral piriform fossae (`0.80×` female), epiglottic vallecula, sphenoid sinus, open 3.8 kHz nasal tract, and Flanagan lip radiation + 3D finite-head baffle.
- **Plan-A Velvet & Birkholz–Titze Dynamic Zipper Glottis**: Voicing-gated pitch-synchronous longitudinal zipper closure, 48 ms AR(1) correlated cycle perturbation, 1.58× LF accelerating mucosal closure, Holmberg modal OQ, CT-muscle high-F0 thinning, pitch-synchronous $Re^2$ glottal-jet aspiration, and Phase 4–5B connected articulation (post-rhotic uncurled `/ɫ/`, grounded `/ɝ/` F3, preserved female rounding, contextual front-velar sealing, VISC).
- **Spoken-Mode `CHSM0001` + `ProsodyBrainV6` + `CHCV0008` + `EMOF0001-Gold` + `CHCL0003` CJK LoRA**:
  - **Pure-Rust `CHSM0001` Semantic Encoder (`public/data/sem-en.chsm.gz`, 8.14 MB gz)** + **`ProsodyBrainV6` (`sem_dim=72 = 8 struct + 64 CHSM0001`)** + **`flags & 64` Zero-Init `SemGate` (`HeadPause` AUC `0.585 -> 0.914`)**: distilled 4-layer Transformer + BPE semantic embeddings drive both pause phrasing and F0-locked human-rhythm duration contrast (`d2_dur_f0lock_mix_a50`, trained with Frozen-CVAE + exact differentiable word-total duration loss on `LibriTTS-R + Expresso + Kokoro + 30,740` clean ElevenLabs v4 trajectories).
  - Lossless 49-tap Kaiser 48↔24 kHz split/merge preserves calibrated 12–24 kHz physical FDTD studio air untouched.
  - Whole-phrase non-causal `S1-V9` + physics-anchored low-band (`0–3.2 kHz`, `DCT[0..12]` vocal-tract envelope anchor + alias-free multiscale Gaussian harmonic guide) real-studio zero-smear Rectified Flow Matching (`RFM` `soup_v3_v4s500`, pure acoustic curation across `ears / expresso / vctk / hi_fi_tts`, INT8 `q8` cutting `prosody-en.chcf.gz` from `76.3 MiB -> 44.57 MB`) + anti-plastic `apply_mel_defog` + Stock `Vocos-24k`, with embedded `CHCV0004` fallback at non-48 kHz rates.
  - Offloaded to **WebGPU compute shaders** (`shader-f16`, tiled `stem2d`, BindGroup cache, GPU-side `< 2 ms` `CHCL0003` LoRA weight folding `WGSL_FOLD_LORA_W16`) inside a dedicated 48 kHz Speak Web Worker (`src/worker/`) with transparent WASM SIMD128 fallback (`105–110 dB` WebGPU↔WASM parity).
  - `EMOF0001-Gold` (137.6 KB FP16 zero-init S1-only FiLM + soft-knee `fuse_emo_f0`) adds 5-emotion expressivity (`0–150%` intensity) with **100% bit-exact Neutral**.
  - `CHCL0003` (`public/data/cavity-cjk-lora.chcl.gz`, 7.15 MiB gz) adapts the frozen backbone for Mandarin and Japanese (with 8-step GPU Heun `tmod` tables and `< 2 ms` on-GPU LoRA folding) while keeping English 100% bit-identical.

---

## Research Highlights: Physics-Anchored Split-Band Flow Matching

Bridging a 1D physical vocal-tract PDE simulator to studio-grade speech exposes a core generative-modeling tension: unconstrained neural rendering overwrites physical articulation, while pure 1D FDTD retains low-frequency glottal-tract artifacts. Key findings validated across our ablation studies:

- **Frequency–Quefrency Orthogonal Subspace Anchoring**: Rather than letting stochastic flow overwrite physics, the spoken acoustic cavity preserves calibrated `12–24 kHz` physical FDTD air (via lossless `-86.6 dB` Kaiser split/merge), locks `3.2–12 kHz` consonants to deterministic `S1`, hard-anchors `0–3.2 kHz` vocal-tract formants via a low-order `DCT[0..12]` raised-cosine envelope projection ($M_{\text{lo}} = L_{\text{env}} M_{S_1} + r_{\text{RFM}}$), and restricts Rectified Flow Matching strictly to the orthogonal high-quefrency glottal excitation residual.
- **Controlled "Anchor-Breaking" Ablations**:
  - *Removing band anchoring* — full-band `0..100` DiT-Flow (`CHCV0009`) collapses soprano harmonic stability (`3.543` qMOS, `p_fc 2.865` vs `4.213`).
  - *Removing cepstral anchoring* — unlocking `DCT[0..12]` (`RFM-P5-Apex`) causes monotonic articulatory drift (`4.145 -> 4.004`).
  - *Removing Nyquist-gated harmonic anchoring* — naive `sin/cos(2π f_mel / f0)` aliases on deep male `85–110 Hz`; Viterbi-DP FFT-YIN (`0.0%` octave errors) + resolution-gated 3-scale Gaussian harmonic guidance cuts deep-male low-band L1 by **57%**.
  - *Removing temporal anchoring* — DTW-warped supervision introduces `14.6%` repeated frames and stutter collapse; `MMS_FA`-aligned zero-smear Copy-Synth exposure + 4-step unrolled-ODE 3-band MPD/MRD GAN + 50/50 FM/E2E weight souping reaches `4.207` qMOS with **0.00 MOS/UTMOS loss**.
- **Anti-Plastic Pareto Calibration vs. Proxy-Metric Hacking**: Heavy 3-bin frequency smoothing (`FS_ALPHA=0.20`) lifts Official UTMOST (`+0.154`) while severely degrading blind anti-plasticity (`-0.56`); zero-smoothing `apply_mel_defog` recovers the perceptual Pareto frontier.
- **Physics–Generator Ceiling Coupling & Zero-Degradation Control**: Upstream physical articulation upgrades (Phase 4 → 5B) directly raise the downstream RFM quality ceiling; freezing RFM and injecting a `137.6 KB` zero-initialized Stage-1 FiLM (`EMOF0001-Gold`) plus soft-knee physical F0 fusion (`fuse_emo_f0`) enables monotonic 5-emotion control (`82.5%` blind ID) with **bit-exact Neutral invariance** (whereas fine-tuning RFM FiLM blurs harmonics `-0.130 qMOS`).

---

## Benchmarks

All numbers below are measured end-to-end at 48 kHz on exact production Rust (`CHCF0002` + `ProsodyBrainV6` + `CHSM0001` + `flags & 64` `SemGate` + `CHCV0008` `soup_v3_v4s500` + `EMOF0001-Gold` + `CHCL0003`) with **strict 0.00 MOS/UTMOS/UTMOSv2 loss in training** and zero eval leakage.

### 1. Pure-Physics `V7 Unified` (`0 B` Post-Filter, Default EN) & Legacy SOTA `CHCV0008`

| Suite | Metric | Previous / Baseline | **Current Production** | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Unseen `held16` Pure-Physics EN (Default · 0 B)** | Strict 3-Arm Blind Astra MOS (`CHCV0008 = 4.50`) · Pure-Rust `UTMOSv2` / WER | Raw Rust `1.903` MOS / `6.25%` WER | **3.588 MOS** *(M `3.725`, F `3.450`)* · **3.3579** *(M `3.485`, F `3.231`)* · **0.42% WER** *(F `0.00%`)* | **100% pure 36-cell 1D FDTD (`0 B` neural post-filter)** via pure-Rust INT8 `CHV70001` (`5.9 MiB` gz) + `prosody-en-phys.chcf.gz` (`6.0 MiB` gz) |
| **80-Clip EN (`sentences.tsv`, Legacy SOTA)** | Deterministic **`UTMOSv2`** (ALL80 / F40 / M40 / Held) | `3.6329` *(pre-sprint)* | **3.6928 / 3.7029 / 3.6827 / 3.6472** | **`+0.0599`** vs pre-sprint (real studio `ORACLE_24 = 3.8274`); `UTMOST 4.1868` (`4.2117` R1) · `WER 1.66%` |
| **40-Clip Unseen Expressive (`expr40`)** | Deterministic **`UTMOSv2`** / `whisper-small.en` WER | `3.5917` / `0.83%` | **3.6390** / **0.62%** *(3/484)* | **`+0.0473`** `UTMOSv2` · `-25%` WER on unseen clause/contrast/expressive/narrative lines |
| **Official `Seed-TTS-Eval EN` (1,088 utts)** | `whisper-large-v3` WER (Official Mean / Corpus / Norm) | `2.657%` / `2.575%` *(M2)* | **2.413% / 2.397% / 2.091%** *(M `2.23% / 1.85%`)* | **81.43%** perfect (`250/11,943` norm); full 1,088-clip **`UTMOSv2 3.6357`** · `UTMOST 4.0704 / eMOS 4.3282` |
| **6 English Cloned Studio Presets (`PRE6`)** | `UTMOSv2` / `UTMOST` (`DEV6` 36 · unseen `VAL12` 72) | `3.4224 / 3.8429` *(DEV6)* | **3.5477 / 3.8733** *(DEV6)* · **3.5315 / 3.8675** *(VAL12)* | `ML/MF/MH/FI/FA/FC` physical preset opt (`+0.0686` 18-sent v2; `FC 3.498 / 3.973`, `1.07%` WER) |
| **5-Emotion `EMOF0001-Gold`** | `EMO5` (40 clips) `UTMOST` / `UTMOSv2` | `3.4132 / 3.3557` | **3.4070 / 3.3593** *(Neutral `3.979 / 3.603`)* | 137.6 KB FP16 FiLM, `0–150%` intensity, bit-exact Neutral, 82.5% blind 5-emo ID |
| **Mandarin (`CHCL0003` CJK LoRA)** | Blind A/B vs Plan A (`Nat / Fid / Pron`) · CER · SHEET | Plan A `3.95 / 4.33 / 6.26` | **8–0–0 Sweep** (`4.45 / 5.15 / 6.45`) · **1.30% CER** · **4.0607** | +0.50 Nat / +0.82 Fid; EN bit-identical |
| **Japanese (`CHCL0003` CJK LoRA)** | Blind A/B vs Plan A (`Nat / Fid / Pron`) · SHEET | Plan A `4.64 / 4.77 / 6.92` | **8–0–0 Sweep** (`5.79 / 6.25 / 7.30`) · **4.1090** | +1.15 Nat / +1.48 Fid; 4 curated JA presets |
| **CSD 50-Song Singing (Pure FDTD)** | Composite Distance (↓) | `0.557` | **0.557** *(0 missed notes)* | Real Singer: `0.00` (cavity bypassed) |

### 2. Voice Cloning (87-Dim Physical Anatomy + Optional Native 24 kHz `CHCV8`)

| Evaluation Suite (Strictly Unseen Sentences) | Top-1 Speaker ID | `WavLM-SV` | `ECAPA2` | Sex Acc | UTMOS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **6 Studio Speakers (TSP 48 kHz, Chassis v8 `bal`)** | **97.2%** *(vs 30.6% default)* | **0.8103** | **0.3230** | **100%** | **3.571** | ~700 B portable `.voice.json` |
| **12 Unseen Clean Speakers (`wild_fast` v9)** | **50.0% / 41.7%** *(vs 16.7%)* | **0.7670** | **0.2845** | **100%** | **3.530** | 100% synthetic encoder (0 real human training audio) |
| **5 Wild Distorted Conditions (Mic EQ / Reverb / Noise)** | **40.0%** *(vs 20.0%)* | **0.7238** | **0.1895** | **100%** | — | Cross-lingual EN → ZH cloning verified in WASM |

### 3. Engine Contract & Real-Time Footprint

| Property | Measured Value | Enforced By |
| :--- | :--- | :--- |
| **WASM Engine Binary** | **SIMD128 Release** (`chimera.wasm`) | `bun run wasm` |
| **Offline Pure-Rust Assets** | **Default EN (Pure-Physics V7)**: `prosody-en-phys.chcf.gz` (**6.0 MiB**) + `v7-unified-en.chv7.gz` (**5.9 MiB**) + `sem-en.chsm.gz` (**7.8 MiB**) + `g2p-en.chgp.gz` (**1.0 MiB**) + `cmudict.txt.gz` (**0.85 MiB**) = **~21.6 MiB** · **Optional Legacy SOTA**: `prosody-en.chcf.gz` (**43 MiB**, INT8 `q8`) · `cavity-cjk-lora.chcl.gz` (**7.15 MiB**) | Pure-Rust / WebGPU in Web Worker; 0-alloc AudioWorklet |
| **Real-Time FDTD CPU Load** *(1 core, 128-sample block)* | **~33.7%** (`os=2`, 96 kHz FDTD) / **~16.8%** (`os=1`) | `cargo run --release -q -p chimera --example bench` |
| **Audio-Thread Heap Allocations** | **0 bytes** | `cargo test --test core_alloc` & `realtime` |
| **Sample-Rate Stability** | **16 kHz – 96 kHz** (zero NaN, even Bluetooth headsets) | `cargo test -p chimera --test engine the_voice_holds` |
| **Determinism & Parity** | **Bit-identical** native/WASM & **105–110 dB** WebGPU↔WASM SNR | Full Cargo workspace + Bun test suite |

---

## Run it

Needs Rust with the `wasm32-unknown-unknown` target, and [Bun](https://bun.sh).

```sh
bun install
bun run dev        # builds the wasm, then Vite on 127.0.0.1:5317
bun run test       # wasm build, cargo test --workspace, bun test tests
bun run typecheck
```

The AudioWorklet and WebGPU need a secure context, so open it on localhost or over HTTPS (for example `tailscale serve`). Vercel builds it with `vercel.json`.

### Offline CLI & HTTP REST API

```sh
# Render spoken English (CHCF0010 + ProsodyBrainV5 + CHCV0008 + EMOF0001-Gold)
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav

# Other offline renders & diagnostics
cargo run --release -p chimera-cli -- render speech|text|song|notes|beatbox|creature|vowels …
cargo run --release -p chimera-cli -- diagnose       # nasal leakage, formants, bandwidths, pitch
cargo run --release -p chimera-cli -- compare csd    # against a real singer (docs/csd-comparison.md)
bun tools/spectrogram.ts in.wav out.png
bun tools/musicxml-to-notes.ts score.mxl P1 --out p1.json

# OpenAI-compatible FastAPI HTTP server (/v1/audio/speech, /v1/voices/clone, /v1/audio/sing|beatbox|creature)
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

Optional local GPU servers (`tools/voice-clone/server.py` on `:8767`, `tools/prosody-server/` on `:8766`–`:8769`) add voice cloning inversion and live GPU prosody; connected EN/ZH/JA reading runs 100% offline in the browser by default.

---

## As a plugin

Early: a CLAP, VST3 and AU instrument for macOS, and CLAP and VST3 for Windows, with the same UI in
a webview, in a window you can resize. On Linux (CLAP and VST3) the same UI opens in your web browser.
MIDI notes sing the lyrics, one syllable per note (Sing); play the posture you've set (Play); say
the next line of text (Speak); or play mouth drums and hum, with a beat that follows the host's tempo
(Beatbox). Everything saves with the project, and the voice parameters can be automated.

On a Mac (signed and notarised) or on Linux (x86_64), the release installs with one command (or
download it from [chimera.audio/plugin](https://chimera.audio/plugin/)):

```sh
curl -fsSL https://chimera.audio/install.sh | sh
```

To build it yourself, with Xcode's command line tools as well as the above:

```sh
crates/chimera-plugin/macos/build.sh --install
```

Or, with GitHub's `gh` logged in, install CI's newest build without building anything:

```sh
crates/chimera-plugin/macos/update.sh
```

To build it on Linux: `crates/chimera-plugin/linux/build.sh --install`. On Windows, in Git Bash with
Rust's MSVC toolchain: `crates/chimera-plugin/windows/build.sh --install`. The Windows build isn't
released yet. See [docs/plugin.md](docs/plugin.md), "Releases".

---

## Docs

- [docs/architecture.md](docs/architecture.md): the acoustic model (FDTD airway, sources,
  anatomy, gestures), and its [references and credits](docs/architecture.md#references-and-credits).
- [docs/rust-engine.md](docs/rust-engine.md): the engine's real-time and determinism contract,
  and the browser boundary.
- [docs/ui-redesign.md](docs/ui-redesign.md) and [docs/mockups/](docs/mockups/): the vector
  display look.
- [docs/csd-comparison.md](docs/csd-comparison.md): scoring the voice against the Children's
  Song Dataset.
- [docs/language-front-ends.md](docs/language-front-ends.md) and
  [docs/neural-prosody-language-playbook.md](docs/neural-prosody-language-playbook.md): shared
  front-end architecture and neural prosody playbook.
- [docs/russian.md](docs/russian.md), [docs/turkish.md](docs/turkish.md),
  [docs/finnish.md](docs/finnish.md): language-specific front-end notes.
- [docs/hill-climb/](docs/hill-climb/): the rules and full experiment log for tuning the voice
  one measured step at a time.
- [docs/rig.md](docs/rig.md): the body rig the 3D head can be worn on.

Contributing: see [CONTRIBUTING.md](CONTRIBUTING.md). Agents: see [AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE). Bundled third-party files keep their own licenses: the CMU Pronouncing
Dictionary ([public/data/CMUDICT-LICENSE.txt](public/data/CMUDICT-LICENSE.txt)), Mandarin Pinyin
([public/data/MANDARIN-PINYIN-LICENSE.txt](public/data/MANDARIN-PINYIN-LICENSE.txt)), UD NLP
notices ([public/data/NLP-UD-LICENSE.txt](public/data/NLP-UD-LICENSE.txt)), BodyParts3D CT mesh
([public/models/ATTRIBUTION.md](public/models/ATTRIBUTION.md)), the fonts
([public/fonts/](public/fonts/)) and the body rig's mesh (CC0, MakeHuman and MPFB2:
[docs/rig.md](docs/rig.md#provenance)).
