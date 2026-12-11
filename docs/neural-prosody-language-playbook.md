# Non-English Neural Prosody & Articulation Optimization Playbook (ZH → JA / Multi-Lang)

> Distilled from optimizing CHIMERA Mandarin (`zh`) from **30.77% → 5.98% unseen CER** and **2.83 → 3.55 UTMOS22** with **zero physics-engine edits** and **zero English regression**.

---

## 1. Core Architectural Principle (Never Touch Physics First)

Do **not** modify `crates/chimera/src/airway/`, `sources/`, `anatomy/`, or `voice/` when optimizing a new language. All gains come from **4 layers strictly above the physics engine**:

1. **Dedicated per-language neural prosody server** (isolated port & checkpoint so English `127.0.0.1:8766` and `prosody-en.chcf.gz` stay 100% bit-identical):
   - English: `127.0.0.1:8766` (`/api/prosody-g384`)
   - Mandarin: `127.0.0.1:8768` (`/api/prosody-zh`, `tools/prosody-server/zh_server.py`)
   - Japanese (recommended): `127.0.0.1:8769` (`/api/prosody-ja`, `tools/prosody-server/ja_server.py`)
2. **Spoken-voice acoustics decoupled from English planner rules**:
   - Always render with `spoken_voice = true` (human spoken-glottis/tract acoustics) and `english_speech = false` (no English flap/stress/vowel-reduction rules bleeding into ZH/JA).
3. **Reusable `ExternalProsodyOverride` primitives** already implemented in `crates/chimera/src/phonetics/conformer.rs` (all optional / default `None` so English is bit-identical):
   - `f0Knots` + `f0Strength`: 5-point intra-phrase smoothed pitch spline.
   - `segSplines` (`ExternalSegSpline`): **12-channel** articulatory splines (`dOn/dMid/dOff` on `[TbX, TbY, Jaw, LipAp, LipWidth, Root, Epilarynx, Velum]` + `dOnExt/dMidExt/dOffExt` on `[LipProt, TtX, TtY, TtCurl]`) with optional `allowConsonant: true`.
   - `unaspiratedAbdScale`: scales glottal abduction **strictly on unaspirated stops (`p/t/k`)**, leaving affricates & aspirated stops intact.
   - `fricAbdScale`: optional fricative/affricate abduction scaling.
   - `breathSpans`: `[t0, t1, target_breath]` per-syllable/mora subglottal pressure arch + prosodic prominence replacing flat uniform `stress-breath`.
   - `endBr`: statement-final breath taper.
4. **Synchronized full-stack delivery** (avoiding stale endpoints!):
   - GUI (`src/wasm/engine.ts`, `src/ui/speech.ts`, `vite.config.ts`, rebuilt `src/wasm/chimera.wasm`)
   - Public HTTP API (`tools/api-server/server.py` `:8780` `/v1/audio/speech` via persistent `chimera render daemon` — supporting all `VoiceProfile` presets like `ml`, `mf`, `mh`, `fi`, `fa`, `fc` and custom clones!)

---

## 2. Optimal 6-Step Execution Order (Fastest Path to `<10%` CER & `3.5+` UTMOS)

### Step 1 — Build a Fast, Clean, Two-Split Eval Harness First (Before Changing Anything)
- Build disjoint **`dev24` (24 sentences × male/female = 48 utts)** and **strictly unseen `held24` (24 × 2 = 48 utts)** under `/tmp/<lang>_eval/`.
- Score with **two independent ASR judges + UTMOS22 (-23 dBFS)**:
  - Primary fast ASR: SenseVoice (`sherpa_onnx` in `/root/.cache/chimera-asr/scramble/.venv/bin/python`) with per-phoneme/mora/accent confusion tables (top initial, final/vowel, tone/accent confusions, sub/del/ins breakdown, worst-5 sentences).
  - Independent verification ASR: `openai/whisper-large-v3` (normalize script/kana/kanji consistently).
  - Naturalness (loudness-normalized to `-23 dBFS`):
    - **Primary non-English / CJK MOS judge: `SHEET-All8 (WavLM-Large)`** (`unilight/sheet-models`: `bvcc+somos+singmos+nisqa+tmhint-qi+tencent+pstn+urgent2024-mos/sslmos-wavlm_large/1337`, pre-installed in `/tmp/zh_seed_eval/.mos_venv`, ~0.04 s/utt on GPU). Trained on Tencent Mandarin + TMHINT-QI Mandarin + SingMOS + BVCC + SOMOS + NISQA + PSTN + URGENT2024 — gives clean human-aligned discrimination on CJK (ZH `Baseline 3.47–3.55 → v2 4.00 → v2.5 4.18–4.20` vs `Human 4.13` and `Kokoro-v1.1-zh 4.59`).
    - **Mandarin auxiliary MOS**: `SHEET-Tencent` (`tencent/sslmos/2337`, 11.5k+ native Mandarin ratings: `Baseline 4.29 → v2.5 4.59` vs `Kokoro 4.79`).
    - **Reference only**: `UTMOS22` (`-23 dBFS`, English-trained BVCC/VCC — under-scores CJK by ~0.5–0.7 pts, capping even Kokoro-v1.1-zh at `3.67`, though still directionally correlated).
    - **Avoid `UTMOSv2` on CJK**: slow (~4.5 s/utt) and severely miscalibrated on Mandarin (`Human 2.71`, `Kokoro-v1.1-zh 2.87`, inverted ranking vs `Baseline`).
- **Rule**: Never train or tune on `dev24`/`held24`. Use an independent open corpus (e.g., JSUT / CommonVoice-JA / ReazonSpeech transcripts for JA, like AISHELL-3 was for ZH).

### Step 2 — Choose a Native-Quality Neural Teacher (Biggest Single Multiplier)
- Switching ZH teacher from generic `Kokoro-82M v1.0` to **`hexgrad/Kokoro-82M-v1.1-zh`** (multi-voice + native `ZHFrontend` G2P) unlocked the jump from `16.6% → 6.4%` CER.
- For **Japanese (`ja`)**:
  - `hexgrad/Kokoro-82M` has dedicated native Japanese voices (`jf_alpha`, `jf_gongitsune`, `jf_nezumi`, `jf_tebukuro`, `jm_kumo`) powered by `misaki[ja]` (`pyopenjtalk` / `unidic` accent phrases & pitch-accent nuclei!).
  - Benchmark the teacher itself on 8×2 `dev24` sentences first to measure the **ASR & UTMOS ceiling** on that language.
  - Extract **3,000–4,000 multi-voice teacher trajectories** on independent text: per-onset/per-vowel durations, phrase boundary pauses, F0 contour, and syllable/mora RMS energy.

### Step 3 — Audit Front-End G2P, Inventory & Planner Traps (Zero-Shot Diagnostic)
Before training heavy models, inspect the **top 10 confusions** from baseline + Chimera's `vowelTargets.generated.json` & `planner.rs`. Almost every massive CER drop comes from fixing systematic phonetic/planner mismatches:

- **Coordinate sign trap (CRITICAL)**:
  - In `vowelTargets.generated.json`, **higher `TbX` = FRONT** (`i = 3.701`, `ɛ = 3.383`, `ə = 2.906`), **lower `TbX` = BACK** (`u̠ = 1.200`, `ɔ = 1.515`). Always check `vowelTargets.generated.json` before writing any spline!
- **Vowel rounding / target audit**:
  - In ZH, `ɤ` (`e`) was erroneously rounded (`lipProt = 0.351`), causing `e → u/i`.
  - In JA, **audit `/u/` immediately**: Japanese `う` is **unrounded/compressed `[ɯᵝ]`**, NOT rounded `[u̠]` (`lipProt = 1.4`)! Check whether `japanese.rs` maps `う` to `ɯ` or `u̠` and inspect its calibrated formants in `vowelTargets.generated.json`!
- **Never put `Velum` deltas on nasal oral-closure gestures (`"n"`, `"m"`)**:
  - Nasal velum opening (`0.45`) lives on a separate low-strength `"velum"` gesture (`strength=2`), while the oral closure gesture has `strength=20` and `Velum=NaN`. Writing a `Velum` delta via `allowConsonant` overrides `0.45` and turns `n → l`. Instead, apply subtle carryover velum (`+0.15`) on the **following vowel's `dOn`**.
- **Unaspirated stops (`p/t/k` with `aspirated: false`)**:
  - `planner.rs` defaults `UNASPIRATED_ABDUCTION = 0.22`, which produces overly noisy bursts (`d/t` confusion). Voiced `"b/d/g"` causes pre-voicing murmurs (`d→l/n`). The clean sweet spot is **stop-only `unaspiratedAbdScale ≈ 0.45–0.55`**.
- **Unaspirated affricates (`ts`, `tɕ`, `tʂ`)**:
  - Passing `aspirated: Some(false)` forces them into `UNASPIRATED_ABDUCTION = 0.22` (muddy stop-like release). **Omitting `aspirated` (`None`)** routes them to `affricate_folds` (`0.36` crisp frication closing cleanly at `t1`)!
  - For aspirated affricates, give a shorter VOT (`~46 ms`) than stops (`~72 ms`) so VOT never eats the following vowel.
- **Glottal stop `ʔ` vs soft onset glides (`j/w/ɥ`)**:
  - Never insert `ʔ` before every vowel-initial syllable — it tanks UTMOS (`-0.21`) and causes stop hallucinations (`y→d/j`). Use soft short glides (`j/w`) to prevent hiatus mergers, and at most a brief `14 ms` `ʔ` only for mid-phrase open-vowel hiatus.
- **Velar fricative `"x"` vs glottal `"h"`**:
  - In Chimera, `"x"` (`tbY = 7.365`) easily seals into velar stop `k/g` before back/high vowels. Glottal `"h"` avoids `h → g` (watch JA `は/ひ/ふ/へ/ほ`: `[h, ç, ɸ, h, h]`).

### Step 4 — Train a Dedicated Superposition Conformer (~6.7M params)
- Architecture (`MandarinProsodyConformerV2` pattern in `tools/prosody-server/zh_prosody_net.py`):
  - `d_model=256, n_blocks=6, n_heads=8, kernel=7, 2L BiGRU`, ~6.72M params (~26 MB checkpoint, ~5–8 ms inference).
  - Heads: `head_f0` (macro pitch + 3-pt local residual), `head_dur` (onset + nucleus + coda relative log-durations), `head_pause` (phrase boundary class + pause dur), `head_art12` (3 pts × 12 articulators), `head_onset4` (4-ch onset consonant adjustment).
- **Fujisaki / Phonological Superposition for F0 (CRITICAL)**:
  - Never predict raw Hz directly — raw teacher F0 causes creaky drops and flattened lexical pitch.
  - Decompose F0 into: **`lexical_pitch_scaffold + phrase_declination + a_macro * neural_macro + a_local * zero_bias_local_residual`**.
  - For **Mandarin**: lexical scaffold = 4 tones + neutral tone sandhi.
  - For **Japanese**: lexical scaffold = **Tokyo pitch-accent (`Heiban / Atamadaka / Nakadaka / Odaka`)** with **initial rise (`L → H` from mora 1 → mora 2 unless accent on mora 1)** and **accent kernel drop (`H → L` right after accented mora `a`)**, plus **downstep (catathesis)** after each accented phrase!
- **Distill articulation splines purely into `head_art12` + `head_onset4`** (freezing the teacher-trained prosody backbone so F0/dur/pause accuracy is 100% lossless, ~8s on CUDA on 3,500 utts).

### Step 5 — Joint CER + UTMOS22 Optimization (How We Jumped `3.30 → 3.55` UTMOS While Lowering CER to `5.98%`)
Run clean single-factor ablations on `dev24` before combining! What actually moved UTMOS22 dramatically in CHIMERA:

| Lever | Effect on ZH `dev24` / `held24` | Why It Works |
|---|---|---|
| **Align F0 anchor to Chimera's physical sweet spot (`168 Hz F / 84.5 Hz M`)** | **`+0.075` F UTMOS**, zero CER loss (`+0.045` ALL) | Chimera's 17 cm trachea & mucosal folds resonate best at `168 / 84.5 Hz`; pushing F0 higher (`208+ Hz`) *hurts* UTMOS! |
| **5-point intra-phrase smooth F0 + softer `f0Strength = 4.2` + `tone_scale = 0.90`** | **`+0.070` ALL (`+0.109` F) UTMOS** | Eliminates stiff 3-pt piecewise zigzag; keeps P90-P10 in natural `7.3–8.0 st` range. Keep smoothing weight gentle (`0.12`) so lexical pitch anchors stay sharp. |
| **Phrase breath declination + prominence (`breathSpans`)** | **`+0.047` ALL (`+0.060` F) UTMOS** | Replaces flat `BREATH = 1.0` / uniform `stress-breath` (`english_speech = false`) with phrase arch (`1.18 → 0.86`) + function-word softening + head lift. |
| **Fuller vowel duration + tighter pauses & fricatives** | **`+0.11–0.15` UTMOS** + **lower unseen CER (`7.34% → 5.98%`)** | Compressing vowels (`nuc_scale < 1.0`) crashes UTMOS (`-0.15`) and hurts CER; giving vowels breathing room while tightening dead comma pauses (`0.08–0.13s`) & fricatives (`78–98 ms`) cuts `sil_frac` (`r = -0.48` with UTMOS) and eliminates 3.5–8 kHz hiss. |

- **Note on UTMOS22 language bias**: UTMOS22 is English-trained (BVCC/VCC), so even native neural vocoders (`Kokoro-82M-v1.1-zh`) cap around **`3.62–3.71`** on CJK speech (vs `4.3+` on English). Always benchmark the teacher on the same split so you know the true ceiling.

### Step 6 — Full-Stack Ship & Regression Checklist
1. Update `tools/prosody-server/<lang>_prosody_net.py`, `<lang>_server.py` (with `ZHFrontend`/`misaki` + zero-dep lexicon fallback, and automatic GPU/CPU VRAM check `>= 1.5 GB`).
2. Wire GUI (`vite.config.ts` `/api/prosody-<lang>`, `src/wasm/engine.ts` with `6000 ms` timeout, `src/ui/speech.ts` respecting the rate slider).
3. Wire Public HTTP API (`tools/api-server/server.py` `:8780` `/v1/audio/speech`) via persistent `chimera render daemon` (`english_speech: false`, `spoken_voice: true`, full `VoiceProfile` support) and restart `:8780`!
4. Rebuild `src/wasm/chimera.wasm` (`bun run wasm`) and atomically replace `target/release/chimera` (`cp ... chimera.new && mv -f`).
5. Never touch `127.0.0.1:8766` (English G384) or `127.0.0.1:8767` (voice clone). Always isolate Cargo builds with `CARGO_TARGET_DIR=/tmp/<lang>_eval/cargo_target` while other training/eval jobs run.
6. Verify live endpoints + full Rust & Bun regression tests (`conformer`, `english`, `mandarin`, `japanese`, `voice_source`, `bun test tests`).

---

## 3. Japanese (`ja`) Specific High-Leverage Hypotheses to Check First

1. **Front-end G2P & Pitch Accent (`crates/chimera/src/phonetics/japanese.rs`)**:
   - Currently `japanese.rs` only handles kana/basic segmentation and defaults to flat `heiban` without Kanji-to-kana + Tokyo pitch-accent nuclei!
   - Plugging in **`misaki[ja]` / `pyopenjtalk` (or `fugashi` + `unidic`)** immediately solves **Kanji reading + accent phrase boundaries + exact accent kernel positions (`accent_type`)** — likely cutting baseline Kanji/kana CER massively on day 1!
2. **Japanese Phonetic Traps to Audit in `vowelTargets.generated.json` & `japanese.rs`**:
   - **Unrounded `/u/` (`ɯ`)**: Ensure `う` doesn't over-round into English `[u]` (`LipProt` reduced, `LipWidth` wider).
   - **High-vowel devoicing (`i/u` between voiceless consonants or phrase-final after voiceless, e.g., `です desu`, `ます masu`, `した shita`, `きく kiku`)**: Crucial for Japanese naturalness & UTMOS!
   - **Geminate `っ` (sokuon)** & **long vowels (`おう/えい/ー`)**: Japanese phonemic length contrast (`kitte` vs `kite`, `obasan` vs `obaasan`) is **critical** for ASR CER (moras must preserve ~`1.8–2.1×` long-to-short ratio!).
   - **Moraic nasal `ん`**: Place-assimilates (`m` before `p/b/m`, `n` before `t/d/n/r`, `ŋ` before `k/g`, uvular/nasalized vowel `[ɰ̃]` word-finally/before vowels).
   - **Alveolar flap `ɾ` (`ら行`)**: Keep short (`~28–38 ms`), uncurled (`TtCurl = 0`), avoiding English retroflex `ɹ` or long `l`.
   - **Voiceless stops `p/t/k`**: Japanese voiceless stops have **moderate VOT (`~25–45 ms`)**, shorter than English/Mandarin aspirated stops (`70–90 ms`) and longer than Mandarin tenuis stops!
   - **Bilabial `ɸ` (`ふ`) & palatal `ç` (`ひ`)**: Check `consonantTargets.generated.json` (`ɸ` `lipAp=0.032`, `ç` `tbY=7.93`) so `ふ` doesn't collapse to `h` or `p`, and `ひ` doesn't turn into `ɕ` (`し`).
   - **Sentence-final `か / よ / ね` intonation**: Rising `?` / gentle `ね` rise vs declarative downstep.
