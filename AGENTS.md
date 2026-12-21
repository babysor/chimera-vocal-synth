# CHIMERA

A physical-modeling voice synthesizer: a Rust engine (wasm in an AudioWorklet, native for tests
and the CLI) under a React UI. See the README.

## Working here

- Do what was asked, the simplest way. Side work nobody asked for (experiments, tooling, paid
  runs) is a proposal with its cost. If the work grows well past the estimate, stop and say so.
- Weigh every feature against README → Vision & scope; anything outside it is a proposal with
  its cost, not work to do.
- Before repeating or reversing earlier work, read its history (`git log -- <path>`, `git log -S`).
- Commit small. The subject names what changed and the trap, in searchable words; the body gives
  the why, what you ruled out, what you ran (with numbers) and what you didn't test.
- Keep each fixed bug's reproduction as a test.
- PRs follow `CONTRIBUTING.md`: the body is written top-down, with evidence, and ends with the
  model and harness that wrote it.
- Code outranks this file: fix the file when they disagree. When something breaks unnoticed, add
  a rule here, with a check.

## Map

- `crates/chimera/`: the engine (no I/O). `crates/chimera-wasm/`: the browser's C ABI.
  `crates/chimera-cli/`: `chimera render | compare csd | diagnose | calibrate`.
  `crates/chimera-plugin/`: CLAP, VST3 and AU (`docs/plugin.md`).
- `src/wasm/`: the UI's facade over the engine. `src/worklet/`: the AudioWorklet. `src/ui/`: React
  and the canvas renderers. `src/song/`: Sing's tunes, fitting words to them, clip recording.
- `src/rig/`: a body the 3D head can be worn on (`docs/rig.md`); `rig.html` is its dev playground
  (wireframe and nerve x-ray), and `tools/rig/gen-body.ts` makes its mesh
  (`src/rig/body.rig.bin`: generated, never edited).
- `tests/`: bun tests on the wasm build. `tools/`: e2e, layout lint, spectrogram, speech judges
  (`asr/` Whisper).
- `docs/`: architecture, the engine contract (`rust-engine.md`), the UI look, the singer and
  speech judges, the hill-climb rules, and how a language plugs in (`language-front-ends.md`).

## Rules

- **The engine's contract** (`docs/rust-engine.md`): transcendental math only through
  `chimera::math`, no allocation while rendering, output independent of block size. `cargo test`
  enforces each.
- **The voice must hold at any device sample rate** (a Bluetooth headset runs the page at 16 kHz,
  and an airway simulated too slowly goes NaN: silence, no error). Check:
  `cargo test -p chimera --test engine the_voice_holds`.
- **Any change to the sound or the plans fails the golden tests, by design.** Re-bless with
  `CHIMERA_BLESS=1 cargo test --workspace --no-fail-fast`, run twice. Human-voice audio, plans
  (including the beat sounds' gestures and the beat player), the tract geometry and the human
  airway's transfer functions re-bless; see `crates/chimera/tests/golden/README.md` for the rest.
- **`*.generated.json` tables are regenerated (`chimera calibrate`, `tools/gen-*`), never edited.**
  Vowel calibration isn't bit-reproducible, so rerun it only when the formants should move.
- **`src/wasm/chimera.wasm` is a gitignored build product.** After a Rust change, `bun test tests`
  alone tests the old engine: use `bun run test`. Don't share a cargo `target/` between checkouts.
- Finish `bun run build` before workspace tests. Replacing hashed `dist/` assets during
  `cargo test` invalidates the plugin's embedded paths. Check with `cargo test -p chimera-plugin --doc`.
- **Gesture records are defined twice**, in `crates/chimera-wasm/src/lib.rs` and
  `src/wasm/wire.ts`. Change both and bump `LAYOUT_VERSION`.
- **The wasm loads before the UI.** A module that calls the engine at import must not be reachable
  from `src/main.tsx`'s static imports. Check: `bun tools/e2e.ts` against `bun run preview`.
- **DOM content flows in `.screen-body`, never absolutely positioned.** Check: `bun run lint:layout`.
- **On a phone, everything you touch comes before everything you only watch.** The head stays
  first; a screen with nothing to touch (a chart, the tube, the folds) is `<Screen watch>` and goes
  below the tab's controls in its phone layout. Check: `bun run lint:layout`.
- **Text is readable: Hershey Medium, 11 px or larger, never in a line colour (`--blue-dim`,
  `--blue-mid`, `--frame`) or dimmed by opacity** (`docs/ui-redesign.md` → Type). Check:
  `bun run lint:layout` fails text under 11 px.
- **Nothing copyrighted goes in git.** `public/shows/` is gitignored; never ship CSD audio or
  anything derived from it.
- **Voice tuning follows `docs/hill-climb/README.md`** and never edits its judges.
- **Typed IPA in Speak uses English aspiration and weak-vowel timing.** Keep English word-reading
  changes out of typed transcriptions. Check `cargo test -p chimera --test english raw_ipa`.
- **A short English /k | ɹ/ phrase cut counts the rhotic preparation once.** The stop keeps its
  release and the next vowel follows the audible rhotic. Check the rate floor and explicit timing
  with `cargo test -p chimera --test english a_flat_k_to_r`.
- **English paragraph plans respect sentence boundaries.** A correction accents words in its
  own sentence. After an automatic phrase cut, the next sentence starts on the emitted clock
  at the requested pause. Check both with `cargo test -p chimera --test english sentence`.
- **English reading opens the lips for /ʃ/ and the release of /dʒ/.** Check the closure,
  neighboring postalveolars, typed IPA and singing with
  `cargo test -p chimera --test affricates english_reading_opens_the_lips`.
- **English alternatives keep an audible vowel in medial `or`.** Check its rounded nucleus and
  zero stress with `cargo test -p chimera --test english medial_or`.
- **A dotted English personal title shares its phrase with the following name.** A street
  address ending in Dr. keeps its sentence break. Check with
  `cargo test -p chimera --test english personal_titles`.
- **A medial English /ɑ/ clips before a same-word voiceless fricative and final stop.** Check
  the word boundary and sentence ending with `cargo test -p chimera --test english reading_clips_medial_aa`.
- **Close nuclear vowels in English reading retain their stress breath through the eased statement fade**
  (no open-vowel pressure subtraction; typed IPA keeps the legacy curve). Check with
  `cargo test -p chimera --test english a_nuclear_close_vowel_after_h`.
- **A phrase-final stranded English auxiliary keeps its full stressed vowel before punctuation**
  (while a verb or adjective complement in the same or next clause-internal chunk stays weak).
  Check with `cargo test -p chimera --test english a_phrase_final_stranded_auxiliary`.
- **Connected English reading coalesces cross-word consonant closures and holds homorganic nasal plosion**
  (leaving citation words, same-word `/tn/`, typed IPA, singing, and explicit timing untouched). Check with
  `cargo test -p chimera --test english cross_word_consonant_coalescence_and_nasal_plosion`.
- **Connected English reading scopes the 100 ms `between_stops` floor to same-word stressed vowels**
  (keeping cross-word function words like *like it* and *to take* short, while `raw_ipa` stays legacy). Check with
  `cargo test -p chimera --test english connected_english_reading_scopes_between_stops_floor`.
- **Connected English reading scales pre-head degree modifiers and sets contextual `not`/`no` stress**
  (*too*, `LIGHT_DEGREE`, and pre-degree *not* compress gently while reporting verbs, repeated nouns, and `word()` stay untouched). Check with
  `cargo test -p chimera --test english english_reading_contextual_not_no_and_degree_modifiers`.
- **English questions distinguish discourse-led wh-questions, bare parallel alternatives, comma tags, and concave yes/no rises**
  (leaving full-NP/embedded `or` polar, standalone short yes/no questions anchored low on the auxiliary, and `Flat` cuts inside questions on the question declination slope). Check with
  `cargo test -p chimera --test english wh_questions_fall`, `a_bare_pronoun_alternative`, `a_comma_tag`, `a_function_word_question`, and `a_flat_cut_inside_a_question`.
- **Comma-separated reduplicated English interjections use compact gaps, asymmetric timing, and smooth complementary contours**
  (*“Well, well,”*, *“No, no,”*, *“Now, now,”* pair a brisk lifted arch with a fuller lower-anchored continuation fall-rise while leaving single interjections, sentence-final falls, explicit focus, and `word()` untouched). Check with
  `cargo test -p chimera --test english reduplicated_interjections`.
- **Connected English reading applies Vowel-Inherent Spectral Change (VISC) to long monophthongs (>85 ms). The offglide continues moving from 60% to 80% of the vowel at both slow and fast rates**
  (subtle centralized on-glide on tense `/i u/` and mid-to-late offglide toward schwa + next vowel on lax/open monophthongs on `TbX`/`TbY`/`Jaw`, leaving typed IPA, singing, live notes, citation `word()`, diphthongs, and s-rounded GOOSE/GOAT untouched). Check with
  `cargo test -p chimera --test english connected_english_reading_adds_vowel_inherent_spectral_change`.
- **Spoken fold area stays continuous at each slice's peak opening.** Check the contact rounding with
  `cargo test -p chimera --lib zipper_area_is_continuous`.
- **High-pitched speech keeps the delay between posterior fold contacts when the last slice reaches the closed-phase limit.** Check the instantaneous pitch at 110 and 280 Hz with
  `cargo test -p chimera --lib high_pitch_preserves_the_delay`.
- **Spoken glottal aspiration uses the aperture from the same solver step as the flow.** Check both opening and closing with
  `cargo test -p chimera --lib jet_aspiration_uses_the_aperture`.
- **Between English vowel spans, sustained voicing carries fold contact timing without extending the vowel's aspiration or adduction adjustments.** Check voiced gaps and silence with
  `cargo test -p chimera --test voice_source voiced_intervocalic_gap`.
- **Connected English reading applies anticipatory and carryover velar nasal coarticulation (`velum-ant` `0.12` / `velum-car` `0.09`, strength `1.6`) on non-rhotic vowels adjacent to `/m n ŋ/`**
  (leaving native nasal `0.45` aperture, `before_fricative` velum seals, rhotic `/ɝ ɚ/`, typed IPA, singing, live notes, citation `word()`, and explicitly nasalized vowels untouched). Check with
  `cargo test -p chimera --test english connected_english_reading_adds_velar_nasal_coarticulation`.
- **Browser GUI connected English reading uses pure-Rust `CHCF0002` (`flags & 16` full ALL-segment timing + per-manner consonant duration floors + `flags & 32` `ProsodyBrainV5` 8-dim syntactic/semantic + 8-dim CVAE style latent prosody brain with human-rhythm pivot/boundary lengthening, phrase-final F0 hold past `plan.end`, and non-bleeding utterance-final breath support) + single-stage `CHCV0007` (bypasses embedded `CHCV0004` WOLA at 48 kHz — feeding raw FDTD directly through 49-tap Kaiser 48↔24 kHz lossless split/merge preserving calibrated `12–24 kHz` air `1.35× F / 0.52× M` + row-wise INT8 AVX2/SSE2/WASM-SIMD128 `DirectCausalMelV6-V9` (`0.45×S1-V6-V2 + 0.55×S1-V9-CFM-MV` multi-voice 10-bucket 82–248 Hz soup, `d=256, h=640, 8 blocks, LA=4`) + gentle causal DCT cepstral/dt sharpening `1.16/1.22/0.08` + streaming symmetric `S2-V17d-Gold` (`d=512, h=640, 8 blocks, ft_embed=3, ft_blocks=3, LA=27`, multi-voice co-adapted with 6× Hop94 + 3.5× OLA), balanced 4-quantum Stage 1 + Stage 2 AudioWorklet spread keeping all 4 quanta `<= 2.48 ms < 2.667 ms` in Chrome V8, `V6_IN_GAIN = 1.756 F / 1.311 M`, neutral-slot emotion conditioning with `V5_EMO_OUT_GAIN` loudness preservation, acoustic `cav_f0 >= 155 Hz` gender conditioning for blended profiles, automatic 48 kHz matched `p9` spoken-female glottis switching, and embedded `CHCV0004` strictly as non-48 kHz `16..96 kHz` fallback; backward-compatible with `CHCV0002`..`CHCV0006`, `public/data/prosody-en.chcf.gz`, `crates/chimera/src/phonetics/conformer.rs`, `crates/chimera/src/voice/cavity.rs`, `crates/chimera/src/voice/cavity_v5.rs`) alongside passive RLC B2/B3 wall admittance (`mod0_mode = 1` on female spoken English) by default — forwarding `Plan.srcSpans`, `Plan.cavitySpans`, and `cavityEmotion` through the WASM AudioWorklet (`crates/chimera-wasm/src/lib.rs`, `src/worklet/processor.ts`) — with local GPU G384 (`/api/prosody-g384`, `tools/prosody-server/server.py`) as optional fallback when pure-Rust weights are absent**
  (falling back quietly to rule-based planning if unavailable, and leaving legacy `CHCF0002` / `CHCV0002`..`CHCV0006` blobs, typed IPA, singing, live notes, non-English, rising/alternative questions, and `<= 3`-word lines untouched). Check with
  `cargo test -p chimera --lib cavity`, `cargo test -p chimera --test conformer`, and `cargo test -p chimera --test voice_source`.
- **English OOV words support the optional pure-Rust CMUdict-trained `CHGP0001` Neural G2P (`public/data/g2p-en.chgp.gz`, `crates/chimera/src/phonetics/neural_g2p.rs`), alongside dotted name initials (`A.` → `ay`), sentence-final stranded `"to?"`, copula-contraction particles, combining-prefix compounds, British `-isation` lookup, utterance-initial / pre-`/ɹ/` `"for"` guards, and post-consonantal `/s, z/` fricative coalescence protection**
  (leaving legacy `letter_to_sound()` and all `no dict` goldens bit-identical). Check with
  `cargo test -p chimera --test neural_g2p` and `cargo test -p chimera --test golden_phonetics_text`.
- **Connected English reading seals velar stops contextually (`TbY = 8.65` adjacent to front vowels `/i ɪ e ɛ æ/`, `8.48` elsewhere) and uncurls post-rhotic alveolar taps (`TtCurl = 0.0` + full alveolar contact without `tap-jaw` after `/ɹ ɚ ɝ/`)**
  (leaving typed IPA, singing, live notes, and open-vowel `tap-jaw` untouched). Check with
  `cargo test -p chimera --test neural_g2p front_velar_sealing_and_post_rhotic_tap_uncurl`.
- **Connected English reading uncurls post-rhotic dark `/ɫ/` (`TtCurl = 0.0` via `L_DARK_CURL_DOM` after `/ɝ ɚ ɹ/`), lowers `/ɝ/` `Larynx` by `-0.20`, preserves full female `LipProt` on inherently rounded/rhotic nuclei (`/ɝ o u ɔ ʊ/`), and relaxes the male `950 Hz` scoop (`-2.5 -> -1.0 dB`) strictly when 48 kHz `CHCV0008` is active**
  (leaving typed IPA, singing, raw-FDTD male nasal balance, and non-48 kHz fallbacks untouched). Check with
  `cargo test -p chimera --test english connected_english_uncurls_post_rhotic_dark_l_grounds_er_and_preserves_female_rounding` and `cargo test -p chimera --test voice_source`.
- **Spoken English uses the voicing-gated pitch-synchronous Birkholz–Titze dynamic zipper glottis (ΔP `0.80` + onset/offset `0.75` + 48 ms AR(1) physiologically correlated cycle-to-cycle perturbation `corr_perturb = 0.80 M / 1.0 F` + gentle tail dephonation `tail_creak = 0.06`, `tail_oq = 0.040 M / 0.045 F` + `oq_dyn = 1.42` + `zipper_wedge = 0.265 M / 0.26 F` + `return_fillet_ms = 0.095 M / 0.078 F` + `posterior_gap = 0.050 F` + `glottal_return_asym = -0.075` + `subglottal_couple = 0.35 M / 0.55 F` + `jitter_floor = 0.0018` + `shimmer_floor = 0.0` + `return_jitter = 0.14 M / 0.12 F` + `source_drift = 0.050 M / 0.080 F` + `f0_tilt_couple = 0.0` + `fold_open_phase_bias = 0.035` + 1.58× LF accelerating mucosal closure + Holmberg modal OQ `-0.10 M / -0.12 F` + concave opening `open_skew = 1.50 M / 1.34 F` + CT-muscle high-F0 OQ thinning `0.36` above 180 Hz + calibrated modal tension `0.452 M / 0.408 F`, brightness `0.256`, epilarynx `0.840 M / 0.59 F`, softened phrase-tail `p_lung` taper `0.09`), MRI resting vocal-tract area scaling (`pharynxAreaScale = 0.76 M`, `oralAreaTaper = -0.24 M`, `tractCos1/2 = 0.16/0.20 M`, `lipBaffle = 0.50 M / 0.95 F`, `mucosaR = 0.62`, `oralMucosa = 0.32`), pitch-synchronous glottal-jet $Re^2$ aspiration (`open_asp_low = 0.14 M / 0.28 F`, `open_aspiration = 0.08 M / 0.16 F`), physical Flanagan far-field lip radiation (`dU_L/dt = p_lip / L_r`) with `1.20×` lip area scale, 4th-order Kolmogorov turbulent dissipation + 11.4 kHz female alveolar `/s/` / 10.8 kHz incisor cap, Ishizaka–Flanagan heavy soft-tissue + rigid-palate/spine walls (`3.20/2200` pharynx, `2.10/1300` oral), a non-radiated 650 Hz pharyngeal mucosal resonator, an open 3.8 kHz nasal cavity (`viscous = 2.1`), anatomical piriform fossa + shorter female vocal-fold duct (`0.20*k`, `0.80×` slit) + epiglottic vallecula + sphenoid sinus side cavities, passive RC viscothermal wall loss (>2.8 kHz), trachea/chest wall radiation, anatomical `0.99` pharynx length, pure-physical 3D torso/directivity/booth propagation (`chestTilt = -0.34 M / -0.56 F`, `directivityDb = +2.15 M / -1.65 F`, `950 Hz` mid scoop + 13.5 kHz air-absorption LP), streaming single-stage `CHCV0007` (direct 48 kHz raw FDTD -> causal INT8 `DirectCausalMelV6-V9` + gentle causal DCT `1.16/1.22/0.08` + streaming symmetric `S2-V17d-Gold d=512, h=640, ft=3, LA=27` + 49-tap Kaiser 48↔24 split, with embedded `CHCV0004` non-48 kHz fallback) dynamic acoustic cavity filtering (`CHCF0010` + `CHCV0007` + `ProsodyBrainV5` embedded in `public/data/prosody-en.chcf.gz`), `READING_RATE = 1.06`, zero-mean male syllabic breath contrast, voiceless stop release burst compensation, and `Emotion` (`Neutral | Happy | Angry | Sad | Surprise`) physiological + prosodic overlays via `VoiceProfile::apply_emotion` & `EmotionProsodyConfig`**
  (keeping `set_spoken_english(false)` — singing, beatbox, creatures, oral consonant geometry, cavity bypass, and `1/k³` turbulence scaling — bit-identical to the constructor default). Check with
  `cargo test -p chimera --test voice_source`, `cargo test -p chimera --test voice_profile`, `cargo test -p chimera --test fricative_spectra`, and `cargo test -p chimera --test conformer`.
- **`chimera render daemon` flushes the cavity filter's full lookahead latency (`voice.cavity_latency_samples()`) just like `render text`** (preventing ~84–386 ms utterance-final truncation at 48 kHz). Check with
  `cargo test -p chimera-cli --test cli render_daemon_flushes_cavity_latency_at_48k`.

## Checks

| When you touch | Run |
|---|---|
| anything | `bun run test` and `bun run typecheck` |
| `crates/chimera/` sound | re-bless goldens (above); `cargo run --release -q -p chimera --example bench` against the previous commit |
| `crates/chimera-wasm/`, `src/wasm/`, `src/worklet/`, `src/main.tsx` | `bun run build && bun run preview`, then `bun tools/e2e.ts` |
| `src/ui/`, `src/show/`, CSS | `bun run lint:layout` |
| `src/rig/`, `src/ui/render/anatomy3d.ts`, `beams3d.ts` | `bun test tests/rig.test.ts`; look at `/rig.html` in `bun run dev` |
| `crates/chimera-plugin/`, `src/audio/`, `src/ui/store.ts`, `src/ui/singing.ts`, `src/ui/speech.ts`, `src/ui/pluginState.ts` | `bun run build`, `cargo build -p chimera-plugin --release --example ui_harness`, then `bun tools/plugin-e2e.ts` |
| the plugin's page or CSS | the harness (above), then `bun tools/layout-lint.ts --plugin --url http://127.0.0.1:8549/` |
| the plugin, on a branch that builds on CI | read the REAPER group in the run's log, screenshots included (`docs/plugin.md`, "Testing in a host") |
