## §2 High-Risk Operation Gate — v7r6

**Scope:** Read-only review of the nine authorized files. No edits, execution, GPU tests or fleet changes. Runtime parity remains unverified.

### 1. Restore voiced_period + L_vowel + L_event — P0

- `teacher_enc_v7.py:273–357` omits all three terms and skips the filtered 1024-point STFT. Restore the existing `loss_v7.py:403–490` implementations while preserving absolute mel/MRSTFT.
- **Proposed missing-ρ computation** on the 48 kHz clock, using `clean_x, clean_y` from `_clean_pair` and `s = slice(2, 2+N)` for N complete analysis windows.
  - `wx, wy = [z.unfold(1, v2.WINDOW, v2.HOP) for z in (clean_x, clean_y)]`
  - `lag(f) = round(48000 / clamp(f,55,420)).long().clamp(115,872)`
  - `rho = v2._periodicity(wx, lag(f0_gt[:,s])).detach()`
  - `r_pred = v2._periodicity(wy, lag(controls["f0_hz"][:,::2][:,s].detach()))`
  - `L_period = masked_mean(relu(rho-r_pred-.05), support)`
- Preserve `_grain_mask(voiced & pitch_valid, rho, counts)`, complete windows, predicted F0 >55 Hz and immutable base voicing >.5. D1 crops currently supply no measured pitch. Require aligned target F0/VUV or a separately validated target-only estimator. Historical ρ preprocessing cannot be certified from these files.
- **Gradient gate** — FP32 periodicity, finite normalization on silent windows, zero empty-support loss, detached target/lags, live generated-waveform gradients through FDTD. Require finite, nonzero gradients on an active deficit and retain norm clipping at 1.
- Restore 1024-point vowel envelopes and 256/512-point release losses using immutable trace labels. Contact BCE only with explicit targets.
- **Starting weights** `(period, vowel, event) = (.05,.04,.075)` — half existing V7 weights. Keep other weights unchanged. These are proposed starting values. The one-sided periodicity hinge cannot suppress excessive periodic buzz alone. Gate on dev WER/mel, flutter and dual-order listening before increasing.

### 2. Reference / Multi-Speaker — P0

- Both `teacher_enc_v7.py:171` and `brain_v7.py:609` hardcode `z=0`. `physical_controls():480–483` also overwrites supplied body/glot/prop values. Wiring the encoder alone is insufficient.
- Require immutable enrollment manifests keyed by corpus, speaker and query ID. Exactly three distinct, valid same-speaker recordings, disjoint from query recording, overlapping crops, duplicate transcripts and excluded evaluation material. Reject shortages. V4 otherwise silently averages fewer clips or returns zero.
- Use `z_mean` for `cond=z`. Apply speaker physical deltas once against anchored profiles, with one final bounded mapping. Freeze overlapping global residual coordinates or initially enable conditioning alone. Avoid stacking independent tract-length excursions.
- Stage 1 and Stage 2 must consume identical enrollment IDs, features, masks and normalization. Copy and freeze learned encoder/static mappings for pure-`u*`. Current `_load_teacher()` copies only optional static profile parameters.
- Verify disabled-path bit-exact controls and PCM against r5 with identical noise and zero residuals. Current first-step `u==0` checks do not establish waveform parity.

### 3. Real-F0 GT inversion — P0

- `brain_v7.py:514` permits only ±3 semitones. The supplied male discrepancy is **+4.84 st**, female **+3.02 st**. Retargeting the baseline is necessary.
- Construct the full-utterance 200 Hz carrier before cropping. Preserve exact coincident 100 Hz knots and use log-F0 interpolation between adjacent valid voiced knots. Maintain a continuous positive carrier across UV boundaries with separate voicing/pressure gating. Never interpolate toward zero or reset glottal phase.
- Synchronize plan F0, physical sidecar and trust-region baseline. Preserve native bandwidth metadata at 44.1/48/24 kHz for Hi-Fi TTS/VCTK/LibriTTS-R respectively.
- Keep `detach_f0_waveform=True`. Optional `_source_terms()` supervises live control F0 and voiced slopes. With GT already injected, the correct pitch residual is approximately zero. Never label interpolated UV carrier values as voiced GT.
- **Critical inference fix:** `render_prosody_v2_ab.py:52–76,99` conflates acoustic and wire anchors. Pass disjoint `ref_f0_hz` to ProsodyBrain `anchor_hz`, retain Rust wire BASE 84.5/168 Hz, and verify sex, resolved clock and contour parity. GT versus predicted contour distribution mismatch remains an empirical risk.

### 4. Widened physical cages — P0/P1

- `dyn6=wide` exists. Length `.03` and contact `6.5` remain hardcoded (`brain_v7.py:243,485`). Version actual bounds and checkpoint contracts together.
- At `u=0`, `gain=delta=off=0`, hence `expm1(0)=0`. Contact geometry is identity for either bias. Verify wide clamps leave every baseline unchanged and test shortest-length CFL at radius `.06`.
- **P0 closure bleed is real.** At zero contact delta, sealed gain coupling rises from `σ(-6.5)=.00150` to `σ(-3.5)=.02931` — 19.5×.
- With `x=.99×CLOSED` and `gain=1`, bias 3.5 produces `1.027×CLOSED`, opening the seal and potentially changing jet eligibility and stop timing. Exact-zero seals remain below threshold under gain alone.
- Keep 6.5 as rollback default. Require centered sealed-gain coupling or demonstrated seal/release parity before promoting 3.5. Preserve live contact gradients.

### 5. D2 Kokoro phoneme alignment — P0

- **Feasible.** `build_d2_kokoro_targets.py:64–84` already validates `sum(pred_dur)×600 == len(wav24k)`. Each 40 Hz tick equals 25 ms, 1,200 storage samples or five physical knots.
- Current implementation discards phone durations and redistributes word spans using Rust weights. `resolve_plan():203–208` accepts word-boundary equality even with incorrect internal phone boundaries.
- Persist chunk-local phonemes, durations and offsets. Account explicitly for BOS/EOS, stress, punctuation, whitespace, affricates, pronunciation differences and Rust `isDiph` expansion.
- Require monotonic word-constrained many-to-many mapping, complete duration accounting and resolved per-parent boundary checks after Rust scaling/breath compensation. Reject ambiguous mappings.
- Prefer native durations for synthesized targets. Use MFA as an independent acoustic alignment audit where needed. Retain the existing word-aligned bundle as rollback, with separately versioned outputs.

### 6. Fleet and rollback — P0

- Leave `$ROOT/repo_v7r5` untouched. Isolate `$ROOT/repo_v7r6`, imports, build caches, manifests, checkpoints, outputs and writers. Reject incompatible resume contracts.
- Let `12_v7r5` (965594) finish s250, then run `16_v7r5` pure-`u*` against the complete s250 checkpoint with positive motor weight and `u_only_steps == steps`. Treat 12 minutes as an estimate.
- Keep `15_v7r5` (959120) running until r6 unit, identity, gradient, enrollment, F0 and cage parity gates pass and the replacement is staged.
- At authorized cutover, verify ownership, checkpoint completeness and exact child PID. Signal only that `torchrun` child through overlapping `srun`. Never cancel the queue-loop allocation.
- On failed startup, parity, throughput or quality gates, restore the last complete r5 configuration/checkpoint. Preserve r6 evidence separately.

VERDICT: GO-WITH-FIXES