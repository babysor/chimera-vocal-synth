## 1. Direct verdict — Can strict Plan B close the gap?

**NO. I would stop treating strict Plan B as a credible route to 3.69.**

My estimated practical ceiling with `RouteA_v6_p3` frozen is **3.17–3.21 UTMOSv2**, another `+0.02–0.06` beyond P6. This is an engineering forecast, not a mathematically provable ceiling on a learned perceptual metric.

P6 captured just `0.025 / 0.568 = 4.4%` of the original s80 gap. Closing the remainder requires **21.7× its entire improvement** over raw.

Three fundamental limitations explain the listening results.

**(a) Glottal buzz and excitation realism.** For a locally constant filter gain applied to harmonic and noise components,

\[
\mathrm{HNR}_{out}
=10\log_{10}\frac{|H|^2P_h}{|H|^2P_n}
=\mathrm{HNR}_{in}.
\]

A smooth filter can improve harmonic tilt, but cannot independently populate the interharmonic floor or reproduce physiological cycle-to-cycle closure variation.

One important correction to our premise. HNR is exactly invariant under common gain. Frequency-dependent weighting can change integrated HNR, and time-varying filters can generate modulation sidebands. Neither mechanism provides convincing independent control over glottal aspiration and contact dynamics.

**(b) Hollow formant ringing.** Consider a 1 kHz resonance with a 40 Hz bandwidth. Its amplitude decay constant is approximately

\[
\tau=\frac{1}{\pi B}=7.96\text{ ms}.
\]

A smooth ERB envelope whose local control spacing substantially exceeds that bandwidth cannot accurately cancel the resonance without affecting neighboring frequencies. A 6 dB cut leaves 6–12 dB of a hypothetical 12–18 dB peak with unchanged shoulders. Accurate damping requires sufficiently resolved pole cancellation or changes to the tract itself.

**(c) Consonant aerodynamics.** The clamp permits amplitude multiplication between approximately `0.501×` and `1.995×`. Missing energy remains missing under the stated multiplier model. Weak labiodental turbulence, inadequate oral-pressure accumulation, incorrect release timing and detached sibilant jets originate upstream of the filter.

The blind results are consistent with these limitations. Both listeners unanimously preferred CHCV0008 across all six sentences. P6 improved relative preference while leaving the dominant defects recognizable.

## 2. Quantitative attribution of the remaining 0.543 gap

My proposed engineering attribution is below. These are **prioritization estimates**, since the existing comparisons cannot experimentally isolate each mechanism.

| Defect family | Share | UV2 gap | Principal evidence |
|---|---:|---:|---|
| Wideband radiation and spectral tilt | 7% | 0.040 | P1/P6 gains, residual LTAS |
| Glottal excitation realism | **39%** | **0.210** | Persistent periodic buzz, hard closure, insufficient breath integration |
| Tract damping and formant transitions | **26%** | **0.140** | Hollow, rigidly resonant vowels |
| Consonant aerodynamics | **24%** | **0.130** | Detached frication, weak `/f/`, clicky releases, WER deficit |
| Natural dispersion and room contribution | 4% | 0.023 | Plausible secondary contribution, weakly evidenced |
| **Total** | **100%** | **0.543** | |

I assign **89% to excitation, resonance and consonant physics combined**.

CHCV0008's `0.038` coherence demonstrates substantial waveform transformation. It does not establish that phase dispersion itself explains its advantage. Likewise, the shared prosody plan makes prosody a low-priority intervention for this particular gap.

## 3. Remaining strict Plan B quick wins — maximum two days

**One final controlled variant is worthwhile.**

P1's female failure is acoustically plausible. The female LTAS has a `−6.8 dB` deficit at 5 kHz alongside `+4.7–4.8 dB` excess at 12–16 kHz. A static 5 kHz boost indiscriminately exposes harmonic roughness and turbulent hiss whenever that region already contains objectionable energy.

P6's conditional filtering plausibly explains its `4–2` preference over raw and `5–1` over P1. Antigravity's results strengthen the directional evidence. Six sentences still provide limited statistical resolution.

I would test **P6-Cap** with:

- Causal voicing and turbulence estimation from existing physical state.
- Above 4 kHz, a smooth `0 dB` amplification ceiling during strong turbulence.
- A `+1–2 dB` ceiling during high-F0 voiced excitation.
- Preserved attenuation capability for excessive male HF energy.
- Smooth gain transitions with minimum-phase reconstruction retained.

**Expected incremental gain: `+0.00–0.02` UV2**, with `+0.03` an optimistic outcome and potentially better female preference.

P6 already trails P1 by `0.039` UTMOST and two percentage points of s80 WER. Its dev16 score also trails raw by `0.029`. Further model scaling has poor justification. Evaluate this single variant on independent development material and fresh blind sentences, keeping evaluation sets untouched.

## 4. Fastest high-leverage roadmap toward 3.4–3.6+

All estimates below are prospective, measured against P6's `3.150` baseline. Individual gains overlap.

### Path A — Upgrade FDTD physics and retain all four guardrails

| Priority | Intervention | Estimated ΔUV2 | Effort |
|---|---|---:|---:|
| 1 | Glottal contact, aspiration and HNR | +0.05–0.11 | 4–7 days |
| 2 | Wall losses and formant damping | +0.025–0.065 | 3–6 days |
| 3 | Pressure-driven consonant jets and releases | +0.04–0.09 | 1–3 weeks |

**Glottis first.** Improve pressure-conditioned contact velocity, soft return, posterior leakage and cycle-synchronous aspiration. Measure F0-conditioned H1*–H2*, CPP, spectral tilt and bandwise HNR against real speech. Avoid indiscriminate jitter injection.

**Tract second.** Measure frozen-geometry F1–F3 bandwidths and impulse-response decay before retuning passive mucosal and viscothermal losses. Preserve moving formant trajectories.

**Consonants third.** Couple stop release to accumulated pressure and evolving constriction area. Improve incisor jet impingement for sibilants and distributed lip–teeth turbulence for `/f/`.

My realistic combined forecasts are **3.20–3.28 within 1–2 weeks** and **3.28–3.41 within 1–2 months**. All four guardrails survive.

### Path B+ — Permit one narrowly defined relaxation

| Intervention | Estimated ΔUV2 | Effort | Physics status |
|---|---:|---:|---|
| **State-conditioned aperiodic residual** | **+0.05–0.13** | **5–10 days** | Relax #3 |
| Pitch-synchronous nonlinear pulse shaping | +0.03–0.08 | 1–2 weeks | Changes voiced waveform and violates #2 |
| Higher-resolution pole-zero damping | +0.02–0.06 | 3–7 days | Relax #2 |

The **aperiodic residual** offers the strongest potential return. Predict bounded aspiration and turbulence energy envelopes from physical state, drive stochastic excitation through acoustically appropriate source locations, and retain the original voiced FDTD component. Keep text, emotion, GAN and MOS supervision entirely excluded.

The ±6 dB clamp would remain on the original multiplier. An additive residual necessarily requires an explicit exception if that bound applies to the total output/input ratio.

Combined with successful Path A improvements, **3.35–3.45 is a plausible stretch target over several weeks**. I would make no commitment to `3.55+` without new experimental evidence.

**My recommendation to Antigravity:** freeze P6 after one capped-gain ablation. Spend the next engineering week exclusively on glottal contact and physically coupled aspiration. That directly attacks the largest shared perceptual defect, preserves CHIMERA's physical-modeling identity, and gives us the clearest evidence about whether relaxing Guardrail #3 will ultimately be necessary.