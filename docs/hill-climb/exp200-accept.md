# Experiment 200: kept

> `chimera compare tsp` and `tools/tsp/` were removed on 2026-12-04 (log.md, "Between batches:
> the speakers' judge is removed"). The commands below that use them run at `f39d4ad` or earlier.

The three levers are the human airway now. `CHIMERA_SPEECH_STYLE` still sets
the plan and the other voice fields; `noiseScaleK`, `noLatTeeth`, `noLatConstr`
and `teethRadExp` are refused, because those three are no longer a switch.
Supraglottal noise scales as 1/k³, a lateral no longer drives the teeth or the
midline hiss, and the teeth source's radiated level is flat in frequency
(`teethRadExp` 0.5). The numbers below are what decided the keep, measured while
the levers were still a switch. The log entry is experiment 200 in [log.md](log.md).

The lost tree's phone-error table (Meta 0.1910 → 0.1838, HuBERT 0.2095 → 0.2021,
TSP 0.757 → 0.647) was measured after experiment 199, on an engine this branch is
not. Do not treat those numbers as this branch's target. This branch's bar is a
fresh `zero` run of this binary. The lost tree's record through experiment 199 is
[t10-handoff.md](t10-handoff.md).

`compare tsp` and `tools/asr/speech_wer.py` both speak through `render::say`, so
the variable is read. `consonant_artifacts` builds its own voice and does not, so
it only certifies the switch left off.

## Candidates

| id | `CHIMERA_SPEECH_STYLE` | what it is | this laptop, `/ɑ C ɑ/`, 4–9 kHz, on − off | accept if |
|---|---|---|---|---|
| `zero` | unset | this binary, the baseline | — | measure first; nothing to keep |
| `nolat` | `{"noLatTeeth":1,"noLatConstr":1}` | a lateral no longer drives the teeth or the midline hiss | not run alone | speakers BETTER against `zero`, and `/l/` in *slid*, *small*, *milk* is still `/l/` |
| `k3` | `{"noiseScaleK":3,"noLatTeeth":1,"noLatConstr":1,"teethRadExp":0.5}` | `nolat`, plus supraglottal noise × 1/k³ (male ×1, female ×1.37, +2.75 dB) and teeth radiation flattened in frequency (`teethRadExp` 0.5) | female `/ʃ/` +4.68, `/tʃ/` +5.48, `/s/` +4.00, `/l/` −4.61 dB; male `/ʃ/` +2.50, `/tʃ/` +3.16, `/s/` +1.54, `/l/` −2.86 dB | speakers BETTER against `zero`; female `/ʃ tʃ/` up without a hiss that replaces the vowel; male `/ʃ tʃ/` not harsh; `/s/` may rise more than the +2.75 dB scale alone (it did here) — a broken `centroid s` or `level s` rejects it |

`k3` is the one worth the GPU time. `nolat` is the ablation if `k3` breaks a term: it says whether the lateral fix or the level fix did it.

The on/off probe (`sib200_probe`) went with the switch.

## Do not rerun

Tried on the lost tree and rejected. The switches for the first three still parse and do nothing useful; leave them unset.

| tried | why it stays out |
|---|---|
| `teethRadExp` 0.8 or 1.0 | TSP fell further, then the male final `/t/` hissed (`green chair` → `green shirt`) and the burst term broke |
| `noiseScaleK` 4 with the same radiation fix | a tenth of TSP better than 3, and 3 is the exponent the `Re²` scaling actually has |
| `teethScaleK` without the constriction | both recognisers there got worse; `/f v p t k/` need the same scale |
| `gridSmin`, `teethBranchFix`, `lipProt` −0.35 | no clear gain, or one voice up and the other down |

## On the GPU

Data once: `tools/tsp/fetch.sh`, `tools/tsp/setup.sh`, `tools/asr/setup.sh`. Build `cargo build --release -p chimera-cli`.

```sh
target/release/chimera compare tsp ~/datasets/tsp out/hill/exp200/zero

CHIMERA_SPEECH_STYLE='{"noiseScaleK":3,"noLatTeeth":1,"noLatConstr":1,"teethRadExp":0.5}' \
  target/release/chimera compare tsp ~/datasets/tsp out/hill/exp200/k3 \
  --against out/hill/exp200/zero/score.json

~/.cache/chimera-asr/.venv/bin/python tools/asr/speech_wer.py out/hill/exp200/wer-zero
CHIMERA_SPEECH_STYLE='{"noiseScaleK":3,"noLatTeeth":1,"noLatConstr":1,"teethRadExp":0.5}' \
  ~/.cache/chimera-asr/.venv/bin/python tools/asr/speech_wer.py out/hill/exp200/wer-k3 \
  --against out/hill/exp200/wer-zero/wer.json

cargo test -p chimera --test consonant_artifacts
```

Speakers decide: BETTER is a training score down at least 0.01 with no scored term broken. If that is not BETTER, stop. Whisper guards: not WORSE (at most 3 points above `wer-zero` on the training sentences). Held-out is reported and does not select. The singer is not on this path; the switch is only applied in `say`.

Then listen, both voices, synth of `k3` against `zero`. Training sentences only:

| listen for | sentence |
|---|---|
| `/l/` still `/l/`, not a hiss | The birch canoe slid on the smooth planks. |
| `/l/` | The small river eats the black chain. |
| `/l/` | The thin road hears a loud milk. |
| female `/ʃ/`, and `/s/` not turned into `/ʃ/` | Glue the sheet to the dark blue background. |
| `/tʃ/` not a bare `/t/` | The small river eats the black chain. |
| `/dʒ/` | The juice of lemons makes fine punch. |
| male final `/t/` not a hiss | The green chair drinks the late song. |

Kept as `k3`: the default airway, the switch deleted. `nolat` was not run alone; the lateral fade landed with the level fix.
