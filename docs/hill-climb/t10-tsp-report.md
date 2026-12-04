> 丢失的 `t10/integrated` 上、实验 199 之前的说话人报告（训练 0.676）。不是本分支的基线。199 之后那棵树的总分是 0.757，见 [t10-handoff.md](t10-handoff.md)。

# Speech against real voices (TSP)

**Score 0.676 on the training speakers' sentences, 0.617 on the held-out speakers'.** 0 means every scored term is within one spread of the real speakers' centre. A real speaker, scored the same way against the other speakers, gets 0.277 (median over training speakers; 0.243 for the held-out speakers). Scored: level, sibilants, timing. Diagnostics, not scored: spectrum, formants, voice, voicing, intonation.

## female (score 1.038)

| group | cost |
|---|---|
| level | 0.78 |
| sibilants | 1.87 |
| timing | 0.47 |
| spectrum (diagnostic) | 1.09 |
| formants (diagnostic) | 1.00 |
| voice (diagnostic) | 1.27 |
| voicing (diagnostic) | 0.25 |
| intonation (diagnostic) | 1.03 |

### Scored terms with a cost

| term | people | spread | synth | cost |
|---|---|---|---|---|
| level ʃ | -6.98 | 1.65 | -17.80 | 5.54 |
| level tʃ | -8.76 | 1.50 | -17.58 | 4.88 |
| centroid z | 7072 Hz | 7 % | 5067 Hz | 4.04 |
| duration z | 0.95 | 0.10 | 0.57 | 2.78 |
| centroid ʃ | 4045 Hz | 6 % | 3376 Hz | 2.07 |
| level t | -16.80 | 2.38 | -24.03 | 2.05 |
| centroid s | 7414 Hz | 9 % | 5785 Hz | 2.04 |
| level h | -16.13 | 2.40 | -22.14 | 1.51 |
| level m | -4.83 | 1.50 | -8.38 | 1.36 |
| level w | -7.73 | 1.59 | -4.15 | 1.25 |
| level dʒ | -10.23 | 3.54 | -18.08 | 1.22 |
| duration ɹ | 0.74 | 0.10 | 0.53 | 1.18 |
| duration unstressed vowels | 0.59 | 0.10 | 0.81 | 1.13 |
| level p | -23.75 | 2.04 | -28.10 | 1.13 |
| duration k | 1.14 | 0.10 | 0.93 | 1.11 |
| duration h | 1.08 | 0.10 | 0.89 | 0.97 |
| duration stressed vowels, shortest tenth | 0.67 | 0.10 | 0.87 | 0.97 |
| level k | -21.24 | 2.74 | -26.61 | 0.96 |
| burst k | -12.88 | 2.06 | -16.73 | 0.87 |
| duration θ | 1.32 | 0.12 | 1.54 | 0.86 |
| duration b | 0.80 | 0.10 | 0.98 | 0.84 |
| duration tʃ | 1.57 | 0.13 | 1.33 | 0.83 |
| burst t | -10.17 | 2.20 | -14.01 | 0.75 |
| centroid dʒ | 4079 Hz | 10 % | 3461 Hz | 0.73 |
| duration n | 0.76 | 0.10 | 0.93 | 0.70 |
| duration stressed vowel before voiceless | 1.19 | 0.10 | 1.34 | 0.57 |
| duration f | 1.32 | 0.13 | 1.53 | 0.57 |
| duration p | 1.07 | 0.10 | 0.92 | 0.53 |
| burst p | -15.61 | 1.81 | -12.96 | 0.47 |
| articulation rate | 11.27 | 0.89 | 9.96 | 0.46 |
| centroid tʃ | 4006 Hz | 9 % | 3522 Hz | 0.46 |
| level n | -5.52 | 1.62 | -7.84 | 0.43 |
| level j | -5.70 | 2.08 | -8.63 | 0.41 |
| level ð | -22.07 | 2.08 | -24.96 | 0.39 |
| level v | -19.70 | 3.32 | -15.17 | 0.36 |
| level θ | -29.16 | 3.40 | -33.72 | 0.34 |
| duration stressed vowel before sonorant | 1.19 | 0.12 | 1.35 | 0.34 |
| duration stressed vowel before voiced | 1.50 | 0.18 | 1.72 | 0.27 |
| level s | -10.88 | 3.44 | -14.86 | 0.16 |
| level g | -20.39 | 2.23 | -22.65 | 0.01 |

### Worst paired tokens (training sentences)

Stressed vowels, shortest against the speaker's same vowel:

| recording | vowel | synth at | synth ms | speaker ms |
|---|---|---|---|---|
| FJ58_08 | ɪ | 1.1 s | 40.0 | 190.0 |
| FG40_05 | ɪ | 1.69 s | 30.0 | 110.0 |
| FB12_06 | ɔ | 0.34 s | 30.0 | 110.0 |
| FB08_07 | ɔ | 0.36 s | 50.0 | 170.0 |
| FA06_10 | ɔ | 2.84 s | 30.0 | 100.0 |
| FF31_08 | ɔ | 2.87 s | 30.0 | 100.0 |
| FA01_09 | ɔ | 0.24 s | 40.0 | 130.0 |
| FB09_02 | ɛ | 2.15 s | 70.0 | 210.0 |
| FF34_02 | aɪ | 0.92 s | 120.0 | 330.0 |
| FF31_07 | ɔ | 0.77 s | 40.0 | 110.0 |

Stop bursts, loudest against the speaker's same stop (dB re the stressed vowels):

| recording | stop | synth at | synth | speaker |
|---|---|---|---|---|
| FA04_07 | t | 2.43 s | -3.881 | -47.484 |
| FA01_02 | t | 0.84 s | -7.503 | -49.625 |
| FC15_04 | t | 1.62 s | -8.916 | -45.547 |
| FC16_07 | p | 2.97 s | -11.288 | -46.965 |
| FH46_08 | d | 1.08 s | -6.975 | -42.546 |
| FD24_06 | t | 1.78 s | -3.468 | -38.354 |
| FA04_09 | t | 1.0 s | -15.07 | -48.611 |
| FI50_02 | t | 1.13 s | -5.432 | -38.962 |
| FJ60_06 | t | 0.35 s | -10.879 | -44.381 |
| FG42_04 | t | 2.04 s | -20.944 | -54.334 |

### Diagnostics with a cost (not scored)

| term | people | spread | synth | cost |
|---|---|---|---|---|
| F2 u | 1572 Hz | 5 % | 1072 Hz | 6.57 |
| spectrum b | — | 2.54 | 13.95 | 4.50 |
| vowel band 1-2k | -10.82 | 1.92 | -21.11 | 4.36 |
| spectrum ð | — | 1.43 | 7.03 | 3.93 |
| spectrum p | — | 1.48 | 6.99 | 3.73 |
| spectrum k | — | 1.59 | 7.41 | 3.65 |
| F1 ɔ | 552 Hz | 7 % | 726 Hz | 3.23 |
| F2 æ | 1762 Hz | 5 % | 2171 Hz | 2.90 |
| voiced z | 0.33 | 0.11 | 0.74 | 2.81 |
| F1 æ | 859 Hz | 7 % | 687 Hz | 2.25 |
| spectrum h | — | 2.28 | 7.23 | 2.18 |
| spectrum g | — | 2.63 | 8.11 | 2.08 |
| voiced h | 0.31 | 0.10 | 0.03 | 1.81 |
| vowel band 2-4k | -16.39 | 2.74 | -23.99 | 1.77 |
| spectrum tʃ | — | 2.34 | 6.39 | 1.74 |
| spectrum t | — | 1.76 | 4.42 | 1.52 |
| F2 ɔ | 938 Hz | 10 % | 1179 Hz | 1.47 |
| spectrum d | — | 1.83 | 4.18 | 1.29 |
| spectrum z | — | 3.17 | 7.07 | 1.23 |
| spectrum s | — | 2.94 | 6.53 | 1.22 |
| F1 ɝ | 550 Hz | 5 % | 608 Hz | 1.03 |
| f0 range | 8.47 | 2.19 | 4.03 | 1.03 |
| spectrum u | — | 3.87 | 7.80 | 1.02 |
| F1 i | 383 Hz | 8 % | 444 Hz | 1.00 |
| F2 ɑ | 1275 Hz | 5 % | 1414 Hz | 0.96 |
| spectrum f | — | 1.88 | 3.64 | 0.94 |
| spectrum ʃ | — | 3.12 | 5.71 | 0.83 |
| vowel band .5-1k | -3.43 | 1.00 | -1.60 | 0.82 |
| spectrum dʒ | — | 3.30 | 5.92 | 0.79 |
| voiced ð | 0.34 | 0.10 | 0.52 | 0.78 |

## male (score 0.314)

| group | cost |
|---|---|
| level | 0.41 |
| sibilants | 0.16 |
| timing | 0.37 |
| spectrum (diagnostic) | 1.18 |
| formants (diagnostic) | 0.68 |
| voice (diagnostic) | 1.06 |
| voicing (diagnostic) | 0.49 |
| intonation (diagnostic) | 0.71 |

### Scored terms with a cost

| term | people | spread | synth | cost |
|---|---|---|---|---|
| duration z | 0.92 | 0.10 | 0.61 | 2.13 |
| level ʃ | -8.88 | 1.65 | -13.30 | 1.67 |
| duration k | 1.22 | 0.10 | 0.96 | 1.58 |
| duration θ | 1.45 | 0.12 | 1.73 | 1.47 |
| level θ | -23.88 | 3.40 | -32.02 | 1.40 |
| level tʃ | -10.86 | 1.50 | -14.22 | 1.24 |
| level w | -7.29 | 1.59 | -3.76 | 1.21 |
| level h | -17.36 | 2.40 | -22.20 | 1.02 |
| burst p | -13.90 | 1.81 | -10.27 | 1.00 |
| duration stressed vowels, shortest tenth | 0.65 | 0.10 | 0.85 | 0.99 |
| burst b | -8.97 | 3.30 | -2.54 | 0.95 |
| burst k | -10.50 | 2.06 | -14.37 | 0.88 |
| duration unstressed vowels | 0.59 | 0.10 | 0.78 | 0.87 |
| level k | -19.41 | 2.74 | -24.50 | 0.86 |
| duration p | 1.14 | 0.10 | 0.96 | 0.71 |
| duration dʒ | 1.28 | 0.15 | 1.03 | 0.65 |
| level g | -18.26 | 2.23 | -21.85 | 0.61 |
| level v | -19.38 | 3.32 | -14.18 | 0.57 |
| level t | -17.22 | 2.38 | -20.69 | 0.46 |
| centroid ʃ | 3134 Hz | 6 % | 3413 Hz | 0.46 |
| duration n | 0.77 | 0.10 | 0.91 | 0.44 |
| duration t | 0.91 | 0.10 | 0.77 | 0.43 |
| burst, final stops | -15.72 | 3.46 | -10.80 | 0.42 |
| duration stressed vowel, final | 2.33 | 0.38 | 2.86 | 0.40 |
| articulation rate | 11.29 | 0.89 | 10.06 | 0.38 |
| duration ð | 0.54 | 0.10 | 0.67 | 0.36 |
| level j | -6.42 | 2.08 | -9.01 | 0.25 |
| duration stressed vowel before voiceless | 1.15 | 0.10 | 1.27 | 0.23 |
| centroid z | 5117 Hz | 7 % | 4718 Hz | 0.22 |
| duration b | 0.91 | 0.10 | 1.03 | 0.22 |
| duration stressed vowel before sonorant | 1.12 | 0.12 | 1.25 | 0.14 |
| centroid dʒ | 3072 Hz | 10 % | 3416 Hz | 0.12 |
| burst d | -10.42 | 1.50 | -8.75 | 0.11 |
| level n | -5.66 | 1.62 | -7.44 | 0.10 |
| duration h | 1.00 | 0.10 | 0.89 | 0.08 |
| level dʒ | -10.55 | 3.54 | -14.31 | 0.07 |
| duration ʃ | 1.66 | 0.18 | 1.46 | 0.06 |

### Worst paired tokens (training sentences)

Stressed vowels, shortest against the speaker's same vowel:

| recording | vowel | synth at | synth ms | speaker ms |
|---|---|---|---|---|
| MF34_02 | aɪ | 0.94 s | 50.0 | 260.0 |
| MD21_02 | ʊ | 0.35 s | 40.0 | 180.0 |
| MH44_05 | ʊ | 0.71 s | 30.0 | 100.0 |
| MB09_07 | ɪ | 0.89 s | 70.0 | 220.0 |
| MH45_03 | ɛ | 0.58 s | 60.0 | 180.0 |
| MI52_03 | ɛ | 0.56 s | 50.0 | 150.0 |
| MG38_03 | ɛ | 0.88 s | 30.0 | 90.0 |
| MD19_07 | aɪ | 0.55 s | 60.0 | 170.0 |
| MF31_06 | aɪ | 2.03 s | 40.0 | 110.0 |
| MI51_07 | i | 1.69 s | 100.0 | 270.0 |

Stop bursts, loudest against the speaker's same stop (dB re the stressed vowels):

| recording | stop | synth at | synth | speaker |
|---|---|---|---|---|
| MA04_07 | t | 1.02 s | -1.996 | -45.741 |
| MI49_08 | t | 2.37 s | -1.27 | -44.369 |
| MH44_05 | t | 1.8 s | -3.01 | -44.265 |
| MA04_07 | t | 2.42 s | -6.194 | -47.186 |
| MJ56_07 | p | 2.66 s | -10.703 | -49.928 |
| MC15_04 | t | 1.62 s | -5.727 | -44.935 |
| MD21_08 | t | 1.15 s | -5.574 | -43.424 |
| MC13_02 | t | 2.39 s | -3.1 | -40.566 |
| MB11_04 | t | 1.87 s | -15.164 | -52.556 |
| MB07_07 | t | 0.49 s | -2.93 | -39.844 |

### Diagnostics with a cost (not scored)

| term | people | spread | synth | cost |
|---|---|---|---|---|
| F2 u | 1555 Hz | 5 % | 1111 Hz | 5.64 |
| spectrum b | — | 1.78 | 10.98 | 5.15 |
| vowel band 1-2k | -10.65 | 1.92 | -20.96 | 4.37 |
| spectrum p | — | 1.46 | 6.08 | 3.17 |
| spectrum k | — | 1.91 | 7.52 | 2.94 |
| voiced z | 0.34 | 0.11 | 0.73 | 2.67 |
| spectrum ð | — | 1.70 | 6.14 | 2.62 |
| spectrum g | — | 2.30 | 8.10 | 2.52 |
| voiced w | 0.55 | 0.10 | 0.89 | 2.35 |
| voiced ð | 0.35 | 0.10 | 0.68 | 2.21 |
| spectrum s | — | 2.07 | 6.52 | 2.15 |
| spectrum h | — | 2.30 | 6.59 | 1.87 |
| spectrum t | — | 1.23 | 3.53 | 1.86 |
| F2 æ | 1441 Hz | 5 % | 1676 Hz | 1.82 |
| F1 ɔ | 485 Hz | 7 % | 579 Hz | 1.74 |
| spectrum z | — | 2.30 | 5.65 | 1.45 |
| vowel band 2-4k | -18.56 | 2.74 | -24.90 | 1.32 |
| spectrum tʃ | — | 2.08 | 4.49 | 1.16 |
| spectrum f | — | 2.02 | 4.17 | 1.06 |
| F2 ɪ | 1788 Hz | 5 % | 1973 Hz | 1.04 |
| voiced l | 0.72 | 0.10 | 0.92 | 1.04 |
| spectrum ɔ | — | 3.67 | 7.36 | 1.00 |
| spectrum u | — | 3.71 | 7.41 | 1.00 |
| spectrum ŋ | — | 3.40 | 6.71 | 0.97 |
| spectrum d | — | 1.54 | 2.98 | 0.94 |
| spectrum v | — | 2.14 | 4.10 | 0.92 |
| voiced ŋ | 0.81 | 0.10 | 1.00 | 0.91 |
| F1 ʊ | 441 Hz | 5 % | 482 Hz | 0.87 |
| spectrum ɹ | — | 3.00 | 5.54 | 0.84 |
| spectrum w | — | 2.60 | 4.74 | 0.82 |


## Verdict against out/hill/best/tsp/score.json

**WORSE** (training score -0.057)
- female duration h: cost 0.00 → 0.97
- female duration k: cost 0.00 → 1.11
- female duration p: cost 0.00 → 0.53
- female duration stressed vowel before voiceless: cost 0.00 → 0.57
- female duration stressed vowels, shortest tenth: cost 0.00 → 0.97
- female duration tʃ: cost 0.00 → 0.83
- female duration unstressed vowels: cost 0.00 → 1.13
- female duration z: cost 1.46 → 2.78
- female level p: cost 0.00 → 1.13
- female level t: cost 1.31 → 2.05
- female level tʃ: cost 4.12 → 4.88
- female level ʃ: cost 4.74 → 5.54
- male burst b: cost 0.20 → 0.95
- male burst k: cost 0.16 → 0.88
- male duration dʒ: cost 0.00 → 0.65
- male duration k: cost 0.05 → 1.58
- male duration p: cost 0.00 → 0.71
- male duration stressed vowels, shortest tenth: cost 0.00 → 0.99
- male duration unstressed vowels: cost 0.00 → 0.87
- male duration z: cost 0.91 → 2.13
- male level h: cost 0.00 → 1.02
- male level k: cost 0.25 → 0.86
- male level tʃ: cost 0.00 → 1.24
- male level w: cost 0.45 → 1.21
- male level ʃ: cost 0.82 → 1.67
- male level θ: cost 0.00 → 1.40

## Against the Nov 21 baseline (out/hill/best/tsp)

The mean training score fell 0.733 → 0.676 and the held-out score 0.777 → 0.617 (female 1.060 → 1.038, male 0.407 → 0.314). Lower is closer to the speakers. The verdict above is still **WORSE**: any scored term that rose by more than the slack fails the run, and the level and duration regressions in that list do.

| group | female Nov 21 | female now | male Nov 21 | male now |
|---|---:|---:|---:|---:|
| level | 0.72 | 0.78 | 0.22 | 0.41 |
| sibilants | 2.19 | 1.87 | 0.80 | 0.16 |
| timing | 0.27 | 0.47 | 0.20 | 0.37 |
| spectrum (diagnostic) | 1.25 | 1.09 | 1.54 | 1.18 |
| formants (diagnostic) | 1.29 | 1.00 | 1.05 | 0.68 |
| voice (diagnostic) | 0.97 | 1.27 | 1.15 | 1.06 |
| voicing (diagnostic) | 0.25 | 0.25 | 0.38 | 0.49 |
| intonation (diagnostic) | 1.28 | 1.03 | 0.83 | 0.71 |

Female sibilant centroids moved toward the speakers and are still low. Female postalveolar levels moved the other way.

| term | people | Nov 21 synth (cost) | now (cost) |
|---|---:|---:|---:|
| female centroid z | 7072 Hz | 4611 Hz (5.45) | 5067 Hz (4.04) |
| female centroid s | 7414 Hz | 5356 Hz (2.98) | 5785 Hz (2.04) |
| female centroid ʃ | 4045 Hz | 3454 Hz (1.68) | 3376 Hz (2.07) |
| female level ʃ | −6.98 dB | −16.47 (4.74) | −17.80 (5.54) |
| female level tʃ | −8.76 dB | −16.43 (4.12) | −17.58 (4.88) |
| female level dʒ | −10.23 dB | −16.87 (0.88) | −18.08 (1.22) |
| female duration z | 0.95 | 0.70 (1.46) | 0.57 (2.78) |
| male centroid s | 5725 Hz | 4777 Hz (1.21) | 5382 Hz (0.00) |
| male centroid z | 5117 Hz | 4360 Hz (1.42) | 4718 Hz (0.22) |
| male level ʃ | −8.88 dB | −11.90 (0.82) | −13.30 (1.67) |
| male level tʃ | −10.86 dB | −11.70 (0.00) | −14.22 (1.24) |

Female top 10 scored costs now: level ʃ 5.54, level tʃ 4.88, centroid z 4.04, duration z 2.78, centroid ʃ 2.07, level t 2.05, centroid s 2.04, level h 1.51, level m 1.36, level w 1.25. Notable diagnostics: F2 u 6.57 (was 5.10), vowel band 1–2 kHz 4.36, voiced z 2.81 (0.74 vs speakers 0.33), spectrum tʃ 1.74, F1 i 1.00 (was 1.60).

Male top scored costs now: duration z 2.13, level ʃ 1.67, duration k 1.58, duration θ 1.47, level θ 1.40, level tʃ 1.24, level w 1.21, level h 1.02, burst p 1.00, shortest-tenth stressed vowels 0.99. Male sibilant centroids are inside a spread (s cost 0, z cost 0.22). Notable diagnostics: F2 u 5.64, spectrum b 5.15, vowel band 1–2 kHz 4.37, voiced z 2.67.
