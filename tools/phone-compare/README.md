# phone-compare: a second recogniser, asked specific questions

Experiment 166. The full write-up, the ear-labelled questions and the pass
bars (written before the second model was run) are in
[`docs/hill-climb/recognizer-166.zh.md`](../../docs/hill-climb/recognizer-166.zh.md).

This is **not a judge**. Nothing here keeps or reverts a hill-climb step.
The current judge (`tools/phone-post/`, Meta wav2vec2 espeak int8) is used
read-only; its per-frame log-probs are now kept on disk so new questions
can be asked of saved frames instead of re-running the model.

```sh
bash tools/phone-compare/setup.sh   # once; stops at the Koel gate if not logged in
PY=~/.cache/chimera-phone-compare/.venv/bin/python   # or the asr gpu-venv python for Meta-only

$PY tools/phone-compare/compare.py frames --backend meta-int8 \
    --out out/hill/phone-compare/meta-int8 out/hill/listen/judge156/*.wav
$PY tools/phone-compare/compare.py frames --backend hubert \
    --out out/hill/phone-compare/hubert out/hill/listen/judge156/*.wav
$PY tools/phone-compare/compare.py gate --backend hubert \
    --bars tools/phone-compare/gate.json --synth-dir out/hill/xbench/render
$PY tools/phone-compare/compare.py frames --backend koel \
    --out out/hill/phone-compare/koel out/hill/listen/judge156/*.wav
$PY tools/phone-compare/compare.py ask \
    --frames out/hill/phone-compare/meta-int8 --frames out/hill/phone-compare/koel \
    --questions tools/phone-compare/questions.json \
    --out out/hill/phone-compare/report.json
```

Backends: `meta-int8`, `meta-fp32`, `hubert` (the fixed second recogniser:
HuBERT-base phoneme CTC, int8 ONNX, Apache-2.0, sha256 pinned in `setup.sh`),
`koel` (KoelLabs/xlsr-english-01,
gated AGPL-3.0; weights only ever in the HF cache), `hf:<model-id>`.
Model weights are never committed. Kaldi GOP is the heterogeneous fallback
named in the experiment doc; it is deliberately not implemented here.

## Token mapping (`to_arpa`)

The Meta model emits espeak variants that are the same English phone:
`ɻ, r̩, ɪɹ, ɑːɹ, ɨ, ɐ, n̩, ɫ, kʰ, oɪ` and the like. `to_arpa` maps them
(`ɻ -> R`, `ɪɹ -> IH R`, `ɑːɹ -> AA R`, syllabics, aspiration marks) instead
of dropping them as `UNK`. Before this, on the 1312 TSP recordings in
`out/hill/j11_reals.json` the current model's real-speech recall read
AA 0.498, AO 0.205, R 0.609, AH 0.782 (1196 UNK tokens); after, it reads
AA 0.781, AO 0.750, R 0.911, AH 0.914 and its real phone error is 0.067,
level with HuBERT's 0.069 in the same pipeline. Screens that decode through
`greedy_arpa` (the `out/hill` screen scripts) will therefore read higher on
R/AH/AO/OY than the numbers in the hill-climb log: that is the extraction,
not the engine, and a screen cited against an old log entry needs a fresh
baseline.

## GOP extraction (`gop`)

Free decoding asks the wrong question when the text is known (TSP sentences,
the synth's intended phones): one greedy deletion misaligns the whole string.
`compare.py gop` runs CTC forward-backward on the known sequence and scores
each phone on its core frames (posterior at least half its peak) as
log p(phone) − log p(strongest rival), where every vocab token whose
`to_arpa` contains the phone counts as the phone (Meta writes `ɑːɹ` for
AA R; scoring the bare `ɑ` id reads a hit as a substitution — real N and S
scored −7.8 and −5.3 before this, +6.3 and +5.6 after). With `--against` a
real-speech `gop` report, each phone also gives the share of tokens below
the real 10th-percentile score; a matching distribution sits at 0.10.

```sh
$PY tools/phone-compare/compare.py frames --backend hubert --out DIR wavs...
$PY tools/phone-compare/compare.py gop --frames DIR \
    --alignments tools/phone-compare/alignment.tsv.gz --out real.json
$PY tools/phone-compare/compare.py gop --frames DIR2 --refs synth_refs.tsv \
    --against real.json --out synth.json
```

Refs come from `--refs` (stem, TAB, ARPAbet phones), `--alignments` (an MFA
tsv.gz like `alignment.tsv.gz`, the TSP recordings aligned by the Montreal
Forced Aligner; `fetch-tsp.sh` downloads the recordings) or `--sidecars` (a directory of
planner sidecar JSON, diphthongs merged back to one phone). This is a
report, not a judge: GOP also shifts down across the board on synth
(medians positive but below real even where greedy hits 0.95+), so a phone
is a hole candidate only where the shift is large on both backends and the
real score is healthy. AA/AO/OY stay soft bars: the real score itself sits
near zero there (cot–caught), so a negative synth score is not evidence.
Landed 195+196 voice (`out/hill/dof/verify-stack2/`, 658 training renders vs
1312 reals): only W (fractions 0.685 / 0.863) and CH (0.583 / 0.708) pass
≥ 0.50 on both backends, with JH on the edge (0.513 / 0.487); IY, V, Z, SH
and EY all sit under 0.50 with positive medians. The full tables are in
`out/hill/gop/REPORT.md`.

## Uncovered-phoneme & weak-context probe (`probe_gaps.py`)

`probes/en_gaps.tsv` holds 50 original sentences (100% disjoint from
`tools/asr/sentences.tsv` and TSP-B) across 8 groups targeting phonemes with zero
or narrow coverage in the training sentences (`oy`, `ch`, `uh`, `zh`, `ay_w`,
`r_coda`, `f_final`, `y_glide`). Run all groups or a single group during parallel
experiments, and compare against a saved baseline:

```sh
python3 tools/phone-compare/probe_gaps.py out/hill/gaps-baseline
python3 tools/phone-compare/probe_gaps.py out/hill/try-oy --group oy \
    --against out/hill/gaps-baseline/report.json
```

`probe_gaps.py` renders via `chimera render texts --phones`, scores target-phone
error rates and confusions on both HuBERT and Meta wav2vec2, and runs Whisper
`medium.en` (`beam=5`). It is a diagnostic probe, never a hill-climb judge.

## Released affricates against the same reader

`affricate_release.py` uses paired WAVs and English ARPA MFA JSON alignments.
Give it a tab-separated manifest with a header and one row per matched utterance.
The columns are `panel`, `body`, `reader`, `stem`, `human_wav`, `human_alignment`,
`synth_wav` and `synth_alignment`. Paths can be absolute or relative to the manifest.
The script uses NumPy, SciPy and SoundFile.

```sh
python3 tools/phone-compare/affricate_release.py pairs.tsv > bands.tsv
```

Each row identifies a JH, CH or SH and the nearest matched S or Z in the same utterance.
Word and within-word phone indices start at zero. `relative_gap_db` is the synthetic
target-minus-control band ratio less the human target-minus-control ratio. Negative values
mean less 3–7.5 kHz energy relative to 1–3 kHz at the target after accounting for the control.
A blank records a missing control or unmeasurable spectrum. The `release` and `late` rows
are separate measurements of the same affricate. Join recognition results by phone occurrence,
and keep a reader's tokens together when estimating uncertainty across speakers.

The lip-width experiment's [276 reference readings](probes/en_postalveolar_readers.tsv)
are identified by the public corpus, reader and utterance ID. Use the supplied transcript
for both engines, pair each reading with the indicated synthetic body, then align the
two renders and the human recording. For CMU ARCTIC, `utterance` is the filename stem
under the reader's `wav/` directory. For LibriSpeech, it is the utterance ID in the
reader/chapter transcript and the FLAC stem. For TSP, the WAV stem is under the
reader’s directory in the 48 kHz distribution. The 74 discovery readings selected the
geometry setting. The 138 replication and 32 reserved readings were subsequently scored.
The final 32 TSP readings tested the narrower production scope, with 16 mixed sentences
and 16 containing only the other postalveolars. All four panels now serve as regression
material. When choosing another setting on these recordings,
use additional readers for its independent validation.
