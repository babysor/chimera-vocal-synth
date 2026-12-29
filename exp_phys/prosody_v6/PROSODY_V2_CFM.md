# ProsodyBrain v2

Route A ends the learned planner at parent durations, interword pauses and a 100 Hz pitch track. Rust retains CHCF0002, the existing pre-phonation P2 motor and physical synthesis with the cavity disabled. The pressure estimate is diagnostic.

## Superpod

Run this Bash block from an **already allocated** four-H800 node with the project venv, native caches, offline Hugging Face model and verified daemon. Set `CHIMERA_BIN` if the executable lives elsewhere. The explicit relaxed-gate flags are for the approved mixed v5 run.

```bash
set -euo pipefail
ROOT=/project/llmsvgen/pengjun/ut_phys_h800
SCR=/scratch/llmsvgen/pengjun/ut_phys_h800
cd "$ROOT/repo/exp_phys/prosody_v6"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
export PATH="$ROOT/.venv/bin:/cm/shared/apps/slurm/current/bin:/cm/shared/apps/slurm/current/sbin:$PATH"
export TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$ROOT/cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$SCR/cache/torch" TORCH_EXTENSIONS_DIR="$SCR/cache/extensions" TRITON_CACHE_DIR="$SCR/cache/triton"
BIN=${CHIMERA_BIN:-"$ROOT/target/release/chimera_v8_trace_v2"}
test -x "$BIN"
LEX=runs/prosody_v1_h800_20261228T031838Z/lexical
REUSE=()
if [[ -d "$LEX" ]]; then REUSE=(--frontends "$LEX"); fi
TEXT=runs/words_v2.pt
RUN=runs/prosody_v2_h800
python text_encoder_v2.py --extract-cache "$TEXT" --device cuda:0 --local-files-only \
  --cache "$SCR/data/cache_v3" "$SCR/data/cache_v5_clean" "$SCR/data/cache_a2_hifitts" \
  --allow-relaxed --unseen train_body --daemon "$BIN" "${REUSE[@]}" --jobs 8 --batch-size 64

TRAIN=(--device cuda --text-cache "$TEXT" --allow-relaxed --output "$RUN"
  --corpus-weights cache_v3=10000,libritts_r_clean=12152,cache_a2_hifitts=15995
  --expresso-weight 0.18 --batch-size 32 --workers 4 --epochs 40
  --teacher-epochs 5 --mix-epochs 20 --seed 42 --lr 0.0003 --no-tensorboard)
torchrun --standalone --nproc_per_node=4 train_prosody_v2_cfm.py "${TRAIN[@]}"
```

Extract once. The immutable `.pt` bundles the audited catalog, lexical records and packed float32 word vectors. A directory argument uses `text_v2.pt` inside it. Saved lexical corpora are reused in full. Only missing corpora go through the daemon. A stale or missing shard in a reused corpus fails. Alternatively pass `--catalog path/to/catalog.json --frontends path/to/lexical` in place of raw caches and the daemon. For text-only extraction, `--json` accepts a list of `{id,text,words}` records. Training requires the audited Stage 5 catalog and matching frontends.

For an interrupted run whose last complete checkpoint is epoch 12, reuse the shell variables and run `torchrun --standalone --nproc_per_node=4 train_prosody_v2_cfm.py "${TRAIN[@]}" --resume "$RUN/epoch_v2_0012.pt"`. Epochs are absolute. Epoch-local seeds restore the sampler and flow streams. Each checkpoint includes the optimizer, configuration, data provenance and validation groups. Publication uses a flushed, fsynced temporary file and a non-overwriting hardlink. Omit `--no-tensorboard` to enable optional TensorBoard.

## Training and validation contract

- Frozen `distilroberta-base` pools raw BPE offsets at lexical spans. Missing spans receive the mean content vector. The separate phone-owner index expands words. Text and style drop independently with probabilities 0.10 and 0.15. CFG changes style only.
- The v1 gate, panel exclusions, disjoint train profiles and enrollment checks remain active. Native rates are 48 kHz for VCTK and Expresso, 24 kHz for LibriTTS-R and 44.1 kHz for Hi-Fi TTS. The common clock is 48 kHz. All original queries are eligible, including 3,365 Expresso training clips. Check the printed split and style counts against the selected manifests. Each epoch draws full global batches up to the original training count rounded up. Shuffled corpus streams cycle as needed. The three relative weights share the mass left after Expresso.
- The pitch target is `12 log2(f0 / median)` on voiced knots. The median is computed in log pitch, with the disjoint profile as fallback below three voiced frames. This centers the median. Skewed contours can have a nonzero mean. No acoustic anchor enters the encoder. Inference uses the male/female wire bases of 84.5/168 Hz unless the API caller supplies `anchor_hz`.
- Stage A models `ln(duration/.08)/.6` and positive `ln(pause/.12)/.85`. The calibrated pause threshold is 0.5 at internal word ends. Stage B models semitones divided by four and centered log RMS. Both use conditional OT paths with `sigma_min=1e-4`. CUDA networks use BF16 autocast. Integration and loss math use FP32.
- After teacher warmup, the probability of sampling timing ramps linearly to one. Frame context uses exact sample intervals. During mixing, predicted context is matched within the same phone or gap to observed knots, leaving labels intact. Missing slots have no contour support. The clean-estimate difference penalty uses adjacent voiced speech without intervening gaps.
- Every epoch uses fixed-seed 12-step midpoint sampling for both flows. Duration scores use phones, pause scores use lexical boundaries, V/UV uses matched pitch-valid knots, and pitch statistics use matched reference-voiced knots in semitones. Median bias is predicted P50 minus reference P50. Metrics include unmatched counts, corpus groups and Expresso style groups. Empty groups have zero support and null scores. The recorded mixed v5 split has no Expresso validation clips. No training examples are moved into validation.

## CPU and dev16

From the repository root, run the offline tests with

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B exp_phys/prosody_v6/test_prosody_v2_cfm.py
```

For dev16, from the planner directory with the variables above and `MOTOR` set to the trusted P2 v3 checkpoint, run

```bash
CUDA_VISIBLE_DEVICES="" python render_prosody_v2_ab.py --bin "$BIN" --motor-ckpt "$MOTOR" \
  --prosody-ckpt "$RUN/epoch_v2_0040.pt" --out-dir runs/dev16_v2_sad \
  --style sad --guidance-scale 1.5 --temp 1 --ode-steps 12 --dur-floor-ratio 0.80 --seed 42
```

Replace the duration floor option with `--f0-only` to preserve native timing. Full mode uses the model's gated word pauses. The renderer probes the resolved plan, groups diphthong children via `isDiph`, samples pitch on that clock, then verifies the final end time. Neither pass sends an override. Use a fresh output directory.

The 2026-12-28 UTC implementation revision is `prosody_v6/v2_ot_cfm_1`. V1 lexical records remain usable. V1 weights are incompatible. CPU fixture checks do not establish trained quality or GPU performance.
