# Unified Route A

## 2026-12-28 UTC · v7_unified_200hz_v1

The planner consumes immutable 200 Hz v5 r7.3b sidecars. A measured cell and
face lookup from `resampling.port_mesh(..., True)` converts the female wire
layout once at the boundary. All 36 sites have motor residuals. Geometry and
lung pressure ramp between 480-tick knots. Fold commands hold. Noise
coefficients use the motor command active at each 128-tick refresh, with
measured site, forward/backward reach, tooth and switch information from the
sidecar. A 200 Hz sidecar cannot recover the intervening original 750 Hz
observations. For native 750 Hz source traces the kernel accepts an independent
SPEC plane via `build_spec_torch`.

Only pre-phonation controls are learned. The deterministic fold law comes from
the pinned Plan B file, the pressure and noise code from A6, and the radiation
and propagation chain from the verified Plan B worker. The configuration must
have `disable_cavity=true`. No learned waveform processor or core allocation
is introduced. The sidecar supplies F0 without enrollment pitch retargeting.
Its waveform input stays detached. The pitch loss supervises the motor row.

### Support and identity

- The zero motor, head and profile residuals preserve the original 200 Hz
  commands. The contact sigmoid is centered at its measured value in log area.
  New jets use a cold logit of −3.5 when a new constriction or a blocked
  original face requires relocation. Site changes and closure predicates
  are discrete. The pitch, permission and new-jet labels have explicit
  support in the loss. Contact BCE requires a supplied target.
- GLOT has 24 trainable columns. Only anatomical scale `k` is fixed.
  `oqDelta` and `foldOpenPhaseBias` use differences in the pre-cache OQ law,
  preserving the recorded motor correction. The male open-phase anchor
  saturates the lower phase clamp. `femaleContactWiden` needs nonzero
  open phase and contact. `highF0Smooth`, `v6OqCap`, `closureRebound`,
  `obstruentProtect` and pressure/onset couplings need the corresponding
  pitch, OQ knee, gate and pressure conditions. Cycle terms update on cache fill.
- BODY has 42 trainable columns. Duct and slit include k once. The static
  sublingual change and dynamic tongue residual enter CTRL.sub. Male
  sublingual and buccal ports start closed, and B2/B3 start at zero. An
  inactive branch may have zero local sensitivity. The high and low noise
  filters and /h/ cutoff differentiate via WHITE. Sheen, aspiration and shade
  preserve the trace envelope. Teeth, slit, alveolar boost and voiced scales
  require active noise and appropriate sites. The two shade controls act on
  the fold cache and the aspiration envelope respectively.
- The six new motor rows control sublingual area, source aspiration, gap,
  OQ, asymmetry and common sheen gain. The four source values enter the fold
  commands. Aspiration and gap also change open/low gains. All nine propagation
  controls act on the 48 kHz physical output. Tilt and mid-band center
  frequencies require nonzero shelf or peak gain. Velvet requires a wet path.
- Optional `--text-cache words_v2.pt` uses the frozen prosody v2 TextCache.
  Word intervals use aligned phones for recorded samples and plan seconds
  for ordinary samples, including diphthongs. Explicit word timings in seconds
  may be supplied as `word_timings` or `plan_word_timings` pairs. Missing IDs,
  pauses and omitted caches give zero features. Cached clips without usable
  timing raise an error. A zero projection enters the Conformer input and
  also the six bounded source commands through mean pooling. This skip
  supplies a first-step text derivative while all motor readouts are zero.

### Running

Run from the repository root with the project Python. For local verification
use `-B -m unittest exp_phys.diff_fdtd.v7_unified.test_v7_unified`. The host
harness uses gcc in private package directories. The test uses independent A5
FP64 integration of 60 ms fixtures selected from the local male and female
diagnostic traces, or deterministic A5 fixtures on hosts without the trace
directory. It compares flow and propagated audio under identical commands
and noise. The reported modal certificate bounds all ticks. The independent
eigenvalue measurements sample motor boundaries.

`mock(..., seeds=...)` returns output and gradient tuples. Gradients follow
input order CTRL, FIX, profile, initial state, SPEC, WHITE and external Ag.
Optional absent inputs have no gradient. Stats append a modal Courant upper
bound after the original seven columns. The test checks direct FP32 and FP64
differences, plus mixed-seed directional derivatives against FP64 centered
differences at the same quantized input. FP32 and FP64 trajectories can
diverge over long nonstationary feedback runs.

Use `-m exp_phys.diff_fdtd.v7_unified.train_v7 --help` for training arguments.
Use `--from-rust --stage 2` for full training. Stage 0 is replay only.
The v7 schema requires a fresh output directory under this package and rejects
older states. Resume uses the same run directory, optimizer, rank RNG and
contract. No sidecar, data, model or checkpoint migration is performed.
The original SM90 compile receipt applies to A6. The extended CUDA translation
unit still needs device compilation and qualification.
