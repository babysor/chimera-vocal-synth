# Differentiable single-tube FDTD

From the repo root on Vast with PyTorch, CUDA 12.x, a C++ compiler, Ninja and
SoundFile installed, run

~~~sh
CUDA_VISIBLE_DEVICES=3 TORCH_CUDA_ARCH_LIST=8.6 \
  /workspace/ut-phys/.venv/bin/python exp_phys/diff_fdtd/verify_diff_fdtd.py \
  --device cuda --out exp_phys/runs/diff_fdtd_verify.json
~~~

The first CUDA call builds the inline extension with `-O3` and normal IEEE math
(no fast math). Compilation is outside the timings. Use matching float32 or
float64 tensors on a single device. CPU tensors execute the native torch
recurrence. CUDA errors propagate. NumPy alone suffices for the oracle.

~~~python
from exp_phys.diff_fdtd import DiffFDTDTract, ref_fdtd_f64

tract = DiffFDTDTract(fs=96000, frame_hz=100, L_cm=17.5, ckpt_every=128)
audio = tract(area, drive, wall, rad)  # [B,T], differentiable
# For NumPy arrays, obtain the scalar-product gradients for a [B,T] cotangent.
y, (da, du, dw, dr) = ref_fdtd_f64(a_np, u_np, w_np, r_np, grad_output=z_np)
~~~

* Area is [B,F,N] in cm². N is inferred, 1–64. Explicit dx overrides length/N.
  The Courant condition is c/(fs dx) ≤ 1, about 0.917 at N=44 with the defaults.
  A knot x below 2f maps to f + f²/(3f−x), otherwise to x, with f=A_min=0.005.
  This C¹ floor keeps series branches open.
* Knots are at multiples of fs/frame_hz (integer hop), linearly interpolated,
  with a final hold. Drive [B,F] uses the same knots and defaults to F hops.
  Any other drive length is sample-rate and defines T. Optional n_samples sets
  T explicitly. Positive drive injects cm³/s at node 0. Rust's Glottis::next
  returns an area for a pressure-driven port. This interface supplies the
  resulting flow externally, with no fold generator or subglottal feedback.
* Wall [3] or [B,3] gives R,M,K per cm², e.g. WALL_CHEEK = (800,2.1,300000).
  Omit for rigid walls. Radiation [2] or [B,2] gives positive R,L multipliers,
  default (1,1). Use finite inputs, M > 0, R,K ≥ 0 and stable wall parameters.
  CUDA trusts these values to avoid a host synchronization on every call.

## Discrete model

This is the open straight TubeSpec case of [AirwayNetwork::step](../../crates/chimera/src/airway/network.rs#L2083)
with circular sections, amin = A, default moving volume source, energy-safe
inertance and midpoint lip radiation. No degree-three junctions, sealed nodes,
extra resonators, turbulence noise, side branches or wall radiation. The default
boundary-layer loss is active. The optional thermal shunts are off. Constants
come from [physics.rs](../../crates/chimera/src/physics.rs) in cm, g, s and
dyn/cm². All dynamic states start at zero. Initial geometry is the first knot.

~~~text
ρ = 1.14e−3      c = 35000      μ = 1.86e−4      dt = 1/fs
Q = max(A, .02)      S = 2√(π Q) dx      D = fs Q dx/(ρ c²)
a = 1/A_left      b = 1/A_right      d = a−b
L = ρ dx (a+b)/2 = ρ dx/A_harm      B = fs L
Rᵥ = √(ρ μ 2π·700/2) √π dx (a^1.5 + b^1.5)
rhs = p_left − p_right + min(B, B_prev) U
k = (ρ/2) d² × (1 for expansion along rhs, 0.1 for contraction)
z = B + Rᵥ      U' = 2 rhs / (z + √(z² + 4k |rhs|))
v' = ((M fs − R/2) v + p − K x)/(M fs + R/2)      x' = x + dt v'
F = U'in − U'out + s₂' − S v'      p' = p + F/D  (interior)
~~~

The volume source starts with fs dx (Q_prev − Q). Each cell keeps a fraction
r²(3−2r), r=min(A/.12,1). The remainder is divided equally among neighbors
whose current or target aperture is at least .12 cm², if any. Two cascaded
updates s' = s + (1−exp(−2π·60 dt))(input−s) give s₂'. At the lip use

~~~text
Rr = scale_R 128 ρ c/(9 π² A)      Lr = scale_L 8 ρ/(3 π √(π A))
g = 1/(2 Rr)      h = dt/(2 Lr)      Z = g + h/2
u₀ = U_L min(1, √(A/A_prev))
p' = ((D−Z)p + F − u₀)/(D+Z)      U_L' = u₀ + h(p+p')
u_rad = (u₀ + U_L')/2 + g(p+p')      y = fs (u_rad − u_rad_prev)
~~~

The output is the Rust flow derivative in cm³/s², before microphone gain.

## Reverse pass and memory

For output cotangent λ, the midpoint flow receives fs(λ[t]−λ[t+1]), with
λ[T]=0. Reverse the midpoint sum and U_L' first. With updated pressure
cotangent P, let q=P/(D+Z). Add q to F's cotangent, (D−Z)q to p's,
(p−p')q to D's, −(p+p')q to Z's and −q to u₀'s. Use Z=0 in the interior.
Propagate x' before dividing the v' cotangent by M fs + R/2. Transpose both
volume filters and the neighbor split. Carry the old volume and lip-area
derivatives into the preceding step.

For incoming edge cotangent J including q_right−q_left, set
j=J/(z+2k|U'|). The rhs, z and k cotangents are j, −jU' and −jU'|U'|.
Differentiate both half-sections, the selected momentum term and its previous
inertance. Scatter to adjacent knots using (1−w,w), then multiply by the
floor slope. Discrete opening masks are held fixed. At an inertance tie use
the previous edge inertance, and at equal lip areas use unchanged U_L.
The implementation supplies first derivatives only.

Each CUDA block advances one tract with one thread per section. Global
checkpoints every K=1–256 samples hold p,U,v,x,s₁,s₂, with U_L in the last
edge slot. Reverse replay saves 16-step boundaries in shared memory, then
replays individual tiles and tapes only p,U,v,x. The two filter adjoints need
no primal filter values inside a tile. At N=64, K=256, float64 the tape uses
80 KiB plus 4 KiB of scratch, with dynamic shared memory opt-in above 48 KiB.
Only the owning lane writes a section's gradients. Shared parameter gradients
are reduced within a tract and then across the batch for broadcast inputs.

## Reading the verification report

The JSON records both precisions and drive rates, finite differences for
every element of four small inputs, and the float32 64 × 19200 benchmark
including checkpoint writes. Throughput is aggregate audio seconds per wall
second. The final gate fits up to four complete mono 48 kHz clips on separate
CUDA streams using 22 sections at 48 kHz, preserving the default Courant
number without resampling. Pass --vctk-root to override discovery or --wav-dir
to save float WAVs. Missing files select labeled synthetic formant targets.
A synthetic result provides no evidence of real-speech fit.

Pitch, vowel and RMS envelope initialize the source and tract. A fixed gain
matches the initial output RMS to the recording. Adam adjusts area knots,
multirate flow controls, wall and lip parameters for up to 100 steps or 60 s
checked between steps. Loss averages spectral convergence plus log-magnitude
L1 over Hann STFTs of 256, 512, 1024, 2048 samples with quarter hops and
complete windows. Reported drop is one minus final/initial mean clip loss.
The gate requires >40% drop and zero NaNs or infinities. The CLI exits
nonzero on gate failure and records the failing stage on exceptions.
