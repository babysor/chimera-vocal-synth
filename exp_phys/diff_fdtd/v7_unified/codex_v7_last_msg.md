Implemented the isolated [`v7_unified/`](exp_phys/diff_fdtd/v7_unified/) package. **All 6 CPU tests passed**, including the corrected kernel test on its targeted rerun. No GPU, SSH, or Slurm access.

| Component | Result |
|---|---|
| `kernel/` | Analytic VJP, 1/128/480-tick support, unchanged shared memory |
| `kernel/torch_bridge.py` | Differentiable FIX, SPEC and noise filtering |
| `brain_v7.py` | PROP 9/9, GLOT 24/25, BODY 42, dyn6 6/6 |
| `text_features.py` | Frozen 768-dimensional semantic injection |
| `loss_v7.py`, `train_v7.py` | Five speed fixes, balanced HF defaults, isolated checkpoints |

**Worst passing VJP relative L2**

| Group | FP32 | FP64 |
|---|---:|---:|
| CTRL | 7.50e-6 | 4.20e-7 |
| FIX | 6.04e-6 | 1.15e-7 |
| Profile | 1.61e-6 | 2.58e-7 |
| SPEC | 8.14e-7 | 8.31e-8 |
| State | 9.06e-6 | 3.01e-8 |

**Independent A5 replay using local Rust trace fixtures**

| Fixture | Q cosine | Audio max abs | ν bound | Bad / invalid |
|---|---:|---:|---:|---:|
| Male | 1.000000 | 6.66e-15 | 0.875864 | 0 / 0 |
| Female | 1.000000 | 6.54e-15 | 0.970000 | 0 / 0 |

**Dead heads: 0.** Text step-zero invariance, gradient flow and exact checkpoint recovery passed.

**Caveats:** SM90 compilation remains pending. An additional 502-tick mixed-output FP32 stress comparison exceeded `1e-5`, reaching `4.43e-5` against the independently evolved FP64 trajectory. The reported passing checks include native clock-boundary derivatives and a complete 960-tick onset. Replay parity used 60 ms fixtures from each trace.