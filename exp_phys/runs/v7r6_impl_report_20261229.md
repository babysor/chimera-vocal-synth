Implemented the six requested v7r6 code files and wrote the [implementation report](exp_phys/runs/v7r6_impl_report_20261229.md).

**Local checks passed** for compilation, F0 carrier construction, disjoint enrollment, CLI contracts, simulated Rust-wire anchors and diff formatting.

PyTorch is unavailable locally, so bit-exact PCM parity, gradients, CFL and checkpoint execution remain unverified. Run on Superpod with:

```bash
cd "$ROOT/repo_v7r6" && "$ROOT/.venv/bin/python" -m pytest -q \
  exp_phys/diff_fdtd/v7_unified/test_v7r6_upgrades.py \
  exp_phys/diff_fdtd/v7_unified/test_v7_unified.py \
  exp_phys/diff_fdtd/v7_unified/test_teacher_enc_v7.py \
  exp_phys/diff_fdtd/v7_unified/test_distill_d1_v7.py
```

The separate D2 Kokoro alignment change remains outstanding pending scope clarification. No protected directories or remote jobs were touched.