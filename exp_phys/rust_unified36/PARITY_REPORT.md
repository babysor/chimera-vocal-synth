# Unified36 forward parity

Release build on Intel(R) Xeon(R) Platinum 8488C, pinned to logical CPU 0. Reference uses torch 2.14.1+cpu, `torch_bridge.unified` and `brain_v7.propagate`.
Native 48 kHz samples are compared at matching precision. Relative L2 uses the reference norm. Wall time includes physical setup, noise filtering when requested, 96 kHz simulation and propagation. File I/O is excluded.

| Clip | dtype | audio_s | wall_s | RTF | rel_l2 | max_abs | cosine | core_alloc_bytes | n_nonfinite | n_over_1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| male | f32 | 0.12 | 0.040105772 | 0.33421476666666666 | 6.9474916041390316e-06 | 2.078711986541748e-06 | 0.9999999999759047 | 0 | 0 | 0 |
| male | f64 | 0.12 | 0.04470641 | 0.3725534166666667 | 3.7262397028317924e-14 | 9.499345754448996e-15 | 1.0 | 0 | 0 | 0 |
| female | f32 | 0.16 | 0.056366799 | 0.35229249375 | 5.9882068301890824e-06 | 2.3404136300086975e-06 | 0.9999999999821437 | 0 | 0 | 0 |
| female | f64 | 0.16 | 0.059172562 | 0.3698285125 | 2.4326044961704625e-14 | 6.845218836204481e-15 | 1.0 | 0 | 0 | 0 |
| steady | f32 | 1 | 0.348488763 | 0.348488763 | 6.933003509743386e-06 | 3.166496753692627e-06 | 0.9999999999761491 | 0 | 0 | 0 |
| steady | f64 | 1 | 0.364624576 | 0.364624576 | 3.771303702220338e-14 | 1.0748346657152297e-14 | 1.0 | 0 | 0 | 0 |
| d_f01_conv | f32 | 5.065416666666667 | 4.409823843 | 0.870574748967673 | 1.168828464826964e-06 | 5.662441253662109e-07 | 0.9999999999996576 | 0 | 0 | 0 |
| d_f01_conv | f64 | 5.065416666666667 | 1.878466999 | 0.37084155610759234 | 2.3650323609090304e-14 | 7.771561172376096e-15 | 1.0 | 0 | 0 | 0 |

The CLI always writes float32 PCM. The table below includes that conversion for f64 runs. For f32 runs the native and PCM values are identical.

| f64 to f32 PCM | rel_l2 | max_abs | cosine |
|---|---:|---:|---:|
| male | 2.5325014147782872e-08 | 2.9001398837991132e-08 | 0.9999999999999997 |
| female | 2.558361047680876e-08 | 2.8044962241402516e-08 | 0.9999999999999997 |
| steady | 2.5072073576956854e-08 | 2.9001399282080342e-08 | 0.9999999999999997 |
| d_f01_conv | 2.5466516094881157e-08 | 1.4895077227183862e-08 | 0.9999999999999997 |

Male, female and steady use BODY plus seeded raw noise at scale 1.732. The synthetic female uses twice the nominal spoken level to exercise the limiter. Steady is a 1 s dynamic male render.
CTRL hop is 480 ticks and SPEC hop is 128 ticks. The allocation counter surrounds the entire forward call, including state setup.
The full dev16 trace uses zero motor residuals and packed FIX plus WHITE. Rust uses causal sample recurrences for the torch scan and FFT filters. Subnormal values are preserved.
- d_f01_conv f32 at 96 kHz had flow rel_l2 0.0 and aperture rel_l2 0.0.
- d_f01_conv f64 at 96 kHz had flow rel_l2 0.0 and aperture rel_l2 0.0.
Per-clip flow, aperture, PCM and solver path measurements are in `target/parity/*.metrics`.

Run `cargo test --release` and `../../.venv/bin/python verify_parity.py` here. Use `target/release/rust_unified36 --help` for the fixture layout and output options.
