use crate::{counter, double::*, CTRL, SPEC};

fn body() -> [f64; 49] {
    [
        17., 0.5, 1., 2200., 1300., 1., 1., 0.2, 0.3, 1.4, 1., 120., 2., 0.9, 1., 1., 0.24, 0.12,
        0.1, 0.1, 0.12, 0.1, 1400., 0.9, 18000., 1., 3.6e-5, 1500., 1.2e-5, 400., 1., 3000., 1.,
        1., 1., 0.7, 0., 0., 1., 1., 1., 4000., 1., 1., 1., 1., 1., 1., 1.,
    ]
}
#[test]
fn counted_forward_from_rest() {
    let (_, positive) = counter::measure(|| std::hint::black_box(vec![0u8; 123]));
    assert!(positive >= 123);
    let fixed = Fixed::from_body(&body(), false);
    let gp = [
        0.21, 0.12, 0.015, 0., 0.1, 0.8, 1., 1., 0.5, 0., 0.5, 0.25, 0.5, 1., 0., 0., 1., 1., 1.,
        0.8, 0.75, 0.17, 1., 0.04, 0.035,
    ];
    let mut knot = [0.; CTRL];
    knot[..108].fill(1.3);
    knot[108..120].copy_from_slice(&[
        8.8, 8.3, 0.12, 0.1, 7000., 125., 0.5, 0.6, 0.5, 7., 0.95, 0.02,
    ]);
    knot[130..132].fill(1.);
    let spec = [[0.; SPEC]; 8];
    let white = [[0.; 5]; 1024];
    let mut q = [0.; 1024];
    let mut ag = [0.; 1024];
    for hop in [128, 480, 1] {
        let ctrl = vec![knot; white.len().div_ceil(hop)];
        let inputs = Inputs {
            fixed: &fixed,
            ctrl: &ctrl,
            glot_params: &gp,
            spec: &spec,
            white: &white,
            hop,
        };
        let (ok, bytes) = counter::measure(|| forward(&inputs, &mut q, &mut ag));
        ok.unwrap();
        assert_eq!(bytes, 0);
        assert!(q.iter().any(|v| v.abs() > 0.01));
        assert!(ag.iter().all(|v| v.is_finite() && *v > 0.));
        assert_eq!(ag[0], 0.0026007787661767217 * 0.02);
    }
}

#[test]
fn split_mesh_preserves_both_lengths() {
    let fixed = Fixed::from_body(&body(), true);
    assert_eq!(fixed.split.iter().filter(|&&v| v > 0.).count(), 5);
    for dx in fixed.dx[..36].chunks(18) {
        assert!((dx.iter().sum::<f64>() - 1.).abs() < 1e-14);
    }
}

#[test]
fn filter_resets_only_disabled_bands() {
    let mut spec = [[0.; SPEC]; 3];
    spec[0][0] = 1.;
    spec[2][0] = 1.;
    let mut noise = [[0.; 5]; 257];
    noise[127] = [1.; 5];
    let w = filter_white(&noise, &spec, 1.732, 1., 4000.);
    assert_eq!(w[127][3..], [1.732, 1.732]);
    assert_eq!(w[127][1], 0.);
    assert_ne!(w[127][0], 0.);
    assert_eq!(w[128][0], 0.);
    assert_eq!(w[256][0], 0.);
    assert_ne!(w[128][2], 0.);
}

#[test]
fn causal_odd_phase_and_limiter() {
    let mut q = [0.; 4000];
    q[33] = 1.;
    let prop = [0., 0., 200., 950., -2.5, 0., 13500., 0.17, 0.2];
    let y = radiate_and_propagate_48k(&q, &prop, 1.);
    assert_eq!(y.len(), 2000);
    assert!(y[..16].iter().all(|&x| x == 0.));
    assert_ne!(y[16], 0.);
    let limited = radiate_and_propagate_48k(&q, &prop, 1e6);
    let peak = limited.into_iter().map(f64::abs).fold(0., f64::max);
    assert!((peak - 0.75).abs() < 1e-12);
}
