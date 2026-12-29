/// Per-stream inputs. CTRL and SPEC have independent clocks. The number
/// of ticks is exactly the number of WHITE rows.
pub struct Inputs<'a> {
    pub ctrl: &'a [[R; CTRL]],
    pub fixed: &'a Fixed,
    pub glot_params: &'a [R; 25],
    pub spec: &'a [[R; SPEC]],
    pub white: &'a [[R; 5]],
    pub hop: usize,
}

/// Advance from rest into caller-owned buffers. No heap allocation.
pub fn forward(input: &Inputs<'_>, q: &mut [R], ag: &mut [R]) -> Result<(), &'static str> {
    let n = input.white.len();
    if n == 0
        || !matches!(input.hop, 1 | 128 | 480)
        || input.ctrl.len() != n.div_ceil(input.hop)
        || input.spec.len() != n.div_ceil(128)
        || q.len() != n
        || ag.len() != n
    {
        return Err("inconsistent clocks or buffer sizes");
    }
    for sp in input.spec {
        if !matches!(sp[11], 0. | 1. | 2.) {
            return Err("invalid jet count");
        }
        if sp[11] != 0.
            && (sp[13] <= 0.
                || sp[3..9]
                    .iter()
                    .any(|x| x.fract() != 0. || !(0.0..36.).contains(x))
                || sp[3] < 1.)
        {
            return Err("invalid active jet site, destination or gap");
        }
    }
    if input
        .ctrl
        .iter()
        .any(|x| x[108] <= 0. || x[109] <= 0. || x[113] <= 0. || x[130] <= 0.)
    {
        return Err("nonpositive length, fundamental or period scale");
    }
    let mut tract = acoustic::Tract::new(input.fixed);
    for t in 0..n {
        (q[t], ag[t]) = tract.tick(t, input)?;
    }
    Ok(())
}

// Coupled real/imaginary pole states realize the same biquad without
// subtracting near-equal unit coefficients in f32. Like Plan B, form
// the impulse-response coefficients in double before casting to R.
fn biquad(x: &mut [R], coeff: [f64; 5]) {
    let [b0, b1, b2, a1, a2] = coeff;
    let h1 = b1 - a1 * b0;
    let mut s = 0.;
    if a2 == 0. {
        for u in x {
            let input = *u;
            *u = b0 as R * input + s;
            s = h1 as R * input - a1 as R * s;
        }
        return;
    }
    let re = -0.5 * a1;
    let im = (a2 - re * re).sqrt();
    let g = -(b2 - a2 * b0 + re * h1) / im;
    let (re, im) = (re as R, im as R);
    let mut t = 0.;
    for u in x {
        let input = *u;
        *u = b0 as R * input + s;
        (s, t) = (
            re * s - im * t + h1 as R * input,
            im * s + re * t + g as R * input,
        );
    }
}

fn peak_limit(audio: &mut [R]) {
    let (mut peak, mut hold) = (0., 0);
    for x in audio {
        if x.abs() >= peak {
            peak = x.abs();
            hold = 1200;
        } else if hold != 0 {
            hold -= 1;
        } else {
            peak *= propagation::RELEASE as R;
        }
        if peak > 0.75 {
            *x *= 0.75 / peak;
        }
    }
}

/// Causal 49-tap FIR, odd phase decimation, Rust spoken gain, DC block,
/// five propagation sections, filtered room reflections, peak limiter.
pub fn radiate_and_propagate_48k(q: &[R], prop: &[R; 9], spoken_level: R) -> Vec<R> {
    radiate_and_propagate_48k_f64(q, prop.map(|v| v as f64), spoken_level)
}

pub fn radiate_and_propagate_48k_f64(q: &[R], p: [f64; 9], spoken_level: R) -> Vec<R> {
    assert!(!q.is_empty() && q.len() % 2 == 0);
    let mut diff = vec![0.; 48 + q.len()];
    let mut prev = 0.;
    for (v, &x) in diff[48..].iter_mut().zip(q) {
        *v = x - prev;
        prev = x;
    }
    let mut taps = propagation::fir().map(|v| v as R);
    taps.reverse();
    let gain = 0.0528 * spoken_level;
    let mut y = Vec::with_capacity(q.len() / 2);
    let (mut dc, mut last) = (0., 0.);
    for w in diff[1..].windows(49).step_by(2) {
        let x = w.iter().zip(&taps).map(|(a, b)| a * b).sum::<R>() * gain;
        dc = x - last + propagation::DC as R * dc;
        last = x;
        y.push(dc);
    }
    let rows = propagation::biquads(p);
    for &row in &rows[..5] {
        biquad(&mut y, row);
    }
    let mut echo = vec![0.; y.len()];
    for (delay, h) in propagation::reflections(p) {
        if delay < echo.len() {
            for (out, v) in echo[delay..].iter_mut().zip(&y) {
                *out += h as R * v;
            }
        }
    }
    biquad(&mut echo, rows[5]);
    for (v, wet) in y.iter_mut().zip(echo) {
        *v += wet;
    }
    peak_limit(&mut y);
    y
}
