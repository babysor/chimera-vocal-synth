//! Plan B designs the propagation filters and room taps in float64 for
//! both stream precisions. Evaluate their causal recurrences in render.rs.
use crate::math::{self, PI};
use std::f64::consts::SQRT_2;
pub const DC: f64 = 0.9967328564194025; // exp(-2*pi*25/48000)
pub const RELEASE: f64 = 0.9998958387584922; // exp(-1/(0.2*48000))
type Row = [f64; 5];
const PASS: Row = [1., 0., 0., 0., 0.];

pub fn fir() -> [f64; 49] {
    fn i0(x: f64) -> f64 {
        let (mut total, mut term) = (1., 1.);
        for i in 1..30 {
            term *= (x / (2 * i) as f64).powi(2);
            total += term;
            if term < 1e-12 * total {
                break;
            }
        }
        total
    }
    let base = i0(8.5);
    let taps: [f64; 49] = std::array::from_fn(|i| {
        let x = i as f64 - 24.;
        let r = i as f64 / 24. - 1.;
        let sinc = if i == 24 {
            0.46
        } else {
            math::sin(2. * PI * 0.23 * x) / (PI * x)
        };
        sinc * (i0(8.5 * (1. - r * r).max(0.).sqrt()) / base)
    });
    let sum = taps.iter().sum::<f64>();
    taps.map(|x| x / sum)
}

fn gain(db: f64) -> f64 {
    math::exp(std::f64::consts::LN_10 / 40. * db)
}
fn shelf(hz: f64, db: f64, sign: f64) -> Row {
    let a = gain(db);
    let ang = 2. * PI / 48000. * hz;
    let (s, c) = (math::sin(ang), math::cos(ang));
    let r = a.sqrt() * s / 0.707;
    let (plus, minus) = (a + 1., a - 1.);
    let den = plus + sign * minus * c + r;
    [
        a * (plus - sign * minus * c + r) / den,
        2. * a * (sign * minus - plus * c) / den,
        a * (plus - sign * minus * c - r) / den,
        -2. * (sign * minus + plus * c) / den,
        (plus + sign * minus * c - r) / den,
    ]
}
fn lp(hz: f64) -> Row {
    let ang = 2. * PI / 48000. * hz;
    let (s, c) = (math::sin(ang), math::cos(ang));
    let al = s / SQRT_2;
    let k = 0.5 * (1. - c) / (1. + al);
    [k, 2. * k, k, -2. * c / (1. + al), (1. - al) / (1. + al)]
}
pub fn biquads(p: [f64; 9]) -> [Row; 6] {
    let [hp, tilt, chest, mid, db, direct, hf, _, _] = p;
    let pole = math::exp(-2. * PI / 48000. * hp.clamp(0., 20160.));
    let g = 0.5 * (1. + pole);
    let tilt = tilt.clamp(-0.6, 0.8);
    let ang = 2. * PI / 48000. * mid.clamp(450., 2000.);
    let (s, c) = (math::sin(ang), math::cos(ang));
    let a = gain(db.clamp(-6., 3.) - 1.5 * tilt);
    let al = 0.5 * s;
    let den = 1. + al / a;
    [
        if hp > 1. {
            [g, -g, 0., -pole, 0.]
        } else {
            PASS
        },
        shelf(chest.clamp(110., 340.), 2.5 + 4.5 * tilt, 1.),
        [
            (1. + al * a) / den,
            -2. * c / den,
            (1. - al * a) / den,
            -2. * c / den,
            (1. - al / a) / den,
        ],
        shelf(4800., -1.8 + direct.clamp(-6., 6.), -1.),
        if hf >= 23040. {
            PASS
        } else {
            lp(if hf > 0. {
                hf.clamp(6000., 20160.)
            } else {
                13500.
            })
        },
        lp(4500.),
    ]
}

pub fn reflections(p: [f64; 9]) -> Vec<(usize, f64)> {
    let wet = p[7].clamp(0., 0.45);
    let mix = p[8].clamp(0., 1.);
    let raw = [
        (1.4, -0.18),
        (4.2, 0.28),
        (5.9, -0.24),
        (7.8, 0.21),
        (9.5, -0.17),
        (11.8, 0.15),
        (14.5, -0.13),
        (17.9, 0.11),
        (22., -0.09),
        (26.5, 0.07),
        (32., -0.05),
        (39., 0.04),
    ];
    let mut taps = [0.; 2048];
    let mut norm = 0.;
    for (ms, amp) in raw {
        taps[(ms * 48. + 0.5) as usize] = amp;
        norm += amp * amp;
    }
    let mut seed = 0x517cc1b7u32;
    let mut velvet = [(0, 0.); 48];
    for (i, pair) in velvet.iter_mut().enumerate() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let t = 0.0015 + (i as f64 + 0.1 + 0.8 * ((seed >> 8) as f64 / 16777216.)) * (0.040 / 48.);
        *pair = (
            (48000. * t + 0.5) as usize,
            if i % 2 == 0 { 1. } else { -1. } * math::exp(-t / 0.015),
        );
    }
    let mean = velvet.iter().map(|x| x.1).sum::<f64>() / 48.;
    let scale = f64::sqrt(norm)
        / velvet
            .iter()
            .map(|x| (x.1 - mean).powi(2))
            .sum::<f64>()
            .sqrt();
    let mut diffuse = [0.; 2048];
    for (d, v) in velvet {
        diffuse[d] = (v - mean) * scale;
    }
    taps.into_iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let h = wet * (a + mix * (diffuse[i] - a));
            (h != 0.).then_some((i, h))
        })
        .collect()
}
