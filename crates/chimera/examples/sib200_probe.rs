//! Experiment 200 on this engine: the three levers, against the voice with them off.
//! `cargo run --release -p chimera --example sib200_probe`
//! The keep-or-drop table is `docs/hill-climb/exp200-accept.md`.
//!
//! The H100 measured these on `t10/integrated` after experiment 199, which this tree is not.
//! What can match here is the mechanism: a female's supraglottal noise up by about 2.75 dB,
//! a /ʃ/ up further because its jet is slower than an /s/, a male unchanged by the scale,
//! and an /l/ that no longer drives the teeth.

use chimera::anatomy::human::BodyName;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::phonetics::{Plan, Segment};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

const FS: f64 = 48_000.0;

fn seg(ipa: &str, stress: u8) -> Segment {
    Segment { ipa: ipa.into(), stress: Some(stress), ..Default::default() }
}

fn speak(body: BodyName, ipa: &[&str], on: bool) -> (Vec<f32>, Plan) {
    let phrases = [PhraseInput {
        segments: ipa.iter().enumerate().map(|(i, p)| seg(p, if i == 1 { 1 } else { 0 })).collect(),
        ..Default::default()
    }];
    let plan = plan_phrases(
        &phrases,
        &PlanOptions {
            body: match body {
                BodyName::Female => chimera::anatomy::human::BodyMix::FEMALE,
                BodyName::Child => chimera::anatomy::human::BodyMix::CHILD,
                BodyName::Male => chimera::anatomy::human::BodyMix::MALE,
            },
            t0: 0.05,
            f0: Some(match body {
                BodyName::Female => 205.0,
                BodyName::Child => 250.0,
                BodyName::Male => 112.0,
            }),
            english_speech: true,
            ..Default::default()
        },
    );
    let phys = body.body();
    let mut voice = HumanVoice::new(FS, phys, 2);
    voice.set_source(&SourcePatch::f0(match body {
        BodyName::Female => 205.0,
        BodyName::Child => 250.0,
        BodyName::Male => 112.0,
    }));
    if on {
        let k = phys.scale;
        let m = 1.0 / k.powf(3.0);
        voice.airway.noise_gain.constriction *= m;
        voice.airway.noise_gain.teeth *= m;
        voice.airway.trial_no_lat_teeth = true;
        voice.airway.trial_no_lat_constr = true;
        voice.airway.trial_teeth_rad_exp = 0.5;
    }
    voice.schedule(&plan.gestures);
    let n = (FS * (plan.end + 0.3)) as usize;
    let mut out = vec![0f32; n];
    let mut i = 0;
    while i < n {
        let m = (n - i).min(128);
        voice.render(&mut out[i..i + m]);
        i += m;
    }
    (out, plan)
}

/// Mean power from `flo` to `fhi`, in dB.
fn band_db(x: &[f32], t0: f64, t1: f64, flo: f64, fhi: f64) -> f64 {
    let i0 = ((t0 * FS) as usize).min(x.len());
    let i1 = ((t1 * FS) as usize).min(x.len()).max(i0 + 1);
    let n = 2048usize;
    let mut re = vec![0.0f64; n];
    let len = (i1 - i0).min(n);
    for i in 0..len {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / len as f64).cos();
        re[i] = x[i0 + i] as f64 * w;
    }
    let mut power = 0.0;
    let mut bins = 0u32;
    let df = FS / n as f64;
    let k0 = (flo / df).ceil() as usize;
    let k1 = (fhi / df).floor() as usize;
    for k in k0..=k1.min(n / 2) {
        let w = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        for &sample in &re {
            let s0 = sample + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let sr = s1 - s2 * w.cos();
        let si = s2 * w.sin();
        power += sr * sr + si * si;
        bins += 1;
    }
    let mean = if bins == 0 { 0.0 } else { power / bins as f64 };
    10.0 * mean.max(1e-30).log10()
}

fn main() {
    println!("phone  body    off dB   on dB   delta   H100 expected on this mechanism");
    let rows = [("ʃ", &["ɑ", "ʃ", "ɑ"][..]), ("s", &["ɑ", "s", "ɑ"][..]), ("l", &["ɑ", "l", "ɑ"][..]), ("tʃ", &["ɑ", "tʃ", "ɑ"][..])];
    for body in [BodyName::Female, BodyName::Male] {
        let scale = body.body().scale;
        let scale_db = -20.0 * scale.log10() * 3.0; // 1/k^3, 0 for the male
        for (phone, ipa) in rows {
            let (off, plan) = speak(body, ipa, false);
            let (on, _) = speak(body, ipa, true);
            let seg = plan.segments.iter().find(|s| s.ipa == phone).unwrap_or_else(|| {
                panic!("no {phone} in {}", plan.segments.iter().map(|s| s.ipa.as_str()).collect::<Vec<_>>().join(" "));
            });
            // The frication sits in the consonant. 4–9 kHz is the teeth band, not the vowel.
            let a = band_db(&off, seg.t0, seg.t1, 4000.0, 9000.0);
            let b = band_db(&on, seg.t0, seg.t1, 4000.0, 9000.0);
            let extra = if phone == "l" {
                "lateral leaves the teeth; high band should fall"
            } else if phone == "s" {
                "scale only (anchored near /s/)"
            } else {
                "scale plus a slower jet"
            };
            println!(
                "{phone:<5} {name:<7} {a:7.2}  {b:7.2}  {d:+6.2}   scale {scale_db:+.2} dB; {extra}",
                name = body.as_str(),
                d = b - a,
            );
        }
    }
}
