//! Spoken-English phrase-final breathy taper (experiment 226) and the experiment 228 contour:
//! prominence-tiered stress breath, a yes/no L* H-H%, declination 0.11, and a stressed F0
//! gesture that ends on the vowel when an unstressed vowel follows.
use chimera::anatomy::human::BodyMix;
use chimera::control::score::ControlKey;
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::phonetics::{Intonation, Plan, Segment};

fn taper_count(ipa: &str, o: &PlanOptions) -> usize {
    plan_utterance(&tokenize_ipa(ipa), o).gestures.iter().filter(|g| g.label_str() == "phrase-taper").count()
}

fn english(taper: Option<f64>) -> PlanOptions {
    PlanOptions { body: BodyMix::MALE, english_speech: true, phrase_taper: taper, ..Default::default() }
}

fn f0s(plan: &Plan) -> Vec<f64> {
    plan.gestures.iter().filter_map(|g| g.targets.get(ControlKey::F0)).collect()
}

#[test]
fn phrase_taper_applies_only_to_spoken_english_sonorant_endings() {
    assert_eq!(taper_count("ˈwɛl", &english(None)), 1, "spoken English defaults to 0.025 cm² taper");
    assert_eq!(taper_count("ˈwɛl", &english(Some(0.0))), 0, "explicit 0 disables taper");
    assert_eq!(taper_count("ˈkæt", &english(None)), 0, "an obstruent ending keeps its release");
    assert_eq!(taper_count("ˈwɛl", &PlanOptions { sung: Some(true), ..english(None) }), 0, "singing is untouched");
    assert_eq!(taper_count("ˈwɛl", &PlanOptions { english_speech: false, ..Default::default() }), 0);

    let plan = plan_utterance(&tokenize_ipa("ˈwɛl"), &english(None));
    let g = plan.gestures.iter().find(|g| g.label_str() == "phrase-taper").expect("taper");
    let exhale = plan.gestures.iter().find(|g| g.label_str() == "exhale").expect("exhale");
    assert!((g.targets.get(ControlKey::ABDUCTION).unwrap() - 0.025).abs() < 1e-12);
    assert!((g.t1 - exhale.t0).abs() < 1e-9, "the taper ends where the exhale starts");
    let span = g.t1 - g.t0;
    assert!(span > 0.07 && span < 0.11, "90 ms before the exhale, got {span}");
    assert_eq!(plan.gestures.iter().filter(|g| g.label_str() == "exhale").count(), 1);
}

#[test]
fn a_yes_no_question_dips_the_nucleus_then_rises() {
    let opts = PlanOptions {
        body: BodyMix::MALE,
        t0: 0.05,
        f0: Some(100.0),
        intonation: Some(Intonation::Question),
        english_speech: true,
        ..Default::default()
    };
    // The question still eases out: experiment 228 did not turn the taper off.
    assert_eq!(taper_count("ˈwɛl", &opts), 1);
    let segs = vec![
        Segment { ipa: "æ".into(), stress: Some(1), dur: Some(0.16), ..Default::default() },
        Segment { ipa: "t".into(), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(0), dur: Some(0.16), ..Default::default() },
    ];
    let risen = f0s(&plan_utterance(&segs, &opts));
    assert!(risen.iter().any(|p| *p < 94.0), "L* on the nuclear vowel, got {risen:?}");
    assert!(risen.iter().any(|p| *p > 136.0), "H-H% on the following vowel, got {risen:?}");

    // Singing and a non-English question keep the legacy last-vowel rise (no L* dip).
    let sung = plan_utterance(&segs, &PlanOptions { sung: Some(true), ..opts.clone() });
    let other = plan_utterance(&segs, &PlanOptions { english_speech: false, ..opts });
    assert!(f0s(&sung).iter().all(|p| *p > 96.0), "singing has no L*, got {:?}", f0s(&sung));
    assert!(f0s(&other).iter().all(|p| *p > 96.0), "other languages have no L*, got {:?}", f0s(&other));
}

#[test]
fn stress_breath_follows_focus_and_the_nuclear_accent() {
    let segs = vec![
        Segment { ipa: "e".into(), stress: Some(1), dur: Some(0.16), pitch_role: 1, word_end: Some(true), ..Default::default() },
        Segment { ipa: "s".into(), ..Default::default() },
        Segment { ipa: "o".into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() },
    ];
    let english = PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() };
    let plan = plan_utterance(&segs, &english);
    assert_eq!(plan.gestures.iter().filter(|g| g.label_str() == "stress-breath").count(), 1, "the primary after focus is deaccented");

    // The same words outside spoken English keep a stress gesture on every primary.
    let other = plan_utterance(&segs, &PlanOptions { english_speech: false, ..english.clone() });
    assert_eq!(other.gestures.iter().filter(|g| g.label_str() == "stress-breath").count(), 2);

    let statement = f0s(&plan_utterance(
        &tokenize_ipa("ˈwɛl"),
        &PlanOptions { f0: Some(100.0), t0: 0.05, intonation: Some(Intonation::Statement), ..english },
    ));
    assert!(statement.iter().any(|p| (*p - 80.5).abs() < 0.05), "statements still land at 0.805×f0, got {statement:?}");
}

fn chain() -> Vec<Segment> {
    vec![
        Segment { ipa: "ɑ".into(), stress: Some(1), dur: Some(0.12), ..Default::default() },
        Segment { ipa: "t".into(), dur: Some(0.05), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.07), ..Default::default() },
        Segment { ipa: "t".into(), dur: Some(0.05), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(1), dur: Some(0.12), ..Default::default() },
    ]
}

fn spoken() -> PlanOptions {
    PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(100.0), english_speech: true, intonation: Some(Intonation::Statement), ..Default::default() }
}

/// The stressed vowel's pitch ends on the vowel, so its ramp does not fill the weak vowel.
/// The weak vowel still holds toward the next accent. Other languages keep the old hold.
#[test]
fn stressed_pitch_releases_before_an_unstressed_vowel() {
    let plan = plan_utterance(&chain(), &spoken());
    let vowel = |ipa: &str| plan.segments.iter().find(|s| s.ipa == ipa).unwrap().clone();
    let pitch_at = |t: f64| plan.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - t).abs() < 1e-9).unwrap();
    let a = vowel("ɑ");
    let schwa = vowel("ə");
    let stressed = pitch_at(a.t0);
    assert!((stressed.t1 - a.t1).abs() < 1e-9, "stressed hold ends on the vowel");
    assert!(stressed.t1 + stressed.ramp_out < schwa.t0 + 0.025, "the ramp no longer fills the weak vowel");
    let weak = pitch_at(schwa.t0);
    assert!(weak.t1 > schwa.t1 + 0.01, "the weak vowel still bridges toward the next accent");

    let other = plan_utterance(&chain(), &PlanOptions { english_speech: false, ..spoken() });
    let a2 = other.segments.iter().find(|s| s.ipa == "ɑ").unwrap();
    let g2 = other.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - a2.t0).abs() < 1e-9).unwrap();
    assert!(g2.t1 > a2.t1 + 0.01, "other languages keep the hold through the consonant");
}

/// Declination is 0.11 of the phrase, not the old 0.10, and only on spoken English.
#[test]
fn spoken_declination_is_a_little_steeper() {
    let long = vec![
        Segment { ipa: "ɑ".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
    ];
    let plan = plan_utterance(&long, &spoken());
    let seg = plan.segments.iter().find(|s| s.ipa == "ə").unwrap();
    let hz = plan.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - seg.t0).abs() < 1e-9).unwrap().targets.get(ControlKey::F0).unwrap();
    let prog = (seg.t0 - 0.05) / (plan.end - 0.05).max(0.2);
    let expect = 100.0 * (1.0 - 0.11 * prog);
    assert!((hz - expect).abs() < 1e-6, "spoken declination {hz} vs {expect} at prog {prog}");
    let legacy = plan_utterance(&long, &PlanOptions { english_speech: false, ..spoken() });
    let seg_l = legacy.segments.iter().find(|s| s.ipa == "ə").unwrap();
    let hz_l = legacy.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - seg_l.t0).abs() < 1e-9).unwrap().targets.get(ControlKey::F0).unwrap();
    let expect_l = 100.0 * (1.0 - 0.10 * prog);
    assert!((hz_l - expect_l).abs() < 1e-6, "other languages stay at 0.10: {hz_l} vs {expect_l}");
    assert!(hz < hz_l, "the spoken line has fallen further");
}
