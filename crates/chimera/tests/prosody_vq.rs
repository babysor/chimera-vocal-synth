//! Spoken-English phrase-final breathy taper (experiment 226): default-on for spoken English
//! vowel/sonorant endings, disabled by `phrase_taper: Some(0.0)`, and never on obstruent endings,
//! singing, or other languages.
use chimera::anatomy::human::BodyMix;
use chimera::control::score::ControlKey;
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};

fn taper_count(ipa: &str, o: &PlanOptions) -> usize {
    plan_utterance(&tokenize_ipa(ipa), o).gestures.iter().filter(|g| g.label_str() == "phrase-taper").count()
}

fn english(taper: Option<f64>) -> PlanOptions {
    PlanOptions { body: BodyMix::MALE, english_speech: true, phrase_taper: taper, ..Default::default() }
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
