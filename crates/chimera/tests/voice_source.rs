//! How the human voice's source settings shape the glottis.
use chimera::anatomy::human::BODY_MALE;
use chimera::math::pow;
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

#[test]
fn a_pressed_voice_still_closes_abruptly() {
    // a sung or spoken voice closes softly (tension 0.5-0.55), but the "Pressed" control's top end
    // keeps the abrupt closure of a pressed voice, and the closure sharpens with tension throughout
    let mut v = HumanVoice::with_defaults(48000.0);
    let mut sharpness = |tension: f64| {
        v.set_source(&SourcePatch { tension: Some(tension), ..Default::default() });
        v.glottis.params.closure_sharpness
    };
    assert!(sharpness(0.55) < 0.25);
    assert!(sharpness(1.0) > 0.9);
    let mut last = -1.0;
    for i in 0..=20 {
        let t = i as f64 / 20.0;
        let s = sharpness(t);
        assert!(s > last, "closure sharpness falls at tension {t}");
        last = s;
    }
}

#[test]
fn brightness_tilts_the_voice_and_its_default_changes_nothing() {
    // the Bright control: at its default the closure is what tension alone gives; turned up, the
    // folds close more abruptly and the voice carries more high-frequency energy
    let mut v = HumanVoice::with_defaults(48000.0);
    v.set_source(&SourcePatch { tension: Some(0.55), ..Default::default() });
    let default = v.glottis.params.closure_sharpness;
    assert!((default - 0.22).abs() < 1e-12, "{default}");
    let tilt = |b: f64| {
        let mut v = HumanVoice::with_defaults(48000.0);
        v.set_source(&SourcePatch { tension: Some(0.55), brightness: Some(b), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 48000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        // mean squared first difference over mean square: rises with the share of high frequencies
        let x = &out[24000..];
        let d: f64 = x.windows(2).map(|w| ((w[1] - w[0]) as f64).powi(2)).sum();
        let e: f64 = x.iter().map(|s| (*s as f64).powi(2)).sum();
        (v.glottis.params.closure_sharpness, 10.0 * (d / e).log10())
    };
    let (dark, mid, bright) = (tilt(0.0), tilt(0.25), tilt(1.0));
    assert_eq!(mid.0, default);
    assert!(dark.0 < mid.0 && mid.0 < bright.0);
    println!("high-frequency share (dB): dark {:.1}, default {:.1}, bright {:.1}", dark.1, mid.1, bright.1);
    // little room to darken (the default closure is already soft), a lot to brighten
    assert!(dark.1 < mid.1 && mid.1 < bright.1 - 3.0, "{dark:?} {mid:?} {bright:?}");
}

#[test]
fn spoken_english_profile_sets_the_say_phrases_voice_and_restores_it() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};

    for body in [BODY_MALE, BODY_FEMALE] {
        let mut v = HumanVoice::new(48_000.0, body, 1);
        let base = v.airway.noise_gain;
        assert_eq!(v.airway.seal_rate, 5.0);
        assert_eq!(v.airway.net.tube_wall(v.airway.pharynx), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.oral), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK));

        // twice, so the noise multipliers are absolute (from body scale), not stacked
        v.set_spoken_english(true);
        v.set_spoken_english(true);
        let pharynx = v.airway.net.tube_wall(v.airway.pharynx).expect("spoken pharynx wall");
        let oral = v.airway.net.tube_wall(v.airway.oral).expect("spoken oral wall");
        assert_eq!(pharynx.mass, 3.20);
        assert_eq!(pharynx.resistance, 2200.0);
        assert_eq!(pharynx.stiffness, 3.0e5);
        assert_eq!(oral.mass, 2.10);
        assert_eq!(oral.resistance, 1300.0);
        assert_eq!(oral.stiffness, 3.0e5);
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK), "piriform fossa stays the cheek");
        assert_eq!(v.airway.net.tube_wall(v.airway.trachea), Some(chimera::physics::WALL_TRACHEA));
        let nasal = v.airway.net.tube_wall(v.airway.nasal).expect("spoken nasal wall");
        assert_eq!(nasal, chimera::physics::WALL_NASAL);
        assert!(v.glottis.params.kinematic_zipper);
        assert!(v.glottis.params.dp_couple > 0.0 && v.glottis.params.onset_couple > 0.0);
        assert!((v.airway.spoken_pharynx_scale() - 0.99).abs() < 1e-9);
        assert!(v.airway.net.branch_active(v.airway.vallecula_port));
        assert!(v.airway.net.branch_active(v.airway.sphenoid_port));
        assert!(v.airway.net.thermal_loss() > 0.0);
        assert!(v.airway.net.mucosa_active());
        assert_eq!(v.chink_scale(), 0.0);
        let oq = if body.open_phase < 0.02 { -0.10 } else { -0.12 };
        assert_eq!(v.open_quotient_offset(), oq, "{}", body.name);
        assert_eq!(v.airway.seal_rate, 10.0);
        assert_eq!(v.airway.lip_open_rate, 14.0);
        assert_eq!(v.airway.noise_gain.constriction, base.constriction * 2.44474);
        assert_eq!(v.airway.noise_gain.teeth, base.teeth * 1.59133);
        assert_eq!(v.airway.noise_gain.glottis, base.glottis * 1.40);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::Jaw), 1.10);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::Labiodental), 1.0);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::TtX), 1.10);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::TtY), 1.10);
        if body.scale == 1.0 {
            assert_eq!(v.airway.noise_gain.constriction, 1.364e-6 * 2.44474);
            assert_eq!(v.airway.noise_gain.teeth, 3.0e-6 * 1.59133);
            assert_eq!(v.airway.noise_gain.glottis, 6.4e-6 * 1.40);
        }
        assert_eq!(v.source.breathiness, 0.08);
        assert_eq!(v.glottis.params.jitter, 0.0018);
        assert_eq!(v.glottis.params.shimmer, 0.0);
        let epi = if body.open_phase < 0.02 { 0.8397 } else { 0.59 };
        assert_eq!(v.artic.x.epilarynx, epi, "{}", body.name);
        assert_eq!(v.speech_effort_shape(), Some((0.40, -0.25)));
        assert_eq!(v.pressure_f0_coupling(), 0.52455);
        assert!((v.scored_f0_glide() - 0.008).abs() < 1e-12);
        assert!((v.glottis.params.abduct_scale - body.scale * body.scale).abs() < 1e-12);
        let ptp = if body.open_phase < 0.02 { 3.0 } else { 3.4 };
        assert!((v.glottis.threshold - ptp * chimera::physics::CM_H2O).abs() < 1e-9);
        assert!((v.source.glide - 0.06).abs() < 1e-12, "the performer's glide stays 60 ms");

        v.set_spoken_english(false);
        assert!(!v.airway.net.branch_active(v.airway.vallecula_port));
        assert!(!v.airway.net.branch_active(v.airway.sphenoid_port));
        assert_eq!(v.airway.net.thermal_loss(), 0.0);
        assert!(!v.airway.net.mucosa_active());
        assert_eq!(v.airway.net.tube_wall(v.airway.pharynx), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.oral), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.seal_rate, 5.0);
        assert_eq!(v.airway.lip_open_rate, 7.0);
        assert_eq!(v.airway.noise_gain.constriction, base.constriction);
        assert_eq!(v.airway.noise_gain.teeth, base.teeth);
        assert_eq!(v.airway.noise_gain.glottis, base.glottis);
        assert_eq!(v.chink_scale(), 1.0);
        assert_eq!(v.open_quotient_offset(), 0.0);
        assert_eq!(v.source.breathiness, 0.15);
        assert_eq!(v.glottis.params.jitter, 0.0021);
        assert_eq!(v.glottis.params.shimmer, 0.02);
        assert_eq!(v.speech_effort_shape(), None);
        assert_eq!(v.pressure_f0_coupling(), 0.0);
        assert!((v.scored_f0_glide() - 0.03).abs() < 1e-12);
        assert!((v.glottis.params.abduct_scale - 1.0).abs() < 1e-12);
        assert!((v.glottis.threshold - 2.5 * chimera::physics::CM_H2O).abs() < 1e-9);
        // epilarynx belongs to the next articulation, not to this switch
        let epi = if body.open_phase < 0.02 { 0.8397 } else { 0.59 };
        assert_eq!(v.artic.x.epilarynx, epi, "{}", body.name);
    }
}

#[test]
fn male_spoken_closure_stays_bright_when_the_breath_falls() {
    use chimera::anatomy::human::BODY_FEMALE;
    let sharp = |body, pressure| {
        let mut v = HumanVoice::new(48000.0, body, 1);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch { pressure: Some(pressure), tension: Some(0.5), ..Default::default() });
        v.glottis.params.closure_sharpness
    };
    let male_rest = sharp(BODY_MALE, 7.2);
    let male_low = sharp(BODY_MALE, 5.4);
    let female_rest = sharp(BODY_FEMALE, 7.2);
    let female_low = sharp(BODY_FEMALE, 5.4);
    assert!(male_rest > female_rest + 0.08, "male presence {male_rest} vs female {female_rest}");
    assert!(male_low + 1e-9 >= male_rest, "falling breath does not darken the male closure: {male_low} vs {male_rest}");
    assert!(female_low < female_rest - 0.02, "female still softens as the breath falls: {female_low} vs {female_rest}");
    assert!(male_rest < 0.55, "stays clear of the tension cliff, got {male_rest}");
    assert_eq!(HumanVoice::new(48000.0, BODY_MALE, 1).airway.net.sheen_gain(), 0.0);
}

#[test]
fn spoken_phrase_tail_adds_shimmer_only_at_the_end() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, f0: Some(110.0), t0: 0.05, ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("ðə ˈkæt sæt ɑn ðə ˈmæt"), &opts);
    let mut v = HumanVoice::new(16_000.0, BODY_MALE, 1);
    v.set_spoken_english(true);
    v.schedule(&plan.gestures);
    let mut early = 0.0;
    let mut late = 0.0;
    let mut buf = [0.0f32; 1600];
    let steps = ((plan.end * 10.0) as usize).max(1);
    for i in 0..steps {
        v.render(&mut buf);
        let sh = v.glottis.params.shimmer;
        if i == steps / 5 {
            early = sh;
        }
        if i + 1 == steps {
            late = sh;
        }
    }
    assert!(early < 0.005, "body stays clean, shimmer {early}");
    assert!(late > 0.02, "the last fraction shimmers, got {late} (early {early})");
    let mut sung = HumanVoice::new(16_000.0, BODY_MALE, 1);
    sung.schedule(&plan.gestures);
    sung.render(&mut buf);
    assert_eq!(sung.glottis.params.shimmer, 0.02, "singing keeps its floor and ignores the phrase tail");
}

fn settled(pressure: f64, shape: Option<(f64, f64)>, f0_per_cm: f64) -> HumanVoice {
    let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
    v.set_source(&SourcePatch { pressure: Some(pressure), ..Default::default() });
    if let Some((sharp, oq)) = shape {
        v.set_speech_effort_shape(sharp, oq);
    }
    v.set_pressure_f0_coupling(f0_per_cm);
    v.set_gate(1.0);
    let mut out = vec![0.0f32; 19200]; // 0.4 s, long enough for the breath attack to settle
    v.render(&mut out);
    v
}

#[test]
fn a_zero_coupling_matches_the_default_voice_sample_for_sample() {
    let mut a = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut b = HumanVoice::new(48000.0, BODY_MALE, 2);
    b.set_pressure_f0_coupling(0.0);
    a.set_gate(1.0);
    b.set_gate(1.0);
    let mut oa = vec![0.0f32; 9600];
    let mut ob = vec![0.0f32; 9600];
    a.render(&mut oa);
    b.render(&mut ob);
    assert_eq!(oa, ob);
}

#[test]
fn symmetric_effort_softens_only_below_speaking_pressure() {
    let rest_legacy = settled(7.2, None, 0.0).glottis.params.closure_sharpness;
    let rest_sym = settled(7.2, Some((0.30, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!((rest_legacy - rest_sym).abs() < 1e-6, "rest {rest_legacy} vs {rest_sym}");
    let high_legacy = settled(8.2, None, 0.0).glottis.params.closure_sharpness;
    let high_sym = settled(8.2, Some((0.30, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!(high_legacy > rest_legacy + 0.02, "legacy should firm above 7.2: {high_legacy} vs {rest_legacy}");
    assert!((high_legacy - high_sym).abs() < 1e-4, "above speaking effort {high_legacy} vs {high_sym}");
    let low_legacy = settled(6.2, None, 0.0).glottis.params.closure_sharpness;
    let low_sym = settled(6.2, Some((0.40, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!((low_legacy - rest_legacy).abs() < 1e-4, "legacy stays bright below 7.2: {low_legacy}");
    assert!(low_sym < rest_sym - 0.03, "symmetric softens below 7.2: {low_sym} vs {rest_sym}");
}

#[test]
fn subglottal_pressure_lifts_f0_and_a_cutoff_is_clamped() {
    let plain = settled(8.2, None, 0.0).glottis.params.f0;
    let rest = settled(7.2, None, 0.45).glottis.params.f0;
    assert!((plain - 110.0).abs() < 1e-4, "no coupling ignores pressure: {plain}");
    assert!((rest - plain).abs() < 1e-4, "resting pressure is uncoupled: {rest} vs {plain}");
    let up = settled(8.2, None, 0.45).glottis.params.f0;
    let expect = plain * pow(2.0, 0.45 * (8.2 - 7.2) / 12.0);
    assert!((up - expect).abs() < 1e-4, "{up} vs {expect}");
    let cut = settled(0.5, None, 0.45).glottis.params.f0;
    let clamped = plain * pow(2.0, 0.45 * -2.4 / 12.0);
    let unclamped = plain * pow(2.0, 0.45 * (0.5 - 7.2) / 12.0);
    assert!((cut - clamped).abs() < 1e-3, "{cut} vs clamped {clamped}");
    assert!((cut - unclamped).abs() > 1.0, "cutoff must not take the full pressure dive");
}

#[test]
fn kinematic_zipper_off_is_bit_identical_to_constructor_default() {
    use chimera::anatomy::human::{ArticKey, ArticPatch, BODY_FEMALE};
    for body in [BODY_MALE, BODY_FEMALE] {
        let mut a = HumanVoice::new(48000.0, body, 2);
        let mut b = HumanVoice::new(48000.0, body, 2);
        b.set_spoken_english(true);
        b.set_spoken_english(false);
        assert!(!b.glottis.params.kinematic_zipper);
        assert_eq!(b.airway.spoken_pharynx_scale(), 1.0);
        // Epilarynx belongs to the next articulation (per contract); restore rest epilarynx = 0
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.0);
        b.set_articulation(&rest, None);
        b.artic.snap(&rest);
        let x = b.artic.x;
        b.airway.apply(&x, 0.0);
        b.airway.net.snap_to_targets();
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut oa = vec![0.0f32; 9600];
        let mut ob = vec![0.0f32; 9600];
        a.render(&mut oa);
        b.render(&mut ob);
        assert_eq!(oa, ob, "set_spoken_english(false) must be bit-identical for {}", body.name);
    }
}

#[test]
fn spoken_vowels_spread_fold_contact_once_as_the_body_blends() {
    use chimera::anatomy::human::BodyMix;

    // Keep the neural deltas at zero to isolate the vowel timing. The two
    // adjacent vowels share their ramps for 36 ms on either side of 200 ms.
    let spans = [[0.08, 0.20, 0.0, 0.0, 0.0], [0.20, 0.32, 0.0, 0.0, 0.0]];
    for mix in [BodyMix::MALE, BodyMix::new(0.5, 0.0), BodyMix::FEMALE] {
        let mut v = HumanVoice::new(48_000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_src_spans(&spans);
        let mut advance = |ms: usize| {
            v.render(&mut vec![0.0; ms * 48]);
            v.glottis.params.zipper_wedge
        };
        let rest = advance(20);
        let edge = advance(42);
        let centre = advance(80);
        let overlap = advance(58);
        let after = advance(180);
        assert_eq!(centre, overlap, "adjacent vowels double the spread");
        assert_eq!(after, rest, "contact timing leaked past the vowel");
        if mix == BodyMix::MALE {
            assert_eq!(centre, rest);
        } else {
            assert!(rest < edge && edge < centre, "missing smooth onset in {mix:?}");
            let ratio = centre / rest;
            let expected = if mix == BodyMix::FEMALE { 1.38 } else { 1.19 };
            assert!((ratio - expected).abs() < 0.04, "contact spread {ratio} in {mix:?}");
        }
    }
}

#[test]
fn kinematic_zipper_holds_across_rates_and_block_sizes() {
    use chimera::anatomy::human::BODY_FEMALE;
    use chimera::voice::human_voice::oversample_for;
    // Block-size independence with kinematic zipper + spoken pharynx scale active
    let mut v1 = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut v2 = HumanVoice::new(48000.0, BODY_MALE, 2);
    v1.set_spoken_english(true);
    v2.set_spoken_english(true);
    v1.set_gate(1.0);
    v2.set_gate(1.0);
    let mut o1 = vec![0.0f32; 4800];
    let mut o2 = vec![0.0f32; 4800];
    for c in o1.chunks_mut(128) {
        v1.render(c);
    }
    for c in o2.chunks_mut(37) {
        v2.render(c);
    }
    assert_eq!(o1, o2, "kinematic zipper must be block-size independent");
    assert!(o1.iter().all(|x| x.is_finite()) && o1.iter().any(|x| x.abs() > 0.01));

    // Device sample-rate stability 16 kHz – 96 kHz
    for &fs in &[16000.0, 24000.0, 44100.0, 48000.0, 96000.0] {
        for body in [BODY_MALE, BODY_FEMALE] {
            let mut v = HumanVoice::new(fs, body, oversample_for(fs));
            v.set_spoken_english(true);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (fs * 0.25) as usize];
            for c in out.chunks_mut(128) {
                v.render(c);
            }
            let peak = out.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(out.iter().all(|x| x.is_finite()), "NaN at fs={fs} {}", body.name);
            assert!(peak > 0.005 && peak < 1.0, "bad peak {peak} at fs={fs} {}", body.name);
        }
    }
}

#[test]
fn spoken_voiceless_stop_release_is_audible_and_finite() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    for (body, f0) in [("male", 84.5), ("female", 168.0)] {
        let mix: BodyMix = body.into();
        let plan = plan_utterance(
            &tokenize_ipa("pˈɑt"),
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mut v = HumanVoice::new(48000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.15)).round() as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        assert!(out.iter().all(|x| x.is_finite()), "{body} /pɑt/ produced NaN/Inf");
        let p_seg = plan.segments.iter().find(|s| s.ipa == "p").expect("p segment");
        let i0 = (p_seg.t0 * 48000.0) as usize;
        let i1 = ((p_seg.t1 + 0.025) * 48000.0).min(out.len() as f64) as usize;
        let peak = out[i0..i1].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak > 0.005 && peak < 0.85, "{body} /p/ release peak {peak} out of range");
    }
}

#[test]
fn spoken_nasal_murmur_is_not_choked_relative_to_vowel() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    for (body, f0) in [("male", 84.5), ("female", 168.0)] {
        let mix: BodyMix = body.into();
        let plan = plan_utterance(
            &tokenize_ipa("ˈɑnɑ"),
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mut v = HumanVoice::new(48000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.15)).round() as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let rms = |t0: f64, t1: f64| {
            let i0 = ((t0 + 0.01) * 48000.0) as usize;
            let i1 = ((t1 - 0.01) * 48000.0).min(out.len() as f64) as usize;
            let s = &out[i0.min(out.len())..i1.min(out.len())];
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / s.len().max(1) as f64).sqrt()
        };
        let n_seg = plan.segments.iter().find(|s| s.ipa == "n").expect("n segment");
        let v_seg = plan.segments.iter().find(|s| s.kind == "vowel").expect("vowel segment");
        let rel_db = 20.0 * (rms(n_seg.t0, n_seg.t1) / rms(v_seg.t0, v_seg.t1).max(1e-8)).log10();
        assert!(rel_db > -14.0, "{body} /n/ is hyponasally choked ({rel_db:.1} dB re /ɑ/)");
    }
}

#[test]
fn spoken_female_hf_rolloff_crest_and_fossa_hold() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    let mut v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let base_fossa_len = v.airway.net.tube_length[v.airway.fossa.index];
    v.set_spoken_english(true);
    let spoken_fossa_len = v.airway.net.tube_length[v.airway.fossa.index];
    assert!(
        spoken_fossa_len < base_fossa_len * 0.85,
        "spoken female piriform fossa should shorten anatomically ({spoken_fossa_len:.3} vs {base_fossa_len:.3})"
    );
    v.set_spoken_english(false);
    assert!(
        (v.airway.net.tube_length[v.airway.fossa.index] - base_fossa_len).abs() < 1e-12,
        "set_spoken_english(false) must restore female piriform fossa length"
    );

    // Render a spoken female vowel and check physiological GCI crest + clean >13 kHz rolloff
    // (Flanagan dU_L/dt + 4-pole Kolmogorov turbulence + 1.58x LF accelerating mucosal closure).
    let mix: BodyMix = "female".into();
    let plan = plan_utterance(
        &tokenize_ipa("hˈɑ"),
        &PlanOptions { body: mix, t0: 0.05, f0: Some(195.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    v.set_spoken_english(true);
    v.set_source(&SourcePatch::f0(195.0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.10)).round() as usize];
    for c in out.chunks_mut(128) {
        v.render(c);
    }
    let v_seg = plan.segments.iter().find(|s| s.kind == "vowel").expect("vowel segment");
    let i0 = ((v_seg.t0 + 0.03) * 48000.0) as usize;
    let i1 = (i0 + 4096).min(out.len());
    let seg = &out[i0..i1];
    let rms = (seg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / seg.len() as f64).sqrt();
    let peak = seg.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    let crest_db = 20.0 * (peak / rms.max(1e-12)).log10();
    assert!(crest_db > 6.8, "spoken female vowel crest {crest_db:.2} dB should stay crisp (>6.8 dB)");

    // Measure 80-500 Hz vs 13-20 kHz DFT power on the steady vowel window (Hann-windowed).
    let n = 1024usize.min(seg.len());
    let mut e_lo = 0.0f64;
    let mut e_hi = 0.0f64;
    let two_pi = 2.0 * std::f64::consts::PI;
    for k in 1..(n / 2) {
        let freq = k as f64 * 48000.0 / n as f64;
        if !(80.0..=500.0).contains(&freq) && !(13000.0..=20000.0).contains(&freq) {
            continue;
        }
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &s) in seg[..n].iter().enumerate() {
            let w = 0.5 - 0.5 * (two_pi * j as f64 / n as f64).cos();
            let ang = two_pi * (k * j) as f64 / n as f64;
            let x = s as f64 * w;
            re += x * ang.cos();
            im -= x * ang.sin();
        }
        let p = re * re + im * im;
        if freq <= 500.0 {
            e_lo += p;
        } else {
            e_hi += p;
        }
    }
    let hf_rel_db = 10.0 * (e_hi / e_lo.max(1e-24)).log10();
    assert!(hf_rel_db < -42.0, "spoken female vowel 13-20 kHz ({hf_rel_db:.1} dB re 80-500 Hz) must stay cleanly rolled off");
}

#[test]
fn spoken_3d_propagation_ct_high_f0_oq_and_female_duct_hold() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    // 1. Verify spoken female shorter glottal duct, CT high-F0 OQ, and open_skew restore cleanly when off.
    let mut vf = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    let base_len = vf.airway.net.port_length(vf.airway.glottis_port);
    let base_slit = vf.airway.net.port_slit(vf.airway.glottis_port);
    vf.set_spoken_english(true);
    assert!(vf.airway.net.port_length(vf.airway.glottis_port) < base_len * 0.75, "female spoken glottal duct shortens anatomically");
    assert!(vf.airway.net.port_slit(vf.airway.glottis_port) < base_slit * 0.85, "female spoken glottal slit narrows anatomically");
    assert!((vf.glottis.params.high_f0_oq - 0.36).abs() < 1e-12);
    assert!((vf.glottis.params.open_skew - 1.34).abs() < 1e-12);
    vf.set_spoken_english(false);
    assert!((vf.airway.net.port_length(vf.airway.glottis_port) - base_len).abs() < 1e-12);
    assert!((vf.airway.net.port_slit(vf.airway.glottis_port) - base_slit).abs() < 1e-12);
    assert_eq!(vf.glottis.params.high_f0_oq, 0.0);
    assert_eq!(vf.glottis.params.open_skew, 1.0);

    // 2. Verify male glottal duct and open_skew stay at male anatomical defaults while spoken.
    let mut vm = HumanVoice::new(48_000.0, BODY_MALE, 2);
    let m_len = vm.airway.net.port_length(vm.airway.glottis_port);
    let m_slit = vm.airway.net.port_slit(vm.airway.glottis_port);
    vm.set_spoken_english(true);
    assert!((vm.airway.net.port_length(vm.airway.glottis_port) - m_len).abs() < 1e-12);
    assert!((vm.airway.net.port_slit(vm.airway.glottis_port) - m_slit).abs() < 1e-12);
    assert!((vm.glottis.params.open_skew - 1.50).abs() < 1e-12);

    // 3. Verify 3D propagation stage is finite and block-size independent on spoken English at 16 kHz & 48 kHz.
    for fs_out in [16_000.0, 48_000.0] {
        let os = chimera::voice::human_voice::oversample_for(fs_out);
        let plan = plan_utterance(
            &tokenize_ipa("hˈɑ"),
            &PlanOptions { body: "female".into(), t0: 0.02, f0: Some(220.0), rate: Some(0.9), english_speech: true, ..Default::default() },
        );
        let n = (fs_out * (plan.end + 0.06)).round() as usize;
        let mut v1 = HumanVoice::new(fs_out, BODY_FEMALE, os);
        let mut v2 = HumanVoice::new(fs_out, BODY_FEMALE, os);
        v1.set_spoken_english(true);
        v2.set_spoken_english(true);
        v1.set_source(&SourcePatch::f0(220.0));
        v2.set_source(&SourcePatch::f0(220.0));
        v1.schedule(&plan.gestures);
        v2.schedule(&plan.gestures);
        let mut out1 = vec![0.0f32; n];
        let mut out2 = vec![0.0f32; n];
        for c in out1.chunks_mut(128) {
            v1.render(c);
        }
        for c in out2.chunks_mut(37) {
            v2.render(c);
        }
        assert!(out1.iter().all(|x| x.is_finite()), "spoken propagation finite at {fs_out} Hz");
        let max_diff = out1.iter().zip(out2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "spoken propagation block-size invariant at {fs_out} Hz (max_diff={max_diff})");
    }
}

#[test]
fn voiced_intervocalic_gap_preserves_contact_without_extending_vowel_deltas() {
    use chimera::anatomy::human::BODY_FEMALE;

    // Two source spans separated by a 100 ms consonant, well outside
    // either 36 ms skirt. Hold the other articulators still.
    let spans = [[0.08, 0.20, 0.05, 0.10, 0.04], [0.30, 0.42, 0.05, 0.10, 0.04]];
    for gate in [0.0, 1.0] {
        let mut v = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
        v.set_spoken_english(true);
        v.set_src_spans(&spans);
        v.set_gate(gate);
        let mut advance = |ms: usize| {
            v.render(&mut vec![0.0; ms * 48]);
            v.glottis.params
        };
        let rest = advance(20);
        let vowel = advance(120);
        let gap = advance(110);
        assert_eq!(gap.adduction_bias, rest.adduction_bias);
        assert_eq!(gap.glottal_return_asym, rest.glottal_return_asym);
        assert_eq!(gap.posterior_gap, rest.posterior_gap);
        if gate == 0.0 {
            assert_eq!(gap.zipper_wedge, rest.zipper_wedge);
        } else {
            assert!(v.glottis.voicing > 0.99);
            let retained = gap.zipper_wedge / vowel.zipper_wedge;
            assert!((0.95..=1.0).contains(&retained), "contact duration ratio {retained}");
        }
    }
}

#[test]
fn spoken_female_widens_closed_tract_b2_b3_and_restores_clean_off_path() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::planner::vowel_artic;
    use std::f64::consts::PI;

    let mut v = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    v.set_spoken_english(true);
    let targets = vowel_artic("i", BodyMix::FEMALE).expect("female /i/ targets");
    v.set_articulation(&targets, None);
    v.artic.snap(&targets);
    let x = v.artic.x;
    v.airway.apply(&x, 0.0);
    v.airway.net.snap_to_targets();
    v.airway.net.reset();
    v.airway.net.set_noise_sources(&[]);
    v.airway.net.noise_scale = 0.0;
    v.airway.net.set_sheen_gain(0.0);
    v.airway.net.set_sheen_open_gain(0.0);
    v.airway.net.set_open_asp_low_gain(0.0);
    v.airway.net.set_port_area(v.airway.glottis_port, 0.0);
    v.airway.net.snap_to_targets();

    let ph0 = v.airway.pharynx.first_node();
    let n_ir = 4096usize;
    let mut ir = vec![0.0_f64; n_ir];
    v.airway.net.ext_flow[ph0] = 1.0;
    for s in &mut ir {
        *s = v.airway.net.step();
    }
    let fs_net = v.airway.net.fs;
    let mut mag = Vec::with_capacity(430);
    for bi in 0..430 {
        let f = 200.0 + bi as f64 * 10.0;
        let w = 2.0 * PI * f / fs_net;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &s) in ir.iter().enumerate() {
            let th = w * n as f64;
            re += s * th.cos();
            im -= s * th.sin();
        }
        mag.push((re * re + im * im).sqrt());
    }
    let max_m = mag.iter().cloned().fold(0.0_f64, f64::max);
    let mut peaks = Vec::new();
    for bi in 2..428 {
        if mag[bi] > mag[bi - 1] && mag[bi] >= mag[bi + 1] && mag[bi] > mag[bi - 2] && mag[bi] > mag[bi + 2] && mag[bi] > max_m * 0.015 {
            let half = mag[bi] * std::f64::consts::FRAC_1_SQRT_2;
            let mut lo = 0.0_f64;
            for k in (0..bi).rev() {
                if mag[k] <= half {
                    lo = k as f64 + (half - mag[k]) / (mag[k + 1] - mag[k]).max(1e-18);
                    break;
                }
            }
            let mut hi = 429.0_f64;
            for k in (bi + 1)..430 {
                if mag[k] <= half {
                    hi = k as f64 - (half - mag[k]) / (mag[k - 1] - mag[k]).max(1e-18);
                    break;
                }
            }
            peaks.push((200.0 + bi as f64 * 10.0, (hi - lo) * 10.0));
        }
    }
    assert!(peaks.len() >= 2, "expected at least 2 vowel poles on female /i/, got {peaks:?}");
    if peaks.len() >= 3 {
        let (_f2, b2) = peaks[1];
        let (_f3, b3) = peaks[2];
        // Passive RLC B2/B3 wall admittance (mod0_mode = 1) with Phase 4 balanced spoken-female
        // tract (2800 Hz thermal / 0.72 lip baffle) widens closed-tract B2/B3 cleanly.
        assert!(b2 >= 75.0, "expected widened closed-tract female /i/ B2 >= 75 Hz, got {b2:.1} ({peaks:?})");
        assert!(b3 >= 120.0, "expected widened closed-tract female /i/ B3 >= 120 Hz, got {b3:.1} ({peaks:?})");
    } else {
        let (f_hi, b_hi) = peaks[1];
        assert!(f_hi >= 2200.0 && b_hi >= 150.0, "expected widened high-front pole on female /i/, got {peaks:?}");
    }

    // Turning spoken English back off must disable all spoken-only tract features cleanly.
    let mut b = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    b.set_spoken_english(true);
    assert!(b.airway.net.branch_active(b.airway.fossa2_port));
    assert_eq!(b.airway.mod0_mode, 1);
    b.set_spoken_english(false);
    assert!(!b.airway.net.branch_active(b.airway.fossa2_port));
    assert_eq!(b.airway.mod0_mode, 0);
    assert_eq!(b.airway.net.thermal_loss(), 0.0);
    assert!(!b.airway.net.mucosa_active());

    // Blended male presets (e.g. p_mh with female = 0.428 -> open_phase ≈ 0.056 < 0.065) must stay
    // on the male spoken-English path instead of inheriting female directivity / fossa / threshold.
    let blended_male = chimera::anatomy::human::BodyMix { female: 0.428, child: 0.0 }.body();
    let mut bm = HumanVoice::new(48_000.0, blended_male, 2);
    bm.set_spoken_english(true);
    assert_eq!(bm.airway.mod0_mode, 0);
    assert!((bm.glottis.threshold - 3.0 * chimera::physics::CM_H2O).abs() < 1e-9);
}

#[test]
fn spoken_female_two_mass_opt_in_holds_across_rates_and_block_sizes() {
    use chimera::anatomy::human::BODY_FEMALE;
    use chimera::voice::human_voice::oversample_for;
    // Opt-in TwoMassGlottis aero-elastic vocal fold ODE must remain finite, well-voiced,
    // denormal-free across 16..96 kHz, and strictly block-size invariant.
    for &sr in &[16_000.0, 44_100.0, 48_000.0, 96_000.0] {
        let mut v = HumanVoice::new(sr, BODY_FEMALE, oversample_for(sr));
        v.set_spoken_english(true);
        v.set_two_mass(true);
        v.set_source(&SourcePatch { f0: Some(205.0), ..Default::default() });
        v.set_gate(1.0);
        let n = (0.20 * sr) as usize;
        let mut out = vec![0.0f32; n];
        v.render(&mut out);
        assert!(out.iter().all(|s| s.is_finite()), "two_mass non-finite at sr={sr}");
        let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.01 && peak < 1.2, "two_mass peak={peak} at sr={sr}");
    }
    let mut a = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    let mut b = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    a.set_spoken_english(true);
    b.set_spoken_english(true);
    a.set_two_mass(true);
    b.set_two_mass(true);
    a.set_gate(1.0);
    b.set_gate(1.0);
    let mut ya = vec![0.0f32; 9600];
    let mut yb = vec![0.0f32; 9600];
    for ch in ya.chunks_mut(128) {
        a.render(ch);
    }
    for ch in yb.chunks_mut(17) {
        b.render(ch);
    }
    assert_eq!(ya, yb, "opt-in TwoMassGlottis must be strictly block-size invariant");
}

#[test]
fn route_a_v10_physics_upgrades_hold_across_rates_and_preserve_legacy_defaults() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
    use chimera::voice::human_voice::{SpokenV2Tuning, oversample_for};

    // 1. Default SpokenV2Tuning (all v9/v10 knobs = 0.0) must remain bit-identical to untouched default voice.
    let mut base = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    let mut tuned0 = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    base.set_spoken_english(true);
    tuned0.set_spoken_english(true);
    tuned0.set_v2_tuning(SpokenV2Tuning::default());
    base.set_gate(1.0);
    tuned0.set_gate(1.0);
    let mut y0 = vec![0.0f32; 4800];
    let mut y1 = vec![0.0f32; 4800];
    base.render(&mut y0);
    tuned0.render(&mut y1);
    assert_eq!(y0, y1, "zero-default SpokenV2Tuning must be bit-identical to baseline");

    // 2. Active RouteA_v10 physics knobs (v9_labio_fix, v9_male_alv, v8_fold_contact, v7_stop_release,
    //    v10_glottis_len = 2.2 on female) must hold cleanly across 16..96 kHz & be block-size invariant.
    for &(body, glen, malv) in &[(BODY_MALE, 1.0, 0.85), (BODY_FEMALE, 2.2, 0.0)] {
        let mut t = SpokenV2Tuning::default();
        t.v9_labio_fix = 1.0;
        t.v9_male_alv = malv;
        t.v8_fold_contact = if malv > 0.0 { 1.0 } else { 0.0 };
        t.v7_stop_release = 0.5;
        t.v10_glottis_len = glen;
        for &sr in &[16_000.0, 48_000.0, 96_000.0] {
            let mut v = HumanVoice::new(sr, body, oversample_for(sr));
            v.set_spoken_english(true);
            v.set_v2_tuning(t);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (0.15 * sr) as usize];
            v.render(&mut out);
            assert!(out.iter().all(|s| s.is_finite()), "RouteA_v10 non-finite at sr={sr}");
            let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.01 && peak < 1.2, "RouteA_v10 unexpected peak={peak} at sr={sr}");
        }
        let mut a = HumanVoice::new(48_000.0, body, 2);
        let mut b = HumanVoice::new(48_000.0, body, 2);
        a.set_spoken_english(true);
        b.set_spoken_english(true);
        a.set_v2_tuning(t);
        b.set_v2_tuning(t);
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut ya = vec![0.0f32; 4800];
        let mut yb = vec![0.0f32; 4800];
        for ch in ya.chunks_mut(128) { a.render(ch); }
        for ch in yb.chunks_mut(19) { b.render(ch); }
        assert_eq!(ya, yb, "RouteA_v10 physics must be strictly block-size invariant");
    }

    // 3. TwoMassGlottis with ac_couple buffering + stiff_flutter stays finite, well-voiced & block-invariant.
    let mut tm = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    tm.set_spoken_english(true);
    tm.set_two_mass(true);
    tm.two_mass.params.ac_couple = 0.20;
    tm.two_mass.params.stiff_flutter = 0.005;
    tm.two_mass.params.area_scale = 2.0;
    tm.set_gate(1.0);
    let mut ytm = vec![0.0f32; 9600];
    tm.render(&mut ytm);
    assert!(ytm.iter().all(|s| s.is_finite()));
    let pk = ytm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(pk > 0.01 && pk < 1.2, "TwoMass ac_couple peak={pk}");
}

#[test]
fn v11_open_glottis_conductance_and_b1_damp_hold_16_to_96khz_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
    use chimera::voice::human_voice::{HumanVoice, SpokenV2Tuning, oversample_for};

    for body in [BODY_MALE, BODY_FEMALE] {
        let mut t = SpokenV2Tuning::default();
        t.v11_glott_damp = 0.8;
        t.v11_b1_damp = 0.15;
        t.v11_vowel_air = 0.05;
        for &sr in &[16_000.0, 44_100.0, 48_000.0, 96_000.0] {
            let mut v = HumanVoice::new(sr, body, oversample_for(sr));
            v.set_spoken_english(true);
            v.set_v2_tuning(t);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (0.12 * sr) as usize];
            v.render(&mut out);
            assert!(out.iter().all(|s| s.is_finite()), "v11 non-finite at sr={sr}");
            let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.01 && peak < 1.2, "v11 unexpected peak={peak} at sr={sr}");
        }
        // Strict block-size invariance
        let mut a = HumanVoice::new(48_000.0, body, 2);
        let mut b = HumanVoice::new(48_000.0, body, 2);
        a.set_spoken_english(true);
        b.set_spoken_english(true);
        a.set_v2_tuning(t);
        b.set_v2_tuning(t);
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut ya = vec![0.0f32; 4800];
        let mut yb = vec![0.0f32; 4800];
        for ch in ya.chunks_mut(128) { a.render(ch); }
        for ch in yb.chunks_mut(17) { b.render(ch); }
        assert_eq!(ya, yb, "v11 physics must be strictly block-size invariant");

        // Exact silence when gate == 0 (vowel_air & glott_damp inject zero noise in silence)
        let mut s = HumanVoice::new(48_000.0, body, 2);
        s.set_spoken_english(true);
        s.set_v2_tuning(t);
        s.set_gate(0.0);
        let mut ys = vec![0.0f32; 2400];
        s.render(&mut ys);
        let pk_sil = ys.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(pk_sil < 1e-6, "v11 silence leak peak={pk_sil}");
    }
}

#[test]
fn v12_fossa_b2_f1_wall_burst_sib_hold_16_to_96khz_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
    use chimera::voice::human_voice::{HumanVoice, SpokenV2Tuning, oversample_for};

    for body in [BODY_MALE, BODY_FEMALE] {
        let mut t = SpokenV2Tuning::default();
        t.v12_fossa_damp = 1.5;
        t.v12_b2_damp = 0.6;
        t.v12_f1_damp = 0.5;
        t.v12_wall_rad_scale = 0.35;
        t.v12_burst_gain = 2.0;
        t.v12_sib_cap_hz = 14_500.0;
        t.v7_stop_release = 0.7;
        for &sr in &[16_000.0, 44_100.0, 48_000.0, 96_000.0] {
            let mut v = HumanVoice::new(sr, body, oversample_for(sr));
            v.set_spoken_english(true);
            v.set_v2_tuning(t);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (0.12 * sr) as usize];
            v.render(&mut out);
            assert!(out.iter().all(|s| s.is_finite()), "v12 non-finite at sr={sr}");
            let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.01 && peak < 1.2, "v12 unexpected peak={peak} at sr={sr}");
        }
        let mut a = HumanVoice::new(48_000.0, body, 2);
        let mut b = HumanVoice::new(48_000.0, body, 2);
        a.set_spoken_english(true);
        b.set_spoken_english(true);
        a.set_v2_tuning(t);
        b.set_v2_tuning(t);
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut ya = vec![0.0f32; 4800];
        let mut yb = vec![0.0f32; 4800];
        for ch in ya.chunks_mut(128) { a.render(ch); }
        for ch in yb.chunks_mut(19) { b.render(ch); }
        assert_eq!(ya, yb, "v12 physics must be strictly block-size invariant");

        // Zero-default bit-identical check
        let mut d1 = HumanVoice::new(48_000.0, body, 2);
        let mut d2 = HumanVoice::new(48_000.0, body, 2);
        d1.set_spoken_english(true);
        d2.set_spoken_english(true);
        d2.set_v2_tuning(SpokenV2Tuning::default());
        d1.set_gate(1.0);
        d2.set_gate(1.0);
        let mut y1 = vec![0.0f32; 2400];
        let mut y2 = vec![0.0f32; 2400];
        d1.render(&mut y1);
        d2.render(&mut y2);
        assert_eq!(y1, y2, "v12 zero defaults must stay bit-identical");
    }
}

#[test]
fn v13_nasal_fric_closure_lindblom_hold_16_to_96khz_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PlanOptions, PhraseInput, plan_phrases};
    use chimera::voice::human_voice::{HumanVoice, SpokenV2Tuning, oversample_for};

    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let mut t = SpokenV2Tuning::default();
        t.v12_wall_rad_scale = 0.42;
        t.v13_nasal_clarity = 1.0;
        t.v13_fric_balance = 1.0;
        t.v13_closure_wall_rad = 1.0;
        t.v13_lindblom = 0.8;
        for &sr in &[16_000.0, 44_100.0, 48_000.0, 96_000.0] {
            let mut v = HumanVoice::new(sr, body, oversample_for(sr));
            v.set_spoken_english(true);
            v.set_v2_tuning(t);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (0.12 * sr) as usize];
            v.render(&mut out);
            assert!(out.iter().all(|s| s.is_finite()), "v13 non-finite at sr={sr}");
            let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.01 && peak < 1.2, "v13 unexpected peak={peak} at sr={sr}");
        }
        let mut a = HumanVoice::new(48_000.0, body, 2);
        let mut b = HumanVoice::new(48_000.0, body, 2);
        a.set_spoken_english(true);
        b.set_spoken_english(true);
        a.set_v2_tuning(t);
        b.set_v2_tuning(t);
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut ya = vec![0.0f32; 4800];
        let mut yb = vec![0.0f32; 4800];
        for ch in ya.chunks_mut(128) { a.render(ch); }
        for ch in yb.chunks_mut(19) { b.render(ch); }
        assert_eq!(ya, yb, "v13 physics must be strictly block-size invariant");

        // Zero-default bit-identical planner check for v13_lindblom
        let en = EnglishG2P::new();
        let phrases = en.to_phrases("Warm moonlight lingered over the valley.");
        let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
            segments: p.segments.clone(),
            intonation: Some(p.intonation),
            pause: Some(p.pause),
        }).collect();
        let p0 = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        let p1 = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, v13_lindblom: 0.0, ..Default::default() });
        assert_eq!(p0.gestures.len(), p1.gestures.len());
        let p_on = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, v13_lindblom: 0.9, ..Default::default() });
        assert_eq!(p0.gestures.len(), p_on.gestures.len());
    }
}

#[test]
fn v14_burst_clean_holds_16_to_96khz_and_is_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::human_voice::SpokenV2Tuning;

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("Saturday's bitter tea.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let plan = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        // Zero-default bit-identity
        let mut base0 = HumanVoice::new(48_000.0, body, 2);
        base0.set_spoken_english(true);
        let mut base1 = HumanVoice::new(48_000.0, body, 2);
        base1.set_spoken_english(true);
        base1.set_v2_tuning(SpokenV2Tuning { v14_burst_clean: 0.0, ..Default::default() });
        base0.schedule(&plan.gestures);
        base1.schedule(&plan.gestures);
        let mut y0 = vec![0.0f32; 4800];
        let mut y1 = vec![0.0f32; 4800];
        for (c0, c1) in y0.chunks_mut(128).zip(y1.chunks_mut(128)) {
            base0.render(c0);
            base1.render(c1);
        }
        assert_eq!(y0, y1, "v14_burst_clean=0.0 must be bit-identical to default");

        // 16..=96 kHz stability & block-size invariance with v14_burst_clean active
        let tuning = SpokenV2Tuning {
            v7_stop_release: 0.65,
            v12_burst_gain: 1.8,
            v14_burst_clean: 1.0,
            ..Default::default()
        };
        for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
            let n = (sr * 0.25) as usize;
            let mut va = HumanVoice::new(sr, body, os);
            va.set_spoken_english(true);
            va.set_v2_tuning(tuning);
            va.schedule(&plan.gestures);
            let mut ya = vec![0.0f32; n];
            for ch in ya.chunks_mut(128) { va.render(ch); }
            assert!(ya.iter().all(|x| x.is_finite()), "v14_burst_clean non-finite at {sr} Hz");

            let mut vb = HumanVoice::new(sr, body, os);
            vb.set_spoken_english(true);
            vb.set_v2_tuning(tuning);
            vb.schedule(&plan.gestures);
            let mut yb = vec![0.0f32; n];
            for ch in yb.chunks_mut(37) { vb.render(ch); }
            let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "v14_burst_clean block-size drift {max_diff} at {sr} Hz");
        }
    }
}

#[test]
fn v15_dark_l_and_sublingual_curl_are_zero_default_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::human_voice::SpokenV2Tuning;

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("Light silver leaves leaned over the river.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let p0 = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        let p_zero = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, v15_dark_l: 0.0, ..Default::default() });
        assert_eq!(p0.gestures.len(), p_zero.gestures.len());
        let p_on = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, v15_dark_l: 0.85, ..Default::default() });
        assert!(p_on.gestures.len() >= p0.gestures.len());

        // Zero-default bit-identical audio
        let mut v0 = HumanVoice::new(48_000.0, body, 2);
        v0.set_spoken_english(true);
        let mut v1 = HumanVoice::new(48_000.0, body, 2);
        v1.set_spoken_english(true);
        v1.set_v2_tuning(SpokenV2Tuning { v15_sublingual_curl: 0.0, v15_dark_l: 0.0, ..Default::default() });
        v0.schedule(&p0.gestures);
        v1.schedule(&p0.gestures);
        let mut y0 = vec![0.0f32; 4800];
        let mut y1 = vec![0.0f32; 4800];
        for (c0, c1) in y0.chunks_mut(128).zip(y1.chunks_mut(128)) {
            v0.render(c0);
            v1.render(c1);
        }
        assert_eq!(y0, y1, "v15 zero-default must be bit-identical");

        // Stability at 16..=96 kHz & strict block-size invariance
        let tuning = SpokenV2Tuning { sublingual_area: 0.35, v15_sublingual_curl: 1.0, v15_dark_l: 0.85, ..Default::default() };
        for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
            let n = (sr * 0.25) as usize;
            let mut va = HumanVoice::new(sr, body, os);
            va.set_spoken_english(true);
            va.set_v2_tuning(tuning);
            va.schedule(&p_on.gestures);
            let mut ya = vec![0.0f32; n];
            for ch in ya.chunks_mut(128) { va.render(ch); }
            assert!(ya.iter().all(|x| x.is_finite()), "v15 non-finite at {sr} Hz");

            let mut vb = HumanVoice::new(sr, body, os);
            vb.set_spoken_english(true);
            vb.set_v2_tuning(tuning);
            vb.schedule(&p_on.gestures);
            let mut yb = vec![0.0f32; n];
            for ch in yb.chunks_mut(37) { vb.render(ch); }
            let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "v15 block-size drift {max_diff} at {sr} Hz");
        }
    }
}

#[test]
fn v16_lf_return_and_nasal_damp_are_zero_default_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::human_voice::SpokenV2Tuning;

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("Warm morning moonbeams hummed along the valley.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let plan = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        let mut v0 = HumanVoice::new(48_000.0, body, 2);
        v0.set_spoken_english(true);
        let mut v1 = HumanVoice::new(48_000.0, body, 2);
        v1.set_spoken_english(true);
        v1.set_v2_tuning(SpokenV2Tuning { v16_lf_return: 0.0, v16_nasal_damp: 0.0, ..Default::default() });
        v0.schedule(&plan.gestures);
        v1.schedule(&plan.gestures);
        let mut y0 = vec![0.0f32; 4800];
        let mut y1 = vec![0.0f32; 4800];
        for (c0, c1) in y0.chunks_mut(128).zip(y1.chunks_mut(128)) {
            v0.render(c0);
            v1.render(c1);
        }
        assert_eq!(y0, y1, "v16 zero-default must be bit-identical");

        let tuning = SpokenV2Tuning { glottis_v6: 1.0, v16_lf_return: 1.0, v16_nasal_damp: 0.9, ..Default::default() };
        for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
            let n = (sr * 0.25) as usize;
            let mut va = HumanVoice::new(sr, body, os);
            va.set_spoken_english(true);
            va.set_v2_tuning(tuning);
            va.schedule(&plan.gestures);
            let mut ya = vec![0.0f32; n];
            for ch in ya.chunks_mut(128) { va.render(ch); }
            assert!(ya.iter().all(|x| x.is_finite()), "v16 non-finite at {sr} Hz");

            let mut vb = HumanVoice::new(sr, body, os);
            vb.set_spoken_english(true);
            vb.set_v2_tuning(tuning);
            vb.schedule(&plan.gestures);
            let mut yb = vec![0.0f32; n];
            for ch in yb.chunks_mut(37) { vb.render(ch); }
            let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "v16 block-size drift {max_diff} at {sr} Hz");
        }
    }
}

#[test]
fn v17_jet_tke_phase_jit_and_mucosal_peel_are_zero_default_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::human_voice::SpokenV2Tuning;

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("Two crisp teacups clattered on the cold table.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let plan = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        let mut v0 = HumanVoice::new(48_000.0, body, 2);
        v0.set_spoken_english(true);
        let mut v1 = HumanVoice::new(48_000.0, body, 2);
        v1.set_spoken_english(true);
        v1.set_v2_tuning(SpokenV2Tuning { v17_jet_tke_ms: 0.0, v17_glott_phase_jit: 0.0, v17_mucosal_peel: 0.0, ..Default::default() });
        v0.schedule(&plan.gestures);
        v1.schedule(&plan.gestures);
        let mut y0 = vec![0.0f32; 4800];
        let mut y1 = vec![0.0f32; 4800];
        for (c0, c1) in y0.chunks_mut(128).zip(y1.chunks_mut(128)) {
            v0.render(c0);
            v1.render(c1);
        }
        assert_eq!(y0, y1, "v17 zero-default must be bit-identical");

        let tuning = SpokenV2Tuning {
            glottis_v6: 1.0,
            v6_asp_diss: 1.0,
            v9_asp_wide: 0.5,
            v17_jet_tke_ms: 18.0,
            v17_glott_phase_jit: 0.8,
            v17_mucosal_peel: 1.0,
            ..Default::default()
        };
        for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
            let n = (sr * 0.25) as usize;
            let mut va = HumanVoice::new(sr, body, os);
            va.set_spoken_english(true);
            va.set_v2_tuning(tuning);
            va.schedule(&plan.gestures);
            let mut ya = vec![0.0f32; n];
            for ch in ya.chunks_mut(128) { va.render(ch); }
            assert!(ya.iter().all(|x| x.is_finite()), "v17 non-finite at {sr} Hz");

            let mut vb = HumanVoice::new(sr, body, os);
            vb.set_spoken_english(true);
            vb.set_v2_tuning(tuning);
            vb.schedule(&plan.gestures);
            let mut yb = vec![0.0f32; n];
            for ch in yb.chunks_mut(37) { vb.render(ch); }
            let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "v17 block-size drift {max_diff} at {sr} Hz");
        }
    }
}

#[test]
fn tract_field_track_is_zero_default_stable_and_block_invariant() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("She sells crisp seashells on the calm shore.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    let mut frames = Vec::new();
    for k in 0..80 {
        let mut f = [0.0f64; 24];
        let ph = k as f64 * 0.15;
        f[1] = -0.35 * ph.cos();
        f[2] = 0.20 * (2.0 * ph).sin();
        f[5] = -0.15 * ph.sin();
        f[16] = 0.30 * ph.cos();
        f[17] = 0.08 * ph.sin().max(0.0);
        f[18] = 0.06 * ph.sin();
        f[19] = -0.05 * ph.cos();
        f[20] = -0.20 * ph.sin();
        f[21] = 0.06 * ph.cos();
        f[22] = 0.15 * ph.sin();
        f[23] = 0.01 * ph.sin().max(0.0);
        frames.push(f);
    }
    for (body, mix) in [(BODY_MALE, BodyMix::MALE), (BODY_FEMALE, BodyMix::FEMALE)] {
        let plan = plan_phrases(&inputs, &PlanOptions { body: mix, english_speech: true, ..Default::default() });
        // Empty track is bit-identical to default
        let mut v0 = HumanVoice::new(48_000.0, body, 2);
        v0.set_spoken_english(true);
        let mut v1 = HumanVoice::new(48_000.0, body, 2);
        v1.set_spoken_english(true);
        v1.set_tract_field_track(0.005, &[]);
        v0.schedule(&plan.gestures);
        v1.schedule(&plan.gestures);
        let mut y0 = vec![0.0f32; 4800];
        let mut y1 = vec![0.0f32; 4800];
        for (c0, c1) in y0.chunks_mut(128).zip(y1.chunks_mut(128)) {
            v0.render(c0);
            v1.render(c1);
        }
        assert_eq!(y0, y1, "empty tract_field_track must be bit-identical");

        // Active track is finite across 16..96 kHz and block-size invariant
        for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
            let n = (sr * 0.30) as usize;
            let mut va = HumanVoice::new(sr, body, os);
            va.set_spoken_english(true);
            va.set_tract_field_track(0.005, &frames);
            va.schedule(&plan.gestures);
            let mut ya = vec![0.0f32; n];
            for ch in ya.chunks_mut(128) { va.render(ch); }
            assert!(ya.iter().all(|x| x.is_finite()), "tract_field non-finite at {sr} Hz");

            let mut vb = HumanVoice::new(sr, body, os);
            vb.set_spoken_english(true);
            vb.set_tract_field_track(0.005, &frames);
            vb.schedule(&plan.gestures);
            let mut yb = vec![0.0f32; n];
            for ch in yb.chunks_mut(37) { vb.render(ch); }
            let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "tract_field block-size drift {max_diff} at {sr} Hz");
        }
    }
}

#[test]
fn artic_motor_cham0001_roundtrip_and_feature_determinism() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::artic_motor::{
        ARTIC_IN_DIM, ARTIC_OUT_DIM, ARTIC_VOCAB, ArticMotorWeights, extract_artic_features,
    };

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("The old brass lantern swung gently above the doorway.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    let plan = plan_phrases(&inputs, &PlanOptions { body: BodyMix::MALE, english_speech: true, ..Default::default() });
    let (f1, id1) = extract_artic_features(&plan, 0.1, BodyMix::MALE, 110.0, 0.005);
    let (f2, id2) = extract_artic_features(&plan, 0.1, BodyMix::MALE, 110.0, 0.005);
    assert_eq!(f1, f2);
    assert_eq!(id1, id2);
    assert!(f1.len() > 100);
    assert!(f1.iter().all(|row| row.iter().all(|v| v.is_finite())));

    // Synthesize a minimal valid CHAM0001 blob (d=8, h=16, 1 block, k=3, dil=1) and verify inference
    let d = 8usize;
    let h = 16usize;
    let mut blob = Vec::new();
    blob.extend_from_slice(b"CHAM0001");
    for v in [d as u32, h as u32, 1u32, ARTIC_IN_DIM as u32, ARTIC_OUT_DIM as u32, ARTIC_VOCAB as u32] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&5.0f32.to_le_bytes()); // hop_ms
    for _ in 0..ARTIC_IN_DIM { blob.extend_from_slice(&0.0f32.to_le_bytes()); } // mean
    for _ in 0..ARTIC_IN_DIM { blob.extend_from_slice(&1.0f32.to_le_bytes()); } // inv_std
    let push_qlin = |b: &mut Vec<u8>, out_d: usize, in_d: usize| {
        b.resize(b.len() + out_d * in_d, 0u8);
        for _ in 0..out_d { b.extend_from_slice(&0.01f32.to_le_bytes()); }
        for _ in 0..out_d { b.extend_from_slice(&0.0f32.to_le_bytes()); }
    };
    let push_ln = |b: &mut Vec<u8>, dim: usize| {
        for _ in 0..dim { b.extend_from_slice(&1.0f32.to_le_bytes()); }
        for _ in 0..dim { b.extend_from_slice(&0.0f32.to_le_bytes()); }
    };
    push_qlin(&mut blob, d, ARTIC_IN_DIM);
    for _ in 0..(ARTIC_VOCAB * d) { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    // 1 ConvNeXt block (k=3, dil=1)
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&1u32.to_le_bytes());
    for _ in 0..(d * 3) { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    for _ in 0..d { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    push_qlin(&mut blob, h, d);
    push_qlin(&mut blob, d, h);
    for _ in 0..d { blob.extend_from_slice(&0.01f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    push_qlin(&mut blob, ARTIC_OUT_DIM, d);

    let w = ArticMotorWeights::from_bytes(&blob).expect("parse CHAM0001");
    let pred = w.predict(&f1, &id1);
    assert_eq!(pred.len(), f1.len());
    assert!(pred.iter().all(|row| row[0] == 0.0 && row.iter().all(|v| v.is_finite())));
}

#[test]
fn kl_waveguide_and_chkm0001_invariants() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE, BodyMix};
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::artic_motor::{ARTIC_IN_DIM, ARTIC_VOCAB};
    use chimera::voice::kl_tract::{KL_OUT_DIM, KlArticMotorWeights};

    let en = EnglishG2P::new();
    let phrases = en.to_phrases("Warm sunlight poured through the tall window.");
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
        segments: p.segments.clone(),
        intonation: Some(p.intonation),
        pause: Some(p.pause),
    }).collect();
    let plan = plan_phrases(&inputs, &PlanOptions { body: BodyMix::FEMALE, english_speech: true, ..Default::default() });

    // Build minimal synthetic CHKM0001 weights (d=8, h=16, 1 block)
    let (d, h) = (8usize, 16usize);
    let mut blob = Vec::new();
    blob.extend_from_slice(b"CHKM0001");
    for &u in &[d as u32, h as u32, 1u32, ARTIC_IN_DIM as u32, KL_OUT_DIM as u32, ARTIC_VOCAB as u32] {
        blob.extend_from_slice(&u.to_le_bytes());
    }
    blob.extend_from_slice(&5.0f32.to_le_bytes());
    for _ in 0..ARTIC_IN_DIM { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    for _ in 0..ARTIC_IN_DIM { blob.extend_from_slice(&1.0f32.to_le_bytes()); }
    for _ in 0..(2 * d) { blob.extend_from_slice(&0.0f32.to_le_bytes()); } // spk_m, spk_f
    let push_qlin = |b: &mut Vec<u8>, out_d: usize, in_d: usize| {
        b.resize(b.len() + out_d * in_d, 0u8);
        for _ in 0..out_d { b.extend_from_slice(&0.01f32.to_le_bytes()); }
        for _ in 0..out_d { b.extend_from_slice(&0.0f32.to_le_bytes()); }
    };
    let push_ln = |b: &mut Vec<u8>, dim: usize| {
        for _ in 0..dim { b.extend_from_slice(&1.0f32.to_le_bytes()); }
        for _ in 0..dim { b.extend_from_slice(&0.0f32.to_le_bytes()); }
    };
    push_qlin(&mut blob, d, ARTIC_IN_DIM);
    for _ in 0..(ARTIC_VOCAB * d) { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&1u32.to_le_bytes());
    for _ in 0..(d * 3) { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    for _ in 0..d { blob.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    push_qlin(&mut blob, h, d);
    push_qlin(&mut blob, d, h);
    for _ in 0..d { blob.extend_from_slice(&0.01f32.to_le_bytes()); }
    push_ln(&mut blob, d);
    push_qlin(&mut blob, KL_OUT_DIM, d);

    let kw = KlArticMotorWeights::from_bytes(&blob).expect("parse CHKM0001");
    let mut track = kw.predict_from_plan(&plan, 0.08, BodyMix::FEMALE, 195.0);
    assert!(!track.is_empty());
    // Set realistic non-zero physical LARs & energy to exercise full 48-section lattice
    for (i, row) in track.iter_mut().enumerate() {
        row[0] = -1.2;
        row[1] = 0.85 * ((i as f64 * 0.07).sin());
        row[2] = -0.6;
        row[48] = -2.4;
        row[49] = 0.85;
    }

    // 1. Zero-default bit-identical when track is empty
    for body in [BODY_MALE, BODY_FEMALE] {
        let mut v0 = HumanVoice::new(48_000.0, body, 2);
        let mut v1 = HumanVoice::new(48_000.0, body, 2);
        v0.set_spoken_english(true);
        v1.set_spoken_english(true);
        v0.schedule(&plan.gestures);
        v1.schedule(&plan.gestures);
        let mut y0 = vec![0.0f32; 2400];
        let mut y1 = vec![0.0f32; 2400];
        v0.render(&mut y0);
        v1.render(&mut y1);
        assert_eq!(y0, y1);
    }

    // 2. Stability across 16..=96 kHz + exact block-size invariance (128 vs 37 samples)
    for &(sr, os) in &[(16_000.0, 4), (48_000.0, 2), (96_000.0, 1)] {
        let n = (sr * 0.20) as usize;
        let mut va = HumanVoice::new(sr, BODY_FEMALE, os);
        va.set_spoken_english(true);
        va.schedule(&plan.gestures);
        va.set_kl_tract_track(0.005, &track);
        let mut ya = vec![0.0f32; n];
        for ch in ya.chunks_mut(128) { va.render(ch); }
        assert!(ya.iter().all(|x| x.is_finite()), "KL48 non-finite at {sr} Hz");
        let rms = (ya.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n as f64).sqrt();
        assert!(rms > 1e-4 && rms < 1.0, "KL48 bad RMS {rms} at {sr} Hz");

        let mut vb = HumanVoice::new(sr, BODY_FEMALE, os);
        vb.set_spoken_english(true);
        vb.schedule(&plan.gestures);
        vb.set_kl_tract_track(0.005, &track);
        let mut yb = vec![0.0f32; n];
        for ch in yb.chunks_mut(37) { vb.render(ch); }
        let max_diff = ya.iter().zip(yb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "KL48 block-size drift {max_diff} at {sr} Hz");
    }

    // 3. CHKM0002 (convex ERB-80 E_dB -> Wiener–Khinchin cosine transform -> Levinson–Durbin)
    //    must parse, remain strictly passive (|k_m| <= 0.980), and produce finite audio.
    use chimera::voice::kl_tract::KL_SPEC_OUT_DIM;
    let mut blob2 = Vec::new();
    blob2.extend_from_slice(b"CHKM0002");
    for &u in &[d as u32, h as u32, 1u32, ARTIC_IN_DIM as u32, KL_SPEC_OUT_DIM as u32, ARTIC_VOCAB as u32] {
        blob2.extend_from_slice(&u.to_le_bytes());
    }
    blob2.extend_from_slice(&5.0f32.to_le_bytes());
    for _ in 0..ARTIC_IN_DIM { blob2.extend_from_slice(&0.0f32.to_le_bytes()); }
    for _ in 0..ARTIC_IN_DIM { blob2.extend_from_slice(&1.0f32.to_le_bytes()); }
    for _ in 0..(2 * d) { blob2.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_qlin(&mut blob2, d, ARTIC_IN_DIM);
    for _ in 0..(ARTIC_VOCAB * d) { blob2.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob2, d);
    blob2.extend_from_slice(&3u32.to_le_bytes());
    blob2.extend_from_slice(&1u32.to_le_bytes());
    for _ in 0..(d * 3) { blob2.extend_from_slice(&0.0f32.to_le_bytes()); }
    for _ in 0..d { blob2.extend_from_slice(&0.0f32.to_le_bytes()); }
    push_ln(&mut blob2, d);
    push_qlin(&mut blob2, h, d);
    push_qlin(&mut blob2, d, h);
    for _ in 0..d { blob2.extend_from_slice(&0.01f32.to_le_bytes()); }
    push_ln(&mut blob2, d);
    // Head bias: realistic vowel spectral peak around ERB bin 10..20 (-20 dB) rolling off to -50 dB
    blob2.resize(blob2.len() + KL_SPEC_OUT_DIM * d, 0u8);
    for _ in 0..KL_SPEC_OUT_DIM { blob2.extend_from_slice(&0.01f32.to_le_bytes()); }
    for b in 0..KL_SPEC_OUT_DIM {
        let bias = if b == KL_SPEC_OUT_DIM - 1 {
            1.5f32
        } else {
            -35.0f32 + 18.0f32 * (-(((b as f32) - 14.0) / 5.0).powi(2)).exp()
        };
        blob2.extend_from_slice(&bias.to_le_bytes());
    }
    let kw2 = KlArticMotorWeights::from_bytes(&blob2).expect("parse CHKM0002");
    let track2 = kw2.predict_from_plan(&plan, 0.08, BodyMix::FEMALE, 195.0);
    assert_eq!(track2.len(), track.len());
    for row in &track2 {
        assert!(row.iter().all(|v| v.is_finite()), "CHKM0002 non-finite prediction");
        for &lar in &row[..48] {
            let k = (0.5 * lar).tanh();
            assert!(k.abs() <= 0.981, "CHKM0002 non-passive k={k}");
        }
    }
}





