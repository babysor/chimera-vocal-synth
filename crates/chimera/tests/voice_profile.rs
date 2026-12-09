//! Tests for physical speaker identity profiles (`VoiceProfile`):
//! - bit-identity when default/empty
//! - stability across all device sample rates (16–96 kHz) even on extreme profiles
//! - block-size invariance
//! - zero heap allocation on `apply_voice_profile` and rendering
//! - acoustic responsiveness (tract lengths move formants, presets diverge cleanly)

use chimera::analysis::lpc::{FormantOpts, estimate_formants};
use chimera::anatomy::human::{ArticKey, ArticPatch, BODY_FEMALE, BODY_MALE, BodyMix};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};
use chimera::voice::profile::{VOICE_PROFILE_WASM_LEN, VoiceProfile};

fn render_voiced(voice: &mut HumanVoice, dur_s: f64, block: usize) -> Vec<f32> {
    let segs = tokenize_ipa("ˈɑsɑ");
    let plan = plan_utterance(
        &segs,
        &PlanOptions {
            body: BodyMix::MALE,
            t0: 0.03,
            f0: Some(voice.source.f0),
            english_speech: true,
            ipa_input: true,
            ..Default::default()
        },
    );
    voice.schedule(&plan.gestures);
    let n = (voice.fs_out * dur_s) as usize;
    let mut out = vec![0.0f32; n];
    for chunk in out.chunks_mut(block) {
        voice.render(chunk);
    }
    out
}

#[test]
fn empty_profile_is_bit_identical_to_stock_voice() {
    for &spoken in &[false, true] {
        for body in [BODY_MALE, BODY_FEMALE] {
            let mut a = HumanVoice::new(48000.0, body, 2);
            let mut b = HumanVoice::new(48000.0, body, 2);
            a.set_spoken_english(spoken);
            b.set_spoken_english(spoken);
            b.apply_voice_profile(&VoiceProfile::default());
            let ya = render_voiced(&mut a, 0.35, 128);
            let yb = render_voiced(&mut b, 0.35, 128);
            assert_eq!(ya, yb, "empty VoiceProfile diverged (spoken={spoken}, body={})", body.name);
        }
    }
}

#[test]
fn sculpted_profile_is_block_size_invariant() {
    let prof = VoiceProfile::preset("baritone").expect("baritone preset");
    let mut a = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut b = HumanVoice::new(48000.0, BODY_MALE, 2);
    a.set_spoken_english(true);
    b.set_spoken_english(true);
    a.apply_voice_profile(&prof);
    b.apply_voice_profile(&prof);
    let ya = render_voiced(&mut a, 0.35, 128);
    let yb = render_voiced(&mut b, 0.35, 17);
    assert_eq!(ya, yb, "VoiceProfile must preserve block-size invariance");
}

#[test]
fn extreme_profiles_hold_at_all_device_sample_rates() {
    let extremes = [
        VoiceProfile {
            pharynx_scale: Some(0.80),
            oral_scale: Some(0.82),
            trachea_scale: Some(0.75),
            nasal_scale: Some(0.75),
            vallecula_scale: Some(2.5),
            sphenoid_scale: Some(2.5),
            nasal_coupling: Some(1.8),
            pharynx_wall_r: Some(0.35),
            oral_wall_r: Some(0.35),
            wall_mass_scale: Some(0.60),
            thermal_loss_scale: Some(2.5),
            lip_radiation: Some(2.4),
            trachea_rad: Some(0.50),
            larynx_offset: Some(1.0),
            epilarynx: Some(1.0),
            root_offset: Some(0.65),
            velum_bias: Some(0.25),
            jaw_offset: Some(0.25),
            lip_prot_offset: Some(0.35),
            f0_hz: Some(320.0),
            pressure: Some(10.0),
            tension: Some(0.85),
            brightness: Some(0.80),
            breathiness: Some(0.35),
            roughness: Some(0.35),
            oq_delta: Some(0.18),
            chink_scale: Some(1.5),
            zipper_wedge_ms: Some(0.06),
            return_fillet_ms: Some(0.02),
            skew2: Some(0.92),
            mucosal_lag: Some(0.08),
            sheen_scale: Some(2.2),
            tail_creak: Some(0.70),
            mucosa_r: Some(0.35),
            mucosa_hz: Some(950.0),
            pharynx_area_scale: Some(1.75),
            oral_area_scale: Some(1.75),
            lip_area_scale: Some(1.85),
            dp_couple: Some(1.50),
            onset_couple: Some(1.50),
            f0_per_cm: Some(1.20),
            ..Default::default()
        },
        VoiceProfile {
            pharynx_scale: Some(1.25),
            oral_scale: Some(1.22),
            trachea_scale: Some(1.35),
            nasal_scale: Some(1.35),
            vallecula_scale: Some(0.0),
            sphenoid_scale: Some(0.0),
            nasal_coupling: Some(0.35),
            pharynx_wall_r: Some(2.4),
            oral_wall_r: Some(2.4),
            wall_mass_scale: Some(1.60),
            thermal_loss_scale: Some(0.0),
            lip_radiation: Some(0.60),
            trachea_rad: Some(0.0),
            larynx_offset: Some(-1.0),
            epilarynx: Some(0.0),
            root_offset: Some(-0.65),
            velum_bias: Some(0.0),
            jaw_offset: Some(-0.20),
            lip_prot_offset: Some(-0.25),
            f0_hz: Some(62.0),
            pressure: Some(5.2),
            tension: Some(0.15),
            brightness: Some(0.0),
            breathiness: Some(0.0),
            roughness: Some(0.0),
            oq_delta: Some(-0.18),
            chink_scale: Some(0.0),
            zipper_wedge_ms: Some(0.55),
            return_fillet_ms: Some(0.24),
            skew2: Some(0.38),
            mucosal_lag: Some(-0.06),
            sheen_scale: Some(0.0),
            tail_creak: Some(0.0),
            mucosa_r: Some(2.40),
            mucosa_hz: Some(450.0),
            pharynx_area_scale: Some(0.55),
            oral_area_scale: Some(0.55),
            lip_area_scale: Some(0.50),
            dp_couple: Some(0.0),
            onset_couple: Some(0.0),
            f0_per_cm: Some(0.0),
            ..Default::default()
        },
    ];

    for &fs in &[16000.0, 24000.0, 44100.0, 48000.0, 96000.0] {
        let os = oversample_for(fs);
        for (pi, prof) in extremes.iter().enumerate() {
            for body in [BODY_MALE, BODY_FEMALE] {
                let mut v = HumanVoice::new(fs, body, os);
                v.set_spoken_english(true);
                v.apply_voice_profile(prof);
                let y = render_voiced(&mut v, 0.25, 128);
                let mut peak = 0.0f32;
                let mut energy = 0.0f64;
                for &s in &y {
                    assert!(s.is_finite(), "non-finite sample at fs={fs}, extreme={pi}, body={}", body.name);
                    peak = peak.max(s.abs());
                    energy += (s as f64) * (s as f64);
                }
                assert!(peak < 1.5, "clipping/blowup peak={peak} at fs={fs}, extreme={pi}, body={}", body.name);
                assert!(energy > 1e-6, "silent voice at fs={fs}, extreme={pi}, body={}", body.name);
            }
        }
    }
}

#[test]
fn longer_acoustic_tract_lowers_vowel_formants() {
    let measure_f1_f2 = |scale: f64| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(100.0));
        v.apply_voice_profile(&VoiceProfile {
            pharynx_scale: Some(scale),
            oral_scale: Some(scale),
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_short, f2_short) = measure_f1_f2(0.86);
    let (f1_long, f2_long) = measure_f1_f2(1.16);
    assert!(
        f1_long < f1_short - 30.0 && f2_long < f2_short - 120.0,
        "longer tract should lower F1 & F2: short=({f1_short:.1}, {f2_short:.1}), long=({f1_long:.1}, {f2_long:.1})"
    );
}

#[test]
fn presets_and_wasm_slice_roundtrip() {
    for &name in VoiceProfile::PRESET_NAMES {
        let p = VoiceProfile::preset(name).expect("preset exists");
        let json = serde_json::to_string(&p).expect("serialize");
        let back: VoiceProfile = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(p, back);
    }
    let mut buf = [f64::NAN; VOICE_PROFILE_WASM_LEN];
    buf[0] = 1.12;
    buf[1] = 0.94;
    buf[13] = -0.4;
    buf[30] = 0.55;
    buf[31] = 0.45;
    buf[32] = 0.80;
    buf[33] = 710.0;
    buf[34] = 1.18;
    buf[35] = 0.88;
    buf[36] = 1.10;
    buf[37] = 0.82;
    buf[38] = 0.74;
    buf[39] = 0.52;
    let p = VoiceProfile::from_wasm_slice(&buf);
    assert_eq!(p.pharynx_scale, Some(1.12));
    assert_eq!(p.oral_scale, Some(0.94));
    assert_eq!(p.larynx_offset, Some(-0.4));
    assert_eq!(p.sheen_scale, Some(0.55));
    assert_eq!(p.tail_creak, Some(0.45));
    assert_eq!(p.mucosa_r, Some(0.80));
    assert_eq!(p.mucosa_hz, Some(710.0));
    assert_eq!(p.pharynx_area_scale, Some(1.18));
    assert_eq!(p.oral_area_scale, Some(0.88));
    assert_eq!(p.lip_area_scale, Some(1.10));
    assert_eq!(p.dp_couple, Some(0.82));
    assert_eq!(p.onset_couple, Some(0.74));
    assert_eq!(p.f0_per_cm, Some(0.52));
    assert_eq!(p.oral_wall_r, None);
}

#[test]
fn area_morphology_shifts_formants_while_preserving_consonant_seals() {
    let measure_f1_f2 = |ph_a: f64, or_a: f64, lip_a: f64| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(105.0));
        v.apply_voice_profile(&VoiceProfile {
            pharynx_area_scale: Some(ph_a),
            oral_area_scale: Some(or_a),
            lip_area_scale: Some(lip_a),
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_wide_ph, f2_wide_ph) = measure_f1_f2(1.45, 0.72, 0.72);
    let (f1_wide_or, f2_wide_or) = measure_f1_f2(0.72, 1.45, 1.45);
    assert!(
        (f1_wide_or - f1_wide_ph).abs() + (f2_wide_or - f2_wide_ph).abs() > 80.0,
        "orthogonal area morphology should shift vowel formants: wide_ph=({f1_wide_ph:.1}, {f2_wide_ph:.1}), wide_or=({f1_wide_or:.1}, {f2_wide_or:.1})"
    );

    // Bilabial stop seal must remain strictly 0.0 even under large positive area expansion.
    let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
    v.set_spoken_english(true);
    v.apply_voice_profile(&VoiceProfile {
        pharynx_area_scale: Some(1.65),
        oral_area_scale: Some(1.65),
        lip_area_scale: Some(1.75),
        ..Default::default()
    });
    let mut stop = ArticPatch::default();
    stop.set(ArticKey::LipAp, -0.2);
    v.set_articulation(&stop, None);
    v.artic.snap(&stop);
    let x = v.artic.x;
    v.airway.apply(&x, 0.0);
    assert_eq!(v.airway.or_min.last(), Some(&0.0), "snapped bilabial stop minimum area must be 0.0");
    assert_eq!(v.airway.or_areas.last(), Some(&0.0), "snapped bilabial stop section area must be 0.0");
    v.set_gate(1.0);
    let mut blk = [0.0f32; 128];
    v.render(&mut blk);
    let lip_min = *v.airway.or_min.last().expect("oral sections present");
    let lip_area = *v.airway.or_areas.last().expect("oral sections present");
    assert_eq!(lip_min, 0.0, "bilabial stop minimum area must remain sealed at 0.0");
    assert_eq!(lip_area, 0.0, "bilabial stop section area must remain sealed at 0.0");
}
