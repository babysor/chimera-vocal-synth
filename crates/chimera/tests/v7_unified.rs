//! Integration tests for pure-Rust `V7 Unified` (`CHV70001`) + prosody-only `prosody-en-phys.chcf.gz`.

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use chimera::anatomy::human::BodyMix;
use chimera::phonetics::conformer::{ConformerModel, ProsodyConfig};
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::phonetics::semantic::SemanticModel;
use chimera::voice::v7_planner::{V7UnifiedModel, synthesize_v7_plan};

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

fn load_gz(rel: &str) -> Vec<u8> {
    let path = repo_file(rel);
    let f = File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut dec = flate2::read::GzDecoder::new(f);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).expect("gunzip");
    out
}

fn plan_en(g2p: &EnglishG2P, model: &ConformerModel, text: &str, is_female: bool, f0: f64) -> chimera::phonetics::Plan {
    let phrases = g2p.to_phrases(text);
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let mix = if is_female { BodyMix::FEMALE } else { BodyMix::MALE };
    let mut plan = plan_phrases(
        &inputs,
        &PlanOptions {
            f0: Some(f0),
            rate: Some(1.06),
            english_speech: true,
            body: mix,
            t0: 0.0,
            f0_decl: Some(0.20932),
            vowel_dur_scale: Some(0.99),
            breath_dyn: Some(0.05598),
            breath_span: Some(1.09243),
            accent: Some(0.26),
            overlap: Some(0.75),
            phrase_taper: Some(0.025),
            ..PlanOptions::default()
        },
    );
    model.apply_english_prosody(&phrases, &mut plan, is_female, f0, false, &ProsodyConfig::default());
    plan
}

#[test]
fn prosody_en_phys_strips_cavity_and_matches_full_prosody_bit_for_bit() {
    let phys_bytes = load_gz("public/data/prosody-en-phys.chcf.gz");
    let mut phys = ConformerModel::from_bytes(&phys_bytes).expect("parse prosody-en-phys.chcf.gz");
    assert!(phys.cavity().is_none(), "prosody-en-phys must carry zero neural cavity");
    assert!(phys.has_full_prosody(), "prosody-en-phys must keep full prosody");

    let full_bytes = load_gz("public/data/prosody-en.chcf.gz");
    let mut full = ConformerModel::from_bytes_without_cavity(&full_bytes).expect("parse prosody-en.chcf.gz");

    let sem = Arc::new(SemanticModel::from_bytes(&load_gz("public/data/sem-en.chsm.gz")).expect("sem"));
    phys.set_semantic_model(Some(Arc::clone(&sem)));
    full.set_semantic_model(Some(sem));

    let dict = String::from_utf8(load_gz("public/data/cmudict.txt.gz")).expect("cmudict");
    let mut g2p = EnglishG2P::new();
    g2p.load_dict(&dict);
    let p1 = plan_en(&g2p, &phys, "Hello. Can you hear me?", false, 110.0);
    let p2 = plan_en(&g2p, &full, "Hello. Can you hear me?", false, 110.0);
    assert_eq!(p1.end.to_bits(), p2.end.to_bits(), "plan end must be bit-identical");
    assert_eq!(p1.gestures.len(), p2.gestures.len(), "gesture count must match");
    assert_eq!(p1.src_spans, p2.src_spans, "src_spans must match");
}

#[test]
fn chv7_unified_parses_and_synthesizes_male_and_female_cleanly() {
    let raw = load_gz("public/data/v7-unified-en.chv7.gz");
    let model = V7UnifiedModel::from_bytes(&raw).expect("parse CHV70001");
    assert_eq!(model.d_model, 256);
    assert_eq!(model.n_layers, 6);

    let mut pros = ConformerModel::from_bytes(&load_gz("public/data/prosody-en-phys.chcf.gz")).expect("prosody");
    let sem = Arc::new(SemanticModel::from_bytes(&load_gz("public/data/sem-en.chsm.gz")).expect("sem"));
    pros.set_semantic_model(Some(sem));

    let dict = String::from_utf8(load_gz("public/data/cmudict.txt.gz")).expect("cmudict");
    let mut g2p = EnglishG2P::new();
    g2p.load_dict(&dict);

    for (sex_name, is_female, f0) in [("male", false, 110.0), ("female", true, 205.0)] {
        let plan = plan_en(&g2p, &pros, "Hello. Can you hear me?", is_female, f0);
        let t0 = Instant::now();
        let pcm = synthesize_v7_plan(&model, &plan, 0.30, is_female, f0, 1.0, 1234)
            .unwrap_or_else(|e| panic!("{sex_name} v7 synth failed: {e}"));
        let dt = t0.elapsed().as_secs_f64();
        let dur_s = pcm.len() as f64 / 48_000.0;
        let peak = pcm.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let rms = (pcm.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / pcm.len() as f64).sqrt();
        assert!(pcm.iter().all(|x| x.is_finite()), "{sex_name}: non-finite sample");
        assert!(peak > 0.05 && peak <= 0.85, "{sex_name}: unexpected peak {peak}");
        assert!(rms > 0.01, "{sex_name}: too quiet rms={rms}");
        println!("{sex_name}: dur={dur_s:.2}s render={dt:.3}s RTF={:.3}x peak={peak:.3} rms={rms:.4}", dt / dur_s);
    }

    // Optional env-gated held16 pure-Rust WAV dump for full UTMOSv2 + Whisper parity check.
    if let Ok(out_dir) = std::env::var("V7_HELD16_DIR") {
        use std::io::Write;
        let panel_txt = std::fs::read_to_string(repo_file("exp_phys/panel.json")).expect("panel.json");
        let panel: serde_json::Value = serde_json::from_str(&panel_txt).expect("parse panel.json");
        let rows = panel["held16"].as_array().expect("held16");
        std::fs::create_dir_all(&out_dir).expect("mkdir");
        let mut tot_dur = 0.0;
        let mut tot_dt = 0.0;
        for row in rows {
            let id = row["id"].as_str().unwrap();
            let text = row["text"].as_str().unwrap();
            let is_f = row["body"].as_str().unwrap() == "female";
            let f0 = if is_f { 168.0 } else { 84.5 };
            let plan = plan_en(&g2p, &pros, text, is_f, f0);
            let t0 = Instant::now();
            let pcm = synthesize_v7_plan(&model, &plan, 0.30, is_f, f0, 1.0, 1234).expect("synth");
            tot_dt += t0.elapsed().as_secs_f64();
            tot_dur += pcm.len() as f64 / 48_000.0;
            let mut wav = File::create(format!("{out_dir}/{id}.wav")).expect("create wav");
            let data_len = (pcm.len() * 2) as u32;
            wav.write_all(b"RIFF").unwrap();
            wav.write_all(&(36 + data_len).to_le_bytes()).unwrap();
            wav.write_all(b"WAVEfmt ").unwrap();
            wav.write_all(&16u32.to_le_bytes()).unwrap();
            wav.write_all(&1u16.to_le_bytes()).unwrap();
            wav.write_all(&1u16.to_le_bytes()).unwrap();
            wav.write_all(&48000u32.to_le_bytes()).unwrap();
            wav.write_all(&96000u32.to_le_bytes()).unwrap();
            wav.write_all(&2u16.to_le_bytes()).unwrap();
            wav.write_all(&16u16.to_le_bytes()).unwrap();
            wav.write_all(b"data").unwrap();
            wav.write_all(&data_len.to_le_bytes()).unwrap();
            for &s in &pcm {
                let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                wav.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        println!("held16 pure-Rust total: dur={tot_dur:.2}s render={tot_dt:.2}s RTF={:.3}x", tot_dt / tot_dur);
    }
}
