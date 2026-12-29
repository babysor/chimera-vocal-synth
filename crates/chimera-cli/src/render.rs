//! `chimera render …`: ports of `tools/render-{speech,text,song,beatbox,creature,vowels}.ts`.

use crate::js::{fixed, num, pad_end, pad_start};
use crate::{Ctx, FS, arg, body, body_mix, peak, repo_path, wav_name};
use chimera::analysis::lpc::{FormantOpts, estimate_formants};
use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix, N_ARTIC};
use chimera::analysis::pitch::{YinOpts, yin_pitch};
use chimera::control::beat_player::BeatPlayer;
use chimera::control::score::{Blended, ControlKey, Gesture, GestureScore, N_CONTROL, Targets};
use chimera::creatures::types::ParamRole;
use chimera::creatures::voice::CreatureVoice;
use chimera::creatures::{CREATURES, creature_by_id};
use chimera::math::{js_max, js_min, js_round, log10, pow};
use chimera::phonetics::beatbox::{BEAT_PRESETS, BEAT_SOUNDS, BeatStep, beat_ready, parse_beat};
use chimera::phonetics::conformer::{
    ConformerModel, EmotionProsodyConfig, ExternalProsodyOverride, ProsodyConfig,
    apply_emotion_prosody_with_anatomy, apply_external_override, apply_external_override_with_timing,
    build_cavity_text_spans, encode_english_phrases,
    encode_english_semantic_features, sample_plan_f0_frames,
};
use chimera::phonetics::english::{EnglishG2P, Phrase};
use chimera::phonetics::inventory::{Voicing, phoneme};
use chimera::phonetics::ipa::{skipped_ipa, tokenize_ipa};
use chimera::phonetics::planner::{
    PhraseInput, PlanOptions, expand, plan_phrases, plan_utterance, vowel_table,
};
use chimera::phonetics::sing::{
    LegatoFrom, NoteOnOptions, SongOptions, SungNote, midi_to_hz, plan_note_off, plan_note_on,
    plan_song, plan_song_with_prosody_scales,
};
use chimera::phonetics::songs::{DEMO_SONGS, DemoSong};
use chimera::phonetics::japanese::{self, is_kana};
use chimera::phonetics::mandarin::{self, MandarinLexicon, is_han};
use chimera::phonetics::syllables::{Lang, lyrics_in, lyrics_to_syllables};
use chimera::phonetics::finnish;
use chimera::phonetics::turkish;
use chimera::phonetics::{Plan, Syllable};
use chimera::voice::human_voice::{HumanVoice, SCOPE_POINTS, SourcePatch, SpokenV2Tuning, VoiceTelemetry};
use chimera::voice::profile::{Emotion, VoiceProfile};
use serde::Deserialize;
use std::borrow::Cow;
use std::io::Read;
use std::time::Instant;

/// Render `out.len()` samples in 128-sample blocks, as the tools did.
fn render_blocks(v: &mut HumanVoice, out: &mut [f32]) {
    for block in out.chunks_mut(128) {
        v.render(block);
    }
}

/// The CMU dictionary (`public/data/cmudict.txt.gz`) loaded into a G2P.
pub fn g2p() -> Result<EnglishG2P, String> {
    let path = repo_path("public/data/cmudict.txt.gz");
    let gz = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    flate2::read::GzDecoder::new(&gz[..])
        .read_to_string(&mut text)
        .map_err(|e| format!("{path}: {e}"))?;
    let mut g = EnglishG2P::new();
    g.load_dict(&text);
    let ng_path = repo_path("public/data/g2p-en.chgp.gz");
    if let Ok(bytes) = gunzip_bytes(&ng_path) {
        let _ = g.load_neural_g2p(&bytes);
    }
    Ok(g)
}

/// The Mandarin front end's lexicon (public/data/mandarin.txt.gz, from tools/build-mandarin.ts).
pub fn zh() -> Result<MandarinLexicon, String> {
    let path = repo_path("public/data/mandarin.txt.gz");
    let gz = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut text).map_err(|e| format!("{path}: {e}"))?;
    let mut l = MandarinLexicon::new();
    l.load(&text);
    let seg = repo_path("public/data/nlp-zh.bin.gz");
    if let Ok(bytes) = gunzip_bytes(&seg) {
        l.load_segmenter(&bytes).map_err(|e| format!("{seg}: {e}"))?;
    }
    Ok(l)
}

fn gunzip_bytes(path: &str) -> Result<Vec<u8>, String> {
    let gz = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut out).map_err(|e| format!("{path}: {e}"))?;
    Ok(out)
}

/// Optional offline CHCF0002 neural prosody model (`--conformer` or `--conformer <path>`),
/// with optional `CHSM0001` neural semantic encoder (`--semantic <path>`, or auto-discovered
/// `sem-en.chsm.gz` next to `--conformer`).
/// A daemon reload must obey the same restrictions as initial load, even after unload.
struct ConformerState {
    no_cavity: bool,
    semantic: Option<std::sync::Arc<chimera::phonetics::semantic::SemanticModel>>,
    model: Option<ConformerModel>,
    plans: std::collections::HashMap<String, CachedPlan>,
}

impl ConformerState {
    fn launch(args: &[String]) -> Result<Self, String> {
        let flag_path = |flag: &str, default: &str| {
            args.iter().position(|s| s == flag).map(|pos| {
                args.get(pos + 1).filter(|p| !p.starts_with("--")).cloned()
                    .unwrap_or_else(|| repo_path(default))
            })
        };
        let mut state = Self {
            no_cavity: args.iter().any(|s| s == "--no-cavity"),
            semantic: None,
            model: None,
            plans: Default::default(),
        };
        if let Some(path) = flag_path("--semantic", "public/data/sem-en.chsm.gz") {
            state.semantic = Some(Self::load_semantic(&path)?);
        }
        if let Some(path) = flag_path("--conformer", "public/data/prosody-en.chcf.gz") {
            state.reload(&path)?;
        }
        Ok(state)
    }

    fn load_semantic(path: &str) -> Result<std::sync::Arc<chimera::phonetics::semantic::SemanticModel>, String> {
        chimera::phonetics::semantic::SemanticModel::from_bytes(&gunzip_bytes(path)?)
            .map(std::sync::Arc::new).map_err(|e| format!("{path}: {e}"))
    }

    fn reload(&mut self, path: &str) -> Result<(), String> {
        if path.is_empty() {
            self.model = None;
            self.plans.clear();
            return Ok(());
        }
        self.replace(path, &gunzip_bytes(path)?)
    }

    fn replace(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let mut next = if self.no_cavity {
            ConformerModel::from_bytes_without_cavity(bytes)
        } else {
            ConformerModel::from_bytes(bytes)
        }.map_err(|e| format!("{path}: {e}"))?;
        if self.semantic.is_none() && next.prosody_sem_dim() == 72 {
            let candidate = std::path::Path::new(path).with_file_name("sem-en.chsm.gz");
            if candidate.is_file() {
                self.semantic = Some(Self::load_semantic(&candidate.to_string_lossy())?);
            }
        }
        next.set_semantic_model(self.semantic.clone());
        // The request loop owns both objects exclusively. A failed load keeps both intact.
        self.model = Some(next);
        self.plans.clear();
        Ok(())
    }
}

fn disable_flag(obj: &serde_json::Value) -> Result<bool, String> {
    obj.get("disable_cavity").map_or(Ok(false), |v| {
        v.as_bool().ok_or_else(|| "disable_cavity must be a boolean".to_string())
    })
}

fn validate_pcm(buf: &[f32], disabled: bool) -> Result<(), String> {
    if disabled && let Some(k) = buf.iter().position(|x| !x.is_finite()) {
        return Err(format!("nonfinite synthesis at sample {k}"));
    }
    Ok(())
}

fn validate_jobs(jobs: &[serde_json::Value], restricted: bool, writes_files: bool) -> Result<Vec<bool>, String> {
    let mut stems = std::collections::HashSet::new();
    jobs.iter().map(|job| {
        let stem = job.get("stem").and_then(|v| v.as_str()).unwrap_or("out");
        if writes_files && !stems.insert(std::path::PathBuf::from(format!("out/{stem}.wav"))) {
            return Err(format!("duplicate output stem {stem:?}"));
        }
        // Validate even if the launch/request restriction is already true.
        let local = disable_flag(job).map_err(|e| format!("{stem}: {e}"))?;
        Ok(restricted || local)
    }).collect()
}

/// Optional standalone `CHKM0001` 48-section Kelly–Lochbaum biomimetic motor weights (`--kl-motor <path>`).
fn load_kl_motor_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::kl_tract::KlArticMotorWeights>>, String> {
    let Some(pos) = a.iter().position(|s| s == "--kl-motor") else {
        return Ok(None);
    };
    let Some(path) = a.get(pos + 1).map(|s| s.as_str()).filter(|p| !p.starts_with("--")) else {
        return Err("--kl-motor requires a path".into());
    };
    let bytes = if path.ends_with(".gz") {
        gunzip_bytes(path)?
    } else {
        std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
    };
    chimera::voice::kl_tract::KlArticMotorWeights::from_bytes(&bytes).map(Some)
}

/// Optional standalone `CHAM0001` biomimetic articulatory motor weights (`--artic-motor <path>`).
fn load_artic_motor_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::artic_motor::ArticMotorWeights>>, String> {
    let Some(pos) = a.iter().position(|s| s == "--artic-motor") else {
        return Ok(None);
    };
    let Some(path) = a.get(pos + 1).map(|s| s.as_str()).filter(|p| !p.starts_with("--")) else {
        return Err("--artic-motor requires a path".into());
    };
    let bytes = if path.ends_with(".gz") {
        gunzip_bytes(path)?
    } else {
        std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
    };
    chimera::voice::artic_motor::ArticMotorWeights::from_bytes(&bytes).map(Some)
}

/// Optional standalone cavity weights (`--cavity <path>`, e.g. `CHCR0001` or `CHCV0002..CHCV0008`),
/// overriding any cavity embedded in `--conformer`.
fn load_cavity_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::cavity::CavityWeights>>, String> {
    let Some(pos) = a.iter().position(|s| s == "--cavity") else {
        return Ok(None);
    };
    let Some(path) = a.get(pos + 1).map(|s| s.as_str()).filter(|p| !p.starts_with("--")) else {
        return Err("--cavity requires a path".into());
    };
    let bytes = if path.ends_with(".gz") {
        gunzip_bytes(path)?
    } else {
        std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
    };
    chimera::voice::cavity::CavityWeights::from_bytes(&bytes).map(Some)
}

/// Optional dedicated native Mandarin `CHCV0008` acoustic cavity (`--cavity-zh <path>`, or
/// auto-discovered next to `--conformer` / `public/data/cavity-zh.chcv.gz`).
fn load_zh_cavity_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::cavity::CavityWeights>>, String> {
    if let Some(pos) = a.iter().position(|s| s == "--cavity-zh") {
        let path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/cavity-zh.chcv.gz"),
        };
        let bytes = gunzip_bytes(&path)?;
        return chimera::voice::cavity::CavityWeights::from_bytes(&bytes).map(Some);
    }
    if let Some(pos) = a.iter().position(|s| s == "--conformer") {
        let conf_path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/prosody-en.chcf.gz"),
        };
        if let Some(dir) = std::path::Path::new(&conf_path).parent() {
            let cand = dir.join("cavity-zh.chcv.gz");
            if cand.is_file() {
                if let Ok(bytes) = gunzip_bytes(&cand.to_string_lossy()) {
                    if let Ok(w) = chimera::voice::cavity::CavityWeights::from_bytes(&bytes) {
                        return Ok(Some(w));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Optional dedicated native Japanese `CHCV0008` acoustic cavity (`--cavity-ja <path>`, or
/// auto-discovered next to `--conformer` / `public/data/cavity-ja.chcv.gz`).
fn load_ja_cavity_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::cavity::CavityWeights>>, String> {
    if let Some(pos) = a.iter().position(|s| s == "--cavity-ja") {
        let path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/cavity-ja.chcv.gz"),
        };
        let bytes = gunzip_bytes(&path)?;
        return chimera::voice::cavity::CavityWeights::from_bytes(&bytes).map(Some);
    }
    if let Some(pos) = a.iter().position(|s| s == "--conformer") {
        let conf_path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/prosody-en.chcf.gz"),
        };
        if let Some(dir) = std::path::Path::new(&conf_path).parent() {
            let cand = dir.join("cavity-ja.chcv.gz");
            if cand.is_file() {
                if let Ok(bytes) = gunzip_bytes(&cand.to_string_lossy()) {
                    if let Ok(w) = chimera::voice::cavity::CavityWeights::from_bytes(&bytes) {
                        return Ok(Some(w));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Optional dedicated native Singing `CHCV0008` acoustic cavity (`--cavity-sing [path]`, or
/// auto-discovered `public/data/cavity-sing.chcv.gz`).
fn load_sing_cavity_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::cavity::CavityWeights>>, String> {
    if let Some(pos) = a.iter().position(|s| s == "--cavity-sing") {
        let path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/cavity-sing.chcv.gz"),
        };
        let bytes = gunzip_bytes(&path)?;
        return chimera::voice::cavity::CavityWeights::from_bytes(&bytes).map(Some);
    }
    if let Some(pos) = a.iter().position(|s| s == "--conformer") {
        let conf_path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/prosody-en.chcf.gz"),
        };
        if let Some(dir) = std::path::Path::new(&conf_path).parent() {
            let cand = dir.join("cavity-sing.chcv.gz");
            if cand.is_file() {
                if let Ok(bytes) = gunzip_bytes(&cand.to_string_lossy()) {
                    if let Ok(w) = chimera::voice::cavity::CavityWeights::from_bytes(&bytes) {
                        return Ok(Some(w));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Optional `CHCL0003` CJK LoRA acoustic cavity adapter (`--cjk-lora <path>`, or auto-discovered
/// next to `--conformer` / `public/data/cavity-cjk-lora.chcl.gz`).
fn load_cjk_lora_flag(a: &[String]) -> Result<Option<std::sync::Arc<chimera::voice::cavity::ChclWeights>>, String> {
    if let Some(pos) = a.iter().position(|s| s == "--cjk-lora") {
        let path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/cavity-cjk-lora.chcl.gz"),
        };
        let bytes = gunzip_bytes(&path)?;
        return chimera::voice::cavity::ChclWeights::from_bytes(&bytes)
            .map(|w| Some(std::sync::Arc::new(w)));
    }
    if let Some(pos) = a.iter().position(|s| s == "--conformer") {
        let conf_path = match a.get(pos + 1).map(|s| s.as_str()) {
            Some(p) if !p.starts_with("--") => p.to_string(),
            _ => repo_path("public/data/prosody-en.chcf.gz"),
        };
        let candidate = std::path::Path::new(&conf_path)
            .parent()
            .map(|d| d.join("cavity-cjk-lora.chcl.gz"))
            .unwrap_or_else(|| std::path::PathBuf::from(repo_path("public/data/cavity-cjk-lora.chcl.gz")));
        if candidate.is_file() {
            if let Ok(bytes) = gunzip_bytes(&candidate.to_string_lossy()) {
                if let Ok(w) = chimera::voice::cavity::ChclWeights::from_bytes(&bytes) {
                    return Ok(Some(std::sync::Arc::new(w)));
                }
            }
        }
    }
    Ok(None)
}

#[derive(Default)]
struct CjkProsodyBundle {
    zh_lex: Option<chimera::phonetics::mandarin::MandarinLexicon>,
    zh_prosody: Option<chimera::phonetics::cjk_prosody::ZhProsodyModel>,
    ja_lex: Option<chimera::phonetics::cjk_prosody::JaLexicon>,
    ja_prosody: Option<chimera::phonetics::cjk_prosody::JaProsodyModel>,
    sing_prosody: Option<chimera::phonetics::sing_prosody::SingProsodyModel>,
}

fn load_cjk_prosody_bundle(a: &[String]) -> CjkProsodyBundle {
    let data_dir = a
        .iter()
        .position(|s| s == "--conformer")
        .and_then(|pos| a.get(pos + 1))
        .filter(|p| !p.starts_with("--"))
        .and_then(|p| std::path::Path::new(p).parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from(repo_path("public/data")));

    let mut b = CjkProsodyBundle::default();
    let zh_lex_p = data_dir.join("mandarin.txt.gz");
    let zh_mod_p = data_dir.join("prosody-zh.chcz.gz");
    if zh_lex_p.is_file() && zh_mod_p.is_file() {
        if let (Ok(lb), Ok(mb)) = (
            gunzip_bytes(&zh_lex_p.to_string_lossy()),
            gunzip_bytes(&zh_mod_p.to_string_lossy()),
        ) {
            let mut lex = chimera::phonetics::mandarin::MandarinLexicon::new();
            lex.load(&String::from_utf8_lossy(&lb));
            if let Ok(m) = chimera::phonetics::cjk_prosody::ZhProsodyModel::from_bytes(&mb) {
                b.zh_lex = Some(lex);
                b.zh_prosody = Some(m);
            }
        }
    }
    let ja_mod_p = data_dir.join("prosody-ja.chcj.gz");
    if ja_mod_p.is_file() {
        if let Ok(mb) = gunzip_bytes(&ja_mod_p.to_string_lossy()) {
            if let Ok(m) = chimera::phonetics::cjk_prosody::JaProsodyModel::from_bytes(&mb) {
                b.ja_prosody = Some(m);
            }
        }
    }
    let ja_lex_p = data_dir.join("ja-lexicon.bin.gz");
    if ja_lex_p.is_file() {
        if let Ok(lb) = gunzip_bytes(&ja_lex_p.to_string_lossy()) {
            if let Ok(l) = chimera::phonetics::cjk_prosody::JaLexicon::from_bytes(&lb) {
                b.ja_lex = Some(l);
            }
        }
    }
    let sing_p = data_dir.join("prosody-sing.chsp.gz");
    if sing_p.is_file() {
        if let Ok(sb) = gunzip_bytes(&sing_p.to_string_lossy()) {
            if let Ok(m) = chimera::phonetics::sing_prosody::SingProsodyModel::from_bytes(&sb) {
                b.sing_prosody = Some(m);
            }
        }
    }
    b
}

fn parse_cavity_lang_val(v: Option<&serde_json::Value>) -> u8 {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(0).min(3) as u8,
        Some(serde_json::Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "zh" | "zh-cn" | "mandarin" | "chinese" => 1,
            "ja" | "jp" | "japanese" => 2,
            "sing" | "singing" => 3,
            _ => 0,
        },
        _ => 0,
    }
}

fn apply_conformer_opt(
    conformer: Option<&ConformerModel>,
    phrases: &[Phrase],
    plan: &mut Plan,
    mix: BodyMix,
    f0: f64,
    end_breath: Option<f64>,
    f0_gain: Option<f64>,
    custom_cfg: Option<&ProsodyConfig>,
    tuning: Option<SpokenV2Tuning>,
) {
    if let Some(model) = conformer {
        let is_female = mix.female >= 0.5 || f0 > 145.0;
        let mut cfg = custom_cfg.cloned().unwrap_or_default();
        if let Some(v) = tuning {
            cfg.v6_short_chcf |= v.v6_short_chcf > 0.5;
            cfg.v6_phrase_q |= v.v6_phrase_q > 0.5;
            cfg.v6_event_plan |= v.v6_event_plan > 0.5;
            cfg.v8_cons_timing = v.v8_cons_timing > 0.0;
            cfg.v8_anatomy = v.anatomy_mix(mix.body().open_phase, f0).map(|x| x as f32);
        }
        if let Some(eb) = end_breath {
            cfg.end_br = eb;
        }
        if let Some(fg) = f0_gain {
            cfg.post_ac_gain *= fg;
        }
        model.apply_english_prosody(phrases, plan, is_female, f0, false, &cfg);
    }
}

fn ja_segmenter() -> Option<chimera::phonetics::linear_tagger::LinearModel> {
    let path = repo_path("public/data/nlp-ja.bin.gz");
    let bytes = gunzip_bytes(&path).ok()?;
    chimera::phonetics::linear_tagger::LinearModel::parse(bytes).ok()
}

/// Lyrics → syllables through every built-in front end, Latin script read as `lang` (the Mandarin
/// lexicon only when needed).
pub fn sung_lyrics(text: &str, lang: Lang) -> Result<Vec<Syllable>, String> {
    let g = g2p()?;
    let lex = if text.chars().any(is_han) { zh()? } else { MandarinLexicon::new() };
    Ok(lyrics_in(text, &g, &lex, lang))
}

/// A demo song's notes, each sung on the next of its syllables. Words that read as no syllables
/// (a Mandarin lexicon with no usable entries for 送别's characters) are an error that names the
/// song: dividing by the syllable count panicked (review of #157).
fn demo_song_notes(song: &DemoSong, syl: &[Syllable], shift: f64) -> Result<Vec<SungNote>, String> {
    if syl.is_empty() {
        return Err(format!("demo song {}: its lyrics read as no syllables (is its front end's dictionary loaded?)", song.name));
    }
    Ok(song
        .notes
        .iter()
        .enumerate()
        .map(|(i, n)| SungNote {
            midi: n[0] + shift,
            beats: n[1],
            syl: syl[i % syl.len()].clone(),
        })
        .collect())
}

/// A file name from a song's name: letters of any script, everything else as one "-".
/// (Only a-z counted, so "Ночной ветер" was written to "--male.wav".)
fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut run = false;
    for c in name.to_lowercase().chars() {
        if c.is_alphabetic() {
            out.push(c);
            run = false;
        } else if !run {
            out.push('-');
            run = true;
        }
    }
    out
}

#[cfg(test)]
mod slug_tests {
    #[test]
    fn a_song_named_in_another_script_keeps_its_name() {
        assert_eq!(super::slug("Twinkle, twinkle"), "twinkle-twinkle");
        assert_eq!(super::slug("Ночной ветер"), "ночной-ветер");
    }
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Mark list `ipa@t` as render-speech printed it.
fn mark_line(marks: &[(f64, String)]) -> String {
    marks
        .iter()
        .map(|(t, l)| format!("{l}@{}", fixed(*t, 3)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// IPA utterances through the planner. `render speech <out> ["ˈɑpɑ / ˈɑbɑ"] [body]`
pub fn speech(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/speech");
    let text = arg(a, 1, "ˈɑpɑ");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let f0 = match body_name {
        "female" => 200.0,
        "child" => 250.0,
        _ => 110.0,
    };
    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0));
    let mut marks: Vec<(f64, String)> = Vec::new();
    let mut t0 = 0.05;
    // what the engine will not say as typed, one warning line per kind on stderr (the render is unchanged)
    // (the "/" between utterances is a transcription delimiter, which skipped_ipa does not report)
    for line in skipped_ipa(&text).warnings() {
        eprintln!("warning: {line}");
    }
    for u in text.split('/').map(str::trim).filter(|u| !u.is_empty()) {
        let segs = tokenize_ipa(u);
        let plan = plan_utterance(
            &segs,
            &PlanOptions {
                body: body_name.into(),
                t0,
                f0: Some(f0),
                english_speech: true,
                ipa_input: true,
                ..Default::default()
            },
        );
        voice.schedule(&plan.gestures);
    voice.set_src_spans(&plan.src_spans);
        for s in &plan.segments {
            marks.push((s.t0, s.ipa.clone()));
        }
        t0 = plan.end + 0.35;
    }
    let total = js_round(FS * (t0 + 0.2)) as usize;
    let mut out = vec![0f32; total];
    render_blocks(&mut voice, &mut out);
    let file = wav_name(name);
    ctx.write_wav(&file, &out)?;
    println!(
        "wrote {file}  {} s  peak {}",
        fixed(total as f64 / FS, 2),
        fixed(peak(&out), 3)
    );
    println!("{}", mark_line(&marks));
    Ok(())
}

/// A sentence said by the text path: the samples and the plan.
pub struct Spoken {
    pub out: Vec<f32>,
    pub plan: Plan,
    /// the IPA `render text` prints, phrases joined by " | "
    pub shown: String,
}

/// Calibrated English connected reading rate (UTMOS22 + UTMOST + Clean/Noise WER Pareto optimum).
const READING_RATE: f64 = 1.06;

/// Fields of `CHIMERA_SPEECH_STYLE` that go to the plan; the rest (`VOICE_STYLE`) to the voice.
/// Experiment 200's three levers are the airway, so `noiseScaleK`, `noLatTeeth`, `noLatConstr`
/// and `teethRadExp` are not fields: applying them again would scale the noise a second time.
const PLAN_STYLE: [&str; 18] = ["rate", "accent", "vowelSpace", "overlap", "vot", "vowelBack", "durScale", "articSpeed", "phoneLen", "phoneShift", "phoneOverlap", "vowelFinal", "vowelUnstressed", "vowelCoda", "zOpenDelay", "vOpenDelay", "sSonorantHold", "wAfterSLate"];
const VOICE_STYLE: [&str; 13] = ["f0Scale", "pressure", "tension", "breathiness", "brightness", "roughness", "noiseGlottis", "noiseConstriction", "noiseTeeth", "loss", "epilarynx", "teethScaleK", "glottisScaleK"];
const V6_SWITCHES: [&str; 7] = [
    "glottisV6", "v6DualArea", "v6JetContinuous", "v6RadAlign",
    "v6ShortChcf", "v6PhraseQ", "v6EventPlan",
];
const V7_SWITCHES: [&str; 7] = [
    "v7StopRelease", "v7SibilantJet", "v7RespCouple", "v7BroadbandRad",
    "v7FracVisc", "v7OuPerturb", "v7ProsodyUnlock",
];
const V8_SWITCHES: [&str; 3] = ["v8ConsMove", "v8FoldContact", "v8ConsTiming"];
const V6_STYLE: [&str; 4] = ["v6Perturb", "v6SliceAsym", "v6OqCap", "v6AspDiss"];
const AIRWAY_NOW: [&str; 4] = ["noiseScaleK", "noLatTeeth", "noLatConstr", "teethRadExp"];

fn physics_only(t: SpokenV2Tuning) -> bool {
    t.physics_only()
}

fn style_env() -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let Ok(style) = std::env::var("CHIMERA_SPEECH_STYLE") else { return Ok(Default::default()) };
    let style: serde_json::Value = serde_json::from_str(&style).map_err(|e| format!("CHIMERA_SPEECH_STYLE: {e}"))?;
    let Some(over) = style.as_object() else { return Err("CHIMERA_SPEECH_STYLE: not a JSON object".into()) };
    if let Some(k) = over.keys().find(|k| AIRWAY_NOW.contains(&k.as_str())) {
        return Err(format!("CHIMERA_SPEECH_STYLE: {k} is the airway now"));
    }
    if let Some(k) = over.keys().find(|k| {
        !PLAN_STYLE.contains(&k.as_str()) && !VOICE_STYLE.contains(&k.as_str())
            && !V8_SWITCHES.contains(&k.as_str()) && !V7_SWITCHES.contains(&k.as_str()) && !V6_SWITCHES.contains(&k.as_str()) && !V6_STYLE.contains(&k.as_str())
    }) {
        return Err(format!("CHIMERA_SPEECH_STYLE: unknown field {k}"));
    }
    for shift in over.get("phoneShift").and_then(|m| m.as_object()).into_iter().flat_map(|m| m.values()) {
        if let Some(k) = shift.as_object().into_iter().flat_map(|s| s.keys()).find(|k| ArticKey::from_name(k).is_none()) {
            return Err(format!("CHIMERA_SPEECH_STYLE: phoneShift: no articulator {k}"));
        }
    }
    Ok(over.clone())
}

fn speech_style(o: PlanOptions) -> Result<PlanOptions, String> {
    let over = style_env()?;
    if over.is_empty() {
        return Ok(o);
    }
    let mut v = serde_json::to_value(&o).map_err(|e| e.to_string())?;
    let base = v.as_object_mut().ok_or("PlanOptions is not an object")?;
    base.extend(over.into_iter().filter(|(k, _)| PLAN_STYLE.contains(&k.as_str())));
    serde_json::from_value(v).map_err(|e| format!("CHIMERA_SPEECH_STYLE: {e}"))
}

fn configure_spoken_voice(voice: &mut HumanVoice, spoken: bool, tuning: Option<SpokenV2Tuning>) {
    if let Some(v) = tuning.filter(|v| spoken && v.v8_fold_contact > 0.0) {
        voice.set_spoken_fold_contact(v.v8_fold_contact);
    } else {
        voice.set_spoken_english(spoken);
    }
}

/// The voice half of the style: source patch, turbulence gains, and English speech's resting
/// epilarynx (0.8, experiment 127: PER 0.1739 → 0.1529).
fn voice_style(
    voice: &mut HumanVoice,
    f0: f64,
    english_speech: bool,
    over: &serde_json::Map<String, serde_json::Value>,
) {
    let num = |k: &str| over.get(k).and_then(|x| x.as_f64());
    voice.set_source(&SourcePatch {
        f0: Some(f0),
        pressure: num("pressure"),
        tension: num("tension"),
        // English reading at 175/88 Hz. The source default is 0.15; `set_spoken_english` already
        // set 0.08 (experiment 220). A style replaces that. Singing never comes through here.
        breathiness: num("breathiness").or(english_speech.then_some(0.08)),
        brightness: num("brightness"),
        roughness: num("roughness"),
        ..Default::default()
    });
    voice.airway.noise_gain.glottis *= num("noiseGlottis").unwrap_or(1.0);
    voice.airway.noise_gain.constriction *= num("noiseConstriction").unwrap_or(1.0);
    voice.airway.noise_gain.teeth *= num("noiseTeeth").unwrap_or(1.0);
    let k = voice.airway.body.scale;
    if let Some(p) = num("teethScaleK") {
        voice.airway.noise_gain.teeth *= 1.0 / pow(k, p);
    }
    if let Some(p) = num("glottisScaleK") {
        voice.airway.noise_gain.glottis *= 1.0 / pow(k, p);
    }
    voice.airway.net.viscous_scale *= num("loss").unwrap_or(1.0);
    if let Some(e) = num("epilarynx") {
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, e);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
    }
}

// Complete job presets replace the launch tuning as in V6. A V7/V8-only
// ablation overlays it so a single switch does not remove the V6 baseline.
fn v2_style(
    over: &serde_json::Map<String, serde_json::Value>,
    job_v2: Option<&serde_json::Value>,
) -> Result<Option<SpokenV2Tuning>, String> {
    let (fields, source) = if let Some(v) = job_v2.filter(|v| !v.is_null()) {
        let Some(patch) = v.as_object().filter(|o| {
            !o.is_empty() && o.keys().all(|k| V7_SWITCHES.contains(&k.as_str()) || V8_SWITCHES.contains(&k.as_str()))
        }) else {
            return SpokenV2Tuning::deserialize(v).map(Some).map_err(|e| format!("v2: {e}"));
        };
        let mut fields = over.clone();
        fields.extend(patch.clone());
        (fields, "v2")
    } else {
        if !V6_SWITCHES.iter().chain(&V7_SWITCHES).chain(&V8_SWITCHES).any(|&key| over.contains_key(key)) {
            return Ok(None);
        }
        (over.clone(), "CHIMERA_SPEECH_STYLE")
    };
    let t: SpokenV2Tuning = serde_json::from_value(serde_json::Value::Object(fields))
        .map_err(|e| format!("{source}: {e}"))?;
    Ok(physics_only(t).then_some(t))
}

/// The f0 `render text` speaks at in each body.
///
/// Speaking register, separate from [`chimera::engine::default_f0`] (male 110 Hz, female 205 Hz),
/// which singing and the instrument still use. Experiment 220 moved speaking to 175/88 Hz; paired
/// with the 17 cm subglottal tract and sealed closed phase (experiment 223), 168/84.5 Hz lowers
/// training WER to 2.65 % and lifts UTMOS across both train and held-out.
pub fn text_f0(body_name: &str) -> f64 {
    match body_name {
        "female" => 168.0,
        "child" => 250.0,
        _ => 84.5,
    }
}

/// Load a [`VoiceProfile`] from `"preset:<name>"` or a JSON file path.
pub fn load_profile(spec: &str) -> Result<VoiceProfile, String> {
    if let Some(name) = spec.strip_prefix("preset:") {
        return VoiceProfile::preset(name).ok_or_else(|| {
            format!(
                "unknown voice preset {name:?}; available: {}",
                VoiceProfile::PRESET_NAMES.join(", ")
            )
        });
    }
    let raw = std::fs::read_to_string(spec).map_err(|e| format!("{spec}: {e}"))?;
    serde_json::from_str::<VoiceProfile>(&raw).map_err(|e| format!("{spec}: {e}"))
}

/// Optional Copy-Synthesis alignment overrides for paired spectral / TTS-loss evaluation.
#[derive(Clone, Debug, Default)]
pub struct AlignOverride {
    pub t0: Option<f64>,
    pub tail: Option<f64>,
    pub f0_hz: Option<f64>,
    pub rate: Option<f64>,
    pub accent: Option<f64>,
    /// Optional target F0 contour as `(time_s, hz)` pairs replacing the planner's F0 gestures.
    pub f0_track: Option<Vec<(f64, f64)>>,
    /// Optional per-segment durations (s) replacing Klatt durations when length matches.
    pub seg_durs: Option<Vec<f64>>,
    /// Optional external neural prosody override (e.g. G384 GPU server) replacing Conformer.
    pub external_override: Option<ExternalProsodyOverride>,
    /// Optional spoken-voice acoustic profile override (separates `set_spoken_english` acoustics from English planner rules).
    pub spoken_voice: Option<bool>,
    /// Optional pure-physical spoken emotion overlay (`neutral | happy | angry | sad | surprise`).
    pub emotion: Option<Emotion>,
    /// Optional continuous emotion intensity (`0.0..=1.5`, default `1.0`).
    pub emotion_intensity: Option<f64>,
}

/// Apply explicit alignment before the emotion transform. Select the speaking
/// register from the resolved body, then let the caller apply f0Scale exactly once.
fn resolve_speaker(
    mut profile: Option<VoiceProfile>,
    body: BodyMix,
    align_f0: Option<f64>,
    emotion: Option<Emotion>,
    intensity: f64,
    tuning: Option<SpokenV2Tuning>,
) -> (Option<VoiceProfile>, BodyMix, f64) {
    let mix = profile.as_ref().and_then(|p| p.base).unwrap_or(body);
    let active = emotion.is_some_and(|e| e != Emotion::Neutral) && intensity.is_finite() && intensity > 1e-4;
    if active {
        let mut p = profile.unwrap_or_default();
        if align_f0.is_some() { p.f0_hz = align_f0; }
        let female = mix.female >= 0.5 || p.f0_hz.is_some_and(|f| f > 145.0);
        let pitch = p.f0_hz.unwrap_or_else(|| text_f0_mix(mix));
        let anatomy = tuning.and_then(|v| v.anatomy_mix(mix.body().open_phase, pitch));
        profile = Some(p.apply_emotion_with_anatomy(emotion.unwrap(), anatomy.unwrap_or(female as u8 as f64), intensity));
    }
    let mix = profile.as_ref().and_then(|p| p.base).unwrap_or(mix);
    let hz = profile.as_ref().and_then(|p| p.clamped().f0_hz);
    let explicit = if active { hz.or(align_f0) } else { align_f0.or(hz) };
    (profile, mix, explicit.unwrap_or_else(|| text_f0_mix(mix)))
}

fn scaled_f0(hz: f64, scale: f64) -> Result<f64, String> {
    let effective = hz * scale;
    if effective.is_finite() && effective > 0.0 {
        Ok(effective)
    } else {
        Err("effective f0_hz must be positive and finite".into())
    }
}

fn parse_emotion_opt(val: Option<&serde_json::Value>, ctx_name: &str) -> Result<Option<Emotion>, String> {
    match val.and_then(|v| v.as_str()) {
        None => Ok(None),
        Some(s) => Emotion::parse(s).map(Some).ok_or_else(|| {
            format!("{ctx_name}: unknown emotion {s:?}; available: {}", Emotion::NAMES.join(", "))
        }),
    }
}

/// Replace all `ControlKey::F0` targets in `gestures` with a smooth piecewise track from `(t, hz)`.
fn apply_f0_track(gestures: &mut Vec<Gesture>, track: &[(f64, f64)]) {
    if track.is_empty() {
        return;
    }
    let f0_idx = ControlKey::F0.index();
    gestures.retain_mut(|g| {
        g.targets.0[f0_idx] = f64::NAN;
        g.targets.0.iter().any(|x| !x.is_nan())
    });
    for i in 0..track.len() {
        let (t0, hz) = track[i];
        if !t0.is_finite() || !hz.is_finite() || hz <= 0.0 {
            continue;
        }
        let hz = chimera::math::clamp(hz, 50.0, 450.0);
        let t1 = if i + 1 < track.len() {
            js_max(t0 + 0.005, track[i + 1].0)
        } else {
            t0 + 0.03
        };
        let ramp = js_min(0.018, js_max(0.006, 0.5 * (t1 - t0)));
        let mut targets = Targets::default();
        targets.set(ControlKey::F0, hz);
        gestures.push(Gesture {
            t0,
            t1,
            ramp_in: ramp,
            ramp_out: ramp,
            strength: 2.0,
            speed: None,
            release_hold: None,
            tag: None,
            targets,
            label: None,
        });
    }
    gestures.sort_by(|a, b| a.t0.total_cmp(&b.t0));
}

/// Speaking F0 default for any continuous [`BodyMix`].
fn text_f0_mix(mix: BodyMix) -> f64 {
    if let Some(b) = mix.preset() {
        return text_f0(b.as_str());
    }
    chimera::math::exp(mix.blend(|b| chimera::math::ln(text_f0(b.as_str()))))
}

/// Say `text` the way `render text` does: CMUdict G2P, the phrase planner from t0 = 50 ms, the
/// body's speaking f0, 300 ms of tail.
#[allow(dead_code)]
pub fn say(g: &EnglishG2P, text: &str, body_name: &str) -> Result<Spoken, String> {
    say_phrases(&g.to_phrases(text), body_name, true)
}

/// Say `text` with an optional physical [`VoiceProfile`] and Copy-Synthesis alignment overrides.
pub fn say_with_profile(
    g: &EnglishG2P,
    text: &str,
    body_mix: BodyMix,
    profile: Option<&VoiceProfile>,
    align: Option<&AlignOverride>,
) -> Result<Spoken, String> {
    say_phrases_with_profile(&g.to_phrases(text), body_mix, true, profile, align)
}

/// Say phrases from any G2P the way `render text` does (see [`say`]).
fn say_phrases(phrases: &[Phrase], body_name: &str, english_speech: bool) -> Result<Spoken, String> {
    let mix = body_mix(body_name)?;
    say_phrases_with_profile(phrases, mix, english_speech, None, None)
}

fn say_phrases_with_profile(
    phrases: &[Phrase],
    body_mix_in: BodyMix,
    english_speech: bool,
    profile: Option<&VoiceProfile>,
    align: Option<&AlignOverride>,
) -> Result<Spoken, String> {
    say_phrases_with_profile_and_conformer(phrases, body_mix_in, english_speech, profile, align, None, None, false)
}

fn say_phrases_with_profile_and_conformer(
    phrases: &[Phrase],
    body_mix_in: BodyMix,
    english_speech: bool,
    profile_in: Option<&VoiceProfile>,
    align: Option<&AlignOverride>,
    conformer: Option<&ConformerModel>,
    job: Option<&serde_json::Value>,
    disable_cavity: bool,
) -> Result<Spoken, String> {
    let emo_int = align.and_then(|a| a.emotion_intensity).unwrap_or(1.0);
    let style = style_env()?;
    let tuning = v2_style(&style, job.and_then(|j| j.get("v2")))?;
    let (resolved_prof, mix, base_f0) = resolve_speaker(profile_in.cloned(), body_mix_in,
        align.and_then(|a| a.f0_hz), align.and_then(|a| a.emotion), emo_int, tuning);
    let profile = resolved_prof.as_ref();
    let b = mix.body();
    let shown: Vec<String> = phrases
        .iter()
        .map(|p| {
            let s: String = p
                .segments
                .iter()
                .map(|s| format!("{}{}", if s.stress == Some(1) { "ˈ" } else { "" }, s.ipa))
                .collect();
            s + if p.intonation.is_question() {
                "?"
            } else {
                ""
            }
        })
        .collect();
    let spoken_voice = align.and_then(|a| a.spoken_voice).unwrap_or(english_speech);
    let mut voice = HumanVoice::new(FS, b, 2);
    if disable_cavity { voice.set_cavity_enabled(false); }
    // The profile (or the constructor, for Turkish and Finnish). A style still overrides
    // breathiness, epilarynx and the noise multipliers afterwards. Singing does not come through here.
    configure_spoken_voice(&mut voice, spoken_voice, tuning);
    let f0 = scaled_f0(base_f0, style.get("f0Scale").and_then(|v| v.as_f64()).unwrap_or(1.0))?;
    voice_style(&mut voice, f0, spoken_voice, &style);
    let use_cavity = english_speech && spoken_voice && !disable_cavity && !tuning.is_some_and(physics_only);
    if use_cavity {
        voice.set_cavity_weights(conformer.and_then(|c| c.cavity()));
    }
    if let Some(prof) = profile {
        voice.apply_voice_profile_at_f0(prof, Some(f0));
    }
    if let Some(v2) = tuning {
        voice.set_v2_tuning(v2);
    }
    let mut inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput {
            segments: p.segments.clone(),
            intonation: Some(p.intonation),
            pause: Some(p.pause),
        })
        .collect();
    if let Some(durs) = align.and_then(|a| a.seg_durs.as_ref()) {
        let total_segs: usize = inputs.iter().map(|p| p.segments.len()).sum();
        if durs.len() == total_segs {
            let mut k = 0usize;
            for ph in &mut inputs {
                for seg in &mut ph.segments {
                    let d = durs[k];
                    if d.is_finite() && d > 0.005 {
                        seg.dur = Some(d);
                    }
                    k += 1;
                }
            }
        }
    }
    let clamped_prof = profile.map(|p| p.clamped());
    let rate_opt = align
        .and_then(|a| a.rate)
        .or_else(|| clamped_prof.as_ref().and_then(|p| p.rate).map(|r| READING_RATE * r))
        .or_else(|| english_speech.then_some(READING_RATE));
    let accent_opt = align
        .and_then(|a| a.accent)
        .or_else(|| clamped_prof.as_ref().and_then(|p| p.accent))
        .or_else(|| english_speech.then_some(0.26));
    let t0 = align.and_then(|a| a.t0).unwrap_or(0.05);
    let pc = prosody_config(None, job, conformer.is_some_and(ConformerModel::has_full_prosody), tuning)?;
    let event_plan = english_speech && (tuning.is_some_and(|v| v.v6_event_plan > 0.5)
        || pc.as_ref().is_some_and(|p| p.v6_event_plan));
    let mut plan = plan_phrases(
        &inputs,
        &speech_style(PlanOptions {
            body: mix,
            t0,
            f0: Some(f0),
            rate: rate_opt,
            accent: accent_opt,
            english_speech,
            vowel_affine: clamped_prof.as_ref().and_then(|p| p.vowel_affine()),
            phone_shift: clamped_prof.as_ref().and_then(|p| p.phone_shift.clone()),
            f0_decl: clamped_prof.as_ref().and_then(|p| p.f0_decl).or_else(|| english_speech.then_some(0.20932)),
            vowel_dur_scale: clamped_prof.as_ref().and_then(|p| p.vowel_dur_scale).or_else(|| english_speech.then_some(0.99)),
            stressed_dur_scale: clamped_prof.as_ref().and_then(|p| p.stressed_dur_scale),
            artic_speed: clamped_prof.as_ref().and_then(|p| p.artic_speed),
            overlap: clamped_prof.as_ref().and_then(|p| p.overlap).or_else(|| english_speech.then_some(0.75)),
            velum_coart: clamped_prof.as_ref().and_then(|p| p.velum_coart),
            vowel_space: clamped_prof.as_ref().and_then(|p| p.vowel_space),
            breath_dyn: clamped_prof.as_ref().and_then(|p| p.breath_dyn).or_else(|| english_speech.then_some(0.05598)),
            breath_span: clamped_prof.as_ref().and_then(|p| p.breath_span).or_else(|| english_speech.then_some(1.09243)),
            v7_stop_release: tuning.is_some_and(|v| v.v7_stop_release > 0.0),
            v8_cons_timing: tuning.is_some_and(|v| v.v8_cons_timing > 0.0),
            v13_lindblom: tuning.map_or(0.0, |v| v.v13_lindblom),
            v15_dark_l: tuning.map_or(0.0, |v| v.v15_dark_l),
            vot_fix: event_plan,
            final_burst_fix: event_plan,
            v6_event_plan: event_plan,
            ..Default::default()
        })?,
    );
    if let Some(ov) = align.and_then(|a| a.external_override.as_ref()) {
        apply_external_override_with_timing(&mut plan, ov,
            english_speech && tuning.is_some_and(|v| v.v8_cons_timing > 0.0), event_plan);
    } else if english_speech {
        apply_conformer_opt(
            conformer,
            phrases,
            &mut plan,
            mix,
            f0,
            clamped_prof.as_ref().and_then(|p| p.end_breath),
            clamped_prof.as_ref().and_then(|p| p.f0_gain),
            pc.as_ref(),
            tuning,
        );
    }
    if let Some(emo) = align.and_then(|a| a.emotion) {
        if let Some(ep) = EmotionProsodyConfig::for_emotion_with_intensity(emo, emo_int) {
            apply_emotion_prosody_with_anatomy(&mut plan, phrases, f0, &ep,
                tuning.and_then(|v| v.anatomy_mix(b.open_phase, f0)));
        }
    }
    if let Some(track) = align.and_then(|a| a.f0_track.as_ref()) {
        apply_f0_track(&mut plan.gestures, track);
    }
    if use_cavity {
        if plan.cavity_spans.is_empty() {
            plan.cavity_spans = build_cavity_text_spans(phrases, &plan);
        }
        voice.set_cavity_spans(&plan.cavity_spans);
        let emo = align.and_then(|a| a.emotion).unwrap_or(Emotion::Neutral);
        voice.set_cavity_emotion(emo);
        if emo != Emotion::Neutral {
            voice.set_cavity_emotion_intensity(emo_int as f32);
        }
    }
    voice.schedule(&plan.gestures);
    voice.set_src_spans(&plan.src_spans);
    let tail = align.and_then(|a| a.tail).unwrap_or(0.3);
    let cav_lat_s = voice.cavity_latency_samples() as f64 / FS;
    let total = js_round(FS * (plan.end + tail + cav_lat_s)) as usize;
    let mut out = vec![0f32; total];
    render_blocks(&mut voice, &mut out);
    if use_cavity {
        if let Some(nc) = voice.process_noncausal_phrase(&out, 0.0, 1234) {
            out = nc;
        }
    }
    Ok(Spoken { out, plan, shown: shown.join(" | ") })
}

/// A list of sentences in one process.
/// `render texts <jobs.json> <outdir> [--phones] [--jobs n] [--profile file.json|preset:name]`.
/// Jobs accept `{"stem","text","body"?,"profile"?,"v2"?,"disable_cavity"?,"f0_hz"?,"rate"?,"accent"?,"t0"?,"tail"?,"f0_track"?,"seg_durs"?}`.
pub fn texts(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let jobs_path = arg(a, 0, "");
    let out_dir = arg(a, 1, "out/texts");
    if jobs_path.is_empty() {
        return Err("usage: render texts <jobs.json> <outdir> [--phones] [--jobs n] [--profile file.json|preset:name]".into());
    }
    let phones = a.iter().any(|s| s == "--phones");
    let jobs_n = a.windows(2).find(|w| w[0] == "--jobs").and_then(|w| w[1].parse::<usize>().ok());
    let default_profile = match a.windows(2).find(|w| w[0] == "--profile").map(|w| w[1].as_str()) {
        Some(spec) => Some(load_profile(spec)?),
        None => None,
    };
    let renderer = ConformerState::launch(a)?;
    let conformer = std::sync::Arc::new(renderer.model);
    let raw = std::fs::read_to_string(jobs_path).map_err(|e| format!("{jobs_path}: {e}"))?;
    let jobs: Vec<serde_json::Value> = serde_json::from_str(&raw).map_err(|e| format!("{jobs_path}: {e}"))?;
    let disabled = validate_jobs(&jobs, renderer.no_cavity, true)?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{out_dir}: {e}"))?;
    let g = std::sync::Arc::new(g2p()?);
    let n = jobs.len();
    let threads = jobs_n.unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |p| p.get())).clamp(1, n.max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let errors = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        return;
                    }
                    let job = &jobs[i];
                    let Some(text) = job.get("text").and_then(|v| v.as_str()) else { continue };
                    let stem = job.get("stem").and_then(|v| v.as_str()).unwrap_or("out");
                    let mix = match job.get("body") {
                        Some(v) => match serde_json::from_value::<BodyMix>(v.clone()) {
                            Ok(m) => m,
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{stem}: body: {e}"));
                                continue;
                            }
                        },
                        None => BodyMix::MALE,
                    };
                    let job_profile: Option<VoiceProfile> = match job.get("profile") {
                        Some(serde_json::Value::String(spec)) => match load_profile(spec) {
                            Ok(p) => Some(p),
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{stem}: {e}"));
                                continue;
                            }
                        },
                        Some(v @ serde_json::Value::Object(_)) => match serde_json::from_value::<VoiceProfile>(v.clone()) {
                            Ok(p) => Some(p),
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{stem}: profile: {e}"));
                                continue;
                            }
                        },
                        _ => default_profile.clone(),
                    };
                    let f0_track = job.get("f0_track").and_then(|v| v.as_array()).map(|arr| {
                        arr.iter()
                            .filter_map(|pt| {
                                let a = pt.as_array()?;
                                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                            })
                            .collect::<Vec<_>>()
                    });
                    let seg_durs = job.get("seg_durs").and_then(|v| v.as_array()).map(|arr| {
                        arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
                    });
                    let ext_override: Option<ExternalProsodyOverride> = match job.get("override") {
                        Some(v @ serde_json::Value::Object(_)) => match serde_json::from_value::<ExternalProsodyOverride>(v.clone()) {
                            Ok(ov) => Some(ov),
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{stem}: override: {e}"));
                                continue;
                            }
                        },
                        _ => None,
                    };
                    let custom_phrases: Option<Vec<Phrase>> = match job.get("phrases") {
                        Some(v @ serde_json::Value::Array(_)) => match serde_json::from_value::<Vec<Phrase>>(v.clone()) {
                            Ok(ps) => Some(ps),
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{stem}: phrases: {e}"));
                                continue;
                            }
                        },
                        _ => None,
                    };
                    let job_english_speech = job.get("english_speech").and_then(|v| v.as_bool()).unwrap_or(true);
                    let job_spoken_voice = job.get("spoken_voice").and_then(|v| v.as_bool());
                    let job_emotion = match parse_emotion_opt(job.get("emotion"), stem) {
                        Ok(e) => e,
                        Err(e) => {
                            errors.lock().unwrap().push(e);
                            continue;
                        }
                    };
                    let align = AlignOverride {
                        t0: job.get("t0").and_then(|v| v.as_f64()),
                        tail: job.get("tail").and_then(|v| v.as_f64()),
                        f0_hz: job.get("f0_hz").and_then(|v| v.as_f64()),
                        rate: job.get("rate").and_then(|v| v.as_f64()),
                        accent: job.get("accent").and_then(|v| v.as_f64()),
                        f0_track,
                        seg_durs,
                        external_override: ext_override,
                        spoken_voice: job_spoken_voice,
                        emotion: job_emotion,
                        emotion_intensity: job.get("emotion_intensity").and_then(|v| v.as_f64()),
                    };
                    let has_align = align.t0.is_some()
                        || align.tail.is_some()
                        || align.f0_hz.is_some()
                        || align.rate.is_some()
                        || align.accent.is_some()
                        || align.f0_track.is_some()
                        || align.seg_durs.is_some()
                        || align.external_override.is_some()
                        || align.spoken_voice.is_some()
                        || align.emotion.is_some()
                        || align.emotion_intensity.is_some();
                    let parsed_phrases;
                    let ph_slice = match custom_phrases.as_ref() {
                        Some(ps) => ps.as_slice(),
                        None => {
                            let raw_p = g.to_phrases(text);
                            parsed_phrases = if conformer.is_some() && job_english_speech {
                                chimera::phonetics::conformer::refine_english_phrases_for_neural(&raw_p)
                            } else {
                                raw_p
                            };
                            parsed_phrases.as_slice()
                        }
                    };
                    let res = say_phrases_with_profile_and_conformer(
                        ph_slice,
                        mix,
                        job_english_speech,
                        job_profile.as_ref(),
                        has_align.then_some(&align),
                        conformer.as_ref().as_ref(),
                        Some(job),
                        disabled[i],
                    );
                    match res {
                        Ok(s) => {
                            let file = format!("{out_dir}/{stem}.wav");
                            if let Err(e) = ctx.write_wav(&file, &s.out) {
                                errors.lock().unwrap().push(e);
                                continue;
                            }
                            if phones {
                                let phones: Vec<_> = s.plan.segments.iter().map(|p| serde_json::json!([p.ipa, p.stress, p.t0, p.t1])).collect();
                                let path = format!("{out_dir}/{stem}.json");
                                if let Err(e) = std::fs::write(&path, serde_json::to_string(&phones).unwrap()) {
                                    errors.lock().unwrap().push(format!("{path}: {e}"));
                                }
                            }
                        }
                        Err(e) => errors.lock().unwrap().push(format!("{stem}: {e}")),
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    if let Some(e) = errors.first() {
        return Err(format!("{e} ({} failed)", errors.len()));
    }
    Ok(())
}

struct CachedPlan {
    mix: BodyMix,
    f0: f64,
    f0_scale: f64,
    tail: f64,
    phrases: Vec<Phrase>,
    inputs: Vec<PhraseInput>,
    align: AlignOverride,
    english_speech: bool,
    plan: Plan,
    default_profile_patch: Option<VoiceProfile>,
    prosody_cfg: Option<serde_json::Value>,
}

fn optional_field<T: serde::de::DeserializeOwned>(obj: &serde_json::Value, key: &str) -> Result<Option<T>, String> {
    obj.get(key).filter(|v| !v.is_null()).map(|v| {
        T::deserialize(v).map_err(|e| format!("{key}: {e}"))
    }).transpose()
}

fn profile_field(obj: &serde_json::Value) -> Result<Option<VoiceProfile>, String> {
    match obj.get("profile") {
        Some(serde_json::Value::String(spec)) => load_profile(spec).map(Some),
        _ => optional_field(obj, "profile"),
    }
}

/// Merge the original JSON fields before applying defaults. In particular a literal
/// zero is distinct from an omitted head on CHCF full-prosody models.
fn prosody_config(
    cached: Option<&serde_json::Value>,
    job: Option<&serde_json::Value>,
    full: bool,
    tuning: Option<SpokenV2Tuning>,
) -> Result<Option<ProsodyConfig>, String> {
    let unlock = tuning.is_some_and(|v| v.v7_prosody_unlock > 0.5);
    let mut fields = serde_json::Map::new();
    for (key, layer) in [("prosody_cfg", cached), ("prosody_cfg", job.and_then(|j| j.get("prosody_cfg"))),
                          ("prosody", job.and_then(|j| j.get("prosody")))] {
        if let Some(v) = layer {
            let obj = v.as_object().ok_or_else(|| format!("{key} must be an object"))?;
            fields.extend(obj.clone());
        }
    }
    if fields.is_empty() && !unlock {
        return Ok(None);
    }
    if full && unlock {
        for (name, default) in [("f0Gain", 1.0), ("slopeGain", 1.0), ("postAcGain", 1.0),
                                ("aDurZm", 0.90), ("aDurSon", 0.76)] {
            fields.entry(name).or_insert_with(|| serde_json::Value::from(default));
        }
    }
    let mut cfg = ProsodyConfig::deserialize(serde_json::Value::Object(fields))
        .map_err(|e| format!("prosody_cfg: {e}"))?;
    cfg.v7_prosody_unlock = unlock;
    Ok(Some(cfg))
}

fn parse_align_from_job(job: &serde_json::Value) -> Result<AlignOverride, String> {
    let f0_track = job.get("f0_track").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|pt| {
                let a = pt.as_array()?;
                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
            })
            .collect::<Vec<_>>()
    });
    let seg_durs = job.get("seg_durs").and_then(|v| v.as_array()).map(|arr| {
        arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>()
    });
    let external_override = optional_field(job, "override")?;
    Ok(AlignOverride {
        t0: job.get("t0").and_then(|v| v.as_f64()),
        tail: job.get("tail").and_then(|v| v.as_f64()),
        f0_hz: optional_field(job, "f0_hz")?,
        rate: job.get("rate").and_then(|v| v.as_f64()),
        accent: job.get("accent").and_then(|v| v.as_f64()),
        f0_track,
        seg_durs,
        external_override,
        spoken_voice: job.get("spoken_voice").and_then(|v| v.as_bool()),
        emotion: job.get("emotion").and_then(|v| v.as_str()).and_then(Emotion::parse),
        emotion_intensity: job.get("emotion_intensity").and_then(|v| v.as_f64()),
    })
}

fn build_cached_plan(
    g: &EnglishG2P,
    item: &serde_json::Value,
    conformer: Option<&ConformerModel>,
    cjk: &CjkProsodyBundle,
) -> Result<(String, CachedPlan), String> {
    let id = item
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "plan item missing string 'id'".to_string())?
        .to_string();
    let text = item
        .get("text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("plan {id}: missing string 'text'"))?;
    let mix = match item.get("body") {
        Some(v) => serde_json::from_value::<BodyMix>(v.clone()).map_err(|e| format!("plan {id}: body: {e}"))?,
        None => BodyMix::MALE,
    };
    let align = parse_align_from_job(item)?;
    let (profile, mix, base_f0) = resolve_speaker(profile_field(item)?, mix, align.f0_hz, None, 0.0, None);
    let over = style_env()?;
    let f0_scale = over.get("f0Scale").and_then(|x| x.as_f64()).unwrap_or(1.0);
    let f0 = scaled_f0(base_f0, f0_scale)?;
    let tail = align.tail.unwrap_or(0.3);

    // Pure-Rust Singing path (`lang == "sing"`): supports either exact timed `sing_phrases`
    // (for GTSinger / score-aligned rendering) or `demo_song` (built-in `DEMO_SONGS` by name).
    let lang_str = item.get("lang").and_then(|v| v.as_str()).unwrap_or("");
    if lang_str == "sing" {
        let t0 = align.t0.unwrap_or(0.05);
        let expressive = item.get("expressive").and_then(|v| v.as_bool()).unwrap_or(false);
        let (mut plan, phrases, inputs) = if let Some(sp) = item.get("sing_phrases") {
            let phs: Vec<Phrase> = serde_json::from_value(sp.clone())
                .map_err(|e| format!("plan {id}: sing_phrases: {e}"))?;
            let inps: Vec<PhraseInput> = phs
                .iter()
                .map(|p| PhraseInput {
                    segments: p.segments.clone(),
                    intonation: Some(chimera::phonetics::Intonation::Flat),
                    pause: Some(p.pause),
                })
                .collect();
            let mut pl = plan_phrases(
                &inps,
                &PlanOptions {
                    body: mix,
                    t0,
                    f0: Some(f0),
                    intonation: Some(chimera::phonetics::Intonation::Flat),
                    sung: Some(true),
                    english_speech: false,
                    ..Default::default()
                },
            );
            if let Some(track) = align.f0_track.as_ref() {
                apply_f0_track(&mut pl.gestures, track);
            }
            pl.cavity_spans = build_cavity_text_spans(&phs, &pl);
            (pl, phs, inps)
        } else if let Some(song_name) = item.get("demo_song").and_then(|v| v.as_str()) {
            let song = DEMO_SONGS
                .iter()
                .find(|s| s.name == song_name)
                .ok_or_else(|| format!("plan {id}: unknown demo_song {song_name:?}"))?;
            let zh_lex = if song.lyrics.chars().any(is_han) { zh()? } else { MandarinLexicon::new() };
            let syl = lyrics_in(song.lyrics, g, &zh_lex, Lang::En);
            let octave = if mix.child >= 0.5 {
                song.octave.child
            } else if mix.female >= 0.5 {
                song.octave.female
            } else {
                song.octave.male
            };
            let notes = demo_song_notes(song, &syl, octave * 12.0)?;
            let vibrato = item.get("vibrato").and_then(|v| v.as_f64()).unwrap_or(35.0);
            let sp_str = item.get("sing_prosody_strength").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let sp_f0 = item.get("sing_prosody_f0").and_then(|v| v.as_f64()).unwrap_or(sp_str);
            let sp_br = item.get("sing_prosody_br").and_then(|v| v.as_f64()).unwrap_or(sp_str);
            let sp_vb = item.get("sing_prosody_vb").and_then(|v| v.as_f64()).unwrap_or(sp_str);
            let any_sp = sp_f0 > 0.0 || sp_br > 0.0 || sp_vb > 0.0;
            let sp_mod = if expressive && any_sp { cjk.sing_prosody.as_ref() } else { None };
            let mut pl = plan_song_with_prosody_scales(
                &notes,
                &SongOptions {
                    body: mix,
                    bpm: song.bpm,
                    t0: align.t0.unwrap_or(0.3),
                    vibrato,
                    expressive,
                },
                sp_mod,
                chimera::phonetics::sing_prosody::SingProsodyScales { f0: sp_f0, breath: sp_br, vibrato: sp_vb },
            );
            if pl.cavity_spans.is_empty() && !pl.segments.is_empty() {
                let ph = Phrase {
                    segments: pl
                        .segments
                        .iter()
                        .map(|s| chimera::phonetics::Segment {
                            ipa: s.ipa.clone(),
                            stress: s.stress,
                            ..Default::default()
                        })
                        .collect(),
                    intonation: chimera::phonetics::Intonation::Flat,
                    pause: 0.0,
                    words: Vec::new(),
                };
                pl.cavity_spans = build_cavity_text_spans(&[ph], &pl);
            }
            (pl, Vec::new(), Vec::new())
        } else {
            return Err(format!("plan {id}: lang=sing requires sing_phrases or demo_song"));
        };
        if let Some(ov) = align.external_override.as_ref() {
            apply_external_override(&mut plan, ov);
        }
        return Ok((
            id,
            CachedPlan {
                mix,
                f0: base_f0,
                f0_scale,
                tail: align.tail.unwrap_or(0.35),
                phrases,
                inputs,
                align,
                english_speech: false,
                plan,
                default_profile_patch: None,
                prosody_cfg: None,
            },
        ));
    }

    // Pure-Rust Mandarin (`lang == "zh"`) or Japanese (`lang == "ja"`) neural prosody path
    if item.get("phrases").is_none() && align.external_override.is_none() && (lang_str == "zh" || lang_str == "ja") {
        let rate_opt = align.rate.or(Some(1.0));
        let t0 = align.t0.unwrap_or(0.05);
        let opts = PlanOptions {
            body: mix,
            t0,
            f0: Some(f0),
            rate: rate_opt,
            english_speech: false,
            ..Default::default()
        };
        let planned = if lang_str == "zh" {
            let (Some(lex), Some(zm)) = (cjk.zh_lex.as_ref(), cjk.zh_prosody.as_ref()) else {
                return Err("pure-Rust ZH prosody weights (prosody-zh.chcz.gz / mandarin.txt.gz) not loaded".to_string());
            };
            let use_def = item.get("use_default_body").and_then(|v| v.as_bool()).unwrap_or(true);
            let zh_tuning = chimera::phonetics::cjk_prosody::ZhPlanTuning {
                nuc_mul: item.get("zh_nuc_mul").and_then(|v| v.as_f64()).unwrap_or(1.0),
                coda_mul: item.get("zh_coda_mul").and_then(|v| v.as_f64()).unwrap_or(1.0),
            };
            zm.plan_text_tuned(lex, text, &opts, use_def, &zh_tuning)
                .ok_or_else(|| format!("plan {id}: ZH neural planner returned empty plan"))?
        } else {
            let Some(jm) = cjk.ja_prosody.as_ref() else {
                return Err("pure-Rust JA prosody weights (prosody-ja.chcj.gz) not loaded".to_string());
            };
            jm.plan_text(cjk.ja_lex.as_ref(), text, &opts)
                .ok_or_else(|| format!("plan {id}: JA neural planner returned empty plan"))?
        };
        let eff_mix = if item.get("use_default_body").and_then(|v| v.as_bool()).unwrap_or(true) && mix.child == 0.0 {
            planned.body_mix.unwrap_or(mix)
        } else {
            mix
        };
        let inputs: Vec<PhraseInput> = planned
            .phrases
            .iter()
            .map(|p| PhraseInput {
                segments: p.segments.clone(),
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect();
        return Ok((
            id,
            CachedPlan {
                mix: eff_mix,
                f0: base_f0,
                f0_scale,
                tail,
                phrases: planned.phrases,
                inputs,
                align,
                english_speech: false,
                plan: planned.plan,
                default_profile_patch: planned.profile_patch,
                prosody_cfg: None,
            },
        ));
    }

    let english_speech = item.get("english_speech").and_then(|v| v.as_bool()).unwrap_or(true);
    let phrases: Vec<Phrase> = optional_field(item, "phrases")?
        .unwrap_or_else(|| {
            let p = g.to_phrases(text);
            if conformer.is_some() && english_speech {
                chimera::phonetics::conformer::refine_english_phrases_for_neural(&p)
            } else {
                p
            }
        });
    let mut inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput {
            segments: p.segments.clone(),
            intonation: Some(p.intonation),
            pause: Some(p.pause),
        })
        .collect();
    if let Some(durs) = align.seg_durs.as_ref() {
        let total_segs: usize = inputs.iter().map(|p| p.segments.len()).sum();
        if durs.len() == total_segs {
            let mut k = 0usize;
            for ph in &mut inputs {
                for seg in &mut ph.segments {
                    let d = durs[k];
                    if d.is_finite() && d > 0.005 {
                        seg.dur = Some(d);
                    }
                    k += 1;
                }
            }
        }
    }
    let rate_opt = align.rate.or(Some(READING_RATE));
    let t0 = align.t0.unwrap_or(0.05);
    let custom_pc = prosody_config(item.get("prosody_cfg"), None, false, None)?;
    let event_plan = custom_pc.as_ref().is_some_and(|pc| pc.v6_event_plan);
    let mut plan = plan_phrases(
        &inputs,
        &speech_style(PlanOptions {
            body: mix,
            t0,
            f0: Some(f0),
            rate: rate_opt,
            accent: align.accent.or_else(|| english_speech.then_some(0.26)),
            english_speech,
            f0_decl: english_speech.then_some(0.20932),
            vowel_dur_scale: english_speech.then_some(0.99),
            overlap: english_speech.then_some(0.75),
            breath_dyn: english_speech.then_some(0.05598),
            breath_span: english_speech.then_some(1.09243),
            vot_fix: event_plan,
            final_burst_fix: event_plan,
            v6_event_plan: event_plan,
            ..Default::default()
        })?,
    );
    if let Some(ov) = align.external_override.as_ref() {
        apply_external_override(&mut plan, ov);
    } else if english_speech {
        apply_conformer_opt(conformer, &phrases, &mut plan, mix, f0, None, None, custom_pc.as_ref(), None);
    }
    if let Some(track) = align.f0_track.as_ref() {
        apply_f0_track(&mut plan.gestures, track);
    }
    if lang_str == "ja" {
        chimera::phonetics::cjk_prosody::apply_ja_articulatory_polish(&mut plan);
    }
    let tail = align.tail.unwrap_or(0.3);
    Ok((
        id,
        CachedPlan {
            mix,
            f0: base_f0,
            f0_scale,
            tail,
            phrases,
            inputs,
            align,
            english_speech,
            plan,
            default_profile_patch: profile,
            prosody_cfg: item.get("prosody_cfg").cloned(),
        },
    ))
}

struct ResolvedJob<'a> {
    mix: BodyMix,
    base_f0: f64,
    style: serde_json::Map<String, serde_json::Value>,
    job_profile: Option<VoiceProfile>,
    job_v2: Option<SpokenV2Tuning>,
    job_emo: Option<Emotion>,
    job_emo_int: f64,
    plan: Cow<'a, Plan>,
}

/// Resolve once in the same order for feature sampling and synthesis. A cache hit
/// borrows the original score. Only a replan owns (and warps) a new score.
fn resolve_job<'a>(
    cached: &'a CachedPlan,
    job: &serde_json::Value,
    conformer: Option<&ConformerModel>,
) -> Result<ResolvedJob<'a>, String> {
    let base_profile = profile_field(job)?.or_else(|| cached.default_profile_patch.clone());
    let job_emo = parse_emotion_opt(job.get("emotion"), "emotion")?.or(cached.align.emotion);
    let job_emo_int = job
        .get("emotion_intensity")
        .and_then(|v| v.as_f64())
        .or(cached.align.emotion_intensity)
        .unwrap_or(1.0);
    let job_emo_active = job_emo.is_some_and(|e| e != Emotion::Neutral) && job_emo_int > 1e-4;
    let align_f0 = optional_field::<f64>(job, "f0_hz")?.or(cached.align.f0_hz);
    let style = style_env()?;
    let mut job_v2 = v2_style(&style, job.get("v2"))?;
    let (job_profile, mix, hz) = resolve_speaker(base_profile, cached.mix, align_f0, job_emo, job_emo_int, job_v2);
    let base_f0 = scaled_f0(hz, cached.f0_scale)?;
    let pc = prosody_config(cached.prosody_cfg.as_ref(), Some(job),
        conformer.is_some_and(ConformerModel::has_full_prosody), job_v2)?;
    let job_prosody = pc.as_ref();
    let job_override: Option<ExternalProsodyOverride> = optional_field(job, "override")?;
    let job_post_override: Option<ExternalProsodyOverride> = optional_field(job, "post_override")?;
    let job_emo_prosody: Option<EmotionProsodyConfig> = optional_field(job, "emo_prosody")?
        .or_else(|| job_emo.and_then(|e| EmotionProsodyConfig::for_emotion_with_intensity(e, job_emo_int)));
    let clamped = job_profile.as_ref().map(|p| p.clamped());
    let needs_replan = cached.english_speech
        && (mix != cached.mix
            || base_f0 != cached.f0 * cached.f0_scale
            || job.get("prosody").is_some() || job.get("prosody_cfg").is_some()
            || job_override.is_some()
            || job_post_override.is_some()
            || job_emo_prosody.is_some()
            || job_v2.as_ref().is_some_and(|v| {
                v.v7_stop_release > 0.0 || v.v7_prosody_unlock > 0.5
                    || v.v8_cons_timing > 0.0 || v.v8_fold_contact > 0.0 || v.v13_lindblom > 0.0 || v.v15_dark_l > 0.0
                    || v.epilarynx_fix > 0.5 || v.vot_fix > 0.5 || v.final_burst_fix > 0.5
                    || v.v6_short_chcf > 0.5 || v.v6_phrase_q > 0.5 || v.v6_event_plan > 0.5
            })
            || clamped.as_ref().is_some_and(|p| {
                p.vowel_affine().is_some()
                    || p.phone_shift.as_ref().is_some_and(|m| !m.is_empty())
                    || p.f0_decl.is_some()
                    || p.vowel_dur_scale.is_some()
                    || p.stressed_dur_scale.is_some()
                    || p.artic_speed.is_some()
                    || p.overlap.is_some()
                    || p.velum_coart.is_some()
                    || p.vowel_space.is_some()
                    || p.breath_dyn.is_some()
                    || p.breath_span.is_some()
                    || p.end_breath.is_some()
                    || p.f0_gain.is_some()
                    || (cached.align.rate.is_none() && p.rate.is_some())
                    || (cached.align.accent.is_none() && p.accent.is_some())
                    || (cached.align.f0_hz.is_none() && p.f0_hz.is_some())
            }));
    // Direct prosody switches also imply the corresponding voice/cavity guards.
    if let Some(pc) = job_prosody.filter(|pc| pc.v6_short_chcf || pc.v6_phrase_q || pc.v6_event_plan) {
        let v = job_v2.get_or_insert_with(SpokenV2Tuning::default);
        if pc.v6_short_chcf { v.v6_short_chcf = 1.0; }
        if pc.v6_phrase_q { v.v6_phrase_q = 1.0; }
        if pc.v6_event_plan { v.v6_event_plan = 1.0; }
    }
    let plan = if needs_replan {
        let event_plan = job_v2.is_some_and(|v| v.v6_event_plan > 0.5);
        let protect = job_v2.is_some_and(|v| v.v8_cons_timing > 0.0);
        let p = clamped.as_ref();
        let f0_eff = base_f0;
        let anatomy = job_v2.and_then(|v| v.anatomy_mix(mix.body().open_phase, f0_eff));
        let rate_eff = if job_emo_active {
            let base_r = cached.align.rate.unwrap_or(READING_RATE);
            Some((base_r * p.and_then(|x| x.rate).unwrap_or(1.0)).clamp(0.50, 1.85))
        } else {
            cached
                .align
                .rate
                .or_else(|| p.and_then(|x| x.rate).map(|r| READING_RATE * r))
                .or(Some(READING_RATE))
        };
        let accent_eff = cached.align.accent.or_else(|| p.and_then(|x| x.accent)).or(Some(0.26));
        let opts = speech_style(PlanOptions {
            body: mix,
            t0: cached.align.t0.unwrap_or(0.05),
            f0: Some(f0_eff),
            rate: rate_eff,
            accent: accent_eff,
            english_speech: true,
            vowel_affine: p.and_then(|x| x.vowel_affine()),
            phone_shift: p.and_then(|x| x.phone_shift.clone()),
            f0_decl: p.and_then(|x| x.f0_decl).or(Some(0.20932)),
            vowel_dur_scale: p.and_then(|x| x.vowel_dur_scale).or(Some(0.99)),
            stressed_dur_scale: p.and_then(|x| x.stressed_dur_scale),
            artic_speed: p.and_then(|x| x.artic_speed),
            overlap: p.and_then(|x| x.overlap).or(Some(0.75)),
            velum_coart: p.and_then(|x| x.velum_coart),
            vowel_space: p.and_then(|x| x.vowel_space),
            breath_dyn: p.and_then(|x| x.breath_dyn).or(Some(0.05598)),
            breath_span: p.and_then(|x| x.breath_span).or(Some(1.09243)),
            vot_fix: event_plan || job_v2.is_some_and(|v| v.vot_fix > 0.5),
            final_burst_fix: event_plan || job_v2.is_some_and(|v| v.final_burst_fix > 0.5),
            v6_event_plan: event_plan,
            v7_stop_release: job_v2.is_some_and(|v| v.v7_stop_release > 0.0),
            v8_cons_timing: protect,
            v13_lindblom: job_v2.map_or(0.0, |v| v.v13_lindblom),
            v15_dark_l: job_v2.map_or(0.0, |v| v.v15_dark_l),
            ..Default::default()
        })?;
        let mut pl = plan_phrases(&cached.inputs, &opts);
        if let Some(ov) = job_override.as_ref().or(cached.align.external_override.as_ref()) {
            apply_external_override_with_timing(&mut pl, ov, protect, event_plan);
        } else {
            let epi_fix = job_v2.as_ref().map_or(0.0, |v| v.epilarynx_fix);
            let mut pc = job_prosody.cloned().unwrap_or_default();
            if epi_fix >= 1.5 {
                pc.skip_epilarynx_spline = true;
            } else if epi_fix > 0.5 {
                pc.epilarynx_base = Some(p.and_then(|x| x.epilarynx).unwrap_or(
                    anatomy.map_or_else(
                        || if mix.female >= 0.5 || f0_eff > 145.0 { 0.59 } else { 0.8397 },
                        |w| 0.8397 + w * (0.59 - 0.8397),
                    ),
                ));
            }
            apply_conformer_opt(
                conformer,
                &cached.phrases,
                &mut pl,
                mix,
                f0_eff,
                p.and_then(|x| x.end_breath),
                p.and_then(|x| x.f0_gain),
                Some(&pc),
                job_v2,
            );
        }
        if let Some(ep) = job_emo_prosody.as_ref() {
            apply_emotion_prosody_with_anatomy(&mut pl, &cached.phrases, f0_eff, ep, anatomy);
        }
        if let Some(po) = job_post_override.as_ref() {
            apply_external_override_with_timing(&mut pl, po, protect, event_plan);
        }
        if let Some(track) = cached.align.f0_track.as_ref() {
            apply_f0_track(&mut pl.gestures, track);
        }
        Cow::Owned(pl)
    } else {
        Cow::Borrowed(&cached.plan)
    };
    Ok(ResolvedJob { mix, base_f0, style, job_profile, job_v2, job_emo, job_emo_int, plan })
}

fn parse_tract_field_track(job: &serde_json::Value) -> Result<(f64, Vec<[f64; 24]>), String> {
    let hop_ms = job.get("tract_field_hop_ms").and_then(|v| v.as_f64()).unwrap_or(5.0).clamp(1.0, 50.0);
    let Some(path) = job.get("tract_field_file").and_then(|v| v.as_str()) else {
        return Ok((hop_ms * 1e-3, Vec::new()));
    };
    let bytes = std::fs::read(path).map_err(|e| format!("tract_field_file {path}: {e}"))?;
    let cols = if bytes.len() % (24 * 4) == 0 {
        24usize
    } else if bytes.len() % (20 * 4) == 0 {
        20usize
    } else {
        return Err(format!("tract_field_file {path}: byte len {} not divisible by 96 (24*f32) or 80 (20*f32)", bytes.len()));
    };
    let n = bytes.len() / (cols * 4);
    let mut frames = Vec::with_capacity(n);
    for k in 0..n {
        let mut frame = [0.0f64; 24];
        for j in 0..cols {
            let off = (k * cols + j) * 4;
            let val = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64;
            if !val.is_finite() {
                return Err(format!("tract_field_file {path}[{k}][{j}] is non-finite"));
            }
            frame[j] = val;
        }
        frames.push(frame);
    }
    Ok((hop_ms * 1e-3, frames))
}

fn parse_motor_track(job: &serde_json::Value) -> Result<Vec<[f64; 12]>, String> {
    let Some(track) = job.get("motor_track_100hz") else { return Ok(Vec::new()) };
    let rows = track.as_array().ok_or("motor_track_100hz must be an array of 12-channel frames")?;
    let mut frames = Vec::with_capacity(rows.len());
    for (k, row) in rows.iter().enumerate() {
        let values = row.as_array().filter(|v| v.len() == 12)
            .ok_or_else(|| format!("motor_track_100hz[{k}] must contain exactly 12 numbers"))?;
        let mut frame = [0.0; 12];
        for (j, value) in values.iter().enumerate() {
            frame[j] = value.as_f64().filter(|x| x.is_finite())
                .ok_or_else(|| format!("motor_track_100hz[{k}][{j}] must be a finite number"))?;
        }
        frames.push(frame);
    }
    Ok(frames)
}

const MOTOR_DT: f64 = 0.01;
const PLAN_FEAT_DIM: usize = 4 + N_ARTIC + 7 + 3;

#[derive(serde::Serialize)]
struct PlanFeatures {
    stem: String,
    n_frames: usize,
    dt: f64,
    end: f64,
    is_female: bool,
    base_f0: f64,
    feat_dim: usize,
    features: Vec<[f32; PLAN_FEAT_DIM]>,
}

fn extract_plan_features(
    stem: &str,
    plan: &Plan,
    phrases: &[Phrase],
    tail: f64,
    mix: BodyMix,
    base_f0: f64,
    tuning: Option<SpokenV2Tuning>,
) -> PlanFeatures {
    let n_frames = ((plan.end + tail) / MOTOR_DT).ceil().max(1.0) as usize;
    // Keep the wire-format label, but use continuous conditioning in the motor input.
    let is_female = mix.female >= 0.5 || base_f0 > 145.0;
    let anatomy = tuning.and_then(|v| v.anatomy_mix(mix.body().open_phase, base_f0))
        .unwrap_or(is_female as u8 as f64);
    let mut score = GestureScore::new();
    score.add_all(&plan.gestures);
    let mut blend = [Blended::default(); N_CONTROL];
    let mut features = Vec::with_capacity(n_frames);
    let segs = &plan.segments;
    let plan_t0 = segs.first().map_or(0.0, |s| s.t0);
    let span = (plan.end - plan_t0).max(1e-9);

    // The planner splits diphthongs into independent timed targets. Count the same
    // expansion to find phrase boundaries, using only post-warp segment times.
    let mut boundaries = vec![false; segs.len()];
    let mut count = 0;
    for phrase in phrases {
        for seg in &phrase.segments {
            count += expand(&seg.ipa).map_or(1, |parts| parts.len());
        }
        if count > 0 && count <= segs.len() {
            boundaries[count - 1] = true;
        }
    }
    let silent = |s: &chimera::phonetics::PlannedSegment| {
        matches!(s.kind.as_str(), "silence" | "pause" | "sil") || matches!(s.ipa.as_str(), "" | "_")
    };
    // Use CHCF manner IDs, with inventory voicing for the actual planned consonant.
    let mut last = segs.len().saturating_sub(1);
    let mut segment_data = vec![None; segs.len()];
    for (i, s) in segs.iter().enumerate().rev() {
        if silent(s) {
            continue;
        }
        if boundaries[i] || segs.get(i + 1).is_some_and(|next| silent(next) || next.t0 > s.t1 + 1e-9) {
            last = i;
        }
        let manner = match s.kind.as_str() {
            "vowel" => 1,
            "stop" => 2,
            "nasal" => 3,
            "fricative" => 4,
            "affricate" => 5,
            "approximant" => 6,
            "lateral" => 7,
            "tap" => 8,
            "trill" => 9,
            "glottal" if s.ipa == "h" => 4,
            "glottal" => 10,
            _ => 0,
        };
        let voiceless = phoneme(&s.ipa, mix).is_some_and(|d| d.voicing == Voicing::Voiceless);
        let fixed = [
            (manner == 1) as u8 as f64,
            matches!(manner, 1 | 3 | 6 | 7) as u8 as f64,
            voiceless as u8 as f64,
            manner as f64 / 10.0,
            s.stress.unwrap_or(0) as f64 / 2.0,
        ];
        segment_data[i] = Some((fixed, last));
    }

    let mut si = 0;
    for k in 0..n_frames {
        let t = k as f64 * MOTOR_DT;
        score.blend_all(t, &mut blend);
        let mut row = [0.0; PLAN_FEAT_DIM];
        let pitch = blend[ControlKey::F0.index()];
        let hz = if pitch.weight > 0.0 { pitch.value } else { base_f0 };
        row[0] = (hz / base_f0).max(0.25).log2();
        // blend_all returns zero on every unweighted channel.
        row[1] = blend[ControlKey::BREATH.index()].value;
        row[2] = blend[ControlKey::ABDUCTION.index()].value;
        row[3] = blend[ControlKey::CLOSURE.index()].value;
        for key in ArticKey::ALL {
            row[4 + key.index()] = blend[ControlKey::Artic(key).index()].value;
        }
        while si < segs.len() && t >= segs[si].t1 {
            si += 1;
        }
        let j = 4 + N_ARTIC;
        if si < segs.len() && t >= segs[si].t0 && let Some((fixed, last)) = segment_data[si] {
            let seg = &segs[si];
            let dur = seg.t1 - seg.t0;
            row[j..j + 5].copy_from_slice(&fixed);
            row[j + 5] = ((t - seg.t0) / dur).clamp(0.0, 1.0);
            row[j + 6] = dur.clamp(0.0, 0.5);
            row[j + 8] = (si == last || t >= segs[last].t1 - 0.15) as u8 as f64;
        }
        row[j + 7] = ((t - plan_t0) / span).clamp(0.0, 1.0);
        row[j + 9] = anatomy;
        features.push(row.map(|x| {
            let x = x as f32;
            if x.is_finite() { x } else { 0.0 }
        }));
    }
    PlanFeatures {
        stem: stem.to_owned(), n_frames, dt: MOTOR_DT, end: plan.end,
        is_female, base_f0, feat_dim: PLAN_FEAT_DIM, features,
    }
}

/// Persistent render worker: loads G2P once, caches speech `Plan`s across generations, and
/// renders parallel batches of `VoiceProfile` candidates over a line-delimited JSON stdin/stdout
/// protocol.
/// `render daemon [--jobs n] [--fs hz] [--conformer [path]]`
pub fn daemon(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    use std::collections::HashMap;
    use std::io::{BufRead, Write};

    let jobs_n = a.windows(2).find(|w| w[0] == "--jobs").and_then(|w| w[1].parse::<usize>().ok());
    let fs_out = a
        .windows(2)
        .find(|w| w[0] == "--fs")
        .and_then(|w| w[1].parse::<f64>().ok())
        .map(|f| f.clamp(16000.0, 96000.0))
        .unwrap_or(FS);
    let os = chimera::voice::human_voice::oversample_for(fs_out);
    let g = g2p()?;
    let mut renderer = ConformerState::launch(a)?;
    let no_cavity_flag = renderer.no_cavity;
    let artic_motor = load_artic_motor_flag(a)?;
    let kl_motor = load_kl_motor_flag(a)?;
    let override_cavity = if no_cavity_flag { None } else { load_cavity_flag(a)? };
    let cjk_lora = if no_cavity_flag { None } else { load_cjk_lora_flag(a)? };
    let zh_cavity = if no_cavity_flag { None } else { load_zh_cavity_flag(a)? };
    let ja_cavity = if no_cavity_flag { None } else { load_ja_cavity_flag(a)? };
    let sing_cavity = if no_cavity_flag { None } else { load_sing_cavity_flag(a)? };
    let cjk_prosody = load_cjk_prosody_bundle(a);
    let stdout = std::io::stdout();
    let mut out_lock = stdout.lock();
    writeln!(out_lock, "{{\"ready\":true}}").map_err(|e| e.to_string())?;
    out_lock.flush().map_err(|e| e.to_string())?;

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_msg = serde_json::json!({"ok": false, "error": format!("bad json: {e}")});
                writeln!(out_lock, "{err_msg}").map_err(|e| e.to_string())?;
                out_lock.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };
        let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
        match cmd {
            "quit" => {
                writeln!(out_lock, "{{\"ok\":true}}").map_err(|e| e.to_string())?;
                out_lock.flush().map_err(|e| e.to_string())?;
                break;
            }
            "clear" => {
                renderer.plans.clear();
                writeln!(out_lock, "{{\"ok\":true}}").map_err(|e| e.to_string())?;
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "reload_conformer" => {
                let result = req.get("path").and_then(|v| v.as_str())
                    .ok_or_else(|| "reload_conformer requires a string path (empty to unload)".to_string())
                    .and_then(|path| renderer.reload(path));
                let reply = match result {
                    Err(e) => serde_json::json!({"ok":false, "error":e}),
                    Ok(()) => match renderer.model.as_ref() {
                        None => serde_json::json!({"ok":true, "loaded":false}),
                        Some(m) => serde_json::json!({"ok":true, "loaded":true, "has7ch":m.has_7ch(),
                            "hasPause":m.has_pause(), "hasSrc":m.has_src(), "hasSemantic":m.has_semantic_model(),
                            "hasCavity":m.has_cavity()}),
                    },
                };
                writeln!(out_lock, "{reply}").map_err(|e| e.to_string())?;
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "encode_features" => {
                let Some(items) = req.get("items").and_then(|v| v.as_array()) else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing items array\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let mut res_items: Vec<serde_json::Value> = Vec::with_capacity(items.len());
                let mut err: Option<String> = None;
                for item in items {
                    let text = item.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let mix = match item.get("body") {
                        Some(v) => match serde_json::from_value::<BodyMix>(v.clone()) {
                            Ok(m) => m,
                            Err(e) => { err = Some(format!("body: {e}")); break; }
                        },
                        None => BodyMix::MALE,
                    };
                    let f0 = item.get("f0_hz").and_then(|v| v.as_f64()).unwrap_or_else(|| text_f0_mix(mix));
                    let is_female = mix.female >= 0.5 || f0 > 145.0;
                    let phrases = g.to_phrases(text);
                    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
                        segments: p.segments.clone(),
                        intonation: Some(p.intonation),
                        pause: Some(p.pause),
                    }).collect();
                    let rate_pi = item.get("rate").and_then(|v| v.as_f64()).unwrap_or(READING_RATE);
                    let opts = match speech_style(PlanOptions {
                        body: mix,
                        t0: 0.05,
                        f0: Some(f0),
                        rate: Some(rate_pi),
                        accent: item.get("accent").and_then(|v| v.as_f64()).or(Some(0.26)),
                        english_speech: true,
                        f0_decl: Some(0.195),
                        vowel_dur_scale: Some(0.99),
                        overlap: Some(0.75),
                        breath_dyn: Some(0.06),
                        breath_span: Some(1.02),
                        ..Default::default()
                    }) {
                        Ok(o) => o,
                        Err(e) => { err = Some(e); break; }
                    };
                    let plan = plan_phrases(&inputs, &opts);
                    let f0_frames = sample_plan_f0_frames(&plan, f0);
                    let (cat, cont, flat) = encode_english_phrases(&phrases, &plan, is_female);
                    let sem8 = encode_english_semantic_features(&phrases, &plan);
                    let phrases_meta: Vec<serde_json::Value> = phrases.iter().map(|p| serde_json::json!({
                        "words": p.words,
                        "pause": p.pause,
                        "intonation": match p.intonation {
                            chimera::phonetics::Intonation::Statement => 1,
                            chimera::phonetics::Intonation::Continuation => 2,
                            chimera::phonetics::Intonation::Flat => 3,
                            chimera::phonetics::Intonation::Question => 4,
                            chimera::phonetics::Intonation::Alternative => 5,
                            chimera::phonetics::Intonation::Exclamation => 6,
                        },
                    })).collect();
                    let flat_js: Vec<serde_json::Value> = flat.iter().map(|s| serde_json::json!({
                        "t0": s.t0, "t1": s.t1, "isVowel": s.is_vowel, "isDiph": s.is_diph,
                        "stress": s.stress, "isSonorant": s.is_sonorant, "wordEnd": s.word_end,
                        "intonation": match s.intonation {
                            chimera::phonetics::Intonation::Statement => 1,
                            chimera::phonetics::Intonation::Continuation => 2,
                            chimera::phonetics::Intonation::Flat => 3,
                            chimera::phonetics::Intonation::Question => 4,
                            chimera::phonetics::Intonation::Alternative => 5,
                            chimera::phonetics::Intonation::Exclamation => 6,
                        },
                        "pitchRole": s.pitch_role,
                    })).collect();
                    res_items.push(serde_json::json!({
                        "f0": f0, "end": plan.end, "nSegments": plan.segments.len(),
                        "f0Frames": f0_frames, "cat": cat, "cont": cont, "sem8": sem8,
                        "phrasesMeta": phrases_meta, "flat": flat_js,
                    }));
                }
                if let Some(e) = err {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": e})).map_err(|e| e.to_string())?;
                } else {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": true, "items": res_items})).map_err(|e| e.to_string())?;
                }
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "plan_info" => {
                let Some(items) = req.get("plans").and_then(|v| v.as_array()) else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing plans array\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let mut res_items: Vec<serde_json::Value> = Vec::with_capacity(items.len());
                let mut err: Option<String> = None;
                for item in items {
                    let text = item.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let mix = match item.get("body") {
                        Some(v) => match serde_json::from_value::<BodyMix>(v.clone()) {
                            Ok(m) => m,
                            Err(e) => { err = Some(format!("body: {e}")); break; }
                        },
                        None => BodyMix::MALE,
                    };
                    let f0 = item.get("f0_hz").and_then(|v| v.as_f64()).unwrap_or_else(|| text_f0_mix(mix));
                    let raw = item.get("raw_phrases").and_then(|v| v.as_bool()).unwrap_or(false);
                    let phrases: Vec<Phrase> = if let Some(ps) = item.get("phrases") {
                        match serde_json::from_value::<Vec<Phrase>>(ps.clone()) {
                            Ok(p) => p,
                            Err(e) => { err = Some(format!("phrases: {e}")); break; }
                        }
                    } else if raw {
                        g.to_phrases_raw(text)
                    } else {
                        g.to_phrases(text)
                    };
                    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput {
                        segments: p.segments.clone(),
                        intonation: Some(p.intonation),
                        pause: Some(p.pause),
                    }).collect();
                    let rate_pi = item.get("rate").and_then(|v| v.as_f64()).unwrap_or(READING_RATE);
                    let eng_pi = item.get("english_speech").and_then(|v| v.as_bool()).unwrap_or(true);
                    let opts = match speech_style(PlanOptions {
                        body: mix,
                        t0: 0.05,
                        f0: Some(f0),
                        rate: Some(rate_pi),
                        accent: item.get("accent").and_then(|v| v.as_f64()),
                        english_speech: eng_pi,
                        ..Default::default()
                    }) {
                        Ok(o) => o,
                        Err(e) => { err = Some(e); break; }
                    };
                    let plan = plan_phrases(&inputs, &opts);
                    let f0_frames = sample_plan_f0_frames(&plan, f0);
                    res_items.push(serde_json::json!({
                        "f0": f0,
                        "phrases": phrases,
                        "segments": plan.segments,
                        "f0Frames": f0_frames,
                        "end": plan.end,
                    }));
                }
                if let Some(e) = err {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": e})).map_err(|e| e.to_string())?;
                } else {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": true, "items": res_items})).map_err(|e| e.to_string())?;
                }
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "plan" => {
                let Some(items) = req.get("plans").and_then(|v| v.as_array()) else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing plans array\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let mut err: Option<String> = None;
                let mut pending = HashMap::new();
                for item in items {
                    match build_cached_plan(&g, item, renderer.model.as_ref(), &cjk_prosody) {
                        Ok((id, cached)) => {
                            if pending.insert(id.clone(), cached).is_some() {
                                err = Some(format!("duplicate plan id {id:?}"));
                                break;
                            }
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": e})).map_err(|e| e.to_string())?;
                } else {
                    renderer.plans.extend(pending);
                    writeln!(out_lock, "{}", serde_json::json!({"ok": true, "n": items.len()})).map_err(|e| e.to_string())?;
                }
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "cached_plan_info" => {
                let Some(ids) = req.get("plan_ids").and_then(|v| v.as_array()) else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing plan_ids array\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let mut res_items: Vec<serde_json::Value> = Vec::with_capacity(ids.len());
                let mut err: Option<String> = None;
                for v in ids {
                    let Some(pid) = v.as_str() else {
                        err = Some("plan_id must be string".to_string());
                        break;
                    };
                    let Some(cached) = renderer.plans.get(pid) else {
                        err = Some(format!("unknown plan_id: {pid}"));
                        break;
                    };
                    res_items.push(serde_json::json!({
                        "id": pid,
                        "end": cached.plan.end,
                        "segments": cached.plan.segments,
                    }));
                }
                if let Some(e) = err {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": e})).map_err(|e| e.to_string())?;
                } else {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": true, "items": res_items})).map_err(|e| e.to_string())?;
                }
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            "render" | "plan_features" | "trace_physics" => {
                let features_only = cmd == "plan_features";
                let trace_only = cmd == "trace_physics";
                let out_dir = if features_only {
                    ""
                } else if let Some(dir) = req.get("out_dir").and_then(|v| v.as_str()) {
                    dir
                } else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing out_dir\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let Some(jobs) = req.get("jobs").and_then(|v| v.as_array()) else {
                    writeln!(out_lock, "{{\"ok\":false,\"error\":\"missing jobs array\"}}").map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                if !features_only && let Err(e) = std::fs::create_dir_all(out_dir) {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": format!("{out_dir}: {e}")})).map_err(|e| e.to_string())?;
                    out_lock.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let save_meta = req.get("save_meta_json").and_then(|v| v.as_bool()).unwrap_or(false);
                let save_phys = req.get("save_phys").and_then(|v| v.as_bool()).unwrap_or(false);
                let save_areas = req.get("save_areas").and_then(|v| v.as_bool()).unwrap_or(false);
                let save_glottal = req.get("save_glottal").and_then(|v| v.as_bool()).unwrap_or(false);
                let save_artic_feats = req.get("save_artic_feats").and_then(|v| v.as_bool()).unwrap_or(false);
                let save_phones = req.get("save_phones").and_then(|v| v.as_bool()).unwrap_or(false);
                let disabled = match disable_flag(&req)
                    .and_then(|flag| validate_jobs(jobs, renderer.no_cavity || flag, !features_only)) {
                    Ok(flags) => flags,
                    Err(e) => {
                        writeln!(out_lock, "{}", serde_json::json!({"ok":false, "error":e})).map_err(|e| e.to_string())?;
                        out_lock.flush().map_err(|e| e.to_string())?;
                        continue;
                    }
                };
                let enable_cavity = req.get("enable_cavity").and_then(|v| v.as_bool()).unwrap_or(false);
                let req_cavity_lang = parse_cavity_lang_val(req.get("cavity_lang"));
                let no_cavity_spans = req.get("no_cavity_spans").and_then(|v| v.as_bool()).unwrap_or(false);
                let use_float = req.get("float").and_then(|v| v.as_bool()).unwrap_or(ctx.float);
                let n = jobs.len();
                let threads = jobs_n
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |p| p.get()))
                    .clamp(1, n.max(1));
                let next = std::sync::atomic::AtomicUsize::new(0);
                let errors = std::sync::Mutex::new(Vec::new());
                let mut items = Vec::new();
                if features_only {
                    items.resize_with(n, || None);
                }
                let feature_items = std::sync::Mutex::new(items);
                std::thread::scope(|scope| {
                    for _ in 0..threads {
                        scope.spawn(|| {
                            loop {
                                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= n {
                                    return;
                                }
                                let job = &jobs[i];
                                let disable_cavity = disabled[i];
                                let stem = job.get("stem").and_then(|v| v.as_str()).unwrap_or("out");
                                let Some(plan_id) = job.get("plan_id").and_then(|v| v.as_str()) else {
                                    errors.lock().unwrap().push(format!("{stem}: missing plan_id"));
                                    continue;
                                };
                                let Some(cached) = renderer.plans.get(plan_id) else {
                                    errors.lock().unwrap().push(format!("{stem}: unknown plan_id {plan_id:?}"));
                                    continue;
                                };
                                let motor = if features_only {
                                    Vec::new()
                                } else {
                                    match parse_motor_track(job) {
                                        Ok(frames) => frames,
                                        Err(e) => {
                                            errors.lock().unwrap().push(format!("{stem}: {e}"));
                                            continue;
                                        }
                                    }
                                };
                                let (tf_hop_s, tract_field) = if features_only {
                                    (0.005, Vec::new())
                                } else {
                                    match parse_tract_field_track(job) {
                                        Ok(pair) => pair,
                                        Err(e) => {
                                            errors.lock().unwrap().push(format!("{stem}: {e}"));
                                            continue;
                                        }
                                    }
                                };
                                let resolved = match resolve_job(cached, job, renderer.model.as_ref()) {
                                    Ok(r) => r,
                                    Err(e) => {
                                        errors.lock().unwrap().push(format!("{stem}: {e}"));
                                        continue;
                                    }
                                };
                                let ResolvedJob { mix, base_f0, style, job_profile, job_v2, job_emo, job_emo_int, plan } = resolved;
                                let plan_ref = plan.as_ref();
                                if features_only {
                                    let item = extract_plan_features(stem, plan_ref, &cached.phrases, cached.tail, mix, base_f0, job_v2);
                                    feature_items.lock().unwrap()[i] = Some(item);
                                    continue;
                                }
                                let spoken_voice = cached.align.spoken_voice.unwrap_or(cached.english_speech);
                                let mut voice = HumanVoice::new(fs_out, mix.body(), os);
                                voice.set_telemetry(false);
                                if disable_cavity { voice.set_cavity_enabled(false); }
                                configure_spoken_voice(&mut voice, spoken_voice, job_v2);
                                voice_style(&mut voice, base_f0, spoken_voice, &style);
                                let job_cavity_lang = {
                                    let jl = parse_cavity_lang_val(job.get("cavity_lang"));
                                    if jl > 0 { jl } else { req_cavity_lang }
                                };
                                let sing_mode = job_cavity_lang == 3;
                                if sing_mode {
                                    voice.set_spoken_english(false);
                                    voice.set_source(&SourcePatch {
                                        f0: Some(base_f0),
                                        voiced: Some(true),
                                        pressure: Some(job.get("sing_pressure").and_then(|v| v.as_f64()).unwrap_or(9.0)),
                                        tension: Some(job.get("sing_tension").and_then(|v| v.as_f64()).unwrap_or(0.55)),
                                        ..Default::default()
                                    });
                                }
                                let cjk_ready = (job_cavity_lang == 1 && (zh_cavity.is_some() || cjk_lora.is_some()))
                                    || (job_cavity_lang == 2 && (ja_cavity.is_some() || cjk_lora.is_some()));
                                let sing_ready = sing_mode && sing_cavity.is_some();
                                let rad_override = override_cavity.as_ref().is_some_and(|w| w.is_pure_linear_min_phase());
                                let use_cavity = if sing_mode {
                                    sing_ready && !disable_cavity && !job_v2.is_some_and(physics_only)
                                } else {
                                    (cached.english_speech || enable_cavity || cjk_ready)
                                        && spoken_voice
                                        && !disable_cavity
                                        && (rad_override || (motor.is_empty() && !job_v2.is_some_and(physics_only)))
                                        && (job_cavity_lang == 0 || cjk_ready)
                                };
                                if use_cavity {
                                    voice.set_cavity_lang(job_cavity_lang);
                                    if job_cavity_lang == 1 || job_cavity_lang == 2 {
                                        voice.set_cjk_lora_weights(cjk_lora.clone());
                                    }
                                    if job_cavity_lang == 1 && zh_cavity.is_some() {
                                        voice.set_zh_cavity_weights(zh_cavity.clone());
                                    }
                                    if job_cavity_lang == 2 && ja_cavity.is_some() {
                                        voice.set_ja_cavity_weights(ja_cavity.clone());
                                    }
                                    if sing_mode && sing_cavity.is_some() {
                                        voice.set_sing_cavity_weights(sing_cavity.clone());
                                    } else {
                                        let cav = override_cavity.clone().or_else(|| renderer.model.as_ref().and_then(|c| c.cavity()));
                                        voice.set_cavity_weights(cav);
                                    }
                                }
                                if let Some(prof) = job_profile.as_ref() {
                                    voice.apply_voice_profile_at_f0(prof, Some(base_f0));
                                }
                                if let Some(v2) = job_v2 {
                                    voice.set_v2_tuning(v2);
                                }
                                if let Some(tm_val) = job.get("two_mass") {
                                    let on = tm_val.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
                                    voice.set_two_mass(on);
                                    if on {
                                        let p = &mut voice.two_mass.params;
                                        if let Some(x) = tm_val.get("damp").and_then(|v| v.as_f64()) { p.damp = x; }
                                        if let Some(x) = tm_val.get("area_scale").and_then(|v| v.as_f64()) { p.area_scale = x; }
                                        if let Some(x) = tm_val.get("zipper_ms").and_then(|v| v.as_f64()) { p.zipper_ms = x; }
                                        if let Some(x) = tm_val.get("zipper_smooth").and_then(|v| v.as_f64()) { p.zipper_smooth = x; }
                                        if let Some(x) = tm_val.get("turb_jitter").and_then(|v| v.as_f64()) { p.turb_jitter = x; }
                                        if let Some(x) = tm_val.get("conv_ratio").and_then(|v| v.as_f64()) { p.conv_ratio = x; }
                                        if let Some(x) = tm_val.get("a0_rest").and_then(|v| v.as_f64()) { p.a0_rest = x; }
                                        if let Some(x) = tm_val.get("mucosal_flutter").and_then(|v| v.as_f64()) { p.mucosal_flutter = x; }
                                        if let Some(x) = tm_val.get("return_ms").and_then(|v| v.as_f64()) { p.return_ms = x; }
                                        if let Some(x) = tm_val.get("dyn_effort").and_then(|v| v.as_f64()) { p.dyn_effort = x; }
                                        if let Some(x) = tm_val.get("pll_gain").and_then(|v| v.as_f64()) { p.pll_gain = x; }
                                        if let Some(x) = tm_val.get("stiff_flutter").and_then(|v| v.as_f64()) { p.stiff_flutter = x; }
                                        if let Some(x) = tm_val.get("ac_couple").and_then(|v| v.as_f64()) { p.ac_couple = x; }
                                        let ab = tm_val.get("adduct_bias").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                        let pg = tm_val.get("post_gap_bias").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                        voice.set_two_mass_biases(ab, pg);
                                    }
                                }
                                let ja_phon_spans_on = job_cavity_lang == 2
                                    && (ja_cavity.as_ref().is_some_and(|w| w.has_ja_phon_spans())
                                        || (save_meta && std::env::var("CHIMERA_JA_CAV_SPANS").ok().as_deref() == Some("1")));
                                let cavity_spans = if (use_cavity && !no_cavity_spans) || save_meta {
                                    if ja_phon_spans_on {
                                        chimera::phonetics::cjk_prosody::build_ja_cavity_spans_from_plan(plan_ref, base_f0)
                                    } else if job_cavity_lang == 2 {
                                        build_cavity_text_spans(&cached.phrases, plan_ref)
                                    } else if !plan_ref.cavity_spans.is_empty() {
                                        plan_ref.cavity_spans.clone()
                                    } else {
                                        build_cavity_text_spans(&cached.phrases, plan_ref)
                                    }
                                } else {
                                    Vec::new()
                                };
                                if use_cavity {
                                    voice.set_cavity_spans(&cavity_spans);
                                    let emo = job_emo.unwrap_or(Emotion::Neutral);
                                    voice.set_cavity_emotion(emo);
                                    if emo != Emotion::Neutral {
                                        voice.set_cavity_emotion_intensity(job_emo_int as f32);
                                    }
                                }
                                voice.schedule(&plan_ref.gestures);
                                voice.set_src_spans(&plan_ref.src_spans);
                                if !motor.is_empty() {
                                    voice.set_motor_track(&motor);
                                }
                                drop(motor);
                                if !tract_field.is_empty() {
                                    voice.set_tract_field_track(tf_hop_s, &tract_field);
                                } else if let Some(am) = artic_motor.as_ref() {
                                    let disable_am = job.get("disable_artic_motor").and_then(|v| v.as_bool()).unwrap_or(false);
                                    if !disable_am && spoken_voice && !sing_mode {
                                        let pred = am.predict_from_plan(plan_ref, cached.tail, mix, base_f0);
                                        voice.set_tract_field_track(am.hop_s, &pred);
                                    }
                                }
                                if let Some(km) = kl_motor.as_ref() {
                                    let disable_km = job.get("disable_kl_motor").and_then(|v| v.as_bool()).unwrap_or(false);
                                    if !disable_km && spoken_voice && !sing_mode {
                                        let pred = km.predict_from_plan(plan_ref, cached.tail, mix, base_f0);
                                        voice.set_kl_tract_track(km.hop_s, &pred);
                                    }
                                }
                                drop(tract_field);
                                if save_artic_feats {
                                    let hop_s = req.get("areas_hop_ms").and_then(|v| v.as_f64()).unwrap_or(5.0).clamp(1.0, 20.0) * 1e-3;
                                    let (af, aids) = chimera::voice::artic_motor::extract_artic_features(plan_ref, cached.tail, mix, base_f0, hop_s);
                                    let mut fb = Vec::with_capacity(af.len() * chimera::voice::artic_motor::ARTIC_IN_DIM * 4);
                                    for row in &af {
                                        for &v in row {
                                            fb.extend_from_slice(&v.to_le_bytes());
                                        }
                                    }
                                    let fp = format!("{out_dir}/{stem}.afeats.f32");
                                    let ip = format!("{out_dir}/{stem}.aids.u8");
                                    if let Err(e) = std::fs::write(&fp, &fb) {
                                        errors.lock().unwrap().push(format!("{fp}: {e}"));
                                    }
                                    if let Err(e) = std::fs::write(&ip, &aids) {
                                        errors.lock().unwrap().push(format!("{ip}: {e}"));
                                    }
                                    if req.get("feats_only").and_then(|v| v.as_bool()).unwrap_or(false) {
                                        continue;
                                    }
                                }
                                let cav_lat_s = voice.cavity_latency_samples() as f64 / fs_out;
                                let total = js_round(fs_out * (plan_ref.end + cached.tail + cav_lat_s)) as usize;
                                let mut buf = vec![0f32; total];
                                if trace_only {
                                    let mut trace = chimera::voice::human_voice::PhysicsTrace::default();
                                    for block in buf.chunks_mut(128) {
                                        voice.render_with_physics_trace(block, &mut trace);
                                    }
                                    if let Err(e) = validate_pcm(&buf, true) {
                                        errors.lock().unwrap().push(format!("{stem}: {e}"));
                                        continue;
                                    }
                                    let wav_file = format!("{out_dir}/{stem}_rust.wav");
                                    if let Err(e) = crate::wav::write(&wav_file, &buf, fs_out as u32, use_float).map_err(|e| format!("{wav_file}: {e}")) {
                                        errors.lock().unwrap().push(e);
                                        continue;
                                    }
                                    let write_f32 = |path: &str, data: &[f32]| -> Result<(), String> {
                                        let bytes = unsafe {
                                            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                                        };
                                        std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
                                    };
                                    let ag_path = format!("{out_dir}/{stem}_ag96k.f32");
                                    let ctrl_path = format!("{out_dir}/{stem}_ctrl.f32");
                                    let aux_file = format!("{stem}_aux.f32");
                                    let aux_path = format!("{out_dir}/{aux_file}");
                                    let meta_path = format!("{out_dir}/{stem}_trace.json");
                                    let tmeta = serde_json::json!({
                                        "schema_version": 2,
                                        "stem": stem,
                                        "fs_out": trace.fs_out,
                                        "oversample": trace.oversample,
                                        "fs_internal": trace.fs_out * trace.oversample as f64,
                                        "ctrl_every": trace.ctrl_every,
                                        "ctrl_hz": trace.ctrl_hz,
                                        "n_ph": trace.n_ph,
                                        "n_or": trace.n_or,
                                        "n_ctrl": trace.n_ctrl,
                                        "row_width": trace.row_width(),
                                        "aux_file": aux_file,
                                        "aux_cols": trace.aux_width(),
                                        "aux_names": [
                                            "p_lung_target", "teeth_s", "labiodental", "lateral",
                                            "sublingual_area", "sheen_gain", "sheen_open_gain", "asp_low_gain",
                                            "ph_len_sim", "or_len_sim", "oral_noise_idx_fixed", "noise_level_fixed"
                                        ],
                                        "n_samples_out": buf.len(),
                                        "n_ag_96k": trace.ag_96k.len(),
                                        "base_f0": base_f0,
                                        "is_female": mix.female >= 0.5 || base_f0 > 145.0,
                                        "body_is_female": mix.female >= 0.5,
                                        "wall_rad": if spoken_voice { 0.26 } else { 0.55 },
                                    });
                                    if let Err(e) = write_f32(&ag_path, &trace.ag_96k)
                                        .and_then(|_| write_f32(&ctrl_path, &trace.ctrl_rows))
                                        .and_then(|_| write_f32(&aux_path, &trace.aux_rows))
                                        .and_then(|_| std::fs::write(&meta_path, tmeta.to_string()).map_err(|e| format!("{meta_path}: {e}")))
                                    {
                                        errors.lock().unwrap().push(e);
                                    }
                                    continue;
                                }
                                if save_areas {
                                    let areas_hop_ms = req.get("areas_hop_ms").and_then(|v| v.as_f64()).unwrap_or(5.0).clamp(1.0, 20.0);
                                    let hop_n = (js_round(areas_hop_ms * 1e-3 * fs_out) as usize).max(1);
                                    let cols = voice.airway.n_ph + voice.airway.n_or + 5;
                                    let n_frames = (total + hop_n - 1) / hop_n;
                                    let mut area_vals = Vec::with_capacity(n_frames * cols);
                                    let mut off = 0usize;
                                    while off < total {
                                        let end = (off + hop_n).min(total);
                                        render_blocks(&mut voice, &mut buf[off..end]);
                                        voice.append_tract_areas(&mut area_vals);
                                        off = end;
                                    }
                                    let mut area_bytes = Vec::with_capacity(area_vals.len() * 4);
                                    for v in &area_vals {
                                        area_bytes.extend_from_slice(&v.to_le_bytes());
                                    }
                                    let areas_path = format!("{out_dir}/{stem}.areas.f32");
                                    if let Err(e) = std::fs::write(&areas_path, &area_bytes) {
                                        errors.lock().unwrap().push(format!("{areas_path}: {e}"));
                                    }
                                    let ameta = serde_json::json!({
                                        "n_ph": voice.airway.n_ph,
                                        "n_or": voice.airway.n_or,
                                        "cols": cols,
                                        "n_frames": area_vals.len() / cols,
                                        "hop_ms": areas_hop_ms,
                                        "body_scale": voice.airway.body.scale,
                                        "fs_sim": voice.fs,
                                        "fs_out": fs_out,
                                    });
                                    let ameta_path = format!("{out_dir}/{stem}.areas.json");
                                    if let Err(e) = std::fs::write(&ameta_path, ameta.to_string()) {
                                        errors.lock().unwrap().push(format!("{ameta_path}: {e}"));
                                    }
                                } else if save_phys {
                                    let phys_hop_s = req.get("phys_hop_ms").and_then(|v| v.as_f64()).unwrap_or(8.0).clamp(1.0, 20.0) * 1e-3;
                                    let hop_n = (js_round(phys_hop_s * fs_out) as usize).max(1);
                                    let n_frames = (total + hop_n - 1) / hop_n;
                                    let mut phys_bytes = Vec::with_capacity(n_frames * 8 * 4);
                                    let mut off = 0usize;
                                    while off < total {
                                        let end = (off + hop_n).min(total);
                                        render_blocks(&mut voice, &mut buf[off..end]);
                                        for &pv in &voice.physical_cavity_state() {
                                            phys_bytes.extend_from_slice(&pv.to_le_bytes());
                                        }
                                        off = end;
                                    }
                                    let phys_path = format!("{out_dir}/{stem}.phys.f32");
                                    if let Err(e) = std::fs::write(&phys_path, &phys_bytes) {
                                        errors.lock().unwrap().push(format!("{phys_path}: {e}"));
                                    }
                                } else if save_glottal {
                                    voice.set_telemetry(true);
                                    let mut ug_all = Vec::with_capacity(total);
                                    let mut ag_all = Vec::with_capacity(total);
                                    let mut off = 0usize;
                                    while off < total {
                                        let end = (off + 128).min(total);
                                        voice.render(&mut buf[off..end]);
                                        voice.read_recent_glottal_scope(end - off, &mut ug_all, &mut ag_all);
                                        off = end;
                                    }
                                    let mut ug_b = Vec::with_capacity(ug_all.len() * 4);
                                    for &v in &ug_all { ug_b.extend_from_slice(&v.to_le_bytes()); }
                                    let mut ag_b = Vec::with_capacity(ag_all.len() * 4);
                                    for &v in &ag_all { ag_b.extend_from_slice(&v.to_le_bytes()); }
                                    let _ = std::fs::write(format!("{out_dir}/{stem}.ug.f32"), &ug_b);
                                    let _ = std::fs::write(format!("{out_dir}/{stem}.ag.f32"), &ag_b);
                                } else {
                                    render_blocks(&mut voice, &mut buf);
                                }
                                if use_cavity {
                                    if let Some(nc) = voice.process_noncausal_phrase(&buf, 0.0, 1234) {
                                        buf = nc;
                                    }
                                }
                                if let Err(e) = validate_pcm(&buf, disable_cavity) {
                                    errors.lock().unwrap().push(format!("{stem}: {e}"));
                                    continue;
                                }
                                let file = format!("{out_dir}/{stem}.wav");
                                if let Err(e) = crate::wav::write(&file, &buf, fs_out as u32, use_float).map_err(|e| format!("{file}: {e}")) {
                                    errors.lock().unwrap().push(e);
                                }
                                if save_meta {
                                    let vc = voice.cavity_voice_cond();
                                    let f0_frames = sample_plan_f0_frames(plan_ref, vc.f0_hz);
                                    let meta = serde_json::json!({
                                        "cavitySpans": cavity_spans,
                                        "voiceCond": [
                                            if vc.is_female { 1.0 } else { -1.0 },
                                            vc.f0_hz,
                                            vc.pharynx_scale,
                                            vc.oral_scale,
                                            vc.epilarynx,
                                            vc.breathiness,
                                        ],
                                        "emotionId": voice.cavity_emotion_id(),
                                        "f0Frames": f0_frames,
                                        "f0StepMs": 10.0,
                                    });
                                    let meta_path = format!("{out_dir}/{stem}.cavmeta.json");
                                    if let Err(e) = std::fs::write(&meta_path, meta.to_string()) {
                                        errors.lock().unwrap().push(format!("{meta_path}: {e}"));
                                    }
                                }
                                if save_phones {
                                    let phones: Vec<_> = plan_ref
                                        .segments
                                        .iter()
                                        .map(|p| serde_json::json!([p.ipa, p.stress, p.t0, p.t1]))
                                        .collect();
                                    let phones_path = format!("{out_dir}/{stem}.json");
                                    if let Err(e) = std::fs::write(&phones_path, serde_json::to_string(&phones).unwrap()) {
                                        errors.lock().unwrap().push(format!("{phones_path}: {e}"));
                                    }
                                }
                            }
                        });
                    }
                });
                let errs = errors.into_inner().unwrap();
                if let Some(first) = errs.first() {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": format!("{first} ({} failed)", errs.len())})).map_err(|e| e.to_string())?;
                } else if features_only {
                    // Serialize the ordered f32 arrays directly, without a JSON Value per sample.
                    write!(out_lock, "{{\"ok\":true,\"items\":").map_err(|e| e.to_string())?;
                    serde_json::to_writer(&mut out_lock, &feature_items.into_inner().unwrap()).map_err(|e| e.to_string())?;
                    writeln!(out_lock, "}}").map_err(|e| e.to_string())?;
                } else {
                    writeln!(out_lock, "{}", serde_json::json!({"ok": true, "n": n})).map_err(|e| e.to_string())?;
                }
                out_lock.flush().map_err(|e| e.to_string())?;
            }
            other => {
                writeln!(out_lock, "{}", serde_json::json!({"ok": false, "error": format!("unknown cmd {other:?}")})).map_err(|e| e.to_string())?;
                out_lock.flush().map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

/// English text through G2P and the phrase planner.
/// `render text <out> ["Text."] [body] [--phones] [--profile file.json|preset:name] [--emotion neutral|happy|angry|sad|surprise] [--emotion-intensity 0.0..1.5]`
pub fn text(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let mut pos: Vec<&str> = Vec::new();
    let mut phones = false;
    let mut profile_spec: Option<&str> = None;
    let mut emotion_spec: Option<&str> = None;
    let mut emotion_intensity: Option<f64> = None;
    let mut i = 0;
    while i < a.len() {
        if a[i] == "--phones" {
            phones = true;
            i += 1;
        } else if a[i] == "--profile" && i + 1 < a.len() {
            profile_spec = Some(a[i + 1].as_str());
            i += 2;
        } else if a[i] == "--emotion" && i + 1 < a.len() {
            emotion_spec = Some(a[i + 1].as_str());
            i += 2;
        } else if a[i] == "--emotion-intensity" && i + 1 < a.len() {
            let v: f64 = a[i + 1]
                .parse()
                .map_err(|_| format!("bad --emotion-intensity {:?}", a[i + 1]))?;
            emotion_intensity = Some(v.clamp(0.0, 1.5));
            i += 2;
        } else {
            pos.push(a[i].as_str());
            i += 1;
        }
    }
    let name = pos.first().copied().unwrap_or("out/text");
    let text = pos.get(1).copied().unwrap_or("Hello world.");
    let body_name = pos.get(2).copied().unwrap_or("male");
    if text.chars().any(is_han) {
        return mandarin_text(ctx, name, text, body_name);
    }
    if text.chars().any(is_kana) && !text.chars().any(|c| c.is_ascii_alphabetic()) {
        return japanese_text(ctx, name, text, body_name);
    }
    let profile = match profile_spec {
        Some(spec) => Some(load_profile(spec)?),
        None => None,
    };
    let emotion = match emotion_spec {
        Some(s) => Some(Emotion::parse(s).ok_or_else(|| {
            format!("unknown emotion {s:?}; available: {}", Emotion::NAMES.join(", "))
        })?),
        None => None,
    };
    let g = g2p()?;
    let t = Instant::now();
    let mix = body_mix(body_name)?;
    let align = emotion.map(|e| AlignOverride {
        emotion: Some(e),
        emotion_intensity,
        ..Default::default()
    });
    let s = say_with_profile(&g, text, mix, profile.as_ref(), align.as_ref())?;
    let ms = ms_since(t);
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    if phones {
        let phones: Vec<_> = s.plan.segments.iter().map(|p| serde_json::json!([p.ipa, p.stress, p.t0, p.t1])).collect();
        let path = format!("{}.json", file.trim_end_matches(".wav"));
        std::fs::write(&path, serde_json::to_string(&phones).unwrap()).map_err(|e| format!("{path}: {e}"))?;
    }
    println!(
        "wrote {file}  {} s, rendered in {} ms",
        fixed(s.out.len() as f64 / FS, 2),
        fixed(ms, 0)
    );
    Ok(())
}

fn write_spoken(ctx: &Ctx, name: &str, s: &Spoken, ms: f64) -> Result<(), String> {
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    println!("wrote {file}  {} s, rendered in {} ms", fixed(s.out.len() as f64 / FS, 2), fixed(ms, 0));
    Ok(())
}

/// Han text through the Mandarin front end. The segmenter (`nlp-zh.bin.gz`) is used when it is present.
fn mandarin_text(ctx: &Ctx, name: &str, text: &str, body_name: &str) -> Result<(), String> {
    let g = g2p()?;
    let lex = zh()?;
    let f0 = text_f0(body_name);
    let syls = lyrics_in(text, &g, &lex, Lang::En);
    let t = Instant::now();
    let s = say_phrases(&mandarin::speech_phrases(text, &syls, f0), body_name, false)?;
    write_spoken(ctx, name, &s, ms_since(t))
}

/// Kana through the Japanese front end. The segmenter (`nlp-ja.bin.gz`) is used when it is present.
/// Singing does not come through here.
fn japanese_text(ctx: &Ctx, name: &str, text: &str, body_name: &str) -> Result<(), String> {
    let model = ja_segmenter();
    let f0 = text_f0(body_name);
    let t = Instant::now();
    let s = say_phrases(&japanese::speech_phrases(text, model.as_ref(), f0), body_name, false)?;
    write_spoken(ctx, name, &s, ms_since(t))
}

/// Finnish text through its spelling rules and the phrase planner.
/// `render finnish <out> ["Suomenkielinen teksti."] [body]`
pub fn finnish(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/finnish");
    let text = arg(a, 1, "Revontulet leiskuvat talven yllä.");
    let body_name = arg(a, 2, "female");
    let s = say_phrases(&finnish::to_phrases(text), body_name, false)?;
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    println!("wrote {file}  {} s", fixed(s.out.len() as f64 / FS, 2));
    Ok(())
}

/// Turkish text through its spelling rules and the phrase planner.
/// `render turkish <out> ["Türkçe metin."] [body]`
pub fn turkish(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/turkish");
    let text = arg(a, 1, "Merhaba, nasılsın?");
    let body_name = arg(a, 2, "male");
    let s = say_phrases(&turkish::to_phrases(text), body_name, false)?;
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    println!("wrote {file}  {} s", fixed(s.out.len() as f64 / FS, 2));
    Ok(())
}

/// The demo songs, and a live-style key sequence. `render song [outdir] [body] [--studio] [--expressive] [--cavity-sing [path]]`
pub fn song(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let out_dir = arg(a, 0, "out/song");
    let body_name = arg(a, 1, "male");
    let b = body(body_name)?;
    let b_mix = body_mix(body_name)?;
    let sing_cavity = load_sing_cavity_flag(a)?;
    let studio = a.iter().any(|s| s == "--studio");
    let expressive = studio || a.iter().any(|s| s == "--expressive") || sing_cavity.is_some();
    let sing_prosody = if expressive {
        let p = repo_path("public/data/prosody-sing.chsp.gz");
        gunzip_bytes(&p)
            .ok()
            .and_then(|b| chimera::phonetics::sing_prosody::SingProsodyModel::from_bytes(&b).ok())
    } else {
        None
    };
    // the dictionaries once for every song (CMUdict was read again for each of them); the
    // Mandarin lexicon only when a demo song has Han characters
    let g = g2p()?;
    let zh_lex = if DEMO_SONGS.iter().any(|s| s.lyrics.chars().any(is_han)) { zh()? } else { MandarinLexicon::new() };
    let syl_text = |syl: &[Syllable]| {
        syl.iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    for song in DEMO_SONGS {
        let syl = lyrics_in(song.lyrics, &g, &zh_lex, Lang::En);
        let octave = match body_name {
            "female" => song.octave.female,
            "child" => song.octave.child,
            _ => song.octave.male,
        };
        let notes = demo_song_notes(song, &syl, octave * 12.0)?;
        let mut v = HumanVoice::new(FS, b, 2);
        v.set_source(&SourcePatch {
            f0: Some(midi_to_hz(notes[0].midi)),
            voiced: Some(true),
            pressure: Some(9.0),
            tension: Some(0.55),
            ..Default::default()
        });
        if expressive {
            v.apply_voice_profile(&VoiceProfile::studio_singing_for(b_mix));
        }
        let plan = plan_song_with_prosody_scales(
            &notes,
            &SongOptions {
                body: body_name.into(),
                bpm: song.bpm,
                t0: 0.3,
                vibrato: 35.0,
                expressive,
            },
            sing_prosody.as_ref(),
            chimera::phonetics::sing_prosody::SingProsodyScales::default(),
        );
        if let Some(sc) = sing_cavity.as_ref() {
            v.set_cavity_lang(3);
            v.set_sing_cavity_weights(Some(sc.clone()));
            v.set_cavity_spans(&plan.cavity_spans);
        }
        v.schedule(&plan.gestures);
        let lat_n = v.cavity_latency_samples();
        let n = js_round(FS * (plan.end + 0.4)) as usize + lat_n;
        let mut out = vec![0f32; n];
        render_blocks(&mut v, &mut out);
        if lat_n > 0 && lat_n < out.len() {
            out.drain(..lat_n);
        }
        if let Some(nc) = v.process_noncausal_phrase(&out, 0.0, 1234) {
            out = nc;
        }
        ctx.write_wav(
            &format!("{out_dir}/{}-{body_name}.wav", slug(song.name)),
            &out,
        )?;
        println!(
            "{}: {} s, peak {}, syllables {}",
            song.name,
            fixed(n as f64 / FS, 1),
            fixed(peak(&out), 3),
            syl_text(&syl)
        );
    }

    // live-style: key presses with gaps and one legato pair, as the keyboard would send them
    let syl = lyrics_to_syllables("hello there my friend", &g);
    let mut v = HumanVoice::new(FS, b, 2);
    v.set_source(&SourcePatch {
        f0: Some(130.0),
        voiced: Some(true),
        pressure: Some(9.0),
        ..Default::default()
    });
    let keys: [(f64, f64, f64); 4] = [
        (0.2, 0.55, 57.0),
        (0.6, 1.0, 59.0),
        (1.1, 1.8, 62.0),
        (1.75, 2.6, 60.0),
    ]; // (down, up, midi)
    let n = js_round(FS * 3.0) as usize;
    let mut out = vec![0f32; n];
    let mut tag = 2.0;
    struct Held {
        syl: Syllable,
        midi: f64,
        tag: f64,
    }
    let mut held: Option<Held> = None;
    // (t, on, midi, key index), sorted by time (stable, as Array.sort)
    let mut events: Vec<(f64, bool, f64, usize)> = keys
        .iter()
        .enumerate()
        .flat_map(|(i, &(d, u, m))| [(d, true, m, i), (u, false, m, i)])
        .collect();
    events.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut e = 0;
    for block in out.chunks_mut(128) {
        let now = v.clock;
        while e < events.len() && events[e].0 <= now {
            let (_, on, m, i) = events[e];
            e += 1;
            let shift = |gs: Vec<Gesture>| -> Vec<Gesture> {
                gs.into_iter()
                    .map(|g| Gesture {
                        t0: g.t0 + now + 0.006,
                        t1: g.t1 + now + 0.006,
                        ..g
                    })
                    .collect()
            };
            if on {
                let s = &syl[i];
                if let Some(h) = &held {
                    v.release(h.tag);
                    v.release(h.tag + 1.0);
                }
                let legato_from = held.as_ref().map(|h| LegatoFrom {
                    syl: h.syl.clone(),
                    midi: h.midi,
                });
                let gs = shift(plan_note_on(
                    s,
                    m,
                    &NoteOnOptions {
                        body: body_name.into(),
                        vibrato: 35.0,
                        tag,
                        legato_from,
                    },
                ));
                v.schedule(&gs);
                held = Some(Held {
                    syl: s.clone(),
                    midi: m,
                    tag,
                });
                tag += 2.0;
            } else if let Some(h) = held.take_if(|h| h.midi == m) {
                v.release(h.tag);
                v.release(h.tag + 1.0);
                let gs = shift(plan_note_off(&h.syl, h.midi, body_name.into()));
                v.schedule(&gs);
            }
        }
        v.render(block);
    }
    ctx.write_wav(&format!("{out_dir}/live-{body_name}.wav"), &out)?;
    println!("live: syllables {}", syl_text(&syl));
    Ok(())
}

/// Articulator tracks are sampled at this rate (Hz): 480 samples at 48 kHz.
const ARTIC_RATE: usize = 100;

/// Telemetry frames (`--tele`) are taken every `TELE_HOP` samples: the live app's cadence (the
/// worklet posts one every 6 render quanta of 128), so each frame's RMS levels cover as long.
pub const TELE_HOP: usize = 768;
/// Points kept of the 256-point glottal scope in a telemetry frame (every 8th).
pub const TELE_SCOPE: usize = 32;
/// `--tele` file version (see `TeleRecorder`).
pub const TELE_VERSION: u32 = 1;

/// The voice's telemetry over time, for replaying a render in the app (two heads singing a duet).
///
/// File layout, little-endian: `b"CHTL"`, then u32 version, sampleRate, hop, frames, frameLen,
/// nArtic, nPh, nOr, nScope, then f32 bodyFemale, bodyChild (48 bytes in all); then `frames`
/// frames of `frameLen` f32s. A frame is the wasm telemetry block's fields in its order
/// (crates/chimera-wasm `engine_telemetry`): phLen, orLen, velumPort, f0, voicing, pLung, outRms,
/// noiseLevel, noiseNode, gate, clock, then artic, phAreas, orAreas, pressureRms (nPh+nOr),
/// flow (nPh+nOr), glottalArea (nScope), glottalFlow (nScope); no gesture labels.
/// Frame i is the state at sample i·hop (frame 0 before any sound); its RMS levels cover the hop
/// before it. A last partial hop gets no frame.
struct TeleRecorder {
    t: VoiceTelemetry,
    data: Vec<f32>,
    frames: u32,
    n_ph: usize,
    n_or: usize,
}

impl TeleRecorder {
    fn new(v: &mut HumanVoice) -> Self {
        let mut r = TeleRecorder { t: VoiceTelemetry::default(), data: Vec::new(), frames: 0, n_ph: 0, n_or: 0 };
        v.telemetry(&mut r.t);
        r.n_ph = r.t.ph_areas.len();
        r.n_or = r.t.or_areas.len();
        r.push_current();
        r
    }

    fn frame_len(&self) -> usize {
        11 + N_ARTIC + 3 * (self.n_ph + self.n_or) + 2 * TELE_SCOPE
    }

    fn snap(&mut self, v: &mut HumanVoice) -> Result<(), String> {
        v.telemetry(&mut self.t);
        if self.t.ph_areas.len() != self.n_ph || self.t.or_areas.len() != self.n_or {
            return Err("the airway's section count changed during the render".into());
        }
        self.push_current();
        Ok(())
    }

    fn push_current(&mut self) {
        let t = &self.t;
        let d = &mut self.data;
        d.extend([t.ph_len, t.or_len, t.velum_port, t.f0, t.voicing, t.p_lung, t.out_rms, t.noise_level, t.noise_node as f64, t.gate, t.clock].map(|x| x as f32));
        for arr in [&t.artic, &t.ph_areas, &t.or_areas, &t.pressure_rms, &t.flow] {
            d.extend_from_slice(arr);
        }
        let step = SCOPE_POINTS / TELE_SCOPE;
        for arr in [&t.glottal_area, &t.glottal_flow] {
            d.extend((0..TELE_SCOPE).map(|i| arr[i * step]));
        }
        self.frames += 1;
        debug_assert_eq!(self.data.len(), self.frames as usize * self.frame_len());
    }

    fn bytes(&self, body: BodyMix) -> Vec<u8> {
        let mut b = Vec::with_capacity(48 + 4 * self.data.len());
        b.extend_from_slice(b"CHTL");
        for x in [TELE_VERSION, FS as u32, TELE_HOP as u32, self.frames, self.frame_len() as u32, N_ARTIC as u32, self.n_ph as u32, self.n_or as u32, TELE_SCOPE as u32] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in [body.female as f32, body.child as f32] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.data {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }
}

/// Render like `render_blocks`, recording the articulators every `ARTIC_RATE`th of a second
/// (`artic`: frame i is the state at i / ARTIC_RATE s, plus one at the end) and/or the telemetry
/// every `TELE_HOP` samples (`tele`). The two cadences are independent; taking telemetry is the
/// only thing that resets its RMS levels. The voice runs sample by sample, so the sound is the
/// same either way.
fn render_tracked(v: &mut HumanVoice, out: &mut [f32], artic: bool, tele: bool) -> Result<(Vec<Vec<f64>>, Option<TeleRecorder>), String> {
    let a_hop = FS as usize / ARTIC_RATE;
    let frame = |v: &HumanVoice| ArticKey::ALL.iter().map(|k| js_round(v.artic.x.get(*k) * 1e4) / 1e4).collect();
    let mut frames = if artic { vec![frame(v)] } else { Vec::new() };
    let mut rec = if tele { Some(TeleRecorder::new(v)) } else { None };
    let n = out.len();
    let (mut pos, mut next_a, mut next_t) = (0usize, a_hop, TELE_HOP);
    while pos < n {
        let mut end = n;
        if artic {
            end = end.min(next_a);
        }
        if tele {
            end = end.min(next_t);
        }
        render_blocks(v, &mut out[pos..end]);
        pos = end;
        if artic && (pos == next_a || pos == n) {
            frames.push(frame(v));
            next_a += a_hop;
        }
        if let Some(r) = rec.as_mut()
            && pos == next_t
        {
            r.snap(v)?;
            next_t += TELE_HOP;
        }
    }
    Ok((frames, rec))
}

/// A melody from a JSON file: `{"bpm", "lyrics", "notes": [[midi, beats], ...], "vibrato"?}`.
/// One lyric syllable per sounding note; a note with midi <= 0 is a rest, which splits the
/// melody into phrases planned separately on one voice.
/// `render notes <in.json> <out> [body] [--artic tracks.json] [--tele voice.tele]`: `--artic` also
/// writes the articulators over time (`{"rate", "body", "keys", "frames"}`), to animate a face in
/// sync; `--tele` writes the voice's whole telemetry over time (see `TeleRecorder`), which the
/// app's duet page replays on a 3D head. The melody file may give `"syllables"` (IPA
/// onset/nucleus/coda per sounding note, optional `"pitch"` bends) instead of `"lyrics"`: a
/// language front end's output (docs/language-front-ends.md).
pub fn notes(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let mut artic_out: Option<String> = None;
    let mut tele_out: Option<String> = None;
    let mut rest = Vec::new();
    let mut it = a.iter();
    while let Some(x) = it.next() {
        if x == "--artic" {
            artic_out = Some(it.next().ok_or("--artic needs a file")?.clone());
        } else if x == "--tele" {
            tele_out = Some(it.next().ok_or("--tele needs a file")?.clone());
        } else {
            rest.push(x.clone());
        }
    }
    let a = &rest[..];
    let input = a.first().ok_or("render notes <in.json> <out> [male|female|child] [--artic tracks.json] [--tele voice.tele]")?;
    let out_name = wav_name(arg(a, 1, "out/notes"));
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{input}: {e}"))?;
    let bpm = j["bpm"].as_f64().ok_or("bpm missing")?;
    let vibrato = j["vibrato"].as_f64().unwrap_or(35.0);
    let raw: Vec<[f64; 2]> = serde_json::from_value(j["notes"].clone()).map_err(|e| format!("notes: {e}"))?;
    // "syllables" sing what a language front end wrote; otherwise the lyrics go through the front
    // ends, Latin script read as "lang" ("en", the default, or "tr")
    let syl: Vec<Syllable> = if j.get("syllables").is_some() {
        serde_json::from_value(j["syllables"].clone()).map_err(|e| format!("syllables: {e}"))?
    } else {
        let lang = match j.get("lang") {
            None => Lang::En,
            Some(l) => serde_json::from_value(l.clone()).map_err(|e| format!("lang: {e}"))?,
        };
        sung_lyrics(j["lyrics"].as_str().ok_or("lyrics missing")?, lang)?
    };
    let sounding = raw.iter().filter(|n| n[0] > 0.0).count();
    if syl.len() != sounding {
        return Err(format!("{} syllables for {sounding} notes: {}", syl.len(),
            syl.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ")));
    }
    let t0 = j["t0"].as_f64().unwrap_or(0.3);
    let beat = 60.0 / bpm;
    let mut v = HumanVoice::new(FS, b, 2);
    let first = raw.iter().find(|n| n[0] > 0.0).ok_or("no notes")?;
    v.set_source(&SourcePatch {
        f0: Some(midi_to_hz(first[0])),
        voiced: Some(true),
        pressure: Some(9.0),
        tension: Some(0.55),
        ..Default::default()
    });
    let (mut t, mut k, mut end) = (t0, 0usize, 0.0f64);
    let mut phrase: Vec<SungNote> = Vec::new();
    let mut start = t;
    let flush = |phrase: &mut Vec<SungNote>, start: f64, v: &mut HumanVoice, end: &mut f64| {
        if phrase.is_empty() {
            return;
        }
        let plan = plan_song(phrase, &SongOptions { body: body_name.into(), bpm, t0: start, vibrato, ..Default::default() });
        v.schedule(&plan.gestures);
        *end = js_max(*end, plan.end);
        phrase.clear();
    };
    for n in &raw {
        if n[0] > 0.0 {
            if phrase.is_empty() {
                start = t;
            }
            phrase.push(SungNote { midi: n[0], beats: n[1], syl: syl[k].clone() });
            k += 1;
        } else {
            flush(&mut phrase, start, &mut v, &mut end);
        }
        t += n[1] * beat;
    }
    flush(&mut phrase, start, &mut v, &mut end);
    let n = js_round(FS * (end + 0.4)) as usize;
    let mut out = vec![0f32; n];
    let (frames, rec) = if artic_out.is_some() || tele_out.is_some() {
        render_tracked(&mut v, &mut out, artic_out.is_some(), tele_out.is_some())?
    } else {
        render_blocks(&mut v, &mut out);
        (Vec::new(), None)
    };
    ctx.write_wav(&out_name, &out)?;
    println!("{out_name}: {} s, peak {}, {} notes", fixed(n as f64 / FS, 2), fixed(peak(&out), 3), sounding);
    if let Some(path) = &artic_out {
        let j = serde_json::json!({"rate": ARTIC_RATE, "body": body_name, "keys": ArticKey::NAMES, "frames": frames});
        std::fs::write(path, j.to_string()).map_err(|e| format!("{path}: {e}"))?;
        println!("{path}: {} frames at {ARTIC_RATE} Hz", frames.len());
    }
    if let (Some(path), Some(r)) = (&tele_out, rec) {
        std::fs::write(path, r.bytes(body_mix(body_name)?)).map_err(|e| format!("{path}: {e}"))?;
        println!("{path}: {} telemetry frames every {TELE_HOP} samples", r.frames);
    }
    Ok(())
}

/// The beatbox kit, each sound alone, and a preset pattern through the sequencer.
/// `render beatbox [outdir] [preset name | pattern] [body] [bpm] [bars]`
pub fn beatbox(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let out_dir = arg(a, 0, "out/beatbox");
    let preset_name = arg(a, 1, "Boots and cats");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let voice = || {
        let mut v = HumanVoice::new(FS, b, 2);
        v.set_articulation(&beat_ready(body_name.into()), None);
        v.set_source(&SourcePatch {
            f0: Some(100.0),
            voiced: Some(true),
            pressure: Some(8.0),
            ..Default::default()
        });
        v.set_gate(0.0);
        v
    };
    let at = |t: f64| js_round(t * FS) as usize;

    // ---- each sound alone
    let mut player = BeatPlayer::new();
    player.body = body_name.into();
    let mut rows: Vec<String> = Vec::new();
    let n = js_round(FS * 0.5) as usize;
    let mut strip = vec![0f32; js_round(FS * 0.5 * BEAT_SOUNDS.len() as f64) as usize];
    for (idx, s) in BEAT_SOUNDS.iter().enumerate() {
        let mut v = voice();
        let hit = 0.25;
        let mut gs = Vec::new();
        player.gestures(&BeatStep::new(s.id), hit, 0.15, &mut gs);
        v.schedule(&gs);
        let mut out = vec![0f32; n];
        render_blocks(&mut v, &mut out);
        let abs = |i: usize| (out[i] as f64).abs();
        // the event: its peak within [hit − 30 ms, hit + 80 ms]; onset = first sample from
        // hit − 40 ms that reaches a quarter of that peak
        let mut pk = 0.0;
        for i in at(hit - 0.03)..at(hit + 0.08) {
            pk = js_max(pk, abs(i));
        }
        let mut on = at(hit);
        for i in at(hit - 0.04)..at(hit + 0.08) {
            if abs(i) > 0.25 * pk {
                on = i;
                break;
            }
        }
        // energy before the hit (set-up noise) relative to the hit
        let mut pre = 0.0;
        for i in at(hit - 0.15)..at(hit - 0.04) {
            pre = js_max(pre, abs(i));
        }
        // what follows: level 60–150 ms after the hit (unwanted voicing shows up here)
        let mut tail = 0.0;
        for i in at(hit + 0.06)..at(hit + 0.15) {
            tail = js_max(tail, abs(i));
        }
        rows.push(format!(
            "{} {} onset {} ms  peak {}  set-up {} dB  tail {} dB  lead-in {} ms",
            pad_end(s.id, 4),
            pad_end(s.name, 13),
            pad_start(&fixed((on as f64 / FS - hit) * 1000.0, 1), 6),
            fixed(pk, 3),
            fixed(20.0 * log10(js_max(1e-6, pre) / pk), 1),
            fixed(20.0 * log10(js_max(1e-6, tail) / pk), 1),
            fixed(BeatPlayer::lead_in(s.id, body_name.into()) * 1000.0, 0),
        ));
        strip[idx * n..(idx + 1) * n].copy_from_slice(&out);
        let file: String =
            s.id.chars()
                .map(|c| if c.is_ascii_alphabetic() { c } else { '_' })
                .collect();
        ctx.write_wav(&format!("{out_dir}/{file}.wav"), &out)?;
    }
    println!("{}", rows.join("\n"));
    ctx.write_wav(&format!("{out_dir}/kit.wav"), &strip)?;

    // ---- a pattern, two bars, through the sequencer exactly as the worklet ran it
    // a preset by name, or a pattern in beat notation (with optional bpm and bar count)
    let preset = BEAT_PRESETS
        .iter()
        .find(|p| p.name.to_lowercase() == preset_name.to_lowercase());
    let (name, text, mut bpm, swing) = match preset {
        Some(p) => (p.name, p.text, p.bpm, p.swing),
        None if parse_beat(preset_name).iter().any(Option::is_some) => ("pattern", preset_name, 100.0, 0.0),
        None => (BEAT_PRESETS[0].name, BEAT_PRESETS[0].text, BEAT_PRESETS[0].bpm, BEAT_PRESETS[0].swing),
    };
    if let Some(b) = a.get(3) {
        bpm = b.parse().map_err(|_| format!("bad bpm {b:?}"))?;
    }
    let bars: f64 = match a.get(4) {
        Some(n) => n.parse().map_err(|_| format!("bad bar count {n:?}"))?,
        None => 2.0,
    };
    let mut v = voice();
    let mut seq = BeatPlayer::new();
    seq.body = body_name.into();
    seq.set_steps(&parse_beat(text));
    seq.set_tempo(bpm, swing);
    seq.start(v.clock);
    let total = js_round(
        FS * (BeatPlayer::HORIZON + bars * seq.steps().len() as f64 * seq.step_dur() + 0.3),
    ) as usize;
    let mut out = vec![0f32; total];
    for block in out.chunks_mut(128) {
        let clock = v.clock;
        seq.tick(clock, &mut |gs: &[Gesture]| v.schedule(gs));
        v.render(block);
    }
    let file = format!("{out_dir}/{}.wav", slug(name));
    ctx.write_wav(&file, &out)?;
    println!(
        "pattern \"{}\": {} s, peak {} -> {file}",
        name,
        fixed(total as f64 / FS, 2),
        fixed(peak(&out), 3)
    );
    Ok(())
}

/// A creature's sustained note and calls (or `--song <demoName>` to sing a melody); level, stability and pitch.
/// `render creature [creatureId] [outdir] [--raw | --bio-cavity <path>] [--song <name>] [--bpm <bpm>] [--key <semitones>]`
pub fn creature(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let mut pos_args: Vec<&str> = Vec::new();
    let mut raw_only = false;
    let mut bio_path: Option<String> = None;
    let mut song_name: Option<String> = None;
    let mut bpm_override: Option<f64> = None;
    let mut key_shift = 0.0f64;
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--raw" => raw_only = true,
            "--bio-cavity" => {
                if let Some(p) = a.get(i + 1) && !p.starts_with("--") {
                    bio_path = Some(p.clone());
                    i += 1;
                }
            }
            "--song" => {
                if let Some(s) = a.get(i + 1) && !s.starts_with("--") {
                    song_name = Some(s.clone());
                    i += 1;
                }
            }
            "--bpm" => {
                if let Some(s) = a.get(i + 1) && let Ok(v) = s.parse::<f64>() {
                    bpm_override = Some(v);
                    i += 1;
                }
            }
            "--key" => {
                if let Some(s) = a.get(i + 1) && let Ok(v) = s.parse::<f64>() {
                    key_shift = v;
                    i += 1;
                }
            }
            s if !s.starts_with("--") => pos_args.push(s),
            _ => {}
        }
        i += 1;
    }
    let id = pos_args.first().copied().unwrap_or("songbird");
    let out_dir = pos_args.get(1).copied().unwrap_or("out/creatures");
    let def = creature_by_id(id).ok_or_else(|| {
        format!(
            "unknown creature {id}; have {}",
            CREATURES
                .iter()
                .map(|c| c.id)
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    let mut v = CreatureVoice::new(def, FS, &[]);
    if !raw_only {
        let p = bio_path.unwrap_or_else(|| repo_path("public/data/bio-cavity.chbc.gz"));
        if std::path::Path::new(&p).is_file() {
            let bytes = if p.ends_with(".gz") {
                gunzip_bytes(&p)?
            } else {
                std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?
            };
            let w = chimera::creatures::BioCavityWeights::from_bytes(&bytes)
                .map_err(|e| format!("{p}: {e}"))?;
            v.set_bio_cavity_weights(Some(w));
        }
    }
    let mut out: Vec<f32> = Vec::new();
    let t = Instant::now();
    let render_for =
        |v: &mut CreatureVoice, out: &mut Vec<f32>, sec: f64| -> std::ops::Range<usize> {
            let n = js_round(sec * FS) as usize;
            let start = out.len();
            out.resize(start + n, 0.0);
            for block in out[start..].chunks_mut(128) {
                v.render(block);
            }
            start..start + n
        };
    if let Some(ref sname) = song_name {
        let q = sname.to_lowercase();
        let demo = DEMO_SONGS
            .iter()
            .find(|d| d.name.to_lowercase() == q || d.name.to_lowercase().contains(&q))
            .ok_or_else(|| {
                format!(
                    "unknown song {sname}; have {}",
                    DEMO_SONGS.iter().map(|d| d.name).collect::<Vec<_>>().join(", ")
                )
            })?;
        let bpm = bpm_override.unwrap_or(demo.bpm);
        let notes: Vec<chimera::creatures::CreatureNote> = demo
            .notes
            .iter()
            .map(|&[midi, beats]| chimera::creatures::CreatureNote { midi, beats })
            .collect();
        let total_beats: f64 = notes.iter().map(|n| n.beats).sum();
        let dur = 0.06 + total_beats * (60.0 / bpm) + 0.45 + v.bio_cavity_latency_samples() as f64 / FS;
        v.play_song(&notes, chimera::creatures::CreatureSongOpts { bpm, key_shift });
        render_for(&mut v, &mut out, dur);
        let ms = ms_since(t);
        let total = out.len() as f64;
        let bad = out.iter().filter(|x| !x.is_finite()).count();
        let file = format!("{out_dir}/{id}-{}.wav", slug(demo.name));
        ctx.write_wav(&file, &out)?;
        println!(
            "{} singing \"{}\": {} s in {} ms ({}% RT)  peak {}  non-finite {bad} -> {file}",
            def.name,
            demo.name,
            fixed(total / FS, 1),
            fixed(ms, 0),
            fixed(ms / 1000.0 / (total / FS) * 100.0, 1),
            fixed(peak(&out), 3)
        );
        return Ok(());
    }
    // sustained note at the default pitch
    let pitch_param = def.params.iter().find(|p| p.role == Some(ParamRole::Pitch));
    let voices = def.param_index("voices");
    if let Some(k) = voices {
        v.set_params(&[(k, 0.0)]); // single voice for the pitch check
    }
    v.set_gate(1.0);
    let sus = render_for(&mut v, &mut out, 1.2);
    v.set_gate(0.0);
    render_for(&mut v, &mut out, 0.4);
    if let Some(k) = voices {
        v.set_params(&[(k, 0.5)]);
    }
    let mut pitch_report = String::new();
    if let Some(p) = pitch_param {
        let s = sus.start + js_round(0.6 * FS) as usize;
        let frame: Vec<f64> = out[s..s + 4096].iter().map(|&x| x as f64).collect();
        let est = yin_pitch(
            &frame,
            FS,
            YinOpts {
                min_f0: Some(js_max(20.0, p.min * 0.5)),
                max_f0: Some(js_min(12000.0, p.max * 2.0)),
                ..Default::default()
            },
        );
        pitch_report = format!(
            "target {} Hz, measured {} Hz (aperiodicity {})",
            num(p.default),
            fixed(est.f0, 1),
            fixed(est.aperiodicity, 2)
        );
    }
    for call in &def.calls {
        v.play_call_id(call.id, None, 1.0);
        let dur = call.keys[call.keys.len() - 1].t + 0.5;
        render_for(&mut v, &mut out, dur);
    }
    let ms = ms_since(t);
    let total = out.len() as f64;
    let bad = out.iter().filter(|x| !x.is_finite()).count();
    let file = format!("{out_dir}/{id}.wav");
    ctx.write_wav(&file, &out)?;
    println!(
        "{}: {} s in {} ms ({}% RT, internal {} Hz)  peak {}  non-finite {bad}",
        def.name,
        fixed(total / FS, 1),
        fixed(ms, 0),
        fixed(ms / 1000.0 / (total / FS) * 100.0, 1),
        num(v.fs),
        fixed(peak(&out), 3)
    );
    println!("  {pitch_report}");
    Ok(())
}

/// The calibrated vowels through the real-time voice; LPC formants and YIN f0 from the audio.
/// `render vowels [body] [out]`
pub fn vowels(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let body_name = arg(a, 0, "male");
    let b = body(body_name)?;
    let default_out = format!("out/vowels-{body_name}");
    let name = arg(a, 1, &default_out);
    let f0 = match body_name {
        "female" => 205.0,
        "child" => 260.0,
        _ => 110.0,
    };
    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0));
    let list = ["i", "e", "ɛ", "æ", "ɑ", "ɔ", "o", "u", "ʌ", "ɝ"];
    let seg = 0.6;
    let mut out = vec![0f32; js_round(FS * seg * list.len() as f64) as usize];
    let table = &vowel_table()[body_name];
    let t = Instant::now();
    let block = 128;
    let mut pos = 0;
    'vowels: for ipa in list {
        voice.set_articulation(&table[ipa].artic, Some(true));
        let n = js_round(FS * seg) as usize;
        let mut i = 0;
        while i < n {
            let local = i as f64 / FS;
            voice.set_gate(if local < seg - 0.12 { 1.0 } else { 0.0 });
            let len = block.min(out.len() - pos);
            voice.render(&mut out[pos..pos + len]);
            pos += block;
            if pos >= out.len() {
                break 'vowels;
            }
            i += block;
        }
    }
    let ms = ms_since(t);
    let secs = out.len() as f64 / FS;
    println!(
        "{body_name}: rendered {} s in {} ms → {}% of real time; peak {}",
        fixed(secs, 1),
        fixed(ms, 0),
        fixed(ms / 1000.0 / secs * 100.0, 1),
        fixed(peak(&out), 3)
    );
    for (k, ipa) in list.iter().enumerate() {
        let c = js_round(FS * (k as f64 * seg + 0.3)) as usize;
        let frame = &out[c..c + 1536];
        let ds: Vec<f64> = (0..384)
            .map(|i| {
                (frame[4 * i] as f64
                    + frame[4 * i + 1] as f64
                    + frame[4 * i + 2] as f64
                    + frame[4 * i + 3] as f64)
                    / 4.0
            })
            .collect();
        let fm = estimate_formants(
            &ds,
            FS / 4.0,
            FormantOpts {
                order: Some(12),
                ..Default::default()
            },
        );
        let y: Vec<f64> = out[c..c + 2400].iter().map(|&x| x as f64).collect();
        let est = yin_pitch(
            &y,
            FS,
            YinOpts {
                min_f0: Some(60.0),
                ..Default::default()
            },
        );
        let reference = &table[*ipa].formants;
        let lpc: String = fm
            .iter()
            .take(3)
            .map(|f| pad_start(&fixed(f.freq, 0), 5))
            .collect();
        let model: String = reference
            .iter()
            .take(3)
            .map(|f| pad_start(&num(*f), 5))
            .collect();
        println!(
            "  {} f0={}  LPC {lpc}   model {model}",
            pad_end(ipa, 2),
            fixed(est.f0, 1)
        );
    }
    ctx.write_wav(&wav_name(name), &out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restrictions_are_strict_and_monotone_before_parallel_render() {
        use serde_json::json;
        let jobs = [json!({"stem":"a"}), json!({"stem":"b","disable_cavity":true}),
                    json!({"stem":"c","disable_cavity":false})];
        for launch in [false, true] {
            for request in [false, true] {
                let flag = disable_flag(&json!({"disable_cavity":request})).unwrap();
                let effective = validate_jobs(&jobs, launch || flag, true).unwrap();
                assert_eq!(effective, [launch || request, true, launch || request]);
            }
        }
        for value in [json!("false"), json!(0), json!(null), json!([])] {
            let bad = json!({"disable_cavity":value});
            assert!(disable_flag(&bad).is_err());
            assert!(validate_jobs(&[bad], true, true).is_err());
        }
        let duplicate = [json!({"stem":"repeat"}), json!({"stem":"repeat"})];
        assert!(validate_jobs(&duplicate, false, true).is_err());
        assert!(validate_jobs(&duplicate, false, false).is_ok());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_pcm(&[0.1, x], true).unwrap_err().contains("sample 1"));
            assert!(validate_pcm(&[x], false).is_ok());
        }
    }

    #[test]
    fn reload_preserves_no_cavity_and_only_invalidates_on_success() {
        // Minimal zero-width CHCF0002. Each quantized linear has a scale
        // and a bias per output. Its 8-byte CHCV stub cannot be parsed.
        let mut payload = b"CHCF0002".to_vec();
        payload.extend_from_slice(&[0; 40]);
        for (hidden, outputs) in [(128, 3), (128, 1), (64, 1), (128, 12)] {
            payload.resize(payload.len() + hidden * 8 + outputs * (hidden + 8), 0);
        }
        payload.extend_from_slice(&8u32.to_le_bytes());
        payload.extend_from_slice(&8u32.to_le_bytes());
        payload.extend_from_slice(b"CHCV0008");
        assert!(ConformerModel::from_bytes(&payload).is_err());
        let mut state = ConformerState::launch(&["--no-cavity".into()]).unwrap();
        let item = serde_json::json!({"id":"cached","text":"go","phrases":[{
            "segments":[{"ipa":"g"},{"ipa":"ɑ","wordEnd":true}],
            "intonation":"statement","pause":0.0,"words":["go"]}]});
        let (_, plan) = build_cached_plan(&EnglishG2P::new(), &item, None, &CjkProsodyBundle::default()).unwrap();
        state.plans.insert("cached".into(), plan);
        assert!(state.replace("test", b"broken").is_err());
        assert_eq!(state.plans.len(), 1);
        state.replace("test", &payload).unwrap();
        assert!(state.plans.is_empty());
        assert!(!state.model.as_ref().unwrap().has_cavity());
        assert!(state.replace("test", b"bad").is_err());
        assert_eq!(state.model.as_ref().unwrap().cavity_len(), 8);
        state.reload("").unwrap();
        state.replace("test", &payload).unwrap();
        assert!(state.no_cavity && !state.model.as_ref().unwrap().has_cavity());
    }

    #[test]
    fn ordinary_prosody_survives_replan_and_explicit_zero_is_not_a_default() {
        use serde_json::json;
        let mut item = json!({"id":"go","text":"go","prosody_cfg":{"aDurSon":0.33,"aBr":0.28,"f0Gain":0.8},
            "phrases":[{"segments":[{"ipa":"g"},{"ipa":"ɑ","wordEnd":true}],
                "intonation":"statement","pause":0.0,"words":["go"]}]});
        let build = |obj: &serde_json::Value| build_cached_plan(&EnglishG2P::new(), obj, None, &CjkProsodyBundle::default());
        let (_, mut cached) = build(&item).unwrap();
        cached.f0_scale = 1.25;
        let mut job = json!({"profile":{"base":BodyMix::FEMALE},"v2":{"v7ProsodyUnlock":1.0},
            "prosody":{"f0Gain":0.0,"aDurZm":0.0,"postAcGain":0.0}});
        let resolved = resolve_job(&cached, &job, None).unwrap();
        assert!(matches!(resolved.plan, Cow::Owned(_)));
        assert_eq!(resolved.base_f0, text_f0_mix(BodyMix::FEMALE) * 1.25);
        let pc = prosody_config(cached.prosody_cfg.as_ref(), Some(&job), true, resolved.job_v2).unwrap().unwrap();
        assert!(pc.v7_prosody_unlock);
        assert_eq!((pc.a_dur_son, pc.a_br, pc.slope_gain), (0.33, 0.28, 1.0));
        assert_eq!((pc.a_dur_zm, pc.f0_gain, pc.post_ac_gain), (0.0, 0.0, 0.0));
        job["f0_hz"] = json!(137.0);
        assert_eq!(resolve_job(&cached, &job, None).unwrap().base_f0, 137.0 * 1.25);
        job["prosody"] = json!({"aDurZm":false});
        assert!(resolve_job(&cached, &job, None).is_err());
        item["prosody_cfg"] = json!("oops");
        assert!(build(&item).is_err());
    }

    #[test]
    fn explicit_alignment_beats_profile_and_is_scaled_once_for_the_source() {
        let mut profile = VoiceProfile::default();
        profile.f0_hz = Some(190.0);
        let (profile, body, hz) = resolve_speaker(Some(profile), BodyMix::MALE, Some(100.0), None, 0.0, None);
        let effective = scaled_f0(hz, 1.1).unwrap();
        let mut voice = HumanVoice::new(48_000.0, body.body(), 2);
        voice.set_spoken_english(true);
        voice_style(&mut voice, effective, true, &Default::default());
        voice.apply_voice_profile_at_f0(profile.as_ref().unwrap(), Some(effective));
        assert!((effective - 110.0).abs() < 1e-10);
        assert_eq!(voice.source.f0, effective);
        assert_eq!(voice.glottis.params.f0_anchor, effective);
        assert_eq!(voice.cavity_voice_cond().f0_hz, effective);
    }

    #[test]
    fn v8_json_switches_are_independent_default_off_and_range_checked() {
        let defaults: SpokenV2Tuning = serde_json::from_str("{}").unwrap();
        assert_eq!(defaults, SpokenV2Tuning::default());
        assert!(!defaults.v8_enabled());
        let off = serde_json::json!({"v8ConsMove":0.0, "v8FoldContact":0.0, "v8ConsTiming":0.0});
        assert_eq!(SpokenV2Tuning::deserialize(&off).unwrap(), defaults);
        assert!(v2_style(&Default::default(), Some(&off)).unwrap().is_none());
        for (i, key) in V8_SWITCHES.iter().copied().enumerate() {
            let one = serde_json::json!({(key): 0.125});
            let t = v2_style(&Default::default(), Some(&one)).unwrap().unwrap();
            let mut expected = [0.0; 3];
            expected[i] = 0.125;
            assert_eq!([t.v8_cons_move, t.v8_fold_contact, t.v8_cons_timing], expected);
            assert!(t.v8_enabled() && physics_only(t) && !t.v6_enabled() && !t.v7_enabled());
            assert_eq!(v2_style(one.as_object().unwrap(), None).unwrap(), Some(t));
            assert_eq!(serde_json::to_value(t).unwrap()[key], 0.125);
            for bad in [-0.01, 1.01] {
                assert!(v2_style(&Default::default(), Some(&serde_json::json!({(key):bad}))).is_err());
            }
        }
        let env = serde_json::json!({"v6DualArea":1.0,"v7StopRelease":1.0});
        let t = v2_style(env.as_object().unwrap(), Some(&off)).unwrap().unwrap();
        assert!(t.v6_enabled() && t.v7_enabled() && !t.v8_enabled());
    }

    #[test]
    fn v7_json_switches_are_independent_and_default_off() {
        let mut off = serde_json::Map::new();
        for key in V7_SWITCHES {
            let mut one = serde_json::Map::new();
            one.insert(key.into(), serde_json::json!(1.0));
            let t = v2_style(&Default::default(), Some(&serde_json::Value::Object(one))).unwrap().unwrap();
            assert!(t.v7_enabled() && physics_only(t), "{key}");
            off.insert(key.into(), serde_json::json!(0.0));
        }
        let t = SpokenV2Tuning::deserialize(serde_json::Value::Object(off)).unwrap();
        assert_eq!(t, SpokenV2Tuning::default());
        assert!(!t.v7_enabled());
        let off = serde_json::json!({"v7StopRelease":false});
        assert!(v2_style(&Default::default(), Some(&off)).unwrap().is_none());
        let env = serde_json::json!({"v7StopRelease":1.0,"v6DualArea":1.0});
        let patched = v2_style(env.as_object().unwrap(), Some(&off)).unwrap().unwrap();
        assert!(patched.v6_enabled() && !patched.v7_enabled());
        let bad = serde_json::json!({"v7FracVisc":1.1});
        assert!(v2_style(&Default::default(), Some(&bad)).is_err());
    }

    #[test]
    fn v6_cli_and_daemon_select_physics_independently() {
        for key in V6_SWITCHES {
            let mut style = serde_json::Map::new();
            style.insert(key.to_string(), serde_json::json!(1.0));
            let cli = v2_style(&style, None).unwrap();
            let job = serde_json::Value::Object(style.clone());
            let daemon = v2_style(&Default::default(), Some(&job)).unwrap();
            assert_eq!(cli, daemon);
            assert!(cli.is_some_and(physics_only));
            let off = serde_json::json!({});
            assert!(!v2_style(&style, Some(&off)).unwrap().is_some_and(physics_only));
            style.insert(key.to_string(), serde_json::json!(0.5));
            assert!(v2_style(&style, None).unwrap().is_none());
        }
    }

    #[test]
    fn motor_frames_require_twelve_finite_numbers() {
        assert!(parse_motor_track(&serde_json::json!({})).unwrap().is_empty());
        assert!(parse_motor_track(&serde_json::json!({"motor_track_100hz": []})).unwrap().is_empty());
        let frames = [[0.5; 12]; 2];
        let mut job = serde_json::json!({"motor_track_100hz": frames});
        assert_eq!(parse_motor_track(&job).unwrap(), frames);
        job["motor_track_100hz"][1][3] = serde_json::Value::Null;
        assert!(parse_motor_track(&job).unwrap_err().contains("[1][3]"));
        job["motor_track_100hz"][1] = serde_json::json!([0.0, 0.0]);
        assert!(parse_motor_track(&job).unwrap_err().contains("12"));
        assert!(parse_motor_track(&serde_json::json!({"motor_track_100hz": 1})).is_err());
    }

    #[test]
    fn v8_timing_alone_replans_and_protects_the_last_override() {
        let item = serde_json::json!({
            "id":"stop", "text":"go", "phrases":[{
                "segments":[{"ipa":"g","dur":0.012},{"ipa":"ɑ","stress":1,"wordEnd":true}],
                "intonation":"statement","pause":0.0,"words":["go"]
            }]
        });
        let (_, cached) = build_cached_plan(&EnglishG2P::new(), &item, None, &CjkProsodyBundle::default()).unwrap();
        let mut job = serde_json::json!({"v2":{"v8ConsTiming":0.1}});
        let resolved = resolve_job(&cached, &job, None).unwrap();
        assert!(matches!(&resolved.plan, Cow::Owned(_)));
        let g = &resolved.plan.segments[0];
        assert!(g.t1 - g.t0 >= 0.040 - 1e-12);
        job["post_override"] = serde_json::json!({"segDurMuls":[0.1,1.0]});
        let result = resolve_job(&cached, &job, None).unwrap();
        let g = &result.plan.segments[0];
        assert!(g.t1 - g.t0 >= 0.040 - 1e-12);
    }

    #[test]
    fn job_resolution_replans_without_prosody_and_samples_after_post_override() {
        let item = serde_json::json!({
            "id": "g", "text": "go", "phrases": [{
                "segments": [{"ipa": "g"}, {"ipa": "ɑ", "stress": 1, "wordEnd": true}],
                "intonation": "statement", "pause": 0.0, "words": ["go"]
            }]
        });
        let (_, cached) = build_cached_plan(&EnglishG2P::new(), &item, None, &CjkProsodyBundle::default()).unwrap();
        let mut job = serde_json::json!({"v2": {"v6EventPlan": 1.0}});
        let original = resolve_job(&cached, &job, None).unwrap();
        assert!(original.plan.gestures.iter().any(|g| g.label_str() == "g-expand"));
        let vowel = &original.plan.segments[1];
        job["post_override"] = serde_json::json!({"segDurMuls": [1.0, 1.5]});
        let warped = resolve_job(&cached, &job, None).unwrap();
        let expected = original.plan.end + 0.5 * (vowel.t1 - vowel.t0);
        let features = extract_plan_features("g", &warped.plan, &cached.phrases, cached.tail, warped.mix, warped.base_f0, warped.job_v2);
        assert!((features.end - expected).abs() < 1e-10);
        assert!(!cached.plan.gestures.iter().any(|g| g.label_str() == "g-expand"));
    }

    #[test]
    fn plan_features_sample_warped_targets_and_leave_pause_channels_zero() {
        use chimera::phonetics::{PlannedSegment, Segment};
        let phrases = [Phrase {
            segments: vec![Segment::new("ɑ"), Segment::new("k")],
            intonation: Default::default(), pause: 0.0, words: Vec::new(),
        }];
        let targets = Targets::default().with(ControlKey::F0, 200.0)
            .with(ControlKey::BREATH, 0.75).with(ControlKey::ABDUCTION, 0.125)
            .with(ControlKey::CLOSURE, 0.25).with(ArticKey::TbX, 3.0)
            .with(ArticKey::Velum, f64::MAX);
        let mut plan = Plan {
            gestures: vec![Gesture::new(0.05, 0.15, 0.01, 0.01, 1.0, targets)],
            segments: vec![
                PlannedSegment { ipa: "ɑ".into(), t0: 0.05, t1: 0.15, stress: Some(1), kind: "vowel".into() },
                PlannedSegment { ipa: "k".into(), t0: 0.15, t1: 0.25, stress: None, kind: "stop".into() },
            ],
            end: 0.25,
            ..Default::default()
        };
        chimera::phonetics::conformer::apply_plan_time_warp(&mut plan, &[2.0, 1.0]);
        let item = extract_plan_features("test", &plan, &phrases, 0.055, BodyMix::FEMALE, 100.0, None);
        assert_eq!((item.n_frames, item.feat_dim, item.dt), (41, 31, 0.01));
        assert_eq!(item.end, plan.end);
        assert_eq!(item.features.len(), item.n_frames);
        assert!(item.features.iter().all(|row| row.len() == 31 && row.iter().all(|v| v.is_finite())));
        let vowel = &item.features[15];
        assert_eq!(&vowel[..4], &[1.0, 0.75, 0.125, 0.25]);
        assert_eq!(vowel[4 + ArticKey::TbX.index()], 3.0);
        assert_eq!(vowel[4 + ArticKey::Velum.index()], 0.0);
        assert_eq!(&vowel[21..28], &[1.0, 1.0, 0.0, 0.1, 0.5, 0.5, 0.2]);
        assert_eq!(&vowel[29..], &[0.0, 1.0]);
        assert_eq!(&item.features[30][21..25], &[0.0, 0.0, 1.0, 0.2]);
        assert_eq!(item.features[30][29], 1.0);
        for k in [0, 40] {
            assert_eq!(&item.features[k][21..28], &[0.0; 7]);
            assert_eq!(item.features[k][29], 0.0);
        }
    }

    #[test]
    fn a_demo_song_whose_words_read_as_nothing_is_an_error_naming_it() {
        // review of #157: with a lexicon that has no entry for its characters, 送别 read as no
        // syllables and `render song` panicked dividing by their count
        let song = DEMO_SONGS.iter().find(|s| s.name == "送别").expect("送别");
        let syl = lyrics_in(song.lyrics, &EnglishG2P::new(), &MandarinLexicon::new(), Lang::En);
        assert!(syl.is_empty());
        let e = demo_song_notes(song, &syl, 0.0).unwrap_err();
        assert!(e.contains("送别"), "{e}");
    }

    #[test]
    fn every_demo_song_reads_with_the_dictionaries_loaded_once() {
        let g = g2p().unwrap();
        let lex = zh().unwrap();
        for song in DEMO_SONGS {
            let syl = lyrics_in(song.lyrics, &g, &lex, Lang::En);
            let notes = demo_song_notes(song, &syl, 0.0).unwrap();
            assert_eq!(notes.len(), song.notes.len(), "{}", song.name);
        }
    }
}
