//! The creature voice's real-time contract: once warm, rendering, control steps, parameter and
//! gate changes, call playback and telemetry allocate nothing.
use chimera::creatures::{CREATURES, CreatureVoice};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs() -> usize {
    ALLOCS.with(|c| c.get())
}

#[test]
fn creature_voice_is_send() {
    fn send<T: Send>() {}
    send::<CreatureVoice>();
}

#[test]
fn warm_creature_voice_does_not_allocate() {
    chimera::creatures::init();
    for def in CREATURES.iter() {
        for fs in [48000.0, 96000.0] {
            let mut v = CreatureVoice::new(def, fs, &[(0, def.params[0].default)]);
            let mut tel = v.new_telemetry();
            let mut buf = vec![0.0f32; 4096];
            // warm: one render, a call, a telemetry read
            v.render(&mut buf[..256]);
            v.play_call(0, None, 1.0);
            v.render(&mut buf[..256]);
            v.telemetry(&mut tel);
            let probe = allocs();
            drop(std::hint::black_box(vec![1u8; 16]));
            assert!(allocs() > probe, "the counting allocator counts");
            let before = allocs();
            v.set_gate(1.0);
            for (ci, _) in def.calls.iter().enumerate() {
                v.play_call(ci, Some(def.params[0].default * 1.3), 0.8);
                v.render(&mut buf[..1000]);
                v.set_params(&[(0, def.params[0].max), (def.params.len() - 1, def.params[def.params.len() - 1].min)]);
                v.render(&mut buf[..77]);
                v.telemetry(&mut tel);
                v.stop_call();
                v.render(&mut buf);
            }
            v.play_call_id(def.calls[0].id, None, 1.0);
            v.render(&mut buf);
            v.set_gate(0.0);
            v.render(&mut buf);
            v.telemetry(&mut tel);
            assert_eq!(allocs() - before, 0, "{} at {fs} Hz allocated on the audio path", def.id);
        }
    }
}

#[test]
fn every_call_key_resolves() {
    use chimera::creatures::types::CallTarget;
    for def in CREATURES.iter() {
        for c in &def.calls {
            for k in &c.plan.keys {
                for (t, _) in &k.v {
                    assert!(!matches!(t, CallTarget::Unknown | CallTarget::Event(None)), "{}/{}: unresolved key", def.id, c.id);
                }
            }
        }
    }
}

#[test]
fn warm_creature_voice_with_bio_cavity_does_not_allocate() {
    use chimera::creatures::BioCavityWeights;
    use flate2::read::GzDecoder;
    use std::io::Read;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/data/bio-cavity.chbc.gz");
    if !path.is_file() {
        return;
    }
    let gz = std::fs::read(&path).expect("read bio-cavity.chbc.gz");
    let mut raw = Vec::new();
    GzDecoder::new(&gz[..]).read_to_end(&mut raw).expect("gunzip bio-cavity");
    let weights = BioCavityWeights::from_bytes(&raw).expect("parse CHBC0001");

    chimera::creatures::init();
    for def in CREATURES.iter() {
        let mut v = CreatureVoice::new(def, 48000.0, &[(0, def.params[0].default)]);
        v.set_bio_cavity_weights(Some(weights.clone()));
        let mut tel = v.new_telemetry();
        let mut buf = vec![0.0f32; 4096];
        v.play_call(0, None, 1.0);
        v.render(&mut buf[..1024]);
        v.telemetry(&mut tel);
        let before = allocs();
        v.set_gate(1.0);
        v.render(&mut buf);
        v.set_params(&[(0, def.params[0].max)]);
        v.render(&mut buf[..512]);
        v.telemetry(&mut tel);
        v.stop_call();
        v.set_gate(0.0);
        v.render(&mut buf);
        assert_eq!(allocs() - before, 0, "{} with Bio-Cavity allocated on the audio path", def.id);
    }
}

#[test]
fn all_creatures_sing_zero_alloc_pitch_tracked_and_block_invariant() {
    use chimera::creatures::{CreatureNote, CreatureSongOpts, SONG_CALL_ID};

    chimera::creatures::init();
    // Ascending arpeggio + sustained note + rest + high note
    let melody = [
        CreatureNote { midi: 60.0, beats: 0.75 },
        CreatureNote { midi: 64.0, beats: 0.75 },
        CreatureNote { midi: 67.0, beats: 1.5 },
        CreatureNote { midi: 0.0, beats: 0.25 },
        CreatureNote { midi: 72.0, beats: 1.0 },
    ];
    let opts = CreatureSongOpts { bpm: 120.0, key_shift: 0.0 };

    for def in CREATURES.iter() {
        let pitch_key = match def.id {
            "elephant" => "lipPitch",
            "elk" => "whistlePitch",
            _ => "pitch",
        };
        let p_idx = def.param_index(pitch_key).unwrap();

        // 1. Render at 48 kHz with zero allocations once the song is started
        let mut v = CreatureVoice::new(def, 48000.0, &[]);
        let mut tel = v.new_telemetry();
        let mut buf = vec![0.0f32; 48000 * 3];
        assert!(v.play_song(&melody, opts), "{} failed to plan song", def.id);
        assert_eq!(v.active_call(), Some(SONG_CALL_ID));

        let before = allocs();
        // Sample pitch parameter midway through C4 (t≈0.25s), E4 (t≈0.62s), G4 (t≈1.10s), C5 (t≈2.05s)
        let mut pitch_at = [0.0f64; 4];
        let probe_times = [0.25, 0.62, 1.10, 2.05];
        let mut next_probe = 0usize;
        let mut pos = 0usize;
        while pos < buf.len() {
            let end = (pos + 128).min(buf.len());
            v.render(&mut buf[pos..end]);
            pos = end;
            let t = pos as f64 / 48000.0;
            if next_probe < probe_times.len() && t >= probe_times[next_probe] {
                v.telemetry(&mut tel);
                assert_eq!(tel.call, Some(SONG_CALL_ID), "{} dropped song early at {t}s", def.id);
                pitch_at[next_probe] = v.values()[p_idx];
                next_probe += 1;
            }
        }
        // Song finishes cleanly within 3s and restores performer state without allocating
        v.telemetry(&mut tel);
        assert_eq!(tel.call, None, "{} song did not finish", def.id);
        assert_eq!(allocs() - before, 0, "{} singing allocated during render/telemetry", def.id);

        // Verify ascending melody pitches tracked monotonically upward
        assert!(
            pitch_at[1] > pitch_at[0] * 1.15 && pitch_at[2] > pitch_at[1] * 1.10 && pitch_at[3] > pitch_at[2] * 1.20,
            "{}: expected ascending pitches, got {:?}",
            def.id,
            pitch_at
        );

        // Verify finite, audible waveform
        assert!(buf.iter().all(|x| x.is_finite()), "{} produced non-finite singing samples", def.id);
        let rms = (buf.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / buf.len() as f64).sqrt();
        assert!(rms > 0.005, "{} singing too quiet (rms={rms})", def.id);

        // 2. Block-size invariance (128 vs 37)
        let mut v_alt = CreatureVoice::new(def, 48000.0, &[]);
        v_alt.play_song(&melody, opts);
        let mut buf_alt = vec![0.0f32; 48000];
        for chunk in buf_alt.chunks_mut(37) {
            v_alt.render(chunk);
        }
        assert_eq!(&buf[..buf_alt.len()], &buf_alt[..], "{} singing depended on block size", def.id);

        // 3. Stability at 16 kHz (Bluetooth headset) & 96 kHz
        for fs in [16000.0, 96000.0] {
            let mut v_fs = CreatureVoice::new(def, fs, &[]);
            v_fs.play_song(&melody[..2], opts);
            let mut out_fs = vec![0.0f32; (fs * 0.5) as usize];
            v_fs.render(&mut out_fs);
            assert!(out_fs.iter().all(|x| x.is_finite()), "{} non-finite singing at {fs} Hz", def.id);
        }
    }
}

#[test]
fn creature_body_profile_and_custom_call_contract() {
    use chimera::creatures::types::{CallPlan, Curve, CustomCallKey};
    use chimera::creatures::voice::CUSTOM_CALL_ID;
    use chimera::creatures::{CreatureBodyProfile, creature_by_id};
    use std::collections::BTreeMap;

    chimera::creatures::init();

    // 1. Default body profile must be 100% bit-identical to untouched CreatureVoice
    for id in ["wolf", "cat", "songbird"] {
        let def = creature_by_id(id).unwrap();
        let mut a = CreatureVoice::new(def, 48000.0, &[]);
        let mut b = CreatureVoice::new(def, 48000.0, &[]);
        b.set_body_profile(CreatureBodyProfile::default());
        a.play_call(0, None, 1.0);
        b.play_call(0, None, 1.0);
        let mut out_a = vec![0.0f32; 4800];
        let mut out_b = vec![0.0f32; 4800];
        a.render(&mut out_a);
        b.render(&mut out_b);
        assert_eq!(out_a, out_b, "{id}: default CreatureBodyProfile diverged from baseline");
    }

    // 2. Non-default profile holds across 16, 48, 96 kHz with zero audio-thread allocation and block-size invariance
    let profile = CreatureBodyProfile {
        tract_scale: 0.62,
        pitch_scale: 1.28,
        brightness_db: 3.0,
        roughness_bias: 0.18,
        eq_gains_db: [-2.0, 1.5, 2.5, -1.0, 2.0, 1.0],
    };
    for id in ["wolf", "cat", "songbird"] {
        let def = creature_by_id(id).unwrap();
        let p_def = def.params[0].default;
        let keys = vec![
            CustomCallKey {
                t: 0.0,
                v: BTreeMap::from([("gate".into(), 0.0), ("pitch".into(), p_def * 0.85)]),
                curve: None,
            },
            CustomCallKey {
                t: 0.08,
                v: BTreeMap::from([("gate".into(), 0.95), ("pitch".into(), p_def * 1.15)]),
                curve: Some(Curve::Exp),
            },
            CustomCallKey {
                t: 0.24,
                v: BTreeMap::from([("gate".into(), 0.0), ("pitch".into(), p_def * 0.80)]),
                curve: Some(Curve::Exp),
            },
        ];
        let plan = CallPlan::from_custom_keys(&keys, &def.params, &def.events);
        assert_eq!(plan.keys.len(), 3);

        for fs in [16000.0, 48000.0, 96000.0] {
            let mut v = CreatureVoice::new(def, fs, &[]);
            v.set_body_profile(profile);
            v.play_custom_call(plan.clone(), Some(p_def), Some(p_def * 1.25), 0.9);
            assert_eq!(v.active_call(), Some(CUSTOM_CALL_ID));

            let mut buf = vec![0.0f32; 4096];
            let mut tel = v.new_telemetry();
            v.render(&mut buf[..128]);
            v.telemetry(&mut tel);
            let before = allocs();
            v.set_body_profile(profile);
            v.render(&mut buf);
            v.telemetry(&mut tel);
            assert_eq!(allocs() - before, 0, "{id} at {fs} Hz allocated with body profile + custom call");
            assert!(buf.iter().all(|s| s.is_finite()), "{id} at {fs} Hz produced non-finite samples");
            let peak = buf.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(peak > 1e-4 && peak <= 1.05, "{id} at {fs} Hz unexpected peak {peak}");
        }

        // Block-size invariance at 48 kHz
        let mut v1 = CreatureVoice::new(def, 48000.0, &[]);
        let mut v2 = CreatureVoice::new(def, 48000.0, &[]);
        v1.set_body_profile(profile);
        v2.set_body_profile(profile);
        v1.play_custom_call(plan.clone(), Some(p_def), None, 1.0);
        v2.play_custom_call(plan, Some(p_def), None, 1.0);
        let mut b1 = vec![0.0f32; 2048];
        let mut b2 = vec![0.0f32; 2048];
        v1.render(&mut b1);
        for chunk in b2.chunks_mut(73) {
            v2.render(chunk);
        }
        assert_eq!(b1, b2, "{id}: block-size invariance failed with body profile + custom call");
    }
}
