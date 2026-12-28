//! Turn a melody (`[midi, beats]`) into a species-tailored, sample-accurate [`CallPlan`] so any
//! non-human creature in [`super::CREATURES`] can sing in tune using its real FDTD vocal tract.
//!
//! Each note uses an explicit three-stage musical envelope (**Attack -> Sustained Pitch Plateau ->
//! Controlled Release**) so every melody note holds a steady pitch center (no premature inter-note
//! pitch sag) while preserving species-specific articulation:
//! - Cat: expressive "m-ee-aa-ow" feline glides with high-note body compensation and pair variation
//! - Wolf: clean howling register with partial re-articulation on repeated notes and smooth glides
//! - Songbird: pure periodic syrinx flute with OEC tracking, quick chirp attacks, and end trills
//! - Elephant: calibrated brassy flared-trunk valve (`lipPitch`, `mode=1.0` locked end-to-end)
//! - Elk: piercing biphonic mountain bugle (`whistlePitch` dominant + 4-octave-lower `roarPitch`)
//! - Frog: booming pitched gular-sac bass croaks with dynamic sac inflation
//! - Seal: pure underwater melodic whistle with delayed trill overlay on sustained notes
//! - Alligator: deep periodic sub-bass choir with crisp note pressure valleys

use super::types::{CallKey, CallPlan, CreatureDef, Curve, ParamRole};
use crate::math::{PI, clamp, js_max, js_min, ln, pow, sin, sqrt};

/// Telemetry `call` id reported while a creature is singing a custom melody.
pub const SONG_CALL_ID: &str = "__song__";

/// One note of a melody to sing on a creature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreatureNote {
    /// MIDI note number (60 = C4 = 261.63 Hz; <= 0 means a rest).
    pub midi: f64,
    /// Duration in beats (> 0).
    pub beats: f64,
}

/// Playback options for [`plan_creature_song`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreatureSongOpts {
    /// Tempo in beats per minute (clamped to `30..260`).
    pub bpm: f64,
    /// Optional semitone transposition applied on top of the species' natural singing octave.
    pub key_shift: f64,
}

impl Default for CreatureSongOpts {
    fn default() -> Self {
        Self { bpm: 100.0, key_shift: 0.0 }
    }
}

#[inline]
fn midi_to_hz(midi: f64) -> f64 {
    440.0 * pow(2.0, (midi - 69.0) / 12.0)
}

#[inline]
fn hz_to_midi(hz: f64) -> f64 {
    69.0 + 12.0 * ln(js_max(1e-6, hz) / 440.0) / ln(2.0)
}

#[derive(Clone, Copy)]
struct SpeciesSpec {
    pitch_key: &'static str,
    base_shift: f64,
    sweet_lo: f64,
    sweet_hi: f64,
    legato: bool,
    vib_cents: f64,
    vib_hz: f64,
}

fn species_spec(def: &CreatureDef) -> SpeciesSpec {
    match def.id {
        "cat" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: 12.0, // C5 = 523 Hz (feline meow soprano)
            sweet_lo: 280.0,
            sweet_hi: 1350.0,
            legato: false,
            vib_cents: 16.0,
            vib_hz: 5.5,
        },
        "wolf" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: 0.0, // C4 = 262 Hz (mournful canine howl)
            sweet_lo: 145.0,
            sweet_hi: 780.0,
            legato: true,
            vib_cents: 18.0,
            vib_hz: 4.8,
        },
        "songbird" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: 36.0, // C7 = 2093 Hz (canary/thrush flute)
            sweet_lo: 1250.0,
            sweet_hi: 5600.0,
            legato: false,
            vib_cents: 22.0,
            vib_hz: 18.0, // agile bird trill on sustained notes
        },
        "elephant" => SpeciesSpec {
            pitch_key: "lipPitch", // Flared brass-horn trunk valve (mode = 1.0)
            base_shift: 0.0,       // C4 = 262 Hz (bold brass horn)
            sweet_lo: 175.0,
            sweet_hi: 760.0,
            legato: false,
            vib_cents: 12.0,
            vib_hz: 4.8,
        },
        "elk" => SpeciesSpec {
            pitch_key: "whistlePitch",
            base_shift: 31.0, // G6 = 1568 Hz (clear piercing mountain bugle around 2.2 kHz sweet spot)
            sweet_lo: 1200.0,
            sweet_hi: 3400.0,
            legato: true,
            vib_cents: 18.0,
            vib_hz: 5.2,
        },
        "frog" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: -12.0, // C3 = 131 Hz (booming vocal-sac bass)
            sweet_lo: 68.0,
            sweet_hi: 340.0,
            legato: false,
            vib_cents: 10.0,
            vib_hz: 4.5,
        },
        "seal" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: 19.0, // G5 = 784 Hz (pure whistle register centered on 900 Hz default, above 650 Hz subharmonic band)
            sweet_lo: 740.0,
            sweet_hi: 2600.0,
            legato: true,
            vib_cents: 14.0,
            vib_hz: 5.2,
        },
        "alligator" => SpeciesSpec {
            pitch_key: "pitch",
            base_shift: -24.0, // C2 = 65.4 Hz (deep reptilian bass choir)
            sweet_lo: 34.0,
            sweet_hi: 116.0,
            legato: true,
            vib_cents: 10.0,
            vib_hz: 4.0,
        },
        _ => {
            let p = def.params.iter().find(|p| p.role == Some(ParamRole::Pitch)).unwrap_or(&def.params[0]);
            let mid_hz = sqrt(js_max(20.0, p.min) * js_max(40.0, p.max));
            let oct = ((hz_to_midi(mid_hz) - 64.0) / 12.0).round() * 12.0;
            SpeciesSpec {
                pitch_key: p.key,
                base_shift: oct,
                sweet_lo: p.min,
                sweet_hi: p.max,
                legato: false,
                vib_cents: 15.0,
                vib_hz: 5.2,
            }
        }
    }
}

/// Compensate species-specific aerodynamic / acoustic pitch loading so the radiated fundamental
/// lands tightly on concert pitch (calibrated against YIN measurements of the FDTD solver).
#[inline]
fn calibrate_pitch(species: &str, f: f64, p_min: f64, p_max: f64) -> f64 {
    let ratio = match species {
        // AsymTwoMassGlottis dp_pitch_couple & tract mass loading
        "cat" => 1.015,
        "wolf" => 0.946,
        // Songbird syrinx pressure-pull + trachea half-wave resonance pull centered near 2.9 kHz
        "songbird" => {
            let z = (f - 2900.0) / 480.0;
            1.050 + 0.048 * crate::math::exp(-0.5 * z * z)
        }
        // Elephant trunk_valve p_ref = 46 cmH2O
        "elephant" => 1.095,
        // Elk whistle acoustic pull by supraglottal pharynx
        "elk" => 0.985,
        // Bullfrog vocal-sac compliance mass loading
        "frog" => 1.055,
        // Seal whistle register
        "seal" => 1.012,
        // Alligator dp_pitch_couple compensation
        "alligator" => 0.938,
        _ => 1.0,
    };
    clamp(f * ratio, p_min, p_max)
}

/// Shift the whole melody so its span sits cleanly inside the creature's sweet spot (preserving
/// every melodic interval and contour); only fold individual notes if the melody's total span
/// exceeds the creature's entire singing range.
fn melody_frequencies(notes: &[CreatureNote], spec: SpeciesSpec, key_shift: f64, p_min: f64, p_max: f64) -> Vec<Option<f64>> {
    let lo = js_max(p_min, spec.sweet_lo);
    let hi = js_min(p_max, spec.sweet_hi);
    let mut min_m = f64::INFINITY;
    let mut max_m = f64::NEG_INFINITY;
    for n in notes {
        if n.midi.is_finite() && n.midi > 0.0 && n.beats > 0.0 {
            let m = n.midi + spec.base_shift + key_shift;
            if m < min_m {
                min_m = m;
            }
            if m > max_m {
                max_m = m;
            }
        }
    }
    if !min_m.is_finite() {
        return vec![None; notes.len()];
    }
    let lo_m = hz_to_midi(lo);
    let hi_m = hz_to_midi(hi);
    let mut global_shift = 0.0;
    while max_m + global_shift > hi_m && min_m + global_shift - 12.0 >= lo_m {
        global_shift -= 12.0;
    }
    while min_m + global_shift < lo_m && max_m + global_shift + 12.0 <= hi_m {
        global_shift += 12.0;
    }
    if (max_m - min_m) <= (hi_m - lo_m) {
        if max_m + global_shift > hi_m {
            global_shift -= (max_m + global_shift) - hi_m;
        } else if min_m + global_shift < lo_m {
            global_shift += lo_m - (min_m + global_shift);
        }
    }

    notes
        .iter()
        .map(|n| {
            if !n.midi.is_finite() || n.midi <= 0.0 || n.beats <= 0.0 {
                return None;
            }
            let mut f = midi_to_hz(n.midi + spec.base_shift + key_shift + global_shift);
            while f > hi && f * 0.5 >= lo {
                f *= 0.5;
            }
            while f < lo && f * 2.0 <= hi {
                f *= 2.0;
            }
            Some(clamp(f, p_min, p_max))
        })
        .collect()
}

/// Build a resolved, zero-runtime-allocation [`CallPlan`] that sings `notes` on `def`.
pub fn plan_creature_song(def: &CreatureDef, notes: &[CreatureNote], opts: CreatureSongOpts) -> CallPlan {
    let spec = species_spec(def);
    let p_idx = def.param_index(spec.pitch_key).unwrap_or(0);
    let p_def = &def.params[p_idx];
    let bpm = clamp(if opts.bpm.is_finite() { opts.bpm } else { 100.0 }, 30.0, 260.0);
    let key_shift = clamp(if opts.key_shift.is_finite() { opts.key_shift } else { 0.0 }, -24.0, 24.0);
    let beat_s = 60.0 / bpm;

    let raw_freqs = melody_frequencies(notes, spec, key_shift, p_def.min, p_def.max);
    let Some(first_raw) = raw_freqs.iter().copied().flatten().next() else {
        return CallPlan::default();
    };
    let first_f = calibrate_pitch(def.id, first_raw, p_def.min, p_def.max);

    // Normalized melody span [0..1] for register-aware loudness compensation
    let mut f_lo = f64::INFINITY;
    let mut f_hi = 0.0f64;
    for f in raw_freqs.iter().copied().flatten() {
        if f < f_lo {
            f_lo = f;
        }
        if f > f_hi {
            f_hi = f;
        }
    }
    let log_span = js_max(0.15, ln(js_max(1.0, f_hi) / js_max(1.0, f_lo)));

    let mut keys: Vec<CallKey> = Vec::with_capacity(notes.len() * 8 + 4);

    // 1. Silent pre-roll setup at t = 0.0 so mode switches settle completely before gate opens.
    let setup_t = 0.06;
    match def.id {
        "cat" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", clamp(first_f * 0.955, p_def.min, p_def.max)),
                ("vowel", 0.14),
                ("mouth", 0.12),
                ("purr", 0.0),
                ("hiss", 0.0),
                ("nasal", 0.62),
                ("pressure", 7.2),
            ]));
        }
        "wolf" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", clamp(first_f * 0.92, p_def.min, p_def.max)),
                ("mouth", 0.30),
                ("tongue", 0.16),
                ("rough", 0.02),
                ("nasal", 0.12),
                ("pressure", 11.0),
            ]));
        }
        "songbird" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", first_f),
                ("voices", 0.0),
                ("interval", 0.0),
                ("drive", 0.18),
                ("tension", 0.48),
                ("purity", 0.94),
                ("gape", 0.34),
                ("pressure", 0.85),
            ]));
        }
        "elephant" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("mode", 1.0),
                ("trunk", 1.0),
                ("lipPitch", first_f),
                ("chaos", 0.08),
                ("pressure", 18.0),
            ]));
        }
        "elk" => {
            let roar_f = clamp(first_raw / 16.0, 60.0, 210.0);
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("whistlePitch", first_f),
                ("roarPitch", roar_f),
                ("whistleMix", 0.95),
                ("stretch", 0.28),
                ("mouth", 0.56),
                ("pressure", 16.0),
            ]));
        }
        "frog" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", first_f),
                ("sac", 0.48),
                ("croak", 0.56),
                ("mouth", 0.01),
                ("pressure", 12.0),
            ]));
        }
        "seal" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", first_f),
                ("pulseRate", 15.0),
                ("pulse", 0.06),
                ("duty", 0.66),
                ("bright", 0.44),
                ("rough", 0.015),
                ("mouth", 0.32),
                ("pressure", 8.5),
            ]));
        }
        "alligator" => {
            keys.push(CallKey::new(0.0, &[
                ("gate", 0.0),
                ("pitch", first_f),
                ("chaos", 0.09),
                ("hiss", 0.0),
                ("mouth", 0.22),
                ("nostrils", 0.62),
                ("pressure", 14.0),
            ]));
        }
        _ => {
            keys.push(CallKey::new(0.0, &[("gate", 0.0), (spec.pitch_key, first_f)]));
        }
    }

    // 2. Emit musical note gestures with explicit Attack -> Sustain Plateau -> Release anchors
    let mut t = setup_t;
    let mut prev_raw: Option<f64> = None;
    let mut prev_dur = 0.0;
    let mut phrase_start = true;
    let mut note_idx = 0usize;

    for (i, note) in notes.iter().enumerate() {
        let dur = js_max(0.06, note.beats * beat_s);
        let Some(f_raw) = raw_freqs[i] else {
            keys.push(CallKey::new(t, &[("gate", 0.0)]));
            t += dur;
            prev_raw = None;
            phrase_start = true;
            continue;
        };

        let f = calibrate_pitch(def.id, f_raw, p_def.min, p_def.max);
        let next_raw = raw_freqs.get(i + 1).copied().flatten();
        let next_same = next_raw.is_some_and(|nf| (nf - f_raw).abs() / f_raw < 0.012);
        let prev_same = prev_raw.is_some_and(|pf| (pf - f_raw).abs() / f_raw < 0.012);
        let long_note = note.beats >= 1.75 || dur >= 0.95;
        let is_last = next_raw.is_none();

        // Explicit note separation: every repeated note & phrase ending gets a crisp breath valley
        let gap = if is_last {
            js_min(0.09, dur * 0.16)
        } else if next_same {
            clamp(dur * 0.15, 0.055, 0.095)
        } else if long_note {
            clamp(dur * 0.14, 0.065, 0.14)
        } else if !spec.legato {
            clamp(dur * 0.15, 0.045, 0.090)
        } else {
            // Legato species: small 30 ms dip keeps changing notes clearly articulated
            clamp(dur * 0.05, 0.025, 0.040)
        };

        let active = js_max(0.05, dur - gap);
        let t_end = t + active;
        let legato_in = spec.legato && !phrase_start && !prev_same && prev_raw.is_some() && prev_dur < 0.95;
        // Subtle natural accent alternation on repeated pairs so phrasing never feels mechanical
        let pair_mod = if prev_same { 0.93 } else { 1.0 };
        let accent = (if phrase_start || long_note { 1.0 } else if note_idx % 2 == 0 { 0.96 } else { 0.91 }) * pair_mod;
        let reg_u = clamp(ln(js_max(1.0, f_raw) / js_max(1.0, f_lo)) / log_span, 0.0, 1.0);

        match def.id {
            "cat" => {
                // Restored v1's 4.5/5 continuous feline meow contour (brief nasal "m" scoop ->
                // bright open vowel -> smooth continuous glide into rounded "ow"), with gentle
                // high-note pressure support so sustained notes never turn harsh or overly nasal.
                let atk = js_min(0.055, active * 0.22);
                let mid = t + active * 0.58;
                let v_open = 0.36 + 0.22 * ((note_idx % 3) as f64 / 2.0);
                let scoop = clamp(f * if phrase_start { 0.91 } else { 0.945 }, p_def.min, p_def.max);
                let p_peak = (10.8 + 1.8 * accent) * (1.0 + 0.08 * reg_u);
                keys.push(CallKey::new(t, &[
                    ("gate", 0.55 * accent),
                    ("pitch", scoop),
                    ("vowel", 0.14),
                    ("mouth", 0.16),
                    ("nasal", 0.62),
                    ("pressure", 8.2),
                ]).curve(Curve::Step));
                keys.push(CallKey::new(t + atk, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("vowel", v_open),
                    ("mouth", 0.78 + 0.14 * accent),
                    ("nasal", 0.10),
                    ("pressure", p_peak),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t + atk, mid, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_end, &[
                    ("gate", 0.68 * accent),
                    ("pitch", clamp(f * if is_last { 0.96 } else { 0.985 }, p_def.min, p_def.max)),
                    ("vowel", 0.74),
                    ("mouth", 0.28),
                    ("nasal", 0.34),
                    ("pressure", 7.8),
                ]).curve(Curve::Exp));
            }
            "wolf" => {
                // Clean, mournful howling lead: steady harmonic sustain plateau, crisp repeated-note
                // re-articulation, smooth 55ms howl glides between changing pitches.
                let atk = js_min(if legato_in { 0.055 } else { 0.070 }, active * 0.22);
                let rel = js_min(0.085, active * 0.20);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let p_sustain = (15.8 + 2.4 * (1.0 - reg_u)) * (0.94 + 0.08 * accent);
                let m_sustain = 0.42 + 0.16 * reg_u;
                let tg_sustain = 0.20 + 0.14 * reg_u;

                if legato_in {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.66 * accent),
                        ("mouth", m_sustain * 0.85),
                        ("rough", 0.02),
                        ("pressure", p_sustain * 0.82),
                    ]).curve(Curve::Lin));
                } else {
                    let scoop = clamp(f * if phrase_start { 0.93 } else { 0.965 }, p_def.min, p_def.max);
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.48 * accent),
                        ("pitch", scoop),
                        ("mouth", 0.30),
                        ("tongue", 0.16),
                        ("rough", 0.04),
                        ("pressure", 12.0),
                    ]).curve(Curve::Step));
                }
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("mouth", m_sustain),
                    ("tongue", tg_sustain),
                    ("rough", 0.015),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                // Sustain plateau anchor (prevents premature glide into next note!)
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.94 * accent),
                    ("pitch", f),
                    ("mouth", m_sustain),
                    ("tongue", tg_sustain),
                    ("rough", 0.015),
                    ("pressure", p_sustain * 0.96),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", if next_same || long_note || is_last { 0.42 * accent } else { 0.72 * accent }),
                    ("pitch", clamp(f * if is_last { 0.96 } else { 1.0 }, p_def.min, p_def.max)),
                    ("mouth", m_sustain * 0.78),
                    ("rough", if is_last { 0.05 } else { 0.02 }),
                    ("pressure", p_sustain * 0.72),
                ]).curve(Curve::Exp));
            }
            "songbird" => {
                // Crystal-clear periodic syrinx flute: quick chirp onset -> steady tonal sustain ->
                // agile canary trill on held notes -> crisp separation.
                let atk = js_min(0.025, active * 0.14);
                let rel = js_min(0.055, active * 0.16);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let chirp = clamp(f * 0.945, p_def.min, p_def.max);
                let p_sustain = (1.12 + 0.18 * (1.0 - reg_u)) * (0.94 + 0.08 * accent);
                let gape_s = 0.50 + 0.24 * reg_u;

                keys.push(CallKey::new(t, &[
                    ("gate", 0.55 * accent),
                    ("pitch", chirp),
                    ("drive", 0.18),
                    ("gape", 0.34),
                    ("pressure", 0.90),
                ]).curve(Curve::Step));
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("drive", 0.18),
                    ("gape", gape_s),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.95 * accent),
                    ("pitch", f),
                    ("gape", gape_s),
                    ("pressure", p_sustain * 0.96),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", 0.45 * accent),
                    ("pitch", f),
                    ("gape", 0.32),
                    ("pressure", 0.75),
                ]).curve(Curve::Lin));
            }
            "elephant" => {
                // Stable brass-horn trunk melodies on `lipPitch` (mode=1.0 locked, low sustain chaos,
                // sustained plateau pressure so every note rings clearly in tune!).
                let atk = js_min(0.060, active * 0.22);
                let rel = js_min(0.085, active * 0.20);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let scoop = clamp(f * 0.935, p_def.min, p_def.max);
                let p_sustain = (26.5 + 3.0 * (1.0 - reg_u)) * (0.95 + 0.07 * accent);

                keys.push(CallKey::new(t, &[
                    ("gate", 0.55 * accent),
                    ("mode", 1.0),
                    ("trunk", 1.0),
                    ("lipPitch", scoop),
                    ("chaos", 0.12),
                    ("pressure", p_sustain * 0.85),
                ]).curve(Curve::Step));
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("mode", 1.0),
                    ("trunk", 1.0),
                    ("lipPitch", f),
                    ("chaos", 0.06),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "lipPitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.92 * accent),
                    ("mode", 1.0),
                    ("trunk", 1.0),
                    ("lipPitch", f),
                    ("chaos", 0.07),
                    ("pressure", p_sustain * 0.92),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", 0.45 * accent),
                    ("mode", 1.0),
                    ("trunk", 1.0),
                    ("lipPitch", clamp(f * if is_last { 0.95 } else { 1.0 }, p_def.min, p_def.max)),
                    ("chaos", if is_last { 0.18 } else { 0.08 }),
                    ("pressure", 19.0),
                ]).curve(Curve::Exp));
            }
            "elk" => {
                // Piercing mountain bugle (whistleMix=0.95 keeps low throat roar 12+ dB below bugle),
                // moderate larynx stretch tracking pitch without locking onto the 1.2 kHz pharynx mode.
                let roar_f = clamp(f_raw / 16.0, 60.0, 210.0);
                let stretch = 0.16 + 0.24 * (1.0 - reg_u);
                let atk = js_min(if legato_in { 0.055 } else { 0.070 }, active * 0.22);
                let rel = js_min(0.080, active * 0.20);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let p_sustain = (21.5 + 3.0 * (1.0 - reg_u)) * (0.94 + 0.08 * accent);
                let m_sustain = 0.62 + 0.24 * reg_u;

                if legato_in {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.70 * accent),
                        ("mouth", m_sustain * 0.88),
                        ("pressure", p_sustain * 0.84),
                    ]).curve(Curve::Lin));
                } else {
                    let scoop = clamp(f * if phrase_start { 0.935 } else { 0.975 }, p_def.min, p_def.max);
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.52 * accent),
                        ("whistlePitch", scoop),
                        ("roarPitch", roar_f),
                        ("whistleMix", 0.88),
                        ("stretch", stretch),
                        ("mouth", 0.50),
                        ("pressure", 17.5),
                    ]).curve(Curve::Step));
                }
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("whistlePitch", f),
                    ("roarPitch", roar_f),
                    ("whistleMix", 0.96),
                    ("stretch", stretch),
                    ("mouth", m_sustain),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "whistlePitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.94 * accent),
                    ("whistlePitch", f),
                    ("roarPitch", roar_f),
                    ("whistleMix", 0.96),
                    ("stretch", stretch),
                    ("mouth", m_sustain),
                    ("pressure", p_sustain * 0.96),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", if next_same || long_note || is_last { 0.44 * accent } else { 0.74 * accent }),
                    ("whistlePitch", clamp(f * if is_last { 0.96 } else { 1.0 }, p_def.min, p_def.max)),
                    ("mouth", 0.48),
                    ("pressure", p_sustain * 0.72),
                ]).curve(Curve::Exp));
            }
            "frog" => {
                // Deep booming gular-sac bass croaks with crisp rhythmic spacing and dynamic sac inflation.
                let atk = js_min(0.036, active * 0.18);
                let rel = js_min(0.080, active * 0.22);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let p_sustain = (17.5 + 3.0 * (1.0 - reg_u)) * (0.94 + 0.08 * accent);
                let sac_peak = clamp(0.84 + 0.12 * accent, 0.76, 0.96);

                keys.push(CallKey::new(t, &[
                    ("gate", 0.52 * accent),
                    ("pitch", clamp(f * 0.975, p_def.min, p_def.max)),
                    ("sac", 0.52),
                    ("croak", 0.58),
                    ("mouth", 0.01),
                    ("pressure", 14.5),
                ]).curve(Curve::Step));
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("sac", sac_peak),
                    ("croak", 0.56),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.94 * accent),
                    ("pitch", f),
                    ("sac", sac_peak),
                    ("croak", 0.56),
                    ("pressure", p_sustain * 0.95),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", 0.48 * accent),
                    ("pitch", clamp(f * if is_last { 0.96 } else { 0.99 }, p_def.min, p_def.max)),
                    ("sac", 0.58),
                    ("pressure", 12.5),
                ]).curve(Curve::Exp));
            }
            "seal" => {
                // Pure eerie underwater whistle across the full octave (kept out of period-doubling
                // via moderate bright=0.42..0.54, rough=0.015), with delayed underwater trill on long notes.
                let atk = js_min(if legato_in { 0.048 } else { 0.045 }, active * 0.20);
                let rel = js_min(0.075, active * 0.18);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let p_sustain = (10.5 + 1.8 * reg_u) * (0.94 + 0.08 * accent);
                let bright_s = 0.42 + 0.12 * reg_u;
                let m_sustain = 0.30 + 0.16 * reg_u;

                if legato_in {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.72 * accent),
                        ("pulse", 0.06),
                        ("pressure", p_sustain * 0.86),
                    ]).curve(Curve::Lin));
                } else {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.52 * accent),
                        ("pitch", f),
                        ("pulse", 0.05),
                        ("bright", bright_s),
                        ("rough", 0.015),
                        ("mouth", 0.26),
                        ("pressure", p_sustain * 0.82),
                    ]).curve(Curve::Step));
                }
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("pulse", 0.06),
                    ("pulseRate", 15.0 + 4.0 * reg_u),
                    ("bright", bright_s),
                    ("rough", 0.015),
                    ("mouth", m_sustain),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                // Delayed expressive underwater trill on long notes (> 0.6s)
                if active >= 0.60 {
                    let t_trill = t_peak + 0.22;
                    if t_trill < t_hold - 0.05 {
                        keys.push(CallKey::new(t_trill, &[("pulse", 0.08)]).curve(Curve::Lin));
                        keys.push(CallKey::new(t_hold, &[
                            ("gate", 0.94 * accent),
                            ("pitch", f),
                            ("pulse", 0.26),
                            ("pressure", p_sustain * 0.96),
                        ]).curve(Curve::Exp));
                    } else {
                        keys.push(CallKey::new(t_hold, &[
                            ("gate", 0.94 * accent),
                            ("pitch", f),
                            ("pulse", 0.10),
                            ("pressure", p_sustain * 0.96),
                        ]).curve(Curve::Exp));
                    }
                } else {
                    keys.push(CallKey::new(t_hold, &[
                        ("gate", 0.94 * accent),
                        ("pitch", f),
                        ("pulse", 0.08),
                        ("pressure", p_sustain * 0.96),
                    ]).curve(Curve::Exp));
                }
                keys.push(CallKey::new(t_end, &[
                    ("gate", if next_same || long_note || is_last { 0.44 * accent } else { 0.74 * accent }),
                    ("pitch", f),
                    ("pulse", if is_last { 0.30 } else { 0.08 }),
                    ("pressure", p_sustain * 0.76),
                ]).curve(Curve::Lin));
            }
            "alligator" => {
                // Massive pitched reptilian bass choir: low sustained chaos (0.08) + wider mouth (0.28..0.44)
                // projects clear 2nd/3rd harmonics above the 230 Hz chest mode, with crisp note valleys.
                let atk = js_min(if legato_in { 0.060 } else { 0.065 }, active * 0.22);
                let rel = js_min(0.085, active * 0.20);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - rel);
                let p_sustain = (21.0 + 3.5 * (1.0 - reg_u)) * (0.94 + 0.08 * accent);
                let m_sustain = 0.26 + 0.18 * reg_u;

                if legato_in {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.62 * accent),
                        ("chaos", 0.14),
                        ("mouth", m_sustain * 0.75),
                        ("pressure", p_sustain * 0.78),
                    ]).curve(Curve::Lin));
                } else {
                    keys.push(CallKey::new(t, &[
                        ("gate", 0.48 * accent),
                        ("pitch", f),
                        ("chaos", 0.16),
                        ("mouth", 0.20),
                        ("pressure", 16.5),
                    ]).curve(Curve::Step));
                }
                keys.push(CallKey::new(t_peak, &[
                    ("gate", accent),
                    ("pitch", f),
                    ("chaos", 0.08),
                    ("mouth", m_sustain),
                    ("pressure", p_sustain),
                ]).curve(Curve::Exp));
                emit_vibrato(&mut keys, "pitch", f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[
                    ("gate", 0.94 * accent),
                    ("pitch", f),
                    ("chaos", 0.08),
                    ("mouth", m_sustain),
                    ("pressure", p_sustain * 0.95),
                ]).curve(Curve::Exp));
                keys.push(CallKey::new(t_end, &[
                    ("gate", if next_same || long_note || is_last { 0.36 * accent } else { 0.65 * accent }),
                    ("pitch", clamp(f * if is_last { 0.96 } else { 1.0 }, p_def.min, p_def.max)),
                    ("chaos", if is_last { 0.22 } else { 0.10 }),
                    ("mouth", 0.18),
                    ("pressure", p_sustain * 0.68),
                ]).curve(Curve::Exp));
            }
            _ => {
                let atk = js_min(0.04, active * 0.2);
                let t_peak = t + atk;
                let t_hold = js_max(t_peak + 0.02, t_end - 0.06);
                keys.push(CallKey::new(t, &[("gate", 0.5 * accent), (spec.pitch_key, f)]).curve(Curve::Step));
                keys.push(CallKey::new(t_peak, &[("gate", accent), (spec.pitch_key, f)]).curve(Curve::Exp));
                emit_vibrato(&mut keys, spec.pitch_key, f, t_peak, t_hold, active, spec, p_def.min, p_def.max);
                keys.push(CallKey::new(t_hold, &[("gate", 0.94 * accent), (spec.pitch_key, f)]).curve(Curve::Exp));
            }
        }

        if gap > 0.0 {
            let off_t = t_end + js_min(0.018, gap * 0.35);
            let dip_gate = if spec.legato && !next_same && !long_note && !is_last { 0.45 } else { 0.0 };
            keys.push(CallKey::new(off_t, &[("gate", dip_gate)]).curve(Curve::Lin));
        }

        prev_raw = Some(f_raw);
        prev_dur = dur;
        phrase_start = long_note || is_last;
        note_idx += 1;
        t += dur;
    }

    // 3. Clean silent tail holding species mode params until gate fully decays (no end_call pop!)
    keys.push(CallKey::new(t + 0.02, &[("gate", 0.0)]).curve(Curve::Lin));
    match def.id {
        "elephant" => keys.push(CallKey::new(t + 0.24, &[("gate", 0.0), ("mode", 1.0), ("trunk", 1.0)])),
        "cat" => keys.push(CallKey::new(t + 0.20, &[("gate", 0.0), ("purr", 0.0), ("hiss", 0.0)])),
        "alligator" => keys.push(CallKey::new(t + 0.20, &[("gate", 0.0), ("hiss", 0.0)])),
        _ => keys.push(CallKey::new(t + 0.16, &[("gate", 0.0)])),
    }

    CallPlan::from_keys(&keys, &def.params, &def.events)
}

/// Add subtle sinusoidal pitch vibrato keyframes inside `[t_peak + onset_delay, t_hold]`.
#[allow(clippy::too_many_arguments)]
fn emit_vibrato(
    keys: &mut Vec<CallKey>,
    pitch_key: &'static str,
    f: f64,
    t_peak: f64,
    t_hold: f64,
    active_dur: f64,
    spec: SpeciesSpec,
    p_min: f64,
    p_max: f64,
) {
    if active_dur < 0.55 || spec.vib_cents <= 0.0 {
        return;
    }
    let onset_delay = 0.20;
    let v_start = t_peak + onset_delay;
    if v_start + 0.12 >= t_hold {
        return;
    }
    let step = 0.25 / js_max(2.0, spec.vib_hz);
    let mut tv = v_start;
    let mut k = 1usize;
    while tv < t_hold - 0.02 {
        let ramp = clamp((tv - v_start) / 0.18, 0.0, 1.0);
        let cents = spec.vib_cents * ramp * sin(0.5 * PI * k as f64);
        let fv = clamp(f * pow(2.0, cents / 1200.0), p_min, p_max);
        keys.push(CallKey::new(tv, &[(pitch_key, fv)]).curve(Curve::Exp));
        tv += step;
        k += 1;
    }
}
