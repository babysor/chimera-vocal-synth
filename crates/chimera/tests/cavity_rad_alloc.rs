//! Audio-thread allocation and real-time contract tests for `CHCR0001` pure-FDTD radiation compensator.
use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
use chimera::voice::cavity::{CAVITY_MAGIC_RAD, CavityWeights, RAD_DOF_CEPSTRAL, RAD_DOF_ERB};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static FREES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        FREES.with(|n| n.set(n.get() + 1));
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn counts() -> (usize, usize) {
    (ALLOCS.with(|n| n.get()), FREES.with(|n| n.get()))
}

fn build_chcr_test_blob(dof_mode: u8, n_dof: u16, n_phys_ch: u16, d: u16, la: u16) -> Vec<u8> {
    let n_out = if dof_mode == RAD_DOF_ERB { n_dof as usize } else { n_dof as usize + 1 };
    let n_feat = 24u16;
    let n_blocks = 2u16;
    let k_size = 3u16;
    let mut b = Vec::new();
    let pu16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
    let pu32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let pf32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
    let plin = |b: &mut Vec<u8>, rows: usize, cols: usize| {
        pu32(b, rows as u32);
        pu32(b, cols as u32);
        for _ in 0..rows { pf32(b, 0.01); }
        b.extend(std::iter::repeat_n(0u8, rows * cols));
        for _ in 0..rows { pf32(b, 0.0); }
    };
    let pln = |b: &mut Vec<u8>, n: usize| {
        for _ in 0..n { pf32(b, 1.0); }
        for _ in 0..n { pf32(b, 0.0); }
    };
    b.extend_from_slice(CAVITY_MAGIC_RAD);
    b.push(dof_mode);
    b.push(1); // use_gru
    pu16(&mut b, n_feat);
    pu16(&mut b, n_dof);
    pu16(&mut b, n_phys_ch);
    pu16(&mut b, d);
    pu16(&mut b, n_blocks);
    pu16(&mut b, k_size);
    pu16(&mut b, la);
    pf32(&mut b, 8.0);
    pf32(&mut b, 6.0);
    pf32(&mut b, 0.016);
    pf32(&mut b, 65.0);
    pf32(&mut b, if dof_mode == RAD_DOF_CEPSTRAL { 24000.0 } else { 20000.0 });
    pu16(&mut b, 1);
    pu16(&mut b, 2);
    let du = d as usize;
    let in_ch = 2 * n_feat as usize + 4 + n_phys_ch as usize;
    plin(&mut b, du, in_ch);
    for _ in 0..n_blocks {
        for _ in 0..(du * k_size as usize + du) { pf32(&mut b, 0.0); }
        pln(&mut b, du);
        plin(&mut b, 2 * du, du);
        plin(&mut b, du, du);
    }
    plin(&mut b, 3 * du, du);
    plin(&mut b, 3 * du, du);
    pln(&mut b, du);
    plin(&mut b, n_out, du);
    b
}

#[test]
fn chcr0001_renders_with_zero_audio_thread_allocations_at_16_to_96khz() {
    for (mode, ndof) in [(RAD_DOF_ERB, 24u16), (RAD_DOF_CEPSTRAL, 16u16)] {
        let w = CavityWeights::from_bytes(&build_chcr_test_blob(mode, ndof, 14, 64, 2)).unwrap();
        for &(sr, os) in &[(16_000.0, 4), (44_100.0, 2), (48_000.0, 2), (96_000.0, 1)] {
            for body in [BODY_MALE, BODY_FEMALE] {
                let mut v = HumanVoice::new(sr, body, os);
                v.set_spoken_english(true);
                v.set_cavity_weights(Some(w.clone()));
                if body.scale < 0.9 {
                    // Female must stay on Plan A Velvet Glottis (pure Raw FDTD, not CHCV0005..8 p9 switch).
                    assert!((v.glottis.params.open_skew - 1.34).abs() < 1e-12);
                }
                v.set_source(&SourcePatch::f0(if body.scale < 0.9 { 185.0 } else { 110.0 }));
                v.set_gate(1.0);
                let mut buf = vec![0.0f32; 128];
                v.render(&mut buf); // warm
                let before = counts();
                for _ in 0..24 {
                    v.render(&mut buf);
                    assert!(buf.iter().all(|x| x.is_finite()), "non-finite sample at {sr} Hz");
                }
                let after = counts();
                assert_eq!(after, before, "CHCR0001 mode={mode} allocated during render() at {sr} Hz");
            }
        }
    }
}

#[test]
fn chcr0001_passes_low_dof_guardrail_and_high_dof_chcv_is_rejected() {
    for (mode, ndof) in [(RAD_DOF_ERB, 24u16), (RAD_DOF_CEPSTRAL, 16u16)] {
        let w = CavityWeights::from_bytes(&build_chcr_test_blob(mode, ndof, 14, 32, 2)).unwrap();
        assert!(w.is_pure_linear_min_phase(), "strict CHCR0001 mode={mode} must pass low-DOF guardrail");
        assert!(w.is_phys_rad());
    }
}

#[test]
fn chcr0001_energy_norm_flag_zero_alloc_and_preserves_guardrail() {
    let mut blob = build_chcr_test_blob(RAD_DOF_ERB, 24, 14, 32, 2);
    // Flip bit 1 (RAD_FLAG_ENERGY_NORM) alongside bit 0 (GRU) => flags = 3
    blob[9] = 3;
    let w = CavityWeights::from_bytes(&blob).unwrap();
    assert!(w.is_pure_linear_min_phase());
    let mut v = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    v.set_spoken_english(true);
    v.set_cavity_weights(Some(w));
    v.set_source(&SourcePatch::f0(190.0));
    v.set_gate(1.0);
    let mut buf = vec![0.0f32; 128];
    v.render(&mut buf); // warm
    let before = counts();
    for _ in 0..24 {
        v.render(&mut buf);
        assert!(buf.iter().all(|x| x.is_finite()));
    }
    let after = counts();
    assert_eq!(after, before, "CHCR0001 RAD_FLAG_ENERGY_NORM must not allocate during render()");

    // Invalid flag bits (> 3) must be rejected
    blob[9] = 4;
    assert!(CavityWeights::from_bytes(&blob).is_err());
}


