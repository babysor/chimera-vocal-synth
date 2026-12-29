//! Apply a hard-guarded pure-linear `CHCR0001` blob to a directory of 48 kHz mono PCM16 WAVs.
//! Usage: apply_chcr <chcr_path> <in_dir> <out_dir> <panel_json> <panel_key>
use std::{env, fs, path::Path};
use chimera::voice::cavity::{CausalWolaCavity, CavityVoiceCond, CavityWeights};

fn read_pcm16_wav(path: &Path) -> (u32, Vec<f64>) {
    let b = fs::read(path).expect("read wav");
    let sr = u32::from_le_bytes(b[24..28].try_into().unwrap());
    let mut pos = 12usize;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let sz = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"data" {
            let mut out = Vec::with_capacity(sz / 2);
            for c in b[pos..pos + sz].chunks_exact(2) {
                let s = i16::from_le_bytes([c[0], c[1]]);
                out.push(s as f64 / 32768.0);
            }
            return (sr, out);
        }
        pos += sz + (sz & 1);
    }
    panic!("no data chunk in {}", path.display());
}

fn write_pcm16_wav(path: &Path, sr: u32, samples: &[f64]) {
    let data_len = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data_len as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&(sr * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for &x in samples {
        let q = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, b).expect("write wav");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() >= 4, "usage: apply_chcr <chcr> <in_dir> <out_dir>");
    let blob = fs::read(&args[1]).expect("read chcr");
    let w = CavityWeights::from_bytes(&blob).expect("parse chcr");
    assert!(w.is_pure_linear_min_phase(), "chcr MUST satisfy is_pure_linear_min_phase()!");
    let in_dir = Path::new(&args[2]);
    let out_dir = Path::new(&args[3]);
    fs::create_dir_all(out_dir).expect("mkdir out_dir");

    let mut entries: Vec<_> = fs::read_dir(in_dir).expect("read_dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for ent in entries {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        let is_f = name.contains("_f") || name.starts_with("f_");
        let f0 = if is_f { 210.0 } else { 115.0 };
        let (sr, x) = read_pcm16_wav(&p);
        let mut st = CausalWolaCavity::new(sr as f64, w.clone(), is_f, f0);
        st.set_voice_cond_full(CavityVoiceCond {
            is_female: is_f, f0_hz: f0, pharynx_scale: 0.5, oral_scale: 0.5, epilarynx: 0.5, breathiness: 0.5,
        });
        let lat = st.latency_samples();
        let mut y = Vec::with_capacity(x.len());
        for &s in &x { y.push(st.step(s)); }
        for _ in 0..lat { y.push(st.step(0.0)); }
        let aligned = &y[lat..lat + x.len()];
        write_pcm16_wav(&out_dir.join(&name), sr, aligned);
    }
    println!("Filtered {} WAVs with verified CHCR0001 -> {}", fs::read_dir(out_dir).unwrap().count(), out_dir.display());
}
