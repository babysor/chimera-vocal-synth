mod counter;
use rust_unified36::{BODY, CTRL, FIX, FS, SPEC};
use std::{
    collections::BTreeMap,
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const USAGE:&str="rust_unified36 FIXTURE.json OUT.f32 [--wav FILE] [--timing FILE] [--native FILE] [--flow FILE] [--aperture FILE]
Reads adjacent FIXTURE.bin, little-endian stream dtype in row-major order
  ctrl[ceil(ticks/hop),136], body[49] or fixed[1242], glot_params[25],
  prop[9], spec[ceil(ticks/128),22], noise or white[ticks,5].
Flat JSON requires dtype (f32/f64), female (bool), ticks, hop, level,
geometry (body/fixed), drive (noise/white). Noise requires noise_scale.
For fixed + noise also give sheen_band_scale and aspiration_hz.
OUT.f32 and WAV are 48 kHz float32. Optional native, flow and aperture
are little-endian in stream dtype, at 48, 96 and 96 kHz respectively.";

#[derive(Default)]
struct Output {
    pcm: PathBuf,
    wav: Option<PathBuf>,
    timing: Option<PathBuf>,
    native: Option<PathBuf>,
    flow: Option<PathBuf>,
    aperture: Option<PathBuf>,
}

// This wire format is a single flat JSON object of numeric/boolean
// scalars and simple enum strings. Reject unsupported fields and syntax.
struct Meta {
    ticks: usize,
    hop: usize,
    level: f64,
    female: bool,
    double: bool,
    body: bool,
    scale: Option<f64>,
    band: Option<(f64, f64)>,
}
impl Meta {
    fn parse(json: &str) -> Result<Self> {
        let mut fields = BTreeMap::new();
        let obj = json
            .trim()
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .ok_or("expected a JSON object")?;
        for item in obj.split(',') {
            let (name, v) = item.split_once(':').ok_or("expected key and value")?;
            let key = name
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .ok_or("expected quoted key")?;
            if fields.insert(key, v.trim()).is_some() {
                return Err(format!("duplicate key {key}").into());
            }
        }
        let mut take = |k: &str| fields.remove(k).ok_or_else(|| format!("missing field {k}"));
        let ticks = take("ticks")?.parse::<usize>()?;
        let hop = take("hop")?.parse::<usize>()?;
        if ticks == 0
            || ticks % 2 != 0
            || ticks >= i32::MAX as usize - 256
            || !matches!(hop, 1 | 128 | 480)
        {
            return Err("expected positive even ticks and hop 1, 128 or 480".into());
        }
        let double = match take("dtype")? {
            "\"f32\"" => false,
            "\"f64\"" => true,
            _ => return Err("invalid dtype".into()),
        };
        let body = match take("geometry")? {
            "\"body\"" => true,
            "\"fixed\"" => false,
            _ => return Err("invalid geometry".into()),
        };
        let female = take("female")?.parse()?;
        let number = |s: &str| -> Result<f64> {
            let n = s.parse::<f64>()?;
            if !n.is_finite() || (!double && !(n as f32).is_finite()) {
                return Err("nonfinite scalar".into());
            }
            Ok(n)
        };
        let level = number(take("level")?)?;
        let scale = match take("drive")? {
            "\"white\"" => None,
            "\"noise\"" => Some(number(take("noise_scale")?)?),
            _ => return Err("invalid drive".into()),
        };
        let band = if !body && scale.is_some() {
            Some((
                number(take("sheen_band_scale")?)?,
                number(take("aspiration_hz")?)?,
            ))
        } else {
            None
        };
        if let Some(key) = fields.keys().next() {
            return Err(format!("unknown field {key}").into());
        }
        Ok(Self {
            ticks,
            hop,
            level,
            female,
            double,
            body,
            scale,
            band,
        })
    }
    fn words(&self) -> usize {
        self.ticks.div_ceil(self.hop) * CTRL
            + (if self.body { BODY } else { FIX })
            + 25
            + 9
            + self.ticks.div_ceil(128) * SPEC
            + self.ticks * 5
    }
}

fn rows<'a, T, const N: usize>(a: &mut &'a [T], count: usize) -> &'a [[T; N]] {
    let (v, rest) = a.split_at(count * N);
    *a = rest;
    v.as_chunks::<N>().0
}
fn wave(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let len = u32::try_from(bytes.len())?;
    let size = len.checked_add(48).ok_or("WAV too long")?;
    let mut out = fs::File::create(path)?;
    out.write_all(b"RIFF")?;
    out.write_all(&size.to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    for word in [16, 3 | (1 << 16), 48000, 192000, 4 | (32 << 16)] {
        out.write_all(&u32::to_le_bytes(word))?;
    }
    out.write_all(b"fact")?;
    out.write_all(&4u32.to_le_bytes())?;
    out.write_all(&(len / 4).to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&len.to_le_bytes())?;
    out.write_all(bytes)?;
    Ok(())
}

macro_rules! renderer {
    ($fun:ident,$engine:ident,$real:ty) => {
        fn $fun(meta: Meta, data: &[u8], out: Output) -> Result<()> {
            use rust_unified36::$engine::*;
            type Sample = $real;
            let words: Vec<_> = data
                .chunks_exact(size_of::<Sample>())
                .map(|b| Sample::from_le_bytes(b.try_into().unwrap()))
                .collect();
            if words.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite fixture input".into());
            }
            let mut rest = words.as_slice();
            let n = meta.ticks;
            let ctrl = rows::<_, CTRL>(&mut rest, n.div_ceil(meta.hop));
            let start = Instant::now();
            let mut band = meta.band.map(|(sb, hz)| (sb as Sample, hz as Sample));
            let fixed = if meta.body {
                let body = &rows::<_, BODY>(&mut rest, 1)[0];
                band = Some((body[43], body[41]));
                Fixed::from_body(body, meta.female)
            } else {
                Fixed::from_packed(&rows::<_, FIX>(&mut rest, 1)[0])
            };
            let glot_params = &rows::<_, 25>(&mut rest, 1)[0];
            let prop = &rows::<_, 9>(&mut rest, 1)[0];
            let spec = rows::<_, SPEC>(&mut rest, n.div_ceil(128));
            let drive = rows::<_, 5>(&mut rest, n);
            let filtered;
            let white = if let Some(scale) = meta.scale {
                let (sb, hz) = band.ok_or("missing noise parameters")?;
                filtered = filter_white(drive, spec, scale as Sample, sb, hz);
                &filtered[..]
            } else {
                drive
            };
            let input = Inputs {
                ctrl,
                fixed: &fixed,
                glot_params,
                spec,
                white,
                hop: meta.hop,
            };
            let mut q = vec![0.; n];
            let mut ag = vec![0.; n];
            let core_start = Instant::now();
            let (status, core_alloc_bytes) = counter::measure(|| forward(&input, &mut q, &mut ag));
            let core_wall_s = core_start.elapsed().as_secs_f64();
            status?;
            if core_alloc_bytes != 0 {
                return Err(format!("allocated {core_alloc_bytes} bytes in forward").into());
            }
            let audio = radiate_and_propagate_48k(&q, prop, meta.level as Sample);
            let wall_s = start.elapsed().as_secs_f64();
            let audio_s = n as f64 / FS as f64;
            let rtf = wall_s / audio_s;
            let n_nonfinite = audio.iter().filter(|x| !(**x as f32).is_finite()).count();
            let n_over_1 = audio.iter().filter(|x| (**x as f32).abs() > 1.).count();
            let info = format!(
                r#"{{"wall_s":{wall_s},"core_wall_s":{core_wall_s},"audio_s":{audio_s},"rtf":{rtf},"core_alloc_bytes":{core_alloc_bytes},"n_nonfinite":{n_nonfinite},"n_over_1":{n_over_1}}}"#
            );
            if let Some(path) = out.timing {
                fs::write(path, &info)?;
            }
            println!("{info}");
            if n_nonfinite != 0 {
                return Err("nonfinite PCM".into());
            }
            let pcm: Vec<u8> = audio
                .iter()
                .flat_map(|&s| (s as f32).to_le_bytes())
                .collect();
            fs::write(out.pcm, &pcm)?;
            if let Some(path) = out.wav {
                wave(&path, &pcm)?;
            }
            for (path, x) in [(out.native, audio), (out.flow, q), (out.aperture, ag)] {
                if let Some(path) = path {
                    let bytes: Vec<u8> = x.into_iter().flat_map(Sample::to_le_bytes).collect();
                    fs::write(path, bytes)?;
                }
            }
            Ok(())
        }
    };
}
renderer!(render_f32, single, f32);
renderer!(render_f64, double, f64);

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let fixture = PathBuf::from(args.next().ok_or(USAGE)?);
    if fixture == Path::new("--help") || fixture == Path::new("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let mut out = Output {
        pcm: args.next().ok_or(USAGE)?.into(),
        ..Default::default()
    };
    while let Some(arg) = args.next() {
        let dst = match arg.to_str() {
            Some("--wav") => &mut out.wav,
            Some("--timing") => &mut out.timing,
            Some("--native") => &mut out.native,
            Some("--flow") => &mut out.flow,
            Some("--aperture") => &mut out.aperture,
            _ => return Err(USAGE.into()),
        };
        if dst.replace(args.next().ok_or(USAGE)?.into()).is_some() {
            return Err("repeated output option".into());
        }
    }
    let meta = Meta::parse(&fs::read_to_string(&fixture)?)?;
    let bin = fixture.with_extension("bin");
    let paths = [
        Some(&out.pcm),
        out.wav.as_ref(),
        out.native.as_ref(),
        out.flow.as_ref(),
        out.aperture.as_ref(),
        out.timing.as_ref(),
    ];
    let mut seen = std::collections::HashSet::from([&fixture, &bin]);
    if paths.into_iter().flatten().any(|p| !seen.insert(p)) {
        return Err("conflicting input/output paths".into());
    }
    let data = fs::read(bin)?;
    let need = meta.words() * (if meta.double { 8 } else { 4 });
    if data.len() != need {
        return Err(format!("expected {need} bytes, got {}", data.len()).into());
    }
    if meta.double {
        render_f64(meta, &data, out)
    } else {
        render_f32(meta, &data, out)
    }
}
