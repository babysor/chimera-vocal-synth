// V6 scalar fold laws. Frame/profile destructuring follows the verified
// GLOT_FRAME_NAMES / GLOT_V6_NAMES ABI. Cache values change only on wrap.
const DP0: R = 6276.256;
const Y: [R; 4] = [
    0.06943184420297371,
    0.33000947820757187,
    0.6699905217924281,
    0.9305681557970263,
];
const WB: [R; 4] = [
    0.0731344434782363,
    0.3086982746465202,
    0.3086982746465202,
    0.0731344434782363,
];

#[derive(Default)]
pub struct Fold {
    phase: R,
    err: R,
    dp: R,
    sum: R,
    count: R,
    cycle_dp: R,
    abduct: R,
    amp: R,
    closed: R,
    gap: R,
    voice: R,
    q: R,
    skew: R,
    sharp: R,
    wedge: R,
    fillet: R,
    hz: R,
    asym: R,
    period: R,
    gain: R,
    alt: R,
}

fn motor(base: R, delta: R, gain: R, lo: R, hi: R) -> R {
    let v = base + gain * delta.clamp(-0.20, 0.20);
    if delta != 0. {
        v.clamp(lo, hi)
    } else {
        v
    }
}
fn effort(p: R) -> R {
    ((p.abs() - 2.2) / 10.).clamp(0., 1.)
}
fn octaves(hz: R, base: R) -> R {
    ((hz / base).ln() / (std::f64::consts::LN_2 as R)).max(0.)
}

impl Fold {
    pub fn initial() -> Self {
        Self {
            cycle_dp: DP0,
            period: 1.,
            gain: 1.,
            alt: -1.,
            ..Default::default()
        }
    }

    pub fn step(&mut self, x: &[R; 23], p: &[R; 25], drop: R) -> R {
        let k2 = p[22] * p[22];
        let female = if p[22] < 0.95 { 1. } else { 0. };
        self.dp += 0.0019615690124135934 * (drop - self.dp);
        self.sum += drop;
        self.count += 1.;
        let threshold = (3. + 0.4 * female) * 980.665;
        let adduct = (1. - smooth(0.08 * k2, 0.22 * k2, self.abduct)) * (1. - self.closed);
        let target = smooth(0.8 * threshold, 1.6 * threshold, self.dp) * adduct * x[5];
        self.voice += 0.0029409101391745657 * (target - self.voice);

        // Preserve both addition and phase-normalization residuals.
        let prev = self.phase * 96000.;
        let step = x[0] / self.period + self.err;
        let advanced = prev + step;
        let wrap = advanced >= 96000.;
        let rem = if wrap { advanced - 96000. } else { advanced };
        self.phase = rem / 96000.;
        self.err = ((prev - advanced) + step) + (rem - self.phase * 96000.);
        if wrap {
            self.cycle_dp = self.sum / self.count;
            self.sum = 0.;
            self.count = 0.;
        }
        let rel = (1. + 4.5 * (0.040 + 0.005 * female)) * x[10];
        if wrap || self.q <= 0. {
            self.refresh(x, p, wrap, female, rel);
        }

        let amp = p[21] * (0.45 + 0.75 * effort(x[4]));
        let gap = (p[2] + 0.015 * rel).clamp(0., 0.10);
        let gap = (gap + x[16].clamp(0., 0.085)).clamp(0., 0.14);
        let gap = (motor(gap, x[9], 0.08, 0., 0.12) * amp * 0.30887054987367846).max(0.);
        const SM: R = 0.0026007787661767217;
        self.abduct += SM * (x[6] - self.abduct);
        self.amp += SM * (amp - self.amp);
        self.closed += SM * (x[7] - self.closed);
        self.gap += SM * (gap - self.gap);

        let mut total = 0.;
        for i in 0..4 {
            total += WB[i] * self.slice(p, Y[i]);
        }
        let pulse = (total / 0.763665436249513).clamp(0., 1.);
        let ac = ((drop - self.dp) / DP0).clamp(-1.2, 1.2);
        let pulse = (pulse * (1. + 0.25 * p[8] * ac)).clamp(0., 1.35);
        let vib = self.amp * self.gain * self.voice * pulse;
        let leak = self.gap * self.voice * (1. - pulse.min(1.));
        (vib + (self.abduct + leak) * (1. - 0.92 * self.closed)).max(0.)
    }

    fn refresh(&mut self, x: &[R; 23], p: &[R; 25], wrap: bool, female: R, rel: R) {
        let [f0, oq, skew, sharp, pressure, _, _, _, d_asym, _, tail, contact, sonorant, vowel, s_oq, s_asym, _, period, amp, sd, jitter, fry, tail_creak] =
            *x;
        let [wedge, fillet, _, return_asym, rebound, cap, _, widen, _, lag, tension, brightness, skew2, dyn_oq, _, _, protect, hf, shade, pc, oc, _, _, open_phase, adduction_bias] =
            *p;
        let creak = tail_creak * tail * smooth(6.8, 4.4, pressure);
        let dip = 0.28 * creak;
        if wrap {
            self.alt = -self.alt;
            self.period = (period + 0.08 * dip * self.alt).clamp(0.55, 1.8);
            self.gain = (amp - if self.alt > 0. { 0.35 * dip } else { 0. }).max(0.12);
        } else {
            self.period = 1.;
            self.gain = amp;
        }
        let fry = fry.max(0.15 * creak);
        let delta = effort(pressure) - 0.5;
        let td = tension - 0.5;
        let bd = brightness - 0.25;
        let son = 0.60 * shade * sonorant;
        let bias = (adduction_bias - 0.16 * td + (0.08 + 0.005 * female) * tail).clamp(-0.34, 0.24);
        let bias = (bias + s_oq.clamp(-0.24, 0.28)).clamp(-0.38, 0.34);
        let base = (oq - 0.18 * delta + bias + sd).max(0.28);
        let hr = ((0.91 - base) / 0.30).clamp(0.22, 1.);
        let norm = (self.cycle_dp / DP0).clamp(0.30, 1.40);
        let drop = (1. - norm).max(0.);
        let lift = (norm - 1.).max(0.);
        let obs = 1. - protect.clamp(0., 1.) * (1. - vowel.clamp(0., 1.));
        let dd = drop * obs;
        let soft = (1. - smooth(0.15, 0.90, self.voice)) * obs;
        let d = dyn_oq.clamp(0.40, 2.40);
        let modern = |yes: R, no: R| if dyn_oq != 1. { yes } else { no };
        let down = modern(((base - 0.32) / 0.30).clamp(0.25, 1.), hr);
        let pt = pc * (0.24 * dd - modern(0.14, 0.06) * lift);
        let ot = oc * 0.18 * soft;
        let scale = |t: R| if t < 0. { down } else { hr };
        let q = base + d * (scale(pt) * pt + scale(ot) * ot);
        let q = q.max(modern(0.22, 0.25)) + 0.98 * self.abduct.max(0.);
        let hz = f0.clamp(55., 420.);
        let hi = octaves(hz, 180.);
        let hf = hf.clamp(0., 1.);
        let q = q + 0.36 * hi + hf * ((0.855 - q).max(0.) * (1. - (-0.72 * hi).exp()) - 0.36 * hi);
        let cap = cap.clamp(0.65, 0.88);
        let knee = cap - 0.14;
        let q = if q > knee {
            knee + 0.14 * (1. - (-(q - knee) / 0.14).exp())
        } else {
            q
        };
        self.q = q.clamp(0.24, cap) * (1. - fry) + 0.16 * fry;

        let sk0 = skew + (lag + 0.06 * bd).clamp(-0.08, 0.10);
        self.skew = (sk0 - 0.08 * sd - pc * 0.05 * drop).clamp(0.45, 0.80);
        let sh2 = (skew2 + 0.25 * td + 0.20 * bd - 0.18 * son).clamp(0.30, 0.95);
        let dyn_sh =
            d * (0.12 * delta - pc * (0.26 * dd - modern(0.14, 0.08) * lift) - oc * 0.22 * soft);
        self.sharp = (sh2 + 0.35 * (sharp * (1. - 0.42 * son) - 0.35) + dyn_sh - 0.25 * sd)
            .clamp(0.24, 0.96);
        let dz = 1. + d * (pc * (0.65 * dd - modern(0.28, 0.15) * lift) + oc * 0.55 * soft);
        let df = 1. + d * (pc * (0.50 * dd - modern(0.24, 0.12) * lift) + oc * 0.45 * soft);
        let wedge = (wedge * (1. - 0.35 * bd) * (1. + 0.35 * son + 0.22 * rel)).clamp(0.05, 0.55);
        let fillet = (fillet * (1. - 0.35 * bd) * (1. + 0.30 * son + 0.20 * rel)).clamp(0.02, 0.28);
        let contact = if contact > 1e-6 { contact.min(1.) } else { 0. };
        let extra = open_phase * contact * widen.clamp(0., 1.5);
        let wedge = (wedge * (1. + extra / (1. - sk0.clamp(0.45, 0.80)))).min(0.55);
        let high = 1. / (1. + 0.35 * hf * octaves(hz, 195.));
        let zw = (wedge * high * (1. - 0.30 * delta + 0.8 * sd) * dz.max(0.50)).clamp(0.04, 1.30);
        let ef = (fillet * high * (1. - 0.25 * delta) * df.max(0.50)).clamp(0.02, 0.85);
        let ef = (ef / (1. + 0.28 * rebound.clamp(0., 1.) * octaves(hz, 170.))).clamp(0.02, 0.85);
        let rj = jitter.clamp(-0.45, 0.55);
        self.wedge = (zw * (1. + 0.70 * rj)).clamp(0.04, 1.30);
        self.fillet = (ef * (1. + rj)).clamp(0.02, 0.85);
        let mut asym = return_asym + s_asym.clamp(-0.48, 0.48);
        if s_asym != 0. {
            asym = asym.clamp(-0.64, 0.64);
        }
        self.asym = motor(asym, d_asym, 1., -0.6, 0.8);
        self.hz = (f0 / self.period).clamp(45., 480.);
    }

    fn slice(&self, p: &[R; 25], y: R) -> R {
        let ph = self.phase;
        let scale = self.hz * 0.001;
        let width = (scale * self.wedge).clamp(0.004, 0.28);
        let eps = (scale * self.fillet).clamp(0.002, 0.24);
        let centre = self.q.min(0.95 - width * (Y[3] - 0.5));
        let contact = centre + width * (y - 0.5);
        let tp = contact * self.skew;
        let tc = contact - tp;
        let val = if ph < tp {
            if ph > 0. {
                let exponent = 2. * p[6].clamp(0.55, 1.85);
                (exponent * (PI * (0.5 * ph / tp)).sin().abs().max(1e-20).ln()).exp()
            } else {
                0.
            }
        } else {
            let reb = p[4].clamp(0., 1.);
            let acc = (0.58 + self.asym + 0.20 * reb).clamp(0., 0.98);
            let sh = self.sharp;
            let slope = 0.5 * PI * sh * (1. + acc);
            let eps1 = (slope * eps / tc).max(0.008);
            let end = (1. - tp) / tc;
            let rounded = |z: R| 0.5 * (z + (z * z + eps1 * eps1).sqrt());
            let floor = rounded((-slope * (end - 1.).max(0.)).max(-2.));
            let u = (ph - tp) / tc;
            let ua = u * (1. - acc + acc * u);
            let raw = if u > 1. {
                (-slope * (u - 1.)).max(-2.)
            } else {
                (1. - sh) * (0.5 + 0.5 * (PI * ua).cos()) + sh * (PI * (0.5 * ua)).cos()
            };
            let mut val = (rounded(raw) - floor).max(0.) / (rounded(1.) - floor);
            let hi = end.min(1.38);
            if u > 0.78 && u < hi && hi > 0.84 {
                let rt = ((u - 0.78) / (hi - 0.78)).clamp(0., 1.);
                let sine = (PI * rt).sin();
                let arrest = 0.055 * reb * (sine * sine) * (-1.8 * rt).exp();
                val += arrest * (1. - val);
            }
            val
        };
        val * (1. - smooth((contact + 0.015).clamp(0.88, 0.955), 1., ph))
    }
}
