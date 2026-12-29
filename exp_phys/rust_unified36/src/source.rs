use tree::{N, SUB};

/// Raw five-channel noise to A6 WHITE. A disabled band clears its cascade.
/// This is the sample recurrence of torch_bridge's segmented scan.
pub fn filter_white(
    noise: &[[R; 5]],
    spec: &[[R; SPEC]],
    scale: R,
    sheen_band: R,
    aspiration_hz: R,
) -> Vec<[R; 5]> {
    assert_eq!(spec.len(), noise.len().div_ceil(128));
    let lo = sheen_band.clamp(0.70, 1.45);
    let pole = |hz: R| ((-2. * std::f64::consts::PI / 96000.) as R * hz).exp();
    let hp = [1500. * sheen_band, 320. * lo, 300.].map(pole);
    let lp = [6660. * sheen_band, 1650. * lo, 1.48 * aspiration_hz].map(pole);
    let mut mem = [[0.; 5]; 3];
    let mut white = Vec::with_capacity(noise.len());
    for (t, incoming) in noise.iter().enumerate() {
        let gains = &spec[t / 128];
        let live = [gains[0] + gains[1] > 0., gains[2] > 0., true];
        let mut out = [0., 0., 0., incoming[0] * scale, incoming[4] * scale];
        for i in 0..3 {
            if !live[i] {
                mem[i] = [0.; 5];
                continue;
            }
            let mut y = incoming[i + 1] * scale;
            for j in 0..=if i == 1 { 2 } else { 4 } {
                let r = if j == 0 { hp[i] } else { lp[i] };
                let z = (1. - r) * y + r * mem[i][j];
                mem[i][j] = z;
                y = if j == 0 { y - z } else { z };
            }
            out[i] = y;
        }
        white.push(out);
    }
    white
}

#[derive(Clone, Copy, Default)]
struct Jet {
    site: usize,
    dst: usize,
    two: bool,
    gain: R,
    hp: R,
    lp: R,
    memory: [R; 5],
    env: R,
    sign: R,
}
#[derive(Default)]
pub struct Sources {
    lag: R,
    env: R,
    vortex: R,
    hiss: R,
    direction: R,
    jets: [Jet; 2],
}

fn envelope(x: R, old: R) -> R {
    old + if x > old {
        0.02932338048198034
    } else {
        0.007412864371639504
    } * (x - old)
}
fn round_noise(u: R, a: R) -> R {
    if a <= CLOSED {
        return 0.;
    }
    let t = (47.82928986986408 * u * u / a - 3240000.).max(0.);
    t / (1. + t / 140760000.)
}

impl Jet {
    fn refresh(sp: &[R; SPEC], k: R, speed: R, gap: R, teeth: bool) -> Self {
        let [_, _, _, site, _, target, tooth, tf, _, _, switch, _, bright, a, flat, wl, burst, behind, _, sg, tg, scale] =
            *sp;
        let (gain, high, low, dst) = if teeth {
            let area = gap.max(1e-6);
            let diam = 2. * (area / PI).sqrt();
            let d = diam.max(0.17 * k * behind);
            let top =
                (speed / area * diam / (d * d) * (1. + 0.35 * bright)).min(10800. + 600. * bright);
            let cut = 1200. + 2200. * bright;
            let tg = tg * (5000. / top.max(cut)).sqrt() * (10500. / top.max(4500.)).sqrt();
            (tg, cut * scale, top * scale, tf)
        } else {
            let dh = (2. * a / (2.4 * k)).min(2. * (a / PI).sqrt()).max(1e-4);
            let top = (0.30 * speed / a / dh).clamp(2600., if wl > 0.5 { 5200. } else { 4500. });
            let mut lp = 2600. + (top - 2600.) * flat;
            let mut hp = 350. + 50. * flat;
            let sg = sg * (2600. / lp).sqrt();
            if lp < 4200. {
                hp += (550. - hp) * burst;
                lp += (1600. * burst).min(4200. - lp);
            }
            (
                sg,
                hp,
                lp,
                if lp > 3000. && switch != 0. {
                    tooth
                } else {
                    target
                },
            )
        };
        let two = high > 3000.;
        let low = if two { low } else { (1.48 * low).min(42240.) };
        let pole = |f: R| ((-2. * std::f64::consts::PI / 96000.) as R * f).exp();
        Self {
            site: site as usize,
            dst: dst as usize,
            two,
            gain,
            hp: pole(high),
            lp: pole(low),
            ..Self::default()
        }
    }

    fn drive(&mut self, mut band: R, u: R, gap: R, drop: R, active: R, vortex: R) -> R {
        for j in 0..=if self.two { 2 } else { 4 } {
            let pole = if j == 0 { self.hp } else { self.lp };
            let z = (1. - pole) * band + pole * self.memory[j];
            self.memory[j] = z;
            band = if j == 0 { band - z } else { z };
        }
        let root = (u * drop).max(0.).sqrt();
        let amp = active * round_noise(u, gap) * self.gain;
        let target = amp * smooth(30., 260., root);
        self.env = envelope(target, self.env);
        if target > 1e-9 {
            self.sign = u.signum();
        }
        (if self.sign < 0. { -band } else { band }) * (amp + vortex * (self.env - amp))
    }
}

impl Sources {
    pub fn initial() -> Self {
        Self {
            direction: 1.,
            ..Self::default()
        }
    }

    pub fn inject(
        &mut self,
        t: usize,
        c: &Fixed,
        sp: &[R; SPEC],
        white: &[R; 5],
        ag: R,
        p: &[R; N],
        flow: &[R; N],
        gap: &[R; 36],
    ) -> [R; N] {
        let mut force = [0.; N];
        let [sheen, opened, low] = [sp[0], sp[1], sp[2]];
        let u = flow[0];
        let ga = if t == 0 { ag } else { self.lag };
        self.lag = ag;
        let root = ((p[SUB] - p[0]) * u).max(0.).sqrt();
        let demand = root.min(2240.);
        let rate = if demand > self.env {
            0.03412632275895031
        } else {
            0.0026007787661767217
        };
        self.env = if opened.abs() + low.abs() > 0. {
            self.env + rate * (demand - self.env)
        } else {
            0.
        };
        let jet = smooth(140., 820., u.abs() / ga.max(0.006).sqrt());
        let gate = 0.06 + 1.25 * (jet * jet);
        if sheen.abs() + opened.abs() > 0. {
            let v = smooth(250., 1600., root);
            self.vortex = envelope(0.04 + 1.30 * (v * v), self.vortex);
        }
        let gated = gate + c.vortex * (self.vortex - gate);
        let legacy = smooth(0.008, 0.055, ga) * smooth(15., 140., u.abs());
        let o = legacy + c.diss * (smooth(0.12, 0.95, self.env / 1400.) - legacy);
        let excess = (o - 1.).max(0.);
        let o = o.clamp(0., 1.) + 0.4 * excess / (0.4 + excess);
        let asp = (sheen * gated + opened * o) * white[0] + low * o * white[1];
        let amp = (6.4e-6_f64 * 1.4) as R * round_noise(u, ga);
        let demand = amp * smooth(30., 260., root);
        self.hiss = envelope(demand, self.hiss);
        if demand > 1e-9 {
            self.direction = u.signum();
        }
        let air = (amp + c.vortex * (self.hiss - amp)) * white[2];
        force[2] = asp;
        force[if self.direction > 0. { 2 } else { SUB }] += air;

        let site = sp[3] as usize;
        let old = self.jets;
        self.jets = [Jet::default(); 2];
        for h in 0..sp[11] as usize {
            let mut jet = if t % 128 != 0 {
                old[h]
            } else {
                let mut next = Jet::refresh(sp, c.k, flow[site].abs(), gap[site], h == 1);
                // Both slots can inherit the same (source,target) history.
                if let Some(prev) = old.iter().find(|j| j.site == site && j.dst == next.dst) {
                    let n = if next.two { 3 } else { 5 };
                    next.memory[..n].copy_from_slice(&prev.memory[..n]);
                    next.env = prev.env;
                    next.sign = prev.sign;
                }
                next
            };
            let level = jet.drive(
                white[3 + h],
                flow[site],
                gap[site],
                p[site - 1] - p[site],
                sp[18],
                c.vortex,
            );
            let dst = if jet.sign < 0. {
                sp[4] as usize
            } else {
                jet.dst
            };
            let blend = if h == 1 && jet.sign >= 0. { sp[9] } else { 0. };
            force[dst] += (1. - blend) * level;
            if blend != 0. {
                force[sp[8] as usize] += blend * level;
            }
            self.jets[h] = jet;
        }
        force
    }
}
