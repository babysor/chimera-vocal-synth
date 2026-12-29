use tree::{N, PORTS};

// a6_layout.FIX, packed in declaration order. The coefficient planes can
// also be supplied verbatim, e.g. for a custom anatomy.
#[derive(Clone)]
pub struct Fixed {
    pub dx: [R; N],
    pub area: [R; N],
    pub split: [R; N],
    pub attached: [R; N],
    pub neck: [R; N],
    pub aperture: [R; N],
    pub mi: [R; N],
    pub wi: [R; N],
    pub kw: [R; N],
    pub mu: [R; N],
    pub skin: [R; N],
    pub th: [R; N],
    pub tl: [R; N],
    pub bands: [R; 72],
    pub gi: [R; 2],
    pub cv: [R; 2],
    pub elastic: [R; 2],
    pub transfer: R,
    pub k: R,
    pub duct: R,
    pub slit: R,
    pub baffle: R,
    pub ui: R,
    pub uw: R,
    pub uk: R,
    pub ah: R,
    pub al: R,
    pub va: R,
    pub vis: R,
    pub rex: R,
    pub la: R,
    pub hp: R,
    pub npole: R,
    pub shut: R,
    pub pole: R,
    pub vortex: R,
    pub diss: R,
}

impl Fixed {
    pub fn from_packed(words: &[R; FIX]) -> Self {
        fn take<const K: usize>(a: &mut &[R]) -> [R; K] {
            let (head, tail) = a.split_at(K);
            *a = tail;
            head.try_into().unwrap()
        }
        let a = &mut &words[..];
        let c = Self {
            dx: take(a),
            area: take(a),
            split: take(a),
            attached: take(a),
            neck: take(a),
            aperture: take(a),
            mi: take(a),
            wi: take(a),
            kw: take(a),
            mu: take(a),
            skin: take(a),
            th: take(a),
            tl: take(a),
            bands: take(a),
            gi: take(a),
            cv: take(a),
            elastic: take(a),
            transfer: take::<1>(a)[0],
            k: take::<1>(a)[0],
            duct: take::<1>(a)[0],
            slit: take::<1>(a)[0],
            baffle: take::<1>(a)[0],
            ui: take::<1>(a)[0],
            uw: take::<1>(a)[0],
            uk: take::<1>(a)[0],
            ah: take::<1>(a)[0],
            al: take::<1>(a)[0],
            va: take::<1>(a)[0],
            vis: take::<1>(a)[0],
            rex: take::<1>(a)[0],
            la: take::<1>(a)[0],
            hp: take::<1>(a)[0],
            npole: take::<1>(a)[0],
            shut: take::<1>(a)[0],
            pole: take::<1>(a)[0],
            vortex: take::<1>(a)[0],
            diss: take::<1>(a)[0],
        };
        assert!(a.is_empty());
        c
    }

    /// torch_bridge.build_fixed_torch, BODY_NAMES order. The length knots
    /// are already physical cm. Female CTRL contains both daughters of
    /// each bisected cell, just as in the 36-cell packed solver.
    pub fn from_body(b: &[R; BODY], female: bool) -> Self {
        let mut c = Self::from_packed(&[0.; FIX]);
        let k = b[2];
        c.k = k;
        c.duct = k * b[8];
        c.slit = k * b[9];
        c.baffle = b[10];
        c.transfer = if female { 1. } else { 0. };
        c.attached.fill(1.);
        let neck = [
            1.,
            c.duct,
            k,
            0.35 * k,
            0.45 * k,
            0.30 * k,
            0.50 * k,
            0.60 * k,
            0.50 * k,
            0.45 * k,
        ];
        let ap = [
            2.5,
            0.,
            0.,
            0.5 * b[13],
            b[16],
            b[17],
            b[18],
            b[19],
            b[20],
            b[21],
        ];
        for (j, i) in PORTS.into_iter().enumerate() {
            c.neck[i] = neck[j];
            c.aperture[i] = ap[j] * (k * k);
            if j >= 4 && ap[j] == 0. {
                c.attached[i] = 0.;
            }
        }
        let rc = |hz: R| {
            let t = (2. * std::f64::consts::PI / 96000.) as R * hz;
            t / (1. + t)
        };
        c.ah = rc(b[27]);
        c.al = rc(b[29]);
        c.va = rc(b[31]);
        c.vis = (1. - c.va) * b[30];
        let omega = (2. * std::f64::consts::PI) as R * b[22];
        let mm = b[23] * b[24] / omega;
        c.ui = mm / H - 0.5 * b[24];
        c.uw = 1. / (mm / H + 0.5 * b[24]);
        c.uk = b[23] * b[24] * omega;
        c.rex = (0.5 * 0.00114 * 35000.) as R / (2.5 * k * k) - (0.8 * 0.980665) as R / (k * k * k);
        c.la = -(-c.rex * k * H / 0.0052).exp_m1();
        c.hp = -(-2. * PI * b[11] * H).exp_m1();
        let pole = |hz: f64| -(-2. * std::f64::consts::PI * hz / 96000.).exp_m1() as R;
        c.npole = pole(3800.);
        c.shut = (-1.0_f64 / 96000. / 0.00208).exp() as R;
        c.pole = pole(60.);
        c.vortex = b[35];
        c.diss = b[45];
        if female {
            for i in [2, 6, 12, 21, 27] {
                c.split[i] = 1.;
                c.split[i + 1] = -1.;
            }
        }
        // Unit shunt bases and RLC constants are tabulated in double
        // precision by the reference before conversion to the stream dtype.
        let mut measured = 0;
        for i in 0..36 {
            if i == 18 {
                measured = 0;
            }
            let n = if !female {
                18
            } else if i < 18 {
                15
            } else {
                16
            };
            c.dx[i] = (if c.split[i] == 0. { 1. } else { 0.5 }) / n as R;
            let u = measured as f64 * (1. / (n - 1) as f64);
            let sm = |l: f64, h: f64| {
                let t = ((u - l) / (h - l)).clamp(0., 1.);
                t * t * (3. - 2. * t)
            };
            let (a, d) = if i < 18 {
                (0.65 * sm(0.45, 0.88), 0.65 * sm(0.55, 0.95))
            } else {
                (
                    0.85 * (1. - sm(0.40, 0.78)),
                    sm(0.04, 0.20) * (1. - sm(0.68, 0.90)),
                )
            };
            c.bands[i] = a as R * b[47];
            c.bands[i + 36] = d as R * b[48];
            if c.split[i] <= 0. {
                measured += 1;
            }
        }
        for (h, (hz, r, q)) in [(1760., 760., 1.40), (2950., 580., 2.25)]
            .into_iter()
            .enumerate()
        {
            let w = 2. * std::f64::consts::PI * hz;
            let m = q * r / w;
            let el = m * (w * w);
            let dt = 1. / 96000.;
            c.elastic[h] = el as R;
            c.gi[h] = (1. / (r + 2. * m / dt + 0.5 * el * dt)) as R;
            c.cv[h] = (r - 2. * m / dt + 0.5 * el * dt) as R;
        }
        for i in 36..58 {
            let u = ((i - 36) as R + 0.5) / 22.;
            let nose = if u < 0.18 {
                2.6
            } else if u < 0.75 {
                2. - 0.6 * (u - 0.18)
            } else if u < 0.9 {
                1.4
            } else {
                1.
            };
            c.dx[i] = 11.4 * k / 22.;
            c.area[i] = nose * (k * k);
        }
        c.dx[58..76].fill(17. * k / 18.);
        c.area[58..76].fill(2.5 * k * k * b[6]);
        let len = b[12] * k / 3.;
        c.dx[76..79].fill(len * b[14]);
        c.dx[79..82].fill(len / b[14]);
        c.area[76..82].fill(0.5 * b[13] * k * k);
        for (j, v) in [0.5_f64, 0.28, 0.85, 1.35, 14., 7.].into_iter().enumerate() {
            let d = k * v.powf(1. / 3.) as R;
            c.dx[82 + j] = d;
            c.area[82 + j] = d * d;
        }
        for i in 0..N {
            let (m, r, spring) = match i {
                0..18 => (3.2 * b[5], b[3], 3e5),
                18..36 => (2.1 * b[5], b[4], 3e5),
                36..58 => (1., 3000., 1e6),
                58..76 => (0.6, 1000., 1e6),
                76..86 => (2.1, 800., 3e5),
                86 => (1., 0., 0.),
                _ => (1., 3000., 1e6),
            };
            c.mi[i] = m / H - 0.5 * r;
            c.wi[i] = 1. / (m / H + 0.5 * r);
            c.kw[i] = spring;
            c.mu[i] = if i < 18 {
                1.
            } else if i < 36 {
                b[25]
            } else {
                0.
            };
            c.skin[i] = if i < 36 {
                0.26
            } else if (58..76).contains(&i) {
                b[7]
            } else {
                0.
            };
            if i < 57 && i != 35 {
                c.th[i] = b[26] * (1. - c.ah);
                c.tl[i] = b[28] * (1. - c.al);
            }
        }
        c
    }
}
