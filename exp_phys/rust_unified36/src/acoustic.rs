use tree::{DEGREE, KIDS, N, PARENT, SUB, TR};
type Plane = [R; N];
const RATE: R = 96000.;
const BULK: R = RHO * 35000. * 35000.;
const XT: R = H * H / (4. * 0.97 * 0.97);
const ALPHA: R = 1. - (0.93 / 0.97) * (0.93 / 0.97);
const fn is_port(i: usize) -> bool {
    matches!(i, 0 | 36 | TR | 79 | 82..)
}
const fn has_half(i: usize) -> bool {
    i != 79 && i < 82
}

#[inline]
fn children(x: &[R], i: usize) -> R {
    let mut sum = 0.;
    for j in KIDS[i] {
        if j == N {
            break;
        }
        sum += x[j];
    }
    sum
}

fn perimeters(i: usize) -> (R, R) {
    let p: f64 = match i {
        0..18 => 1.25,
        18..36 => 1.5,
        36..58 => 3.2,
        58..76 => 1.,
        76..82 => 1.3,
        _ => [1.2, 1.4, 1.3, 1.5, 0., 1.4][i - 82],
    };
    (
        (2. * std::f64::consts::PI.sqrt() * p) as R,
        (if (36..58).contains(&i) { p * 2.1 } else { p }) as R,
    )
}

fn representative(c: &Fixed, i: usize) -> usize {
    i - usize::from(c.split[i] < 0.)
}
fn neighbors(c: &Fixed, i: usize, measured: bool) -> [usize; 4] {
    let [a, b, d] = KIDS[i];
    [PARENT[i], a, b, d].map(|j| {
        if j == N || c.attached[if j == PARENT[i] { i } else { j }] == 0. {
            N
        } else if !measured {
            j
        } else if c.split[i] > 0. && j == i + 1 {
            i + 2
        } else {
            representative(c, j)
        }
    })
}

struct Geometry {
    a: Plane,
    v: Plane,
    m: Plane,
    raw: Plane,
    dx: Plane,
    ap: Plane,
    inv: Plane,
    half: Plane,
    visc: Plane,
    surf: Plane,
    g: Plane,
    cap: Plane,
    vol: Plane,
    perim: Plane,
    vper: Plane,
    visc_const: R,
    adj: [[usize; 4]; N],
}

impl Geometry {
    fn new(c: &Fixed) -> Self {
        let mut g = Self {
            a: c.area,
            v: c.area,
            m: c.area,
            raw: c.area,
            dx: c.dx,
            ap: c.aperture,
            inv: [0.; N],
            half: [0.; N],
            visc: [0.; N],
            surf: [0.; N],
            g: [0.; N],
            cap: [0.; N],
            vol: [0.; N],
            perim: [0.; N],
            vper: [0.; N],
            visc_const: 2. * (RHO * 0.000186 * PI * 700.).sqrt() * PI.sqrt(),
            adj: std::array::from_fn(|i| neighbors(c, i, true)),
        };
        for i in 0..N {
            (g.perim[i], g.vper[i]) = perimeters(i);
            if i >= 36 {
                g.v[i] = g.a[i].max(0.02);
                g.cell(i);
            }
        }
        g
    }

    #[inline]
    fn cell(&mut self, i: usize) {
        let inv = 1. / self.a[i].max(CLOSED);
        self.inv[i] = inv;
        self.half[i] = self.dx[i] * inv;
        self.visc[i] = self.vper[i] * self.half[i] * inv.sqrt();
        self.surf[i] = self.perim[i] * self.dx[i] * self.v[i].sqrt();
        self.vol[i] = self.dx[i] * self.v[i];
    }

    fn interpolate(&mut self, c: &Fixed, a: &[R; CTRL], b: &[R; CTRL], r: R, ag: R) {
        let lerp = |i: usize| a[i] + (b[i] - a[i]) * r;
        let len = [lerp(108), lerp(109)];
        for i in 0..36 {
            self.a[i] = lerp(i);
            self.v[i] = lerp(i + 36).max(0.02);
            self.raw[i] = lerp(i + 72);
            self.m[i] = self.raw[i].min(self.a[i]);
            self.dx[i] = c.dx[i] * len[usize::from(i >= 18)];
            self.cell(i);
        }
        self.ap[0] = ag;
        self.ap[36] = lerp(110);
        self.ap[84] = lerp(111);
        for (i, &j) in PARENT.iter().enumerate() {
            let mut live = i == TR || (self.m[i] >= CLOSED && self.m[j] >= CLOSED);
            let mut l = 0.;
            if is_port(i) {
                live &= self.ap[i] >= CLOSED;
                l = RHO * c.neck[i] / self.ap[i].max(CLOSED);
            }
            if has_half(i) {
                l += 0.5 * RHO * (self.half[i] + if j < N { self.half[j] } else { 0.01 });
            }
            self.g[i] = if live { 1. / l } else { 0. };
        }
        for i in 0..N {
            let mut cap = self.vol[i] / BULK;
            if DEGREE[i] >= 3 {
                let mut n = DEGREE[i];
                for j in KIDS[i] {
                    if j < N && !has_half(j) && self.g[j] == 0. {
                        n -= 1;
                    }
                }
                if n >= 3 {
                    cap = cap.max(H * H / 2.4 * (self.g[i] + children(&self.g, i)));
                }
            }
            self.cap[i] = cap;
        }
    }

    #[inline]
    fn resistance(&self, c: &Fixed, i: usize) -> R {
        let ap = self.ap[i];
        if !is_port(i) {
            0.5 * self.visc_const * (self.visc[i] + self.visc[PARENT[i]])
        } else if i == 0 {
            12. * 0.000186 * c.duct * (c.slit * c.slit) / (ap * ap * ap)
        } else {
            self.visc_const * c.neck[i] / (ap * ap.sqrt())
                + if i == TR { 0.5 * RHO * 35000. / ap } else { 0. }
        }
    }

    #[inline]
    fn quadratic(&self, c: &Fixed, i: usize, negative: bool) -> R {
        let j = PARENT[i];
        let (src, dst) = if negative { (i, j) } else { (j, i) };
        if is_port(i) {
            if i != 0 && i != 36 {
                return 0.;
            }
            let ap = self.ap[i];
            let r = (1. - ap * self.inv[dst]).max(0.);
            let k = if i == 0 {
                0.37 + r * r
            } else {
                0.3 + 0.8 * r * r
            };
            return 0.5 * RHO * k / (ap * ap);
        }
        if c.split[i] < 0. {
            return 0.;
        }
        let loss = |k: usize| {
            if k < 36 && c.transfer != 0. {
                self.raw[k]
            } else {
                self.m[k]
            }
        };
        let f = (1. / loss(src).max(CLOSED) - self.inv[dst]).max(0.);
        let b = (1. / loss(dst).max(CLOSED) - self.inv[src]).max(0.);
        0.5 * RHO * (f * f + 0.1 * b * b)
    }

    fn relax(&self, c: &Fixed, p: &Plane, inc: &Plane, k: usize) -> R {
        let i = representative(c, k);
        if self.m[i] >= CLOSED {
            return p[k] + inc[k];
        }
        if i == 35 {
            return 0.98 * p[i];
        }
        let pair = c.split[i] > 0.;
        let x = if pair { 0.5 * (p[i] + p[i + 1]) } else { p[i] };
        let mut y = 0.;
        let mut count = 0;
        for mut j in neighbors(c, i, pair) {
            if j == N || self.m[j] < CLOSED {
                continue;
            }
            if pair && j < i && c.split[j] > 0. {
                j += 1;
            }
            y += p[j]
                + if j < i || (TR..=SUB).contains(&j) {
                    inc[j]
                } else {
                    0.
                };
            count += 1;
        }
        if count > 0 {
            x + 0.02 * (y / count as R - x)
        } else {
            x
        }
    }
}

struct Motion {
    last: Plane,
    trap: Plane,
    low1: Plane,
    low2: Plane,
    flow: Plane,
}
impl Motion {
    fn update(&mut self, c: &Fixed, g: &Geometry, t: usize) {
        let mut spill = [0.; N];
        let mut tail = R::INFINITY;
        let k2 = c.k * c.k;
        for i in (0..N).rev() {
            if i < 36 {
                tail = tail.min(g.m[i]);
            }
            if c.split[i] < 0. {
                continue;
            }
            let vol = g.vol[i] * if c.split[i] > 0. { 2. } else { 1. };
            let mut raw = if t == 0 {
                0.
            } else {
                (self.last[i] - vol) * RATE
            };
            self.last[i] = vol;
            if i < 36 {
                raw *= 1. - 0.75 * smooth(0.15 * k2, 0.60 * k2, tail);
            }
            let on = g.m[i] >= 0.12;
            let share = raw * (1. - smooth(0., 0.12, g.m[i]));
            if share == 0. && self.trap[i] == 0. {
                self.flow[i] = raw;
                continue;
            }
            let count = g.adj[i]
                .iter()
                .filter(|&&j| j < N && g.m[j] >= 0.12)
                .count();
            let mut release = 0.;
            if !on && count == 0 {
                self.trap[i] += H * share;
            } else {
                release = self.trap[i] / 0.0005;
                self.trap[i] -= H * release;
            }
            spill[i] = (share + if on { 0. } else { release }) / count.max(1) as R;
            self.flow[i] = raw - share + if on { release } else { 0. };
        }
        for i in 0..N {
            if c.split[i] < 0. {
                continue;
            }
            let mut add = 0.;
            if g.m[i] >= 0.12 {
                for j in g.adj[i] {
                    if j < N {
                        add += spill[j];
                    }
                }
            }
            let u = self.flow[i] + add;
            self.low1[i] = c.pole * u + (1. - c.pole) * self.low1[i];
            self.low2[i] = c.pole * self.low1[i] + (1. - c.pole) * self.low2[i];
        }
        for i in 0..N {
            self.flow[i] =
                self.low2[representative(c, i)] * if c.split[i] != 0. { 0.5 } else { 1. };
        }
    }
}

struct Pressure {
    d: Plane,
    rhs: Plane,
    weight: [R; 160],
    multiplier: [R; 160],
}
impl Pressure {
    // A failed explicit stability certificate selects full correction.
    // Its pivots never replace those of the physical pressure solve.
    fn stabilize(&mut self, g: &Geometry) -> usize {
        let mut inv = [0.; N + 1];
        let mut safe = 1.;
        for i in 0..N {
            inv[i] = DEGREE[i] as R / g.cap[i];
            if safe > 0. {
                safe *= 1. - smooth(0.93, 0.97, 35000. * H / g.dx[i]);
            }
        }
        let mut path = 0;
        for i in 0..N {
            let budget = 1. / (inv[i] + inv[PARENT[i]]);
            let z = XT * g.g[i] - budget;
            let delta = ALPHA * budget;
            let w = ((z + delta) / (2. * delta)).max(0.);
            let correction = if z >= delta { z } else { delta * w * w };
            self.weight[i] = correction * RATE;
            if correction > 0. {
                path = path.max(if (1..36).contains(&i) { 1 } else { 2 });
            }
        }
        if path != 0 && safe > 0. {
            for i in 0..N {
                self.d[i] = g.cap[i] - XT * (g.g[i] + children(&g.g, i));
            }
            for i in (76..N).rev().chain((0..58).rev()).chain((58..76).rev()) {
                safe *= smooth(0., 0.05, self.d[i] / g.cap[i]);
                if safe == 0. {
                    break;
                }
                if i != TR {
                    let x = XT * g.g[i];
                    self.d[PARENT[i]] -= x * x / self.d[i];
                }
            }
            if safe == 1. {
                return 0;
            }
            for w in &mut self.weight[..N] {
                *w *= 1. - safe;
            }
        }
        path
    }

    fn solve(&mut self, path: usize) -> Result<(), &'static str> {
        if path == 0 {
            for i in 0..N {
                let d = self.d[i];
                if !(d > 0. && d.is_finite()) {
                    return Err("invalid pressure diagonal");
                }
                self.rhs[i] /= d;
            }
            return Ok(());
        }
        let rows = if path == 1 { &tree::AXIAL } else { &tree::TREE };
        for row in rows {
            let i = row.node;
            let q = 1. / self.d[i];
            if !(q > 0. && q.is_finite()) {
                return Err("invalid pressure pivot");
            }
            self.rhs[i] *= q;
            for &(j, e) in &row.links[..row.count] {
                let w = self.weight[e];
                let a = w * q;
                self.multiplier[e] = a;
                self.d[j] -= w * a;
                self.rhs[j] += w * self.rhs[i];
            }
            if row.count == 2 {
                self.weight[row.fill] =
                    self.multiplier[row.links[0].1] * self.weight[row.links[1].1];
            }
        }
        for row in rows.iter().rev() {
            for &(j, e) in &row.links[..row.count] {
                self.rhs[row.node] += self.multiplier[e] * self.rhs[j];
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Radiation {
    current: R,
    inertance: R,
}
struct Load {
    lr: R,
    hr: R,
    gr: R,
    load: R,
    memory: R,
}
impl Radiation {
    fn load(&self, c: &Fixed, g: &Geometry, i: usize) -> Load {
        let a = g.a[i].max(0.0001) * if i == 35 { 1.35 } else { 1. };
        let lr = (8. * RHO / (3. * PI)) * if i == 35 { c.baffle } else { 1. } / (PI * a).sqrt();
        let hr = 0.5 * H / lr;
        let gr = (9. * (PI * PI) / (256. * RHO * 35000.)) * a;
        let memory = self.current
            * if self.inertance > 0. {
                (self.inertance / lr).min(1.)
            } else {
                1.
            };
        Load {
            lr,
            hr,
            gr,
            load: 0.5 * hr + gr,
            memory,
        }
    }
}

// One writer owns all previous-tick state and the reusable pressure scratch.
pub struct Tract {
    geom: Geometry,
    motion: Motion,
    pressure: Pressure,
    fold: fold::Fold,
    source: source::Sources,
    p: Plane,
    u: Plane,
    x: Plane,
    l: Plane,
    w: Plane,
    y: Plane,
    mw: Plane,
    my: Plane,
    th: Plane,
    tl: Plane,
    rv: [R; 72],
    ry: [R; 72],
    gap: [R; 36],
    rad: [Radiation; 2],
    nose: R,
    lung: R,
    wl: R,
}

impl Tract {
    pub fn new(c: &Fixed) -> Self {
        let z = [0.; N];
        Self {
            geom: Geometry::new(c),
            motion: Motion {
                last: z,
                trap: z,
                low1: z,
                low2: z,
                flow: z,
            },
            pressure: Pressure {
                d: z,
                rhs: z,
                weight: [0.; 160],
                multiplier: [0.; 160],
            },
            fold: fold::Fold::initial(),
            source: source::Sources::initial(),
            p: z,
            u: z,
            x: z,
            l: z,
            w: z,
            y: z,
            mw: z,
            my: z,
            th: z,
            tl: z,
            rv: [0.; 72],
            ry: [0.; 72],
            gap: [0.; 36],
            rad: Default::default(),
            nose: 0.,
            lung: 0.,
            wl: 0.,
        }
    }

    fn momentum(&mut self, c: &Fixed, lung: R, injection: &Plane) {
        let g = &self.geom;
        for i in 0..N {
            let mut u = 0.;
            let mut l = 1.;
            if g.g[i] != 0. {
                l = 1. / g.g[i];
                let r = g.resistance(c, i);
                let hf = if is_port(i) { 0. } else { r * c.vis };
                let bt = self.p[i] - if i == TR { 0. } else { self.p[PARENT[i]] };
                let mut force = self.l[i].min(l) * RATE * self.u[i] + hf * self.x[i] - bt;
                if i == TR {
                    force += lung + c.rex * self.lung;
                }
                force += injection[i];
                let k = g.quadratic(c, i, force < 0.);
                let z = l * RATE + r + hf;
                u = 2. * force / (z + (z * z + 4. * k * force.abs()).sqrt());
            }
            self.l[i] = l;
            self.u[i] = u;
            self.x[i] += c.va * (u - self.x[i]);
            self.w[i] = (c.mi[i] * self.w[i] + self.p[i] - c.kw[i] * self.y[i]) * c.wi[i];
            self.y[i] += H * self.w[i];
            self.mw[i] = (c.ui * self.mw[i] + self.p[i] - c.uk * self.my[i]) * c.uw;
            self.my[i] += H * self.mw[i];
            if i > 0 && i < 36 {
                self.gap[i] = g.m[i - 1].min(g.m[i]);
            }
        }
        self.lung += c.la * (self.u[TR] - self.lung);
    }

    fn pressure_step(&mut self, c: &Fixed) -> Result<R, &'static str> {
        let g = &self.geom;
        let m = &mut self.pressure;
        let path = m.stabilize(g);
        let loads = [self.rad[0].load(c, g, 35), self.rad[1].load(c, g, 57)];
        let mut shunts = [0.; 36];
        let mut resonators = [0.; 72];
        let k2 = c.k * c.k;
        for i in 0..N {
            let p = self.p[i];
            let surf = g.surf[i];
            let gt = surf * c.th[i];
            let gl = surf * c.tl[i];
            let mut rhs = self.u[i] - children(&self.u, i) + self.motion.flow[i]
                - surf * (self.w[i] + c.mu[i] * self.mw[i])
                + gt * (self.th[i] - p)
                + gl * (self.tl[i] - p);
            let mut d = g.cap[i] * RATE + gt + gl;
            if i == 35 || i == 57 {
                let rad = &loads[usize::from(i == 57)];
                rhs -= rad.memory + 2. * rad.load * p;
                d += rad.load;
            }
            if i < 36 {
                let sc = g.vol[i] * smooth(0.16 * k2, 0.45 * k2, g.a[i]);
                shunts[i] = sc;
                let mut sh = 0.;
                let mut y = 0.;
                for h in 0..2 {
                    let j = i + 36 * h;
                    let res = c.gi[h] * (p - c.cv[h] * self.rv[j] - 2. * c.elastic[h] * self.ry[j]);
                    resonators[j] = res;
                    sh += c.bands[j] * c.gi[h];
                    y += c.bands[j] * (res + c.gi[h] * p);
                }
                d += sc * sh;
                rhs -= sc * y;
            }
            if path != 0 {
                d += m.weight[i] + children(&m.weight, i);
            }
            m.d[i] = d;
            m.rhs[i] = rhs;
        }
        m.solve(path)?;
        // Relaxation reads the old pressure plane, with a directional
        // selection of unrelaxed increments at open donor cells.
        let mut next = [0.; N];
        for i in 0..36 {
            next[i] = g.relax(c, &self.p, &m.rhs, i);
        }
        for i in 36..N {
            next[i] = self.p[i] + m.rhs[i];
        }
        let mut wall = 0.;
        for i in 0..N {
            let pn = next[i];
            let open = g.m[i] >= CLOSED;
            if i == 35 || i == 57 {
                let h = usize::from(i == 57);
                let rad = &loads[h];
                let out = &mut self.rad[h];
                if open {
                    out.current = rad.memory + rad.hr * (self.p[i] + pn);
                    out.inertance = rad.lr;
                } else {
                    out.current *= c.shut;
                }
                if h == 1 {
                    self.nose += c.npole * (out.current + 2. * rad.gr * pn - self.nose);
                }
            }
            if open {
                self.th[i] += c.ah * (pn - self.th[i]);
                self.tl[i] += c.al * (pn - self.tl[i]);
            }
            if i < 36 {
                for h in 0..2 {
                    let j = i + h * 36;
                    if open && c.bands[j] * shunts[i] > 0. {
                        let vn = c.gi[h] * pn + resonators[j];
                        self.ry[j] += 0.5 * H * (vn + self.rv[j]);
                        self.rv[j] = vn;
                    } else {
                        self.rv[j] *= 0.96;
                        self.ry[j] *= 0.96;
                    }
                }
            }
            wall += 0.5
                * c.skin[i]
                * g.surf[i]
                * (self.w[i] + (c.mi[i] * self.w[i] + pn - c.kw[i] * self.y[i]) * c.wi[i]);
            if !(pn.is_finite() && self.u[i].is_finite()) {
                return Err("nonfinite acoustic state");
            }
        }
        self.p = next;
        self.wl += c.hp * (wall - self.wl);
        Ok(self.rad[0].current + self.nose + wall - self.wl)
    }

    pub fn tick(&mut self, t: usize, input: &Inputs<'_>) -> Result<(R, R), &'static str> {
        let c = input.fixed;
        let hop = input.hop;
        let f = t / hop;
        let native = hop == 128;
        let (lo, hi, r) = if native {
            (f.saturating_sub(1), f, (t % hop + 1) as R / hop as R)
        } else {
            (
                f,
                (f + 1).min(input.ctrl.len() - 1),
                (t % hop) as R / hop as R,
            )
        };
        let (a, b) = (&input.ctrl[lo], &input.ctrl[hi]);
        let mut frame = [0.; 23];
        if native {
            frame.copy_from_slice(&b[113..]);
        } else {
            for j in 0..17 {
                frame[j] = a[113 + j] + (b[113 + j] - a[113 + j]) * r;
            }
            frame[17..].copy_from_slice(&a[130..]);
        }
        let ag = self
            .fold
            .step(&frame, input.glot_params, self.p[SUB] - self.p[0]);
        if !(ag >= 0. && ag.is_finite()) {
            return Err("invalid fold aperture");
        }
        let injection = self.source.inject(
            t,
            c,
            &input.spec[t / 128],
            &input.white[t],
            ag,
            &self.p,
            &self.u,
            &self.gap,
        );
        self.geom.interpolate(c, a, b, r, ag);
        self.motion.update(c, &self.geom, t);
        let start = if native && f == 0 { 0. } else { a[112] };
        self.momentum(c, start + (b[112] - start) * r, &injection);
        let q = self.pressure_step(c)?;
        if !q.is_finite() {
            return Err("nonfinite source flow");
        }
        Ok((q, ag))
    }
}
