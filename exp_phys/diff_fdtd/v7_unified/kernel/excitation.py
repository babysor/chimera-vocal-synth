"""Native 750 Hz NoiseSpec and five shared 96 kHz diagnostic noise drives.

The frozen trace has Ag and gain controls but no random draws. Use a local
NumPy Philox stream with the r7.3b clip key. It is common across the arms,
not a claim of sample identity with Rust or the CUDA generator.
"""
import math
import numpy as np
from scipy.signal import lfilter

from .solver_36cell_f64 import FS, H, RHO, MU, CLOSED, face_weights, topology


def release_envelope(minimum, abd, k):
    armed = env = 0.
    decay, forget = np.exp(-1/(750*np.array([.018, .08])))
    out = np.empty_like(minimum, dtype=np.float64)
    for i, (a, b) in enumerate(zip(minimum, abd)):
        if a < .025 and b > .08*k*k:
            armed, env = 1., 0.
        elif armed > .2 and a >= .008:
            armed, env = 0., 1.
        else:
            armed *= forget
            env *= decay
        out[i] = env
    return out


def _smooth(a,b,x):
    y = min(1.,max(0.,(x-a)/(b-a)))
    return y*y*(3-2*y)


def _round_noise(u,a):
    if a <= CLOSED:
        return 0.
    t = max(0., 4*(RHO/MU)**2/math.pi*u*u/a-1800**2)
    return t/(1+t/(12000**2-1800**2))


def _poles(x, hp, lp, n, state):
    """Cascade one high-pass and n low-pass filters, carrying physical pole states."""
    y = x
    for i in range(n+1):
        pole = math.exp(-2*math.pi*H*(lp if i else hp))
        z,_ = lfilter([1-pole],[1.,-pole],y,zi=[pole*state[i]])
        state[i] = z[-1]
        y = z if i else y-z
    return y


def _filtered(x, enable, hp, lp, n):
    # Rust clears inactive bands. Filter contiguous live spans in one call.
    y = np.zeros_like(x)
    switches = np.flatnonzero(np.diff(np.r_[False,enable,False]))*128
    for i,j in switches.reshape(-1,2):
        y[i:j] = _poles(x[i:j],hp,lp,n,[0.]*(n+1))
    return y


class Sources:
    # The A5 short reverse replay supplies scalar-tape versions of these
    # two nonlinear primitives. The panel keeps the original filters.
    _sqrt = staticmethod(math.sqrt)
    _filter = staticmethod(_poles)

    def __init__(self, tr, params, grid, factor, arm=None, mesh=None):
        self.arm = arm
        self.mesh = mesh
        self.tr, self.grid, self.factor = tr, grid, factor
        self.b = b = params["body"]
        self.contact = params["dimensions"]["contact"]
        self.fo = topology(grid).fo
        self.k = k = b["k"]
        self.vortex, self.diss = b["jetVortex"], b["v6AspDiss"]
        key = np.random.SeedSequence([42,*tr.name.encode()]).generate_state(1,np.uint64)[0]
        self.noise = np.random.Generator(np.random.Philox(key)).uniform(-1.732,1.732,(len(tr.ag),5))
        self.gains = np.column_stack([tr.aux[x] for x in
                                      ("sheen_gain","sheen_open_gain","asp_low_gain")])
        sb = b["sheenBandScale"]
        lo = min(1.45,max(.70,sb))
        self.high = _filtered(self.noise[:,1], self.gains[:,:2].sum(1)>0,
                              1500*sb,4500*1.48*sb,4)
        self.low = _filtered(self.noise[:,2], self.gains[:,2]>0, 320*lo,1650*lo,2)
        self.air = _poles(self.noise[:,3],300,1.48*b["aspirationHz"],4,[0.]*5)
        self.env = self.hiss = self.vort = 0.
        self.hdir = 1.
        self.slots = {}
        self.envelope = release_envelope(tr.minimum[:,tr.grid[0]:].min(1)/k**2,tr.extra[:,9],k)
        self.attack,self.release,self.fast,self.slow = -np.expm1(-H/np.array([.00035,.0014,.0003,.004]))
        self.held = []
        self.last_area = None
        self.lengths = tr.lengths
        self.glottal = self._face(0,1.)

    def _face(self, i, pos):
        # Native face -> physical distance -> two neighboring unified faces.
        if self.tr.grid == self.grid and float(pos).is_integer():
            return ((int(pos)+1,1.),)
        if self.mesh is not None:
            j = int(pos)
            w = self.mesh.faces[:,j]
            if pos!=j:
                w = (1-(pos-j))*w+(pos-j)*self.mesh.faces[:,j+1]
            return tuple((l+1,w[l]) for l in np.flatnonzero(w))
        n,m = self.tr.grid
        ph,oral = self.lengths[i]
        x = (pos+1)*ph/n if pos<n else ph+(pos-n+1)*oral/m
        w = face_weights(x,self.lengths[i],self.grid)
        return tuple((j+1,w[j]) for j in np.flatnonzero(w))

    def _nearest(self, pos):
        n,m = self.tr.grid
        ph,oral = self.grid
        x = (pos+1)*ph/n if pos<n else ph+(pos-n+1)*oral/m
        return ((max(1,min(ph+oral-1,math.ceil(x-.5))),1.),)

    def _deposit(self, i, pos):
        weights = self._face(i,pos)
        if self.arm == 'nearest_jet':
            return self._nearest(pos)
        return weights

    def _refresh(self, i, u):
        tr, b, k = self.tr, self.b, self.k
        n,m = tr.grid
        k2 = k*k
        row = tr.minimum[i]
        positive = np.where(row>0,row,np.inf)
        index = int(positive.argmin())
        gap = positive[index]
        norm = gap/k2
        old, self.slots = self.slots, {}
        self.jets = []
        if norm >= .9:
            return
        x = tr.extra[i]
        voice, abd = x[6], x[9]/k2
        lat,lab = (np.clip(tr.aux[name][i],0.,1.) for name in ("lateral","labiodental"))
        dx,dy = x[0]/n, x[1]/m
        teeth = (tr.aux["teeth_s"][i]-x[0])/dy
        dist = dx if index<n else dy
        start, stop = (0,n) if index<n else (n,n+m)
        center = (0. if index<n else x[0])+(index-start+.5)*dist
        behind = (tr.aux["teeth_s"][i]-center)/k
        l = row[max(start,index-1)] or gap
        r = row[min(stop-1,index+1)] or gap
        curve = .5*(l+r)-gap
        delta = np.clip((l-r)/(4*curve),-.5,.5)*dist/k if curve>1.e-12 else 0.
        def wt(d):
            return _smooth(1.42,1.58,d)*(1-_smooth(2.6,4.,d))
        if delta>0 and wt(behind-delta)>=.9 and wt(behind)<wt(behind-delta):
            behind -= delta
        oral = positive[n:].min()/k2
        vf = (_smooth(.28,.58,voice)*(1-_smooth(.12,.22,abd))*
              _smooth(.02,.07,oral)*(1-_smooth(.85,1.5,oral)))
        self.active = min(1.25,max(.1,(1-.5*vf)*(1+(b["voicedNoiseScale"]-1)*vf)))
        weight = wt(behind)*(1-_smooth(.2,.5,norm))*(1-_smooth(.15,.6,lat))
        alveolar = self.contact if (1.45<behind<2.1 and norm<.25 and lab<.30 and lat<.2) else 0.
        bright = alveolar if weight>.45 else 0.
        burst = self.envelope[i] if abd>.06 and self.envelope[i]>.01 else 0.
        def branch(j):
            return min(n-2,max(0,j)) if j<n else min(n+m-2,j)
        reach = max(1,int(.9*k/dist+.5))
        src, fwd, back = map(branch,(index,index+reach,index-reach))
        self.site = self._face(i,src)
        self.back = self._deposit(i,back)
        if self.arm == 'nearest_probe':
            self.site = self._nearest(src)
        self.probe = ((src+1,1.),) if self.arm in ('native_gap','flux_gap','ports_gap') else self.site
        u0 = abs(sum(u[j]*w for j,w in self.site))
        a0 = max(1.e-6,sum(self.last_area[j]*w for j,w in self.probe)) if self.last_area is not None else 1.e-6
        wl = _smooth(.15,.55,lab)
        flat = ((1-_smooth(1.38,1.55,behind))*_smooth(.02,.06,norm)*
                (wl*(1-_smooth(.16,.20,norm))+(1-wl)*_smooth(-.10,.1,behind)))
        dh = max(1.e-4,min(2*gap/(2.4*k),2*math.sqrt(gap/math.pi)))
        top = min(5200. if wl>.5 else 4500.,max(2600., .30*u0/gap/dh))
        low = 2600+(top-2600)*flat
        high = 350+50*flat
        comp = 1.
        if fwd==src and (lab>.5 or abd>.08):
            comp = max(1.,min(.75/max(norm,.04),3.2 if lab>.5 else 2.8))
        sg = (1.364e-6*2.44474*b["constrictionNoiseScale"]/k**3*(1-_smooth(.35,.9,norm))*
              (1-_smooth(.65,.95,lat))*comp*self._sqrt(2600/low)*(1+2*burst)*(1-.80*alveolar))
        if low<4200:
            low += min(1600*burst,4200-low)
            high += (550-high)*burst
        diam = 2*self._sqrt(a0/math.pi)
        top = min(u0/a0*diam/max(diam,.17*k*behind)**2*(1+.35*bright),10800+600*bright)
        hp = 1200+2200*bright
        spread = self._sqrt(5000/max(top,hp))*self._sqrt(10500/max(top,4500))
        tg = (3.e-6*1.59133*b["teethNoiseScale"]/k**3*weight*spread*
              (1+(1.65*b["alvBoostScale"]-1)*bright)*(1+burst))
        incisors = n+max(0,int(teeth+.5))
        sf = min(n+m-2,incisors) if low>3000 and lab<.3 and .25<behind<1.45 else fwd
        tf = min(n+m-2,incisors+bright)
        def add(target, gain, channel, lp, hp):
            state = old.get((src,target),[0.]*7).copy()
            self.slots.setdefault((src,target),state)
            y = self.noise[128*i:128*(i+1),channel]
            two = hp>3000.
            band = self._filter(y,hp,lp if two else min(1.48*lp,.44*FS),2 if two else 4,state)
            self.jets.append((self._deposit(i,target),gain,band,state))
        add(sf,sg,0,low,high)
        if weight>.001:
            add(tf,tg,4,top*b["teeth_scale"],hp*b["teeth_scale"])

    def inject(self, step, force, p, u, *, ga=None):
        # A common external excitation clock for both numerical candidates.
        tick, micro = divmod(step,self.factor)
        if micro == 0:
            i,j = divmod(tick,128)
            if j == 0:
                self._refresh(i,u)
                self.sheen,self.open,self.low_gain = self.gains[i]
            gu = u[0]
            if ga is None:
                ga = self.tr.ag[max(0,tick-1)]
            root = self._sqrt(max(0.,(p[self.fo-1]-p[0])*gu))
            target = min(root,2240.)
            self.env += (self.fast if target>self.env else self.slow)*(target-self.env)
            if not (self.open or self.low_gain):
                self.env = 0.
            jet = _smooth(140.,820.,abs(gu)/self._sqrt(max(.006,ga)))
            gate = .06+1.25*jet**2
            target = .04+1.30*_smooth(250.,1600.,root)**2
            if self.sheen or self.open:
                self.vort += (self.attack if target>self.vort else self.release)*(target-self.vort)
            gated = gate+self.vortex*(self.vort-gate)
            legacy = _smooth(.008,.055,ga)*_smooth(15.,140.,abs(gu))
            opened = legacy+self.diss*(_smooth(.12,.95,self.env/1400.)-legacy)
            excess = max(0.,opened-1)
            opened = min(1.,max(0.,opened))+.4*excess/(.4+excess)
            asp = ((self.sheen*gated+self.open*opened)*self.high[tick]
                   +self.low_gain*opened*self.low[tick])
            amp = 6.4e-6*1.4*_round_noise(gu,ga)
            demand = amp*_smooth(30.,260.,root)
            self.hiss += (self.attack if demand>self.hiss else self.release)*(demand-self.hiss)
            if demand>1.e-9:
                self.hdir = -1. if gu<0 else 1.
            air = (amp+self.vortex*(self.hiss-amp))*self.air[tick]
            self.held = [(2,asp+air)] if self.hdir>0 else [(2,asp),(self.fo-1,air)]
            if self.arm == 'glottal_position':
                self.held = [(l,w*v) for dest,v in self.held
                             for l,w in (self.glottal if dest == 2 else ((dest,1.),))]
            if self.jets:
                velocity = sum(u[l]*w for l,w in self.site)
                drop = sum((p[l-1]-p[l])*w for l,w in self.site)
                area = sum(self.last_area[l]*w for l,w in self.probe) if self.last_area is not None else 0.
                scale = self.active*_round_noise(velocity,area)
                power = _smooth(30.,260.,self._sqrt(max(0.,drop*velocity)))
                for site,gain,band,state in self.jets:
                    amp = scale*gain
                    target = amp*power
                    state[5] += (self.attack if target>state[5] else self.release)*(target-state[5])
                    if target>1.e-9:
                        state[6] = -1. if velocity<0 else 1.
                    way = -1. if state[6]<0 else 1.
                    level = way*band[j]*(amp+self.vortex*(state[5]-amp))
                    for l,w in (self.back if way<0 else site):
                        self.held.append((l,w*level))
        for dest,value in self.held:
            force[dest] += value

