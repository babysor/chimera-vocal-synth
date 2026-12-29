"""A2/A3. Staggered FP64 volume flows (cm³/s) and pressures (dyn/cm²).

Each node owns one incoming edge, including the lung reservoir. Columns of
B are +1 at that node and -1 at its parent, or just +1 for the reservoir.
All unified paths have 88 unknowns. Only the explicit legacy comparator
takes a native trace grid. No length clamping or per-body topology dispatch.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg.lapack import dposv, dptsv

FS, C, RHO, MU = 96000, 35000., .00114, .000186
H, BULK = 1/FS, RHO*C*C
GRID = (18,18)
CLOSED = .0002
VIS = math.sqrt(RHO*MU*math.pi*700)*2*math.sqrt(math.pi)
MODES = ("stabilized", "substep", "rfc", "legacy")


def smooth(lo, hi, x):
    q = np.clip((x-lo)/(hi-lo), 0., 1.)
    return q*q*(3-2*q)


@dataclass(frozen=True)
class Geometry:
    area: np.ndarray
    volume: np.ndarray
    minimum: np.ndarray
    lengths: np.ndarray
    av: np.ndarray
    sub: np.ndarray
    grid: tuple = GRID
    mesh: object = None
    native: 'Geometry | None' = None

    def __post_init__(self):
        count = len(self.lengths)
        if (not count or self.grid not in (GRID, (15,16))
                or self.lengths.shape != (count,2) or self.av.shape != (count,)
                or self.sub.shape != (count,) or not np.all(self.lengths > 0)):
            raise ValueError("invalid physical geometry")
        for x in (self.area, self.volume, self.minimum):
            if x.shape != (count,sum(self.grid)):
                raise ValueError("use native widths without padding")
        for x in (self.area, self.volume, self.minimum, self.lengths, self.av, self.sub):
            if x.dtype != np.float64 or not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("geometry requires finite nonnegative FP64 inputs")

    def unified(self):
        """Original equal-spacing overlap control, retained for paired ablations."""
        if self.grid == GRID:
            return self
        parts = []
        i = 0
        for n in self.grid:
            # Integer endpoints avoid a one-ulp overlap spreading a closure.
            left = np.arange(n)*18
            dst = np.arange(18)[:,None]*n
            overlap = np.maximum(0, np.minimum(dst+n,left+18)-np.maximum(dst,left))
            weights = overlap/n
            sl = slice(i, i+n)
            a, v, m = (x[:,sl] for x in (self.area,self.volume,self.minimum))
            inv = np.divide(1., a, where=a>0., out=np.zeros_like(a)) @ weights.T
            closed = (a == 0) @ (overlap.T > 0)
            ha = np.divide(1., inv, where=~closed, out=np.zeros_like(inv))
            mi = np.column_stack([m[:,o>0].min(1) for o in overlap])
            parts.append((ha, v @ weights.T, mi))
            i += n
        return Geometry(*(np.column_stack(pair) for pair in zip(*parts)),
                        self.lengths, self.av, self.sub)


def from_trace(tr, params):
    return Geometry(tr.area, tr.volume, np.minimum(tr.minimum,tr.area), tr.lengths,
                    tr.extra[:,2]*params["nasal_coupling"], tr.aux["sublingual_area"], tr.grid)


def uniform(params, lengths=None, area=2., av=.1, grid=GRID):
    d = params["dimensions"]
    if lengths is None:
        lengths = d["ph_len"], d["or_len"]
    x = np.array(lengths, dtype=np.float64, ndmin=2)
    a = np.full((len(x),sum(grid)), area, np.float64)
    return Geometry(a, a.copy(), a.copy(), x, np.full(len(x),av,dtype=np.float64),
                    np.full(len(x),params["body"]["sublingual"]*d["scale"]**2), grid)


def face_weights(position_cm, lengths, grid=GRID):
    """Linear partition of unity on physical faces, including the connector."""
    ph, oral = grid
    p, o = np.moveaxis(np.asarray(lengths,np.float64), -1, 0)
    s = np.asarray(position_cm, np.float64)
    if np.any((s<0) | (s>p+o)) or not np.isfinite(s).all():
        raise ValueError("source outside tract")
    j = np.where(s<=p, s*ph/p, ph+(s-p)*oral/o)
    return np.maximum(0., 1-abs(np.clip(j,1,ph+oral-1)[...,None]-np.arange(1,ph+oral)))


class Topology:
    def __init__(self, grid):
        self.grid = grid
        ph, oral = grid
        po = self.po = ph+oral
        tr = self.tr = po+22
        fo = self.fo = tr+18
        n = self.n = fo+12
        self.rad = np.array([po-1,tr-1])
        pir = round(2.6/8.8*ph)
        self.ports = np.array([tr,0,po,fo+3,*range(fo+6,n)])
        self.parent = np.arange(n)-1
        self.parent[fo] = pir
        self.parent[self.ports] = [n,fo-1,ph-1,pir,round(4.2/8.8*ph),1,
                                   ph+int(oral*.68),ph+int(oral*.42),po+10,po+4]
        self.series = np.ones(n, bool)
        self.series[self.ports] = False
        self.B = np.eye(n)
        self.B[self.parent.clip(max=n-1),np.arange(n)] -= 1.
        self.B[-1,tr] = 0.  # reservoir has no dynamic row
        self.absB = abs(self.B)
        self.degree = self.absB.sum(1)
        self.order = [*range(n-1,fo-1,-1), *range(tr-1,po-1,-1),
                      *range(po-1,-1,-1), *range(fo-1,tr,-1)]
        self.perim = np.array([1.25]*ph+[1.5]*oral+[3.2]*22+[1.]*18+
                              [1.3]*6+[1.2,1.4,1.3,1.5,0.,1.4])
        self.vper = self.perim.copy()
        self.vper[po:tr] *= 2.1
        self.branches = dict(pharynx=slice(0,ph), oral=slice(ph,po), nasal=slice(po,tr),
                             trachea=slice(tr,fo), piriform=slice(fo,fo+6), sides=slice(fo+6,n))


@lru_cache(None)
def topology(grid=GRID):
    if grid not in (GRID,(15,16)):
        raise ValueError("unsupported grid")
    return Topology(grid)


def side_geometry(params):
    b, d = params["body"], params["dimensions"]
    k = b["k"]
    u = (np.arange(22)+.5)/22
    nose = np.select([u<.18,u<.75,u<.90], [2.6,2-.6*(u-.18),1.4], 1.)
    sides = k*np.cbrt([.50,.28,.85,1.35,14.,7.])
    length = b["fossa_len"]*k/3
    ratio = b["fossa_asym"]
    dx = np.r_[np.full(22,d["nasal_len"]/22), np.full(18,d["trachea_len"]/18),
               np.full(3,length*ratio), np.full(3,length/ratio), sides]
    a = np.r_[nose*k*k, np.full(18,2.5*k*k*b["trachea_area_scale"]),
              np.full(6,.5*b["fossa_area"]*k*k), sides**2]
    return dx, a


def shoulder(x, budget, derivatives=False):
    """RFC §3.2 exact C1 upper positive part, x = H²/(4*.97²*L)."""
    alpha = 1-(.93/.97)**2
    delta = alpha*budget
    z = x-budget
    w = np.clip((z+delta)/(2*delta),0.,1.)
    t = np.where(z >= delta, z, delta*w*w)
    if derivatives:
        return t, w, -w+alpha*w*(1-w)
    return t


def edge_budget(topo, cap):
    d = topo.degree/cap
    return 1/(d + d[...,topo.parent.clip(max=topo.n-1)]*(topo.parent!=topo.n))


def pressure_matrix(topo, cap, t):
    return np.diag(cap)+(topo.B*t)@topo.B.T


def courant_bound(topo, cap, inv_l, t, dt=H):
    """Actual frozen modal Courant, independent of the edgewise proof."""
    K = (topo.B*inv_l)@topo.B.T
    M = pressure_matrix(topo,cap,t)
    return dt*.5*math.sqrt(eigvalsh(K,M,subset_by_index=(topo.n-1,topo.n-1))[0])


def explicit_certificate(topo, cap, inv_l, dt):
    """Normalized tree LDL pivots of D_C - H² B L^-1 B^T/(4*.97²).

    Positive pivots certify the full graph, including the reservoir. A C1
    safety weight becomes 1 before any pivot reaches zero. Eliminate leaves
    first. Freeze failed rows at weight 1 without dividing by small pivots.
    """
    x = inv_l*(dt*dt/(4*.97**2))
    diag = cap-x@topo.absB.T
    keep = np.ones(len(cap))
    for i in topo.order:
        pivot = diag[:,i]
        eps = .05*cap[:,i]
        keep *= smooth(0., 1., pivot/eps)
        # After a nonpositive pivot the correction is already forced on.
        # Every positive pivot has to be used exactly for the certificate.
        diag[:,topo.parent[i]] -= x[:,i]**2/np.where(pivot>0,pivot,cap[:,i])
    return 1-keep*smooth(0., .05, diag[:,topo.tr]/cap[:,topo.tr])


def require_explicit_stability(topo, cap, inv_l, dt):
    """Reject a supercritical explicit step. Never shorten organs or change mode."""
    # At .97*dt the certificate tests the exact unit Courant boundary.
    weight = explicit_certificate(topo,cap,inv_l,.97*dt)
    bad = np.flatnonzero(weight==1)
    if len(bad):
        i = bad[0]
        nu = courant_bound(topo,cap[i],inv_l[i],np.zeros(topo.n),dt)
        if nu>=1.:
            raise ValueError(f"explicit mode unstable at row {i}: modal Courant {nu:.10f}")
        # A positive pivot within machine epsilon of zero can round to 1.
        for i in bad[1:]:
            if courant_bound(topo,cap[i],inv_l[i],np.zeros(topo.n),dt)>=1.:
                raise ValueError(f"explicit mode unstable at row {i}")


def stabilize(topo, cap, inv_l, dx, dt, mode):
    if mode in ("substep", "legacy"):
        return np.zeros_like(inv_l)
    if mode not in ("stabilized", "rfc"):
        raise ValueError(mode)
    t = shoulder(inv_l*(dt*dt/(4*.97**2)), edge_budget(topo,cap))
    if mode == "rfc":
        return t
    # The sufficient fixed-degree bound overcharges a junction even for a
    # long, safe adult. Allow an explicit region only with a graph certificate.
    # For any cell >= .97, use the full RFC correction, without further checks.
    safe = np.prod(1-smooth(.93,.97,C*dt/dx), axis=1)
    rows = np.flatnonzero((safe>0) & (t.max(1)>0))
    if len(rows):
        protect = explicit_certificate(topo,cap[rows],inv_l[rows],dt)
        t[rows] *= (1-safe[rows]*(1-protect))[:,None]
    return t


@dataclass
class Coefficients:
    dx: np.ndarray
    area: np.ndarray
    volume: np.ndarray
    minimum: np.ndarray
    cap: np.ndarray
    inv_l: np.ndarray
    t: np.ndarray
    R: np.ndarray
    forward: np.ndarray
    backward: np.ndarray
    junction: np.ndarray


def coefficients(geom, params, ag, mode="stabilized"):
    """Batched physical coefficients. None defers the fold edge and t to A5."""
    if mode not in MODES or (geom.grid != GRID and mode != "legacy"):
        raise ValueError("native grids allowed only in legacy comparator")
    topo = topology(geom.grid)
    b, d = params["body"], params["dimensions"]
    k = b["k"]
    dt = H/(2 if mode == "substep" else 1)
    po, n, ports = topo.po, topo.n, topo.ports
    rows = len(geom.area)
    sd, sa = side_geometry(params)
    A, V, amin, dx = (np.empty((rows,n)) for _ in range(4))
    if geom.mesh is None:
        dx[:,:po] = np.repeat(geom.lengths/geom.grid,geom.grid,axis=1)
    else:
        dx[:,:po] = np.repeat(geom.lengths/geom.mesh.grid,geom.grid,axis=1)*geom.mesh.widths
    dx[:,po:] = sd
    A[:,po:] = V[:,po:] = amin[:,po:] = sa
    A[:,:po], V[:,:po], amin[:,:po] = geom.area, geom.volume, np.minimum(geom.minimum,geom.area)
    idx = np.minimum(topo.parent,n-1)
    cell = amin >= CLOSED
    live = cell & cell[:,idx]
    a = np.maximum(A,CLOSED)
    half = dx/a
    Z = topo.vper*half/np.sqrt(a)
    R = .5*VIS*(Z+Z[:,idx])
    L = .5*RHO*(half+half[:,idx])
    inv_min = 1/np.maximum(amin,CLOSED)
    ef = np.maximum(0.,inv_min[:,idx]-1/a)**2
    eb = np.maximum(0.,inv_min-1/a[:,idx])**2
    fwd, back = .5*RHO*(ef+.1*eb), .5*RHO*(eb+.1*ef)

    ap = np.empty((rows,len(ports)))
    ap[:] = np.array([2.5,0.,0.,.5*b["fossa_area"],b["vallecula"],b["ventricle"],
                      b["sublingual"],b["buccal"],b["maxillary"],b["sphenoid"]])*k*k
    if ag is not None:
        ap[:,1] = ag
    ap[:,2], ap[:,6] = geom.av, geom.sub
    if not np.isfinite(ap).all() or np.any(ap<0):
        raise ValueError("invalid port area")
    live[:,topo.tr] = True
    live[:,ports] &= ap>=CLOSED
    ap = np.maximum(ap,CLOSED)
    neck = np.array([1.,d["duct"], k, .35*k,.45*k,.30*k,.50*k,.60*k,.50*k,.45*k])
    L[:,ports] = RHO*neck/ap
    L[:,ports[:3]] += .5*RHO*(half[:,ports[:3]] +
                               np.column_stack([np.full(rows,.01),half[:,idx[ports[1:3]]]]))
    R[:,ports] = VIS*neck/(ap**1.5)
    R[:,0] = 12*MU*d["duct"]*d["slit"]**2/ap[:,1]**3
    R[:,topo.tr] += .5*RHO*C/ap[:,0]
    fwd[:,ports] = back[:,ports] = 0.
    for j, kin, ex in ((1,.37,1.),(2,.3,.8)):
        i = ports[j]
        for out, downstream in ((fwd,i),(back,idx[i])):
            ratio = np.maximum(0.,1-ap[:,j]/a[:,downstream])
            out[:,i] = .5*RHO*(kin+ex*ratio**2)/ap[:,j]**2
    inv_l = live/L
    # Junction membership includes closed glottal/velum neighbors. Physical
    # volume is never overwritten by the separate numerical junction floor.
    present = np.ones_like(live)
    present[:,ports[3:]] = live[:,ports[3:]]
    junction = (present@topo.absB.T) >= 3
    cap = np.maximum(dx*np.maximum(V,.02)/BULK, junction*(dt*dt/2.4)*(inv_l@topo.absB.T))
    if ag is None:
        # Both glottal endpoints have degree two: neither cap floor can
        # depend on the pending edge. The graph certificate DOES depend on it.
        if junction[:,[0,topo.fo-1]].any() or mode not in ("stabilized","legacy"):
            raise ValueError("cannot defer this port")
        R[:,0] = fwd[:,0] = back[:,0] = 0.
        t = None
    else:
        t = stabilize(topo,cap,inv_l,dx,dt,mode)
    result = Coefficients(dx,A,V,amin,cap,inv_l,t,R,fwd,back,junction)
    if geom.native is not None:
        from .resampling import face_loss
        face_loss(result,geom.native,geom.mesh.faces)
    return result


def pressure_plan(topo, diagonal, coupling):
    """Prepare diagonal, chain and off-chain pressure systems, batched in time."""
    di = diagonal + coupling@topo.absB.T
    off = coupling.copy()
    extra = np.flatnonzero((topo.parent!=np.arange(topo.n)-1) & (topo.parent!=topo.n))
    off[:, np.append(extra,topo.tr)] = 0.
    # If a branch couples, solve only the connected rows plus the other
    # active chains as one small SPD block. All other elements stay scalar.
    kind = (coupling.max(1)>0).astype(int) + (coupling[:,extra].max(1)>0)
    return di, -off[:,1:].copy(), kind


def pressure_solve(topo, diag, off, coupling, kind, rhs):
    if kind == 0:
        return rhs/diag
    if kind == 1:
        _,_,x,info = dptsv(diag,off,rhs)
    else:
        edges = np.flatnonzero(coupling)
        nodes = np.union1d(edges,topo.parent[edges])
        nodes = nodes[nodes<topo.n]
        A = np.diag(diag[nodes])
        left = np.searchsorted(nodes,topo.parent[edges])
        right = np.searchsorted(nodes,edges)
        keep = left<len(nodes)
        A[left[keep],right[keep]] = A[right[keep],left[keep]] = -coupling[edges[keep]]
        _,sol,info = dposv(A,rhs[nodes],overwrite_b=True)
        x = rhs/diag
        x[nodes] = sol
    if info:
        raise ArithmeticError(f"pressure factorization failed: {info}")
    return x


def momentum(force, impedance, quadratic, live):
    """Stable signed root of Z u + K |u| u = force. K may be zero."""
    return live*(2*force)/(impedance+np.sqrt(impedance**2+4*quadratic*abs(force)))


def acoustic_step(topo, cap, inv_l, t, p, u, dt=H, drive=0., flow=0., loss=0.,
                  forward=0., backward=0., load=0., history=None):
    """One discrete acoustic step, also the differentiable test harness.

    loss and the directional quadratic coefficients are series elements.
    load and flow are the diagonal and RHS of the passive companion models.
    history is min(L_prev,L)/dt, or L/dt in the stationary case.
    """
    live = inv_l>0
    inertial = 1/(np.where(live,inv_l,1.)*dt)
    prev = inertial if history is None else history
    force = drive+prev*u-topo.B.T@p
    v = momentum(force,inertial+loss,np.where(force<0,backward,forward),live)
    coupling = t/dt
    di,off,kind = pressure_plan(topo, (cap/dt+load)[None], coupling[None])
    dp = pressure_solve(topo,di[0],off[0],coupling,kind[0],topo.B@v+flow)
    return p+dp, v


def _fixed(topo, params, dt, mesh=None):
    b = params["body"]
    ph, oral = topo.grid
    po, tr, fo, n = topo.po, topo.tr, topo.fo, topo.n
    pi = math.pi
    masses = np.array([3.2*b["wall_mass_scale"]]*ph+[2.1*b["wall_mass_scale"]]*oral+
                      [1.]*22+[.6]*18+[2.1]*10+[1.,1.])
    resist = np.array([b["pharynx_R"]]*ph+[b["oral_R"]]*oral+[3000.]*22+
                      [1000.]*18+[800.]*10+[0.,3000.])
    spring = np.array([3e5]*po+[1e6]*40+[3e5]*10+[0.,1e6])
    mi, wi = masses/dt-.5*resist, 1/(masses/dt+.5*resist)
    w = 2*pi*b["mucosa_hz"]
    mass = b["mucosa_Q"]*b["mucosa_R"]/w
    ui, uw = mass/dt-.5*b["mucosa_R"], 1/(mass/dt+.5*b["mucosa_R"])
    mu = np.array([1.]*ph+[b["oral_mucosa"]]*oral+[0.]*(n-po))
    radiating = np.array([.26]*po+[0.]*22+[b["trachea_rad"]]*18+[0.]*(n-fo))
    def rc(name):
        t = 2*pi*dt*b[name+"_hz"]
        return t/(1+t)
    hot = np.arange(n) < tr-1
    hot[po-1] = False
    ah, al, va = rc("thermal"), rc("thermal_lo"), rc("visc_hi")
    thermal = hot*b["thermal_g"]*(1-ah), hot*b["thermal_lo_g"]*(1-al)
    sections = topo.grid if mesh is None else mesh.grid
    up, uo = (np.linspace(0,1,ncells) for ncells in sections)
    b2 = b["mod0_b2_scale"]*np.r_[.65*smooth(.45,.88,up),.85*(1-smooth(.40,.78,uo))]
    b3 = b["mod0_b3_scale"]*np.r_[.65*smooth(.55,.95,up),
                                 smooth(.04,.20,uo)*(1-smooth(.68,.90,uo))]
    if mesh is not None:
        # Carry the same distributed RLC material through the volume mesh.
        b2,b3 = mesh.cells@b2, mesh.cells@b3
    omega = 2*pi*np.array([[1760.],[2950.]])
    r = np.array([[760.],[580.]])
    mass = np.array([[1.40],[2.25]])*r/omega
    elastic = mass*omega**2
    gi = 1/(r+2*mass/dt+.5*elastic*dt)
    cv = r-2*mass/dt+.5*elastic*dt
    return ((mi,wi,spring,mu,ui,uw,mass_mucosal_spring(b),radiating), (ah,al,va,*thermal),
            (np.stack([b2,b3]),gi,cv,elastic))


def mass_mucosal_spring(b):
    return b["mucosa_Q"]*b["mucosa_R"]*(2*math.pi*b["mucosa_hz"])


def interpolate(g, start, stop, factor):
    """Native control() to next() ramp, including the partial last frame."""
    tick = np.arange(start,stop)
    j, r = np.divmod(tick,128*factor)
    i = np.maximum(0,j-1)
    frac = (r+1)/(128*factor)
    def sample(x):
        w = frac[:,None] if x.ndim == 2 else frac
        return x[i]+w*(x[j]-x[i])
    raw = None if g.native is None else interpolate(g.native,start,stop,factor)
    return Geometry(*(sample(x) for x in (g.area,g.volume,g.minimum,g.lengths,g.av,g.sub)),
                    g.grid,g.mesh,raw)


def _motion(vol, amin, po, old_vol, k, dt, neighbors, trapped, low_state):
    """Moving-volume forcing with narrow-cell redistribution and two 60 Hz poles."""
    from scipy.signal import lfilter
    raw = (np.vstack((old_vol,vol[:-1]))-vol)/dt
    vmin = np.minimum.accumulate(amin[:,:po][:,::-1],axis=1)[:,::-1]
    raw[:,:po] *= 1-.75*smooth(.15*k*k,.60*k*k,vmin)
    eligible = amin>=.12
    share = raw*(1-smooth(0.,.12,amin))
    kept = raw-share
    count = eligible@neighbors.T
    # Only genuinely trapped donors have temporal state.
    blocked = ~eligible & (count==0)
    rel = np.zeros_like(kept)
    for j in np.flatnonzero(blocked.any(0) | (trapped!=0)):
        stored = trapped[j]
        for i, hold in enumerate(blocked[:,j]):
            if hold:
                stored += dt*share[i,j]
            else:
                rel[i,j] = stored/.0005
                stored -= dt*rel[i,j]
        trapped[j] = stored
    share += rel*~eligible
    share /= np.maximum(1.,count)
    spill = kept+eligible*(rel+share@neighbors.T)
    pole = -math.expm1(-2*math.pi*60*dt)
    for i in range(2):
        spill, low_state[i] = lfilter([pole],[1.,pole-1],spill,axis=0,zi=low_state[i])
    return spill, vol[-1].copy()


class AcousticState:
    """Passive companion and staggered acoustic states, owned by a single replay."""
    def __init__(self, topo, params, dt, mesh=None, arm=None):
        self.topo, self.params, self.dt = topo, params, dt
        self.fixed = _fixed(topo,params,dt,mesh)
        n = topo.n
        self.p, self.u, self.mem, self.w, self.y, self.mw, self.my, self.th, self.tl = np.zeros((9,n))
        self.last_L = np.zeros(n)
        self.trapped = np.zeros(n)
        self.low_state = np.zeros((2,1,n))
        self.wall_lp = self.nose = self.lungmem = 0.
        self.r_v, self.r_y = np.zeros((2,2,topo.po))
        self.j, self.last_lr = np.zeros((2,2))
        self.last_vol = None
        self.peak = 0.
        self.active = {key:0 for key in topo.branches}
        self.neighbors = topo.absB@topo.absB.T
        np.fill_diagonal(self.neighbors,0.)
        for i,name in zip(topo.ports[4:], ("vallecula","ventricle","sublingual","buccal","maxillary","sphenoid")):
            if not params["body"][name]:
                self.neighbors[i,topo.parent[i]] = self.neighbors[topo.parent[i],i] = 0.

        if arm is None and mesh is not None and mesh.bisect:
            from .resampling import DEFAULT
            arm = DEFAULT
        self.seals = {}
        self.motion_map = None
        if mesh is not None and arm in ('bisect_seal','bisect_both'):
            for j in np.flatnonzero(mesh.faces.sum(1)==0)+1:
                # Two equal-volume halves of the same closed cell see only
                # the two outer neighbors. Neither half hosts a branch.
                self.seals[j-1] = self.seals[j] = j-1
        if mesh is not None and arm in ('bisect_motion','bisect_both'):
            # Restrict extensive volumes to measured cells before the native
            # narrow-cell/trapped-flow rule. Distribute the resulting flow by dx.
            po = sum(mesh.grid)
            n = po+topo.n-topo.po
            gather = np.zeros((topo.n,n))
            gather[:topo.po,:po] = mesh.cells
            gather[topo.po:,po:] = np.eye(n-po)
            links = gather.T@self.neighbors@gather
            np.fill_diagonal(links,0.)
            scatter = gather/gather.sum(0)
            self.motion_map = po,gather,scatter,links
            self.trapped = np.zeros(n)
            self.low_state = np.zeros((2,1,n))

    def moving_flow(self,c):
        vol = c.dx*np.maximum(.02,c.volume)
        amin,po,neighbors = c.minimum,self.topo.po,self.neighbors
        if self.motion_map is not None:
            po,gather,scatter,neighbors = self.motion_map
            vol,amin = vol@gather,amin@scatter
        if self.last_vol is None:
            self.last_vol = vol[0]
        flow,self.last_vol = _motion(vol,amin,po,self.last_vol,self.params["body"]["k"],
                                     self.dt,neighbors,self.trapped,self.low_state)
        return flow if self.motion_map is None else flow@scatter.T

    def block(self, c, lung, *, sources=None, start=0, impulse=None, probe=None, local=None,
              loop=None):
        """Advance a bounded block. No checkpoint or time-state reset at block boundaries."""
        topo, dt, b = self.topo, self.dt, self.params["body"]
        (mi,wi,kw,mu,ui,uw,uk,skin),(ah,al,va,th,tl),(bands,gi,cv,elastic) = self.fixed
        po, tr, fo, rad = topo.po, topo.tr, topo.fo, topo.rad
        k = b["k"]
        count = len(c.area)
        if (loop is None) != (c.t is not None) or (loop is not None and local is not None):
            raise ValueError("deferred port requires the closed-loop 96 kHz step")
        live = c.inv_l>0
        L = 1/np.where(live,c.inv_l,1.)
        # Inertance is retained across closed samples. A closed link carries zero flow.
        prev = np.minimum(np.vstack((self.last_L,L[:-1])),L)/dt
        last_L = self.last_L
        self.last_L = L[-1].copy()
        hf = c.R*((1-va)*b["visc_hi_scale"]*topo.series)
        Z = L/dt+c.R+hf
        exchange = None if local is None else local.prepare(c, prev, L, Z, dt)
        cell = c.minimum>=CLOSED
        surf = (2*math.sqrt(math.pi)*topo.perim)*c.dx*np.sqrt(np.maximum(c.volume,.02))
        flow = self.moving_flow(c)
        if impulse is not None:
            flow[:,0] += impulse
        are = np.maximum(.0001,c.area[:,rad])*[1.35,1.]
        lr = (8*RHO/(3*math.pi))*np.array([b["lip_baffle"],1.])/np.sqrt(math.pi*are)
        hr = .5*dt/lr
        gr = (9*math.pi**2/(256*RHO*C))*are
        load = .5*hr+gr
        gt, gl = surf*th, surf*tl
        diagonal = c.cap/dt+gt+gl
        diagonal[:,rad] += load
        has_rlc = bands.any()
        if has_rlc:
            sc = (c.dx[:,:po]*np.maximum(c.volume[:,:po],.02)*
                  smooth(.16*k*k,.45*k*k,c.area[:,:po]))
            diagonal[:,:po] += sc*(bands*gi).sum(0)
        if loop is None:
            cp = c.t/dt
            di, off, kinds = pressure_plan(topo,diagonal,cp)
        else:
            self.last_L[0] = last_L[0]
            if loop.record:
                loop.last_L0 = last_L.copy()
                loop.sources = sources
            step, solve = loop.bind(self,c,start,diagonal,Z,prev,live)
        rac = .5*RHO*C/(2.5*k*k)
        rex = rac-.8*.980665/k**3
        la = -math.expm1(-rex*k*dt/.0052)
        hp = -math.expm1(-2*math.pi*b["wall_rad_hp_hz"]*dt)
        npole = -math.expm1(-2*math.pi*3800*dt)
        shut = math.exp(-dt/.00208)
        decay = .96**(dt/H)
        relax = 1-.98**(dt/H)
        blocked = ~cell[:,:po].all(1)
        p,u,w,y,mw,my = self.p,self.u,self.w,self.y,self.mw,self.my
        t1,t2,x = self.th,self.tl,self.mem
        j,old_lr,nose,lungmem,wl = self.j,self.last_lr,self.nose,self.lungmem,self.wall_lp
        rv,ry = self.r_v,self.r_y
        q = np.empty(count)
        B, Bt = topo.B, topo.B.T
        if sources is not None:
            gaps = c.minimum[:,:po] if probe is None else probe
            oa = np.minimum(gaps[:,:-1],gaps[:,1:])
            oa = np.pad(oa,((0,0),(1,0)))
        peaks = np.empty(count)
        for i in range(count):
            if loop is not None:
                step(i,p)
                if loop.record:
                    loop.save(p,u,x,w,y,mw,my,t1,t2,j,old_lr,rv,ry,lungmem)
            force = prev[i]*u+hf[i]*x-Bt@p
            if exchange is not None:
                exchange(i, force, p)
            force[tr] += lung[i]+rex*lungmem
            if sources is not None:
                if loop is None:
                    sources.inject(start+i, force, p, u)
                else:
                    sources.inject(start+i, force, p, u, ga=loop.lag(i))
                sources.last_area = oa[i]
            loss = np.where(force<0,c.backward[i],c.forward[i])
            u = momentum(force,Z[i],loss,live[i])
            lungmem += la*(u[tr]-lungmem)
            w = (mi*w+p-kw*y)*wi
            y += dt*w
            mw = (ui*mw+p-uk*my)*uw
            my += dt*mw
            rhs = B@u+flow[i]-surf[i]*(w+mu*mw)+gt[i]*(t1-p)+gl[i]*(t2-p)
            jr = j*np.where(old_lr>0,np.minimum(1.,old_lr/lr[i]),1.)
            rhs[rad] -= jr+2*load[i]*p[rad]
            if has_rlc:
                eq = gi*(p[:po]-cv*rv-2*elastic*ry)
                rhs[:po] -= sc[i]*((bands*(eq+gi*p[:po])).sum(0))
            if loop is None:
                dp = pressure_solve(topo,di[i],off[i],cp[i],kinds[i],rhs)
            else:
                dp = solve(i,u,rhs)
            if local is not None:
                local.finish(i, p, u, dp, di[i], hf[i], x)
            x += va*(u-x)
            pn = p+dp
            if blocked[i]:
                for node in np.flatnonzero(~cell[i,:po]):
                    if node in self.seals:
                        left = self.seals[node]
                        if node == left:
                            right = left+1
                            value = .5*(p[left]+p[right])
                            outer = []
                            if cell[i,left-1]:
                                outer.append(pn[left-1])
                            if cell[i,right+1]:
                                outer.append(p[right+1])
                            if outer:
                                value += relax*(sum(outer)/len(outer)-value)
                            pn[left] = pn[right] = value
                        continue
                    pn[node] = p[node]
                    if node == po-1:
                        pn[node] *= 1-relax
                    else:
                        other = np.flatnonzero(self.neighbors[node]*cell[i])
                        if len(other):
                            near = np.where((other<node) | ((other>=tr)&(other<fo)),
                                            pn[other],p[other]).mean()
                            pn[node] += relax*(near-p[node])
            jn = jr+hr[i]*(p[rad]+pn[rad])
            if cell[i,po-1]:
                old_lr = lr[i]
            else:
                jn[0] = shut*j[0]
                old_lr = np.array([old_lr[0],lr[i,1]])
            j = jn
            nose += npole*(j[1]+2*gr[i,1]*pn[tr-1]-nose)
            t1 += ah*(pn-t1)*cell[i]
            t2 += al*(pn-t2)*cell[i]
            if has_rlc:
                on = (bands*sc[i]>0)&cell[i,:po]
                vn = np.where(on,gi*pn[:po]+eq,decay*rv)
                ry = np.where(on,ry+.5*dt*(vn+rv),decay*ry)
                rv = vn
            p = pn
            wall = (skin*surf[i])@(.5*(w+(mi*w+p-kw*y)*wi))
            wl += hp*(wall-wl)
            q[i] = j[0]+nose+wall-wl
            peaks[i] = abs(p).max()
        if not np.isfinite(q).all() or not np.isfinite(peaks).all():
            raise FloatingPointError(f"nonfinite acoustic state in block at {start}")
        self.peak = max(self.peak,float(peaks.max()))
        self.p,self.u,self.w,self.y,self.mw,self.my = p,u,w,y,mw,my
        self.j,self.last_lr,self.nose,self.lungmem,self.wall_lp = j,old_lr,nose,lungmem,wl
        self.r_v,self.r_y = rv,ry
        for key,sl in topo.branches.items():
            self.active[key] += int((c.t[:,sl]>0).any(1).sum())
        return q


def simulation_geometry(g, mode, arm=None):
    """Select a transfer by input grid only. Identity means identical sample spacing."""
    if mode == "legacy":
        if arm is not None:
            raise ValueError("native reference takes no transfer")
        return g
    from . import resampling
    if mode not in MODES or (arm == "te_inherited" and mode != "substep") or (
            arm == "te_cert" and mode != "stabilized"):
        raise ValueError(f"incompatible clock and diagnostic {mode}/{arm}")
    return resampling.mapped(g,arm)


def impulse_response(g, params, mode, index=0, samples=4096, ag=0.):
    """Unit volume-flow impulse for a frozen tract, read out at 96 kHz."""
    fac = 2 if mode == "substep" else 1
    def freeze(x):
        raw = None if x.native is None else freeze(x.native)
        return Geometry(*(np.repeat(z[index:index+1],samples*fac,axis=0) for z in
                          (x.area,x.volume,x.minimum,x.lengths,x.av,x.sub)),x.grid,x.mesh,raw)
    x = freeze(simulation_geometry(g,mode))
    c = coefficients(x,params,ag,mode)
    state = AcousticState(topology(x.grid),params,H/fac,x.mesh)
    if mode=="substep":
        require_explicit_stability(state.topo,c.cap[:1],c.inv_l[:1],H/fac)
    impulse = np.zeros(samples*fac)
    impulse[:fac] = 1.
    y = state.block(c,np.zeros_like(impulse),impulse=impulse)
    return y[fac-1::fac],state.peak


def render(tr, params, mode, *, block_size=2048, arm=None):
    """Full trace replay. Return 96 kHz Q and diagnostics, no post-hoc alignment."""
    from .excitation import Sources
    from . import resampling as remap
    factor = 2 if mode == "substep" else 1
    native = from_trace(tr,params)
    geom = simulation_geometry(native,mode,arm)
    if native.grid == geom.grid:
        arm = None
    state = AcousticState(topology(geom.grid),params,H/factor,geom.mesh,arm)
    drive = Sources(tr,params,geom.grid,factor,arm,geom.mesh)
    count = len(tr.ag)*factor
    q = np.empty(count)
    pressure = tr.aux["p_lung_target"]
    corrections = 0
    if not block_size>0:
        raise ValueError("block size must be positive")
    for start in range(0,count,block_size):
        stop = min(start+block_size,count)
        g = interpolate(geom,start,stop,factor)
        ticks = np.arange(start,stop)
        frame, r = np.divmod(ticks,128*factor)
        t,w = np.divmod(ticks,factor)
        ag = tr.ag[t]
        if factor == 2:
            # Caused by the moving aperture, not an extra glottis evaluation.
            prev = tr.ag[np.maximum(t-1,0)]
            ag = np.where(w==0,.5*(prev+ag),ag)
        old = np.where(frame,pressure[frame-1],0.)
        lung = old+(pressure[frame]-old)*((r+1)/(128*factor))
        c = coefficients(g,params,ag,mode)
        probe = g.native.minimum if arm == 'ports_gap' else None
        if arm in ('face_loss','flux_gap','native_gap'):
            raw = interpolate(native,start,stop,factor)
            if arm != 'native_gap':
                remap.face_loss(c,raw)
            if arm != 'face_loss':
                probe = raw.minimum
        if arm in ('dual_R','dual_L'):
            remap.dual_coefficients(c,interpolate(native,start,stop,factor),arm,mode,H/factor)
        if arm in ('junction_R','junction_L'):
            remap.junction_coefficients(c,native.grid,arm,mode,H/factor)
        if arm == 'te_cert':
            c.t *= explicit_certificate(state.topo,c.cap,c.inv_l,H/factor)[:,None]
        if arm == 'te_inherited':
            # Counterfactual only: hold the 192 kHz solver and its junction
            # capacitance fixed. Add just the 96 kHz edge correction.
            cap96 = np.maximum(c.dx*np.maximum(c.volume,.02)/BULK,
                               c.junction*(H*H/2.4)*(c.inv_l@state.topo.absB.T))
            c.t = stabilize(state.topo,cap96,c.inv_l,c.dx,H,'stabilized')
        if mode=="substep":
            require_explicit_stability(state.topo,c.cap,c.inv_l,H/factor)
        corrections += int(np.any(c.t>0,axis=1).sum())
        q[start:stop] = state.block(c,lung,sources=drive,start=start,probe=probe)
    return q[factor-1::factor],dict(peak_pressure=state.peak, steps=count,
                                    active_steps=corrections, branches=state.active)

