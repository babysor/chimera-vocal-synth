"""A5. A staggered fold/tract step, with the existing A4 replay and noise clock."""
import ctypes as ct

import numpy as np

from . import a5_folds as fold, solver_36cell_f64 as s
from .excitation import Sources


class Block(ct.Structure):
    _fields_ = ([(k, ct.c_int) for k in 'n sub stabilized hop start'.split()]
                + [(k, ct.c_void_p) for k in
                   ('parent order degree area dx minimum cap diagonal frames g R forward '
                    'backward t Z history lastL live state aperture tape stats').split()]
                + [('duct',ct.c_double), ('slit',ct.c_double)])


class ClosedLoop:
    """Own the 21 fold words and the aperture lag for a continuous stream."""
    def __init__(self, params, frames, mode='stabilized', *, hop=128, state=None,
                 record=False):
        if mode not in ('stabilized','legacy') or hop not in (1,128,480):
            raise ValueError('expected a 96 kHz solver with held or per-tick controls')
        self.mode, self.hop, self.record = mode, hop, record
        self.frames = np.ascontiguousarray(frames, np.float64)
        if (self.frames.ndim!=2 or self.frames.shape[1]!=fold.NF
                or not np.isfinite(self.frames).all()
                or np.any(self.frames[:,[0,fold.GLOT_FRAME_NAMES.index('period_scale')]]<=0)):
            raise ValueError('invalid V6 controls')
        profile = fold.pack(params['glottis'],fold.GLOT_V6_NAMES)
        reset = fold.initial() if state is None else np.asarray(state,np.float64).reshape(fold.NS)
        if not np.isfinite(reset).all() or reset[fold.GLOT_STATE_NAMES.index('cycle_period_scale')]<=0:
            raise ValueError('invalid initial fold state')
        self.work = np.r_[reset,np.empty(fold.NF),profile,0.]
        self.state = self.work[:fold.NS]
        self.stats = np.array([0.,0.,0.,0.,0.,np.inf])
        self.previous = None
        self.count = self.invalid_pivots = 0
        self.max_ag = self.max_change = 0.
        self.snapshots = []
        self.lib = fold.library()
        self.lib.begin_tick.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p]
        self.lib.pressure_tick.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]

    def bind(self, tract, c, start, diagonal, Z, prev, live):
        topo = tract.topo
        count, n = c.area.shape
        if (tract.dt!=s.H or n!=topo.n or n>88 or start!=self.count
                or start+count>len(self.frames)*self.hop
                or (self.mode!='legacy' and topo.grid!=s.GRID)):
            raise ValueError('inconsistent grid, clock, tick or frame count')
        self._lag = self.previous
        self.ag = np.empty(count)
        self.tape = np.empty((count,fold.NX)) if self.record else None
        if self.record:
            self.diagonal, self.history = diagonal, prev
            self.snapshots = []
            self.increments = np.empty_like(diagonal)
        c.t = np.empty_like(c.cap)
        dims = tract.params['dimensions']
        # Keep owning references through both bound calls. No pointer to a
        # temporary ndarray or a strided column may escape to the C routine.
        arrays = [topo.parent.astype(np.int32),np.array([*topo.order,topo.tr],np.int32),
                  topo.degree,c.area,c.dx,c.minimum,c.cap,diagonal,self.frames,
                  c.inv_l,c.R,c.forward,c.backward,c.t,Z,prev,tract.last_L,live,
                  self.work,self.ag,self.tape,self.stats]
        for j,x in enumerate(arrays):
            dtype = np.int32 if j<2 else (np.bool_ if x is live else np.float64)
            if x is not None and (x.dtype!=dtype or not x.flags.c_contiguous):
                raise TypeError('A5 block requires contiguous physical arrays')
        block = Block(n,topo.fo-1,self.mode=='stabilized',self.hop,start,
                      *(None if a is None else a.ctypes.data for a in arrays),
                      dims['duct'],dims['slit'])
        ptr = ct.byref(block)
        begin, pressure = self.lib.begin_tick, self.lib.pressure_tick
        def step(i,p):
            if begin(ptr,i,p.ctypes.data):
                raise FloatingPointError(f'nonfinite folds at tick {start+i}')

        def solve(i,u,rhs):
            rc = pressure(ptr,i,u.ctypes.data,rhs.ctypes.data)
            if rc<0:
                raise FloatingPointError(f'nonfinite flow at tick {start+i}')
            if rc:
                self.invalid_pivots += 1
                raise ArithmeticError(f'invalid SPD pivot at tick {start+i}, node {rc-1}')
            if self.record:
                self.increments[i] = rhs
            if i==count-1:
                self.previous = self.ag[-1]
                self.count += count
                self.max_ag = max(self.max_ag,float(self.ag.max()))
                self.max_change = max(self.max_change,float(abs(np.diff(self.ag,prepend=self.lag(0))).max()))
            return rhs
        self._owners = arrays
        return step, solve

    def lag(self,i):
        if i:
            return self.ag[i-1]
        return self.ag[0] if self._lag is None else self._lag

    def save(self,*values):
        self.snapshots.append(tuple(np.copy(v) for v in values))

    def diagnostics(self,tract):
        flow,edges,active,maximum,glot,least = self.stats
        if not self.count or not np.isfinite(self.stats).all() or not self.max_change:
            raise ArithmeticError('empty, invalid or static replay')
        return dict(steps=self.count, nodes=tract.topo.n, peak_pressure=tract.peak,
                    peak_flow=flow, peak_ag=self.max_ag, max_ag_change=self.max_change,
                    active_steps=int(active), edge_ticks=int(edges), mean_edges=edges/self.count,
                    max_edges=int(maximum), glottal_spd_steps=int(glot), branches=tract.active,
                    min_pivot=least, pivots=self.count*tract.topo.n, nonpositive=self.invalid_pivots)


def sample_lung(pressure, start, stop):
    i,r = np.divmod(np.arange(start,stop),128)
    before = np.where(i,pressure[i-1],0.)
    return before+(pressure[i]-before)*((r+1)/128)


def render(tr, params, frames, mode, block_size=2048):
    """Same measured interfaces, lung, geometry and excitation rules as A4.

    Neither feedback nor lag uses recorded Ag. Only legacy accepts a native
    topology. The unified path always has 88 nodes.
    """
    geom = s.simulation_geometry(s.from_trace(tr,params),mode)
    state = s.AcousticState(s.topology(geom.grid),params,s.H,geom.mesh)
    loop = ClosedLoop(params,frames,mode)
    drive = Sources(tr,params,geom.grid,1,mesh=geom.mesh)
    q = np.empty(2*len(tr.wav))
    for start in range(0,len(q),block_size):
        stop = min(start+block_size,len(q))
        g = s.interpolate(geom,start,stop,1)
        lung = sample_lung(tr.aux['p_lung_target'],start,stop)
        c = s.coefficients(g,params,None,mode)
        q[start:stop] = state.block(c,lung,sources=drive,start=start,loop=loop)
    return q,loop.diagnostics(state)
