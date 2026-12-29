"""Conservative transfers on the axial grid. Named controls are diagnostic arms."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import solver_36cell_f64 as s


@lru_cache(None)
def stencil(grid):
    """Rows map cell averages by length, columns spread point forces by distance."""
    ph, oral = grid
    dst = sum(s.GRID)
    src = sum(grid)
    W = np.zeros((dst,src))
    J = np.zeros((dst-1,src-1))
    left = right = 0
    for n,m in zip(grid,s.GRID):
        a = np.arange(n)*m
        b = np.arange(m)[:,None]*n
        W[right:right+m,left:left+n] = np.maximum(0,np.minimum(a+m,b+n)-np.maximum(a,b))/n
        for i in range(1,n+1):
            if left+i == src:
                break
            j,r = divmod(i*m,n)
            J[right+j-1,left+i-1] = 1-r/n
            if r:
                J[right+j,left+i-1] = r/n
        left += n
        right += m
    return W,J


@dataclass(frozen=True)
class Mesh:
    cells: np.ndarray
    faces: np.ndarray
    widths: np.ndarray
    grid: tuple
    bisect: bool


@lru_cache(None)
def port_mesh(grid, bisect=False):
    """Preserve the complete host cell at each physical port and each section end.

    Refine the intervening intervals uniformly. All locations are dimensionless
    within a section, so the map commutes with either moving length scale.
    """
    def landmarks(t):
        po = t.po
        return sorted({0,t.grid[0]-1,t.grid[0],po-1,int(t.parent[t.fo]),
                       *(int(j) for j in t.parent[t.ports] if j<po)})
    old,new = map(landmarks,(s.topology(grid),s.topology()))
    if len(old)!=len(new):
        raise ValueError("incompatible port landmarks")
    W = np.zeros((sum(s.GRID),sum(grid)))
    J = np.zeros((len(W)-1,W.shape[1]-1))
    dx = np.zeros(len(W))
    def interval(i,j,n,m):
        if not n and not m:
            return
        if not 0<n<=m:
            raise ValueError("port interval cannot be refined")
        if bisect and n<m:
            # Keep every measured interface, bisect central cells away from ports.
            # For an even interval the proximal central cell wins a distance tie.
            if m!=n+1:
                raise ValueError("expected one additional face in a port interval")
            k = (n-1)//2
            interval(i,j,k,k)
            W[j+k:j+k+2,i+k] = 1.
            dx[j+k:j+k+2] = .5
            J[j+k-1,i+k-1] = 1.
            interval(i+k+1,j+k+2,n-k-1,n-k-1)
            return
        a = np.arange(n)*m
        b = np.arange(m)[:,None]*n
        W[j:j+m,i:i+n] = np.maximum(0,np.minimum(a+m,b+n)-np.maximum(a,b))/n
        dx[j:j+m] = n/m
        for k in range(n):
            if i+k == 0:
                continue
            l,r = divmod(k*m,n)
            J[j+l-1,i+k-1] = 1-r/n
            if r:
                J[j+l,i+k-1] = r/n
    a = b = 0
    for i,j in zip(old,new):
        interval(a,b,i-a,j-b)
        interval(i,j,1,1)
        a,b = i+1,j+1
    for x in (W,J,dx):
        x.flags.writeable = False
    return Mesh(W,J,dx,grid,bisect)


def port_map(g, loss=True, bisect=False):
    if g.grid == s.GRID:
        return g
    mesh = port_mesh(g.grid,bisect)
    W = mesh.cells
    if bisect:
        # Copies of a single measured cell have exactly the same area fields.
        indices = W.argmax(1)
        return s.Geometry(g.area[:,indices],g.volume[:,indices],g.minimum[:,indices],
                          g.lengths,g.av,g.sub,mesh=mesh,native=g if loss else None)
    closed = (g.area == 0) @ (W.T>0)
    inv = np.divide(1.,g.area,where=g.area>0,out=np.zeros_like(g.area))@W.T
    a = np.divide(1.,inv,where=~closed,out=np.zeros_like(inv))
    m = np.column_stack([g.minimum[:,w>0].min(1) for w in W])
    return s.Geometry(a,g.volume@W.T,m,g.lengths,g.av,g.sub,
                      mesh=mesh,native=g if loss else None)


# Public replay default. Other arms are isolated one-factor controls.
DEFAULT = 'bisect_both'
ARMS = frozenset((
    'baseline','min','geometric','min_center','narrow','volume_linear',
    'face_loss','native_gap','flux_gap','dual_R','dual_L','junction_R','junction_L',
    'nearest_jet','nearest_probe','glottal_position','te_cert','te_inherited',
    'ports','ports_gap','bisect','bisect_raw','bisect_seal','bisect_motion','bisect_both',
))


def mapped(g, arm=None):
    arm = DEFAULT if arm is None else arm
    if arm not in ARMS:
        raise ValueError(f"unknown transfer {arm}")
    if arm in ('ports','ports_gap') or arm.startswith('bisect'):
        return port_map(g,not arm.endswith('_raw'),arm.startswith('bisect'))
    h = g.unified()
    if h is g or arm == 'baseline':
        return h
    W,_ = stencil(g.grid)
    pick = W.argmax(1)
    a,m,v = h.area,h.minimum,h.volume
    if arm == 'min':
        a = np.column_stack([g.area[:,w>0].min(1) for w in W])
    if arm == 'geometric':
        a = np.exp(np.log(np.where(g.area>0,g.area,1.))@W.T)*(a>0)
    if arm == 'narrow':
        shut = np.minimum(a,m)<s.CLOSED
        a = np.where(shut,g.area[:,pick],a)
        m = np.where(shut,g.minimum[:,pick],m)
    if arm == 'min_center':
        m = np.where(m<s.CLOSED,m,g.minimum[:,pick])
    if arm == 'volume_linear':
        # Exact integral of a monotone piecewise-linear reconstruction.
        v = v.copy()
        left = right = 0
        for n,q in zip(g.grid,s.GRID):
            x = g.volume[:,left:left+n]
            dl,dr = np.diff(x,axis=1)[:,:-1], np.diff(x,axis=1)[:,1:]
            slope = .5*(np.sign(dl)+np.sign(dr))*np.minimum(abs(dl),abs(dr))
            faces = np.arange(q+1)[:,None]*n/q
            centers = np.arange(1,n-1)+.5
            moment = .5*np.diff(np.clip(faces-centers,-.5,.5)**2,axis=0)*q/n
            v[:,right:right+q] += slope@moment.T
            left += n
            right += q
    return s.Geometry(a,v,m,g.lengths,g.av,g.sub)


@lru_cache(None)
def dual_stencil(grid):
    """Integrate piecewise-constant native densities over each center-to-center segment."""
    W = np.zeros((sum(s.GRID)-1,sum(grid)))
    left = right = 0
    for n,m in zip(grid,s.GRID):
        # Integer half-cell endpoints, relative to the section's upstream end.
        a = np.arange(n)*2*m
        b = (2*np.arange(m+1)[:,None]-1)*n
        integral = np.maximum(0,np.minimum(a+2*m,b+2*n)-np.maximum(a,b))/(2*n)
        for j in range(m+1):
            if 0 < right+j < sum(s.GRID):
                W[right+j-1,left:left+n] += integral[j]
        left += n
        right += m
    return W


def dual_coefficients(c, native, arm, mode, dt):
    D = dual_stencil(native.grid)
    a = np.maximum(native.area,s.CLOSED)
    dx = np.repeat(native.lengths/s.GRID,native.grid,axis=1)
    sl = slice(1,sum(s.GRID))
    if arm == 'dual_R':
        c.R[:,sl] = s.VIS*(s.topology(native.grid).vper[:a.shape[1]]*dx/a**1.5)@D.T
    if arm == 'dual_L':
        L = s.RHO*(dx/a)@D.T
        c.inv_l[:,sl] = (c.inv_l[:,sl]>0)/L
        _refresh_stability(c,dt,mode)


def _refresh_stability(c, dt, mode):
    t = s.topology()
    c.cap = np.maximum(c.dx*np.maximum(c.volume,.02)/s.BULK,
                       c.junction*(dt*dt/2.4)*(c.inv_l@t.absB.T))
    c.t = s.stabilize(t,c.cap,c.inv_l,c.dx,dt,mode)


def junction_coefficients(c, grid, arm, mode, dt):
    """Control: restore native half-lengths locally, leaving all areas unchanged."""
    t = s.topology()
    # Only axial faces incident to a main branch host and the P/O join.
    host = c.junction[:,:t.po]
    use = host[:,:-1] | host[:,1:]
    use[:,t.grid[0]-1] = True
    ratio = np.repeat(np.divide(t.grid,grid)-1.,t.grid)
    a = np.maximum(c.area[:,:t.po],s.CLOSED)
    delta = ratio*c.dx[:,:t.po]/a
    if arm=='junction_R':
        z = t.vper[:t.po]*delta/np.sqrt(a)
        c.R[:,1:t.po] += .5*s.VIS*use*(z[:,:-1]+z[:,1:])
    else:
        # Port necks and side organs stay fixed. Only glottis and velum
        # also have an axial main-tract half-cell in their lumped inertance.
        extra = np.zeros_like(c.inv_l)
        extra[:,1:t.po] = use*(delta[:,:-1]+delta[:,1:])
        extra[:,0] = delta[:,0]
        extra[:,t.po] = delta[:,t.grid[0]-1]
        c.inv_l /= 1+.5*s.RHO*extra*c.inv_l
        _refresh_stability(c,dt,mode)


def face_loss(c, native, J=None):
    """Transfer the native series K+ and K- as face measures, once per interface."""
    if J is None:
        _,J = stencil(native.grid)
    a = 1/np.maximum(native.area,s.CLOSED)
    m = 1/np.maximum(native.minimum,s.CLOSED)
    f = np.maximum(0.,m[:,:-1]-a[:,1:])**2
    b = np.maximum(0.,m[:,1:]-a[:,:-1])**2
    sl = slice(1,1+len(J))
    c.forward[:,sl] = (.5*s.RHO*(f+.1*b))@J.T
    c.backward[:,sl] = (.5*s.RHO*(b+.1*f))@J.T
