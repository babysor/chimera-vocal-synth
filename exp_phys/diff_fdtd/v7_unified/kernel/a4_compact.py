"""Warp schedule prototype. Positive weights represent negative off-diagonals.
Symbolic elimination and gather/reduce schedules are generated once per tree.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from . import solver_36cell_f64 as s


@dataclass(frozen=True)
class Round:
    nodes: np.ndarray
    source: np.ndarray
    dest: np.ndarray
    links: np.ndarray
    pairs: np.ndarray
    new: np.ndarray


@lru_cache(None)
def schedule(edges, n=88, compress=True):
    t = s.topology()
    # The reservoir contributes to the diagonal alone. No fictitious vertex.
    graph = {i:{} for i in range(n)}
    used = n
    for i in edges:
        k = int(t.parent[i])
        if k<n:
            graph[i][k] = graph[k][i] = i
    levels = []
    while graph:
        group = []
        blocked = set()
        for i in sorted(graph,key=lambda i:(len(graph[i]),i)):
            if len(graph[i])<=1+int(compress) and i not in blocked:
                group.append(i)
                blocked.update(graph[i])
        assert group
        src,dst,cols,pair,new = [],[],[],[],[]
        for row,i in enumerate(group):
            adj = graph.pop(i)
            for j,e in adj.items():
                src.append(row)
                dst.append(j)
                cols.append(e)
                del graph[j][i]
            if len(adj)==2:
                j,k = adj
                assert k not in graph[j]
                graph[j][k] = graph[k][j] = used
                pair.append(len(src)-2)
                new.append(used)
                used += 1
        levels.append(Round(*(np.asarray(v,dtype=int) for v in (group,src,dst,cols,pair,new))))
    return levels


def stats(levels):
    e = sum(len(a.links) for a in levels)
    f = sum(len(a.new) for a in levels)
    n = sum(len(a.nodes) for a in levels)
    # Includes b*r on isolated vertices. Assembly excluded.
    return dict(original_edges=e-f,fill=f,rounds=len(levels),
                widths=[len(a.nodes) for a in levels],
                links=[len(a.links) for a in levels],
                divisions=n,multiplies=n+e+f,fmas=3*e,
                reuse_multiplies=n,reuse_fmas=2*e)


def factor(diagonal,weights,levels):
    """Tree LDL elimination, batched in leading dimensions."""
    d = diagonal.copy()
    w = np.empty((*weights.shape[:-1],weights.shape[-1]+sum(len(a.new) for a in levels)))
    w[...,:weights.shape[-1]] = weights
    record = []
    for a in levels:
        if not np.all(d[...,a.nodes]>0):
            raise ArithmeticError('nonpositive pivot')
        r = 1/d[...,a.nodes]
        z = w[...,a.links]
        alpha = r[...,a.source]*z
        np.subtract.at(d,(...,a.dest),z*alpha)
        w[...,a.new] = alpha[...,a.pairs]*z[...,a.pairs+1]
        record.append((a,r,z,alpha))
    return record


def solve(record,rhs):
    x = rhs.copy()
    for a,r,z,_ in record:
        q = x[...,a.nodes]*r
        np.add.at(x,(...,a.dest),z*q[...,a.source])
        x[...,a.nodes] = q
    for a,_,_,alpha in reversed(record):
        np.add.at(x,(...,a.nodes[a.source]),alpha*x[...,a.dest])
    return x


def pressure(t,cap,g,te,p,u,drive,flow,loss,forward,backward,load,dt=s.H):
    """Full schedule for any support, with reusable factors for the adjoint."""
    z = 1/(dt*np.where(g>0,g,1.))
    q = z*u+drive-t.B.T@p
    v = s.momentum(q,z+loss,np.where(q<0,backward,forward),g>0)
    w = te/dt
    diag = cap/dt+load+t.absB@w
    record = factor(diag,w,schedule(tuple(range(t.n))))
    return p+solve(record,t.B@v+flow),v,record


def report():
    t = s.topology()
    full = tuple(range(t.n))
    b = np.flatnonzero(t.parent<t.n)
    return dict(half_width=int(np.max(abs(t.parent[b]-b))),
                tree=stats(schedule(full,compress=False)),parallel=stats(schedule(full)),
                axial=stats(schedule(tuple(range(1,t.po)))))


if __name__=='__main__':
    print(report())
