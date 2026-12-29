"""One homogeneous, contiguous plane per stream. The same offsets drive C and Python."""
import numpy as np

N, PO, NS, NF, NP = 88,36,21,23,25


def layout(*parts):
    return {name:n for n,keys in parts for name in keys.split()}


STATE = layout((N,'p u x w y mw my th tl L vol trap low1 low2'),
               (72,'rv ry'), (2,'j lr'), (1,'nose lung wl'), (NS,'folds'), (1,'ag'),
               (4,'asp'), (36,'gap'), (26,'jets'))
CTRL = layout((PO,'area volume minimum'), (2,'lengths'), (1,'av sub P_sub'), (NF,'frames'))
FIX = layout((N,'dx area split attached neck aperture mi wi kw mu skin th tl'),
             (72,'bands'), (2,'gi cv elastic'), (1,'transfer k duct slit baffle ui uw uk ah al va vis rex la hp npole shut pole vortex diss'))
SPEC = layout((1,'sheen opened low site back target teeth tf tf2 blend switchable enabled bright gap flat lab burst behind active sg tg scale'))
WHITE = layout((1,'high low air jet teeth'))
STATS = layout((1,'zero axial tree bad invalid peak minpivot nu_bound'))


def words(fields):
    return sum(fields.values())


def field(a,layout,key):
    off = 0
    for name,n in layout.items():
        if name==key:
            return a[...,off:off+n]
        off += n
    raise KeyError(key)


def pack(layout,values,shape=()):
    a = np.empty((*shape,words(layout)),np.float64)
    for key,n in layout.items():
        v = np.asarray(values[key])
        if n==1 and v.shape==shape:
            v = v[...,None]
        field(a,layout,key)[...] = v
    if not np.isfinite(a).all():
        raise ValueError('nonfinite packed input')
    return a


def header():
    parts = []
    for name,fields in (('State',STATE),('Knot',CTRL),('Fixed',FIX),('Spec',SPEC),('White',WHITE)):
        args = ','.join(k+(f'[{n}]' if n>1 else '') for k,n in fields.items())
        parts.append(f'typedef struct {{ R {args}; }} {name};')
        parts.append(f'typedef char check_{name}[sizeof({name})=={words(fields)}*sizeof(R)?1:-1];')
    return '\n'.join(parts)

