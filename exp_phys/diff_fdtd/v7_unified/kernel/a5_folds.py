"""Compile the verified Plan B scalar fold expressions and their transpose for CPU.

Only the deterministic ABI/constants and scalar laws are needed. Do not import
the CUDA worker (or Torch), run its setup, or edit either reference. Scalar
operators below build a DAG once. All subsequent ticks use FP64 libm.
"""
import ctypes as ct
from functools import lru_cache
from itertools import islice
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[2] / 'runs/planb_cuda_work/waveguide_v4_cuda_planb_verified.py'


class _X:
    def __init__(self, op, *args):
        self.op, self.args = op, args

    def __add__(self, y): return _X('+', self, y)
    def __radd__(self, y): return _X('+', y, self)
    def __sub__(self, y): return _X('-', self, y)
    def __rsub__(self, y): return _X('-', y, self)
    def __mul__(self, y): return _X('*', self, y)
    def __rmul__(self, y): return _X('*', y, self)
    def __truediv__(self, y): return _X('/', self, y)
    def __rtruediv__(self, y): return _X('/', y, self)
    def __neg__(self): return _X('-', 0., self)
    def __abs__(self): return _X('fabs', self)

    def __pow__(self, y):
        if y != 2:
            raise ValueError('only square used')
        return self*self


def select(test, yes, no=0.):
    return _X('select', test, yes, no)


def lower(x, a): return select(x-a, x, a)
def upper(x, a): return select(a-x, x, a)
def clip(x, a, b): return upper(lower(x, a), b)
def sqrt(x): return _X('sqrt', x)


def _contract():
    # Use the named sections of the pinned file, fail on missing sentinels.
    with PLAN.open() as f:
        tail = ''.join(islice(f, 899, 2394))
    abi = tail[tail.index('CM_H2O = '):tail.index('# CTA-local glottis scratch')]
    law = tail[tail.index('GL_Y = '):tail.index('def _glot_symbols(')]
    env = dict(FS=96000, math=math, _X=_X, _if=select, _min=upper, _max=lower,
               _clip=clip, _sqrt=sqrt, _exp=lambda x: _X('exp', x))
    exec(compile(abi + law, str(PLAN), 'exec'), env)
    return env


law = _contract()
GLOT_STATE_NAMES = law['GLOT_STATE_NAMES']
GLOT_FRAME_NAMES = law['GLOT_FRAME_NAMES']
GLOT_V6_NAMES = law['GLOT_V6_NAMES']
NS, NF, NP = map(len, (GLOT_STATE_NAMES, GLOT_FRAME_NAMES, GLOT_V6_NAMES))
NX = NS + NF + NP + 1
CM_H2O = law['CM_H2O']


def initial():
    reset = law['_glot_initial']()
    return np.array([reset[k] for k in GLOT_STATE_NAMES], np.float64)


def pack(values, names=GLOT_FRAME_NAMES):
    d = {**law['_FRAME_DEFAULTS'], **values} if names == GLOT_FRAME_NAMES else values
    if d.keys() != set(names):
        raise ValueError(f'wrong V6 fields {d.keys() ^ set(names)}')
    a = np.stack(np.broadcast_arrays(*(d[k] for k in names)), axis=-1, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite V6 controls')
    return a


def graph():
    args = [_X('arg') for _ in range(NX)]
    s = dict(zip(GLOT_STATE_NAMES, args))
    x = dict(zip(GLOT_FRAME_NAMES, args[NS:]))
    p = dict(zip(GLOT_V6_NAMES, args[NS+NF:]))
    dp = args[-1]
    n, wrap = law['_glot_tick'](s, x, p, dp)
    refresh = select(s['q'], wrap, 1.)
    for k, value in law['_glot_cycle'](s, x, p, n, wrap).items():
        n[k] = select(refresh, value, s[k])
    total = sum(w*law['_glot_slice'](n, p, y) for y, w in zip(law['GL_Y'], law['_WB']))
    return args, [*(n[k] for k in GLOT_STATE_NAMES), law['_glot_area'](total, dp, p, n)]


def emit(name, args, outputs):
    """FP64 primals and analytic reverse accumulation, predicates held fixed."""
    indices = {x:i for i,x in enumerate(args)}
    fwd, rev = [], []
    def visit(node):
        if not isinstance(node, _X):
            return '('+repr(float(node))+')'
        if node in indices:
            j = indices[node]
            return f'x[{j}]' if j < len(args) else f'v{j}'
        operands = list(map(visit, node.args))
        i = indices[node] = len(indices)
        a, *rest = operands
        op, v = node.op, f'v{i}'
        if op in ('+', '-', '*', '/'):
            b, = rest
            expr = f'{a} {op} {b}'
            d = {'+':('1','1'), '-':('1','-1'), '*':(b,a),
                 '/':(f'(1.0/{b})', f'(-{v}/{b})')}[op]
        elif op == 'select':
            b, c = rest
            expr = f'{a}>0 ? {b} : {c}'
            d = (None, f'({a}>0)', f'({a}<=0)')
        elif op in ('sinpi', 'cospi', 'sin', 'cos'):
            pi = repr(math.pi) if op.endswith('pi') else '1.'
            angle = f'{pi}*{a}'
            expr = f'{op[:3]}({angle})'
            d = (f'{pi}*cos({angle})' if op.startswith('sin') else f'-{pi}*sin({angle})',)
        else:
            expr = f'{op}({a})'
            d = ({'exp':v, 'sqrt':f'(.5/{v})', 'log':f'(1.0/{a})',
                  'fabs':f'(({a}>0)-({a}<0))'}[op],)
        fwd.append(f'const double {v}={expr};')
        updates = [f'b[{indices[x]}]+=b[{i}]*{der};' for x,der in zip(node.args,d)
                   if isinstance(x, _X) and der is not None]
        rev.append(f'if (b[{i}]!=0) {{' + ''.join(updates) + '}')
        return v
    values = list(map(visit, outputs))
    return '\n'.join([
        f'void {name}(const double *x, double *out, const double *seed, double *bar) {{',
        *fwd, 'if (!seed) {',
        *(f'out[{i}]={v};' for i,v in enumerate(values)),
        'return; }', f'double b[{len(indices)}]={{0}};',
        *(f'b[{indices[x]}]+=seed[{i}];' for i,x in enumerate(outputs)),
        *reversed(rev), f'for(int j=0;j<{len(args)};++j) bar[j]=b[j];', '}'])


@lru_cache(None)
def library():
    # Private compiler scratch, unlinked after dlopen. No shared writer/cache.
    src = '\n'.join(['#include <math.h>', f'enum {{NS={NS}, NF={NF}, NX={NX}}};',
                     emit('fold', *graph()), (HERE/'a5_tick.c').read_text()])
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='a5-') as tmp:
        so = str(Path(tmp)/'tick.so')
        subprocess.run(['gcc', '-std=c11', '-O2', '-ffp-contract=off', '-fPIC',
                        '-shared', '-x', 'c', '-', '-o', so, '-lm'], input=src, text=True,
                       env=dict(os.environ, TMPDIR=tmp), check=True)
        lib = ct.CDLL(so)
    lib.fold.argtypes = [ct.c_void_p]*4
    lib.fold.restype = None
    return lib


def evaluate(args, seed=None):
    x = np.ascontiguousarray(args, dtype=np.float64).reshape(NX)
    if seed is None:
        out = np.empty(NS+1)
        library().fold(x.ctypes.data, out.ctypes.data, None, None)
    else:
        seed = np.ascontiguousarray(seed, dtype=np.float64).reshape(NS+1)
        out = np.empty(NX)
        library().fold(x.ctypes.data, None, seed.ctypes.data, out.ctypes.data)
    return out
