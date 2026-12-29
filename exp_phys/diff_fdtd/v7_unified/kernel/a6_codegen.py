"""Static gather tables and scalar DAG lowering for the A6 translation unit."""
import math
from pathlib import Path
import re

import numpy as np

from . import a4_compact as compact, a5_folds as f

HERE = Path(__file__).resolve().parent
T = compact.s.topology()
X = f._X


def table(name, values, ty='unsigned char'):
    data = ','.join(str(v) for v in np.asarray(values).flat)
    return f'TABLE {ty} {name}[] = {{{data}}};'


def tree_tables():
    """All writes in a reduction round have distinct owners, even at forks."""
    children = [np.flatnonzero(T.parent == i).tolist() for i in range(88)]
    rows, gathers, incoming, levels = [], [], [], []
    for edges in (range(1, 36), range(88)):
        for r in compact.schedule(tuple(edges)):
            first, start = len(rows), len(gathers)
            fill = dict(zip(r.pairs, r.new))
            for k, node in enumerate(r.nodes):
                links = np.flatnonzero(r.source == k)
                info = [node, len(links), 0, 0, 0, 0, 0]
                for z, j in enumerate(links):
                    info[2+2*z:4+2*z] = r.links[j], r.dest[j]
                if len(links) == 2:
                    info[6] = fill[links[0]]
                rows.append(info)
            for dst in sorted(set(r.dest)):
                begin = len(incoming)
                for j in np.flatnonzero(r.dest == dst):
                    incoming.append([r.nodes[r.source[j]], r.links[j]])
                gathers.append([dst, begin, len(incoming)-begin])
            levels.append([first, len(rows)-first, start, len(gathers)-start])
    assert len(levels) == 13 and np.max(rows) < 160 and np.max(gathers) < 256
    return '\n'.join([table('par', T.parent), table('degree', T.degree.astype(int)),
        table('order', [*T.order, T.tr]), table('kid', [c+[88]*(3-len(c)) for c in children]),
        table('rows', rows), table('gathers', gathers), table('incoming', incoming),
        table('levels', levels), table('vper', T.vper, 'R'),
        table('perim', 2*math.sqrt(math.pi)*T.perim, 'R')])


def stage(outputs, inputs, reverse=False, noise=False):
    """(expression, destination, seed) triples. Differentiation fixes branch predicates."""
    names = {k:v[0] for k,v in inputs.items()}
    bars = {k:v[1] for k,v in inputs.items() if v[1]}
    lines, rev, decl = [], [], []
    def visit(x):
        if not isinstance(x, X):
            return '('+repr(float(x))+')'
        if x in names:
            return names[x]
        args = list(map(visit,x.args))
        a = args[0]
        v = 'v'+str(len(names))
        names[x] = v
        bars[x] = 'd'+v
        if x.op in ('+', '-', '*', '/'):
            b = args[1]
            expr = f'{a}{x.op}{b}'
            d = {'+':('1','1'), '-':('1','-1'), '*':(b,a),
                 '/':(f'(1./{b})',f'(-{v}/{b})')}[x.op]
        elif x.op == 'select':
            b,c = args[1:]
            expr = f'{a}>0 ? {b} : {c}'
            d = (None,f'({a}>0)',f'({a}<=0)')
        elif x.op in ('sinpi','cospi','sin','cos'):
            k = repr(math.pi) if x.op.endswith('pi') else '1.'
            expr = f'{x.op[:3]}({k}*{a})'
            d = (f'{k}*cos({k}*{a})' if x.op.startswith('sin') else f'-{k}*sin({k}*{a})',)
        else:
            expr = f'{x.op}({a})'
            root_bar = f'({v}>0?.5/{v}:0)' if noise else f'(.5/{v})'
            d = (dict(exp=v, sqrt=root_bar, log=f'(1./{a})',
                      fabs=f'(({a}>0)-({a}<0))')[x.op],)
        lines.append(f'const R {v}={expr};')
        decl.append(f'R d{v}=0;')
        updates = [f'{bars[y]}+=d{v}*{w};' for y,w in zip(x.args,d) if w and y in bars]
        if updates:
            rev.append(f'if(d{v}!=0){{'+''.join(updates)+'}')
        return v
    values = [visit(o) for o,_,_ in outputs]
    if reverse:
        lines += decl + [f'{bars[o]}+=({seed});' for o,_,seed in outputs if seed and o in bars]
        lines += reversed(rev)
    else:
        lines.extend(f'{dst}={val};' for val,(_,dst,_) in zip(values,outputs))
    return '{\n'+'\n'.join(lines)+'\n}'


def fold_code():
    """Separate wrap-only cache and four longitudinal slices, as in Plan B."""
    refs = {}
    def group(keys,src,bar):
        d = {key:X('arg') for key in keys}
        for j,x in enumerate(d.values()):
            refs[x] = f'{src}[{j}]', f'{bar}[{j}]'
        return d
    keys = f.GLOT_STATE_NAMES
    s = group(keys,'s','bs')
    n = group(keys,'n','bn')
    x = group(f.GLOT_FRAME_NAMES,'frame','bf')
    p = group(f.GLOT_V6_NAMES,'profile','bp')
    dp,wrap,y,total = (X('arg') for _ in range(4))
    refs.update({dp:('drop','bdrop'),wrap:('wrap',None),y:('gy[l]',None),total:('total','btot')})
    tick,flag = f.law['_glot_tick'](s,x,p,dp)
    cache = f.law['_glot_cycle'](s,x,p,n,wrap)
    assert set(tick)|set(cache)==set(keys) and not set(tick)&set(cache)
    def output(d):
        return [(v,*refs[n[k]]) for k,v in d.items()]
    first = output(tick)+[(flag,'wrap',None)]
    cycle = output(cache)
    point = [(f.law['_glot_slice'](n,p,y),'part[l]','btot*gw[l]')]
    area = [(f.law['_glot_area'](total,dp,p,n),'*ag','ba')]
    return f"""
{table("gy", f.law["GL_Y"], "R")}
{table("gw", f.law["_WB"], "R")}
FN void fold_step(int lane,const R *s,R *n,const R *frame,const R *profile,
                  R drop,R *ag,R *part) {{
    if(!lane) {{
        R wrap;
        {stage(first, refs)}
        if(wrap>0 || s[11]<=0) {stage(cycle, refs)}
        else for(int j={len(tick)};j<NS;j++) n[j]=s[j];
    }}
    SYNC();
    FOR(l,4) {stage(point, refs)}
    SYNC();
    if(!lane) {{
        R total=0;
        for(int l=0;l<4;l++) total+=gw[l]*part[l];
        {stage(area, refs)}
    }}
    SYNC();
}}
FN R fold_back(const R *s,const R *n,const R *frame,const R *profile,
               R drop,R *bs,R *bn,R *bf,R *bp,R ba,const R *part) {{
    R bdrop=0, btot=0, total=0, wrap;
    for(int l=0;l<4;l++) total+=gw[l]*part[l];
    {stage(area, refs, True)}
    for(int l=3;l>=0;l--) {stage(point, refs, True)}
    {stage([(flag,'wrap',None)],refs)}
    if(wrap>0 || s[11]<=0) {stage(cycle, refs, True)}
    else for(int j={len(tick)};j<NS;j++) bs[j]+=bn[j];
    {stage(first, refs, True)}
    return bdrop;
}}
"""


def source(dtype='float64', host=False):
    if np.dtype(dtype) not in (np.dtype('float64'),np.dtype('float32')):
        raise TypeError(dtype)
    from .a6_sources import noise_code
    from .a6_layout import header
    code = '\n'.join([f'#define HOST {int(host)}', f'#define FP64 {int(np.dtype(dtype).itemsize==8)}',
                      (HERE/'a6_base.cuh').read_text().replace('/*LAYOUT*/',header()), tree_tables(), fold_code(), noise_code(),
                      *( (HERE/name).read_text() for name in
                         ('a6_spd.cuh','a6_physics.cuh','a6_tick.cuh','a6_launch.cuh'))])
    if np.dtype(dtype).itemsize==4:
        # No implicit FP64 intermediates in the float specialization.
        code = re.sub(r'(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[Ee][+-]?\d+)?|\d+[Ee][+-]?\d+)(?![\w.])',
                      r'\1f',code)
        code = re.sub(r'\b(sqrt|fabs|exp|log|sin|cos|fmin|fmax)\(',r'\1f(',code)
    return code

