"""Unified 88-node Route A. No torch or CUDA is needed to generate and test the source.

pack_stream builds one exact-length stream. batch stacks equal clocks and lengths
(including mixed meshes). cuda returns Q, Ag, final checkpoint and path counters.
The first-order custom VJP accepts all three physical output seeds. Continuous anatomy, noise coefficients and filtered drives are differentiable. No CPU device fallback.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import a6_layout as L, a6_codegen as gen, resampling, a6_sources

s,fold=gen.compact.s,gen.f
generate_source=gen.source
PLAN=fold.PLAN
T=s.topology()
NS=L.words(L.STATE)
ARG_COUNT=23
# Internal C ABI preserves the four original destinations. Public bars follow inputs.
_GRAD_ORDER=(0,2,3,6,1,4,5)


def fixed(params,mesh):
    b,d=params['body'],params['dimensions']
    k=b['k']
    (mi,wi,kw,mu,ui,uw,uk,skin),(ah,al,va,th,tl),(bands,gi,cv,elastic)=s._fixed(T,params,s.H,mesh)
    split=np.zeros(88)
    grid=s.GRID if mesh is None else mesh.grid
    widths=np.ones(36)
    if mesh is not None:
        if not mesh.bisect:
            raise ValueError('A6 requires measured-face bisection')
        extra=np.flatnonzero(mesh.faces.sum(1)==0)+1
        split[extra-1]=1
        split[extra]=-1
        widths=mesh.widths
    side,area=s.side_geometry(params)
    dx=np.r_[widths/np.repeat(grid,s.GRID),side]
    neck=np.zeros(88)
    neck[T.ports]=[1.,d['duct'],k,.35*k,.45*k,.30*k,.50*k,.60*k,.50*k,.45*k]
    ap=np.zeros(88)
    ap[T.ports]=np.array([2.5,0.,0.,.5*b['fossa_area'],b['vallecula'],b['ventricle'],
        b['sublingual'],b['buccal'],b['maxillary'],b['sphenoid']])*k*k
    attached=np.ones(88)
    attached[T.ports[4:]]=ap[T.ports[4:]]!=0
    rex=.5*s.RHO*s.C/(2.5*k*k)-.8*.980665/k**3
    pole=lambda hz:-math.expm1(-2.*math.pi*hz*s.H)
    return L.pack(L.FIX,dict(dx=dx,area=np.r_[np.zeros(36),area],split=split,
        attached=attached,neck=neck,aperture=ap,mi=mi,wi=wi,kw=kw,mu=mu,skin=skin,th=th,tl=tl,
        bands=bands.ravel(),gi=gi.ravel(),cv=cv.ravel(),elastic=elastic.ravel(),
        transfer=mesh is not None,k=k,duct=d['duct'],slit=d['slit'],baffle=b['lip_baffle'],
        ui=ui,uw=uw,uk=uk,ah=ah,al=al,va=va,vis=(1-va)*b['visc_hi_scale'],rex=rex,
        la=-math.expm1(-rex*k*s.H/.0052),hp=pole(b['wall_rad_hp_hz']),npole=pole(3800),
        shut=math.exp(-s.H/.00208),pole=pole(60),vortex=b['jetVortex'],diss=b['v6AspDiss']))


def initial(**values):
    a=np.zeros(NS)
    L.field(a,L.STATE,'folds')[:]=fold.initial()
    L.field(a,L.STATE,'asp')[3]=1.
    for key,x in values.items():
        L.field(a,L.STATE,'L' if key=='last_L' else key)[:]=x
    return a


@dataclass
class Stream:
    tensors: tuple
    ticks: int
    hop: int
    mesh: object


def pack_stream(geom,params,frames,lung,*,ticks,hop,src=None,external=None,state=None,profile=None):
    """Native Geometry in cm and cm², lung in dyn/cm². No resampling in time."""
    if geom.mesh is not None or geom.native is not None:
        raise ValueError('supply measured Geometry, not an already refined grid')
    n=len(geom.area)
    if hop not in (1,128,480) or not (n-1)*hop<ticks<=n*hop:
        raise ValueError('expected complete knot coverage including any partial last knot')
    if np.shape(lung)!=(n,) or np.shape(frames)!=(n,fold.NF):
        raise ValueError('inconsistent V6 command or lung shape')
    if (frames[:,[0,fold.GLOT_FRAME_NAMES.index("period_scale")]]<=0).any():
        raise ValueError('invalid V6 clock')
    if external is not None and (np.shape(external)!=(ticks,) or np.any(external<0)):
        raise ValueError('expected one nonnegative external Ag per tick')
    mesh=None if geom.grid==s.GRID else resampling.port_mesh(geom.grid,True)
    fields={key:getattr(geom,key) for key in ('area','volume','minimum','lengths','av','sub')}
    if mesh is not None:
        for key in ('area','volume','minimum'):
            fields[key]=fields[key][:,mesh.cells.argmax(1)]
    x=L.pack(L.CTRL,dict(fields,frames=frames,P_sub=lung),(n,))
    if state is None:
        state=initial()
    if profile is None:
        profile=fold.pack(params['glottis'],fold.GLOT_V6_NAMES)
    if state.shape!=(NS,) or profile.shape!=(fold.NP,) or not np.isfinite(np.r_[state,profile]).all():
        raise ValueError('invalid state or profile')
    if L.field(state,L.STATE,'folds')[fold.GLOT_STATE_NAMES.index('cycle_period_scale')]<=0:
        raise ValueError('nonpositive initial cycle period')
    spec=noise=None
    if src is not None:
        if (src.tr.grid!=geom.grid or src.grid!=s.GRID or src.factor!=1 or len(src.air)!=ticks
                or src.mesh is not mesh or len(src.gains)!=(ticks+127)//128 or src.arm is not None):
            raise ValueError('unexpected NoiseSpec mesh, clock or arm')
        spec,noise=a6_sources.fixed_noise(src)
    if external is not None and not np.isfinite(external).all():
        raise ValueError('nonfinite Ag')
    return Stream((x,fixed(params,mesh),profile,state,spec,noise,external),ticks,hop,mesh)


def batch(streams,dtype):
    if not streams or len({(z.ticks,z.hop) for z in streams})!=1:
        raise ValueError('empty or mismatched clocks')
    if np.dtype(dtype) not in (np.float32,np.float64):
        raise TypeError(dtype)
    data=[]
    for group in zip(*(z.tensors for z in streams)):
        if all(x is None for x in group):
            data.append(None)
        elif any(x is None for x in group):
            raise ValueError('inconsistent optional inputs')
        else:
            data.append(np.ascontiguousarray(np.stack(group),dtype=dtype))
    return tuple(data)


def native_grads(stream,ctrl,profile,state):
    """Transpose duplicated columns back to the measured geometry. Works on torch too."""
    result={}
    for key,n in L.CTRL.items():
        a=L.field(ctrl,L.CTRL,key)
        if stream.mesh is not None and key in ('area','volume','minimum'):
            # One or two contributions per measured cell, in physical order.
            cells=stream.mesh.cells
            first=cells.argmax(0).tolist()
            last=(len(cells)-1-cells[::-1].argmax(0)).tolist()
            a=a[...,first]
            two=[i for i,j in enumerate(last) if j!=first[i]]
            a[...,two]+=L.field(ctrl,L.CTRL,key)[...,[last[i] for i in two]]
        result[key]=a[...,0] if n==1 else a
    result.update(profile=profile,**{key:L.field(state,L.STATE,key) for key in ('p','u','folds')},
                  last_L=L.field(state,L.STATE,'L'))
    return result


@lru_cache(None)
def build(dtype,host=False,sm=90,maxrreg=112,fw=0,bw=0):
    if fw < 0 or bw < 0:
        raise ValueError(f'expected nonnegative fw/bw overrides, got fw={fw}, bw={bw}')
    code=generate_source(dtype,host)
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='a6-') as tmp:
        path=Path(tmp)
        src=path/('wave.c' if host else 'wave.cu')
        src.write_text(code)
        so=path/'wave.so'
        if host:
            cmd=['gcc','-O2','-std=c11','-ffp-contract=off','-fPIC']
        else:
            cmd=['nvcc','-O3','--std=c++17','-arch=sm_'+str(int(sm))]
            if maxrreg:
                cmd.append('--maxrregcount='+str(int(maxrreg)))
            if fw:
                cmd.append('-DUNIFIED88_FW='+str(int(fw)))
            if bw:
                cmd.append('-DUNIFIED88_BW='+str(int(bw)))
            cmd+=['-diag-suppress=177','-Xcompiler=-fPIC','-Xptxas=-v']
        p=subprocess.run([*cmd,'-shared',str(src),'-o',str(so),'-lm'],cwd=tmp,
                         env=dict(os.environ,TMPDIR='/tmp'),text=True,capture_output=True)
        if p.returncode:
            raise RuntimeError((p.stdout+p.stderr)[-3600:])
        lib=ct.CDLL(str(so))
        lib.launch.argtypes=[ct.c_int]*5+[ct.c_void_p,ct.c_void_p]
        lib.resources.argtypes=[ct.c_int,ct.POINTER(ct.c_int)]
        lib.compiler_output=p.stderr
        return lib


def resources(lib):
    result={}
    for back,key in enumerate(('forward','backward')):
        a=(ct.c_int*5)()
        rc=lib.resources(back,a)
        if rc:
            raise RuntimeError(f'CUDA attributes error {rc}')
        result[key]=dict(zip(('solver_bytes','shared_per_warp','warps','registers','local_bytes'),a))
        result[key]['shared_per_cta']=a[1]*a[2]
    return result


def _launch(lib,back,inputs,ticks,hop,tile,outputs,grads=(),stream=None):
    data=(*inputs,*outputs,*grads)
    assert len(data)==(ARG_COUNT if back else 12)
    def ptr(x):
        if x is None:
            return 0
        return x.ctypes.data if stream is None else x.data_ptr()
    buf=(ct.c_void_p*ARG_COUNT)(*map(ptr,data))
    rc=lib.launch(back,len(inputs[0]),ticks,hop,tile,buf,stream)
    if rc:
        raise RuntimeError(f'unified88 launch returned CUDA error {rc}')


def _validate(inputs,t,hop,tile):
    x,f,p,i,sp,z,e=inputs
    n=len(x)
    if (not isinstance(tile,int) or not isinstance(t,int) or hop not in (1,128,480)
            or not 0<tile<2**31 or not 0<t<2**31-256 or not 0<n<2**30):
        raise ValueError('invalid stream shape or tile')
    frames=(t+hop-1)//hop
    for a,shape in zip(inputs,((n,frames,L.words(L.CTRL)),(n,L.words(L.FIX)),(n,fold.NP),
                              (n,NS),(n,(t+127)//128,L.words(L.SPEC)),(n,t,5),(n,t))):
        if a is not None and (tuple(a.shape)!=shape or a.dtype!=x.dtype):
            raise ValueError(f'expected {shape} {x.dtype}')
    if f is None or p is None or i is None or (sp is None)!=(z is None):
        raise ValueError('missing required data')


def mock(streams,dtype,tile,seeds=None):
    """Serial CPU harness. With seeds, return (outputs, bars) in input order
    CTRL, FIX, profile, initial, SPEC, WHITE, external (None if absent).
    """
    inputs=batch(streams,dtype)
    t,hop=streams[0].ticks,streams[0].hop
    _validate(inputs,t,hop,tile)
    n=len(streams)
    lib=build(np.dtype(dtype).name,True)
    def alloc(*shape):
        return np.zeros(shape,dtype)
    out=(alloc(n,t),alloc(n,t),alloc(n,NS),alloc(n,L.words(L.STATS)),
         alloc(n,(t+tile-1)//tile,NS) if seeds is not None else None)
    _launch(lib,0,inputs,t,hop,tile,out)
    if seeds is None:
        return out[:4]
    seed=tuple(np.ascontiguousarray(z,dtype=dtype) for z in seeds)
    if len(seed)!=3 or any(a.shape!=b.shape for a,b in zip(seed,out)):
        raise ValueError('expected Q, Ag and final-state seeds')
    grads=tuple(np.zeros_like(inputs[j]) if inputs[j] is not None else None for j in _GRAD_ORDER)
    _launch(lib,1,inputs,t,hop,tile,out,(alloc(n,max(1,tile-1),NS),*seed,*grads))
    return out[:4],tuple(grads[_GRAD_ORDER.index(i)] for i in range(7))



def _parse_warp_env(name):
    raw=os.environ.get(name,'').strip().lower()
    if raw in ('','0','none'):
        return 0
    val=int(raw)
    if val < 1:
        raise ValueError(f'{name} must be a positive integer or empty/0/none, got {raw!r}')
    return val


def _torch_lib(x):
    import torch
    if not x.is_cuda or x.dtype not in (torch.float32,torch.float64):
        raise TypeError('A6 requires CUDA FP32 or FP64')
    major,minor=torch.cuda.get_device_capability(x.device)
    raw=os.environ.get('UNIFIED88_MAXRREG','112').strip().lower()
    cap=0 if raw in ('','0','none') else int(raw)
    fw=_parse_warp_env('UNIFIED88_FW')
    bw=_parse_warp_env('UNIFIED88_BW')
    return build('float64' if x.dtype==torch.float64 else 'float32',False,10*major+minor,cap,fw=fw,bw=bw)


@lru_cache(None)
def _autograd():
    import torch

    from contextlib import nullcontext
    def scope(x):
        return torch.cuda.device(x.device) if x.is_cuda else nullcontext()

    def stream(x):
        return torch.cuda.current_stream().cuda_stream if x.is_cuda else 0

    class Unified88(torch.autograd.Function):
        @staticmethod
        def forward(ctx,t,hop,tile,record,*inputs):
            x=inputs[0]
            n=len(x)
            with scope(x):
                lib=_torch_lib(x) if x.is_cuda else build("float64" if x.dtype==torch.float64 else "float32",True)
                out=(x.new_empty((n,t)),x.new_empty((n,t)),x.new_empty((n,NS)),x.new_empty((n,L.words(L.STATS))),
                     x.new_empty((n,(t+tile-1)//tile,NS)) if record else None)
                _launch(lib,0,inputs,t,hop,tile,out,stream=stream(x))
            if record:
                ctx.cfg=t,hop,tile,lib
                ctx.save_for_backward(*inputs,out[-1])
                ctx.mark_non_differentiable(out[3])
            return out[:4]

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx,bq,bag,end,_stats):
            *inputs,cp=ctx.saved_tensors
            t,hop,tile,lib=ctx.cfg
            x=inputs[0]
            with scope(x):
                work=x.new_empty((len(x),max(1,tile-1),NS))
                grads=tuple(torch.zeros_like(inputs[j]) if inputs[j] is not None else None
                            for j in _GRAD_ORDER)
                _launch(lib,1,inputs,t,hop,tile,(None,None,None,None,cp),
                        (work,bq.contiguous(),bag.contiguous(),end.contiguous(),*grads),
                        stream(x))
            return (None,)*4+tuple(grads[_GRAD_ORDER.index(i)] for i in range(7))

    return Unified88


def cuda(inputs,*,ticks,hop,tile=64):
    """Enqueue on the current torch stream. Warm up before CUDA graph capture.

    inputs must be the seven packed tensors from batch(), on one CUDA device.
    Stats columns are zero/axial/tree ticks, bad pivots, invalid values, peak
    pressure, minimum pivot and the modal Courant upper bound. Inspect them outside graph capture.
    """
    import torch
    _validate(inputs,ticks,hop,tile)
    if (not inputs[0].is_cuda or
            any(v is not None and v.device!=inputs[0].device for v in inputs)):
        raise ValueError('expected a single CUDA device')
    xs=tuple(v.contiguous() if v is not None else None for v in inputs)
    record=torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in xs)
    return _autograd().apply(ticks,hop,tile,record,*xs)


def device_batch(streams,dtype,device,grad=False):
    import torch
    data=batch(streams,dtype)
    return tuple(None if a is None else torch.as_tensor(a,device=device).requires_grad_(
        grad) for i,a in enumerate(data))

