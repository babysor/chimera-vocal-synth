"""Local CPU acceptance. The compiler uses only a private package scratch directory."""
import io
import json
import math
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

import numpy as np
import torch

from . import brain_v7 as brain, train_v7 as train, loss_v7 as loss, text_features
from exp_phys.diff_fdtd import eval_brain_v5_dev16 as dev
from .kernel import a6_layout as L, a6_sources, anatomy, excitation, resampling
from .kernel import torch_bridge as bridge
from .kernel import waveguide_unified_36cell_cuda as wave

v5, w, s = brain.v5, brain.w, wave.s
HERE = Path(__file__).resolve().parent


def model():
    return brain.PlannerV7(d_model=32,n_layers=1,grad_checkpoint=False)


def mixed(frames=18):
    """Voiced slit, dental jet, posterior contact, open nose and multiple cycles."""
    n = frames*240
    bp = torch.zeros(2,frames,v5.BASE_PHYS_V5_DIM)
    c = v5.unpack_controls_v5(bp)
    for name,value in dict(A=1.5,A_min=1.25,A_vol=1.65,Av=.14,open_g=1.,Psub=7800.,dp=6500.,
                           voicing=.78,oq=.49,skew=.61,abduction=.012,sharp=.44,ph_len=8.,
                           or_len=8.,effort_pressure=7.,closure_sharp=.44,vowel=.54,son=.45,
                           s_asp=.012,d_gap=.017,s_asym=.01,s_oq=.012,contact=.25,tail=.14,
                           closure=.012,sublingual_area=.012,sheen_ctrl=3.).items():
        c[name].fill_(value)
    c["f0"][0],c["f0"][1] = 145.,225.
    c["oq"][:,8:] = .73
    c["Psub"][:,7:11] = 5100.
    c["A"][:,:,26] = .117
    c["A_min"][:,:,26] = .093
    c["jet"][:,:,26] = 1.
    c["art"][...,:8] = torch.tensor([13.,0.,0.,.78,.012,.45,.9,.3])
    c["art"][...,8:] = torch.tensor([.093,1.8,28.,24.,.093])
    c["art"][1,:,10:12] = torch.tensor([25.,21.])
    c["art"][:,11:15,9] = 1.51
    c["voicing"][:,12:] = .45
    c["art"][:,12:,3] = .45
    c["abduction"][:,6:8] = .105
    c["art"][:,6:8,4] = .105
    return dict(base_phys=bp,plan=torch.randn(2,(frames+1)//2,30),
                frames=torch.full((2,),frames),plan_lengths=torch.full((2,),(frames+1)//2),
                is_female=torch.tensor([False,True]),sizes=[n,n],lengths=torch.full((2,),n),
                text_features=torch.randn(2,frames,768),noise=torch.rand(2,2*n,5)*2-1)


def relative(x,y):
    x,y = np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    return np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-30)


def fixture(hop=480,ticks=23):
    rng = np.random.default_rng(401)
    n = (ticks+hop-1)//hop
    params = anatomy.resolve(1.)
    grid = (15,16)
    mesh = resampling.port_mesh(grid,True)
    # A continuous gesture. Avoid discontinuous jumps in wall volume
    # when the same input contract is exercised at the single-tick clock.
    u = np.linspace(0,1,sum(grid))
    a = (1.85+.45*np.cos(4*math.pi*u)+.23*np.sin(7*math.pi*u))[None,:]
    a = a*(1.+np.arange(n)[:,None]*min(hop/9600,.045)*(.25+u))
    a[:,23] = .137+.0017*np.arange(n)
    m = .85*a
    lengths = np.broadcast_to([6.8,7.1],(n,2)).copy()
    # Distinct adjacent knots keep min(L_old,L_new) away from ties.
    lengths += np.arange(n)[:,None]*np.array([.002,-.003])
    raw = s.Geometry(a,1.035*a,m,lengths,.13+.001*np.arange(n),.023+.0004*np.arange(n),grid)
    frames = wave.fold.pack(dict(f0_hz=np.full(n,245.3),oq=.52,skew=.62,sharp=.51,effort_pressure=6.7,
                                 abduction=.017,voicing=.81,closure=.032,contact=.23,sonorant=.31,
                                 tail=.165,d_gap=.011,s_asp=.013,vowel_gate=.54))
    clock = np.arange(0,ticks,128)//hop
    nf = len(clock)
    extra = np.zeros((nf,11))
    extra[:,:2] = lengths[clock]
    extra[:,6],extra[:,9] = .46,.023
    aux = dict(sheen_gain=np.full(nf,38.),sheen_open_gain=np.full(nf,9.),asp_low_gain=np.full(nf,22.),
               teeth_s=np.full(nf,6.8+(8.5*7.1/16)+1.58),lateral=np.zeros(nf),labiodental=np.zeros(nf))
    tr = SimpleNamespace(name="v7-fd",grid=grid,minimum=m[clock],extra=extra,aux=aux,
                         ag=np.zeros(ticks),lengths=lengths[clock])
    src = excitation.Sources(tr,params,s.GRID,1,mesh=mesh)
    init = wave.initial()
    p = L.field(init,L.STATE,'p')
    p[:] = rng.normal(0,75,88)
    p[75] = 4400
    u = L.field(init,L.STATE,'u')
    u[:] = rng.normal(0,2,88)
    u[0] = 124.
    site = int(mesh.faces[:,23].argmax()+1)
    u[site] = 175.
    p[site-1] = 3000.
    L.field(init,L.STATE,'gap')[:] = .11
    L.field(init,L.STATE,'L')[:] = .00008
    folds = L.field(init,L.STATE,'folds')
    for name,value in dict(phase=.193,dp_sm=3750.,dp_acc=161000.,dp_cnt=37.,dp_cycle=5290.,
                           static_sm=.018,amp_sm=.067,closure_sm=.11,gap_sm=.00064,voicing_sm=.48).items():
        folds[wave.fold.GLOT_STATE_NAMES.index(name)] = value
    stream = wave.pack_stream(raw,params,frames,np.full(n,7200.),ticks=ticks,hop=hop,src=src,state=init)
    return stream,params,src


def projections(stream,dtype,ndirs=5,*,from_rest=False):
    """Dense normalized directions. Differentiate the same quantized base
    point in FP64 to keep subtractions accurate even for FP32 trajectory VJPs.
    """
    rng = np.random.default_rng(926)
    quantized = [None if x is None else x.astype(dtype).astype(np.float64) for x in stream.tensors]
    st = wave.Stream(tuple(quantized),stream.ticks,stream.hop,stream.mesh)
    end = np.zeros((1,wave.NS))
    for key,scale in dict(p=.002,u=.03,asp=.01,rv=.02,th=.001,tl=.001).items():
        t = L.field(end,L.STATE,key)
        t[:] = rng.normal(size=t.shape)*scale
    seeds = (rng.normal(size=(1,st.ticks))*.3,rng.normal(size=(1,st.ticks))*7,end)
    seeds = tuple(v.astype(dtype) for v in seeds)
    out,bars = wave.mock([st],dtype,11,seeds)
    assert not out[3][0,3:5].any()
    scales = [np.abs(x) if x is not None else None for x in st.tensors]
    for j,layout,keys in ((1,L.FIX,('split','attached','transfer')),
                          (4,L.SPEC,('site','back','target','teeth','tf','tf2','switchable','enabled')),
                          (3,L.STATE,('jets',))):
        for key in keys:
            L.field(scales[j],layout,key)[:] = 0.
    L.field(scales[3],L.STATE,'asp')[3] = 0.
    L.field(scales[3],L.STATE,'folds')[[1,11,20]] = 0.
    # At onset many state and FIX values are exactly zero. Use absolute
    # coefficient perturbations in the FIX plane, keeping the discrete
    # RLC enable mask (band*shunt>0) unchanged at zero-gain sites.
    if from_rest:
        for key in L.FIX:
            if key not in ('split','attached','transfer'):
                plane = L.field(scales[1],L.FIX,key)
                plane[:] = (plane!=0) if key=='bands' else 1.
    results = {}
    for j,name in enumerate(('CTRL','FIX','profile','state','SPEC','WHITE')):
        if from_rest and j==0:
            # The rest knot shares the first target's geometry. Perturb them
            # together to preserve the tie in min(L_old, L_new) during onset.
            dirs = scales[j]*rng.uniform(-1,1,(ndirs,*scales[j][1:].shape))[:,[0,0,1]]
        else:
            dirs = scales[j]*rng.uniform(-1,1,(ndirs,*scales[j].shape))
        analytic = dirs.reshape(ndirs,-1) @ bars[j].reshape(-1).astype(np.float64)
        def eval_at(h):
            trials = []
            for d in dirs:
                ys = list(st.tensors)
                ys[j] = ys[j]+h*d
                trials.append(wave.Stream(tuple(ys),st.ticks,st.hop,st.mesh))
            outs = wave.mock(trials,'float64',11)
            return sum(o@v[0].astype(np.float64) for o,v in zip(outs,seeds))
        h = 3.e-6 if j in (0,1,3) else 2.e-5
        if from_rest and j==1:
            # The reciprocal wall masses are O(1e-6). Over two motor intervals
            # larger steps give visible second-order FD truncation error.
            h = 1.e-11
        numerical = (eval_at(h)-eval_at(-h))/(2*h)
        assert np.linalg.norm(numerical)>1.e-10, name
        results[name] = float(relative(analytic,numerical))
    return results


def native_differences(dtype,ticks=1):
    """Direct native-precision differences on independent physical coordinates.

    Use end-of-tick observables in their native units so the FP32 subtraction
    does not lose the derivative in a long accumulated waveform.
    """
    st,_,_ = fixture(480,ticks)
    end = np.zeros((1,wave.NS),dtype=dtype)
    q = np.zeros((1,ticks),dtype=dtype)
    def at(layout,key,index=0):
        return sum(list(layout.values())[:list(layout).index(key)])+index
    def frame(name):
        return at(L.CTRL,'frames',w.GLOT_FRAME_NAMES.index(name))
    def fold(name):
        return at(L.STATE,'folds',w.GLOT_STATE_NAMES.index(name))
    def obs(x):
        return at(L.STATE,x)
    # Several independent physical pathways at once. Test only smooth
    # coordinates and use symmetric, exactly represented step sizes.
    checks = {
        'CTRL': (0, [(frame('abduction'),fold('static_sm'),.125),
                     (frame('closure'),fold('closure_sm'),.25),
                     (frame('f0_hz'),fold('phase'),512.)]),
        'FIX': (1, [(at(L.FIX,'va'),obs('x'),.125),
                    (at(L.FIX,'la'),obs('lung'),.25),
                    (at(L.FIX,'hp'),obs('wl'),.25)]),
        'profile': (2, [(w.GLOT_V6_NAMES.index('amplitude'),fold('amp_sm'),.125),
                        (w.GLOT_V6_NAMES.index('mucosalLag'),fold('sk'),.03125)]),
        'state': (3, [(fold('dp_acc'),fold('dp_acc'),4096.),
                      (obs('x'),obs('x'),2.),(fold('amp_sm'),fold('amp_sm'),.03125)]),
        'SPEC': (4, [(at(L.SPEC,'sg'),at(L.STATE,'jets',7),2**-19),
                     (at(L.SPEC,'tg'),at(L.STATE,'jets',20),2**-19)])}
    if ticks>480:
        # Check the second knot and final 750 Hz refresh separately. These
        # state readouts isolate each pathway without long-wave cancellation.
        row = L.words(L.CTRL)
        refresh = ((ticks-1)//128)*L.words(L.SPEC)
        checks = {
            'CTRL': (0,[(row+frame('closure'),fold('closure_sm'),.25),
                        (row+frame('abduction'),fold('static_sm'),.125)]),
            'FIX': (1,[(at(L.FIX,'skin',i),obs('wl'),.25) for i in (1,8,26,67)]),
            'profile': (2,[(w.GLOT_V6_NAMES.index('amplitude'),fold('amp_sm'),.0625)]),
            'state': (3,[(fold('closure_sm'),fold('closure_sm'),.125),
                         (fold('static_sm'),fold('static_sm'),.125)]),
            'SPEC': (4,[(refresh+at(L.SPEC,'sg'),at(L.STATE,'jets',7),2**-19),
                        (refresh+at(L.SPEC,'tg'),at(L.STATE,'jets',20),2**-19)])}
    errors = {}
    for name,(j,probes) in checks.items():
        actual,ref = [],[]
        for coord,dest,h in probes:
            seed = end.copy()
            seed[0,dest] = 1.
            _,grads = wave.mock([st],dtype,37,(q,q,seed))
            actual.append(grads[j].reshape(-1)[coord])
            x = st.tensors[j].astype(dtype)
            sides = []
            for sign in (-1,1):
                vals = list(st.tensors)
                vals[j] = x.copy()
                vals[j].reshape(-1)[coord] += sign*h
                sides.append(wave.Stream(tuple(vals),ticks,480,st.mesh))
            y = wave.mock(sides,dtype,1)[2][:,dest]
            ref.append((float(y[1])-float(y[0]))/(2*h))
        assert np.all(np.abs(ref)>0), (name,actual,ref)
        errors[name] = float(relative(actual,ref))
    return errors


def trace_cases(hop=480):
    """Use a self-contained 60 ms A5 fixture from each local Rust trace.

    Reconstruct the noise trace independently using the measured minimum
    and unscaled lengths, including the v5 overlap and PTK observation.
    """
    gate = train.t.gate
    ticks = 12*480
    n = ticks//hop
    if not v5.DIAG.is_dir():
        # The same A5 comparison remains executable away from the trace host.
        for i,sex in enumerate(v5.SEXES):
            bp = mixed(n)["base_phys"][i].numpy()
            c = v5.unpack_controls_v5(bp)
            grid = (15,16) if i else s.GRID
            ph,oral = grid
            p = anatomy.resolve(float(i))
            k = p["body"]["k"]
            idx = np.arange(0,ticks,128)//hop
            art = c["art"]
            c["voicing"][:] = art[:,3]
            art[:,0] = 8.5+art[:,9]*k*oral/8
            extra = np.zeros((len(idx),11))
            extra[:,:2] = 8.
            extra[:,6] = art[idx,3]
            extra[:,9] = art[idx,4]
            aux = dict(lateral=art[idx,1],labiodental=art[idx,2],
                       teeth_s=8.+art[idx,0]*8/oral)
            aux.update(zip(("sheen_gain","sheen_open_gain","asp_low_gain"),c["sheen_ctrl"][idx].T))
            tr = SimpleNamespace(name=sex,grid=grid,extra=extra,aux=aux,lengths=extra[:,:2],
                                 ag=np.zeros(ticks),minimum=np.column_stack(
                                   (c["A_min"][idx,:ph],c["A_min"][idx,18:18+oral])))
            src = excitation.Sources(tr,p,s.GRID,1,mesh=brain.MESH if i else None)
            src.envelope = art[idx,7]
            yield sex,0,bp,p,src
        return
    for row,profile,trace in v5.diag_traces():
        c = v5.prepare_controls(trace,profile,hz=96000//hop)
        meta,ag,ctrl,_,_,aux,_,_ = trace
        sex = row["body"]
        params = anatomy.resolve(float(sex=='female'))
        grid = meta["n_ph"],meta["n_or"]
        start = int(np.argmax(np.convolve(c["Psub"],np.ones(n),'valid')))
        take = np.arange(start,start+n)
        bp = v5.pack_controls_v5(c)[take]
        knots = np.arange(0,ticks,128)//hop
        sample = take[knots]*hop
        index = sample//128
        def observed(x):
            if hop==128:
                return x[index].astype(np.float64)
            return gate._block_mean(x,np.maximum(0,sample+64-240),
                                     np.minimum(len(ag),sample+64+240),128).astype(np.float64)
        extra = observed(ctrl[:,sum(grid):])
        art = c["art"][take[knots]].astype(np.float64)
        extra[:,6],extra[:,9] = art[:,3],art[:,4]
        fields = dict(teeth_s=observed(aux["teeth_s"]),lateral=art[:,1],labiodental=art[:,2])
        gains = c["sheen_ctrl"][take[knots]].astype(np.float64)
        fields.update(zip(("sheen_gain","sheen_open_gain","asp_low_gain"),gains.T))
        tr = SimpleNamespace(name=row["id"],grid=grid,aux=fields,ag=np.zeros(ticks),
             minimum=np.column_stack((aux["ph_min"][index],aux["or_min"][index])).astype(np.float64),
             extra=extra,lengths=extra[:,:2])
        mesh = None if grid==s.GRID else resampling.port_mesh(grid,True)
        src = excitation.Sources(tr,params,s.GRID,1,mesh=mesh)
        src.envelope = art[:,7]
        yield sex,start,bp,params,src


def commands(bp,params,grid):
    c = v5.unpack_controls_v5(bp.astype(np.float64))
    ph,oral = grid
    def measured(x):
        return np.column_stack((x[:,:ph],x[:,18:18+oral]))
    x = {n:c[n] for n in v5.SOURCE}
    x.update(f0_hz=c["f0"],sharp=c["closure_sharp"],voicing=1.,sonorant=c["son"],
             vowel_gate=c["vowel"],tail_creak=params["tail_creak"])
    g = s.Geometry(*(measured(c[n]) for n in ("A","A_vol","A_min")),
                   np.stack((c["ph_len"],c["or_len"]),1),c["Av"],c["sublingual_area"],grid)
    return g,wave.fold.pack(x),c["Psub"]


def reference(raw,frames,pressure,params,src,hop):
    """Independent A5 FP64 circuit with native ramps or dense Plan B commands."""
    from .kernel.a5_loop import ClosedLoop, sample_lung
    ticks = len(src.air)
    def ramp(x,start,stop):
        j,r = np.divmod(np.arange(start,stop),hop)
        hi = np.minimum(j+1,len(x)-1)
        weight = (r[:,None] if x.ndim==2 else r)/hop
        return x[j]+weight*(x[hi]-x[j])
    if hop==480:
        dense = frames[np.arange(ticks)//hop]
        dense[:,:w._GLOT_LINEAR] = ramp(frames[:,:w._GLOT_LINEAR],0,ticks)
        loop = ClosedLoop(params,dense,hop=1)
    else:
        loop = ClosedLoop(params,frames,hop=128)
    state = s.AcousticState(s.topology(),params,s.H,src.mesh)
    q = np.empty(ticks)
    bounds = []
    for first in range(0,len(q),1440):
        stop = min(len(q),first+1440)
        if hop==128:
            g = s.interpolate(raw,first,stop,1)
            lung = sample_lung(pressure,first,stop)
        else:
            fields = (raw.area,raw.volume,raw.minimum,raw.lengths,raw.av,raw.sub)
            g = s.Geometry(*(ramp(x,first,stop) for x in fields),raw.grid)
            lung = ramp(pressure,first,stop)
        coeff = s.coefficients(s.simulation_geometry(g,"stabilized"),params,None)
        q[first:stop] = state.block(coeff,lung,sources=src,start=first,loop=loop)
        # Independent generalized eigenvalue check at each motor boundary.
        boundary = hop-1 if hop==128 else 0
        for i in range((boundary-first)%hop,stop-first,hop):
            bounds.append(s.courant_bound(s.topology(),coeff.cap[i],coeff.inv_l[i],coeff.t[i]))
    assert loop.invalid_pivots==0
    return torch.from_numpy(q)[None],max(bounds)


def replay(hop=480):
    original = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        if hop==480:
            planner = model().eval()
        for sex,start,bp,params,src in trace_cases(hop):
            inputs = commands(bp,params,src.tr.grid)
            prop = torch.tensor([[params["propagation"][k] for k in w.PROP_NAMES]])
            level = torch.tensor([params["spoken_level"]])
            if hop==128:
                g,frames,lung = inputs
                st = wave.pack_stream(g,params,frames,lung,ticks=len(src.air),hop=128,src=src)
                flow,_,_,stats = wave.mock([st],"float64",64)
                flow,stats = torch.from_numpy(flow),torch.from_numpy(stats[0])
                y = brain.propagate(flow,prop,level)
            else:
                batch = dict(base_phys=torch.from_numpy(bp).double()[None],plan=torch.zeros(1,len(bp)//2,30),
                             frames=None,plan_lengths=None,sizes=[len(src.air)//2],
                             lengths=torch.tensor([len(src.air)//2]),noise=torch.from_numpy(src.noise / 1.732)[None],
                             is_female=torch.tensor([sex=='female']))
                with torch.no_grad():
                    y,c,base,u = planner(batch)
                assert torch.count_nonzero(u)==0
                for k in ("A","A_min","A_vol","Av","f0_hz","oq","skew","Psub","sublingual_area",
                          "s_asp","d_gap","s_oq","s_asym","sheen_ctrl","closure_sharp"):
                    assert torch.equal(c[k],base[k]), k
                flow,stats = c["q"],c["stats"][0]
            q,nu = reference(*inputs,params,src,hop)
            y0 = brain.propagate(q,prop,level)
            cos = torch.nn.functional.cosine_similarity(flow,q).item()
            err = (y-y0).abs().max().item()
            assert torch.isfinite(y).all() and torch.isfinite(stats).all() and q.norm()>0
            print(f"{sex} hop={hop} knots={start}:{start+len(bp)} Q_cos={cos:.6f} audio_max_abs={err:.12g} "
                  f"nu_sample={nu:.7f} nu_bound={stats[7]:.7f} bad={int(stats[3])} invalid={int(stats[4])}")
            yield cos,err,nu,stats
    finally:
        torch.set_default_dtype(original)


class TestV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(802)

    def test_panel_plan_cfg_and_physical_trace(self):
        items = [dict(id=uid, body="male") for uid in ("cached", "new")]
        cfg = {"profile_male": {"test": 1}}
        calls = []

        def extract(_, rows, options):
            calls.append(([r["id"] for r in rows], options))
            return {r["id"]: dict(dt=.01, n_frames=2, end=.02, base_f0=dev.gate.BASE_F0["male"],
                                   features=np.full((2, 31), int(bool(options)))) for r in rows}

        def predict(net, plans, alphas):
            self.assertEqual(list(plans), ["new"])
            self.assertTrue(plans["new"]["features"].all())
            return {"new": np.zeros((2, 12))}

        motor = SimpleNamespace(MOTOR_DIM=12, _motor=lambda _: (None, None), _predict=predict,
                                _job=Mock(return_value={"motor_track_100hz": [[0]]}))
        with tempfile.TemporaryDirectory() as tmp, patch.object(dev, "ChimeraDaemon"), \
                patch.object(dev, "extract_plan_features_daemon", extract), \
                patch.dict(sys.modules, build_base_phys_sidecar_v3=motor):
            root = Path(tmp)
            (root / "cached_trace.json").touch()
            result = dev.ensure_panel_traces(root, items, cfg, need_plans=True, plan_cfg={})
            self.assertEqual(calls, [(["new"], cfg), (["cached", "new"], {})])
            self.assertIs(motor._job.call_args.args[-1], cfg)
            with np.load(root / "new_source.npz") as source:
                self.assertTrue(source["features"].all())
            self.assertFalse(result["new"]["features"].any())
            for options in (None, cfg, {}):
                calls.clear()
                dev.ensure_panel_traces(root, items, cfg, build_traces=False, need_plans=True,
                                        plan_cfg=options)
                self.assertEqual(calls, [(["cached", "new"], cfg if options is None else options)])

    def test_guard_plan_distributions(self):
        mean, std = torch.zeros(31), torch.ones(31)
        std[17] = .01
        x = torch.zeros(2, 501, 30)
        valid = torch.ones(2, 501, dtype=torch.bool)
        valid[:, -1] = False
        x[:, -1] = torch.nan
        x[0, 0, 2] = 41.  # isolated valid extreme
        def check(mask=valid):
            train.guard_plan(x, mean, std, mask, ["ok", "bad"], "dev16")
        check()
        for j, n, v in ((17, 500, 1.67), (5, 500, 11.), (8, 25, 26.), (6, 1, float("nan"))):
            x[1, :n, j] = v
            with self.assertRaisesRegex(ValueError, f"dev16 col={j} mean_z=.*p99_z=.*max_z=.*bad"):
                check()
            x[1, :n, j] = 0.
        for mask in (valid.float(), ~torch.ones_like(valid), valid[0]):
            with self.assertRaisesRegex(ValueError, "valid mask"):
                check(mask)
        std[18] = 0.
        check()
        std[17] = -1.
        with self.assertRaisesRegex(ValueError, "std"):
            check()

    def test_crop_endpoint_and_pitch(self):
        ds = train.ClipsV7.__new__(train.ClipsV7)
        full = mixed(18)["base_phys"][0]
        row = dict(id="test", text="x", body="male", samples=4320, shard="x", local=0,
                   offsets=dict(plan=2, pcm=0), frames=9)
        ds.roots, ds.rows, ds.refs = [Path("cache_v3")], [[row]], [[[]]]
        ds.split, ds.panels, ds.source_meta = "val", set(), [{}]
        ds.sidecars = {(0, "x"): dict(base_phys=full, offsets=[(0, 18, 18)], sex=["male"])}
        plan = torch.arange(12.).view(12, 1).expand(12, 30)
        data = dict(plan=plan, pcm=torch.zeros(4320), **{k: torch.arange(12) for k in train.t.PITCH})
        ds._data = lambda *args: data
        reference = v5.upsample_plan(plan[None, 2:11], 18)
        with patch.object(train.t, "assert_disjoint_refs"), \
                patch.object(train.random.Random, "choice", lambda _, seq: seq[-1]):
            for crop in (9, 10, 11, 12, 18):
                ds.crop = crop
                item = ds[0, 0, False, 123]
                left = 8 if crop <= 10 else 0
                n = min(9 - left // 2, crop // 2 + 1)
                self.assertEqual(len(item["plan"]), n)
                self.assertTrue(torch.equal(v5.upsample_plan(item["plan"][None], crop),
                                            reference[:, left:left + crop]))
                for k in train.t.PITCH:
                    self.assertEqual(len(item[k]), (crop + 1) // 2)
                    self.assertEqual(item[k][0], 2 + left // 2)
                row["plan_frames"] = 9

    def test_panel_text_and_bare_plans(self):
        argv = ["--stage", "2", "--out-dir", str(HERE / "unit"), "--cache-dirs", "cache",
                "--trace-dir", "traces", "--text-cache", "words.pt", "--from-rust"]
        with patch("sys.stderr", new_callable=io.StringIO) as errors, self.assertRaises(SystemExit):
            train.parse_args(argv)
        self.assertIn("--panel-text-cache", errors.getvalue())
        args = SimpleNamespace(trace_dir=HERE, bin=Path("mock"))
        rows = [dict(id="a", body="male")]
        plans = {"a": dict(dt=.01, n_frames=9, base_f0=dev.gate.BASE_F0["male"],
                           features=np.zeros((9, 31), np.float32))}
        words = dict(features={"a": torch.ones(1, 768)}, plan_word_timings={"a": [[0., .05]]})
        bp = mixed()["base_phys"][0].numpy()
        trace = [None, None, None, np.zeros(4320), None, None, range(9)]
        with patch.object(train, "ensure_panel_traces", return_value=plans) as ensure, \
                patch.object(train.t.gate, "_mapping", return_value={"male": {}}), \
                patch.object(train, "read_trace_v5", return_value=trace), \
                patch.object(v5, "prepare_controls"), patch.object(v5, "pack_controls_v5", return_value=bp):
            panel = train.UnifiedPanel(args, {}, torch.device("cpu"), "dev16", words, items=rows)
        self.assertEqual(ensure.call_args.kwargs["plan_cfg"], {})
        self.assertEqual(panel.text_features["a"].shape, (1, 18, 768))
        self.assertTrue(panel.text_features["a"][0, :10].all())
        self.assertFalse(panel.text_features["a"][0, 10:].any())
        clips = [(*panel.clips[0][:-1], Mock())]
        planner = Mock(return_value=(torch.ones(1, 4320) * .1, dict(stats=torch.zeros(1, 8)),
                                     dict(Psub=torch.ones(1, 18)), None))
        with patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "stream"):
            train.render_panel(clips, planner, None, torch.device("cpu"), panel.text_features)
        self.assertIs(planner.call_args.args[0]["text_features"], panel.text_features["a"])

    def test_kernel(self):
        for dtype in ("float32","float64"):
            size = np.dtype(dtype).itemsize
            r = wave.resources(wave.build(dtype,True))
            for key,words,warps in (("forward",2984,4),("backward",5445,2)):
                self.assertEqual(r[key]["shared_per_warp"],size*words)
                self.assertEqual(r[key]["warps"],warps*4//size)
            errors = [native_differences(dtype,n) for n in (1,502)]
            # Mixed waveform, Ag and terminal seeds, branch-stable perturbations.
            for hop,n in ((1,14),(128,142),(480,23)):
                errors.append(projections(fixture(hop,n)[0],dtype))
            # Explicit rest, pressure target, then motion target. Both 480-tick
            # ramps need their endpoints now that the first ramp isn't implicit.
            onset = fixture(480,2*480+1)[0]
            onset.tensors[3][:] = wave.initial()
            ctrl = onset.tensors[0]
            ctrl[:] = ctrl[[0,0,1]]
            L.field(ctrl,L.CTRL,'P_sub')[:,0] = [0.,9600.,9600.]
            errors.append(projections(onset,dtype,from_rest=True))
            if dtype=="float64":
                errors.append(projections(fixture(480,502)[0],dtype))
            worst = {key:max(e[key] for e in errors if key in e) for key in errors[-1]}
            print(dtype,' '.join(f'{k}={v:.12g}' for k,v in worst.items()))
            for k,v in worst.items():
                self.assertLess(v,1.e-5,k)

    def test_hop480_knot_vjp(self):
        """Two cycle wraps in different knot intervals, then 80 ticks on the final row."""
        st = fixture(hop=480,ticks=1040)[0]
        ctrl = st.tensors[0]
        L.field(ctrl,L.CTRL,"P_sub")[:,0] = [7200.,6500.,7800.]
        fr = L.field(ctrl,L.CTRL,"frames")
        self.assertEqual(w.GLOT_FRAME_NAMES.index("period_scale"),w._GLOT_LINEAR)
        for name,values in dict(f0_hz=[246.,238.,252.],oq=[.52,.57,.51],skew=[.62,.60,.63],
                                abduction=[.017,.023,.015],closure=[.032,.04,.028],s_oq=[.02,-.01,.01],
                                effort_pressure=5.6,period_scale=[.99,1.02,1.05],tail_creak=[.14,.21,.18],
                                s_asym=.02,d_asym=.01,fry=.04).items():
            fr[:,w.GLOT_FRAME_NAMES.index(name)] = values

        # Seed the lung and fold state together, including the wrap-only cache.
        end = np.zeros((1,wave.NS))
        L.field(end,L.STATE,"lung")[:] = .002
        for name in ("phase","static_sm","closure_sm","q","sk","sh","zw","ef","asym",
                     "cycle_period_scale","cycle_amp","amp_sm","gap_sm","voicing_sm"):
            L.field(end,L.STATE,"folds")[0,w.GLOT_STATE_NAMES.index(name)] = 1.
        zero = np.zeros((1,st.ticks))
        names = ("P_sub",*w.GLOT_FRAME_NAMES)
        def adjoint(dtype):
            out,grads = wave.mock([st],dtype,64,(zero,zero,end))
            self.assertFalse(out[3][0,3:5].any())
            return grads[0][0,:,-len(names):]

        # CTRL ends with P_sub, f0_hz, then the remaining fold commands.
        steps = np.array([.05,.001]+[1.e-5]*(L.NF-1))
        trials = []
        for row in range(len(ctrl)):
            for col,h in enumerate(steps):
                for sign in (-1,1):
                    x = ctrl.copy()
                    x[row,col-len(names)] += sign*h
                    trials.append(wave.Stream((x,*st.tensors[1:]),st.ticks,st.hop,st.mesh))
        y = wave.mock(trials,"float64",64)[2]
        fd = ((y[1::2]-y[::2])@end[0]).reshape(len(ctrl),-1)/(2*steps)
        fp64,fp32 = adjoint("float64"),adjoint("float32")
        # Both neighbors must contribute. The last row sees no new cycle wrap.
        held = 1+w._GLOT_LINEAR
        self.assertTrue(np.all(fd[:,:held]!=0))
        self.assertTrue(np.all(fd[:-1,held:]!=0))
        np.testing.assert_array_equal(fp64[-1,held:],0.)
        np.testing.assert_array_equal(fp32[-1,held:],0.)
        np.testing.assert_array_equal(fd[-1,held:],0.)
        for label,actual,ref,limit in (("FP64 FD",fp64,fd,1.e-6),("FP32 vs FP64",fp32,fp64,1.e-5)):
            errors = {name:relative(a,b) for name,a,b in zip(names,actual.T,ref.T)}
            for row in range(len(ctrl)):
                errors[f"P_sub[{row}]"] = relative(actual[row,0],ref[row,0])
            worst = max(errors,key=errors.get)
            print(f"hop=480 {label} max_rel_L2={errors[worst]:.12g} ({worst})")
            for name,error in errors.items():
                self.assertLess(error,limit,name)

    def test_bridge(self):
        stream,params,src = fixture(480,502)
        for i,mesh in enumerate((None,stream.mesh)):
            p = anatomy.resolve(float(i))
            b = torch.tensor([p["body"][k] for k in w.BODY_NAMES],dtype=torch.double,requires_grad=True)
            a = bridge.build_fixed_torch(b,mesh)
            expected = torch.tensor(wave.fixed(p,mesh))
            torch.testing.assert_close(a,expected,atol=4e-14,rtol=3e-14)
            # Normalize the cotangent by physical scale to include small
            # conductances and the spring constants in one objective.
            weight = torch.randn_like(a)/expected.abs().clamp_min(1.e-12)
            grad, = torch.autograd.grad(a@weight,b)
            for col,key in enumerate(w.BODY_NAMES):
                if b[col].item()==0 or key=="k":
                    continue
                h = 1.e-5*abs(b[col].item())
                d = torch.zeros_like(b)
                d[col] = h
                numeric = ((bridge.build_fixed_torch(b.detach()+d,mesh)-
                            bridge.build_fixed_torch(b.detach()-d,mesh))@weight)/(2*h)
                torch.testing.assert_close(grad[col],numeric,atol=1e-8,rtol=1e-6,msg=key)
        spec,white = a6_sources.fixed_noise(src)
        base = torch.from_numpy(spec)
        gains = torch.tensor(src.gains,requires_grad=True)
        scales = torch.ones(2,len(gains),dtype=torch.double,requires_grad=True)
        def spec_fn(g,sc):
            return bridge.build_spec_torch(base,g,sc[0],sc[1])
        torch.testing.assert_close(spec_fn(gains,scales),base,rtol=0,atol=0)
        self.assertTrue(torch.autograd.gradcheck(spec_fn,(gains,scales),fast_mode=True))
        filters = torch.tensor([[params["body"][k] for k in ("sheenBandScale","aspirationHz")]],
                               dtype=torch.double,requires_grad=True)
        def white_fn(p):
            return bridge.filter_white_torch(torch.tensor(src.noise)[None],gains.detach()[None],
                                             p[:,0],p[:,1])[0]
        torch.testing.assert_close(white_fn(filters),torch.tensor(white),atol=1e-13,rtol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(white_fn,(filters,),fast_mode=True))

    def test_trace_spec_fractional_blend(self):
        c = v5.unpack_controls_v5(mixed(1)["base_phys"][1:].double())
        c["art"][...,0] = 10.25
        body = anatomy.resolve(1.)["body"]
        c.update(body=torch.tensor([[body[k] for k in bridge.BODY_NAMES]],dtype=torch.double),
                 is_female=torch.tensor([True]),jet_pos=torch.tensor([[26.]]),
                 jet_level=torch.ones(1,1),jet_shift=torch.zeros(1,1),jet_gap=c["art"][...,8],
                 relocate=torch.tensor([[False]]))
        faces = torch.tensor(brain.MESH.faces.argmax(0)+1)[None]
        # The v5 trace rounds incisors and has binary contact. Supply an A5
        # fractional contact while exercising the real brightness gate and packing.
        with patch.object(bridge,"_alveolar_contact",return_value=torch.tensor([[.375]])):
            spec = bridge.trace_spec_torch(c,faces,128)
        row = dict(zip(L.SPEC,spec[0,0].tolist()))
        self.assertEqual(row["blend"],.375)
        self.assertNotEqual(row["tf"],row["tf2"])
        self.assertEqual([row["tf"],row["tf2"]],faces[0,25:27].tolist())

    def test_a5_replay(self):
        records = list(replay())
        self.assertEqual(len(records),2)
        for cosine,err,nu,stats in records:
            self.assertGreaterEqual(cosine,.999)
            self.assertLess(err,1.e-8)
            self.assertLess(nu,1.)
            self.assertLess(stats[7],1.)
            self.assertEqual(stats[3:5].sum(),0)

    def test_a5_rust_hop128(self):
        records = list(replay(128))
        self.assertEqual(len(records),2)
        for cosine,err,nu,stats in records:
            self.assertAlmostEqual(cosine,1.,places=14)
            self.assertLess(err,1.e-13)
            self.assertLess(max(nu,stats[7]),1.)
            self.assertEqual(stats[3:5].sum(),0)

    def test_text_alignment(self):
        features = torch.randn(2,768,dtype=torch.float16)
        front = {"flat":[dict(isDiph=True,wordEnd=True),dict(isDiph=False,wordEnd=True)]}
        tl = dict(segments=[dict(ipa=i,kind="phone") for i in "abc"],
                  aligned_phones=[[240,480],[480,720],[960,1440]],
                  phone=[-1,0,1,-1,2],plan_seconds=[0.,.005,.01,.015,.02,.03])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp)/"words_v2.pt"
            torch.save(dict(version="prosody_v2/word_bpe_1",features={"u":features},source={},
                            frontends={"u":zlib.compress(json.dumps(front).encode())},catalog={}),path)
            cache = text_features.TextCache(path)
            for ordinary in (False,True):
                x = text_features.clip_text(cache,{"id":"u"},dict(timelines=[tl]),0,5,start=1,ordinary=ordinary)
                self.assertTrue(torch.equal(x,torch.stack((features[0],features[0],torch.zeros(768),
                                                         features[1],features[1]))))
            for missing in (cache,None):
                self.assertEqual(text_features.clip_text(missing,{"id":"x"},{},0,4).count_nonzero(),0)

    def test_contact_and_relocation(self):
        b = model().brain
        case = mixed()
        bp = case["base_phys"]
        base = v5.unpack_controls_v5(bp)
        base["A_min"][:,:,8] = .18
        base["A"][:,:,8] = .20
        u = bp.new_zeros((*bp.shape[:2],brain.FULL_DIM))
        u[0,:,brain.SOURCE_END+3+36+26] = 17.
        u.requires_grad_()
        inputs,_,c,_ = b.physical_controls(u,bp,b.body_profile.anchors,None,None,case["sizes"][0],
                                          case["noise"],is_female=case["is_female"])
        self.assertTrue(c["relocate"][0].all())
        self.assertFalse(c["jet_orig_ok"][0].any())
        self.assertTrue((c["jet_level"][0]<.04).all())
        spec = inputs[4]
        L.field(spec,L.SPEC,"sg").sum().backward()
        self.assertGreater(u.grad[0,:,brain.SOURCE_END+2].abs().sum(),0.)
        self.assertEqual(c["A"].shape[-1],36)

    @torch.no_grad()
    def test_r3_identity_and_profile_bounds(self):
        batch = mixed()
        rust = model()
        rust.set_stage(0)
        baseline, ref, _, _ = rust(batch)
        planner = brain.PlannerV7(profile_mode="full", d_model=32, n_layers=1, grad_checkpoint=False)
        b = planner.brain
        y, c, _, u = planner(batch)
        for value in (u, c["static_oq_shift"], c["static_sharp_shift"]):
            self.assertEqual(value.count_nonzero(), 0)
        self.assertTrue(torch.equal(c["q"], ref["q"]))
        self.assertTrue(torch.equal(y, baseline))
        self.assertLess(c["stats"][:, 7].max(), 1.)
        audio, peak = brain.propagate_with_peak(c["q"], c["prop"], planner.level)
        self.assertTrue(torch.equal(audio, baseline))
        self.assertTrue((peak >= audio.abs().amax(1)).all())
        profiles = train._profiles(b)
        for p in profiles.values():
            self.assertTrue(torch.equal(p.profiles(), p.anchors))
            self.assertTrue((p.anchors[:, p.cols[~p.add]] > 0).all())
            p.raw[1].fill_(100.)
        for p, key in ((b.glot_profile, "zipperWedgeMs"), (b.body_profile, "oral_mucosa")):
            p.raw[1, p.names.index(key)] = -100.
        b.oq_offset_bias.fill_(10.)
        b.sharp_offset_bias.fill_(-10.)
        b.project_profiles()
        self.assertTrue((b.oq_offset_bias == 3.5).all() and (b.sharp_offset_bias == -3.0).all())
        self.assertTrue(torch.allclose(b.oq_offset_bias * brain.OQ_BIAS_SCALE, torch.full((2,), .35)))
        self.assertTrue(torch.allclose(b.sharp_offset_bias * brain.SHARP_BIAS_SCALE, torch.full((2,), -.45)))
        values = {}
        for p in profiles.values():
            self.assertTrue(((p.raw >= p.raw_lo) & (p.raw <= p.raw_hi)).all())
            self.assertTrue(torch.isfinite(p.drift()).all())
            values.update(zip(p.names, p.profiles()[1, p.cols].tolist()))
        for key, lo in dict(skew2=.85, tension=.75, sheenScale=2., visc_hi_hz=5000.,
                            trachea_rad=.15, directivity_db=5.5).items():
            self.assertGreater(values[key], lo, key)
        self.assertLess(values["zipperWedgeMs"], .10)
        self.assertLess(values["oral_mucosa"], .10)

    def test_relaxed_trust_and_offsets(self):
        planner = brain.PlannerV7(profile_mode="full", stage=0, d_model=32, n_layers=1)
        b = planner.brain
        self.assertFalse(b.oq_offset_bias.requires_grad or b.sharp_offset_bias.requires_grad)
        planner.set_stage(2)
        opt = train.optimizer_for(planner, 3e-4, weight_decay=.04)
        groups = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(groups["motor"]["weight_decay"], .04)
        self.assertEqual(groups["glot"]["weight_decay"], 0.)
        self.assertEqual(groups["glot"]["lr_scale"], 20.)
        for p in (b.oq_offset_bias, b.sharp_offset_bias):
            self.assertIn(p, set(groups["glot"]["params"]))
            self.assertNotIn(p, set(groups["motor"]["params"]))
        batch = mixed()
        base = b._base(batch["base_phys"], batch["is_female"])
        shifted = dict(base, oq=base["oq"] + .15, static_oq_shift=.15)
        trust = loss.physical_trust_region_loss
        self.assertGreater(trust(shifted, base, batch["frames"]), .6)
        shifted.update(closure_sharp=base["closure_sharp"] - .2, static_sharp_shift=-.2)
        with torch.no_grad():
            b.glot_profile.raw.fill_(1.)
        profiles = [b.glot_profile]
        self.assertGreater(loss.static_trust_loss(profiles), 0.)
        relaxed_val = trust(shifted, base, batch["frames"], profiles, phys_mode="relaxed")
        expected_static = .02 * loss.static_trust_loss(profiles)
        torch.testing.assert_close(relaxed_val, expected_static, rtol=1e-5, atol=1e-6)
        self.assertGreater(relaxed_val, 0.)
        self.assertLess(relaxed_val, .10 * loss.static_trust_loss(profiles))
        # Dynamic effort_pressure shift must NOT be exempted inside static_oq_shift.
        with torch.no_grad():
            b.glot_profile.raw.zero_()
            b.oq_offset_bias.zero_()
            b.sharp_offset_bias.zero_()
        u = torch.zeros(batch["base_phys"].shape[0], batch["base_phys"].shape[1], brain.FULL_DIM)
        u[..., 25] = 2.0  # change effort_pressure dynamically
        _, _, c_dyn, _ = b.physical_controls(
            u, batch["base_phys"], b.body_profile.anchors[batch["is_female"].long()],
            None, None, max(batch["sizes"]), batch["noise"], batch["frames"],
            is_female=batch["is_female"])
        self.assertEqual(c_dyn["static_oq_shift"].count_nonzero(), 0)
        self.assertEqual(c_dyn["static_sharp_shift"].count_nonzero(), 0)

    @torch.no_grad()
    def test_dyn6_independent_and_shortcut_gain(self):
        batch = mixed()
        for profile in ("legacy", "full"):
            original = brain.PlannerV7(profile_mode=profile, d_model=32, n_layers=1)
            self.assertEqual(original.brain.dyn6_mode, "legacy")
            self.assertEqual(original.shortcut_gain, 1.)
            for mode, radius in (("legacy", .10), ("wide", .24)):
                p = brain.PlannerV7(profile_mode=profile, dyn6_mode=mode, shortcut_gain=.25,
                                    d_model=32, n_layers=1).eval()
                p.load_state_dict(original.state_dict(), strict=True)
                b = p.brain
                b.dyn6_head.bias[3] = 1.
                b.text_proj.bias.fill_(2.)
                with patch.object(b, "physical_controls", side_effect=StopIteration) as convert, \
                        self.assertRaises(StopIteration):
                    p(batch)
                args = convert.call_args
                self.assertTrue((args.args[0][..., brain.BASE_DIM:brain.SOURCE_END] == .5).all())
                _, _, c, ref = b.physical_controls(*args.args, **args.kwargs)
                torch.testing.assert_close(c["s_oq"], ref["s_oq"] + radius * math.tanh(1.))
        with self.assertRaisesRegex(ValueError, "dyn6"):
            brain.PlannerV7(dyn6_mode="full")

    def test_balanced_trust_and_old_modes(self):
        batch, b = mixed(), model().brain
        base = b._base(batch["base_phys"], batch["is_female"])
        lengths = torch.tensor([15, 10])
        valid = loss._knots(lengths, 18)
        controls = dict(base, oq=base["oq"] + .15, static_oq_shift=.15,
                        closure_sharp=base["closure_sharp"] - .2, static_sharp_shift=-.2)
        with torch.no_grad():
            b.glot_profile.raw.fill_(.7)
        profiles = [b.glot_profile]
        static = loss.static_trust_loss(profiles)
        biases = (torch.tensor([1., -1.], requires_grad=True), torch.tensor([2., 0.]))
        trust = loss.physical_trust_region_loss
        for name, scale, r in (("s_oq", .08, 2.), ("s_asym", .12, -.5),
                               ("s_asp", .03, 1.5), ("d_gap", .06, -3.)):
            value = base[name] if name in ("s_asp", "d_gap") else torch.zeros_like(base[name])
            controls[name] = (value + scale * r).masked_fill(~valid, 123.).requires_grad_()
        result = trust(controls, base, lengths, profiles, phys_mode="balanced", static_biases=biases)
        expected = .05 * static + .05 * 1.5
        for r in (2., .5, 1.5, 3.):
            expected += .25 * ((.5 * r**2 if r < 1 else r - .5) + .25 * max(0., r - 1)**2)
        torch.testing.assert_close(result, expected)
        result.backward()
        torch.testing.assert_close(biases[0].grad, torch.tensor([.025, -.025]))
        for k in ("s_oq", "s_asym", "s_asp", "d_gap"):
            self.assertFalse(controls[k].grad[~valid].any())
            self.assertTrue(controls[k].grad[valid].ne(0).all())

        # Independent pre-r4 reference, including the extra area hinge.
        controls["A_vol"] = base["A_vol"] * 1.6
        for mode, scale, weight in (("legacy", .12, .10), ("relaxed", .25, .02)):
            relaxed = mode == "relaxed"
            dyn = (dict(controls, oq=controls["oq"] - .15, closure_sharp=controls["closure_sharp"] + .2)
                   if relaxed else controls)
            ref = loss.v4.physical_trust_region_loss(
                dyn, base, lengths, scales=loss.RELAXED_SCALES if relaxed else None,
                hinge=0. if relaxed else 1., is_female=torch.zeros_like(base["is_female"]))
            d = (controls["A_vol"].log() - base["A_vol"].log()) / scale
            cost = torch.nn.functional.smooth_l1_loss(d, torch.zeros_like(d), reduction="none")
            if not relaxed:
                cost = cost + (d.abs() - 1).relu().square()
            ref = ref + loss._mean(cost, valid[..., None]) + weight * static
            self.assertTrue(torch.equal(ref, trust(controls, base, lengths, profiles,
                                                  phys_mode=mode, static_biases=biases)))

    def test_utterance_band_ratio(self):
        sizes = [4800, 3840]
        x = torch.randn(2, max(sizes), dtype=torch.float64)
        y = torch.randn_like(x, requires_grad=True)
        loss_val = loss.utterance_band_ratio_loss(y, x, sizes, [48000, 24000])
        self.assertTrue(torch.isfinite(loss_val) and loss_val > 0)
        loss_val.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertTrue((y.grad.norm(dim=1) > 0).all())
        self.assertEqual(y.grad[1, sizes[1]:].count_nonzero(), 0)
        # Doubling one band's amplitude multiplies only its power ratio by four.
        t = torch.arange(4800, dtype=torch.float64) / 48000
        low, mid, high = [(2 * math.pi * hz * t).sin()[None] for hz in (200, 700, 1400)]
        actual = loss.utterance_band_ratio_loss(2 * low + mid + high, low + mid + high, [4800], 24000)
        self.assertAlmostEqual(float(actual), math.log(4.), places=8)

    def test_full_step_text_and_resume(self):
        batch = mixed()
        planner = model()
        b = planner.brain
        self.assertEqual(set(b.glot_profile.names),set(w.GLOT_V6_NAMES)-{"k"})
        self.assertEqual(set(b.prop_profile.names),set(w.PROP_NAMES))
        self.assertEqual(len(b.body_profile.names),42)
        for profile in train._profiles(b).values():
            self.assertTrue(torch.equal(profile.profiles(),profile.anchors))
        def motor(text):
            return b(batch["plan"],batch["base_phys"],torch.zeros(2,v5.SPK_DIM),batch["frames"],
                     batch["plan_lengths"],is_female=batch["is_female"],text=text)
        optimizer = train.optimizer_for(planner,3.e-4)
        y,c,ref,u = planner(batch)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(u.count_nonzero(),0)
        self.assertTrue(torch.equal(u,motor(None)))
        self.assertEqual(c["stats"][:,3:5].sum(),0)
        self.assertTrue((c["stats"][:,7]<1.).all())
        # No profile drift, trust loss, artificial parameter penalty, or
        # auxiliary head objective contributes to the acoustic gradient check.
        (y*torch.randn_like(y)).sum().backward()
        for name in ("slow_head","fast_head","source_head","event_head","dyn6_head","text_proj"):
            for p in getattr(b,name).parameters():
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name)
        self.assertTrue((b.dyn6_head.weight.grad.abs().sum(1)>0).all())
        for name,m in train._profiles(b).items():
            g = m.raw.grad
            self.assertTrue(torch.isfinite(g).all(),name)
            dead = [k for k,a in zip(m.names,g.abs().sum(0)) if a==0]
            self.assertEqual(dead,[],name)
        print("dead heads=0  GLOT=24/24 BODY=42/42 PROP=9/9 dyn6=6/6")
        with torch.no_grad():
            b.text_proj.weight[0,0] = .02
            self.assertGreater((motor(batch["text_features"])-motor(None)).abs().max(),1.e-6)
            b.text_proj.weight.zero_()
        optimizer.step()
        with torch.no_grad():
            target,controls,base,cmd = planner(batch)
            self.assertTrue(torch.isfinite(target).all())
            f0 = ref["f0_hz"][:,::2]
            voiced = torch.ones_like(f0,dtype=torch.bool)
            labels = dict(batch,pcm=y.detach(),f0=f0,voiced=voiced,pitch_valid=voiced,
                          rho=torch.full_like(f0,.8),base_phys=base,target_sr=torch.tensor([44100,24000]))
            terms = loss.LossV7("cpu")(target,labels,controls)
            self.assertTrue(torch.isfinite(terms["loss"]))
            self.assertEqual(terms["contact_bce"],0.)
            self.assertTrue(torch.isfinite(loss.physical_trust_region_loss(controls,base,batch["frames"])))
            self.assertTrue(torch.isfinite(loss.smoothness_loss_v7(cmd,batch["frames"],controls=controls)))
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            argv = ["--stage","2","--cache-dirs","cache_v3","--trace-dir",str(v5.DIAG),"--out-dir",tmp]
            args = train.parse_args(argv+["--from-rust"])
            self.assertEqual((args.low_weight,args.fourband_weight,args.hb_weight),(.20,.50,.45))
            train._save(args,planner,optimizer,1,{},0,1,torch.device("cpu"),"rust_init",False)
            fresh = model()
            state = train._load(train.parse_args(argv+["--resume"]),fresh,1)
            self.assertEqual(state["brain_schema"],"v7_unified_200hz_v1")
            self.assertEqual(state["cursor"],1)
            opt = train.optimizer_for(fresh,args.lr)
            opt.load_state_dict(state["optimizer"])
            self.assertEqual(len(opt.state),len(optimizer.state))
            with torch.no_grad():
                y2,_,_,u2 = fresh(batch)
            self.assertTrue(torch.equal(cmd,u2) and torch.equal(target,y2))
            with self.assertRaises(ValueError):
                train._inside(HERE.parent/"unsafe.pt")


if __name__=="__main__":
    unittest.main()

