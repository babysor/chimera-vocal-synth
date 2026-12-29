#!/usr/bin/env python3
"""RouteA_v6_p4_P2v3 / physical CUDA comparison on dev16.

All render jobs use --no-cavity. P2 acts on the motor plan only. Rust Ag and
the closed-loop zipper conditions use the same trace. Only rung1b drops
the v2 solver inputs. Use --absolute-gain to omit RMS normalization.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] if HERE.name=="v4_r73_work" else HERE.parent
ROOT = Path("/workspace/ut-phys")
if sys.path[0]!=str(HERE):
    sys.path.insert(0,str(HERE))
for path in (EXP, EXP/"diff_fdtd"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

import waveguide_v4_cuda as w

RUST = "rung0_v6p4_p2v3"
# name, control rate, use Rust Ag, use v2 sidecar when available
RUNGS = (("rung1a_v4_rustag",750,True,True), ("rung1b_v4_singleA",750,True,False),
         ("rung2a_v4_zipper_750",750,False,True), ("rung2b_v4_zipper_100",100,False,True),
         ("rung2c_v4_zipper_200",200,False,True))
BASE_F0 = {"male": 84.5, "female": 168.0}
# Audit only actual sinks. Sending an entire JSON object to the daemon
# does not mean that its fields are implemented in the CUDA tract.
_BODY_KEYS = set("""pharynxScale oralScale pharynxWallR oralWallR wallMassScale
tracheaAreaScale tracheaRad foldLengthScale glottalSlitScale lipBaffle wallRadHpHz
fossaScale fossaAreaScale fossaAsym sibilantBandScale valleculaScale ventricleArea
sublingualArea buccalArea sphenoidScale mucosaHz mucosaR oralMucosa thermalLossScale
thermalHz thermalLoScale thermalLoHz viscHiScale viscHiHz teethNoiseScale
constrictionNoiseScale alvBoostScale jetVortex v7SibilantJet v7StopRelease
voicedNoiseScale openAspiration openAspLow aspirationHz sheenScale sheenBandScale
sonorantShadeScale v6AspDiss mod0B2Scale mod0B3Scale""".split())
_PROP_KEYS = set("""propHpHz chestTilt chestFreqHz propMidHz propMidDb directivityDb
hfAirHz propWet propVelvet""".split())
_TRACE_KEYS = set("""pharynxAreaScale oralAreaTaper tractCos1 tractCos2 epilarynx
tbXOffset jawOffset articStable epilarynxFix finalBurstFix v6ShortChcf""".split())
# Rust exports the current input OQ and the preceding cached sharpness.
_CACHED = {"oqDelta","foldOpenPhaseBias","skew2"}


def _audit(cfg,sex):
    result = {}
    for sec in ("profile_"+sex,"v2_"+sex):
        keys = set(cfg[sec])
        direct = {k:sorted(keys&v) for k,v in (
            ("body",_BODY_KEYS),("propagation",_PROP_KEYS),
            ("glottis",set(w.GLOT_V6_NAMES)|{"glottisV6","v6Perturb"}),
            ("velum",{"nasalCoupling"}))}
        if sec=="v2_"+sex:
            fixed = dict(closedPortFix=1.,v6DualArea=1.,v6RadAlign=1.,v6JetContinuous=0.)
            direct["route_a_tract"] = sorted(k for k,v in fixed.items() if cfg[sec].get(k)==v)
        mapped = set().union(*direct.values())
        trace = (keys-mapped)&_TRACE_KEYS
        result[sec] = dict(total=len(keys),mapped=len(mapped),destinations=direct,
            cached_in_trace=sorted(keys&_CACHED),trace_only=sorted(trace),
            unmapped=sorted(keys-mapped-trace))
    return result


def _mapping(cfg, items):
    if cfg["name"] != "RouteA_v6_p3" or cfg.get("disable_cavity") is not True:
        raise ValueError("expected no-cavity Route A v6 p3 configuration")
    if (Counter(it["body"] for it in items) != {"male":8, "female":8}
            or len({it["id"] for it in items}) != 16):
        raise ValueError("dev16 requires 16 unique items, 8 male and 8 female")
    mapping = {}
    for sex, f0 in BASE_F0.items():
        body = w.body_from_route_a_config_v4(cfg, sex)
        prop = w.propagation_from_route_a_config(cfg, sex)
        nasal = cfg["profile_"+sex]["nasalCoupling"]
        if (body.shape != (w.BODY_DIM,) or not np.isfinite(body).all() or (body<0).any()
                or not np.isfinite(list(prop.values())).all() or not nasal>0):
            raise ValueError("invalid profile mapping for "+sex)
        fixed = w._unpack(w._fixed(body[None],sex),sex)
        if np.min(fixed["dx"]) <= w.C/w.FS or not np.all(fixed["area"]>0):
            raise ValueError("unstable or nonpositive rest geometry for "+sex)
        glot = w.glot_v6_from_route_a_config(cfg,sex)
        if tuple(glot)!=w.GLOT_V6_NAMES or not np.isfinite(list(glot.values())).all():
            raise ValueError("invalid glottis mapping")
        p = cfg["profile_"+sex]
        # HumanVoice gain_base and spoken levels (human_voice.rs:102-103,
        # 1411-18,1919). Apply both before DC blocking and peak limiting.
        mapping[sex] = dict(base_f0=f0,body=dict(zip(w.BODY_NAMES,body.tolist())),
            spoken_level=.875*.60 if sex=="female" else .62,
            nasal_coupling=nasal,propagation=prop,glottis=glot,audit=_audit(cfg,sex),
            event_plan=cfg["v2_"+sex].get("v6EventPlan",0.)>.5,
            effort_sharp=p.get("effortSharp",.40),
            tail_creak=p.get("tailCreak",.06),
            length_scale=[.99*p["pharynxScale"],p["oralScale"]])
    return mapping


def _trace(args, items, cfg, trace_dir):
    import torch
    from eval_harness import ChimeraDaemon
    from p2_motor_model import (MAX_AMP, FEAT_DIM, MOTOR_DIM, P2MotorNetV3,
                                extract_plan_features_daemon, predict_motor_tracks)
    # Same p2_v3_phys_lp branch as load_p2_motor. Read once for both the
    # network and the sex-specific best alphas used in eval_held64_final.
    ck = torch.load(str(args.motor), map_location="cpu", weights_only=False)
    if ck["arch"] != "p2_v3_phys_lp":
        raise ValueError("expected a p2_v3_phys_lp checkpoint")
    net = P2MotorNetV3(feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
                        motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
                        ch=int(ck.get("ch", 128)), sigma=float(ck.get("sigma", 4.5)))
    net.load_state_dict(ck["state_dict"])
    net = net.eval().to("cuda")
    alphas = dict(alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
    del ck
    daemon = ChimeraDaemon(bin_path=args.bin.resolve(), jobs=args.jobs, no_cavity=True)
    try:
        features = extract_plan_features_daemon(daemon, items, cfg)
        tracks = predict_motor_tracks(net, features, device="cuda", alpha=1., **alphas)
        jobs = []
        for it in items:
            iid, sex = it["id"], it["body"]
            base_f0 = BASE_F0[sex]
            if features[iid]["base_f0"] != base_f0:
                raise ValueError(f"{iid} wrong plan_features base_f0")
            # render.rs writes ArticKey channels at 4 + key.index().
            plan_art = np.ascontiguousarray(features[iid]["features"][:,[12,13,14,19]],np.float32)
            if features[iid]["dt"]!=.01 or plan_art.shape!=(features[iid]["n_frames"],4):
                raise ValueError(f"{iid} invalid 100 Hz plan articulation")
            np.save(trace_dir/f"{iid}_plan_art.npy",plan_art)
            tr = tracks[iid]
            if tr.shape != (features[iid]["n_frames"], MOTOR_DIM) or not np.isfinite(tr).all():
                raise ValueError(f"{iid} invalid 100 Hz P2 motor track")
            # render_with_motor_daemon serialisation. resolve_job reads
            # f0_hz, the plan_features response and trace metadata say base_f0.
            tr_c = np.clip(np.nan_to_num(tr, nan=0., posinf=0., neginf=0.),
                           -MAX_AMP/.6, MAX_AMP/.6)
            # Save the wire values, including clipping and four-place rounding.
            motor = np.round(tr_c.astype(np.float64),4)
            np.save(trace_dir/f"{iid}_motor.npy",motor)
            # The plan_features call already used the same post-warp plan.
            # Keep its segment clock and closure for cached zipper renders.
            plan = features[iid]
            np.savez(trace_dir/f"{iid}_source.npz",end=plan["end"],
                     features=plan["features"][:,[3,-10,-7,-5,-4]])
            jobs.append(dict(plan_id=iid, stem=iid, profile=cfg["profile_"+sex],
                v2=cfg["v2_"+sex], f0_hz=base_f0,
                motor_track_100hz=motor.tolist()))
        daemon._call(dict(cmd="trace_physics", out_dir=str(trace_dir.resolve()), jobs=jobs,
                          disable_cavity=True, float=True))
    finally:
        daemon.close()
    return alphas


def _decode_aux(meta, data):
    """Decode Rust Trace v2 aux rows: [ph_vol(n), or_vol(m), ph_min(n), or_min(m), *aux_names]."""
    n, m = int(meta["n_ph"]), int(meta["n_or"])
    prefix = 2 * (n + m)
    default_names = [
        "p_lung_target", "teeth_s", "labiodental", "lateral",
        "sublingual_area", "sheen_gain", "sheen_open_gain", "asp_low_gain",
        "ph_len_sim", "or_len_sim", "oral_noise_idx_fixed", "noise_level_fixed",
    ]
    scalar_names = list(meta.get("aux_names", default_names))
    width = int(meta.get("aux_cols", prefix + len(scalar_names)))
    if (width != prefix + len(scalar_names)
            or data.size != meta["n_ctrl"] * width
            or not np.isfinite(data).all()):
        raise ValueError("Trace v2 auxiliary row count, width or finite-value check failed")
    rows = data.reshape(meta["n_ctrl"], width)
    aux = dict(
        ph_vol=rows[:, :n],
        or_vol=rows[:, n:n + m],
        ph_min=rows[:, n + m:2 * n + m],
        or_min=rows[:, 2 * n + m:prefix],
    )
    for j, name in enumerate(scalar_names):
        if name in aux:
            raise ValueError(f"duplicate Trace v2 field {name}")
        aux[name] = rows[:, prefix + j]
    required = {
        "ph_vol", "or_vol", "ph_min", "or_min",
        "p_lung_target", "teeth_s", "labiodental", "lateral",
        "sheen_gain", "sheen_open_gain", "asp_low_gain",
        "ph_len_sim", "or_len_sim",
    }
    missing = sorted(required - aux.keys())
    if missing:
        raise ValueError(f"missing Trace v2 fields {missing}")
    nonneg = (
        "ph_vol", "or_vol", "ph_min", "or_min",
        "p_lung_target", "teeth_s",
        "sublingual_area", "sheen_gain", "sheen_open_gain", "asp_low_gain",
        "noise_level_fixed",
    )
    if (any((aux[k] < 0).any() for k in nonneg if k in aux)
            or (aux["labiodental"] < -0.1).any() or (aux["lateral"] < -0.1).any()
            or (aux["ph_len_sim"] <= n * w.C * w.H).any()
            or (aux["or_len_sim"] <= m * w.C * w.H).any()):
        raise ValueError("nonphysical Trace v2 controls or unstable simulation lengths")
    return aux


def _read(trace_dir, it, step0):
    iid = it["id"]
    meta, ag, ctrl, wav = step0._load_trace(trace_dir, iid)
    if (meta["base_f0"] != BASE_F0[it["body"]] or meta["is_female"] != (it["body"]=="female")
            or meta["fs_internal"]!=96000 or meta["ctrl_hz"]!=750 or len(ag)!=2*len(wav)
            or not len(wav) or meta["n_ag_96k"]!=len(ag) or meta["n_samples_out"]!=len(wav)
            or meta["row_width"]!=meta["n_ph"]+meta["n_or"]+13
            or meta["n_ctrl"]!=(len(ag)+127)//128):
        raise ValueError(f"{iid} unexpected trace geometry, rate, F0 or duration: {meta}")
    if ag.min()<0 or not all(np.isfinite(x).all() for x in (ag,ctrl,wav)):
        raise FloatingPointError(f"{iid} nonphysical trace")
    path = trace_dir/f"{iid}_plan_art.npy"
    plan_art = np.load(path,allow_pickle=False) if path.exists() else None
    aux = None
    if meta.get("schema_version",1)>=2:
        # A declared v2 trace must be complete. Never score a damaged
        # sidecar as the exact solver ceiling.
        aux_path = trace_dir / meta.get("aux_file", f"{iid}_aux.f32")
        aux = _decode_aux(meta, np.fromfile(aux_path, dtype="<f4"))
    motor_path = trace_dir/f"{iid}_motor.npy"
    motor = np.load(motor_path,allow_pickle=False) if motor_path.exists() else None
    if motor is not None and (motor.ndim!=2 or motor.shape[1]!=12 or not len(motor)
            or not np.isfinite(motor).all() or (plan_art is not None and len(plan_art)!=len(motor))):
        raise ValueError(f"{iid} invalid cached P2 track")
    plan_path = trace_dir/f"{iid}_source.npz"
    source = None
    if plan_path.exists():
        with np.load(plan_path,allow_pickle=False) as data:
            source = dict(end=float(data["end"]),features=data["features"])
        if motor is not None and len(source["features"])!=len(motor):
            raise ValueError(f"{iid} mismatched source and motor clocks")
    return meta,ag,ctrl,wav,plan_art,aux,motor,source


def _smooth(a,b,x):
    u = np.clip((x-a)/(b-a),0,1)
    return u*u*(3-2*u)


def _legacy_sites(ph,oral,k,ph_len,or_len,teeth):
    """human_airway.rs:1814-1900. A tube's last cell maps to its last
    internal branch. The pharynx-mouth connector is never a NoiseSpec site.
    """
    n,m = ph.shape[1],oral.shape[1]
    a = np.concatenate((ph,oral),1).astype(np.float64)
    rows = np.arange(len(a))
    positive = np.where(a>0,a,np.inf)
    i = positive.argmin(1)
    gap = positive[rows,i]
    oral_min = positive[:,n:].min(1)
    in_ph = i<n
    local = np.where(in_ph,i,i-n)
    dx_o = np.asarray(or_len,np.float64)/m
    dx = np.where(in_ph,np.asarray(ph_len,np.float64)/n,dx_o)
    centre = np.where(in_ph,0.,ph_len)+(local+.5)*dx
    teeth_s = ph_len+teeth*dx_o
    y = a[rows,i]
    l = a[rows,np.where(local==0,i,i-1)]
    r = a[rows,np.where(local+1==np.where(in_ph,n,m),i,i+1)]
    l,r = np.where(l>0,l,y),np.where(r>0,r,y)
    c = .5*(l+r)-y
    off = np.divide(l-r,4*c,out=np.zeros_like(y),where=c>1.e-12)
    bc = (teeth_s-centre)/k
    bp = (teeth_s-(centre+np.clip(off,-.5,.5)*dx))/k
    def weight(b):
        return _smooth(1.42,1.58,b)*(1.-_smooth(2.6,4.,b))
    wp = weight(bp)
    behind = np.where((bc>bp)&(wp>=.9)&(weight(bc)<wp),bp,bc)
    def branch(j):
        return np.where(j<n,np.clip(j,0,n-2),np.minimum(j,n+m-2))
    reach = np.maximum(1,np.floor(.9*k/dx+.5)).astype(int)
    src,fwd,bwd = branch(i),branch(i+reach),branch(i-reach)
    jet = np.zeros((len(a),35),np.float32)
    jet[rows,np.where(in_ph,src,18+src-n)] = gap<.9*k*k
    return (jet,np.where(np.isfinite(gap),gap,-1.),behind,fwd,bwd,
            np.where(np.isfinite(oral_min),oral_min,0.))


def _source_weights(oral,k,local=True,*,or_len,teeth,ph=None,ph_len=None):
    """Resolve the constriction and Rust's conditional offset on the native grid."""
    if not local:
        if ph is None:
            # Compatibility for callers supplying just the oral tube.
            ph = np.zeros((len(oral),18))
            ph_len = np.full(len(oral),18.)
        return _legacy_sites(ph,oral,k,ph_len,or_len,teeth)[0]
    n = oral.shape[1]
    out = np.zeros((len(oral),35),np.float32)
    idx = np.where(oral>0,oral,np.inf).argmin(1)
    # V7 tracks nearby oral minima and projects continuously.
    prev = None
    for f,row in enumerate(oral):
        best,cost = None,math.inf
        for i,a in enumerate(row):
            if a>=.9*k*k or (i and row[i-1]<a) or (i+1<n and row[i+1]<a):
                continue
            tracked = prev is not None and abs(i-prev)<=1 and a<.5*k*k
            c = a/(k*k)-float(tracked)-.6*float(i>=n//2 and a<.35*k*k)
            if c<cost:
                cost,best = c,i
        prev = best
        if best is not None:
            idx[f] = best
    a = oral[np.arange(len(oral)),idx]
    rows = np.flatnonzero((a>0)&(a<.90*k*k))
    i = idx[rows]
    a = a[rows].astype(np.float64)
    l = oral[rows,np.maximum(i-1,0)]
    r = oral[rows,np.minimum(i+1,n-1)]
    l,r = np.where(l>0,l,a),np.where(r>0,r,a)
    curvature = .5*(l+r)-a
    off = np.divide(l-r,4*curvature,out=np.zeros_like(a),where=curvature>1.e-12)
    dx_or = np.asarray(or_len,np.float64)[rows]/n
    centre = (i+.5)*dx_or
    s_par = centre+np.clip(off,-.5,.5)*dx_or
    teeth_s = teeth[rows]*dx_or
    b_c,b_p = (teeth_s-centre)/k,(teeth_s-s_par)/k
    def weight(b):
        return _smooth(1.42,1.58,b)*(1.-_smooth(2.6,4.,b))
    w_c,w_p = weight(b_c),weight(b_p)
    s_pos = np.where((b_c>b_p)&(w_p>=.9)&(w_c<w_p),s_par,centre)
    pos = np.clip(s_pos/dx_or-.5,0.,n-2)
    lo = pos.astype(int)
    out[rows,18+lo] = 1-(pos-lo)
    inside = lo<n-2
    out[rows[inside],19+lo[inside]] = (pos-lo)[inside]
    return out


def _ptk_envelope(amin,abd,k,hz):
    """HumanAirway::apply, lines 1557-1576, before the pocket floor.

    amin is in units of k². Neither a voiced seal nor an opening fricative
    arms the PTK transient. A control event never credits acoustic energy.
    """
    armed = env = 0.
    decay,forget = math.exp(-1/(hz*.018)),math.exp(-1/(hz*.08))
    out = np.empty(len(amin),np.float32)
    for i,(area,abduction) in enumerate(zip(amin,abd)):
        if area<.025 and abduction>.08*k*k:
            armed,env = 1.,0.
        elif armed>.2 and area>=.008:
            armed,env = 0.,1.
        else:
            armed *= forget
            env *= decay
        out[i] = env
    return out


def _block_mean(x,start,end,stride):
    """Exact overlap of native held blocks with each [start,end) in samples."""
    prefix = np.cumsum(x,axis=0,dtype=np.float64)*stride
    def integral(t):
        # At a right boundary use the block ending there, including the tail.
        i = np.maximum(t-1,0)//stride
        rem = ((i+1)*stride-t).reshape((-1,)+(1,)*(x.ndim-1))
        return prefix[i]-rem*x[i]
    width = (end-start).reshape((-1,)+(1,)*(x.ndim-1))
    return ((integral(end)-integral(start))/width).astype(np.float32)


def _native_open_g(ph,oral):
    """Each cell gates both adjacent native faces. Padding remains open."""
    gates = np.ones((len(ph),35),dtype=np.float64)
    def gate(a,b):
        face_min = np.minimum(a,b)
        return face_min>=w.CLOSED
    gates[:,:ph.shape[1]-1] = gate(ph[:,:-1],ph[:,1:])
    gates[:,17] = gate(ph[:,-1],oral[:,0])
    gates[:,18:18+oral.shape[1]-1] = gate(oral[:,:-1],oral[:,1:])
    return gates


def _plan_controls(plan_art,t,hz):
    """Interpolate the post-warp 100 Hz plan, then apply the 8 ms causal pole."""
    if plan_art is None:
        return np.broadcast_to([0.,.5,0.,0.],(len(t),4)).T
    if plan_art.ndim!=2 or plan_art.shape[1]!=4 or not len(plan_art) or not np.isfinite(plan_art).all():
        raise ValueError("invalid plan_art, expected finite [n_frames,4]")
    times = t/w.FS
    knots = np.arange(len(plan_art))*.01
    values = np.stack([np.interp(times,knots,col) for col in plan_art.T],1)
    alpha = -math.expm1(-1/(hz*.008))
    for j in range(1,len(values)):
        values[j] = values[j-1]+alpha*(values[j]-values[j-1])
    return values.T


def _source_spans(plan):
    """Recover post-warp times from segment phase and duration (render.rs:1705).
    Each sampled vowel contributes one span, including consecutive vowels.
    A blended closure value is the gesture target, before its activation ramp.
    """
    rows = np.asarray(plan["features"],np.float64)
    if (rows.ndim!=2 or rows.shape[1]!=5 or not len(rows) or not np.isfinite(rows).all()
            or not np.isfinite(plan["end"]) or plan["end"]<=0):
        raise ValueError("invalid plan source controls")
    cl,vowel,manner,phase,dur = rows.T
    times = np.arange(len(rows))*.01
    start = times-phase*dur
    first = (dur>0)&np.r_[True,(np.diff(phase)<=0)|(dur[:-1]==0)|(np.diff(dur)!=0)]
    spans,closures = [],[]
    for i in np.flatnonzero(first):
        a,b = start[i],start[i]+dur[i]
        if vowel[i] and dur[i]>.010:
            spans.append((a,b,0.,0.,0.))
        if cl[i]>0 and np.isclose(manner[i],1.):  # voiced/weak or full glottal stop
            closures.append((a,b,cl[i],4. if cl[i]<.8 else 8.))
        if np.isclose(manner[i],.5) and np.any((abs(times-b)<.015)&np.isclose(cl,.90)):
            closures.append((b-.005,b+.015,.90,8.))
    return spans,closures


def _source_controls(meta,extra,aux,m,t_len,motor_track,source_plan,son):
    """Reconstruct at the 750 Hz Rust clock, before any rate conversion.

    Route A has v7RespCouple=0 and NASAL_PRESSURE_CUT=0. The v2 boundary
    is the command times the female breath-out taper and the P2 multiplier.
    Invert those factors on each native row, never on a window mean. With
    no P2 sidecar the unobserved deltas are zero and pressure is an estimate.
    """
    n = len(extra)
    t = np.arange(n,dtype=np.float64)/750.
    female = m["body"]["k"]<.95
    d = np.zeros((n,6))
    if motor_track is not None:
        motor = np.asarray(motor_track,np.float64)
        if motor.ndim!=2 or motor.shape[1]<6 or not len(motor) or not np.isfinite(motor).all():
            raise ValueError("expected finite 100 Hz P2 motor track with at least six columns")
        pos = np.minimum(t/.01,len(motor)-1)
        i = pos.astype(np.int64)
        u = (pos-i)[:,None]
        d = (1-u)*motor[i,:6]+u*motor[np.minimum(i+1,len(motor)-1),:6]

    # Spoken breath: t0 + .04 minus the .04 ramp, through plan.end.
    # schedule() takes the earliest start and latest end, not the audio tail.
    spans,closures = [],[]
    if source_plan is not None:
        spans,closures = _source_spans(source_plan)
    end = source_plan["end"] if source_plan is not None else t_len/w.FS
    start,end = meta.get("phrase_bounds",(.05,end))
    span = end-start
    tail = _smooth(.72,.90,(t-start)/span) if span>.05 else np.zeros(n)
    taper = 1.
    if female and span>.20 and not m.get("event_plan",False) and (
            source_plan is not None or "phrase_bounds" in meta):
        taper = 1.-.09*_smooth(.84,1.,(t-start)/span)
    # V1 only records p_lung_now before the block. Its next observation
    # is this block's target. The last target is unobservable in that schema.
    if aux is not None:
        lung = aux["p_lung_target"]
    elif motor_track is not None:
        lung = extra[np.minimum(np.arange(n)+1,n-1),3]
    else:
        lung = np.maximum(extra[:,3],0.)
    effort = np.asarray(lung,np.float64)/w.CM_H2O/taper/(1.+np.clip(d[:,1],-.25,.25))

    # GestureScore::blend_all and human_voice.rs:3140 (base_closure=0).
    weight,weighted = np.zeros(n),np.zeros(n)
    for a,b,val,strength in meta.get("closure_gestures",closures):
        phase = np.clip(np.minimum(1.+(t-a)/.012,1.+(b-t)/.015),0.,1.)
        act = strength*(.5-.5*np.cos(np.pi*phase))
        weight += act
        weighted += val*act
    closure = weighted/np.maximum(2.,weight)

    # The daemon exposes vowel timings, but not learned head_src deltas.
    # An explicit [start,end,d_oq,d_asym,d_asp] trace overrides the plan.
    mass,src = np.zeros(n),np.zeros((n,3))
    past,future = np.zeros(n,bool),np.zeros(n,bool)
    for a,b,do,da,dg in meta.get("src_spans",spans):
        if b-a<=.006: continue
        past |= b<=t
        future |= t<=a
        r = np.clip(.32*(b-a),.012,.036)
        u = np.clip(1.-np.maximum(a-t,t-b)/r,0.,1.)
        ramp = .5-.5*np.cos(np.pi*u)
        mass += ramp
        src += ramp[:,None]*np.array([do,da,dg])
    contact = np.minimum(1.,mass)
    contact += (1.-contact)*extra[:,6]*(past&future)
    src /= np.maximum(1.,mass[:,None])
    src[mass<=1.e-6] = 0.

    # H:3425-3434,3463-3490. The three gains have the same onset, voice,
    # tail and sonorant factors. Cancel them on the native clock, then undo
    # the P2 contribution and anatomy scaling. Keep the plan value if both
    # aspiration bands are shut or the reference gain is zero.
    if aux is not None and motor_track is not None and "src_spans" not in meta:
        body = m["body"]
        ref = aux["sheen_gain"].astype(np.float64)
        op,lo = aux["sheen_open_gain"],aux["asp_low_gain"]
        use = (ref>0.) & ((lo>0.) | (op>0.))
        scale = body["sheenScale"]/ref[use]
        dyn = np.where(lo[use]>0.,
                       (lo[use]*scale*(body["sheenBase"]/900.)-body["openAspLow"])/22.,
                       (op[use]*scale-body["openAspiration"])/16.)
        asp = (dyn-.08*np.clip(d[use,5],-.20,.20))/(1. if female else .65)
        src[use,2] = np.clip(asp,0.,.085)

    # Rebuild pre-cache sharpness (H:756,993,3298,3511). The shared V6
    # cache applies sonorant shading, so express the *post*-shade P2
    # correction in those pre-shade units. Observed OQ already includes d[2].
    p = m["glottis"]
    tension = p["tension"]
    base = np.clip(.4*tension+1.375*max(0.,tension-.6)+.8*(p["brightness"]-.25),0.,1.)
    delta = np.clip((abs(effort)-2.2)/10.,0.,1.)-.5
    sharp = np.clip(base+(0. if female else .09)
                    +m.get("effort_sharp",.4)*(delta if female else np.maximum(delta,0.)),0.,1.)
    shade = 1.-.42*.60*p["sonorantShadeScale"]*son
    sharp = np.where(d[:,3]!=0.,np.clip(sharp*shade+np.clip(d[:,3],-.25,.25),.05,1.5)/shade,sharp)
    return dict(effort_pressure=effort,d_asym=d[:,4],d_gap=d[:,5],closure=closure,
                contact=contact,tail=tail,closure_sharp=sharp,
                s_oq=src[:,0],s_asym=src[:,1],s_asp=src[:,2])


def _prepare_controls(meta,ctrl,t_len,hz,m,step0,plan_art=None,*,aux=None,use_aux=False,
                      motor_track=None,source_plan=None,prepare_glottis=True):
    if not use_aux:
        aux = None
    n,mouth = meta["n_ph"],meta["n_or"]
    native = meta["ctrl_hz"]
    stride,hop = w.FS//int(native),w.FS//hz
    if native!=750 or hz not in (750,200,100) or len(ctrl)!=(t_len+stride-1)//stride:
        raise ValueError("expected 750 Hz trace and 750, 200 or 100 Hz target")
    t = np.arange(0,t_len,hop)
    idx = t//stride
    # Continuous observations are knots at t, not at linspace endpoints.
    # Integrate centered native cells before decimation. Normalize boundary
    # windows by the available support, including a partial final frame.
    centre = t+stride//2
    start,end = np.maximum(0,centre-hop//2),np.minimum(t_len,centre+hop//2)
    def timebase(x):
        return x if hop==stride else _block_mean(x,start,end,stride)
    def areas(ph,oral,smooth=True):
        cells = np.ones((len(t),36),dtype=ctrl.dtype)
        for i,raw in ((0,ph),(18,oral)):
            # At 200 Hz the 480-sample overlap is the only area filter.
            # Keep the original additional 1.5 ms blur at 100 Hz only.
            if hz==100 and smooth:
                raw = step0._gauss_smooth_time(raw,native*.0015)
            cells[:,i:i+raw.shape[1]] = timebase(raw)
        return cells
    k = m["body"]["k"]
    topo = w.FEMALE if k<.95 else w.MALE
    if (n,mouth)!=(topo.ph,topo.oral):
        raise ValueError(f"trace grid {(n,mouth)} disagrees with {topo.name} body")
    raw_ph,raw_oral = ctrl[:,:n],ctrl[:,n:n+mouth]
    min_ph = aux["ph_min"] if aux is not None else raw_ph
    min_oral = aux["or_min"] if aux is not None else raw_oral
    passage_ph = np.minimum(raw_ph,min_ph)
    passage_oral = np.minimum(raw_oral,min_oral)
    native_g = _native_open_g(passage_ph,passage_oral)
    if hop==stride:
        gates = native_g
    else:
        first,last = start//stride,(end-1)//stride
        window = np.minimum(first[:,None]+np.arange(1+(last-first).max()),last[:,None])
        gates = native_g[window].min(1)
    extra = ctrl[:,n+mouth:]
    ph_len,or_len,av,plung,psub = timebase(extra[:,:5]).T
    voice = timebase(extra[:,6])
    # Trace is emitted between control() and next() (human_voice.rs:2838-96).
    # f0_now and zip_sharp are observations of the preceding DSP block.
    # The next row observes this block. zip_sharp can be several blocks
    # old. It is a cycle cache observation, never a closure command.
    after = np.minimum(np.arange(len(ctrl))+1,len(ctrl)-1)
    f0 = timebase(extra[after,5])
    sharp = extra[after[idx],10]
    oq,sk,abd = extra[idx,7:10].T
    if np.min(ph_len)<=0 or np.min(or_len)<=0 or np.min(abd)<0:
        raise ValueError("invalid anatomical length or abduction")
    if aux is None:
        lengths = np.stack([ph_len,or_len],1)*np.asarray(m["length_scale"],np.float32)
        lengths = np.maximum(lengths,np.array([n,mouth],np.float32)*w.C*w.H/.97)
        plan_lp,plan_lw,plan_lab,plan_lat = _plan_controls(plan_art,t,hz)
        lat = np.clip(plan_lat,0.,1.)
        labio = np.clip(plan_lab,0.,1.)
        lip_ext = np.maximum(.30,.60+.10*(1.-np.clip(plan_lw,0.,1.))
                             +.95*np.clip(plan_lp,-.2,1.6))*(1.-.5*labio)*k
        teeth = np.clip(mouth*(1.-lip_ext/np.maximum(lengths[:,1],2.)),mouth-4.,mouth-.8)
        plung = np.maximum(plung,0.)
    else:
        # Simulation lengths already include profile and CFL adjustments.
        # teeth_s is anatomical from glottis (human_airway.rs:1780).
        lengths = timebase(np.stack([aux["ph_len_sim"],aux["or_len_sim"]],1))
        teeth = (timebase(aux["teeth_s"])-ph_len)/(or_len/mouth)
        labio,lat = np.clip(timebase(aux["labiodental"]),0.,1.),np.clip(timebase(aux["lateral"]),0.,1.)
        plung = timebase(aux["p_lung_target"])
    raw_min_all = min_oral.min(1)
    raw_min = raw_min_all/(k*k)
    amin = raw_min[idx]
    ptk = _ptk_envelope(raw_min,extra[:,9],k,native)
    legacy = m["body"]["mix"]==0
    if legacy:
        jet,gap,behind,fwd,bwd,oral_gap = _legacy_sites(
            min_ph[idx],min_oral[idx],k,ph_len if aux is not None else lengths[:,0],
            or_len if aux is not None else lengths[:,1],teeth)
    else:
        jet = _source_weights(min_oral[idx],k,or_len=or_len if aux is not None else lengths[:,1],teeth=teeth)
        gap = np.where(min_oral>w.CLOSED,min_oral,np.inf).min(1)
    son = _smooth(.35,.70,voice)*np.maximum(_smooth(.04,.18,av/(k*k)),
              _smooth(.04,.09,amin)*(1-_smooth(1.40,2.10,amin)))
    onset = _smooth(.045,.09,t/w.FS)
    if hop!=stride:
        ptk = ptk[window].max(1)
        if not legacy:
            gap = np.where(raw_min_all<w.CLOSED,np.inf,gap)[window].min(1)
            jet[~np.isfinite(gap)] = 0.
    gap = np.where(np.isfinite(gap),gap,-1.)
    art = [teeth,lat,labio,voice,abd,son,onset,ptk,gap]
    if legacy:
        art.extend((behind,fwd,bwd,oral_gap))
    art = np.stack(art,1)
    cells = areas(raw_ph,raw_oral)
    out = dict(A=cells,open_g=gates,jet=jet,
        Av=np.maximum(av,0.)*m["nasal_coupling"],Psub=plung,dp=psub,
        f0=f0,voicing=voice,oq=oq,skew=sk,abduction=abd,sharp=sharp,
        ph_len=lengths[:,0],or_len=lengths[:,1],art=art.astype(np.float32),
        son=son,vowel=_smooth(.18,.52,amin)*_smooth(.55,.90,voice))
    if prepare_glottis:
        native_voice = extra[:,6]
        native_son = _smooth(.35,.70,native_voice)*np.maximum(
            _smooth(.04,.18,extra[:,2]/(k*k)),
            _smooth(.04,.09,raw_min)*(1.-_smooth(1.40,2.10,raw_min)))
        source = _source_controls(meta,extra,aux,m,t_len,motor_track,source_plan,native_son)
        # Tissue targets are commands. Preserve the observation at the
        # knot like OQ and skew. Pressure uses the same overlap as Psub.
        for key,x in source.items():
            out[key] = timebase(x) if key=="effort_pressure" else x[idx]
        if hop!=stride and motor_track is not None:
            # Sample d[4:6] at actual 5/10 ms knots, not the earlier
            # multiple of 128 samples. Apply the Rust clamps in V6 itself.
            knots = np.arange(len(motor_track))*.01
            for col,key in ((4,"d_asym"),(5,"d_gap")):
                out[key] = np.interp(t/w.FS,knots,np.asarray(motor_track)[:,col])
    if aux is not None:
        if "sublingual_area" in aux:
            out["sublingual_area"] = timebase(aux["sublingual_area"])
        out.update(A_vol=areas(aux["ph_vol"],aux["or_vol"]),
                   A_min=np.minimum(areas(aux["ph_min"],aux["or_min"],smooth=False),out["A"]),
                   sheen_ctrl=timebase(np.stack([aux[k] for k in w._SHEEN],1)))
    if hop!=stride:
        # A binary face mask alone cannot retain a brief closure in the
        # acoustic geometry. Preserve the sealing cell in each overlap.
        minima = out.get("A_min",out["A"].copy())
        for j,x in ((0,passage_ph),(18,passage_oral)):
            lo = x[window].min(1)
            dst = minima[:,j:j+x.shape[1]]
            np.copyto(dst,lo,where=lo<w.CLOSED)
        out["A_min"] = minima
    return out


def _make_noise_v4(uid,t_len,device):
    """Five reproducible bipolar draws per sample, shared across rungs."""
    import torch
    key = np.random.SeedSequence([42,*uid.encode()]).generate_state(1,np.uint64)
    gen = torch.Generator(device=device).manual_seed(int(key[0]))
    return torch.rand((1,t_len,5),generator=gen,device=device,dtype=torch.float32)*2-1


def _render(traces, items, profile, prop, hz, use_rust_ag, step0, streams, *,
            use_aux=False,closed_loop=True):
    import torch
    hop = w.FS//hz
    tract = w.DiffMultiOrganTractV4(frame_hz=hz)
    pending = {}
    with torch.inference_mode():
        for it, stream in zip(items,streams):
            iid = it["id"]
            meta,ag,ctrl,_,plan_art,aux,*sidecars = traces[iid]
            motor,source = (sidecars+[None,None])[:2]
            m = profile[it["body"]]
            c = _prepare_controls(meta,ctrl,len(ag),hz,m,step0,plan_art,aux=aux,use_aux=use_aux,
                                  motor_track=motor,source_plan=source,prepare_glottis=not use_rust_ag)
            body = np.asarray([m["body"][k] for k in w.BODY_NAMES],np.float32)
            with torch.cuda.stream(stream):
                def gpu(x):
                    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[None].to(
                        "cuda",non_blocking=True)
                # Transfer the packed fields once. In feedback mode Rust
                # supplies the controls and duration, never Ag or acoustic dp.
                tract_keys = ("A","open_g","Av","Psub","jet","ph_len","or_len","art",
                              "A_vol","A_min","sheen_ctrl","sublingual_area")
                inputs = {k:gpu(c[k]) for k in tract_keys if k in c}
                loop = closed_loop and not use_rust_ag
                glot = {}
                a = None
                if use_rust_ag:
                    a = gpu(ag)
                else:
                    source_keys = ("effort_pressure","d_asym","d_gap","closure","contact","tail",
                                   "s_oq","s_asym","s_asp")
                    frame = {key:c[key] for key in source_keys}
                    frame.update(f0_hz=c["f0"],oq=c["oq"],skew=c["skew"],abduction=c["abduction"],
                                 sonorant=c["son"],vowel_gate=c["vowel"])
                    if loop:
                        # Full voicing command. The simulated pressure and
                        # prior tissue states set the realized voicing.
                        frame["sharp"] = c["closure_sharp"]
                        frame["tail_creak"] = m.get("tail_creak",.06)
                        gc,gp = w._glot_inputs(c["A"][None],None,frame,m["glottis"])
                        glot = dict(glot_ctrl=gpu(gc[0]),glot_params=gpu(gp[0]),return_ag=True)
                    else:
                        a = w.diff_glottis_v6(**{k:gpu(v) for k,v in frame.items()},
                            voicing=gpu(c["voicing"]),sharp=gpu(c["sharp"]),Psub=inputs["Psub"],
                            t_len=len(ag),hop=hop,params=m["glottis"],dp=gpu(c["dp"]),
                            gate_unvoiced=True,traced=True)
                result = tract(**inputs,Ag=a,body=gpu(body),
                               xi=_make_noise_v4(iid,len(ag),inputs["A"].device),**glot)
                if loop:
                    q,a = result
                else:
                    q = result
                pcm = w.radiate_and_propagate_48k(q,prop[it["body"]],causal_fir=True,
                    dc_block=True,rust_gain=True,spoken_level=m["spoken_level"],use_limiter=True)
                pending[iid] = (pcm[0],a[0],torch.isfinite(q).all())
    raw, ags = {}, []
    for it, stream in zip(items, streams):
        iid = it["id"]
        stream.synchronize()
        pcm,a,finite = pending[iid]
        raw[iid] = pcm.cpu().numpy()
        ags.append(a.cpu().numpy())
        if not bool(finite) or not np.isfinite(raw[iid]).all() or not np.isfinite(ags[-1]).all():
            raise FloatingPointError(f"{iid} nonfinite acoustic output at {hz} Hz")
    return raw,ags


def _write(root, name, pcms, ags, step0, target=None):
    import soundfile as sf
    dest = root/name
    dest.mkdir()
    med = float(np.median([np.sqrt(np.mean(y.astype(np.float64)**2)) for y in pcms.values()]))
    if not med>0:
        raise ValueError("silent rung "+name)
    gain = 1. if target is None else target/med
    stats = {}
    for iid, y in pcms.items():
        audio = (y*gain).astype(np.float32)
        sf.write(str(dest/(iid+".wav")), audio, 48000, subtype="FLOAT")
        stats[iid] = step0._band_stats(audio)
    return med, (dest, stats, gain, ags)


def _score(name, data, items, scorer, step0):
    dest, stats, gain, ags = data
    result = step0._score_rung(name, items, dest, scorer, ags, stats)
    result["global_gain"] = gain
    categories = {}
    for category in sorted({it["cat"] for it in items}):
        clips = [r for r in result["clips"] if r["cat"]==category]
        errors = sum(r["errors"] for r in clips)
        words = sum(r["ref_words"] for r in clips)
        categories[category] = dict(n=len(clips), errors=errors, ref_words=words, wer=errors/words)
    result["categories"] = categories
    r = result["overall"]
    tfl = "n/a" if r["true_flutter"] is None else f"{r['true_flutter']:.4f}"
    print(f"{name} UV2={r['utmosv2']:.4f} WER={r['wer']:.2%} tfl={tfl} "
          f"pk={r['peak_max']:.4f} ov1={r['n_over_1']} "
          f"<300={r['E_lt300']:.4f} 300-1k={r['E_300_1k']:.4f} "
          f"1-4k={r['E_1_4k']:.4f} 4-12k={r['E_4_12k']:.4f}",flush=True)
    print("  WER "+" ".join(f"{cat}={s['wer']:.2%}" for cat,s in categories.items()),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=EXP/"configs/route_a_v6_p3.json")
    parser.add_argument("--panel",type=Path,default=EXP/"panel.json")
    parser.add_argument("--bin",type=Path,default=ROOT/"target/release/chimera_v8_trace")
    parser.add_argument("--motor",type=Path,default=ROOT/"runs/p2_motor_v3/best_p2_motor_v3.pt")
    parser.add_argument("--work-dir",type=Path,default=ROOT/"runs/step0_parity_v4")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/step0_parity_gate_v4.json")
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--absolute-gain",action="store_true",
        help="keep the Rust spoken output level without rung median normalization")
    parser.add_argument("--trace-estimates",action="store_true",
        help="use documented estimates for missing trace fields")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    items = json.loads(args.panel.read_text())["dev16"]
    mapping = _mapping(cfg,items)
    report = dict(target="RouteA_v6_p4_P2v3",bin=str(args.bin),motor=str(args.motor),
                  disable_cavity=True,absolute_gain=args.absolute_gain,config=str(args.config),panel=str(args.panel),
                  n_clips=len(items),mapping=mapping,rungs={},
                  metadata=sorted(k for k in cfg if not k.startswith(("profile_","v2_"))),
                  trace_estimates=[
                      "Spoken NoiseSpec and PTK release when V7 switches are absent or zero",
                      "Native 128-step ramps start with first traced geometry and zero lung pressure",
                      "At 100/200 Hz, cubic areas and lengths with linear seal-preserving minima",
                      "Only 100 Hz continuous areas use a 1.5 ms Gaussian before overlap averaging",
                      "Face openness uses native overlap minima without blur, preserving exact seals at knots",
                      "750 Hz holds native glottis blocks. 100/200 Hz interpolate continuous glottis controls",
                      "Single-area rungs use profiled A for volume and minima, body gains and estimated controls",
                      "Global positive gap and native NoiseSpec branches, PTK peak at 100/200 Hz",
                      "100 Hz post-warp plan_art for lip protrusion, width, labiodental and lateral",
                      "Plan controls use linear interpolation and an 8 ms causal pole",
                      "Teeth estimated from lip protrusion, width, labiodental and profiled oral length",
                      "Zipper uses pre-step p_sub-p_supra at 96 kHz and the native voicing pole",
                      "Trace v2 effort undoes P2 multiplier and female taper before downsampling",
                      "Missing legacy motor tracks use zero deltas and unclipped pressure estimates",
                      "Closure ramps and vowel contact use sampled post-warp plan segment clocks",
                      "Recover positive source aspiration from observable v2 gains before P2 gap clamping",
                      "Unexported source OQ and asymmetry deltas and unsampled gestures remain unavailable",
                      "Deterministic tail creak includes alternate cycles. No jitter, shimmer or source drift",
                      "Legacy NoiseSpec pressure with fixed Torch draws. Only V7 uses the energy limiter"
                  ])
    if args.dry_run:
        print(json.dumps(dict(report, ladder=[RUST]+[a[0] for a in RUNGS]),indent=2))
        return
    if not args.trace_estimates:
        parser.error("trace_physics lacks full V6 controls. Review --dry-run and specify --trace-estimates to render")
    import torch
    import step0_parity_gate as step0
    from eval_harness import Scorer
    if not torch.cuda.is_available():
        parser.error("rendering requires CUDA")
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if any((args.work_dir/name).exists() for name in ("traces",RUST,*(x[0] for x in RUNGS))):
        parser.error("select a fresh --work-dir to avoid mixing dev16 runs")
    if args.out.exists():
        parser.error("choose a fresh --out")
    trace_dir = args.work_dir/"traces"
    trace_dir.mkdir()
    print("Tracing dev16 with RouteA_v6_p4_P2v3 --no-cavity",flush=True)
    report["alphas"] = _trace(args,items,cfg,trace_dir)
    traces = {it["id"]:_read(trace_dir,it,step0) for it in items}
    target, source = _write(args.work_dir,RUST,{k:x[3] for k,x in traces.items()},
                            [x[1] for x in traces.values()],step0)
    report["target_rms"] = target
    sources = {RUST:source}
    # Keep unequal clip lengths and their original terminal spline knots.
    # Independent streams let multiple one-CTA tracts run concurrently.
    prop = {sex:torch.tensor([m["propagation"][k] for k in w.PROP_NAMES],
                            device="cuda",dtype=torch.float64) for sex,m in mapping.items()}
    streams = [torch.cuda.Stream() for _ in items]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    with_aux = [iid for iid,trace in traces.items() if trace[5] is not None]
    report["trace_versions"] = {iid:trace[0].get("schema_version",1) for iid,trace in traces.items()}
    with_sub = [iid for iid in with_aux if "sublingual_area" in traces[iid][5]]
    report["motor_clips"] = [iid for iid,trace in traces.items() if trace[6] is not None]
    report["source_plan_clips"] = [iid for iid,trace in traces.items() if trace[7] is not None]
    contracts = {}
    for name,hz,rust,wants_aux in RUNGS:
        if name=="rung1b_v4_singleA" and not with_aux:
            continue
        use_aux = wants_aux and bool(with_aux)
        contracts[name] = dict(hz=hz,Ag="Rust" if rust else "zipper",use_aux=use_aux,closed_loop=not rust,
            aux_clips=with_aux if use_aux else [],sublingual_clips=with_sub if use_aux else [],
            auxiliary_inputs=["p_lung_target","A_vol","A_min","teeth_s","labiodental",
                              "lateral","sheen_ctrl","ph_len_sim","or_len_sim",
                              *(["sublingual_area"] if with_sub else [])] if use_aux else [],
            area_floor=0.,volume_area_floor=.02,area_sigma_ms=1.5 if hz==100 else 0.)
        print(f"Rendering {name}",flush=True)
        raw, ags = _render(traces,items,mapping,prop,hz,rust,step0,streams,use_aux=use_aux)
        _,sources[name] = _write(args.work_dir,name,raw,ags,step0,None if args.absolute_gain else target)
    scorer = Scorer(need_whisper=True,device="cuda",whisper_device="cuda",num_workers=0)
    for name,data in sources.items():
        report["rungs"][name] = _score(name,data,items,scorer,step0)
        if name in contracts:
            report["rungs"][name]["inputs"] = contracts[name]
    report["elapsed_s"] = time.monotonic()-start
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as dest:
        json.dump(report,dest,allow_nan=False,indent=2)
        dest.write("\n")


if __name__=="__main__":
    main()

