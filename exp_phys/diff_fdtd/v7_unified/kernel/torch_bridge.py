"""Autograd packing for the unified solver. All trainable quantities stay on device."""
from functools import lru_cache
import math

import torch
from torch.nn.functional import pad

from . import a6_layout as L, anatomy, resampling
from . import waveguide_unified_36cell_cuda as wave

s = wave.s
# Pinned Plan B ABI, independent of the CUDA worker's Python setup.
BODY_NAMES = tuple("""L_cm phi k pharynx_R oral_R wall_mass_scale trachea_area_scale
trachea_rad glottal_len glottal_slit lip_baffle wall_rad_hp_hz fossa_len
fossa_area fossa_asym teeth_scale vallecula ventricle sublingual buccal maxillary
sphenoid mucosa_hz mucosa_Q mucosa_R oral_mucosa thermal_g thermal_hz thermal_lo_g
thermal_lo_hz visc_hi_scale visc_hi_hz teethNoiseScale constrictionNoiseScale
alvBoostScale jetVortex mix stopMix voicedNoiseScale openAspiration openAspLow
aspirationHz sheenScale sheenBandScale sonorantShadeScale v6AspDiss sheenBase
mod0_b2_scale mod0_b3_scale""".split())


@lru_cache(None)
def _constants(grid, device, dtype):
    """Cache immutable mesh columns and unit shunt basis, once per device."""
    mesh = None if grid == s.GRID else resampling.port_mesh(grid, True)
    params = anatomy.resolve(float(mesh is not None))
    params['body'].update(mod0_b2_scale=1., mod0_b3_scale=1.)
    d = params['dimensions']
    with torch.inference_mode(False):
        t = torch.tensor(wave.fixed(params, mesh), dtype=dtype, device=device)
        k = params['body']['k']
        return (t, torch.tensor([d['nasal_len']/k, d['trachea_len']/k], device=device, dtype=dtype),
                torch.tensor(wave.T.ports, device=device), torch.arange(88, device=device),
                torch.tensor(wave.initial(), dtype=dtype, device=device))


def build_fixed_torch(body, mesh=None, dimensions=None, *, female=None):
    """Pack [...,49] or a dict in Plan B units. mesh is a bisected port_mesh.

    For mixed M/F batches pass the boolean [B] selector as female. Optional
    dimensions supplies physical nasal/tracheal lengths for custom anatomies.
    Duct and slit always track the unscaled BODY lengths times k.
    """
    if isinstance(body, dict):
        like = next((x for x in body.values() if torch.is_tensor(x)), torch.empty((), dtype=torch.double))
        body = torch.stack(torch.broadcast_tensors(*[
            torch.as_tensor(body[n], device=like.device, dtype=like.dtype) for n in BODY_NAMES]), -1)
    if body.shape[-1] != len(BODY_NAMES):
        raise ValueError('wrong BODY width')
    if mesh is not None and not mesh.bisect:
        raise ValueError('the unified solver uses port-preserving bisection')
    b = dict(zip(BODY_NAMES, body.unbind(-1)))
    k = b['k']
    table, lens, ports, idx, _ = _constants(mesh.grid if mesh else s.GRID, k.device, k.dtype)
    if female is not None:
        other, other_lens, *_ = _constants((15, 16), k.device, k.dtype)
        table = torch.where(female[..., None], other, table)
        lens = torch.where(female[..., None], other_lens, lens)
    base = {n: L.field(table, L.FIX, n) for n in L.FIX}
    def fill(x, n):
        return x[..., None].expand(*k.shape, n)
    def stack(*xs):
        return torch.stack(torch.broadcast_tensors(*xs), -1)
    def cat(*xs):
        return torch.cat(xs, -1)
    def ports_at(x, default=0.):
        return k.new_full((*k.shape, 88), default).index_copy(-1, ports, x)
    def rc(name):
        t = (2*math.pi*s.H)*b[name+'_hz']
        return t/(1+t)
    z, one = torch.zeros_like(k), torch.ones_like(k)
    nasal, trachea = (lens*k[..., None]).unbind(-1)
    if dimensions is not None:
        nasal, trachea = (z+dimensions[n] for n in ('nasal_len', 'trachea_len'))
    duct, slit = k*b['glottal_len'], k*b['glottal_slit']
    length, ratio = b['fossa_len']*k/3, b['fossa_asym']
    # The six blind side tubes have fixed volumes at unit scale.
    sides = k[..., None]*stack(*[one*x**(1/3) for x in (.5, .28, .85, 1.35, 14., 7.)])
    dx = cat(base['dx'][..., :36].expand(*k.shape, 36), fill(nasal/22, 22), fill(trachea/18, 18),
             fill(length*ratio, 3), fill(length/ratio, 3), sides)
    u = (idx[:22].to(k.dtype)+.5)/22
    nose = torch.where(u<.18, 2.6, torch.where(u<.75, 2-.6*(u-.18), torch.where(u<.9, one[..., None]*1.4, 1.)))
    area = cat(fill(z, 36), nose*k[..., None].square(), fill(2.5*k*k*b['trachea_area_scale'], 18),
               fill(.5*b['fossa_area']*k*k, 6), sides.square())
    neck = ports_at(stack(one, duct, k, .35*k, .45*k, .30*k, .50*k, .60*k, .50*k, .45*k))
    side = stack(*(b[n] for n in ('vallecula','ventricle','sublingual','buccal','maxillary','sphenoid')))
    ap = ports_at(cat(stack(2.5*one,z,z,.5*b['fossa_area']),side)*k[..., None].square())
    attached = ports_at(cat(fill(one,4), (side!=0).to(k.dtype)), 1.)
    mass = b['wall_mass_scale']
    m = cat(fill(3.2*mass,18),fill(2.1*mass,18),fill(one,22),fill(.6*one,18),fill(2.1*one,10),fill(one,2))
    res = cat(fill(b['pharynx_R'],18),fill(b['oral_R'],18),fill(3000*one,22),fill(1000*one,18),
              fill(800*one,10),stack(z,3000*one))
    mu = cat(fill(one,18),fill(b['oral_mucosa'],18),fill(z,52))
    skin = cat(fill(.26*one,36),fill(z,22),fill(b['trachea_rad'],18),fill(z,12))
    omega = 2*math.pi*b['mucosa_hz']
    r = b['mucosa_R']
    mm = b['mucosa_Q']*r/omega
    ah, al, va = map(rc, ('thermal','thermal_lo','visc_hi'))
    hot = (idx < 57) & (idx != 35)
    rex = .5*s.RHO*s.C/(2.5*k*k)-.8*.980665/k**3
    bands = base['bands']*cat(fill(b['mod0_b2_scale'],36),fill(b['mod0_b3_scale'],36))
    values = dict(dx=dx, area=area, attached=attached, neck=neck, aperture=ap,
                  mi=m/s.H-.5*res, wi=1/(m/s.H+.5*res), mu=mu, skin=skin, bands=bands,
                  th=hot*(b['thermal_g']*(1-ah))[..., None], tl=hot*(b['thermal_lo_g']*(1-al))[..., None])
    scalars = dict(k=k, duct=duct, slit=slit, baffle=b['lip_baffle'], ui=mm/s.H-.5*r,
                   uw=1/(mm/s.H+.5*r), uk=b['mucosa_Q']*r*omega, ah=ah, al=al, va=va,
                   vis=(1-va)*b['visc_hi_scale'], rex=rex, la=-torch.expm1(-rex*k*s.H/.0052),
                   hp=-torch.expm1(-2*math.pi*b['wall_rad_hp_hz']*s.H),
                   vortex=b['jetVortex'], diss=b['v6AspDiss'])
    values.update({n:x[..., None] for n,x in scalars.items()})
    return cat(*(values[n] if n in values else base[n].expand(*k.shape,width) for n,width in L.FIX.items()))


def build_spec_torch(base_spec_const, gains, sg_scale=1., tg_scale=1., **continuous):
    """Use the measured per-128-tick routing. Gains replace the first three
    columns, sg_scale/tg_scale multiply the precomputed slit/teeth strengths.
    Continuous overrides are absolute (e.g. active, burst, scale or gap).
    """
    if gains.shape != (*base_spec_const.shape[:-1],3) or base_spec_const.shape[-1]!=len(L.SPEC):
        raise ValueError('expected [...,noise_frames,3] gains on the SPEC clock')
    fields = dict(zip(L.SPEC,base_spec_const.unbind(-1)))
    if continuous.keys() - set('bright gap flat lab burst behind active scale blend'.split()):
        raise ValueError('discrete routing cannot be overridden')
    fields.update(zip(('sheen','opened','low'), gains.unbind(-1)))
    fields['sg'] = fields['sg']*sg_scale
    fields['tg'] = fields['tg']*tg_scale
    for name,value in continuous.items():
        fields[name] = torch.as_tensor(value, device=gains.device, dtype=gains.dtype)
    return torch.stack(torch.broadcast_tensors(*fields.values()), -1)


def _alveolar_contact(female, behind, norm, lab, lat):
    return (behind>1.45)&(behind<2.1)&(norm<.25)&(lab<.30)&(lat<.2)&female


def trace_spec_torch(c, face_map, ticks):
    """Lift the v5 legacy source descriptors to the independent 750 Hz clock.

    art[8:13] is measured gap, corrected tooth distance, forward/back
    reach and oral minimum. Only relocated jets need a new physical site.
    """
    def smoothstep(x):
        x = x.clamp(0.,1.)
        return x.square()*(3.-2.*x)
    b = dict(zip(BODY_NAMES,c["body"][...,None].unbind(1)))
    k = b["k"]
    ph,oral = torch.where(c["is_female"][:,None],15,18),torch.where(c["is_female"][:,None],16,18)
    teeth,lat,lab,voice,abd,_,_,ptk,gap,behind,fwd,back,om = c["art"].unbind(-1)
    def mapped(j):
        idx = j.round().long().clamp(0,34)
        return face_map.gather(1,idx).to(gap.dtype)
    def sm(lo,hi,x):
        return smoothstep((x-lo)/(hi-lo))
    site = c["jet_pos"]+1
    move = c["relocate"]
    gap = torch.where(move,c["jet_gap"],gap)
    enabled = (gap>0) & (gap<.9*k.square()) & (c["jet_level"]>0)
    norm = gap/k.square()
    # Recompute reach in 36-cell coordinates only for newly created sites.
    dx = torch.where(site<=18,c["ph_len"],c["or_len"])/18
    center = torch.where(site<=18,0.,c["ph_len"])+(site-.5-18*(site>18))*dx
    behind = torch.where(move,(c["ph_len"]+teeth*c["or_len"]/oral-center)/k,behind)
    behind = behind-2.5*c["jet_shift"]*dx/k
    reach = (.9*k/dx+.5).floor().clamp_min(1)
    target = torch.where(move,(site+reach).clamp_max(35),mapped(fwd))
    back = torch.where(move,(site-reach).clamp_min(1),mapped(back))
    abd,om = abd/k.square(),om/k.square()
    vf = sm(.28,.58,voice)*(1-sm(.12,.22,abd))*sm(.02,.07,om)*(1-sm(.85,1.5,om))
    active = ((1-.5*vf)*(1+(b["voicedNoiseScale"]-1)*vf)).clamp(.1,1.25)
    weight = sm(1.42,1.58,behind)*(1-sm(2.6,4.,behind))*(1-sm(.2,.5,norm))*(1-sm(.15,.6,lat))
    alv = _alveolar_contact(c["is_female"][:,None],behind,norm,lab,lat).to(k.dtype)
    bright = alv*(weight>.45)
    burst = torch.where((abd>.06)&(ptk>.01),ptk,0.)
    wl = sm(.15,.55,lab)
    flat = (1-sm(1.38,1.55,behind))*sm(.02,.06,norm)*(wl*(1-sm(.16,.20,norm))+(1-wl)*sm(-.10,.1,behind))
    comp = (.75/norm.clamp_min(.04)).minimum(torch.where(lab>.5,3.2,2.8)).clamp_min(1.)
    comp = torch.where((target==site)&((lab>.5)|(abd>.08)),comp,1.)
    sg = (1.364e-6*2.44474/k**3*(1-sm(.35,.9,norm))*(1-sm(.65,.95,lat))*comp*(1+2*burst)*(1-.80*alv))
    tg = 3.e-6*1.59133/k**3*weight*(1+(1.65*b["alvBoostScale"]-1)*bright)*(1+burst)
    inc = ph+(teeth+.5).floor().clamp_min(0.)
    tf_c = (inc+bright).minimum(ph+oral-2)
    tf0 = mapped(tf_c.floor())
    tf1 = mapped(tf_c.ceil().minimum(ph+oral-2))
    blend = tf_c-tf_c.floor()
    tooth = mapped(inc.minimum(ph+oral-2))
    switch = (lab<.3)&(behind>.25)&(behind<1.45)
    z = torch.zeros_like(site)
    base = torch.stack((z,z,z,site,back,target,tooth,tf0,tf1,blend,switch,1+(weight>.001),
                        bright,gap,flat,wl,burst,behind,active,sg,tg,b["teeth_scale"].expand_as(z)),-1)
    base = torch.where(enabled[...,None],base,0.)
    spec = build_spec_torch(base,c["sheen_ctrl"],b["constrictionNoiseScale"]*c["jet_level"],
                            b["teethNoiseScale"]*c["jet_level"])
    clock = torch.arange(0,ticks,128,device=k.device)//480
    return spec.index_select(1,clock)


def unified(ctrl, fixed, profile, state=None, spec=None, white=None, external=None, *,
            ticks, hop=480, tile=64):
    """Run the same generated VJP on explicit CPU tensors or the current CUDA stream."""
    if state is None:
        state = _constants(s.GRID, ctrl.device, ctrl.dtype)[-1].expand(len(ctrl),-1)
    inputs = (ctrl, fixed, profile, state, spec, white, external)
    if ctrl.is_cuda:
        return wave.cuda(inputs,ticks=ticks,hop=hop,tile=tile)
    if ctrl.device.type!='cpu' or ctrl.dtype not in (torch.float64,torch.float32):
        raise TypeError('expected CPU or CUDA FP32/FP64')
    if any(x is not None and x.device!=ctrl.device for x in inputs):
        raise ValueError('mixed devices')
    wave._validate(inputs,ticks,hop,tile)
    xs = tuple(x.contiguous() if x is not None else None for x in inputs)
    record = torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in xs)
    return wave._autograd().apply(ticks,hop,tile,record,*xs)


def _pole(x, hz, live):
    """Inclusive segmented IIR scan. A disabled band resets its memory.

    A block never crosses a 128-tick switch. Compose block recurrences in
    logarithmic depth, keeping the inverse powers local to 32 samples.
    """
    n = x.size(-1)
    r = torch.exp((-2*math.pi*s.H)*hz)[..., None, None]
    w = r**torch.arange(1,33,device=x.device,dtype=x.dtype)
    u = pad(x, (0, -n % 32)).unflatten(-1, (-1,32))
    local = (u/w).cumsum(-1)*w*(1-r)*live[..., None]
    end, scale = local[..., -1], live*w[..., -1]
    step = 1
    while step < end.shape[-1]:
        end = end + scale*pad(end[..., :-step], (step,0))
        scale = scale*pad(scale[..., :-step], (step,0))
        step *= 2
    carry = pad(end[..., :-1], (1,0))*live
    return (local + carry[..., None]*w).flatten(-2)[..., :n]


def filter_white_torch(noise, gains, sheen_band, aspiration_hz):
    """Sources._filtered and _poles, in A6 WHITE order. Noise is raw [B,T,5]."""
    n = (noise.size(1)+31)//32
    on = torch.stack((gains[..., :2].sum(-1)>0, gains[..., 2]>0,
                      torch.ones_like(gains[..., 0],dtype=torch.bool)),1).repeat_interleave(4,-1)[..., :n]
    sb = sheen_band
    lo = sb.clamp(.70,1.45)
    hp = torch.stack((1500*sb,320*lo,torch.full_like(sb,300.)),1)
    lp = torch.stack((4500*1.48*sb,1650*lo,1.48*aspiration_hz),1)
    x = noise[...,1:4].transpose(1,2)
    y = x-_pole(x,hp,on)
    for _ in range(2):
        y = _pole(y,lp,on)
    low = y[:,1]
    for _ in range(2):
        y = _pole(y,lp,on)
    return torch.stack((y[:,0], low, y[:,2], noise[...,0], noise[...,4]),-1)

