"""A5 fixed NoiseSpec on the host. Flow, probe, filter and envelope feedback on device."""
import math
import numpy as np

from .a6_codegen import X,stage,f,HERE
from .a6_layout import SPEC,pack
from .excitation import _smooth as sm


def fixed_noise(src):
    """Split Sources._refresh at the first old-state read. Keep fractional tooth sites."""
    tr,b,k=src.tr,src.b,src.k
    n,m=tr.grid
    k2=k*k
    def row(i):
        result=dict.fromkeys(SPEC,0.)
        result.update(zip(('sheen','opened','low'),src.gains[i]))
        a=tr.minimum[i]
        positive=np.where(a>0,a,np.inf)
        idx=positive.argmin()
        gap=positive[idx]
        norm=gap/k2
        if norm>=.9:
            return result
        x=tr.extra[i]
        voice,abd=x[6],x[9]/k2
        lat,lab=(np.clip(tr.aux[key][i],0,1) for key in ('lateral','labiodental'))
        dx,dy=x[0]/n,x[1]/m
        teeth=(tr.aux['teeth_s'][i]-x[0])/dy
        dist=dx if idx<n else dy
        start,end=(0,n) if idx<n else (n,n+m)
        center=(0. if idx<n else x[0])+(idx-start+.5)*dist
        behind=(tr.aux['teeth_s'][i]-center)/k
        l,h=a[max(idx-1,start)] or gap,a[min(end-1,idx+1)] or gap
        curve=.5*(l+h)-gap
        d=np.clip((l-h)/(4*curve),-.5,.5)*dist/k if curve>1.e-12 else 0.
        def wt(u):
            return sm(1.42,1.58,u)*(1-sm(2.6,4.,u))
        if d>0 and wt(behind-d)>=.9 and wt(behind)<wt(behind-d):
            behind-=d
        oral=positive[n:].min()/k2
        vf=sm(.28,.58,voice)*(1-sm(.12,.22,abd))*sm(.02,.07,oral)*(1-sm(.85,1.5,oral))
        active=min(1.25,max(.1,(1-.5*vf)*(1+(b['voicedNoiseScale']-1)*vf)))
        weight=wt(behind)*(1-sm(.2,.5,norm))*(1-sm(.15,.6,lat))
        alveolar=src.contact if 1.45<behind<2.1 and norm<.25 and lab<.30 and lat<.2 else 0.
        bright=alveolar if weight>.45 else 0.
        burst=src.envelope[i] if abd>.06 and src.envelope[i]>.01 else 0.
        def branch(j):
            return min(n-2,max(0,j)) if j<n else min(n+m-2,j)
        reach=max(1,int(.9*k/dist+.5))
        site,fwd,back=map(branch,(idx,idx+reach,idx-reach))
        wl=sm(.15,.55,lab)
        flat=(1-sm(1.38,1.55,behind))*sm(.02,.06,norm)*(
            wl*(1-sm(.16,.20,norm))+(1-wl)*sm(-.10,.1,behind))
        comp=1.
        if fwd==site and (lab>.5 or abd>.08):
            comp=max(1.,min(.75/max(norm,.04),3.2 if lab>.5 else 2.8))
        sg=(1.364e-6*2.44474*b['constrictionNoiseScale']/k**3*(1-sm(.35,.9,norm))*
            (1-sm(.65,.95,lat))*comp*(1+2*burst)*(1-.80*alveolar))
        tg=3.e-6*1.59133*b['teethNoiseScale']/k**3*weight*(1+(1.65*b['alvBoostScale']-1)*bright)*(1+burst)
        inc=n+max(0,int(teeth+.5))
        tf=min(n+m-2,inc+bright)
        def mapped(j):
            return sum(l*w for l,w in src._face(i,j))
        # A bisection leaves integral native sites integral. Fractional teeth
        # can straddle an inserted face, so store both endpoints explicitly.
        result.update(site=mapped(site),back=mapped(back),target=mapped(fwd),
            teeth=mapped(min(n+m-2,inc)),tf=mapped(int(tf)),tf2=mapped(math.ceil(tf)),blend=tf-int(tf),
            switchable=lab<.3 and .25<behind<1.45,enabled=1+int(weight>.001),
            bright=bright,gap=gap,flat=flat,lab=wl,burst=burst,behind=behind,
            active=active,sg=sg,tg=tg,scale=b['teeth_scale'])
        return result
    data=[row(i) for i in range(len(src.gains))]
    return (pack(SPEC,{k:[v[k] for v in data] for k in SPEC},(len(data),)),
            np.stack([src.high,src.low,src.air,src.noise[:,0],src.noise[:,4]],-1))


lo,hi,choose,sqrt=f.lower,f.upper,f.select,f.sqrt


def smooth(a,b,x):
    z=f.clip((x-a)/(b-a),0.,1.)
    return z*z*(3.-2.*z)


def env(x,old,attack=.00035,release=.0014):
    rate=choose(x-old,-math.expm1(-1./96000/attack),-math.expm1(-1./96000/release))
    return old+rate*(x-old)


def round_noise(u,a):
    t=lo(4*(.00114/.000186)**2/math.pi*u*u/lo(a,.0002)-1800**2,0.)
    return choose(a-.0002,t/(1.+t/(12000**2-1800**2)))


def expressions():
    refs={}
    def var(key,bar=None):
        # Predicates, sites, switch counts and hard routing remain discrete.
        if key.startswith(('sp->', 'c->', 'z->')):
            bar = {'sp':'d_spec','c':'d_fix','z':'d_white'}[key.split('->')[0]] + '->' + key.split('->')[1]
        x=X('arg')
        refs[x]=(key,bar)
        return x
    def emit(tag,out):
        replacements[tag]=stage(out,refs)
        replacements[tag+'_BACK']=stage(out,refs,True,noise=True)
    replacements={}
    u=var('s->u[0]','b->u[0]')
    drop=var('drop','bdrop')
    ga=var('lag','blag')
    e,v,h,d=[var(f's->asp[{j}]',f'b->asp[{j}]') for j in range(4)]
    sheen,opened,low=[var('sp->'+x) for x in ('sheen','opened','low')]
    vortex,diss=var('c->vortex'),var('c->diss')
    root=sqrt(lo(drop*u,0.))
    e=choose(abs(opened)+abs(low),env(hi(root,2240.),e,.0003,.004))
    jet=smooth(140.,820.,abs(u)/sqrt(lo(ga,.006)))
    gate=.06+1.25*jet**2
    v=choose(abs(sheen)+abs(opened),env(.04+1.30*smooth(250.,1600.,root)**2,v),v)
    gated=gate+vortex*(v-gate)
    legacy=smooth(.008,.055,ga)*smooth(15.,140.,abs(u))
    o=legacy+diss*(smooth(.12,.95,e/1400.)-legacy)
    excess=lo(o-1.,0.)
    o=f.clip(o,0.,1.)+.4*excess/(.4+excess)
    asp=(sheen*gated+opened*o)*var('z->high')+low*o*var('z->low')
    amp=6.4e-6*1.4*round_noise(u,ga)
    demand=amp*smooth(30.,260.,root)
    h=env(demand,h)
    d=choose(demand-1.e-9,choose(-u,-1.,1.),d)
    air=(amp+vortex*(h-amp))*var('z->air')
    emit('ASPIRE',[(x,f'out[{j}]',f'seed[{j}]' if j!=3 else None)
                    for j,x in enumerate((e,v,h,d,asp+choose(d,air),choose(-d,air)))])
    speed=abs(var('velocity','bv'))
    area=lo(var('gap','bg'),1.e-6)
    k=var('c->k')
    a,wl,flat,burst,behind,bright,scale=[var('sp->'+x) for x in
        ('gap','lab','flat','burst','behind','bright','scale')]
    dh=lo(hi(2.*a/(2.4*k),2.*sqrt(a/math.pi)),1.e-4)
    top=hi(lo(.30*speed/a/dh,2600.),choose(wl-.5,5200.,4500.))
    lp=2600.+(top-2600.)*flat
    hp=350.+50.*flat
    sg=var('sp->sg')*sqrt(2600./lp)
    hp=choose(4200.-lp,hp+(550.-hp)*burst,hp)
    lp=choose(4200.-lp,lp+hi(1600.*burst,4200.-lp),lp)
    diam=2.*sqrt(area/math.pi)
    top=hi(speed/area*diam/lo(diam,.17*k*behind)**2*(1.+.35*bright),10800.+600.*bright)
    cut=1200.+2200.*bright
    tg=var('sp->tg')*sqrt(5000./lo(top,cut))*sqrt(10500./lo(top,4500.))
    which=var('which')
    high=choose(which,cut*scale,hp)
    low=choose(which,top*scale,lp)
    low=choose(high-3000.,low,hi(1.48*low,.44*96000))
    pole=lambda freq:X('exp',(-2.*math.pi/96000.)*freq)
    emit('REFRESH',[(x,f'cf[{j}]',f'bc[{j}]' if j<3 else None) for j,x in
                    enumerate((choose(which,tg,sg),pole(high),pole(low),lp,high))])
    velocity=var('velocity','bv')
    gap=var('gap','bg')
    root=sqrt(lo(velocity*var('drop','bdrop'),0.))
    amp=var('sp->active')*round_noise(velocity,gap)*var('cf[0]','bc[0]')
    target=amp*smooth(30.,260.,root)
    h=env(target,var('prev[5]','bar[5]'))
    sign=choose(target-1.e-9,choose(-velocity,-1.,1.),var('prev[6]'))
    level=choose(-sign,-1.,1.)*var('band','bband')*(amp+vortex*(h-amp))
    emit('JET',[(h,'next[5]','bh'),(sign,'next[6]',None),(level,'level','blevel')])
    return replacements


def noise_code():
    code=(HERE/'a6_noise.cuh').read_text()
    for key,value in expressions().items():
        code=code.replace('/*'+key+'*/',value)
    return code
