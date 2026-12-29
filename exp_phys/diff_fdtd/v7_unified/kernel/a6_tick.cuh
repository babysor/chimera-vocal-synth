/* Rust ramps to the current knot. Plan B ramps to the next knot and
   holds the last one. Cycle realizations always belong to the current row. */
typedef struct {
    const Knot *x;
    const Fixed *c;
    const R *profile;
    const Spec *spec;
    const White *noise;
    const R *external;
    int hop;
    int frames;
} Inputs;
FN R knot_pair(Inputs in,int tick,int f,int native,int *l,int *hi) {
    if(native) {
        *l=f?f-1:0;
        *hi=f;
        return (R)(tick%in.hop+1)/in.hop;
    }
    *l=f;
    *hi=f+1<in.frames?f+1:f;
    return (R)(tick%in.hop)/in.hop;
}
enum { GLOT_LINEAR=17 };  // GLOT_FRAME_NAMES.index("period_scale")
FN void fold_frame(R *fr,const Knot *a,const Knot *b,R r) {
    for(int j=0;j<NF;j++)
        fr[j]=j<GLOT_LINEAR?lerp(a->frames[j],b->frames[j],r):a->frames[j];
}
FN R advance_tick(int lane,int tick,Inputs in,Work *w,Stats *stats,int *kind) {
    State *s=&w->s;
    const Fixed *c=in.c;
    int native=(in.hop==128),f=tick/in.hop,l,hi;
    R r=knot_pair(in,tick,f,native,&l,&hi);
    const Knot *a=in.x+l,*b=in.x+hi;
    const Spec *sp=in.spec?in.spec+tick/128:NULL;
    if(in.external) {
        if(!lane) w->ag=in.external[tick];
        SYNC();
    } else {
        R fr[NF];
        // Only lane zero reads frame, but fold_step synchronizes the warp.
        if(!native && !lane) fold_frame(fr,a,b,r);
        fold_step(lane,s->folds,w->f,native?b->frames:fr,in.profile,s->p[SUB]-s->p[0],&w->ag,w->part);
        FOR(i,NS) s->folds[i]=w->f[i];
    }
    if(sp && !lane) noise_forward(tick,c,sp,in.noise+tick,w);
    SYNC();
    if(!lane) s->ag=w->ag;
    geometry(lane,c,a,b,r,w);
    move_volume(lane,tick,c,w);
    int path=stabilize(lane,w,stats);
    *kind=path;
    FOR(i,N) {
        R g=w->g[i], L=g?1./g:1., u=0;
        if(g) {
            R ap=aperture(c,a,b,r,w->ag,i);
            R R0=resistance(w,c,i,ap),hf=isport(i)?0:R0*c->vis;
            R force=fmin(s->L[i],L)*FS*s->u[i]+hf*s->x[i]-bt(s->p,i);
            if(i==TR) force+=lerp((native && !f)?(R)0.:a->P_sub,b->P_sub,r)+c->rex*s->lung;
            if(sp) force+=injection(w,sp,i);
            R K=quadratic(w,c,i,ap,force<0), Z=L*FS+R0+hf;
            u=2.*force/(Z+sqrt(Z*Z+4.*K*fabs(force)));
        }
        s->L[i]=L;
        s->u[i]=u;
        s->x[i]+=c->va*(u-s->x[i]);
        s->w[i]=(c->mi[i]*s->w[i]+s->p[i]-c->kw[i]*s->y[i])*c->wi[i];
        s->y[i]+=H*s->w[i];
        s->mw[i]=(c->ui*s->mw[i]+s->p[i]-c->uk*s->my[i])*c->uw;
        s->my[i]+=H*s->mw[i];
        if(sp && i<PO) s->gap[i]=i?fmin(w->M[i-1],w->M[i]):0;
    }
    SYNC();
    if(!lane) s->lung+=c->la*(s->u[TR]-s->lung);
    FOR(i,N) {
        R surf=surface(w,i),gt=surf*c->th[i],gl=surf*c->tl[i],p=s->p[i];
        R rhs=s->u[i]-children(s->u,i)+w->motion[i]-surf*(s->w[i]+c->mu[i]*s->mw[i])
              +gt*(s->th[i]-p)+gl*(s->tl[i]-p);
        R diag=w->cap[i]*FS+gt+gl;
        if(i==35 || i==57) {
            Rad rad=radiation(c,w,i);
            rhs-=radio_memory(s,rad,i==57)+2.*rad.load*p;
            diag+=rad.load;
        }
        if(i<PO) {
            R sc=shunt(c,w,i),sh=0,y=0;
            for(int h=0;h<2;h++) {
                R band=c->bands[i+h*PO];
                sh+=band*c->gi[h];
                y+=band*(resonator(c,s,i,h)+c->gi[h]*p);
            }
            diag+=sc*sh; rhs-=sc*y;
        }
        w->m.d[i]=diag+(path?w->m.w[i]+children(w->m.w,i):0);
        w->m.rhs[i]=rhs;
    }
    SYNC();
    solve(lane,&w->m,path,0,stats);
    FOR(i,N) w->inc[i]=w->m.rhs[i];
    SYNC();
    FOR(i,N) w->tmp[i]=i<PO?relax(c,w,i):s->p[i]+w->inc[i];
    SYNC();
    R wall=0,peak=0,bad=0;
    FOR(i,N) {
        R pn=w->tmp[i],p=s->p[i];
        int open=w->M[i]>=CLOSED;
        if(i==35 || i==57) {
            int h=i==57;
            Rad rad=radiation(c,w,i);
            if(open) {
                s->j[h]=radio_memory(s,rad,h)+rad.hr*(p+pn);
                s->lr[h]=rad.lr;
            } else s->j[h]*=c->shut;
            if(h) s->nose+=c->npole*(s->j[h]+2.*rad.gr*pn-s->nose);
        }
        if(open) {
            s->th[i]+=c->ah*(pn-s->th[i]);
            s->tl[i]+=c->al*(pn-s->tl[i]);
        }
        if(i<PO) for(int h=0;h<2;h++) {
            int j=i+h*PO;
            if(open && c->bands[j]*shunt(c,w,i)>0) {
                R vn=c->gi[h]*pn+resonator(c,s,i,h);
                s->ry[j]+=.5*H*(vn+s->rv[j]);
                s->rv[j]=vn;
            } else { s->rv[j]*=.96; s->ry[j]*=.96; }
        }
        s->p[i]=pn;
        wall+=.5*c->skin[i]*surface(w,i)*(s->w[i]+(c->mi[i]*s->w[i]+pn-c->kw[i]*s->y[i])*c->wi[i]);
        if(stats) {
            peak=fmax(peak,fabs(pn));
            bad+=!(isfinite(pn) && isfinite(s->u[i]) && (i>=NS || isfinite(s->folds[i])));
        }
    }
    wall=sum32(lane,wall);
    if(stats) { peak=max32(lane,peak); bad=sum32(lane,bad); }
    SYNC();
    R q=0;
    if(!lane) {
        s->wl+=c->hp*(wall-s->wl);
        q=s->j[0]+s->nose+wall-s->wl;
        if(stats) {
            stats->peak=fmax(stats->peak,peak);
            stats->invalid+=bad+!(w->ag>=0 && isfinite(w->ag) && isfinite(q));
        }
    }
    SYNC();
    return q;
}

/* Reverse relaxed readouts first, then the symmetric pressure solve, then
   the pre-solve circuits and momentum. The old state is a tile-local replay. */
FN void reverse_tick(int lane,int tick,Inputs in,Work *w,Reverse *v,const State *old,int path,
                     R bq,R bag,Knot *grad,R *profile_grad,R *external_grad,
                     Fixed *d_fix,Spec *d_spec,White *d_white) {
    State *s=&w->s,*b=&v->b;
    const Fixed *c=in.c;
    int native=(in.hop==128),f=tick/in.hop,l,hi;
    R r=knot_pair(in,tick,f,native,&l,&hi);
    const Knot *a=in.x+l,*k=in.x+hi;
    Knot *left=grad+l,*right=grad+hi;
    R bwall=bq+c->hp*(b->wl-bq);
    R dwl=b->wl-bq, wall=0, dah=0, dal=0;
    SYNC();
    if(!lane) {
        b->wl=(b->wl-bq)*(1.-c->hp);
        b->j[0]+=bq;
        b->nose+=bq;
        d_fix->npole+=b->nose*(s->j[1]+2.*radiation(c,w,57).gr*s->p[57]-old->nose);
        b->j[1]+=c->npole*b->nose;
        v->ba=b->ag+bag;
        b->ag=0;
    }
    SYNC();
    FOR(i,N) {
        int open=w->M[i]>=CLOSED;
        R skin=.5*bwall*c->skin[i],surf=surface(w,i);
        v->bp[i]=v->da[i]=v->dv[i]=v->dd[i]=v->dm[i]=0;
        R drive=c->mi[i]*s->w[i]+s->p[i]-c->kw[i]*s->y[i];
        R vel=s->w[i]+drive*c->wi[i];
        wall+=.5*c->skin[i]*surf*vel;
        d_fix->skin[i]+=.5*bwall*surf*vel;
        d_fix->mi[i]+=skin*surf*c->wi[i]*s->w[i];
        d_fix->kw[i]-=skin*surf*c->wi[i]*s->y[i];
        d_fix->wi[i]+=skin*surf*drive;
        w->aux[i]=skin*vel;
        b->w[i]+=skin*surf*(1.+c->mi[i]*c->wi[i]);
        b->p[i]+=skin*surf*c->wi[i];
        b->y[i]-=skin*surf*c->kw[i]*c->wi[i];
        if(i<PO) {
            for(int h=0;h<2;h++) {
                int j=i+h*PO;
                if(open && c->bands[j]*shunt(c,w,i)>0)
                    b->p[i]+=c->gi[h]*(b->rv[j]+.5*H*b->ry[j]);
            }
            if(in.spec) {
                if(i && w->M[i-1]>w->M[i]) v->dm[i]+=b->gap[i];
                if(i+1<PO && w->M[i]<=w->M[i+1]) v->dm[i]+=b->gap[i+1];
            }
        }
        if(open) {
            dah+=b->th[i]*(s->p[i]-old->th[i]);
            dal+=b->tl[i]*(s->p[i]-old->tl[i]);
            b->p[i]+=c->ah*b->th[i]+c->al*b->tl[i];
            b->th[i]*=1.-c->ah;
            b->tl[i]*=1.-c->al;
        }
        if(i==35 || i==57) {
            int h=i==57;
            Rad rad=radiation(c,w,i);
            if(h) b->p[i]+=2.*rad.gr*c->npole*b->nose;
            if(open) {
                b->p[i]+=b->j[h]*rad.hr;
                v->bp[i]+=b->j[h]*rad.hr;
            }
        }
    }
    wall=sum32(lane,wall); dah=sum32(lane,dah); dal=sum32(lane,dal);
    if(!lane) { d_fix->hp+=dwl*(wall-old->wl); d_fix->ah+=dah; d_fix->al+=dal; }
    seals_back(lane,c,w,v);
    FOR(i,N) {
        v->bp[i]+=b->p[i];
        w->m.rhs[i]=b->p[i];
        if(i<PO && in.spec) b->gap[i]=0;
    }
    SYNC();
    solve(lane,&w->m,path,1,NULL);
    // Each warp owns one global Fixed plane. Reduce scalar fields in
    // registers, with a single writer for each array element and scalar.
    R dui=0, duw=0, duk=0, dva=0, dvis=0, dk=0, dshut=0;
    R dgi[2]={0}, dcv[2]={0}, delastic[2]={0};
    FOR(i,N) {
        int open=w->M[i]>=CLOSED;
        R lam=w->m.rhs[i],bd=-lam*w->inc[i],p=old->p[i],surf=surface(w,i);
        v->dc[i]=bd*FS;
        b->u[i]+=bt(w->m.rhs,i);
        if(i==35 || i==57) {
            int h=i==57;
            Rad rad=radiation(c,w,i);
            R g=h?2.*s->p[i]*c->npole*b->nose:0;
            R load=bd-2.*p*lam;
            v->bp[i]-=2.*rad.load*lam;
            R jr=(open?b->j[h]:0)-lam;
            R hr=(open?b->j[h]*(p+s->p[i]):0)+.5*load;
            R lr=open?b->lr[h]:0;
            b->lr[h]=open?0:b->lr[h];
            if(!open) dshut+=b->j[h]*old->j[h];
            b->j[h]=open?0:c->shut*b->j[h];
            if(old->lr[h]>0 && old->lr[h]<rad.lr) {
                b->j[h]+=jr*old->lr[h]/rad.lr;
                b->lr[h]+=jr*old->j[h]/rad.lr;
                lr-=jr*old->j[h]*old->lr[h]/SQR(rad.lr);
            } else b->j[h]+=jr;
            lr-=hr*rad.hr/rad.lr;
            if(!h) d_fix->baffle+=lr*rad.lr/c->baffle;
            if(w->A[i]>.0001) v->da[i]+=((g+load)*rad.gr-.5*lr*rad.lr)/w->A[i];
            if(h) b->nose*=1.-c->npole;
        }
        if(i<PO) {
            R sc=shunt(c,w,i),dsc=0;
            for(int h=0;h<2;h++) {
                int j=i+h*PO;
                R band=c->bands[j],gi=c->gi[h],eq=resonator(c,old,i,h);
                R beq=0;
                if(open && band*sc>0) {
                    beq=b->rv[j]+.5*H*b->ry[j];
                    b->rv[j]=.5*H*b->ry[j];
                } else { b->rv[j]*=.96; b->ry[j]*=.96; }
                R db=gi*bd-(eq+gi*p)*lam;
                dsc+=band*db;
                d_fix->bands[j]+=sc*db;
                dgi[h]+=beq*s->p[i]+band*sc*(bd-p*lam);
                beq-=band*sc*lam;
                dgi[h]+=beq*(p-c->cv[h]*old->rv[j]-2.*c->elastic[h]*old->ry[j]);
                dcv[h]-=gi*old->rv[j]*beq;
                delastic[h]-=2.*gi*old->ry[j]*beq;
                v->bp[i]+=gi*(beq-band*sc*lam);
                b->rv[j]-=gi*c->cv[h]*beq;
                b->ry[j]-=2.*gi*c->elastic[h]*beq;
            }
            R lo=.16*SQR(c->k),hi=.45*SQR(c->k);
            v->dd[i]+=dsc*w->V[i]*smooth(lo,hi,w->A[i]);
            v->dv[i]+=dsc*w->dx[i]*smooth(lo,hi,w->A[i]);
            R darea=dsc*w->dx[i]*w->V[i]*ds(lo,hi,w->A[i]);
            v->da[i]+=darea;
            dk-=2.*w->A[i]*darea/c->k;
        }
        R dsurf=w->aux[i]+c->th[i]*(bd+lam*(old->th[i]-p))+c->tl[i]*(bd+lam*(old->tl[i]-p));
        d_fix->th[i]+=surf*(bd+lam*(old->th[i]-p));
        d_fix->tl[i]+=surf*(bd+lam*(old->tl[i]-p));
        d_fix->mu[i]-=surf*lam*s->mw[i];
        b->th[i]+=surf*c->th[i]*lam; b->tl[i]+=surf*c->tl[i]*lam;
        v->bp[i]-=surf*(c->th[i]+c->tl[i])*lam;
        dsurf-=lam*(s->w[i]+c->mu[i]*s->mw[i]);
        b->w[i]+=H*b->y[i]-surf*lam;
        b->mw[i]+=H*b->my[i]-surf*c->mu[i]*lam;
        d_fix->mi[i]+=b->w[i]*c->wi[i]*old->w[i];
        d_fix->kw[i]-=b->w[i]*c->wi[i]*old->y[i];
        d_fix->wi[i]+=b->w[i]*(c->mi[i]*old->w[i]+p-c->kw[i]*old->y[i]);
        dui+=b->mw[i]*c->uw*old->mw[i];
        duk-=b->mw[i]*c->uw*old->my[i];
        duw+=b->mw[i]*(c->ui*old->mw[i]+p-c->uk*old->my[i]);
        v->bp[i]+=c->wi[i]*b->w[i]+c->uw*b->mw[i];
        b->y[i]-=c->kw[i]*c->wi[i]*b->w[i];
        b->my[i]-=c->uk*c->uw*b->mw[i];
        b->w[i]*=c->mi[i]*c->wi[i]; b->mw[i]*=c->ui*c->uw;
        v->dd[i]+=dsurf*surf/w->dx[i];
        v->dv[i]+=.5*dsurf*surf/w->V[i];
        R g=w->g[i],u=s->u[i],L=s->L[i];
        R bu=b->u[i]+c->va*b->x[i];
        dva+=b->x[i]*(u-old->x[i]);
        b->x[i]*=1.-c->va;
        if(i==TR) d_fix->la+=b->lung*(u-old->lung);
        if(i==TR) { bu+=c->la*b->lung; b->lung*=1.-c->la; }
        R ap=aperture(c,a,k,r,w->ag,i);
        R vis=isport(i)?0:c->vis;
        R loss=g?resistance(w,c,i,ap):0;
        R df=g?bu/(L*FS+loss*(1.+vis)+2.*fabs(u)*quadratic(w,c,i,ap,u<0)):0;
        v->df[i]=df;
        b->x[i]+=loss*vis*df;
        b->u[i]=fmin(old->L[i],L)*df*FS;
        if(i==TR) {
            d_fix->rex+=old->lung*df;
            b->lung+=c->rex*df;
            if(!native || f) left->P_sub+=(1.-r)*df;
            right->P_sub+=r*df;
        }
        R dz=-df*u,history=old->u[i]*df*FS;
        v->dl[i]=g?(b->L[i]+dz*FS+(L<old->L[i]?history:0)):0;
        b->L[i]=L<old->L[i]?0:history;
        v->dr[i]=dz+vis*(dz+df*old->x[i]);
        v->dk[i]=dz*fabs(u);
        if(!isport(i)) dvis+=loss*(dz+df*old->x[i]);
    }
    #define ACCUM(field,bar) do { R val=sum32(lane,bar); if(!lane) d_fix->field+=val; } while(0)
    ACCUM(ui,dui); ACCUM(uw,duw); ACCUM(uk,duk); ACCUM(va,dva);
    ACCUM(vis,dvis); ACCUM(k,dk); ACCUM(shut,dshut);
    for(int h=0;h<2;h++) {
        ACCUM(gi[h],dgi[h]); ACCUM(cv[h],dcv[h]); ACCUM(elastic[h],delastic[h]);
    }
    #undef ACCUM
    SYNC();
    FOR(i,N) v->bp[i]+=children(v->df,i)-v->df[i];
    SYNC();
    if(!lane && in.spec) noise_back(tick,c,in.spec+tick/128,in.noise+tick,old,w,v,d_fix,d_spec,d_white);
    SYNC();
    stabilize_back(lane,w,v);
    move_back(lane,tick,c,w,v,old,d_fix);
    geometry_back(lane,w,v,c,a,k,r,left,right,d_fix);
    if(!lane) {
        if(in.external) external_grad[tick]=v->ba;
        else {
            for(int j=0;j<NS;j++) v->f[j]=0;
            R fr[NF],bf[NF]={0};
            if(!native) fold_frame(fr,a,k,r);
            R bar_dp=fold_back(old->folds,s->folds,native?k->frames:fr,in.profile,old->p[SUB]-old->p[0],
                               v->f,b->folds,native?right->frames:bf,profile_grad,v->ba,w->part);
            if(!native) {
                for(int j=0;j<GLOT_LINEAR;j++) send_grad(left->frames+j,right->frames+j,r,bf[j]);
                for(int j=GLOT_LINEAR;j<NF;j++) left->frames[j]+=bf[j];
            }
            for(int j=0;j<NS;j++) b->folds[j]=v->f[j];
            v->bp[SUB]+=bar_dp;
            v->bp[0]-=bar_dp;
        }
    }
    SYNC();
    FOR(i,N) b->p[i]=v->bp[i];
    SYNC();
}
