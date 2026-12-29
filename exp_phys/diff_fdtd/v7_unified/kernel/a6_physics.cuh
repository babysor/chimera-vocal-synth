/* Fixed program, varying physical mesh. split=+1/-1 marks the left/right
   daughters. dx holds per-length fractions on the axis and cm elsewhere. */
FN int rep(const Fixed *c,int i) { return i-(c->split[i]<0); }
FN int nbr(const Fixed *c,int i,int z,int measured) {
    int j=z?kid[3*i+z-1]:par[i];
    if(j==N || !(c->attached[z?j:i])) return N;
    if(!measured) return j;
    if(c->split[i]>0 && j==i+1) return i+2;
    return rep(c,j);
}
FN int eligible(const Fixed *c,const R *a,int i) {
    int n=0;
    for(int z=0;z<4;z++) {
        int j=nbr(c,i,z,1);
        n+=j<N && a[j]>=.12;
    }
    return n;
}
FN R spill_sum(const Fixed *c,const R *a,int i) {
    R value=0;
    for(int z=0;z<4;z++) {
        int j=nbr(c,i,z,1);
        if(j<N) value+=a[j];
    }
    return value;
}
FN R min_tail(const R *m,int i) {
    R a=m[i];
    for(int j=i+1;j<PO;j++) a=fmin(a,m[j]);
    return a;
}
FN void move_volume(int lane,int tick,const Fixed *c,Work *w) {
    State *s=&w->s;
    R k2=c->k*c->k;
    FOR(i,N) if(c->split[i]>=0) {
        R vol=w->dx[i]*w->V[i]*(c->split[i]>0?2:1);
        R raw=tick?(s->vol[i]-vol)*FS:0;
        s->vol[i]=vol;
        if(i<PO) raw*=1.-.75*smooth(.15*k2,.60*k2,min_tail(w->M,i));
        int on=w->M[i]>=.12, n=eligible(c,w->M,i);
        R share=raw*(1.-smooth(0.,.12,w->M[i])), rel=0;
        if(!on && !n) s->trap[i]+=H*share;
        else { rel=s->trap[i]/.0005; s->trap[i]-=H*rel; }
        w->tmp[i]=(share+(on?0:rel))/(n?n:1);
        w->motion[i]=raw-share+(on?rel:0);
    }
    SYNC();
    FOR(i,N) if(c->split[i]>=0) {
        R u=w->motion[i]+(w->M[i]>=.12?spill_sum(c,w->tmp,i):0);
        s->low1[i]=c->pole*u+(1.-c->pole)*s->low1[i];
        s->low2[i]=c->pole*s->low1[i]+(1.-c->pole)*s->low2[i];
    }
    SYNC();
    FOR(i,N) w->motion[i]=s->low2[rep(c,i)]*(c->split[i]? .5:1.);
    SYNC();
}
FN void move_back(int lane,int tick,const Fixed *c,Work *w,Reverse *v,const State *old,Fixed *d_fix) {
    State *b=&v->b;
    R k2=c->k*c->k, dpole=0, dk=0;
    FOR(i,N) if(c->split[i]>=0) {
        R r=b->low2[i]+(c->split[i]>.0?.5*(w->m.rhs[i]+w->m.rhs[i+1]):w->m.rhs[i]);
        b->low2[i]=(1.-c->pole)*r;
        R l=b->low1[i]+c->pole*r;
        // pole is the strictly positive 60 Hz motion coefficient.
        dpole+=r*(w->s.low1[i]-old->low2[i])+l*(w->s.low1[i]-old->low1[i])/c->pole;
        b->low1[i]=(1.-c->pole)*l;
        w->motion[i]=c->pole*l;
        w->tmp[i]=w->M[i]>=.12?w->motion[i]:0;
    }
    SYNC();
    FOR(i,N) if(c->split[i]>=0) {
        int on=w->M[i]>=.12, n=eligible(c,w->M,i);
        R a=w->motion[i], shared=spill_sum(c,w->tmp,i)/(n?n:1);
        if(!on && !n) shared+=H*b->trap[i];
        else b->trap[i]+=((on?a:shared)-H*b->trap[i])/.0005;
        R share=shared-a;
        R raw=tick?(old->vol[i]-w->s.vol[i])*FS:0;
        R d=a+share*(1.-smooth(0.,.12,w->M[i]));
        R scale=1;
        if(i<PO) {
            R tail=min_tail(w->M,i);
            scale-=.75*smooth(.15*k2,.60*k2,tail);
            w->aux[i]=-.75*d*raw*ds(.15*k2,.60*k2,tail);
            dk-=2.*tail*w->aux[i]/c->k;
        }
        v->dm[i]-=share*raw*scale*ds(0.,.12,w->M[i]);
        R prev=tick?d*scale*FS:0;
        R dv=(b->vol[i]-prev)*(c->split[i]>0?2:1);
        b->vol[i]=prev;
        v->dd[i]+=dv*w->V[i];
        v->dv[i]+=dv*w->dx[i];
    }
    SYNC();
    dk=sum32(lane,dk); dpole=sum32(lane,dpole);
    if(!lane) { d_fix->k+=dk; d_fix->pole+=dpole; }
    /* Earliest minimum wins, including a repeated half. */
    if(!lane) for(int i=0;i<PO;i++) if(c->split[i]>=0) {
        int j=i;
        for(int h=i+1;h<PO;h++) if(w->M[h]<w->M[j]) j=h;
        v->dm[j]+=w->aux[i];
    }
    SYNC();
}
FN int isport(int i) { return i==0 || i==TR || i==36 || i==79 || i>=82; }
FN int has_half(int i) { return i!=79 && i<82; }
FN R lerp(R a,R b,R r) { return a+(b-a)*r; }
FN R aperture(const Fixed *c,const Knot *a,const Knot *b,R r,R ag,int i) {
    return i==0?ag:(i==36?lerp(a->av,b->av,r):(i==84?lerp(a->sub,b->sub,r):c->aperture[i]));
}
FN R visc_const(void) { return 2.*sqrt(RHO*.000186*3.141592653589793*700.)*sqrt(3.141592653589793); }
FN R inv_area(R a) { return 1./fmax(CLOSED,a); }
FN R half_l(const Work *w,int i) { return w->dx[i]*inv_area(w->A[i]); }
FN R half_r(const Work *w,int i) {
    return vper[i]*half_l(w,i)*sqrt(inv_area(w->A[i]));
}
FN R resistance(const Work *w,const Fixed *c,int i,R ap) {
    if(!isport(i)) return .5*visc_const()*(half_r(w,i)+half_r(w,par[i]));
    if(!i) return 12.*.000186*c->duct*SQR(c->slit)/(ap*ap*ap);
    return visc_const()*c->neck[i]/(ap*sqrt(ap))+(i==TR?.5*RHO*35000./ap:0);
}
/* J maps each measured interface once. Its rows on added faces are zero.
   Use the measured (unclipped) minimum for transferred K, exactly as A5. */
FN R loss_min(const Work *w,const Fixed *c,int i) {
    return i<PO && c->transfer?w->raw[i]:w->M[i];
}
FN R quadratic(const Work *w,const Fixed *c,int i,R ap,int neg) {
    int j=par[i],dst=neg?j:i,src=neg?i:j;
    if(isport(i)) {
        if(i!=0 && i!=36) return 0;
        R r=fmax(0.,1.-ap*inv_area(w->A[dst]));
        return .5*RHO*((i?.3:.37)+(i?.8:1.)*r*r)/(ap*ap);
    }
    if(c->split[i]<0) return 0;
    R f=fmax(0.,inv_area(loss_min(w,c,src))-inv_area(w->A[dst]));
    R b=fmax(0.,inv_area(loss_min(w,c,dst))-inv_area(w->A[src]));
    return .5*RHO*(f*f+.1*b*b);
}
FN void geometry(int lane,const Fixed *c,const Knot *a,const Knot *b,R r,Work *w) {
    FOR(i,N) {
        R A=i<PO?lerp(a->area[i],b->area[i],r):c->area[i];
        R V=i<PO?lerp(a->volume[i],b->volume[i],r):A;
        R m=i<PO?lerp(a->minimum[i],b->minimum[i],r):A;
        int j=i>=18;
        w->A[i]=A; w->V[i]=fmax(.02,V); w->M[i]=fmin(m,A); w->raw[i]=m;
        w->dx[i]=i<PO?c->dx[i]*lerp(a->lengths[j],b->lengths[j],r):c->dx[i];
    }
    SYNC();
    FOR(i,N) {
        int j=par[i];
        R ap=aperture(c,a,b,r,w->ag,i);
        int live=i==TR || (w->M[i]>=CLOSED && w->M[j]>=CLOSED);
        R L=0;
        if(isport(i)) {
            live=live && ap>=CLOSED;
            L=RHO*c->neck[i]/fmax(ap,CLOSED);
        }
        if(has_half(i)) L+=.5*RHO*(half_l(w,i)+(j<N?half_l(w,j):.01));
        w->g[i]=live?1./L:0;
    }
    SYNC();
    FOR(i,N) {
        int n=degree[i];
        for(int z=0;z<3;z++) {
            int j=kid[3*i+z];
            if(j<N && !has_half(j) && !w->g[j]) n--;
        }
        R floorC=n>=3?H*H/2.4*(w->g[i]+children(w->g,i)):0;
        w->cap[i]=fmax(w->dx[i]*w->V[i]/BULK,floorC);
    }
    SYNC();
}

/* Donors must be open, so all reads of pn refer to unrelaxed entries. */
FN int seal_count(const Fixed *c,const Work *w,int i) {
    if(i==35) return 0;
    int n=0, paired=c->split[i]>0;
    for(int z=0;z<4;z++) {
        int j=nbr(c,i,z,paired);
        if(j<N && w->M[j]>=CLOSED) n++;
    }
    return n;
}
FN R relax(const Fixed *c,const Work *w,int k) {
    int i=rep(c,k), paired=c->split[i]>0;
    const R *p=w->s.p;
    if(w->M[i]>=CLOSED) return p[k]+w->inc[k];
    if(i==35) return .98*p[i];
    R x=paired?.5*(p[i]+p[i+1]):p[i], y=0;
    int count=0;
    for(int z=0;z<4;z++) {
        int j=nbr(c,i,z,paired);
        if(j==N || w->M[j]<CLOSED) continue;
        if(paired && j<i && c->split[j]>0) j++;
        y+=p[j]+((j<i || (j>=TR && j<=SUB))?w->inc[j]:0);
        count++;
    }
    return count?x+.02*(y/count-x):x;
}
FN void seals_back(int lane,const Fixed *c,Work *w,Reverse *v) {
    /* Contacts are sparse. One owner processes them in reverse physical order.
       Closed nodes are never donors. */
    R any=0;
    FOR(i,PO) if(w->M[i]<CLOSED) any=1;
    any=max32(lane,any);
    SYNC();
    if(any && !lane) for(int i=35;i>=0;i--) if(w->M[i]<CLOSED && c->split[i]>=0) {
        int pair=c->split[i]>0, n=seal_count(c,w,i);
        R a=v->b.p[i]+(pair?v->b.p[i+1]:0);
        v->b.p[i]=0;
        if(pair) v->b.p[i+1]=0;
        if(n) for(int z=0;z<4;z++) {
            int j=nbr(c,i,z,pair);
            if(j==N || w->M[j]<CLOSED) continue;
            if(pair && j<i && c->split[j]>0) j++;
            R *dst=(j<i || (j>=TR && j<=SUB))?v->b.p:v->bp;
            dst[j]+=.02*a/n;
        }
        a*=n || i==35?.98:1.;
        if(pair) { v->bp[i]+=.5*a; v->bp[i+1]+=.5*a; }
        else v->bp[i]+=a;
    }
    SYNC();
}
FN R surface(const Work *w,int i) { return perim[i]*w->dx[i]*sqrt(w->V[i]); }
FN R shunt(const Fixed *c,const Work *w,int i) {
    return w->dx[i]*w->V[i]*smooth(.16*SQR(c->k),.45*SQR(c->k),w->A[i]);
}
FN R resonator(const Fixed *c,const State *s,int i,int h) {
    int j=i+h*PO;
    return c->gi[h]*(s->p[i]-c->cv[h]*s->rv[j]-2.*c->elastic[h]*s->ry[j]);
}
typedef struct { R area,lr,hr,gr,load; } Rad;
FN Rad radiation(const Fixed *c,const Work *w,int i) {
    Rad f;
    f.area=fmax(.0001,w->A[i])*(i==35?1.35:1.);
    f.lr=(8.*RHO/(3.*3.141592653589793))*(i==35?c->baffle:1.)/sqrt(3.141592653589793*f.area);
    f.hr=.5*H/f.lr;
    f.gr=(9.*SQR(3.141592653589793)/(256.*RHO*35000.))*f.area;
    f.load=.5*f.hr+f.gr;
    return f;
}
FN R radio_memory(const State *s,Rad f,int h) {
    return s->j[h]*(s->lr[h]>0?fmin(1.,s->lr[h]/f.lr):1.);
}
FN void send_grad(R *a,R *b,R r,R v) {
    *a+=(1.-r)*v;
    *b+=r*v;
}
FN R port_grad(const Work *w,const Reverse *v,const Fixed *c,int i,R ap) {
    if(!w->g[i]) return 0;
    R da=-RHO*c->neck[i]*v->dl[i]/SQR(ap)-(i?1.5:3.)*v->dr[i]*resistance(w,c,i,ap)/ap;
    // The tracheal reservoir term scales as ap^-1, unlike the
    // ap^-3/2 viscous resistance on all other nonglottal ports.
    if(i==TR) da+=.25*RHO*35000.*v->dr[i]/SQR(ap);
    if(i==0 || i==36) {
        int neg=w->s.u[i]<0,j=neg?par[i]:i;
        R inv=inv_area(w->A[j]),ratio=fmax(0.,1.-ap*inv);
        da-=v->dk[i]*(RHO*(i?.8:1.)*ratio*inv/SQR(ap)+
                       2.*quadratic(w,c,i,ap,neg)/ap);
    }
    return da;
}
/* Gather the two one-sided half-cell bars. Interior K has no native owner.
   For transferred K the surviving edge is J^T, before differentiating K. */
FN void geometry_back(int lane,Work *w,Reverse *v,const Fixed *c,const Knot *a,const Knot *b,
                      R r,Knot *left,Knot *right,Fixed *d_fix) {
    FOR(i,N) {
        R physical=w->dx[i]*w->V[i]/BULK;
        int active=w->cap[i]<=physical;
        if(active) {
            v->dd[i]+=v->dc[i]*w->V[i]/BULK;
            v->dv[i]+=v->dc[i]*w->dx[i]/BULK;
        }
        w->tmp[i]=active?0:v->dc[i];
    }
    SYNC();
    FOR(i,N) v->dl[i]-=SQR(w->g[i])*(XT*v->dg[i]+(H*H/2.4)*absbt(w->tmp,i));
    SYNC();
    R ph=0,oral=0;
    FOR(i,N) {
        if(isport(i) && w->g[i]) {
            R ap=aperture(c,a,b,r,w->ag,i);
            d_fix->neck[i]+=RHO*v->dl[i]/ap;
            if(i) d_fix->neck[i]+=v->dr[i]*visc_const()/(ap*sqrt(ap));
            else {
                R d=v->dr[i]*resistance(w,c,i,ap);
                d_fix->duct+=d/c->duct;
                d_fix->slit+=2.*d/c->slit;
            }
            if(i && i!=36 && i!=84) d_fix->aperture[i]+=port_grad(w,v,c,i,ap);
        }
        R dl=0,dr=0,da=v->da[i],dm=v->dm[i],native=0;
        for(int z=0;z<4;z++) {
            int e=z?kid[3*i+z-1]:i;
            if(e>=N) continue;
            int j=z?e:par[e], neg=w->s.u[e]<0;
            if(has_half(e)) dl+=v->dl[e];
            if(isport(e)) {
                if((e==0 || e==36) && w->g[e] && i==(neg?par[e]:e)) {
                    R ap=aperture(c,a,b,r,w->ag,e);
                    R ratio=fmax(0.,1.-ap*inv_area(w->A[i]));
                    da+=v->dk[e]*RHO*(e?.8:1.)*ratio/(ap*SQR(w->A[i]));
                }
                continue;
            }
            dr+=v->dr[e];
            if(c->split[e]<0 || !w->g[e]) continue;
            R m=loss_min(w,c,i), d=inv_area(m), g=inv_area(w->A[i]);
            R weight=(z!=0)==neg?1.:.1;
            da+=RHO*weight*v->dk[e]*fmax(0.,inv_area(loss_min(w,c,j))-g)*g*g*(w->A[i]>CLOSED);
            R change=-RHO*(1.1-weight)*v->dk[e]*fmax(0.,d-inv_area(w->A[j]))*d*d*(m>CLOSED);
            if(i<PO && c->transfer) native+=change;
            else dm+=change;
        }
        R inv=inv_area(w->A[i]), mass=.5*RHO*dl*inv;
        R visc=.5*visc_const()*vper[i]*dr*inv*sqrt(inv);
        R dd=v->dd[i]+mass+visc;
        da-=w->dx[i]*inv*(mass+1.5*visc)*(w->A[i]>CLOSED);
        if(i>=PO) {
            // All three side-organ geometry inputs come from one area.
            d_fix->dx[i]+=dd;
            d_fix->area[i]+=da+dm+v->dv[i]*(w->A[i]>.02);
            continue;
        }
        d_fix->dx[i]+=dd*lerp(a->lengths[i>=18],b->lengths[i>=18],r);
        if(i<18) ph+=dd*c->dx[i]; else oral+=dd*c->dx[i];
        if(w->raw[i]>w->A[i]) { da+=dm; dm=0; }
        send_grad(left->area+i,right->area+i,r,da);
        send_grad(left->volume+i,right->volume+i,r,v->dv[i]*(w->V[i]>.02));
        send_grad(left->minimum+i,right->minimum+i,r,dm+native);
    }
    ph=sum32(lane,ph); oral=sum32(lane,oral);
    if(!lane) {
        send_grad(left->lengths,right->lengths,r,ph);
        send_grad(left->lengths+1,right->lengths+1,r,oral);
        send_grad(&left->av,&right->av,r,port_grad(w,v,c,36,lerp(a->av,b->av,r)));
        send_grad(&left->sub,&right->sub,r,port_grad(w,v,c,84,lerp(a->sub,b->sub,r)));
        v->ba+=port_grad(w,v,c,0,w->ag);
    }
    SYNC();
}
