/* Incidence B has +1 at the child. Edge 58 has no dynamic parent. */
FN R bt(const R *v,int i) { return v[i]-(i==TR?0:v[par[i]]); }
FN R absbt(const R *v,int i) { return v[i]+(i==TR?0:v[par[i]]); }
FN R children(const R *v,int i) {
    R a=0;
    for(int j=0;j<3;j++) { int c=kid[3*i+j]; if(c<N) a+=v[c]; }
    return a;
}
FN R budget(const R *c,int i) {
    int j=par[i];
    return 1./(degree[i]/c[i]+(j<N?degree[j]/c[j]:0));
}
FN R shoulder(R x,R b) {
    R z=x-b, delta=ALPHA*b, w=fmax(0.,(z+delta)/(2*delta));
    return z>=delta?z:delta*w*w;
}
/* Certificate pivots are separate from the physical solve. Use the precise
   leaf order even through the shoulder. Failed tests force full correction. */
FN void certificate(Work *w,R *d,R safe) {
    for(int k=0;k<N && safe>0;k++) {
        int i=order[k];
        safe*=smooth(0.,.05,d[i]/w->cap[i]);
        if(i!=TR && safe>0) d[par[i]]-=SQR(XT*w->g[i])/d[i];
    }
    w->safe=safe;
}
FN int stabilize(int lane,Work *w,Stats *stats) {
    R short_ok=1, kind=0, ratio=0;
    SPD *m=&w->m;
    FOR(i,N) {
        R x=XT*w->g[i], b=budget(w->cap,i), t=shoulder(x,b);
        if(stats) ratio=fmax(ratio,x/(b+t));
        short_ok*=1.-smooth(.93,.97,35000.*H/w->dx[i]);
        if(t>0) { int k=(i>=1 && i<PO)?1:2; if(k>kind) kind=k; }
        m->w[i]=t*FS;
    }
    int path=(int)max32(lane,kind);
    short_ok=product(lane,short_ok);
    SYNC();
    if(path && short_ok>0) {
        FOR(i,N) m->d[i]=w->cap[i]-XT*(w->g[i]+children(w->g,i));
        SYNC();
        if(!lane) certificate(w,m->d,short_ok);
        SYNC();
        FOR(i,N) m->w[i]*=1.-w->safe;
        if(w->safe==1) path=0;
    } else if(!lane) w->safe=0;
    SYNC();
    if(stats) {
        // diag(cap) >= B diag(budget) B^T by weighted Cauchy. When
        // certificate() admits reduced stabilization the explicit
        // operator already passed the stricter .97 pivot test.
        ratio=max32(lane,ratio);
        if(!lane) stats->nu_bound=fmax(stats->nu_bound,w->safe>0?.97:.97*sqrt(ratio));
    }
    return path;
}
/* One owner per Schur destination. No unordered updates or dynamic pivoting.
   After elimination d holds reciprocal pivots and a the multipliers. */
FN void solve(int lane,SPD *m,int path,int reuse,Stats *stats) {
    int begin=path==1?0:6, end=path==1?6:(path==2?13:6);
    if(!path) {
        // The diagonal is already factored. A single division avoids double rounding.
        FOR(i,N) m->rhs[i]/=m->d[i];
        SYNC();
    }
    for(int r=begin;r<end;r++) {
        const unsigned char *s=levels+4*r;
        FOR(k,s[1]) {
            const unsigned char *row=rows+7*(s[0]+k);
            int i=row[0];
            if(!reuse) {
                R q=1./m->d[i];
                m->d[i]=q;
                if(row[1]) m->a[row[2]]=q*m->w[row[2]];
                if(row[1]==2) {
                    m->a[row[4]]=q*m->w[row[4]];
                    m->w[row[6]]=m->a[row[2]]*m->w[row[4]];
                }
            }
            m->rhs[i]*=m->d[i];
        }
        SYNC();
        FOR(k,s[3]) {
            const unsigned char *g=gathers+3*(s[2]+k);
            int i=g[0];
            R v=m->rhs[i],d=m->d[i];
            for(int j=g[1];j<g[1]+g[2];j++) {
                int h=incoming[2*j],e=incoming[2*j+1];
                if(!reuse) d-=m->w[e]*m->a[e];
                v+=m->w[e]*m->rhs[h];
            }
            if(!reuse) m->d[i]=d;
            m->rhs[i]=v;
        }
        SYNC();
    }
    for(int r=end-1;r>=begin;r--) {
        const unsigned char *s=levels+4*r;
        FOR(k,s[1]) {
            const unsigned char *row=rows+7*(s[0]+k);
            int i=row[0];
            R v=m->rhs[i];
            if(row[1]) v+=m->a[row[2]]*m->rhs[row[3]];
            if(row[1]==2) v+=m->a[row[4]]*m->rhs[row[5]];
            m->rhs[i]=v;
        }
        SYNC();
    }
    if(stats) {
        R bad=0,mx=path?0:-1.e30;
        FOR(i,N) {
            R q=m->d[i];
            bad+=!(q>0 && isfinite(q));
            mx=fmax(mx,path?q:-q);
        }
        bad=sum32(lane,bad); mx=max32(lane,mx);
        if(!lane) {
            stats->path[path]+=1;
            stats->bad+=bad;
            stats->minpivot=fmin(stats->minpivot,path?1./mx:-mx);
        }
    }
}
/* Called after the second solve. inc is the PRE-relaxation increment.
   Reuse the factor scratch only when lambda and both B^T products are ready. */
FN void stabilize_back(int lane,Work *w,Reverse *v) {
    SPD *m=&w->m;
    R scale=0;
    FOR(i,N) {
        R bt_i=-bt(m->rhs,i)*bt(w->inc,i)*FS;
        R b=budget(w->cap,i), x=XT*w->g[i];
        R h=fmin(1.,fmax(0.,(x-b+ALPHA*b)/(2*ALPHA*b)));
        scale-=bt_i*shoulder(x,b);
        R fac=bt_i*(1.-w->safe);
        v->dg[i]=fac*h;
        m->a[i]=fac*(-h+ALPHA*h*(1.-h))*b*b;
        m->w[i]=XT*w->g[i];
    }
    scale=sum32(lane,scale);
    SYNC();
    FOR(i,N) {
        v->dc[i]+=(m->a[i]+children(m->a,i))*degree[i]/SQR(w->cap[i]);
        m->d[i]=w->cap[i]-XT*(w->g[i]+children(w->g,i));
    }
    SYNC();
    if(w->safe>0 && w->safe<1 && scale!=0) {
        if(!lane) {
            R safe=w->safe;
            certificate(w,m->d,1.);
            w->safe=safe;
            for(int k=N-1;k>=0;k--) {
                int i=order[k];
                R z=m->d[i]/w->cap[i], dz=scale*safe*ds(0.,.05,z)/smooth(0.,.05,z);
                R d=dz/w->cap[i];
                v->dc[i]-=d*z;
                if(i!=TR) {
                    R q=m->w[i]/m->d[i], up=m->a[par[i]];
                    v->dg[i]-=2.*up*q;
                    d+=up*q*q;
                }
                m->a[i]=d;
            }
        }
        SYNC();
        FOR(i,N) {
            R nu=35000.*H/w->dx[i];
            v->dd[i]+=scale*w->safe*ds(.93,.97,nu)*nu/(w->dx[i]*(1.-smooth(.93,.97,nu)));
            v->dc[i]+=m->a[i];
            v->dg[i]-=absbt(m->a,i);
        }
    }
    SYNC();
}

