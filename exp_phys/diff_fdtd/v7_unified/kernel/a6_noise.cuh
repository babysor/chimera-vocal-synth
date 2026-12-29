/* The reference refreshes a band every 128 ticks. Seven history words per
   slot survive only a matching (source,target). Two jets may share a key. */
FN int jet_parent(const State *s,int refresh,int which,int site,int dst) {
    if(!refresh) return which;
    for(int j=0;j<2;j++) if(s->jets[13*j+11]==site && s->jets[13*j+10]==dst) return j;
    return -1;
}
FN void noise_forward(int t,const Fixed *c,const Spec *sp,const White *z,Work *w) {
    const State *s=&w->s;
    R drop=s->p[SUB]-s->p[0],lag=t?s->ag:w->ag,out[6];
    /*ASPIRE*/
    for(int j=0;j<4;j++) w->s.asp[j]=out[j];
    w->drive[0]=out[4]; w->drive[1]=out[5];
    int site=(int)sp->site, refresh=t%128==0;
    for(int j=0;j<26;j++) w->tmp[j]=0;
    for(int which=0;which<(int)sp->enabled;which++) {
        R velocity=s->u[site],gap=s->gap[site],drop=s->p[site-1]-s->p[site];
        R cf[5],*next=w->tmp+13*which;
        int dst,two;
        if(refresh) {
            /*REFRESH*/
            dst=(int)(which?sp->tf:((cf[3]>3000 && sp->switchable)?sp->teeth:sp->target));
            two=cf[4]>3000;
        } else {
            for(int j=0;j<3;j++) cf[j]=s->jets[13*which+7+j];
            dst=(int)s->jets[13*which+10]; two=(int)s->jets[13*which+12];
        }
        int owner=jet_parent(s,refresh,which,site,dst);
        const R empty[7]={0};
        const R *prev=owner<0?empty:s->jets+13*owner;
        R band=which?z->teeth:z->jet,level;
        for(int j=0;j<=(two?2:4);j++) {
            R pole=cf[j?2:1];
            next[j]=(1.-pole)*band+pole*prev[j];
            band=j?next[j]:band-next[j];
        }
        /*JET*/
        for(int j=0;j<3;j++) next[7+j]=cf[j];
        next[10]=dst; next[11]=site; next[12]=two;
        w->drive[which+2]=level;
        w->dest[which]=next[6]<0?sp->back:dst;
    }
    for(int j=0;j<26;j++) w->s.jets[j]=w->tmp[j];
}
FN R injection(const Work *w,const Spec *sp,int i) {
    R value=i==2?w->drive[0]:(i==SUB?w->drive[1]:0);
    for(int h=0;h<(int)sp->enabled;h++) {
        R blend=h && w->s.jets[13*h+6]>=0?sp->blend:0;
        if(i==w->dest[h]) value+=(1.-blend)*w->drive[h+2];
        if(blend && i==sp->tf2) value+=blend*w->drive[h+2];
    }
    return value;
}
FN void noise_back(int t,const Fixed *c,const Spec *sp,const White *z,const State *s,
                   Work *w,Reverse *v,Fixed *d_fix,Spec *d_spec,White *d_white) {
    State *b=&v->b;
    R drop=s->p[SUB]-s->p[0],lag=t?s->ag:w->ag,bdrop=0,blag=0;
    R seed[6]={b->asp[0],b->asp[1],b->asp[2],0,v->df[2],v->df[SUB]};
    for(int j=0;j<4;j++) b->asp[j]=0;
    /*ASPIRE_BACK*/
    v->bp[SUB]+=bdrop; v->bp[0]-=bdrop;
    if(t) b->ag+=blag; else v->ba+=blag;
    int site=(int)sp->site,refresh=t%128==0;
    for(int j=0;j<26;j++) w->tmp[j]=0;
    for(int which=0;which<(int)sp->enabled;which++) {
        const R *next=w->s.jets+13*which,*cf=next+7;
        int dst=(int)next[10], two=(int)next[12],owner=jet_parent(s,refresh,which,site,dst);
        const R empty[7]={0};
        const R *prev=owner<0?empty:s->jets+13*owner;
        R velocity=s->u[site],gap=s->gap[site],drop=s->p[site-1]-s->p[site];
        R bar[7]={0}, *q=b->jets+13*which, bc[3]={q[7],q[8],q[9]};
        R bv=0,bg=0,bdrop=0,bband=0,bh=q[5],band=next[two?2:4];
        R blend=which && next[6]>=0?sp->blend:0;
        R blevel=(1.-blend)*v->df[(int)w->dest[which]]+blend*v->df[(int)sp->tf2];
        if(which && next[6]>=0)
            d_spec->blend+=w->drive[which+2]*(v->df[(int)sp->tf2]-v->df[(int)w->dest[which]]);
        /*JET_BACK*/
        R white=which?z->teeth:z->jet;
        for(int j=two?2:4;j>=0;j--) {
            R pole=cf[j?2:1], u=j>1?next[j-1]:(j?white-next[0]:white);
            R a=q[j]+(j?bband:-bband);
            bar[j]=a*pole;
            bc[j?2:1]+=a*(prev[j]-u);
            // The first high pass subtracts the filtered sample from white.
            bband=a*(1.-pole)+(j?0:bband);
        }
        if(which) d_white->teeth+=bband; else d_white->jet+=bband;
        if(refresh) {
            /*REFRESH_BACK*/
        } else for(int j=0;j<3;j++) w->tmp[13*which+7+j]+=bc[j];
        if(owner>=0) for(int j=0;j<7;j++) w->tmp[13*owner+j]+=bar[j];
        b->u[site]+=bv; b->gap[site]+=bg;
        v->bp[site-1]+=bdrop; v->bp[site]-=bdrop;
    }
    for(int j=0;j<26;j++) b->jets[j]=w->tmp[j];
}
