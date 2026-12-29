/* A complete plane at each checkpoint, one reusable (K-1)-plane window
   per stream. Replaying a tick rebuilds its factors immediately before VJP. */
typedef struct {
    const Knot *x;
    const Fixed *fixed;
    const R *profile;
    const State *initial;
    const Spec *spec;
    const White *noise;
    const R *external;
    R *q,*ag;
    State *final;
    Stats *stats;
    State *cp,*window;
    const R *bq,*bag;
    const State *end;
    Knot *gx;
    R *gp;
    State *gi;
    R *ge;
    Fixed *d_fix;
    Spec *d_spec;
    White *d_white;
} Args;
#ifndef UNIFIED88_FW
#define UNIFIED88_FW (FP64?2:4)
#endif
#ifndef UNIFIED88_BW
#define UNIFIED88_BW (FP64?1:2)
#endif
enum { FW=UNIFIED88_FW, BW=UNIFIED88_BW };
typedef char positive_warps[(FW>0 && BW>0)?1:-1];
typedef char capacity[(FW*sizeof(Work)<=49152 && BW*(sizeof(Work)+sizeof(Reverse))<=49152)?1:-1];
#if HOST
static void stream_run(int back,int id,int t,int hop,int tile,Args args) {
    int lane=0;
    Work work,*w=&work;
    Reverse rev,*v=&rev;
#else
template<bool back>
__global__ void unified88(int batch,int t,int hop,int tile,Args args) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int id=blockIdx.x*(back?BW:FW)+warp;
    if(id>=batch) return;
    extern __shared__ R shared[];
    size_t stride=sizeof(Work)+(back?sizeof(Reverse):0);
    Work *w=(Work*)((char*)shared+warp*stride);
    Reverse *v=back?(Reverse*)(w+1):NULL;
#endif
    int frames=1+(t-1)/hop,tiles=1+(t-1)/tile;
    size_t base=(size_t)id*t,start=(size_t)id*frames;
    Inputs in={args.x+start,args.fixed+id,args.profile+(size_t)id*NP,
               args.spec?args.spec+(size_t)id*(1+(t-1)/128):NULL,
               args.noise?args.noise+base:NULL,
               args.external?args.external+base:NULL,hop,frames};
    State *cp=args.cp?args.cp+(size_t)id*tiles:NULL;
    if(!back) {
        Stats *st=args.stats+id;
        if(!lane) {
            st->path[0]=st->path[1]=st->path[2]=st->bad=st->invalid=st->peak=st->nu_bound=0;
            st->minpivot=1.e30;
        }
        copy_plane(lane,&w->s,args.initial+id);
        for(int i=0;i<t;i++) {
            if(cp && i%tile==0) copy_plane(lane,cp+i/tile,&w->s);
            int path;
            R q=advance_tick(lane,i,in,w,st,&path);
            if(!lane) { args.q[base+i]=q; args.ag[base+i]=w->ag; }
            SYNC();
        }
        copy_plane(lane,args.final+id,&w->s);
    } else {
        copy_plane(lane,&v->b,args.end+id);
        State *window=args.window+(size_t)id*(tile-1);
        for(int j=tiles-1;j>=0;j--) {
            int lo=j*tile,hi=t-lo<tile?t:lo+tile;
            copy_plane(lane,&w->s,cp+j);
            int path;
            for(int i=lo;i<hi-1;i++) {
                advance_tick(lane,i,in,w,NULL,&path);
                copy_plane(lane,window+(i-lo),&w->s);
            }
            for(int i=hi-1;i>=lo;i--) {
                const State *old=i==lo?cp+j:window+(i-lo-1);
                if(i!=hi-1) copy_plane(lane,&w->s,old);
                advance_tick(lane,i,in,w,NULL,&path);
                reverse_tick(lane,i,in,w,v,old,path,args.bq[base+i],args.bag[base+i],
                             args.gx+start,args.gp+(size_t)id*NP,args.ge?args.ge+base:NULL,
                             args.d_fix+id,
                             args.d_spec?args.d_spec+(size_t)id*(1+(t-1)/128)+i/128:NULL,
                             args.d_white?args.d_white+base+i:NULL);
            }
        }
        copy_plane(lane,args.gi+id,&v->b);
    }
}
API int launch(int back,int batch,int t,int hop,int tile,Args *args,void *stream) {
#if HOST
    for(int id=0;id<batch;id++) stream_run(back,id,t,hop,tile,*args);
    return 0;
#else
    if(back) unified88<true><<<(batch+BW-1)/BW,BW*32,BW*(sizeof(Work)+sizeof(Reverse)),(cudaStream_t)stream>>>
        (batch,t,hop,tile,*args);
    else unified88<false><<<(batch+FW-1)/FW,FW*32,FW*sizeof(Work),(cudaStream_t)stream>>>
        (batch,t,hop,tile,*args);
    return (int)cudaGetLastError();
#endif
}
API int resources(int back,int *out) {
    out[0]=sizeof(SPD);
    out[1]=sizeof(Work)+(back?sizeof(Reverse):0);
    out[2]=back?BW:FW;
    out[3]=out[4]=-1;
#if !HOST
    cudaFuncAttributes a;
    cudaError_t rc=back?cudaFuncGetAttributes(&a,unified88<true>):cudaFuncGetAttributes(&a,unified88<false>);
    if(rc!=cudaSuccess) return (int)rc;
    out[3]=a.numRegs; out[4]=a.localSizeBytes;
#endif
    return 0;
}
