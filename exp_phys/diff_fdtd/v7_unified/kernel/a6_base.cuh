/* CUDA and single-warp serial harness share every physical operation. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if HOST
#define FN static inline
#define TABLE static const
#define SYNC() ((void)0)
#define FOR(i,n) for(int i=0;i<(n);++i)
#define API
#else
#include <cuda_runtime.h>
#define FN static __device__ __forceinline__
#define TABLE static __device__ const
#define SYNC() __syncwarp()
#define FOR(i,n) for(int i=lane;i<(n);i+=32)
#define API extern "C"
#endif
#if FP64
typedef double R;
#else
typedef float R;
#endif
enum { N=88, PO=36, TR=58, SUB=75, NS=21, NF=23, NP=25 };
#define FS ((R)96000)
#define H ((R)1/96000)
#define RHO ((R).00114)
#define CLOSED ((R).0002)
#define BULK (RHO*35000*35000)
#define ALPHA (1.-(.93/.97)*(.93/.97))
#define XT (H*H/(4.*.97*.97))
#define SQR(a) ((a)*(a))
/*LAYOUT*/
typedef struct { R d[96], rhs[96], w[160], a[160]; } SPD;
typedef char spd_size[sizeof(SPD)==512*sizeof(R)?1:-1];
typedef struct {
    State s;
    SPD m;
    R A[N], V[N], M[N], raw[N], dx[N], cap[N], g[N], inc[N], aux[N], tmp[N], motion[N];
    R f[NS], part[4], ag, drive[4], dest[2], safe;
} Work;
typedef struct {
    State b;
    R bp[N], da[N], dv[N], dm[N], dd[N], df[N], dc[N], dg[N], dl[N], dr[N], dk[N];
    R f[NS], ba;
} Reverse;
typedef struct { R path[3],bad,invalid,peak,minpivot,nu_bound; } Stats;
FN R smooth(R lo,R hi,R x) {
    R z=fmin(1.,fmax(0.,(x-lo)/(hi-lo)));
    return z*z*(3.-2.*z);
}
FN R ds(R lo,R hi,R x) {
    R z=fmin(1.,fmax(0.,(x-lo)/(hi-lo)));
    return 6.*z*(1.-z)/(hi-lo);
}
FN R product(int lane,R v) {
#if !HOST
    for(int k=16;k;k/=2) v*=__shfl_down_sync(0xffffffff,v,k);
    v=__shfl_sync(0xffffffff,v,0);
#endif
    return v;
}
FN R sum32(int lane,R v) {
#if !HOST
    for(int k=16;k;k/=2) v+=__shfl_down_sync(0xffffffff,v,k);
    v=__shfl_sync(0xffffffff,v,0);
#endif
    return v;
}
FN R max32(int lane,R v) {
#if !HOST
    for(int k=16;k;k/=2) v=fmax(v,__shfl_down_sync(0xffffffff,v,k));
    v=__shfl_sync(0xffffffff,v,0);
#endif
    return v;
}
FN void copy_plane(int lane,State *dst,const State *src) {
    FOR(i,sizeof(State)/sizeof(R)) ((R*)dst)[i]=((const R*)src)[i];
    SYNC();
}

