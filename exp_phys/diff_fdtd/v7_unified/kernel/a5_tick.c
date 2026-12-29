/* FP64 hot path called from AcousticState.block. The fold DAG precedes
 * this source in the compilation unit. Arrays belong to a single block.
 * Parent and leaf-first order come from Topology, including the reservoir. */
#include <stddef.h>
enum { MAX_N=88 };
static const double H=1./96000., rho=.00114, mu=.000186, closed=.0002;

typedef struct {
    int n, sub, stabilized, hop, start;
    const int *parent, *order;
    const double *degree, *area, *dx, *minimum, *cap, *diagonal, *frames;
    double *g, *R, *forward, *backward, *t, *Z, *history, *lastL;
    unsigned char *live;
    double *state, *aperture, *tape, *stats;
    double duct, slit;
} Block;

/* Pressure is at time n. Both the fold and the signed momentum balance
 * see this same drop. A change in Ag is effective BEFORE the half kick. */
int begin_tick(Block *b, int i, const double *p) {
    const int sub=b->sub, k=i*b->n;
    double *s=b->state, out[NS+1];
    const double *frame=b->frames+((b->start+i)/b->hop)*NF;
    for (int j=0;j<NF;++j) s[NS+j]=frame[j];
    s[NX-1]=p[sub]-p[0];
    if (b->tape)
        for(int j=0;j<NX;++j) b->tape[i*NX+j]=s[j];
    fold(s,out,NULL,NULL);
    for (int j=0;j<NS;++j) {
        if (!isfinite(out[j])) return 1;
        s[j]=out[j];
    }
    double a=b->aperture[i]=out[NS];
    if (!(a>=0 && isfinite(a))) return 2;
    int live=(a>=closed && b->minimum[k]>=closed && b->minimum[k+sub]>=closed);
    b->live[k]=live;
    if (live) {
        const double l=b->area[k+sub], r=b->area[k];
        double L=rho*b->duct/a + .5*rho*(b->dx[k]/r+b->dx[k+sub]/l);
        b->g[k]=1./L;
        b->R[k]=12*mu*b->duct*(b->slit*b->slit)/(a*a*a);
        const double f=fmax(0.,1.-a/r), d=fmax(0.,1.-a/l);
        b->forward[k]=.5*rho*(.37+f*f)/(a*a);
        b->backward[k]=.5*rho*(.37+d*d)/(a*a);
    } else {
        /* A disconnected port has zero flow and zero parameter bars. */
        b->g[k]=b->R[k]=b->forward[k]=b->backward[k]=0.;
    }
    double L=live ? 1./b->g[k] : 1.;
    b->history[k]=fmin(*b->lastL,L)/H;
    *b->lastL=L;
    b->Z[k]=L/H+b->R[k];
    return 0;
}

static double smooth01(double x) {
    return x<=0 ? 0 : (x>=1 ? 1 : x*x*(3-2*x));
}

/* Same C1 shoulder, length test and explicit LDL certificate as stabilize().
 * An unsafe EXPLICIT certificate selects full correction. Those test pivots
 * are distinct from the actual SPD solve pivots below. */
static int stabilize(Block *b, int k, double *t) {
    const int n=b->n, *parent=b->parent;
    if (!b->stabilized) {
        for (int j=0;j<n;++j) t[j]=0;
        return 0;
    }
    const double *cap=b->cap+k;
    const double alpha=1.-(.93/.97)*(.93/.97);
    double x[MAX_N], d[MAX_N], budget_inv[MAX_N+1], safe=1.;
    int active=0;
    for (int j=0;j<n;++j) {
        x[j]=b->g[k+j]*(H*H/(4*.97*.97));
        budget_inv[j]=b->degree[j]/cap[j];
        if(safe>0) safe*=1.-smooth01((35000.*H/b->dx[k+j]-.93)/(.97-.93));
    }
    budget_inv[n]=0.;
    for (int j=0;j<n;++j) {
        double budget=1./(budget_inv[j]+budget_inv[parent[j]]);
        double delta=alpha*budget, z=x[j]-budget;
        double w=(z+delta)/(2*delta);
        t[j]=z>=delta ? z : (w>0 ? delta*w*w : 0.);
        active+=t[j]>0;
    }
    if (!active || !safe) return active;
    for (int j=0;j<n;++j) d[j]=cap[j]-x[j];
    for (int j=0;j<n;++j) if (parent[j]<n) d[parent[j]]-=x[j];
    for (int r=0;r<n && safe>0;++r) {
        int j=b->order[r];
        safe*=smooth01(d[j]/(.05*cap[j]));
        if (r<n-1 && safe>0) d[parent[j]]-=x[j]*x[j]/d[j];
    }
    for (int j=0;j<n;++j) t[j]*=1.-safe;
    return safe==1. ? 0 : active;
}

/* A4 full-tree leaf elimination, skipping zero links. Includes an isolated
 * diagonal divide path on either grid. The matrix is symmetric, so exactly
 * the same solver handles the pressure cotangent. */
static int ldl(int n, const int *parent, const int *order, const double *diag,
               const double *t, int active, double *rhs, double *least) {
    double d[MAX_N], a[MAX_N];
    if (!active) {
        for (int j=0;j<n;++j) {
            if (!(diag[j]>0 && isfinite(diag[j]))) return j+1;
            if (diag[j]<*least) *least=diag[j];
            rhs[j]/=diag[j];
        }
        return 0;
    }
    for (int j=0;j<n;++j) d[j]=diag[j]+t[j]/H;
    for (int j=0;j<n;++j) if (parent[j]<n) d[parent[j]]+=t[j]/H;
    for (int r=0;r<n;++r) {
        int j=order[r], p=parent[j];
        if (!(d[j]>0 && isfinite(d[j]))) return j+1;
        if (d[j]<*least) *least=d[j];
        rhs[j]/=d[j];
        if (p<n && t[j]>0) {
            double w=t[j]/H;
            a[j]=w/d[j];
            d[p]-=w*a[j];
            rhs[p]+=w*rhs[j];
        }
    }
    for (int r=n-2;r>=0;--r) {
        int j=order[r];
        if (t[j]>0) rhs[j]+=a[j]*rhs[parent[j]];
    }
    return 0;
}

int pressure_tick(Block *b, int i, const double *u, double *rhs) {
    int k=i*b->n;
    double *stats=b->stats, *t=b->t+k;
    for (int j=0;j<b->n;++j) {
        if (!isfinite(u[j])) return -1;
        if (fabs(u[j])>stats[0]) stats[0]=fabs(u[j]);
    }
    int active=stabilize(b,k,t);
    stats[1]+=active;
    stats[2]+=active>0;
    if (stats[3]<active) stats[3]=active;
    stats[4]+=t[0]>0;
    return ldl(b->n,b->parent,b->order,b->diagonal+k,t,active,rhs,stats+5);
}
