// dropped.c -- rolling Lasso, watchlist correction, weighting rules and Monte Carlo
// build: gcc -O3 -march=native -fopenmp -shared -fPIC -o libdropped.so dropped.c -lm
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>

/* ---------------- random numbers (xoshiro256++) ---------------- */
typedef struct { uint64_t s[4]; double spare; int has; } rng_t;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t splitmix(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void rng_seed(rng_t*r,uint64_t seed){uint64_t x=seed;for(int i=0;i<4;i++)r->s[i]=splitmix(&x);r->has=0;}
static inline uint64_t rng_next(rng_t*r){uint64_t*s=r->s,res=rotl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static inline double runif(rng_t*r){return ((rng_next(r)>>11)+0.5)*(1.0/9007199254740992.0);}
static inline double rnorm(rng_t*r){ if(r->has){r->has=0;return r->spare;} double u,v,s;do{u=2*runif(r)-1;v=2*runif(r)-1;s=u*u+v*v;}while(s>=1||s==0);double m=sqrt(-2*log(s)/s);r->spare=v*m;r->has=1;return u*m;}
static double rgamma1(rng_t*r,double a){ /* a>=1, Marsaglia-Tsang */ double d=a-1.0/3,c=1/sqrt(9*d);for(;;){double x,v;do{x=rnorm(r);v=1+c*x;}while(v<=0);v=v*v*v;double u=runif(r);if(log(u)<.5*x*x+d-d*v+d*log(v))return d*v;}}
/* standardized innovations: 0 normal, 1 Student t5, 2 left-skewed (shifted gamma, skew -1), 3 left-skewed with t-type mixing */
static double rinnov(rng_t*r,int kind){
  if(kind==0) return rnorm(r);
  if(kind==1){ double nu=5; double w=2*rgamma1(r,nu/2); return rnorm(r)/sqrt(w/nu)*sqrt((nu-2)/nu); }
  double k=4; double g=-(rgamma1(r,k)-k)/sqrt(k);
  if(kind==2) return g;
  double nu=6; double w=2*rgamma1(r,nu/2); return g/sqrt(w/nu)*sqrt((nu-2)/nu);
}

/* ---------------- Lasso path by covariance-updating coordinate descent ---------------- */
static inline double soft(double z,double l){return z>l?z-l:(z<-l?z+l:0);}
typedef struct { int n,p; double *Z,*b,*mu,*sd,*u,*c,*g,*beta,*G; char *have; int *act; } work_t;
static work_t* wk_new(int n,int p){work_t*w=calloc(1,sizeof(work_t));w->n=n;w->p=p;w->Z=malloc(sizeof(double)*n*p);w->b=malloc(sizeof(double)*n);w->mu=malloc(sizeof(double)*p);w->sd=malloc(sizeof(double)*p);w->u=malloc(sizeof(double)*p);w->c=malloc(sizeof(double)*p);w->g=malloc(sizeof(double)*p);w->beta=malloc(sizeof(double)*p);w->G=malloc(sizeof(double)*(size_t)p*p);w->have=malloc(p);w->act=malloc(sizeof(int)*p);return w;}
static void wk_free(work_t*w){free(w->Z);free(w->b);free(w->mu);free(w->sd);free(w->u);free(w->c);free(w->g);free(w->beta);free(w->G);free(w->have);free(w->act);free(w);}
static void gram_col(work_t*w,int j){ if(w->have[j])return; int n=w->n,p=w->p;const double*zj=w->Z+(size_t)j*n;double*gj=w->G+(size_t)j*p;for(int k=0;k<p;k++){const double*zk=w->Z+(size_t)k*n;double s=0;for(int i=0;i<n;i++)s+=zj[i]*zk[i];gj[k]=s/n;}w->have[j]=1;}
static void cd_solve(work_t*w,double lam){ int p=w->p;double*g=w->g,*beta=w->beta;
  for(int outer=0;outer<10000;outer++){
    double md=0;int na=0;
    for(int j=0;j<p;j++){ if(w->sd[j]<=0)continue; double old=beta[j],nw=soft(g[j]+old,lam); if(nw!=old){gram_col(w,j);double d=nw-old;const double*gj=w->G+(size_t)j*p;for(int k=0;k<p;k++)g[k]-=d*gj[k];beta[j]=nw;if(fabs(d)>md)md=fabs(d);} if(beta[j]!=0)w->act[na++]=j; }
    if(md<1e-11)return;
    for(int it=0;it<100000;it++){ double m2=0;for(int a=0;a<na;a++){int j=w->act[a];double old=beta[j],nw=soft(g[j]+old,lam);if(nw!=old){double d=nw-old;gram_col(w,j);const double*gj=w->G+(size_t)j*p;for(int k=0;k<p;k++)g[k]-=d*gj[k];beta[j]=nw;if(fabs(d)>m2)m2=fabs(d);}} if(m2<1e-12)break;}
  } }
static int chol_solve(int m,double*A,double*x){ for(int i=0;i<m;i++){for(int j=0;j<=i;j++){double s=A[i*m+j];for(int k=0;k<j;k++)s-=A[i*m+k]*A[j*m+k];if(i==j){if(s<=0)return 1;A[i*m+i]=sqrt(s);}else A[i*m+j]=s/A[j*m+j];}}
  for(int i=0;i<m;i++){double s=x[i];for(int k=0;k<i;k++)s-=A[i*m+k]*x[k];x[i]=s/A[i*m+i];} for(int i=m-1;i>=0;i--){double s=x[i];for(int k=i+1;k<m;k++)s-=A[k*m+i]*x[k];x[i]=s/A[i*m+i];} return 0;}

/* X[t*p+j]: predictor known at end of month t.  y[t]: return in month t.
   Forecast of y[t] trains on (X[s-1],y[s]), s=t-n..t-1, and predicts with X[t-1].
   A predictor is eligible in month t if it is observed on all n+1 dates and varies in training; missing values are NaN.
   lam ascending. Outputs are length T (NaN / -1 before they exist). */
static double INJECT=0; /* theta: adds theta*q[t] to y[t] in place once q[t] is known, so that later windows see the changed outcome */
void set_inject(double th){INJECT=th;}
int pipeline(int T,int p,const double*X,const double*y,int n,int nl,const double*lam,int cvw,int watch,double ridge,
             double*pred,double*mean,int*choice,double*B,double*q,int*nS,int*nW,double*lmax,double*sy_out,double*kkt){
  work_t*w=wk_new(n,p); int first=n+1; int*last=malloc(sizeof(int)*p);for(int j=0;j<p;j++)last[j]=-1000000;
  double*bchosen=malloc(sizeof(double)*p),*gchosen=malloc(sizeof(double)*p); int*W=malloc(sizeof(int)*p);
  double*A=malloc(sizeof(double)*(size_t)p*p),*rhs=malloc(sizeof(double)*p);
  for(int t=0;t<T;t++){mean[t]=NAN;B[t]=NAN;q[t]=NAN;choice[t]=-1;nS[t]=-1;nW[t]=-1;lmax[t]=NAN;sy_out[t]=NAN;kkt[t]=NAN;for(int l=0;l<nl;l++)pred[t*nl+l]=NAN;}
  for(int t=first;t<T;t++){
    double yb=0;for(int i=0;i<n;i++)yb+=y[t-n+i];yb/=n;double sv=0;for(int i=0;i<n;i++){double d=y[t-n+i]-yb;sv+=d*d;}double sy=sqrt(sv/n);
    for(int i=0;i<n;i++)w->b[i]=(y[t-n+i]-yb)/sy;
    double lm=0;
    for(int j=0;j<p;j++){double m=0;for(int i=0;i<n;i++)m+=X[(size_t)(t-n-1+i)*p+j];m/=n;double v=0;for(int i=0;i<n;i++){double d=X[(size_t)(t-n-1+i)*p+j]-m;v+=d*d;}double sd=sqrt(v/n),xl=X[(size_t)(t-1)*p+j];
      w->mu[j]=m;w->sd[j]=(sd>1e-12&&isfinite(xl))?sd:0;double*z=w->Z+(size_t)j*n;double c=0;if(w->sd[j]>0){for(int i=0;i<n;i++){z[i]=(X[(size_t)(t-n-1+i)*p+j]-m)/sd;c+=z[i]*w->b[i];}w->u[j]=(xl-m)/sd;}else{for(int i=0;i<n;i++)z[i]=0;w->u[j]=0;}
      w->c[j]=c/n;if(fabs(w->c[j])>lm)lm=fabs(w->c[j]);}
    memcpy(w->g,w->c,sizeof(double)*p);memset(w->beta,0,sizeof(double)*p);memset(w->have,0,p);
    mean[t]=yb;lmax[t]=lm;sy_out[t]=sy;
    int ch=-1; if(t-cvw>=first){double best=INFINITY;for(int l=nl-1;l>=0;l--){double s=0;for(int i=t-cvw;i<t;i++){double d=y[i]-pred[i*nl+l];s+=d*d;}if(s<best){best=s;ch=l;}}}
    for(int l=nl-1;l>=0;l--){ cd_solve(w,lam[l]); double f=0;for(int j=0;j<p;j++)if(w->beta[j]!=0)f+=w->beta[j]*w->u[j]; pred[t*nl+l]=yb+sy*f; if(l==ch){memcpy(bchosen,w->beta,sizeof(double)*p);memcpy(gchosen,w->g,sizeof(double)*p);} }
    if(ch>=0){ choice[t]=ch;B[t]=pred[t*nl+ch];int ns=0,nw=0;double mk=0;
      for(int j=0;j<p;j++){int in=fabs(bchosen[j]*sy)>1e-8; if(in)ns++; else {if(w->sd[j]>0&&last[j]>=t-watch)W[nw++]=j;}}
      nS[t]=ns;nW[t]=nw;q[t]=0;
      if(nw>0){ for(int a=0;a<nw;a++){rhs[a]=n*sy*gchosen[W[a]]; double k=fabs(gchosen[W[a]])/lam[ch]; if(k>mk)mk=k; gram_col(w,W[a]);for(int c=0;c<nw;c++)A[a*nw+c]=n*w->G[(size_t)W[a]*p+W[c]]+(a==c?ridge:0);} chol_solve(nw,A,rhs);double s=0;for(int a=0;a<nw;a++)s+=rhs[a]*w->u[W[a]];q[t]=s;kkt[t]=mk;}
      for(int j=0;j<p;j++)if(fabs(bchosen[j]*sy)>1e-8)last[j]=t;
      if(INJECT!=0)((double*)y)[t]+=INJECT*q[t]; }
  }
  wk_free(w);free(last);free(bchosen);free(gchosen);free(W);free(A);free(rhs);return 0;}

/* ---------------- weighting rules ----------------
   e[t]=y-B, q[t], s2[t] (120-month variance), v2[t] (12-month variance), all known before month t except e[t].
   rules: 0 half, 1 full, 2 rolling 60, 3 state rule (revision 3), 4 low volatility half,
          5 skeptical shrinkage (prior N(0,s0^2), all history), 6 state rule with the skeptical ridge,
          7 evidence-gated weight (lower confidence bound, both ledgers), 8 symmetric ledger only, 9 variance ledger only  */
#define NR 10
#define NTAU 41
#define NG 4
static const double GG[NG]={0.125,0.25,0.5,1.0};
static inline double lse4(const double*a){double m=a[0];for(int k=1;k<NG;k++)if(a[k]>m)m=a[k];double s=0;for(int k=0;k<NG;k++)s+=exp(a[k]-m);return m+log(s/NG);}
/* open[r]: first index at which ledger r (0 both,1 sym,2 var) rejects theta<=0 ; open[3+r] same for theta<=1/2 ; info at opening in oinfo.
   Every one-step factor decreases in tau, so no ledger at tau>0 can cross before the one at tau=0 does.
   The grid is therefore filled in only once the ledger at tau=0 has crossed. */
typedef struct { double L[NTAU][NG]; double mx[NTAU]; int full; } led_t;
static inline double stepS(double u){return M_LN2-log1p(exp(-2*u));}
static inline double stepV(double u){return u>=-1?log(1+u+u*u/2):-M_LN2;}
static void led_add(led_t*S,int var,int a0,int a1,double q,double e,double sg2,double cvar){
  double iota=q*q/sg2,pen[NG]; if(var)for(int k=0;k<NG;k++)pen[k]=log1p(cvar*GG[k]*GG[k]*iota/2);
  for(int a=a0;a<a1;a++){ double tau=a/(double)(NTAU-1),z=q*(e-tau*q)/sg2; for(int k=0;k<NG;k++){double u=GG[k]*z; S->L[a][k]+=var?stepV(u)-pen[k]:stepS(u);} double x=lse4(S->L[a]); if(x>S->mx[a])S->mx[a]=x; } }
static int STOP_AFTER=0; /* 0: keep every ledger running; 1 / 2: leave once the ledgers for theta<=0 / theta<=1/2 have opened (information runs only) */
void set_stop(int k){STOP_AFTER=k;}
int rules(int T,int t0,const double*e,const double*q,const double*s2,const double*v2,double alpha,double s0,double cvar,
          double*W,double*logE0,double*ell,int*open,double*oinfo){
  double thr=log(1/alpha); led_t*LD=calloc(2,sizeof(led_t)); int hh=(NTAU-1)/2;
  for(int k=0;k<6;k++){open[k]=-1;oinfo[k]=NAN;}
  double *gain=malloc(sizeof(double)*T),*h=malloc(sizeof(double)*3*T),*sgv=malloc(sizeof(double)*T); int*act=malloc(sizeof(int)*T),na=0;
  for(int t=0;t<T;t++){gain[t]=(2*e[t]*q[t]-q[t]*q[t])/s2[t];sgv[t]=s2[t]>v2[t]?s2[t]:v2[t];}
  for(int t=0;t<T;t++){ double sg=0;for(int i=t-12;i<t;i++)if(i>=0)sg+=gain[i]; h[3*t]=log(v2[t]/s2[t]); h[3*t+1]=4*fabs(q[t])/sqrt(s2[t]); h[3*t+2]=2.0/12*sg; }
  double SS=0,II=0,info=0;
  for(int t=0;t<T;t++){
    double lv[2]={0,0}; for(int L=0;L<2;L++) if(LD[L].full) for(int a=NTAU-1;a>=0;a--) if(LD[L].mx[a]>=thr){lv[L]=a/(double)(NTAU-1);break;}
    double lS=lv[0],lV=lv[1],l0=lS<lV?lS:lV; ell[t]=l0; double w[NR]={0};
    if(q[t]!=0 && t>=t0){
      w[0]=.5;w[1]=1; double n1=0,d1=0,n2=0,d2=0;
      for(int j=na-1;j>=0&&act[j]>=t-60;j--){ int i=act[j]; n1+=e[i]*q[i];d1+=q[i]*q[i]; double dh=0;for(int k=0;k<3;k++){double d=h[3*t+k]-h[3*i+k];dh+=d*d;} double a=exp(-M_LN2*(t-1-i)/24.0-dh/2);n2+=a*e[i]*q[i];d2+=a*q[i]*q[i];}
      double x; x=d1>0?n1/d1:0;w[2]=x<0?0:(x>1?1:x); x=n2/(d2+.05*s2[t]);w[3]=x<0?0:(x>1?1:x); w[4]=v2[t]<=s2[t]?.5:0; x=SS/(II+1/(s0*s0));w[5]=x<0?0:(x>1?1:x); x=n2/(d2+s2[t]/(s0*s0));w[6]=x<0?0:(x>1?1:x);
      w[7]=l0;w[8]=lS;w[9]=lV; }
    for(int r=0;r<NR;r++)W[r*T+t]=w[r];
    if(q[t]!=0){ act[na++]=t; double iota=q[t]*q[t]/sgv[t]; info+=iota; SS+=e[t]*q[t]/sgv[t];II+=iota;
      for(int L=0;L<2;L++){ led_t*S=LD+L; led_add(S,L,0,S->full?NTAU:1,q[t],e[t],sgv[t],cvar);
        if(!S->full&&S->mx[0]>=thr){ for(int j=0;j<na;j++){int i=act[j];led_add(S,L,1,NTAU,q[i],e[i],sgv[i],cvar);} S->full=1; } }
      int c[6]={LD[0].mx[0]>=thr&&LD[1].mx[0]>=thr,LD[0].mx[0]>=thr,LD[1].mx[0]>=thr,LD[0].mx[hh]>=thr&&LD[1].mx[hh]>=thr,LD[0].mx[hh]>=thr,LD[1].mx[hh]>=thr};
      for(int k=0;k<6;k++)if(open[k]<0&&c[k]){open[k]=t;oinfo[k]=info;} }
    logE0[2*t]=lse4(LD[0].L[0]);logE0[2*t+1]=lse4(LD[1].L[0]);
    if(STOP_AFTER){int b=STOP_AFTER==1?0:3; if(open[b]>=0&&open[b+1]>=0&&open[b+2]>=0)break;}
  }
  free(LD);free(gain);free(h);free(sgv);free(act);return 0;}

/* A conventional one-sided test that is consulted every month: first month, after at least m informative ones, in which sum z / sqrt(sum z^2) exceeds crit (-1: never). */
int first_t(int T,const double*e,const double*q,const double*s2,const double*v2,double tau,int m,double crit){
  double A=0,B=0;int n=0;for(int t=0;t<T;t++)if(q[t]!=0){double sg=s2[t]>v2[t]?s2[t]:v2[t],z=q[t]*(e[t]-tau*q[t])/sg;A+=z;B+=z*z;n++;if(n>=m&&A>crit*sqrt(B))return t;} return -1;}
static int*NAIVE=NULL;static double NCRIT=0; /* if set, mc_reduced stores first_t for tau = 0 and 1/2 of every path */
void set_naive(int*p,double crit){NAIVE=p;NCRIT=crit;}

/* ---------------- trailing variances ---------------- */
static double tvar(const double*y,int t,int m){double s=0;for(int i=t-m;i<t;i++)s+=y[i];s/=m;double v=0;for(int i=t-m;i<t;i++){double d=y[i]-s;v+=d*d;}return v/m;}

/* ---------------- Monte Carlo A: reduced form ----------------
   par: [0] T scored, [1] warm-up, [2] p(list), [3] mean run, [4] E q^2 on list dates, [5] log-sd of |q|, [6] sigma^2,
        [7] garch a, [8] garch b, [9] innovation kind, [10] theta first regime, [11] theta second regime, [12] months in first regime,
        [13] sign persistence (1: same sign within a run; 0: fresh sign each month) , [14] alpha, [15] cvar, [16] pooled markets M, [17] cross-market correlation
   out per replication: risk[NR], realized[NR], open[6], oinfo[6], estimated info, true info, theta-hat, z at end */
int mc_reduced(int R,uint64_t seed,const double*par,double s0,double*risk,double*real,int*opn,double*oinf,double*tinf,double*tot){
  int Ts=(int)par[0],wu=(int)par[1],T=wu+Ts,pre=120; double pon=par[2],Lr=par[3],q2=par[4],lsd=par[5],sig2=par[6],ga=par[7],gb=par[8];int kind=(int)par[9];
  double th1=par[10],th2=par[11];int sw=(int)par[12];int persist=(int)par[13];double alpha=par[14],cvar=par[15];
  double poff=1/Lr,ponr=pon/((1-pon)*Lr); if(ponr>1)ponr=1; double c0=sqrt(q2)*exp(-lsd*lsd);
  #pragma omp parallel for schedule(dynamic,8)
  for(int r=0;r<R;r++){ rng_t g;rng_seed(&g,seed+7919ULL*(uint64_t)r); int N=pre+T;
    double*xi=malloc(sizeof(double)*N),*hv=malloc(sizeof(double)*N),*q=calloc(N,sizeof(double)),*e=malloc(sizeof(double)*N),*s2=malloc(sizeof(double)*N),*v2=malloc(sizeof(double)*N),*th=calloc(N,sizeof(double));
    double h=sig2;for(int b=0;b<200;b++){double x=sqrt(h)*rinnov(&g,kind);h=sig2*(1-ga-gb)+ga*x*x+gb*h;}
    int on=runif(&g)<pon;double sgn=runif(&g)<.5?-1:1,z=rnorm(&g);
    for(int t=0;t<N;t++){ hv[t]=h;xi[t]=sqrt(h)*rinnov(&g,kind);h=sig2*(1-ga-gb)+ga*xi[t]*xi[t]+gb*h;
      if(t>=pre){ if(on){if(runif(&g)<poff)on=0;}else if(runif(&g)<ponr){on=1;sgn=runif(&g)<.5?-1:1;} z=.7*z+sqrt(1-.49)*rnorm(&g); double ss=persist?sgn:(runif(&g)<.5?-1:1); q[t]=on?ss*c0*exp(lsd*z):0; th[t]=(t-pre-wu<sw)?th1:th2; }
      e[t]=th[t]*q[t]+xi[t]; if(t>=pre){s2[t]=tvar(e,t,120);v2[t]=tvar(e,t,12);} }
    double*W=malloc(sizeof(double)*NR*T),*lE=malloc(sizeof(double)*2*T),*el=malloc(sizeof(double)*T);
    rules(T,wu,e+pre,q+pre,s2+pre,v2+pre,alpha,s0,cvar,W,lE,el,opn+6*(size_t)r,oinf+6*(size_t)r);
    if(NAIVE)for(int k=0;k<2;k++)NAIVE[2*(size_t)r+k]=first_t(T,e+pre,q+pre,s2+pre,v2+pre,.5*k,24,NCRIT);
    double Ih=0,It=0,S=0,J=0; for(int k=0;k<NR;k++){double a=0,b=0;for(int t=wu;t<T;t++){double qq=q[pre+t],w=W[k*T+t];a+=qq*qq*(w*w-2*w*th[pre+t]);b+=w*w*qq*qq-2*w*e[pre+t]*qq;}risk[(size_t)r*NR+k]=a/Ts;real[(size_t)r*NR+k]=b/Ts;}
    for(int t=0;t<T;t++){double qq=q[pre+t],sg=s2[pre+t]>v2[pre+t]?s2[pre+t]:v2[pre+t];Ih+=qq*qq/sg;It+=qq*qq/hv[pre+t];S+=qq*e[pre+t]/sg;J+=qq*qq;}
    for(int k=0;k<6;k++){int o=opn[6*(size_t)r+k];double x=0;if(o>=0)for(int t=0;t<=o;t++)x+=q[pre+t]*q[pre+t]/hv[pre+t];else x=NAN;tinf[6*(size_t)r+k]=x;}
    tot[4*(size_t)r]=Ih;tot[4*(size_t)r+1]=It;tot[4*(size_t)r+2]=Ih>0?S/Ih:NAN;tot[4*(size_t)r+3]=J/T;
    free(xi);free(hv);free(q);free(e);free(s2);free(v2);free(th);free(W);free(lE);free(el);
  } return 0;}

/* ---------------- Monte Carlo B: the whole procedure, from simulated predictors to weights ----------------
   par: [0] T scored,[1] p,[2] K active,[3] total monthly R2,[4] mean regime length,[5] sigma^2,[6] garch a,[7] garch b,[8] kind,[9] alpha,[10] number of factors,[11] loading sd
   if yreal!=NULL the outcome is that fixed series (length Ty) and the predictors are pure noise
   out per replication (24 numbers) and rule risks */
int mc_pipeline(int R,uint64_t seed,const double*par,const double*lam,int nl,double s0,const double*yreal,int Ty,double*stat,double*risk,double*real,int*opn){
  int Ts=(int)par[0],p=(int)par[1],K=(int)par[2];double R2=par[3],D=par[4],sig2=par[5],ga=par[6],gb=par[7];int kind=(int)par[8];double alpha=par[9];int nf=(int)par[10];double ls=par[11];
  int n=120,cvw=60,wu=78,T=1+n+cvw+wu+Ts; if(yreal){T=Ty;Ts=T-(1+n+cvw+wu);}
  #pragma omp parallel for schedule(dynamic,1)
  for(int r=0;r<R;r++){ rng_t g;rng_seed(&g,seed+104729ULL*(uint64_t)r);
    double*X=malloc(sizeof(double)*(size_t)T*p),*y=malloc(sizeof(double)*T),*m=calloc(T,sizeof(double)),*Lo=malloc(sizeof(double)*p*nf),*id=malloc(sizeof(double)*p); int*jk=malloc(sizeof(int)*(K+1));double*rk=malloc(sizeof(double)*(K+1));
    for(int j=0;j<p;j++){double c=0;for(int f=0;f<nf;f++){Lo[j*nf+f]=ls*rnorm(&g);c+=Lo[j*nf+f]*Lo[j*nf+f];} if(c>.9){double s=sqrt(.9/c);for(int f=0;f<nf;f++)Lo[j*nf+f]*=s;c=.9;} id[j]=sqrt(1-c);}
    double sg=sqrt(sig2); for(int k=0;k<K;k++){jk[k]=(int)(runif(&g)*p);rk[k]=(runif(&g)<.5?-1:1)*sqrt(R2/K);}
    double h=1;for(int b=0;b<200;b++){double x=sqrt(h)*rinnov(&g,kind);h=(1-ga-gb)+ga*x*x+gb*h;}
    double f[16]; double sn=sqrt(1-R2),fprev=0; /* K=0: the signal is the first common factor instead of single predictors */
    for(int t=0;t<T;t++){ double fl=fprev; for(int a=0;a<nf;a++)f[a]=rnorm(&g); fprev=f[0]; for(int j=0;j<p;j++){double v=id[j]*rnorm(&g);for(int a=0;a<nf;a++)v+=Lo[j*nf+a]*f[a];X[(size_t)t*p+j]=v;}
      if(yreal){y[t]=yreal[t];continue;}
      double mt=.5; if(t>0){ if(K==0)mt+=sg*sqrt(R2)*fl; for(int k=0;k<K;k++)mt+=sg*rk[k]*X[(size_t)(t-1)*p+jk[k]]; } m[t]=mt; double x=sqrt(h)*rinnov(&g,kind);h=(1-ga-gb)+ga*x*x+gb*h; y[t]=mt+sg*sn*x;
      for(int k=0;k<K;k++)if(runif(&g)<1/D){jk[k]=(int)(runif(&g)*p);rk[k]=(runif(&g)<.5?-1:1)*sqrt(R2/K);} }
    double*pred=malloc(sizeof(double)*T*nl),*mean=malloc(sizeof(double)*T),*B=malloc(sizeof(double)*T),*q=malloc(sizeof(double)*T),*lm=malloc(sizeof(double)*T),*sy=malloc(sizeof(double)*T),*kk=malloc(sizeof(double)*T);int*ch=malloc(sizeof(int)*T),*nS=malloc(sizeof(int)*T),*nW=malloc(sizeof(int)*T);
    pipeline(T,p,X,y,n,nl,lam,cvw,6,12.0,pred,mean,ch,B,q,nS,nW,lm,sy,kk);
    int a0=1+n+cvw,Tw=T-a0;double*e=malloc(sizeof(double)*Tw),*qq=malloc(sizeof(double)*Tw),*s2=malloc(sizeof(double)*Tw),*v2=malloc(sizeof(double)*Tw),*W=malloc(sizeof(double)*NR*Tw),*lE=malloc(sizeof(double)*2*Tw),*el=malloc(sizeof(double)*Tw);double oi[6];
    for(int t=0;t<Tw;t++){e[t]=y[a0+t]-B[a0+t];qq[t]=q[a0+t];s2[t]=tvar(y,a0+t,120);v2[t]=tvar(y,a0+t,12);}
    rules(Tw,wu,e,qq,s2,v2,alpha,s0,1.0,W,lE,el,opn+6*(size_t)r,oi);
    double*S=stat+24*(size_t)r;for(int k=0;k<24;k++)S[k]=0;
    for(int t=wu;t<Tw;t++){int u=a0+t;double mu=m[u]-B[u],qv=qq[t]; S[0]+=nW[u]>0;S[1]+=nS[u]==0;S[2]+=qv*qv;S[3]+=mu*qv;S[4]+=qv!=0?mu*mu:0;S[5]+=e[t]*qv;S[6]+=e[t]*e[t];S[7]+=(y[u]-mean[u])*(y[u]-mean[u]);S[8]+=mu*mu;S[9]+=(m[u]-mean[u])*(m[u]-mean[u]);S[10]+=qv!=0?qv*qv/s2[t]:0;S[11]+=nW[u];S[12]+=qv!=0?s2[t]:0;S[13]+=nS[u];S[14]+=lm[u];double sgm=s2[t]>v2[t]?s2[t]:v2[t];S[15]+=qv*qv/sgm;S[16]+=kk[u]>0?kk[u]:0;S[17]+=e[t]*qv/sgm;S[18]+=qv!=0?e[t]*e[t]:0;S[19]+=lam[ch[u]];}
    S[20]=lE[2*(Tw-1)];S[21]=lE[2*(Tw-1)+1];S[22]=el[Tw-1];S[23]=Ts;
    for(int k=0;k<NR;k++){double a=0,b=0;for(int t=wu;t<Tw;t++){int u=a0+t;double mu=m[u]-B[u],w=W[k*Tw+t],qv=qq[t];a+=w*w*qv*qv-2*w*mu*qv;b+=w*w*qv*qv-2*w*e[t]*qv;}risk[(size_t)r*NR+k]=a/Ts;real[(size_t)r*NR+k]=b/Ts;}
    free(X);free(y);free(m);free(Lo);free(id);free(jk);free(rk);free(pred);free(mean);free(B);free(q);free(lm);free(sy);free(kk);free(ch);free(nS);free(nW);free(e);free(qq);free(s2);free(v2);free(W);free(lE);free(el);
  } return 0;}
