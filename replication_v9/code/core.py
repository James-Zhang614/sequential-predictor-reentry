"""ctypes wrappers around dropped.c, shared by every experiment."""
import ctypes as ct, math, os, subprocess
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SO, SRC = os.path.join(HERE, "libdropped.so"), os.path.join(HERE, "dropped.c")
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(SRC):
    subprocess.run(["gcc","-O3","-march=native","-fopenmp","-shared","-fPIC","-o",SO,SRC,"-lm"],check=True)
L = ct.CDLL(SO); L.set_stop.argtypes = [ct.c_int]; L.set_inject.argtypes = [ct.c_double]
dp = np.ctypeslib.ndpointer(np.float64, flags="C"); ip = np.ctypeslib.ndpointer(np.int32, flags="C")
L.pipeline.argtypes = [ct.c_int,ct.c_int,dp,dp,ct.c_int,ct.c_int,dp,ct.c_int,ct.c_int,ct.c_double,dp,dp,ip,dp,dp,ip,ip,dp,dp,dp]
L.rules.argtypes = [ct.c_int,ct.c_int,dp,dp,dp,dp,ct.c_double,ct.c_double,ct.c_double,dp,dp,dp,ip,dp]
L.mc_reduced.argtypes = [ct.c_int,ct.c_uint64,dp,ct.c_double,dp,dp,ip,dp,dp,dp]; L.first_t.argtypes = [ct.c_int,dp,dp,dp,dp,ct.c_double,ct.c_int,ct.c_double]; L.set_naive.argtypes = [ct.c_void_p,ct.c_double]
L.mc_pipeline.argtypes = [ct.c_int,ct.c_uint64,dp,dp,ct.c_int,ct.c_double,ct.c_void_p,ct.c_int,dp,dp,dp,ip]
LAM = np.array([.06,.10,.16,.22,.30]); S0 = 1/1.645
RULES = ["half","full","rolling","state_v3","lowvol","skeptical","state_skeptical","gate","gate_sym","gate_var"]

def pipeline(X, y, lam=LAM, n=120, cvw=60, watch=6, ridge=12., inject=0.):
    """Rolling Lasso with rolling-origin CV and the watchlist correction. X[t] is known when y[t+1] is forecast.
    inject=theta makes the correction useful by construction: y[t] becomes y[t] + theta*q[t], and later windows see that outcome."""
    T, p = X.shape; nl = len(lam); X = np.ascontiguousarray(X, float); y = np.array(y, float, order="C", copy=True)
    o = dict(pred=np.zeros((T,nl)),mean=np.zeros(T),choice=np.zeros(T,np.int32),B=np.zeros(T),q=np.zeros(T),nS=np.zeros(T,np.int32),
             nW=np.zeros(T,np.int32),lmax=np.zeros(T),sy=np.zeros(T),kkt=np.zeros(T))
    L.set_inject(inject)
    try: L.pipeline(T,p,X,y,n,nl,np.ascontiguousarray(lam,float),cvw,watch,ridge,*[o[k] for k in ("pred","mean","choice","B","q","nS","nW","lmax","sy","kkt")])
    finally: L.set_inject(0.)
    o["y"] = y; return o

def run_rules(e, q, s2, v2, t0, alpha=.05, s0=S0, cvar=1.):
    T = len(e); W = np.zeros((10,T)); lE = np.zeros((T,2)); ell = np.zeros(T); op = np.zeros(6,np.int32); oi = np.zeros(6)
    f = lambda a: np.ascontiguousarray(a, float)
    L.rules(T,t0,f(e),f(q),f(s2),f(v2),alpha,s0,cvar,W,lE,ell,op,oi)
    return W, lE, ell, op, oi

def first_t(e, q, v, tau=0., m=24, crit=1.6448536269514722):
    """a conventional one-sided 5% test on the same evidence, consulted every month: first index at which it approves, -1 if never"""
    f = lambda a: np.ascontiguousarray(a, float); return L.first_t(len(e), f(e), f(q), f(v), f(v), tau, m, crit)

def mc_reduced(R, seed=1, T=312, warm=0, p=.144, run=7.5, q2=2.344, lsd=.5, sig2=21.7, ga=0., gb=0., kind=0, th1=0., th2=None, sw=10**6, persist=1, alpha=.05, cvar=1., s0=S0, naive=None):
    """naive=critical value also records when a conventional test, consulted every month, approves (tau = 0 and 1/2)"""
    par = np.array([T,warm,p,run,q2,lsd,sig2,ga,gb,kind,th1,th1 if th2 is None else th2,sw,persist,alpha,cvar], float)
    o = dict(risk=np.zeros((R,10)),real=np.zeros((R,10)),open=np.zeros((R,6),np.int32),oinfo=np.zeros((R,6)),tinfo=np.zeros((R,6)),tot=np.zeros((R,4)))
    if naive is not None: o["naive"] = np.zeros((R,2),np.int32); L.set_naive(o["naive"].ctypes.data_as(ct.c_void_p),naive)
    try: L.mc_reduced(R,seed,par,s0,o["risk"],o["real"],o["open"],o["oinfo"],o["tinfo"],o["tot"])
    finally: L.set_naive(None,0.)
    return o

def mc_pipeline(R, seed=1, T=312, p=150, K=1, R2=0., D=1e9, sig2=20., ga=.08, gb=.90, kind=1, alpha=.05, nf=3, ls=.3, lam=LAM, s0=S0, yreal=None):
    par = np.array([T,p,K,R2,D,sig2,ga,gb,kind,alpha,nf,ls], float)
    o = dict(stat=np.zeros((R,24)),risk=np.zeros((R,10)),real=np.zeros((R,10)),open=np.zeros((R,6),np.int32)); yp=None; Ty=0
    if yreal is not None: yreal=np.ascontiguousarray(yreal,float); yp=yreal.ctypes.data_as(ct.c_void_p); Ty=len(yreal)
    L.mc_pipeline(R,seed,par,np.ascontiguousarray(lam,float),len(lam),s0,yp,Ty,o["stat"],o["risk"],o["real"],o["open"]); return o

def tv(y, m): return pd.Series(y).rolling(m).var(ddof=0).shift(1).to_numpy()
