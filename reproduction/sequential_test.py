"""Equations 16–22. Keep the two first-passage events separate, in log space."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq

BETS=np.array([.125,.25,.5,1.])
GRID=np.arange(41)/40


def log_k(u):
    return np.log1p(.5*np.maximum(u,-1.)**2+np.maximum(u,-1.))


def log_s(u):
    return np.log(2.)-np.logaddexp(0.,-2*u)


def increments(score, info, c=1.5, damped=True):
    score,info=np.broadcast_arrays(score,info)
    g=BETS/(c+info[...,None]*BETS**2) if damped else BETS
    u=g*score[...,None]
    return np.stack((log_s(u),log_k(u)-np.log1p(.5*c*g*g*info[...,None])),axis=-2)


def evidence(x,b,v):
    if not (np.isfinite([x,b,v]).all() and v>=0 and b>=0):
        raise ValueError('Invalid target')
    if b==0 and x==0:
        return 0.,0.
    if v<=0:
        raise ValueError('Nonzero observation with no variance')
    return b*x/v,b*b/v


def first(a):
    hits=np.flatnonzero(a)
    return int(hits[0])+1 if len(hits) else None


def stays(a):
    return int(np.flatnonzero(~a)[-1])+2 if a[-1] and (~a).any() else (1 if a[-1] else None)


def audit(x,b,v,c=1.5,alpha=.05,centre=0.):
    """Single level-alpha ledger from the first month, as in Table 9."""
    info=np.divide(b*b,v,out=np.zeros_like(v),where=v>0)
    zx=np.divide(b*x,v,out=np.zeros_like(v),where=v>0)
    if np.any((v<=0)&((x!=0)|(b!=0))) or np.any(v<0) or np.any(b<0) or not np.isfinite([x,b,v]).all():
        raise ValueError('Invalid input for sequential test')
    # Direction + at 0 and reverse at 1/2 and 1/4.
    z=np.array([zx,.5*info-zx,.25*info-zx]).T
    inc=increments(z,info[:,None],c)
    cap=logsumexp(inc.cumsum(0),axis=-1)-np.log(len(BETS))
    crossed=np.maximum.accumulate(cap>=-np.log(alpha),axis=0).all(-1)
    g=b.cumsum()
    t0=np.flatnonzero(b>0)[0]
    lam=b[t0]/v[t0]*2.**(1-np.arange(8))
    def avg(sign):
        d=(log_k(sign*(x-centre*b)[:,None]*lam)-.5*c*v[:,None]*lam**2).cumsum(0)
        def test(tau):
            return logsumexp(d-sign*(tau-centre)*g[:,None]*lam,axis=1)-np.log(8/alpha)
        return test
    lo,hi=avg(1),avg(-1)
    def root(test):
        lim=1.
        while test(-lim)[-1]*test(lim)[-1]>0:
            lim*=2
            if lim>1e9:
                raise ArithmeticError('No finite bracket')
        return brentq(lambda t:test(t)[-1],-lim,lim)
    theta=x.sum()/g[-1]
    u=x-theta*b
    nw=u@u+2*sum((1-k/13)*(u[k:]@u[:-k]) for k in range(1,min(len(x),13)))
    stats=dict(theta=theta,nw=np.sqrt(max(nw,0))/g[-1],clock=info.sum(),
               effective=g[-1]**2/v.sum(),lower=root(lo),upper=root(hi),open_month=first(crossed[:,0]),
               full_each=first(crossed[:,1]),full_avg=stays(hi(.5)>=0),
               half_each=first(crossed[:,2]),half_avg=stays(hi(.25)>=0))
    trace=dict(information=info.cumsum(),alignment=np.divide(x.cumsum(),g,out=np.full(len(g),np.nan),where=g>0),
               opened=crossed[:,0],log_S=cap[:,0,0],log_V=cap[:,0,1])
    return stats,trace


class Gate:
    def __init__(self,k,alpha):
        self.cap=np.zeros((2,len(GRID),2,4))
        self.mark=np.zeros(self.cap.shape[:-1],bool)
        self.threshold=k*np.log(2)-np.log(alpha)
        self.lower=0.
        self.upper=1.

    def update(self,z,i,c):
        self.cap+=increments(np.array([1.,-1.])[:,None]*(z-GRID*i),i,c)
        self.mark|=logsumexp(self.cap,axis=-1)-np.log(4)>=self.threshold
        a,b=self.mark.all(-1)
        self.lower=GRID[a].max(initial=0.)
        self.upper=GRID[b].min(initial=1.)
        return bool(a[0])


class Monitor:
    """Algorithm 1, for one target. Use .weight before supplying this month's outcome."""
    def __init__(self,cap=1.,interest=1.,expiry=60,c=1.5,alpha=.05,closing=.1):
        if not (0<alpha<1 and 0<closing<1 and 0<interest<=1 and 0<=cap<=1 and expiry>=1 and c>0):
            raise ValueError("Invalid settings")
        self.limit,self.interest,self.expiry,self.c,self.alpha=cap,interest,expiry,c,alpha
        self.close_threshold=-np.log(closing)
        self.t=0
        self.weight=0.
        self.active=[]
        self.k=1
        self.running=Gate(1,alpha)
        self.state='WATCHING'

    def update(self,x,b,v):
        self.t+=1
        if self.state=='STOPPED':
            return 0.
        z,i=evidence(x,b,v)
        for g in self.active:
            g.update(z,i,self.c)
        opened=self.running.update(z,i,self.c)
        if self.state=='EXPOSED':
            self.close_log+=increments(.5*self.weight*i-z,i,self.c)
            self.close_hits|=logsumexp(self.close_log,axis=-1)-np.log(4)>=self.close_threshold
            if self.close_hits.all():
                self.active=[]
                self.state='WATCHING'
        if opened:
            if self.state=='WATCHING':
                self.close_log=np.zeros((2,4))
                self.close_hits=np.zeros(2,bool)
            self.state='EXPOSED'
            self.active.append(self.running)
            self.end=self.t+self.expiry
            self.k+=1
            self.running=Gate(self.k,self.alpha)
        elif self.state=='EXPOSED' and self.t>=self.end:
            self.state='WATCHING'
            self.active=[]
        elif self.state=='WATCHING' and self.running.upper<=self.interest/2:
            self.state='STOPPED'
        self.weight=min(self.limit,max((g.lower for g in self.active),default=0.))
        return self.weight
