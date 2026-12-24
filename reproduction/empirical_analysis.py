"""Monthly score construction and Tables 1, 9. No use of a future return in a weight."""
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from sequential_test import audit, Monitor

MODELS=['mean','combination','ridge','enet','lasso']


def baseline(d):
    return {k:((d.y-d[k])**2).groupby(d.month).mean().mean() for k in MODELS}


def targets(d,returns):
    rows=[]
    for month,f in d.groupby('month',sort=True):
        e,q,v=f.e.to_numpy(),f.q.to_numpy(),f['var'].to_numpy()
        n=len(f)
        date=pd.Period(month,'M')
        a=returns.loc[date-120:date-1,f.country.tolist()].to_numpy()
        if a.shape!=(120,n) or not np.isfinite(a).all():
            raise ValueError(f'Incomplete estimation window in {month}')
        # Shrink the correlation matrix with standardised returns.
        corr=ledoit_wolf((a-a.mean(0))/a.std(0))[0]
        cov=corr*np.sqrt(v[:,None]*v)
        v12,v120=(np.atleast_2d(np.cov(h,rowvar=False,ddof=0)) for h in (a[-12:],a))
        for name,w in [('pooled',q/v),('standardised',q/v/n),('average',q/n),
                       ('common',np.full(n,q.mean()/n)),('relative',(q-q.mean())/n)]:
            x,b=w@e,w@q
            variance=max(w@m@w for m in (v12,v120,cov))
            if name=='pooled':
                if b>0:
                    x,b,variance=x*b/variance,b*b/variance,b*b/variance
            if b<=0:
                x=b=variance=0.
            rows.append((month,name,x,b,variance))
    return pd.DataFrame(rows,columns=['month','target','x','b','v'])


def evaluate(d,returns):
    summary=[]
    paths=[]
    for name,t in targets(d,returns).groupby('target',sort=False):
        x,b,v=[t[k].to_numpy() for k in ['x','b','v']]
        stats,path=audit(x,b,v)
        monitor=Monitor()
        exposure=[]
        for obs in zip(x,b,v):
            exposure.append(monitor.weight)
            monitor.update(*obs)
        t=t.assign(**path,exposure=exposure,realized_gain=2*np.array(exposure)*x-np.square(exposure)*b)
        paths.append(t)
        summary.append(dict(target=name,months=len(t),**stats))
    return pd.DataFrame(summary),pd.concat(paths,ignore_index=True)
