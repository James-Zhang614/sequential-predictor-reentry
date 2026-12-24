"""Section 2.5. Input returns in percentage points, indexed by calendar month."""
import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path

LAM = np.array([.06,.10,.16,.22,.30])
RIDGE = np.array([12,120,1200,12000,120000])


def predict_window(raw, target):
    """Last row of raw is for prediction only. Return each penalty's forecast."""
    x, xlast = raw[:-1], raw[-1]
    scales = x.std(0)
    ix = np.flatnonzero(np.isfinite(raw).all(0) & (scales>1e-10))
    if len(ix)<100 or not np.isfinite(target).all() or target.std()==0:
        return None
    z = (raw[:,ix]-x[:,ix].mean(0))/scales[ix]
    z, u = np.asfortranarray(z[:-1]), z[-1]
    mu, sd = target.mean(), target.std()
    y = (target-mu)/sd
    def fit(ratio):
        _, coef, _ = enet_path(z,y,l1_ratio=ratio,alphas=LAM[::-1]/ratio,
                              tol=1e-10,max_iter=50000,precompute=False)
        return coef[:,::-1]*sd
    beta, elastic = fit(1.),fit(.5)
    f = {'lasso':mu+u@beta,'enet':mu+u@elastic}
    # Diagonal regularisation in the 120-dimensional dual.
    v = z@u
    gram = z@z.T
    f['ridge'] = mu+sd*np.array([v@np.linalg.solve(gram+a*np.eye(len(z)),y) for a in RIDGE])
    combination = mu+sd*(v@y)/z.size
    return ix,z,u,mu,beta,elastic,f,combination


def best(errors):
    # Deterministic tie break towards the larger penalty.
    a = np.mean(errors[-60:],axis=0)
    return len(a)-1-a[::-1].argmin()


def forecast(x, y, country):
    assert x.index.equals(y.index) and x.index.is_unique
    if len(y)>1 and not (np.diff(x.index.asi8)==1).all():
        raise ValueError('Monthly index must have no calendar gaps')
    A, r = x.to_numpy(float), y.to_numpy(float)
    past = {k:[] for k in ('lasso','ridge','enet')}
    supports, result = {'lasso':{},'enet':{}}, []
    for t in range(121,len(y)):
        hist = r[t-120:t]
        fit = predict_window(A[t-121:t],hist)
        if fit is None:
            continue
        ix,z,u,mu,beta,elastic,f,combination = fit
        if len(past['lasso'])>=60:
            chosen = {k:best(past[k]) for k in f}
            def dropped(key, coef):
                history = supports[key]
                b = coef[:,chosen[key]]
                selected = set(ix[abs(b)>1e-8])
                recent = set().union(*(history.get(s,set()) for s in range(t-6,t)))
                watch = np.flatnonzero(np.isin(ix,list(recent-selected)))
                history[t] = selected
                zw = z[:,watch]
                if not watch.size:
                    return selected,watch,0.,0.
                h = zw @ np.linalg.solve(zw.T@zw+12*np.eye(len(watch)),u[watch])
                return selected,watch,h@(hist-mu-z@b),h@(hist-mu)
            selected,watch,q,q_mean = dropped('lasso',beta)
            _,_,q_enet,_ = dropped('enet',elastic)
            row = dict(country=country,month=str(y.index[t]),n_features=len(ix),
                       n_selected=len(selected),n_watch=len(watch),q=q,q_mean=q_mean,q_enet=q_enet,
                       mean=mu,combination=combination,var=max(hist.var(),hist[-12:].var()),
                       penalty=LAM[chosen['lasso']],**{k:f[k][chosen[k]] for k in f})
            if not np.isfinite(r[t]):
                raise ValueError(f'Missing outcome for eligible {country} in {y.index[t]}')
            row.update(y=r[t],e=r[t]-row['lasso'])
            result.append(row)
        if np.isfinite(r[t]):
            for k in f:
                past[k].append((r[t]-f[k])**2)
    return pd.DataFrame(result)


def country_job(pair):
    from data_processing import inputs
    root,country=pair
    return forecast(*inputs(root,country), country)
