"""Normal experiment in Table 4. New Monte Carlo stream, amounts in information time."""
import numpy as np
import pandas as pd
from sequential_test import increments, log_k


def simulate(n=10000,seed=20261224):
    rng=np.random.default_rng(seed)
    results=[]
    # Inactive months multiply all capitals by one and add no information.
    # Sampling only the active subsequence integrates out the Bernoulli calendar.
    for theta,target,horizon in [(1,0,400),(1,.5,1400),(0,.5,1400),(0,.25,5000)]:
        sign=1 if theta>target else -1
        runs=[]
        for start in range(0,n,125):
            size=min(n-start,125)
            x=rng.normal(.1*theta,np.sqrt(.1),(size,horizon))
            z=sign*(x-.1*target)
            lam=2.**(1-np.arange(8))
            def crossed(logstep):
                logwealth=logstep.cumsum(axis=1)
                return (np.exp(np.minimum(logwealth,40)).mean(axis=-1)>=20)
            def passage(hit):
                return np.where(hit.any(axis=1),1+hit.argmax(axis=1),horizon+1)
            samples=[]
            for c in [1.,1.5]:
                gates=crossed(increments(z,.1,c,damped=(c>1)))
                samples.append(np.maximum(passage(gates[:,:,0]),passage(gates[:,:,1])))
                step=log_k(sign*x[:,:,None]*lam)-.05*c*lam**2-sign*.1*target*lam
                samples.append(passage(crossed(step)))
            runs.append(np.column_stack(samples))
        for name,t in zip(['gate_fixed','average_c1','gate_damped','average_c1.5'],np.vstack(runs).T):
            if (t>horizon).mean()>=.2:
                raise ValueError('Increase horizon before estimating the 80th percentile')
            q=np.quantile(t,[.5,.8],method='inverted_cdf')/10
            results.append(dict(theta=theta,threshold=target,method=name,paths=n,seed=seed,
                                median=q[0],p80=q[1],horizon=horizon/10,censored=int(sum(t>horizon))))
    return pd.DataFrame(results)
