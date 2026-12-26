"""Two vintages of the industry data: the pooled ledger of the earlier version of the paper (industry returns as distributed in 2017, data/industries_2017_vintage.csv) against the same months on current data.
    python code/vintages.py        after run_panels.py; writes out/vintages.csv"""
import numpy as np, pandas as pd

old, now = pd.read_csv("data/industries_2017_vintage.csv", index_col=0), pd.read_csv("out/monthly_industries.csv", index_col=0)
m = old.index.intersection(now.index); a, b = old.loc[m], now.loc[m]; theta = lambda e, q, v: float((q * e / v).sum() / (q * q / v).sum())
before = lambda u: str(pd.Period(u.index[np.argmax(u.to_numpy() <= .25 + 1e-9)], "M") - 1)      # the older file holds the bounds in force at the start of a month
out = dict(first=m[0], last=m[-1], months=len(m), theta_old=theta(a.error, a.correction, a.variance), theta_now=theta(b.e, b.q, b.s2), correlation=float(np.corrcoef(a.correction, b.q)[0, 1]), half_out_old=before(old.upper), half_out_now=now.index[np.argmax(now.upper.to_numpy() <= .25 + 1e-9)])
pd.DataFrame([out]).to_csv("out/vintages.csv", index=False); print(out)
