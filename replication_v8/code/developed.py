"""Nineteen developed markets that no earlier revision used. The design is in plan.txt, which was written before the data were opened."""
import os, sys, zipfile
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import markets as mk, panel as pn

NEW = "AUS AUT BEL CHE DEU DNK ESP FIN FRA HKG IRL ISR ITA NLD NOR NZL PRT SGP SWE".split()
FACTORS, MARKET = "[all_countries]_[all_factors]_[monthly]_[vw_cap]_[factor].zip", "[all_countries]_[mkt]_[monthly]_[vw_cap]_[factor].zip"
START, END = pd.Period("2000-07", "M"), pd.Period("2025-12", "M")

def read_jkp(path, codes):
    """long file of Global Factor Data -> {country: month x factor, percent}"""
    keep = []; want = {c.lower() for c in codes}
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(name) as f:
            for d in pd.read_csv(f, usecols=["location", "name", "weighting", "date", "ret"], chunksize=400000): d = d[d.location.str.lower().isin(want) & (d.weighting == "vw_cap")]; keep.append(d)
    d = pd.concat(keep); d["month"] = pd.to_datetime(d.date.astype(str)).dt.to_period("M"); assert not d.duplicated(["location", "name", "month"]).any()
    return {c: (d[d.location.str.lower() == c.lower()].pivot(index="month", columns="name", values="ret") * 100).sort_index() for c in codes}

def eligible(x, idx):
    """predictors observed in all of the 121 months before each month of idx"""
    c = pd.period_range(idx[0] - 121, idx[-1], freq="M"); f = np.isfinite(x.reindex(c).to_numpy(float)); s = np.cumsum(np.vstack([np.zeros(f.shape[1]), f]), axis=0); return pd.Series([(s[t + 121] - s[t] == 121).sum() for t in range(len(idx))], index=idx)

def entry(x, y, least=100):
    """first month from START on such that every later month qualifies, or None"""
    idx = pd.period_range(START, END, freq="M"); p = eligible(x, idx); fy = np.isfinite(y.reindex(pd.period_range(START - 120, END, freq="M")).to_numpy(float)); s = np.concatenate([[0], np.cumsum(fy)])
    ok = (p.to_numpy() >= least) & np.array([s[t + 121] - s[t] == 121 for t in range(len(idx))]); bad = np.where(~ok)[0]; k = 0 if len(bad) == 0 else bad[-1] + 1
    return idx[k] if len(idx) - k >= 120 else None

def build(X, Y, first, **kw): return {k: mk.forecast(X[k], Y[k], first[k], str(END), **kw)[0] for k in first}

def summarise(D, Y, t0=78, alpha=.05):
    P = pn.pool(D, Y); g = pn.gate(P, t0, alpha); return P, g

def when(level, g, P):
    """first month by whose end the upper bound is at or below the level"""
    k = next((i for i in range(1, len(P) + 1) if g["upper"][i] <= level + 1e-9), None); return (None, None) if k is None else (str(P.index[k - 1]), k)

def rule_losses(D, P, g, t0=78):
    """month averages over scored markets of the change in squared error, by rule; the last two rules use the pooled evidence"""
    out = {r: {} for r in pn.RULES + ["pooled_skeptical", "pooled_gate"]}; own = {k: pn.gate(d, t0) for k, d in D.items()}; pos = {m: i for i, m in enumerate(P.index)}
    for k, d in D.items():
        q, e = d.q.to_numpy(), d.e.to_numpy(); W = own[k]["W"][:, :len(q)]
        for t in range(t0, len(q)):
            m = d.index[t]; j = pos[m]
            for r, nm in enumerate(pn.RULES): w = W[r, t]; out[nm].setdefault(m, []).append((w * q[t]) ** 2 - 2 * w * q[t] * e[t])
            for nm, w in (("pooled_skeptical", g["W"][5, j]), ("pooled_gate", g["W"][7, j])): out[nm].setdefault(m, []).append((w * q[t]) ** 2 - 2 * w * q[t] * e[t])
    return pd.DataFrame({nm: {m: np.mean(v) for m, v in x.items()} for nm, x in out.items()}).sort_index(), own
