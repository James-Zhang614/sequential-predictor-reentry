"""The reference analysis of a panel: real-time records, seven candidate corrections, five evidence streams each, and realised losses.
Settings that were fixed before the second set of markets was opened (plan2.txt): C = 1.5, cautious variance, damped bets, alpha = 5% for every bound."""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, realtime as R, streams as S
from panel import block_ci

C, ALPHA, S0 = 1.5, .05, 1 / 1.645
CANDIDATES = {"dropped, on Lasso": ("q", "base"), "dropped, on elastic net": ("q_enet", "enet"), "dropped, on mean": ("qm", "mean"),
              "Lasso, on mean": ("q_lasso", "mean"), "ridge, on mean": ("q_ridge", "mean"), "elastic net, on mean": ("q_net", "mean"), "combination, on mean": ("q_comb", "mean")}
MODELS = ("mean", "comb", "ridge", "enet", "base")


def records(X, Y, start=None, end="2025-12", least=100):
    """real-time records of all markets of a panel; start: first month that may be forecast (None: as soon as the data allow)"""
    out = {}
    for k in X:
        a = max(X[k].index[0], Y[k].index[0]) + 121
        if start is not None: a = max(a, pd.Period(start, "M"))
        if a > pd.Period(end, "M"): continue
        d = R.record(X[k], Y[k], a, end, least=least, rivals=True)
        if d.in_ledger.any(): out[k] = add(d)
    return out


def add(d):
    for c, m in (("q_lasso", "base"), ("q_ridge", "ridge"), ("q_net", "enet"), ("q_comb", "comb")): d[c] = d[m] - d["mean"]
    d.loc[~d.in_ledger, [q for q, _ in CANDIDATES.values()]] = np.nan; return d


def calendar(D): return pd.period_range(min(d.index[d.in_ledger.to_numpy()][0] for d in D.values()), max(d.index[-1] for d in D.values()), freq="M")
def average(D, f, idx): return pd.concat([f(d)[d.in_ledger].rename(k) for k, d in D.items()], axis=1).reindex(idx).mean(axis=1)      # over the markets in the ledger


def posterior(P):
    """weight of the sceptical prior N(0, S0^2) before every month, from the pooled evidence"""
    a, b = P.X.cumsum().shift(1, fill_value=0.), P.b.cumsum().shift(1, fill_value=0.); return np.clip(a / (b + 1 / S0 ** 2), 0, 1)


def study(D, Y, panel, candidates=CANDIDATES, kinds=("portfolio", "raw", "common", "cross", "efficient"), c=C, variance="cautious", damped=True, ci=True):
    """summary rows, monthly streams and monthly changes in the average squared error"""
    idx = calendar(D); rows, streams, change = [], {}, {}
    for nm, (q, base) in candidates.items():
        Z, n = S.targets(D, Y, idx, q, base, kinds, variance); g = S.gate(*S.as_portfolio(Z["portfolio"]), damped=damped, c=c, alpha=ALPHA); own = np.concatenate([[0.], g["lower"][:-1]]); po = posterior(Z["portfolio"])
        for k, z in Z.items(): rows.append(dict(panel=panel, candidate=nm, target=k, start=str(idx[0]), end=str(idx[-1]), **S.summary(z, ALPHA, c, damped))); streams[nm, k] = z
        for r, w in (("half", .5), ("full", 1.), ("gate", pd.Series(own, idx)), ("posterior", po)):
            wt = (lambda d: w) if np.isscalar(w) else (lambda d: w.reindex(d.index)); change[nm, r] = average(D, lambda d: (wt(d) * d[q]) ** 2 - 2 * wt(d) * d[q] * (d.y - d[base]), idx)
    L = pd.DataFrame(change); M = pd.DataFrame({m: average(D, lambda d: (d.y - d[m]) ** 2, idx) for m in MODELS if m in next(iter(D.values()))}); loss = []
    for (nm, r), x in L.items():
        v = x.fillna(0.).to_numpy(); lo, hi = block_ci(v) if ci and np.any(v) else (0., 0.); loss.append(dict(panel=panel, candidate=nm, rule=r, change=v.mean(), lo=lo, hi=hi, months=len(v), mse_base=float(M[candidates[nm][1]].mean())))
    return pd.DataFrame(rows), streams, pd.DataFrame(loss), L, M


def by_market(D, names=None):
    rows = []
    for k, d in D.items():
        g = d[d.in_ledger]; z = np.where(g.q != 0, g.q * g.e / g.s2, 0.); i = np.where(g.q != 0, g.q ** 2 / g.s2, 0.); f = d.forecast.to_numpy().astype(int); s = g.in_ledger.reindex(d.index, fill_value=False).to_numpy().astype(int)
        rows.append(dict(market=k, name=(names or {}).get(k, k), first_forecast=str(d.index[np.argmax(f)]), forecast_months=int(f.sum()), forecast_spells=int((np.diff(np.r_[0, f]) == 1).sum()), ledger_first=str(g.index[0]), ledger_last=str(g.index[-1]), ledger_months=len(g), ledger_spells=int((np.diff(np.r_[0, s]) == 1).sum()), eligible_min=int(g.eligible.min()), eligible_max=int(g.eligible.max()),
                         list_share=float((g.watch > 0).mean()), empty=float((g.active == 0).mean()), info=float(i.sum()), theta=float(z.sum() / i.sum()) if i.sum() > 0 else np.nan, se=float(1 / math.sqrt(i.sum())) if i.sum() > 0 else np.nan, volatility=float(g.y.std()), **{"mse_" + m: float(((g.y - g[m]) ** 2).mean()) for m in MODELS if m in g}, half=float((.25 * g.q ** 2 - g.q * g.e).mean()), full=float((g.q ** 2 - 2 * g.q * g.e).mean())))
    return pd.DataFrame(rows)
