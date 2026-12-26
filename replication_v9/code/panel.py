"""Pooling several markets into one evidence gate, and the summaries that go with it."""
import os, sys, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

def block_ci(x, B=10000, L=12, seed=0):
    """circular block bootstrap of the mean of a series in calendar order, blocks of L months"""
    x = np.asarray(x, float); rng = np.random.default_rng(seed); n = len(x); k = math.ceil(n / L); cs = np.concatenate([[0], np.cumsum(np.concatenate([x, x[:L]]))])
    full = n // L; rest = n - full * L; st = rng.integers(0, n, (B, k)); tot = (cs[st[:, :full] + L] - cs[st[:, :full]]).sum(1)
    if rest: tot = tot + cs[st[:, full] + rest] - cs[st[:, full]]
    return np.quantile(tot / n, [.025, .975])

def stack(D, col, idx): return np.column_stack([D[k][col].reindex(idx).to_numpy(float) for k in D])

def pool(D, returns, idx=None):
    """One portfolio a month: weights a = q / s2 over the markets with a correction, s2 = max(12-, 120-month variance).
    returns: dict of full monthly return series, so that the variance of today's portfolio can be taken from its own past 12 and 120 months."""
    idx = idx if idx is not None else pd.period_range(min(d.index[0] for d in D.values()), max(d.index[-1] for d in D.values()), freq="M")
    E, Q, S = np.nan_to_num(stack(D, "e", idx)), np.nan_to_num(stack(D, "q", idx)), np.fmax(stack(D, "s2", idx), stack(D, "v2", idx)); past = pd.period_range(idx[0] - 120, idx[-1], freq="M"); Y = np.column_stack([returns[k].reindex(past).to_numpy(float) for k in D])
    T = len(idx); o = pd.DataFrame(0., index=idx, columns=["e", "q", "s2", "v2", "markets", "design"]); o["s2"] = o["v2"] = 1.
    for t in range(T):
        on = Q[t] != 0
        if not on.any(): continue
        a = Q[t, on] / S[t, on]; r = Y[t:t + 120][:, on] @ a; assert np.isfinite(r).all()
        o.iloc[t] = [a @ E[t, on], a @ Q[t, on], r.var(), r[-12:].var(), on.sum(), 0]; v = max(o.s2.iloc[t], o.v2.iloc[t]); o.iloc[t, 5] = (a ** 2 @ S[t, on]) / v
    return o

def gate(d, t0=78, alpha=.05, cvar=1.):
    """ledgers and both bounds before each month, with one extra month at the end"""
    z = lambda x, v=0.: np.append(np.asarray(x, float), v); e, q, s2, v2 = z(d.e), z(d.q), z(d.s2, 1.), z(d.v2, 1.)
    W, lE, lo, op, oi = run_rules(e, q, s2, v2, t0, alpha=alpha, cvar=cvar); _, lEu, lo2, opu, oiu = run_rules(q - e, q, s2, v2, t0, alpha=alpha, cvar=cvar); return dict(W=W, logE=lE, lower=lo, upper=1 - lo2, opened=op, info=oi, r_opened=opu, r_info=oiu, logE_rev=lEu)

def evidence(d):
    """information, alignment and three standard errors: from the information, robust to the variance, robust to the variance and to serial dependence (Bartlett, 12 lags)"""
    v = np.maximum(d.s2, d.v2).to_numpy(); q, e = d.q.to_numpy(), d.e.to_numpy(); a = q != 0; i = np.where(a, q * q / v, 0.); z = np.where(a, q * e / v, 0.); I = i.sum(); th = z.sum() / I; u = z - th * i
    lr = (u * u).sum() + 2 * sum((1 - k / 13) * (u[k:] * u[:-k]).sum() for k in range(1, 13)); r = u[a] / np.sqrt(i[a]); s = np.sign(q[a]) * (e - th * q)[a] / np.sqrt(v[a])
    return dict(months=len(d), list_months=int(a.sum()), info=I, theta=th, se=1 / math.sqrt(I), se_robust=math.sqrt((u * u).sum()) / I, se_hac=math.sqrt(max(lr, 0)) / I, claimed=float((q[a] ** 2 / v[a]).mean()), sq_std=float((s ** 2).mean()), skew=float(((s - s.mean()) ** 3).mean() / s.std() ** 3), kurt=float(((s - s.mean()) ** 4).mean() / s.std() ** 4))

def losses(d, W, m, rules=RULES):
    """change in mean squared error against Lasso over the months in the mask m, by rule"""
    q, e = d.q.to_numpy(), d.e.to_numpy(); out = {}
    for k, nm in enumerate(rules): w = W[k][:len(q)]; out[nm] = ((w * q) ** 2 - 2 * w * q * e)[m]
    return out
