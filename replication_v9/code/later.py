"""Checks added after the results of plan.txt were known. The paper labels them so. Everything here works on the records built by developed.py."""
import math, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import markets as mk, panel as pn, developed as dv

def when(level, g, P): return dv.when(level, g, P)

def describe(P, name, alpha=.05, cvar=1., t0=78):
    """everything the paper reports about one ledger"""
    g = pn.gate(P, t0, alpha, cvar); e = pn.evidence(P); v = np.maximum(P.s2, P.v2).to_numpy(); q = P.q.to_numpy(); cum = np.where(q != 0, q * q / v, 0).cumsum(); (fo, fk), (ho, hk) = when(.5, g, P), when(.25, g, P); at = lambda i: str(P.index[i]) if i >= 0 else "no"
    c = first_t(P.e.to_numpy(), q, v); s = lambda k: str(P.index[k - 1]) if k else "no"
    return dict(panel=name, start=str(P.index[0]), end=str(P.index[-1]), months=len(P), informative=e["list_months"], info=e["info"], per_year=12 * e["info"] / len(P), theta=e["theta"], se=e["se"], se_robust=e["se_robust"], se_hac=e["se_hac"], sq_std=e["sq_std"], skew=e["skew"], kurt=e["kurt"],
                opened=at(g["opened"][0]), full_approved=at(g["opened"][3]), full_out=fo or "no", full_out_months=fk or -1, full_out_info=cum[fk - 1] if fk else np.nan, half_out=ho or "no", half_out_months=hk or -1, half_out_info=cum[hk - 1] if hk else np.nan, lower=g["lower"][-1], upper=g["upper"][-1],
                max_sym=math.exp(g["logE"][:, 0].max()), max_var=math.exp(g["logE"][:, 1].max()), conventional=at(c), conventional_months=c + 1 if c >= 0 else -1), g

def arrays(D, Y, idx):
    E, Q = np.nan_to_num(pn.stack(D, "e", idx)), np.nan_to_num(pn.stack(D, "q", idx)); S = np.fmax(pn.stack(D, "s2", idx), pn.stack(D, "v2", idx)); past = pd.period_range(idx[0] - 120, idx[-1], freq="M"); R = np.column_stack([Y[k].reindex(past).to_numpy(float) for k in D]); return E, Q, S, R

def gls(D, Y, idx):
    """information of the best combination of the markets against that of the portfolio in the gate, under one shrunk covariance matrix; and the alignment estimated with the best combination"""
    from sklearn.covariance import ledoit_wolf
    E, Q, S, R = arrays(D, Y, idx); rec = []
    for t in range(len(idx)):
        on = Q[t] != 0
        if not on.any(): continue
        r = R[t:t + 120][:, on]; r = (r - r.mean(0)) / r.std(0); C = ledoit_wolf(r, assume_centered=True)[0] if on.sum() > 1 else np.ones((1, 1)); C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); d = np.sqrt(S[t, on]); V = C * np.outer(d, d); q = Q[t, on]; a = q / S[t, on]; b = np.linalg.solve(V, q)
        rec.append(((a @ q) ** 2 / (a @ V @ a), b @ q, b @ E[t, on], a @ q, float(np.mean(b * q < 0)), (C.sum() - len(C)) / max(1, len(C) * (len(C) - 1))))
    r = np.array(rec); I = r[:, 1].sum(); th = r[:, 2].sum() / I; return dict(info_portfolio=r[:, 0].sum(), info_best=I, ratio=I / r[:, 0].sum(), theta_best=th, se_best=1 / math.sqrt(I), se_best_robust=math.sqrt(((r[:, 2] - th * r[:, 1]) ** 2).sum()) / I, share_wrong_sign=r[:, 4].mean(), mean_correlation=r[r[:, 5] != 0, 5].mean())

def one_alignment(D, Y, idx):
    """do the markets share one alignment? Cochran's statistic with the covariance of the separate estimates, which are correlated because the markets move together"""
    from scipy import stats
    from sklearn.covariance import ledoit_wolf
    E, Q, S, R = arrays(D, Y, idx); K = len(D); I, z, N = np.zeros(K), np.zeros(K), np.zeros((K, K))
    for t in range(len(idx)):
        on = np.where(Q[t] != 0)[0]
        if not len(on): continue
        r = R[t:t + 120][:, on]; r = (r - r.mean(0)) / r.std(0); C = ledoit_wolf(r, assume_centered=True)[0] if len(on) > 1 else np.ones((1, 1)); C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); u = Q[t, on] / np.sqrt(S[t, on]); I[on] += u * u; z[on] += u * E[t, on] / np.sqrt(S[t, on]); N[np.ix_(on, on)] += C * np.outer(u, u)
    th = z / I; V = N / np.outer(I, I); W = np.linalg.inv(V); m = W.sum(0) @ th / W.sum(); q = float((th - m) @ W @ (th - m)); sd = np.sqrt(np.diag(V)); r = V / np.outer(sd, sd); return dict(Q_corr=q, p_corr=float(1 - stats.chi2.cdf(q, K - 1)), theta_corr=float(m), se_corr=float(1 / math.sqrt(W.sum())), mean_corr=float((r.sum() - K) / (K * (K - 1))))

def split(D, Y, idx):
    """the common part of the corrections (an equal-weighted index of the markets in the ledger) and the part relative to it"""
    E, Q, S, R = arrays(D, Y, idx); In = np.column_stack([D[k].e.reindex(idx).notna().to_numpy() for k in D]); out = {}
    for nm in ("common", "relative"):
        o = pd.DataFrame(0., index=idx, columns=["e", "q", "s2", "v2"]); o["s2"] = o["v2"] = 1.
        for t in range(len(idx)):
            on = In[t]; q = Q[t, on]; a = np.full(on.sum(), 1 / on.sum()) if nm == "common" else q - q.mean()
            if not np.any(q) or not np.any(a) or abs(a @ q) < 1e-12: continue
            r = R[t:t + 120][:, on] @ a; o.iloc[t] = [a @ E[t, on], a @ q, r.var(), r[-12:].var()]
        out[nm] = o
    return out

def lasso_against_mean(D):
    """the Lasso forecast itself as a correction to the 120-month mean"""
    o = {}
    for k, d in D.items():
        x = d.copy(); q = (d.base - d["mean"]).to_numpy().copy(); q[np.abs(q) < 1e-8] = 0.; x["q"] = q; x["e"] = d.y - d["mean"]; o[k] = x
    return o

def periods(P, cuts):
    out = []
    for a, b in cuts: x = P.loc[a:b]; e = pn.evidence(x); out.append(dict(first=str(x.index[0]), last=str(x.index[-1]), months=len(x), info=e["info"], theta=e["theta"], se=e["se"], se_robust=e["se_robust"]))
    return pd.DataFrame(out)

def rolling_z(e, q, v, w=36):
    """36-month alignments divided by their standard errors"""
    s = lambda x: np.convolve(x, np.ones(w), "valid"); return s(q * e / v) / np.sqrt(s(q * q / v))

def utility(D, t0=78, gamma=3., top=1.5):
    """monthly quadratic utility (percent) of an investor who holds clip(forecast / (gamma variance), 0, 1.5) in each market; averages over scored markets"""
    fc = {"mean": lambda d: d["mean"], "lasso": lambda d: d.base, "half": lambda d: d.base + .5 * d.q, "full": lambda d: d.base + d.q}; out = {}
    for nm, f in fc.items():
        rec = {}
        for k, d in D.items():
            x = d.iloc[t0:]; w = np.clip(100 * f(x) / (gamma * x.s2), 0, top); r = w * x.y; u = r - gamma / 2 * r ** 2 / 100
            for m, z in u.items(): rec.setdefault(m, []).append(z)
        out[nm] = {m: np.mean(z) for m, z in rec.items()}
    return pd.DataFrame(out).sort_index()

def selections(x, y, d, first):
    """selected sets at the chosen penalty with scikit-learn, for every tuned month; returns forecasts, corrections and what random lists need"""
    from sklearn.linear_model import Lasso
    warnings.filterwarnings("ignore"); idx = pd.period_range(pd.Period(first, "M") - 121, d.index[-1], freq="M"); X, Yv = x.reindex(idx).to_numpy(float), y.reindex(idx).to_numpy(float).reshape(len(idx), -1)[:, 0]; p = X.shape[1]; last = np.full(p, -10 ** 6); rec = []
    for j, m in enumerate(d.index):
        t = 181 + j; assert idx[t] == m; W0 = X[t - 121:t - 1]; el = np.isfinite(X[t - 121:t]).all(0); el[el] &= W0[:, el].std(0) > 0; cols = np.where(el)[0]; b0 = Yv[t - 120:t]; mu, sd = W0[:, cols].mean(0), W0[:, cols].std(0); Z = (W0[:, cols] - mu) / sd; u = (X[t - 1, cols] - mu) / sd
        yb, sy = b0.mean(), b0.std(); b = (b0 - yb) / sy; c = Lasso(alpha=d.penalty.iloc[j], fit_intercept=False, tol=1e-12, max_iter=10 ** 6).fit(Z, b).coef_; now = np.abs(c * sy) > 1e-8; watch = ~now & (last[cols] >= t - 6); r = sy * (b - Z @ c); q = 0.
        if watch.any(): A = Z[:, watch]; q = u[watch] @ np.linalg.solve(A.T @ A + 12 * np.eye(watch.sum()), A.T @ r)
        rec.append(dict(month=m, base=yb + sy * (c @ u), q=q, active=int(now.sum()), watch=int(watch.sum()), eligible=len(cols), _=(Z, r, u, np.where(~now & ~watch)[0]))); last[cols[now]] = t
    return rec

def random_lists(rec, B, seed):
    """corrections from B lists of the same length, drawn from predictors that are neither selected nor on the watchlist"""
    rng = np.random.default_rng(seed); Q = np.zeros((len(rec), B))
    for t, a in enumerate(rec):
        n = a["watch"]
        if n == 0: continue
        Z, r, u, free = a["_"]; G, c = Z.T @ Z, Z.T @ r
        J = np.argsort(rng.random((B, len(free))), axis=1)[:, :n]; J = free[J]; A = G[J[:, :, None], J[:, None, :]] + 12 * np.eye(n); Q[t] = (np.linalg.solve(A, c[J][:, :, None])[:, :, 0] * u[J]).sum(1)
    return Q

def membership(job):
    """one market: gaps between the C engine and scikit-learn, and the corrections of random lists"""
    k, x, y, d, first, B = job; rec = selections(x, y, d, first); g = lambda c: float(np.max(np.abs(np.array([a[c] for a in rec]) - d[c].to_numpy()))); return k, dict(market=k, months=len(d), base=g("base"), q=g("q"), active=g("active"), watch=g("watch"), eligible=g("eligible")), random_lists(rec, B, sum(map(ord, k)))

def efficient(D, Y, idx):
    """one portfolio a month with the most informative weights that keep a_m q_m >= 0, a nonnegative least squares problem; correlations of the last 120 months, shrunk as in Ledoit and Wolf"""
    from scipy.optimize import nnls
    from sklearn.covariance import ledoit_wolf
    E, Q, S, R = arrays(D, Y, idx); o = np.zeros((len(idx), 6)); o[:, 2:4] = 1.
    for t in range(len(idx)):
        on = Q[t] != 0
        if not on.any(): continue
        r = R[t:t + 120][:, on]; z = (r - r.mean(0)) / r.std(0); C = ledoit_wolf(z, assume_centered=True)[0] if on.sum() > 1 else np.ones((1, 1)); C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); d = np.sqrt(S[t, on]); V = C * np.outer(d, d); q = Q[t, on]; s = np.sign(q)
        U = np.linalg.cholesky(V * np.outer(s, s)); a = nnls(U.T, np.linalg.solve(U, np.abs(q)))[0] * s; x = r @ a; o[t] = a @ E[t, on], a @ q, x.var(), x[-12:].var(), (a @ q) ** 2 / (a @ V @ a), q @ np.linalg.solve(V, q)
    return pd.DataFrame(o, index=idx, columns=["e", "q", "s2", "v2", "model_info", "model_best"])

BETS = np.array([1 / 8, 1 / 4, 1 / 2, 1.])
def gate_np(e, q, v, damp=False, c=1., alpha=.05, grid=41):
    """the gate in numpy, with fixed or damped bets; months until each event (-1 if never) and the final bounds"""
    e, q, v = (np.asarray(x, float) for x in (e, q, v)); on = np.where(q != 0)[0]; e, q, v = e[on], q[on], v[on]; tau = np.linspace(0, 1, grid); i = q * q / v; g = BETS / (c + BETS ** 2 * i[:, None]) if damp else np.tile(BETS, (len(q), 1)); u = g[:, None, :] * (q[:, None] * (e[:, None] - tau * q[:, None]) / v[:, None])[:, :, None]; pen = np.log1p(c * g ** 2 * i[:, None] / 2)[:, None, :]; h = math.log(1 / alpha)
    def reached(u):
        out = np.ones((len(q), grid), bool)
        for x in (math.log(2) - np.logaddexp(0, -2 * u), np.log(np.where(u >= -1, 1 + u + u * u / 2, .5)) - pen): x = np.cumsum(x, axis=0); m = x.max(axis=2); out &= np.maximum.accumulate(m + np.log(np.exp(x - m[:, :, None]).mean(axis=2)), axis=0) >= h
        return out
    a, b = reached(u), reached(-u); month = lambda ok: int(on[np.argmax(ok)]) + 1 if ok.any() else -1; k = lambda t: int(round(t * (grid - 1))); lo = tau[a[-1]].max() if a[-1].any() else 0.; hi = tau[b[-1]].min() if b[-1].any() else 1.
    return dict(opened=month(a[:, 0]), full_approved=month(a[:, k(.5)]), full_out=month(b[:, k(.5)]), half_out=month(b[:, k(.25)]), lower=float(lo), upper=float(hi), reached=(a, b), on=on)
