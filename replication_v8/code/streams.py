"""Evidence streams.  A stream is a triple (X, b, s2) per month: X is observed after the month, b >= 0 and s2 are known before it, E[X | past] = b * theta
and the second moment of X - centre * b is at most c * s2 on (cumulative) average.  Every forecasting target of the paper is such a stream: for loss weights
w_m >= 0, sum_m w_m {e_m^2 - (e_m - w q_m)^2} = 2 w X - w^2 b with X = sum w_m q_m e_m and b = sum w_m q_m^2."""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BETS = np.array([1 / 8, 1 / 4, 1 / 2, 1.]); LADDER = 2. ** -np.arange(-1, 7)


def logK(u): return np.where(u >= -1, np.log1p(np.maximum(u, -1) + np.maximum(u, -1) ** 2 / 2), -math.log(2))
def _lse(a): m = a.max(-1); return m + np.log(np.exp(a - m[..., None]).sum(-1))


def average_bounds(X, b, s2, alpha=.05, c=1., centre=0., ladder=LADDER, scale=None):
    """time-uniform bounds for the running average alignment sum b theta / sum b (Theorem 4); each bound errs with probability at most alpha. Returns lower and upper bounds after every month."""
    X, b, s2 = (np.asarray(x, float) for x in (X, b, s2)); on = b > 0; T = len(X); L, U = np.full(T, -np.inf), np.full(T, np.inf)
    if not on.any(): return L, U
    i = int(np.argmax(on)); r0 = scale if scale is not None else b[i] / s2[i]; lam = r0 * np.asarray(ladder, float); K = len(lam); h = math.log(1 / alpha); y = np.where(on, X - centre * b, 0.)[:, None] * lam; pen = c * lam ** 2 * np.where(on, s2, 0.)[:, None] / 2
    B = np.where(on, b, 0.).cumsum(); out = []
    for sg in (1., -1.):
        D = np.cumsum(logK(sg * y) - pen, 0); a, g = D[i:], lam * B[i:, None]; lo, hi = ((a - h - math.log(K)) / g).max(1), ((a - h) / g).max(1)
        for _ in range(60): mid = (lo + hi) / 2; up = _lse(a - mid[:, None] * g) - math.log(K) >= h; lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        out.append(np.concatenate([np.full(i, -np.inf), (lo + hi) / 2]))
    return centre + out[0], centre - out[1]


def gate(e, q, v, damped=False, c=1., alpha=.05, grid=41):
    """persistent claims (Theorem 2): running bounds l_n, u_n and the two ledgers at tau = 0"""
    e, q, v = (np.asarray(x, float) for x in (e, q, v)); T = len(q); q = np.where(np.isfinite(q), q, 0.); tau = np.linspace(0, 1, grid); on = np.where(q != 0)[0]; h = math.log(1 / alpha); lo, up = np.zeros(T), np.ones(T); led = np.zeros((T, 2)); rev = np.zeros((T, 2))
    if len(on) == 0: return dict(lower=lo, upper=up, ledgers=led, reversed_half=rev)
    ee, qq, vv = e[on], q[on], v[on]; i = qq * qq / vv; g = BETS / (c + BETS ** 2 * i[:, None]) if damped else np.tile(BETS, (len(on), 1)); u = g[:, None, :] * (qq[:, None] * (ee[:, None] - tau * qq[:, None]) / vv[:, None])[:, :, None]; pen = np.log1p(c * g ** 2 * i[:, None] / 2)[:, None, :]
    def ledgers(u): return [(lambda a: a.max(2) + np.log(np.exp(a - a.max(2)[:, :, None]).mean(2)))(np.cumsum(x, 0)) for x in (math.log(2) - np.logaddexp(0, -2 * u), logK(u) - pen)]
    S, V = ledgers(u); a = (np.maximum.accumulate(S, 0) >= h) & (np.maximum.accumulate(V, 0) >= h); Sr, Vr = ledgers(-u); b = (np.maximum.accumulate(Sr, 0) >= h) & (np.maximum.accumulate(Vr, 0) >= h)
    l = np.where(a.any(1), tau[grid - 1 - np.argmax(a[:, ::-1], 1)], 0.); r = np.where(b.any(1), tau[np.argmax(b, 1)], 1.); k = np.searchsorted(on, np.arange(T), side="right") - 1; ok = k >= 0; lo[ok], up[ok] = l[k[ok]], r[k[ok]]; led[ok] = np.column_stack([S[:, 0], V[:, 0]])[k[ok]]
    return dict(lower=lo, upper=up, ledgers=led, opened=np.where(ok, a.any(1)[np.maximum(k, 0)], False))


def estimate(X, b, s2, lags=12):
    """alignment sum X / sum b with a Newey-West standard error (Bartlett kernel, `lags` lags), the error implied by the variance estimates, and the two clocks"""
    X, b, s2 = (np.asarray(x, float) for x in (X, b, s2)); on = b > 0; X, b, s2 = np.where(on, X, 0.), np.where(on, b, 0.), np.where(on, s2, 1.); B = b.sum(); th = X.sum() / B; u = X - th * b; J = (u * u).sum() + 2 * sum((1 - k / (lags + 1)) * (u[k:] * u[:-k]).sum() for k in range(1, lags + 1)); S = s2[on].sum()
    return dict(theta=th, hac=math.sqrt(max(J, 0)) / B, se=math.sqrt(S) / B, clock=float((b[on] ** 2 / s2[on]).sum()), clock_average=B * B / S, months=int(on.sum()), ratio=float((X[on] ** 2 / s2[on]).mean()), ratio_weighted=float((X[on] ** 2).sum() / S))


def monitor(X, b, s2, centre=0., alpha=.05, kappas=(1 / 8, 1 / 4, 1 / 2, 3 / 4)):
    """largest envelope constant that the record rejects: sup of c at which the e-process prod{1 + k (r_t / c - 1)}, r = (X - centre b)^2 / s2, ever reaches 1/alpha"""
    X, b, s2 = (np.asarray(x, float) for x in (X, b, s2)); on = b > 0; r = (X[on] - centre * b[on]) ** 2 / s2[on]; k = np.asarray(kappas); lo, hi = 1e-3, 50.; f = lambda c: _lse(np.cumsum(np.log1p(k * (r[:, None] / c - 1)), 0)).max() - math.log(len(k)) >= math.log(1 / alpha)
    if not f(lo): return 0.
    for _ in range(60): m = math.sqrt(lo * hi); lo, hi = (m, hi) if f(m) else (lo, m)
    return lo


def first(ok):
    """number of months until ok first holds (-1: never), and until it holds for good"""
    ok = np.asarray(ok, bool)
    if not ok.any(): return -1, -1
    bad = np.where(~ok)[0]; k = 0 if len(bad) == 0 else bad[-1] + 1; return int(np.argmax(ok)) + 1, (k + 1 if k < len(ok) else -1)


def max_var(r): return max(r.var(), r[-12:].var())
def correlations(r):
    from sklearn.covariance import ledoit_wolf
    z = (r - r.mean(0)) / r.std(0); C = ledoit_wolf(z, assume_centered=True)[0] if r.shape[1] > 1 else np.ones((1, 1)); return C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
def efficient(q, s, r):
    from scipy.optimize import nnls
    d = np.sqrt(s) * np.sign(q); V = correlations(r) * np.outer(d, d); U = np.linalg.cholesky(V); return nnls(U.T, np.linalg.solve(U, np.abs(q)))[0] * np.sign(q)


def cautious(w, s, r, C=None):
    """variance of today's portfolio w: the largest of its variance over the last 12 and 120 months and of the value implied by the separate variances s and shrunk correlations"""
    d = w * np.sqrt(s); return max(max_var(r @ w), float(d @ (correlations(r) if C is None else C) @ d))


TARGETS = ("portfolio", "standardised", "raw", "common", "cross", "efficient")
def targets(D, Y, idx, q="q", base="base", kinds=TARGETS, variance="cautious"):
    """streams of a panel. D: monthly records, Y: complete return series; q and base name the correction and the baseline it corrects. All streams of one month use the same markets: those with a forecast and an outcome.
    portfolio     (sum a e / v^(1/2))^2 with a = q / s2, risk in units of its own variance
    standardised  average over markets of e^2 / s2        raw  average over markets of e^2
    variance: "cautious", or "past" for the estimate of the first plan (12- and 120-month variance of the portfolio only)
    common, cross the two parts of raw: e-bar^2 and the average of (e - e-bar)^2        efficient  the most informative portfolio that keeps the signs"""
    ks = list(D); A = lambda c: np.column_stack([D[k][c].reindex(idx).to_numpy(float) for k in ks]); Q, Bs, Ys, S = A(q), A(base), A("y"), A("s2"); Er = Ys - Bs; In = np.isfinite(Er) & np.isfinite(Q); past = pd.period_range(idx[0] - 120, idx[-1], freq="M"); R = np.column_stack([Y[k].reindex(past).to_numpy(float) for k in ks]); T = len(idx)
    o = {k: np.zeros((T, 3)) for k in kinds}; n = In.sum(1)
    for t in range(T):
        on = In[t]; M = on.sum(); qq = np.where(np.abs(Q[t, on]) < 1e-8, 0., Q[t, on])
        if M == 0 or not qq.any(): continue
        ee, s, r = Er[t, on], S[t, on], R[t:t + 120][:, on]; C = correlations(r) if variance == "cautious" else None; var = (lambda w: cautious(w, s, r, C)) if variance == "cautious" else (lambda w: max_var(r @ w)); a = qq / s; ve = var(a); eP, qP = a @ ee, a @ qq
        for k in kinds:
            if k == "portfolio": x = (eP * qP / ve, qP * qP / ve, qP * qP / ve)
            elif k == "standardised": x = (eP / M, qP / M, ve / M ** 2)
            elif k == "efficient": z = qq != 0; w = np.zeros(M); w[z] = efficient(qq[z], s[z], r[:, z]); v = var(w); x = ((w @ ee) * (w @ qq) / v, (w @ qq) ** 2 / v, (w @ qq) ** 2 / v)
            else: w = {"raw": qq / M, "common": np.full(M, qq.mean() / M), "cross": (qq - qq.mean()) / M}[k]; x = (w @ ee, w @ qq, var(w))
            if x[1] > 1e-14: o[k][t] = x
    return {k: pd.DataFrame(v, index=idx, columns=["X", "b", "s2"]) for k, v in o.items()}, pd.Series(n, index=idx)


def as_portfolio(d):
    """(e, q, v) for the gate: the stream as the error and the correction of one portfolio"""
    return d.X.to_numpy(), d.b.to_numpy(), np.where(d.b > 0, d.s2, 1.)


def summary(d, alpha=.05, c=1., damped=False):
    """everything reported for one stream: estimate, persistent claims, average claims at the end and when they were settled"""
    e = estimate(d.X, d.b, d.s2); x, q, v = as_portfolio(d); g = gate(x, q, v, damped, c, alpha); L, U = average_bounds(d.X, d.b, d.s2, alpha, c); s = np.sqrt(v); at = lambda k: str(d.index[k - 1]) if k > 0 else "no"; bb = d.b.mean()
    o = dict(e, opened=first(g["opened"])[0], lower=g["lower"][-1], upper=g["upper"][-1], full_persistent=first(g["upper"] <= .5 + 1e-9)[0], half_persistent=first(g["upper"] <= .25 + 1e-9)[0], avg_lower=L[-1], avg_upper=U[-1], full_average=first(U <= .5)[0], full_average_for_good=first(U <= .5)[1], half_average=first(U <= .25)[0], half_average_for_good=first(U <= .25)[1], any_average=first(U <= 0)[0], c_rejected=monitor(d.X, d.b, d.s2), mean_b=bb)
    for w, nm in ((.5, "half"), (1., "full")): o["gain_" + nm] = bb * (2 * w * e["theta"] - w * w); o["gain_" + nm + "_lower"] = bb * (2 * w * L[-1] - w * w); o["gain_" + nm + "_upper"] = bb * (2 * w * U[-1] - w * w)
    for k in ("opened", "full_persistent", "half_persistent", "full_average", "half_average", "full_average_for_good", "half_average_for_good"): o[k + "_date"] = at(o[k])
    return o
