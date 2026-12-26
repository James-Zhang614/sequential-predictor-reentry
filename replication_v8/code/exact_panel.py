"""The whole procedure with an exactly known alignment.  Predictors, availability, volatilities and correlations are those of the nineteen markets of the first set;
returns are simulated month by month: the rolling Lasso, its penalty, the watchlist and the correction are computed from the simulated past, and the next return is
    y = base forecast + theta * correction + sigma * eps,
so that the conditional mean of the forecast error is theta * correction and its conditional variance is sigma^2, both known exactly.
    python code/exact_panel.py [runs]        writes out/exact_runs.csv and the monthly streams (.cache/exact_monthly.npz or out/)"""
import math, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, realtime as R, streams as S, developed as dv, markets as mk
from core import first_t

CASES = {"useless": 0., "half right": .5, "perfect": 1., "perfect in half of the markets": "mixed", "perfect until 2012, then useless": "decay", "useless until 2012, then perfect": "onset"}
G = {}

def setup():
    p = lambda f: os.path.join(mk.DATA, f); Y = {k: v.iloc[:, 0] for k, v in dv.read_jkp(p(dv.MARKET), dv.NEW).items()}; X = dv.read_jkp(p(dv.FACTORS), dv.NEW); end = pd.Period("2025-12", "M"); M = {}
    for k in dv.NEW:
        a = max(max(X[k].index[0], Y[k].index[0]) + 121, pd.Period("2000-07", "M")); idx = pd.period_range(a - 121, end, freq="M"); x, y = X[k].reindex(idx).to_numpy(float), Y[k].reindex(idx).to_numpy(float); n, ok = R.windows(x, y); M[k] = (idx, x, ok)
    cal = pd.period_range(min(v[0][0] for v in M.values()), end, freq="M"); A = pd.concat([Y[k].reindex(cal) for k in dv.NEW], axis=1).dropna().to_numpy(float); sd = np.array([np.nanstd(Y[k].reindex(cal).to_numpy(float)) for k in dv.NEW]); G.update(M=M, cal=cal, chol=np.linalg.cholesky(S.correlations(A)), sd=sd, months=len(A), corr=S.correlations(A))


def shocks(rng, df=5., a=.08, b=.90):
    """multivariate t5 innovations with the shrunk correlations of the actual returns and GARCH(1,1) volatility in every market"""
    T, K = len(G["cal"]), len(G["sd"]); s2 = G["sd"] ** 2; h = s2.copy(); xi = np.zeros((T, K)); v = np.zeros((T, K))
    for t in range(-100, T):
        e = G["chol"] @ rng.standard_normal(K) / math.sqrt(rng.chisquare(df) / df) * math.sqrt((df - 2) / df); x = np.sqrt(h) * e
        if t >= 0: xi[t], v[t] = x, h
        h = s2 * (1 - a - b) + a * x * x + b * h
    return xi, v


def simulate(case, seed):
    rng = np.random.default_rng(seed); cal = G["cal"]; xi, v = shocks(rng); T, K = xi.shape; Yy, Q, Er, Mu, S2 = np.full((T, K), np.nan), np.zeros((T, K)), np.full((T, K), np.nan), np.zeros((T, K)), np.full((T, K), np.nan); th = CASES[case]; good = rng.permutation(K) < (K + 1) // 2; cut = int(np.argmax(cal >= pd.Period("2013-01", "M")))
    for j, k in enumerate(dv.NEW):
        idx, x, ok = G["M"][k]; o = cal.get_loc(idx[0]); n = len(idx); path = np.zeros(T)
        if th == "mixed": path[:] = float(good[j])
        elif th == "decay": path[:cut] = 1.
        elif th == "onset": path[cut:] = 1.
        else: path[:] = th
        r = R.run(x, .5 + xi[o:, j], ok, mode=2, theta=path[o:], xi=xi[o:, j]); Yy[o:, j] = r["y"]; f = np.isfinite(r["base"]); q = np.where(f, r["q"], 0.); Q[o:, j] = q; Er[o:, j] = np.where(f, r["y"] - r["base"], np.nan); Mu[o:, j] = path[o:] * q; S2[o:, j] = np.fmax(R.trailing(r["y"], 120), R.trailing(r["y"], 12))
        assert np.allclose(Er[o:, j][f], Mu[o:, j][f] + xi[o:, j][f])
    return Yy, Q, Er, Mu, S2


def streams(Yy, Q, Er, Mu, S2):
    """month x (portfolio, raw) x (X, E[X | past], b, cautious variance, variance of the first plan)"""
    In = np.isfinite(Er); a0 = int(np.argmax(In.any(1))); T = len(Yy); o = np.zeros((T - a0, 2, 5))
    for t in range(a0, T):
        on = In[t]; q = np.where(np.abs(Q[t, on]) < 1e-8, 0., Q[t, on])
        if not q.any(): continue
        e, mu, s, r = Er[t, on], Mu[t, on], S2[t, on], Yy[t - 120:t][:, on]; C = S.correlations(r); M = on.sum()
        w = q / s; x, m, b, v1, v0 = w @ e, w @ mu, w @ q, S.cautious(w, s, r, C), S.max_var(r @ w); o[t - a0, 0] = x, m, b, v1, v0; w = q / M; o[t - a0, 1] = w @ e, w @ mu, w @ q, S.cautious(w, s, r, C), S.max_var(r @ w)
    return o


def events(o):
    """what the reference design and the design of the first plan say on one run"""
    f = {}; X, m, b, v1, v0 = o[:, 0].T; on = b > 0; q = np.where(on, b, 0.); tr = lambda v: np.where(on, v, 1.)
    for nm, v, c, damp in (("", tr(v1), 1.5, True), ("plan1_", tr(v0), 1., False)):
        g = S.gate(X, q, v, damp, c); i = q * q / v; z, B = X * q / v, i; L, U = S.average_bounds(z, B, B, c=c); true = np.cumsum(m * q / v) / np.maximum(np.cumsum(B), 1e-300); k = np.cumsum(B) > 0; n = lambda ok: S.first(ok)[0]
        f.update({nm + "info": i.sum(), nm + "theta": z.sum() / i.sum(), nm + "ratio": float((X[on] ** 2 / v[on]).mean()), nm + "ratio_weighted": float((z[on] ** 2).sum() / B.sum()), nm + "opened": n(g["lower"] > 0), nm + "full_approved": n(g["lower"] >= .5 - 1e-9), nm + "full_persistent": n(g["upper"] <= .5 + 1e-9), nm + "half_persistent": n(g["upper"] <= .25 + 1e-9), nm + "miss_lower": float((L[k] > true[k] + 1e-9).any()), nm + "miss_upper": float((U[k] < true[k] - 1e-9).any()),
                  nm + "full_average": n(U <= .5), nm + "half_average": n(U <= .25), nm + "full_average_end": float(U[-1] <= .5), nm + "half_average_end": float(U[-1] <= .25), nm + "gain_some": n(L > 0), nm + "gain_half": n(L >= .25), nm + "gain_full": n(L >= .5), nm + "true_average": true[-1], nm + "avg_lower": L[-1], nm + "avg_upper": U[-1], nm + "t_test": (lambda j: j + 1 if j >= 0 else -1)(first_t(X, q, v))})
        if nm == "": f["info_opened"] = float(i[:f["opened"]].sum()) if f["opened"] > 0 else np.nan
    X, m, b, v1, v0 = o[:, 1].T; on = b > 0; L, U = S.average_bounds(X, b, np.where(on, v1, 0.), c=1.5); true = np.cumsum(m) / np.maximum(np.cumsum(b), 1e-300); k = np.cumsum(b) > 0; f.update(raw_miss_lower=float((L[k] > true[k] + 1e-9).any()), raw_miss_upper=float((U[k] < true[k] - 1e-9).any()), raw_full_end=float(U[-1] <= .5), raw_half_end=float(U[-1] <= .25), raw_gain_some_end=float(L[-1] > 0), raw_theta=X.sum() / b.sum(), raw_true=true[-1], raw_clock=b.sum() ** 2 / np.where(on, v1, 0).sum()); return f


def job(a): case, seed = a; z = simulate(case, seed); o = streams(*z); return dict(case=case, seed=seed, **events(o)), o.astype(np.float32)

if __name__ == "__main__":
    t0 = time.time(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 500; setup(); print("correlations from %d months, mean %.2f" % (G["months"], (G["corr"].sum() - len(G["sd"])) / (len(G["sd"]) * (len(G["sd"]) - 1)))); keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.isdir(keep) else "out"
    jobs = [(c, 1000 * i + s) for i, c in enumerate(CASES) for s in range(n if i < 3 else max(1, 3 * n // 5))]
    with Pool(os.cpu_count() or 2) as p: r = p.map(job, jobs, chunksize=1)
    T = pd.DataFrame([x[0] for x in r]); T.to_csv("out/exact_runs.csv" if n >= 100 else "out/exact_test.csv", index=False)
    if n >= 100: np.savez_compressed(os.path.join(keep, "exact_monthly.npz"), x=np.stack([x[1] for x in r]), case=np.array([j[0] for j in jobs]))
    for c, d in T.groupby("case", sort=False): g = lambda k: (d[k] > 0).mean(); print("%-34s info %.0f | opens %.3f approved %.3f full out %.3f half out %.3f | avg misses %.3f %.3f raw %.3f %.3f | avg full out %.2f half %.2f gain some %.2f full %.2f | t-test %.2f | theta %.2f true %.2f | ratio %.2f %.2f" % (c, d["info"].mean(), g("opened"), g("full_approved"), g("full_persistent"), g("half_persistent"), d.miss_lower.mean(), d.miss_upper.mean(), d.raw_miss_lower.mean(), d.raw_miss_upper.mean(), d.full_average_end.mean(), d.half_average_end.mean(), g("gain_some"), g("gain_full"), g("t_test"), d.theta.mean(), d.true_average.mean(), d.ratio.mean(), d.ratio_weighted.mean()))
    print("%.0f s for %d runs" % (time.time() - t0, len(jobs)))
