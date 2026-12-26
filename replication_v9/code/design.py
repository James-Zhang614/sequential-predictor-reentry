"""Quantities that are known before any forecast is compared with an outcome: availability, size, timing and speed of the evidence, and the horizons that follow.
The first 36 months of a ledger give the plan that a forecaster could have made then; the whole ledger gives the retrospective illustration.
Also the Newey-West errors of the pooled alignments for other bandwidths.
    python code/design.py             after all_panels.py; writes out/design.csv, hac.csv, bounds_monthly.csv, market_gates.csv and centre.csv"""
import math, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, streams as S, evidence_gate as G

keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.exists(os.path.join(keep, "panels6.pkl")) else "out"
D, Y = pickle.load(open(os.path.join(keep, "panels6.pkl"), "rb")); Z = pickle.load(open(os.path.join(keep, "streams_all.pkl"), "rb"))


def quantities(q, v, credible=.01):
    """q: correction, v: variance estimate, both known before the month; months with q = 0 are inactive"""
    d = G.design_check(np.asarray(q, float), np.asarray(v, float), credible); s, f = d["months_some_weight"]; a, b = d["months_full_exposure_if_perfect"]
    return dict(months=len(q), availability=d["availability"], ratio=d["correction_to_error_ratio"], timing=d["timing_factor"], rate_year=12 * d["information_per_month"], cap=d["weight_cap"], some_strict=s / 12, some_fixed=f / 12, full_strict=a / 12, full_fixed=b / 12)


def series(d): g = d[d.in_ledger]; q = g.q.to_numpy(float); q = np.where(np.abs(q) < 1e-8, 0., q); return q, g.s2.to_numpy(float)
def stream(z): return np.sqrt(z.b.to_numpy(float)), np.ones(len(z))                       # portfolio target: risk in units of the portfolio's own variance


if __name__ == "__main__":
    rows = []; case = {"US index, anomaly portfolios": series(D["development"]["USA"] if "USA" in D["development"] else D["development"][list(D["development"])[0]]), "US index, own history since 1946": series(D["US market"]["US"]), "First set, portfolio": stream(Z["first set"]["portfolio"]), "Second set, portfolio": stream(Z["second set"]["portfolio"]), "US industries, portfolio": stream(Z["industries"]["portfolio"])}
    for nm, (q, v) in case.items():
        for lab, n in (("first 36 months", 36), ("whole ledger", len(q))):
            if (q[:n] != 0).any(): rows.append(dict(case=nm, record=lab, **quantities(q[:n], v[:n])))
    for p in ("first set", "second set"):
        o = pd.DataFrame([quantities(*series(d)) for d in D[p].values() if (series(d)[0] != 0).any()]); rows.append(dict(case="Median single market, " + p, record="whole ledger", **o.median().to_dict()))
    T = pd.DataFrame(rows); T.to_csv("out/design.csv", index=False); pd.set_option("display.width", 250, "display.max_columns", 30); print(T.round(3).to_string())
    o = []                                                                       # each market on its own, reference design
    for p in ("first set", "second set"):
        for k, d in D[p].items(): q, v = series(d); e = d[d.in_ledger].e.to_numpy(float); g = S.gate(e, q, v, damped=True, c=1.5, alpha=.05); o.append(dict(panel=p, market=k, opened=S.first(g.get("opened", np.zeros(len(q), bool)))[0], lower=g["lower"][-1], upper=g["upper"][-1], full_persistent=S.first(g["upper"] <= .5 + 1e-9)[0], half_persistent=S.first(g["upper"] <= .25 + 1e-9)[0]))
    O = pd.DataFrame(o); O.to_csv("out/market_gates.csv", index=False); print("markets whose own gate opens:", O[O.opened > 0].market.tolist(), "| own record rejects full exposure in every month:", O[O.full_persistent > 0].market.tolist())
    o = []                                                                       # the centre of the average bounds
    for p in ("first set", "second set"):
        for k in ("portfolio", "raw"):
            z = Z[p][k]
            for cen in (0., .25, .5): lo, up = S.average_bounds(z.X, z.b, z.s2, .05, 1.5, centre=cen); o.append(dict(panel=p, target=k, centre=cen, avg_lower=lo[-1], avg_upper=up[-1], full_average=S.first(up <= .5)[1], half_average=S.first(up <= .25)[1]))
    O = pd.DataFrame(o); O.to_csv("out/centre.csv", index=False); print(O.round(3).to_string())
    m = []
    for p in ("first set", "second set"):
        for k in ("portfolio", "raw", "cross"):
            z = Z[p][k]; lo, up = S.average_bounds(z.X, z.b, z.s2, .05, 1.5); g = S.gate(*S.as_portfolio(z), damped=True, c=1.5, alpha=.05); m.append(z.assign(panel=p, target=k, estimate=z.X.cumsum() / z.b.cumsum().replace(0, np.nan), avg_lower=lo, avg_upper=up, lower=g["lower"], upper=g["upper"], information=np.where(z.b > 0, z.b ** 2 / z.s2.where(z.b > 0, 1.), 0.).cumsum()))
    pd.concat(m).rename_axis("month").to_csv("out/bounds_monthly.csv")
    h = []
    for p in ("development", "first set", "second set", "all markets", "US market", "industries"):
        for k in ("portfolio", "raw"):
            z = Z[p][k]; h.append(dict(panel=p, target=k, theta=S.estimate(z.X, z.b, z.s2)["theta"], information=S.estimate(z.X, z.b, z.s2)["se"], **{"lags%d" % l: S.estimate(z.X, z.b, z.s2, lags=l)["hac"] for l in (0, 3, 6, 12, 24)}))
    H = pd.DataFrame(h); H.to_csv("out/hac.csv", index=False); print(H.round(4).to_string())
