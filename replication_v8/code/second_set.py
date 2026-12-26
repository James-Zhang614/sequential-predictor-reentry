"""Second set of markets: every country of Global Factor Data outside the 23 developed markets. The design is in plan2.txt, which was written and time-stamped before these rows were analysed.
    python code/second_set.py            writes out/second_*.csv; about one minute"""
import os, sys, time, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, analysis as A, streams as S, developed as dv, markets as mk

DEVELOPED = set(dv.NEW) | {"USA", "JPN", "GBR", "CAN"}
CHECKS = {"c = 1": dict(c=1.), "c = 2": dict(c=2.), "variance and bets of the first plan": dict(c=1., variance="past", damped=False)}
REBUILD = {"at least 50 predictors": dict(least=50)}


def countries(path):
    """three-letter location codes of the market file"""
    with zipfile.ZipFile(path) as z:
        with z.open([n for n in z.namelist() if n.lower().endswith(".csv")][0]) as f: return sorted({str(c).upper() for c in pd.read_csv(f, usecols=["location"]).location.unique() if len(str(c)) == 3})


def main(codes=None, tag="second", label="second set"):
    t0 = time.time(); fm = os.path.join(mk.DATA, dv.MARKET); codes = codes or [c for c in countries(fm) if c not in DEVELOPED]; print(len(codes), "countries:", " ".join(codes))
    Y = {k: v.iloc[:, 0] for k, v in dv.read_jkp(fm, codes).items() if v.shape[1]}; X = {k: v for k, v in dv.read_jkp(os.path.join(mk.DATA, dv.FACTORS), codes).items() if v.shape[1] and k in Y}; D = A.records(X, Y); print("%d countries have ledger months: %s (%.0f s)" % (len(D), " ".join(D), time.time() - t0)); os.makedirs("out", exist_ok=True)
    B = A.by_market(D); B.to_csv("out/%s_markets.csv" % tag, index=False); T, Z, L, change, M = A.study(D, Y, label, kinds=S.TARGETS); first = {"dropped, on Lasso": A.CANDIDATES["dropped, on Lasso"]}; T["design"] = "reference"; rows = [T]
    for nm, kw in CHECKS.items(): x = A.study(D, Y, label, first, ci=False, **kw)[0]; x["design"] = nm; rows.append(x)
    for nm, kw in REBUILD.items(): x = A.study(A.records(X, Y, **kw), Y, label, first, ci=False)[0]; x["design"] = nm; rows.append(x)
    x = A.study(A.records({k: v.shift(1) for k, v in X.items()}, Y), Y, label, first, ci=False)[0]; x["design"] = "one more month of lag"; rows.append(x); T = pd.concat(rows); T.to_csv("out/%s_streams.csv" % tag, index=False); L.to_csv("out/%s_losses.csv" % tag, index=False)
    o = []
    for (nm, k), z in Z.items():
        if k in ("portfolio", "raw"): l, u = S.average_bounds(z.X, z.b, z.s2, A.ALPHA, A.C); g = S.gate(*S.as_portfolio(z), damped=True, c=A.C, alpha=A.ALPHA); o.append(z.assign(candidate=nm, target=k, avg_lower=l, avg_upper=u, lower=g["lower"], upper=g["upper"], log_sym=g["ledgers"][:, 0], log_var=g["ledgers"][:, 1]))
    pd.concat(o).rename_axis("month").to_csv("out/%s_monthly.csv" % tag); change.columns = [" | ".join(c) for c in change.columns]; pd.concat([change, M.add_prefix("mse_")], axis=1).rename_axis("month").to_csv("out/%s_changes.csv" % tag)
    p = T[(T.design == "reference") & (T.candidate == "dropped, on Lasso")].set_index("target"); q = p.loc["portfolio"]; r = p.loc["raw"]
    print("PRIMARY ANSWERS\nQ1 gate opens: %s\nQ2 portfolio, average alignment %.3f (Newey-West %.3f) from %.0f units, bounds [%.3f, %.3f]: full exposure helped on average %s, half exposure %s\nQ3 average market, alignment %.3f (%.3f), bounds [%.3f, %.3f]: full %s, half %s" % ("yes, " + q.opened_date if q.opened > 0 else "no", q.theta, q.hac, q.clock, q.avg_lower, q.avg_upper, "rejected" if q.avg_upper <= .5 else "not rejected", "rejected" if q.avg_upper <= .25 else "not rejected", r.theta, r.hac, r.avg_lower, r.avg_upper, "rejected" if r.avg_upper <= .5 else "not rejected", "rejected" if r.avg_upper <= .25 else "not rejected")); print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rehearsal": main(list(dv.NEW), "rehearsal", "first set")          # the same script on the markets of the first plan
    else: main()
