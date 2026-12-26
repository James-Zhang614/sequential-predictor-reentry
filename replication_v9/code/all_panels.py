"""Every panel under the reference design of plan2.txt, the first plan next to its real-time version, block lengths, and the evidence on the variance estimate.
    python code/all_panels.py          after second_set.py; writes out/panels_*.csv and .cache or out/panels.pkl; about two minutes"""
import math, os, pickle, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, analysis as A, streams as S, developed as dv, markets as mk, updates as up, realtime as R, second_set as ss
from panel import block_ci

def series(y): return y if isinstance(y, pd.Series) else y.iloc[:, 0]
def load():
    """raw data of all panels: predictors X and complete return series Y"""
    p = lambda f: os.path.join(mk.DATA, f); o = {}; codes = [c for c in ss.countries(p(dv.MARKET)) if c not in ss.DEVELOPED]
    for nm, cs in (("first set", dv.NEW), ("second set", codes)): Y = {k: series(v) for k, v in dv.read_jkp(p(dv.MARKET), cs).items() if v.shape[1]}; o[nm] = ({k: v for k, v in dv.read_jkp(p(dv.FACTORS), cs).items() if v.shape[1] and k in Y}, Y)
    XY = {k: mk.load(k) for k in mk.FIRST}; o["development"] = ({k: v[0] for k, v in XY.items()}, {k: series(v[1]) for k, v in XY.items()}); return o
def us():
    F = up.factors(); I = mk.french_monthly(os.path.join(mk.DATA, "12_Industry_Portfolios_CSV.zip"), "NoDur"); X = up.predictors(F); ok = X.notna().all(axis=1); y = F["Mkt-RF"]; Y = I[up.IND].loc["1949-01":].sub((F["Mkt-RF"] + F["RF"]).reindex(I[up.IND].loc["1949-01":].index), axis=0); Z = pd.concat([X.reindex(Y.index)] + [Y.rolling(h).sum().add_suffix("_%d" % h) for h in up.HOR], axis=1)
    D = {"US": A.add(R.record(X[ok], y[ok], X.index[ok][0] + 121, F.index[-1], least=1, rivals=True))}; k = Z.notna().all(axis=1); J = {c: A.add(R.record(Z[k], Y[c][k], Z.index[k][0] + 121, F.index[-1], least=1, rivals=True)) for c in up.IND}; return D, {"US": y}, J, {c: Y[c] for c in up.IND}

if __name__ == "__main__":
    t0 = time.time(); raw = load(); D, Y = {}, {}
    for nm in ("first set", "second set"): D[nm], Y[nm] = A.records(*raw[nm], *(("2000-07",) if nm == "first set" else ())), raw[nm][1]
    X4, Y4 = raw["development"]; D["development"] = {k: A.add(R.record(X4[k], Y4[k], mk.FIRST[k], "2025-12", rivals=True)) for k in X4}; Y["development"] = Y4; D["US market"], Y["US market"], D["industries"], Y["industries"] = us()
    D["all markets"], Y["all markets"] = ({k: v for nm in ("development", "first set", "second set") for k, v in x[nm].items()} for x in (D, Y)); keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.isdir(keep) else "out"; pickle.dump((D, Y), open(os.path.join(keep, "panels6.pkl"), "wb")); print("records %.0f s" % (time.time() - t0))
    T, L, M, first = [], [], [], {"dropped, on Lasso": A.CANDIDATES["dropped, on Lasso"]}; Zs = {}; kinds = lambda nm: S.TARGETS if len(D[nm]) > 1 else ("portfolio", "raw")
    for nm in D:
        t, Z, l, ch, m = A.study(D[nm], Y[nm], nm, kinds=kinds(nm)); t["design"] = "reference"; T.append(t); L.append(l); M.append(dict(panel=nm, months=len(m), series=len(D[nm]), series_months=sum(int(d.in_ledger.sum()) for d in D[nm].values()), **m.mean().to_dict())); Zs[nm] = {k[1]: z for k, z in Z.items() if k[0] == "dropped, on Lasso"}; Zs[nm, "Lasso"] = {k[1]: z for k, z in Z.items() if k[0] == "Lasso, on mean"}
        for lab, kw in {"c = 1": dict(c=1.), "c = 2": dict(c=2.), "c = 3": dict(c=3.), "first plan": dict(c=1., variance="past", damped=False)}.items(): t = A.study(D[nm], Y[nm], nm, first, kinds=kinds(nm), ci=False, **kw)[0]; t["design"] = lab; T.append(t)
        ch.columns = [" | ".join(c) for c in ch.columns]; pd.concat([ch, m.add_prefix("mse_")], axis=1).rename_axis("month").to_csv("out/panels_changes_%s.csv" % nm.replace(" ", "_")); print(nm, "%.0f s" % (time.time() - t0), flush=True)
    pd.concat(T).to_csv("out/panels_streams.csv", index=False); pd.concat(L).to_csv("out/panels_losses.csv", index=False); pd.DataFrame(M).to_csv("out/panels_mse.csv", index=False); pickle.dump(Zs, open(os.path.join(keep, "streams_all.pkl"), "wb"))
    pd.concat([A.by_market(D[nm]).assign(panel=nm) for nm in D if nm != "all markets"]).to_csv("out/panels_markets.csv", index=False)
    # block lengths
    rows = []
    for nm in D:
        ch = pd.read_csv("out/panels_changes_%s.csv" % nm.replace(" ", "_"), index_col=0)
        for c in ("dropped, on Lasso", "Lasso, on mean"):
            for r in ("half", "full"):
                v = ch["%s | %s" % (c, r)].fillna(0.).to_numpy()
                for b in (3, 6, 12, 24, 36): lo, hi = block_ci(v, L=b); rows.append(dict(panel=nm, candidate=c, rule=r, block=b, change=v.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv("out/panels_blocks.csv", index=False)
    # is the variance estimate adequate where the information is?
    rows = []
    for nm in D:
        for var in ("past", "cautious"):
            Z = S.targets(D[nm], Y[nm], A.calendar(D[nm]), kinds=kinds(nm), variance=var)[0]
            for k, z in Z.items():
                z = z[z.b > 0]; r = z.X ** 2 / z.s2; i = z.b ** 2 / z.s2; q = pd.qcut(i.rank(method="first"), 4, labels=False); w = z.s2; a = float((w * r).sum() / w.sum()); rows.append(dict(panel=nm, variance=var, target=k, ratio=float(r.mean()), weighted=a, weighted_se=float(np.sqrt((w ** 2 * (r - a) ** 2).sum()) / w.sum()), **{"q%d" % (j + 1): float(r[q == j].mean()) for j in range(4)}, skew=float(pd.Series(np.sign(z.X) * np.sqrt(r)).skew()), kurt=float(pd.Series(np.sign(z.X) * np.sqrt(r)).kurt() + 3), rejected=S.monitor(z.X, z.b, z.s2)))
    pd.DataFrame(rows).to_csv("out/panels_variance.csv", index=False)
    # the first plan and its real-time version
    x0 = {k: dv.entry(raw["first set"][0][k], Y["first set"][k]) for k in dv.NEW}; O = {k: A.add(R.record(raw["first set"][0][k], Y["first set"][k], f, "2025-12", rivals=True)) for k, f in x0.items() if f is not None}; rows = []
    for ent, d in (("first plan", O), ("real time", D["first set"])):
        for lab, kw in (("first plan", dict(c=1., variance="past", damped=False)), ("reference", {})): t = A.study(d, Y["first set"], "first set", first, kinds=S.TARGETS, **kw); u = t[0]; u["entry"], u["design"] = ent, lab; l = t[2].set_index("rule"); u["change_half"], u["change_full"], u["markets"], u["market_months"] = l.change["half"], l.change["full"], len(d), sum(int(v.in_ledger.sum()) for v in d.values()); rows.append(u)
    pd.concat(rows).to_csv("out/realtime_entry.csv", index=False); print("done %.0f s" % (time.time() - t0))
