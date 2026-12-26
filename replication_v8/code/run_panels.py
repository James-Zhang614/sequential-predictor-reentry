"""Section 7 from the raw files: four development markets, the eighteen new markets of plan.txt, the US market and twelve industries.
    python code/run_panels.py        about one minute on four cores; writes out/*.csv.  The runs with known truth are in run_truth.py."""
import math, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat
from core import *
import markets as mk, panel as pn, developed as dv, updates as up, later as lt, developed_checks as dc

COUNTRY = dict(AUS="Australia", AUT="Austria", BEL="Belgium", CHE="Switzerland", DEU="Germany", DNK="Denmark", ESP="Spain", FIN="Finland", FRA="France", HKG="Hong Kong", IRL="Ireland", ISR="Israel", ITA="Italy", NLD="Netherlands", NOR="Norway", NZL="New Zealand", PRT="Portugal", SGP="Singapore", SWE="Sweden")
series = lambda y: y if isinstance(y, pd.Series) else y.iloc[:, 0]

def four(): XY = {k: mk.load(k) for k in mk.FIRST}; return {k: v[0] for k, v in XY.items()}, {k: series(v[1]) for k, v in XY.items()}, {k: mk.forecast(*XY[k], mk.FIRST[k])[0] for k in XY}

def new():
    x = dv.read_jkp(os.path.join(mk.DATA, dv.FACTORS), dv.NEW); y = {k: series(v) for k, v in dv.read_jkp(os.path.join(mk.DATA, dv.MARKET), dv.NEW).items()}
    first = {k: dv.entry(x[k], y[k]) for k in dv.NEW}; first = {k: v for k, v in first.items() if v is not None}; return x, y, first, dv.build(x, y, first)

def monthly(P, g, name):
    v = np.maximum(P.s2, P.v2); T = len(P); o = pd.DataFrame(dict(e=P.e, q=P.q, s2=v, info=np.where(P.q != 0, P.q ** 2 / v, 0).cumsum(), lower=g["lower"][1:], upper=g["upper"][1:], logE_sym=g["logE"][1:, 0], logE_var=g["logE"][1:, 1]), index=pd.Index(P.index.astype(str), name="month")); o.round(8).to_csv("out/monthly_%s.csv" % name)

def rule_rows(L, panel, mse):
    out = []
    for r in L.columns: x = L[r].to_numpy(); a, b = pn.block_ci(x) if np.any(x) else (0., 0.); out.append(dict(panel=panel, rule=r, change=x.mean(), lo=a, hi=b, percent=100 * x.mean() / mse, months=len(x)))
    return out

def scored(D, t0=78): return pd.concat([d.iloc[t0:].assign(series=k) for k, d in D.items()])
def by_month(z, col): return z.groupby(level=0)[col].mean()
def baseline_mse(D): z = scored(D); z["m"], z["l"] = (z.y - z["mean"]) ** 2, z.e ** 2; return by_month(z, "m").mean(), by_month(z, "l").mean()
def each(D, own, names):
    rows = []
    for k, d in D.items():
        e = pn.evidence(d); z = d.iloc[78:]; g = own[k]; rows.append(dict(series=k, name=names[k], first=str(d.index[0]), months=len(d), list_share=float((d.watch > 0).mean()), eligible_first=int(d.eligible.iloc[0]) if "eligible" in d else -1, eligible_last=int(d.eligible.iloc[-1]) if "eligible" in d else -1, info=e["info"], theta=e["theta"], se=e["se"], se_robust=e["se_robust"], claimed=float((d.q[d.q != 0] ** 2).mean() / (d.e[d.q != 0] ** 2).mean()),
                         mse_mean=float(((z.y - z["mean"]) ** 2).mean()), mse_lasso=float((z.e ** 2).mean()), half=float(((.5 * z.q) ** 2 - z.q * z.e).mean()), full=float((z.q ** 2 - 2 * z.q * z.e).mean()), opened=int(g["opened"][0] >= 0), full_out=dv.when(.5, g, d)[0] or "no", upper=g["upper"][-1]))
    return pd.DataFrame(rows)
def heterogeneity(T): p = (T["info"] * T.theta).sum() / T["info"].sum(); q = float((T["info"] * (T.theta - p) ** 2).sum()); return dict(Q=q, df=len(T) - 1, p=float(1 - stats.chi2.cdf(q, len(T) - 1)), theta_separate=p, sum_info=float(T["info"].sum()))

if __name__ == "__main__":
    t0 = time.time(); os.makedirs("out", exist_ok=True); S, R, H, later = [], [], [], {}
    X4, Y4, D4 = four(); XN, YN, first, DN = new(); print("records built %.0f s" % (time.time() - t0))
    # ---- comparison of the four markets with the monthly output of the earlier study ----
    if os.path.exists("data/v3_reference.csv"):
        ref = pd.read_csv("data/v3_reference.csv"); ref["month"] = pd.PeriodIndex(ref.month, freq="M"); rows = []
        for k, d in D4.items():
            r = ref[ref.market == k].set_index("month").loc[d.index]; g = pn.gate(d); w = g["W"][RULES.index("state_v3")][:len(d)]
            rows.append(dict(market=k, months=len(d), mean=(r["mean"] - d["mean"]).abs().max(), lasso=(r.lasso - d.base).abs().max(), correction=(r.correction - d.q).abs().max(), adaptive_weight=float(np.nanmax(np.abs(r.adaptive_weight.to_numpy() - w)[(np.arange(len(d)) >= 78) & (d.q != 0).to_numpy()])), selected=int((r.selected != d.active).sum()), watched=int((r.watched != d.watch).sum()), penalty=int((~np.isclose(r.penalty, d.penalty)).sum())))
        pd.DataFrame(rows).to_csv("out/four_markets_replication.csv", index=False); print(pd.DataFrame(rows).to_string())
    # ---- ledgers ----
    names4 = mk.NAMES; P4, g4 = dv.summarise(D4, Y4); L4, own4 = dv.rule_losses(D4, P4, g4); PN, gN = dv.summarise(DN, YN); LN, ownN = dv.rule_losses(DN, PN, gN); DA = {**D4, **DN}; YA = {**Y4, **YN}; PA, gA = dv.summarise(DA, YA)
    T4, TN = each(D4, own4, names4), each(DN, ownN, COUNTRY); T4["entry"] = [mk.FIRST[k] for k in D4]; TN["entry"] = [str(first[k]) for k in DN]; T4.to_csv("out/four_markets.csv", index=False); TN.to_csv("out/developed_markets.csv", index=False)
    for k, d in D4.items(): S.append(lt.describe(d, names4[k])[0])
    S.append(lt.describe(P4, "four markets")[0]); S.append(lt.describe(PN, "new markets")[0]); S.append(lt.describe(PA, "all 22 markets")[0]); monthly(P4, g4, "four"); monthly(PN, gN, "new"); monthly(PA, gA, "all"); pd.read_csv("out/monthly_new.csv")[["e", "q", "s2"]].to_csv("out/example_ledger.csv", index=False)
    late = {k: d.loc[mk.SCORED[k]:] for k, d in D4.items()}; w = pd.period_range("2012-01", dv.END, freq="M"); x = pn.pool({k: d.loc["2012-01":] for k, d in D4.items()}, Y4, w); e = pn.evidence(x); later.update(four_2012_info=e["info"], four_2012_theta=e["theta"], four_2012_se=e["se"], four_2012_robust=e["se_robust"])
    pd.DataFrame([dict(market=k, **{c: pn.evidence(d)[c] for c in ("months", "list_months", "info", "theta", "se", "se_robust")}, claimed=float((d.q[d.q != 0] ** 2).mean() / (d.e[d.q != 0] ** 2).mean())) for k, d in late.items()]).to_csv("out/four_markets_scored.csv", index=False)
    for nm, T in (("four markets", T4), ("new markets", TN), ("all 22 markets", pd.concat([T4, TN]))): H.append(dict(panel=nm, **heterogeneity(T)))
    for nm, D, L_ in (("four markets", D4, L4), ("new markets", DN, LN)): a, b = baseline_mse(D); R += rule_rows(L_, nm, b); later["mse_mean " + nm], later["mse_lasso " + nm] = a, b
    each4 = [dict(market=k, rule=r, change=x.mean(), lo=pn.block_ci(x)[0] if np.any(x) else 0., hi=pn.block_ci(x)[1] if np.any(x) else 0.) for k, d in D4.items() for r, x in pn.losses(d, own4[k]["W"], np.arange(len(d)) >= 78).items()]; pd.DataFrame(each4).to_csv("out/four_markets_rules.csv", index=False)
    LN.index = LN.index.astype(str); LN.to_csv("out/losses_new.csv"); later["better_mean"] = int((TN.mse_mean < TN.mse_lasso).sum()); print("markets %.0f s" % (time.time() - t0))
    # ---- US market and industries ----
    F = up.factors(); I = mk.french_monthly(os.path.join(mk.DATA, "12_Industry_Portfolios_CSV.zip"), "NoDur"); M = up.market(F); gM = pn.gate(M); S.append(lt.describe(M, "US market")[0]); monthly(M, gM, "market"); m = np.arange(len(M)) >= 78
    LM = pd.DataFrame(pn.losses(M, gM["W"], m), index=M.index[78:]); a, b = baseline_mse({"US": M}); R += rule_rows(LM, "US market", b); later["mse_mean US market"], later["mse_lasso US market"] = a, b; LM.index = LM.index.astype(str); LM.to_csv("out/losses_market.csv")
    for nm, sel in (("US market, scored months", M.loc["1953-01":]), ("US market, to November 2018", M.loc["1953-01":"2018-11"]), ("US market, new months", M.loc["2018-12":])): S.append(lt.describe(sel, nm)[0])
    D1, Y1 = up.industries(F, I, "1949-01"); P1, g1 = dv.summarise(D1, Y1); L1, own1 = dv.rule_losses(D1, P1, g1); S.append(lt.describe(P1, "industries")[0]); monthly(P1, g1, "industries"); a, b = baseline_mse(D1); R += rule_rows(L1, "industries", b); later["mse_mean industries"], later["mse_lasso industries"] = a, b
    TI = each(D1, own1, {k: k for k in D1}); TI.to_csv("out/industries_each.csv", index=False); H.append(dict(panel="industries", **heterogeneity(TI))); L1.index = L1.index.astype(str); L1.to_csv("out/losses_industries.csv")
    S.append(lt.describe(P1.loc[:"2017-03"], "industries, months of the earlier version")[0]); D0, Y0 = up.industries(F, I, "1926-07"); P0 = pn.pool(D0, Y0); keep = (P0.index <= pd.Period("1968-12", "M")) | (P0.index >= pd.Period("2017-04", "M")); S.append(lt.describe(P0, "industries, all months")[0]); S.append(lt.describe(up.only(P0, keep), "industries, new months")[0])
    for nm, sel in (("industries, 1946-1968", P0.loc[:"1968-12"]), ("industries, 2017-2026", P0.loc["2017-04":])): S.append(lt.describe(sel, nm)[0])
    print("US panels %.0f s" % (time.time() - t0))
    # ---- sensitivity as planned ----
    with Pool(4) as p: pd.DataFrame(p.starmap(dc.variant, [(c, XN, YN) for c in dc.CHECKS])).to_csv("out/developed_sensitivity.csv", index=False)
    # ---- checks added after the results were known ----
    idx = PN.index; more = []
    for nm, D, Y in (("new markets", DN, YN), ("four markets", D4, Y4), ("industries", D1, Y1)): more.append(dict(panel=nm, question="dropped predictors", **lt.gls(D, Y, dv.summarise(D, Y)[0].index)))
    for nm, D, Y in (("new markets", DN, YN), ("four markets", D4, Y4), ("industries", D1, Y1), ("US market", {"US": M}, {"US": F["Mkt-RF"]})):
        Z = lt.lasso_against_mean(D); PZ = pn.pool(Z, Y); S.append(lt.describe(PZ, "Lasso against the mean, " + nm)[0])
        if len(D) > 1: more.append(dict(panel=nm, question="Lasso against the mean", **lt.gls(Z, Y, PZ.index)))
    pd.DataFrame(more).to_csv("out/best_combination.csv", index=False)
    more_h = {nm: lt.one_alignment(D, Y, pn.pool(D, Y).index) for nm, D, Y in (("new markets", DN, YN), ("four markets", D4, Y4), ("industries", D1, Y1))}
    ref_ = []
    for nm, D, Y in (("new markets", DN, YN), ("four markets", D4, Y4), ("industries", D1, Y1)):          # efficient weights and damped bets
        P = pn.pool(D, Y); W = lt.efficient(D, Y, P.index); at = lambda i: str(P.index[i - 1]) if i > 0 else "no"
        for w, Z in (("simple", P), ("efficient", W)):
            v = np.maximum(Z.s2, Z.v2).to_numpy(); e = pn.evidence(Z)
            for damp in (False, True): g = lt.gate_np(Z.e, Z.q, v, damp); ref_.append(dict(panel=nm, weights=w, bets="damped" if damp else "fixed", **{c: e[c] for c in ("info", "theta", "se", "se_robust", "se_hac", "sq_std")}, opened=at(g["opened"]), full_out=at(g["full_out"]), full_out_months=g["full_out"], half_out=at(g["half_out"]), half_out_months=g["half_out"], lower=g["lower"], upper=g["upper"], model_info=float(W.model_info.sum()), model_best=float(W.model_best.sum())))
    pd.DataFrame(ref_).to_csv("out/refined.csv", index=False)
    for nm, D, Y in (("new markets", DN, YN), ("four markets", D4, Y4)):
        for k, o in lt.split(D, Y, pn.pool(D, Y).index).items(): S.append(lt.describe(o, "%s, %s part" % (nm, k))[0])
    for c in (1.5, 2.): S.append(lt.describe(PN, "new markets, c = %g" % c, cvar=c)[0])
    for nm, col in (("120-month variance only", "s2"), ("12-month variance only", "v2")): Z = PN.copy(); Z["s2"] = Z["v2"] = PN[col]; S.append(lt.describe(Z, "new markets, " + nm)[0])
    lt.periods(PN, [("2005-12", "2010-12"), ("2011-01", "2015-12"), ("2016-01", "2020-12"), ("2021-01", "2025-12")]).to_csv("out/developed_periods.csv", index=False)
    out = [(k, pn.evidence(pn.pool({x: DN[x] for x in DN if x != k}, {x: YN[x] for x in DN if x != k}))) for k in DN]; pd.DataFrame([dict(left_out=k, theta=e["theta"], se=e["se"]) for k, e in out]).to_csv("out/developed_leave_one_out.csv", index=False)
    v = np.maximum(PN.s2, PN.v2); th = pn.evidence(PN)["theta"]; o = (PN.q * (PN.e - th * PN.q) / v).abs().sort_values(ascending=False).index; pd.DataFrame([dict(dropped=n, **{c: pn.evidence(PN.drop(o[:n]))[c] for c in ("theta", "se")}) for n in (0, 1, 3, 5, 10)]).to_csv("out/developed_influence.csv", index=False)
    U = lt.utility(DN); q = [dict(rule=k, level=12 * U[k].mean(), against_lasso=12 * (U[k] - U["lasso"]).mean(), lo=12 * pn.block_ci((U[k] - U["lasso"]).to_numpy())[0] if k != "lasso" else 0., hi=12 * pn.block_ci((U[k] - U["lasso"]).to_numpy())[1] if k != "lasso" else 0.) for k in U]; pd.DataFrame(q).to_csv("out/developed_utility.csv", index=False)
    print("later checks %.0f s" % (time.time() - t0))
    # ---- scikit-learn audit and random lists of the same length ----
    mem = []
    for nm, X, Y, D, f in (("new markets", XN, YN, DN, first), ("four markets", X4, Y4, D4, mk.FIRST)):
        with Pool(4) as p: res = p.map(lt.membership, [(k, X[k], Y[k], D[k], str(f[k]), 200) for k in D], chunksize=1)
        mem += [dict(panel=nm, **r[1]) for r in res]; Q = {r[0]: r[2] for r in res}; rows = []
        for b in range(200):
            Z = {k: D[k].assign(q=Q[k][:, b]) for k in D}; e = pn.evidence(pn.pool(Z, Y)); z = scored(Z); z["h"] = (.5 * z.q) ** 2 - z.q * z.e; rows.append(dict(draw=b, theta=e["theta"], se=e["se"], info=e["info"], half=by_month(z, "h").mean()))
        pd.DataFrame(rows).to_csv("out/random_lists_%s.csv" % nm.split()[0], index=False)
    pd.DataFrame(mem).to_csv("out/audit_sklearn.csv", index=False); print("random lists %.0f s" % (time.time() - t0))
    pd.DataFrame(S).to_csv("out/ledgers.csv", index=False); pd.DataFrame(R).to_csv("out/rules.csv", index=False); pd.DataFrame([dict(h, **more_h.get(h["panel"], {})) for h in H]).to_csv("out/heterogeneity.csv", index=False); pd.Series(later, name="value").rename_axis("item").to_csv("out/items.csv"); print("done %.0f s" % (time.time() - t0))
