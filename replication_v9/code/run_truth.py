"""Actual returns with a known truth: the predictors are shifted against the returns (alignment zero), or theta times the correction is added to the return.
    python code/run_truth.py            200 placebo and 400 planted runs for the new markets and for the industries; about twenty minutes on four cores"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat
from core import *
import markets as mk, panel as pn, developed as dv, developed_checks as dc, updates as up, later as lt, run_panels as rp

B, G = 200, {}
def setup_industries():
    F = up.factors(); I = mk.french_monthly(os.path.join(mk.DATA, "12_Industry_Portfolios_CSV.zip"), "NoDur"); Y = I[up.IND].loc["1949-01":].sub((F["Mkt-RF"] + F["RF"]).reindex(I[up.IND].loc["1949-01":].index), axis=0)
    Z = pd.concat([up.predictors(F).reindex(Y.index)] + [Y.rolling(h).sum().add_suffix("_%d" % h) for h in up.HOR], axis=1); ok = Z.notna().all(axis=1); G.update(Z=Z[ok], Y=Y[ok], full=Y)

def pockets(P): v = np.maximum(P.s2, P.v2).to_numpy(); z = lt.rolling_z(P.e.to_numpy(), P.q.to_numpy(), v); return dict(max_z36=float(np.nanmax(z)), min_z36=float(np.nanmin(z)))      # a window without any information has no value
def four_gates(D, Y, P, head):
    """the gate of the plan and its three refinements on the same run: simple or efficient weights, fixed or damped bets; and the monthly series"""
    W = lt.efficient(D, Y, P.index); rows, keep = [], []
    for nm, Z in (("simple", P), ("efficient", W)):
        v = np.maximum(Z.s2, Z.v2).to_numpy(); e = pn.evidence(Z); keep.append(np.column_stack([Z.e, Z.q, v]).astype(np.float32))
        for damp in (False, True): g = lt.gate_np(Z.e, Z.q, v, damp); rows.append(dict(**head, weights=nm, bets="damped" if damp else "fixed", info=e["info"], theta=e["theta"], se=e["se"], se_robust=e["se_robust"], sq_std=e["sq_std"], **{k: g[k] for k in ("opened", "full_approved", "full_out", "half_out", "lower", "upper")}))
    return rows, np.stack(keep)

def market_run(job):
    k, theta = job; Y = {c: pd.Series(np.roll(dc.G["Y"][c].to_numpy(), k), index=dc.G["cal"]) for c in dc.G["Y"]}; D = {c: mk.forecast(dc.G["X"][c], Y[c], dc.G["first"][c], str(dv.END), inject=theta)[0] for c in Y}
    if theta:
        for c in Y: Y[c].loc[D[c].index] = D[c].y
    P = pn.pool(D, Y); head = dict(shift=k, planted=theta); return dict(**head, **dc.outcome(D, Y), **pockets(P)), *four_gates(D, Y, P, head)

def industry_run(job):
    k, theta = job; Z, Y = G["Z"], G["Y"]; X = np.roll(Z.to_numpy(), k, axis=0); D = {c: up.record(X, Y[c].to_numpy(), Z.index, inject=theta) for c in up.IND}; R = {c: G["full"][c].copy() for c in up.IND}
    if theta:
        for c in R: R[c].loc[D[c].index] = D[c].y
    P = pn.pool(D, R); head = dict(shift=k, planted=theta); return dict(**head, **dc.outcome(D, R), **pockets(P)), *four_gates(D, R, P, head)

def report(T, actual, name):
    for th, d in T.groupby("planted"):
        f = lambda c: (d[c] > 0).mean(); m = lambda c: d[c][d[c] > 0].median()
        print("%s, planted %.1f: alignment %.3f sd %.3f mean se %.3f | opens %.3f (%s) | full approved %.3f (%s) | full out %.3f (%s) | half out %.3f (%s) | conventional %.3f | half %.3f full %.3f adaptive %.3f sceptical %.3f gate %.4f" % (name, th, d.theta.mean(), d.theta.std(), d.se.mean(), f("months_opened"), m("months_opened"), f("months_full_approved"), m("months_full_approved"), f("months_full_excluded"), m("months_full_excluded"), f("months_half_excluded"), m("months_half_excluded"), f("months_repeated_test"), d.d_half.mean(), d.d_full.mean(), d.d_state_v3.mean(), d.d_skeptical.mean(), d.d_pooled_gate.mean()))
    p = T[T.planted == 0]; return dict(panel=name, theta=actual["theta"], percentile=float((p.theta < actual["theta"]).mean()), max_z36=actual["max_z36"], placebo_max_z36_median=float(p.max_z36.median()), placebo_max_z36_95=float(p.max_z36.quantile(.95)), share_placebo_above=float((p.max_z36 >= actual["max_z36"]).mean()), min_z36=actual["min_z36"], share_placebo_below=float((p.min_z36 <= actual["min_z36"]).mean()))

if __name__ == "__main__":
    t0 = time.time(); os.makedirs("out", exist_ok=True); keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.isdir(keep) else "out"; act = []
    XN, YN, first, DN = rp.new(); dc.setup(XN, YN, first); n = len(dc.G["cal"]); use = list(dc.G["Y"]); shifts = [int(k) for k in np.unique(np.linspace(60, n - 60, B).round())]; print(len(use), "markets in the placebo,", len(shifts), "shifts")
    P = pn.pool({c: DN[c] for c in use}, {c: YN[c] for c in use}); a = dict(theta=pn.evidence(P)["theta"], **pockets(P))
    with Pool(os.cpu_count() or 2) as p: r = p.map(market_run, [(k, th) for th in (0., .5, 1.) for k in shifts], chunksize=1)
    T = pd.DataFrame([x[0] for x in r]); T.to_csv("out/truth_new.csv", index=False); np.savez_compressed(os.path.join(keep, "truth_new_monthly.npz"), x=np.stack([x[2] for x in r])); pd.DataFrame([z for x in r for z in x[1]]).to_csv("out/truth_new_gates.csv", index=False); act.append(report(T, a, "new markets")); print("%.0f s" % (time.time() - t0), flush=True)
    setup_industries(); n = len(G["Z"]); shifts = [int(k) for k in np.unique(np.linspace(60, n - 60, B).round())]; F = up.factors(); I = mk.french_monthly(os.path.join(mk.DATA, "12_Industry_Portfolios_CSV.zip"), "NoDur"); D, Y = up.industries(F, I, "1949-01"); P = pn.pool(D, Y); a = dict(theta=pn.evidence(P)["theta"], **pockets(P))
    with Pool(os.cpu_count() or 2) as p: r = p.map(industry_run, [(k, th) for th in (0., .5, 1.) for k in shifts], chunksize=1)
    T = pd.DataFrame([x[0] for x in r]); T.to_csv("out/truth_industries.csv", index=False); np.savez_compressed(os.path.join(keep, "truth_industries_monthly.npz"), x=np.stack([x[2] for x in r])); pd.DataFrame([z for x in r for z in x[1]]).to_csv("out/truth_industries_gates.csv", index=False); act.append(report(T, a, "industries")); pd.DataFrame(act).to_csv("out/truth_actual.csv", index=False); print(pd.DataFrame(act).round(3).T.to_string()); print("%.0f s" % (time.time() - t0))
