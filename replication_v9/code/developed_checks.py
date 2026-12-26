"""Known-truth runs and sensitivity checks for the new developed markets, as listed in plan.txt and deviations.txt."""
import os, sys, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import markets as mk, panel as pn, developed as dv

G = {}
def setup(X, Y, first):
    """common calendar of the placebo: from 120 months before the earliest entry; markets whose returns are complete on it"""
    cal = pd.period_range(min(first.values()) - 120, dv.END, freq="M"); use = [c for c in first if np.isfinite(Y[c].reindex(cal)).all()]
    G.update(X={c: X[c] for c in use}, Y={c: Y[c].reindex(cal) for c in use}, first={c: first[c] for c in use}, cal=cal)

def count(i): return int(i) + 1 if i >= 0 else -1

def outcome(D, Y):
    P, g = dv.summarise(D, Y); e = pn.evidence(P); v = np.maximum(P.s2, P.v2).to_numpy(); L, own = dv.rule_losses(D, P, g)
    out = {k: float(e[k]) for k in ("info", "theta", "se", "se_robust", "sq_std")}
    out.update(months_opened=count(g["opened"][0]), months_full_approved=count(g["opened"][3]), months_full_excluded=dv.when(.5, g, P)[1] or -1, months_half_excluded=dv.when(.25, g, P)[1] or -1, lower=g["lower"][-1], upper=g["upper"][-1],
               months_repeated_test=count(first_t(P.e.to_numpy(), P.q.to_numpy(), v)), info_opened=g["info"][0], info_full_approved=g["info"][3]); k = out["months_full_excluded"]
    out["info_full_excluded"] = float((P.q ** 2 / v)[:k].sum()) if k > 0 else np.nan; out.update({"d_" + n: float(L[n].mean()) for n in ("half", "full", "state_v3", "skeptical", "pooled_gate")}); return out

def shifted(job):
    k, theta = job; Y = {c: pd.Series(np.roll(G["Y"][c].to_numpy(), k), index=G["cal"]) for c in G["Y"]}; D = {c: mk.forecast(G["X"][c], Y[c], G["first"][c], str(dv.END), inject=theta)[0] for c in Y}
    if theta:
        for c in Y: Y[c].loc[D[c].index] = D[c].y
    return dict(shift=k, planted=theta, **outcome(D, Y))

def variant(name, X, Y):
    """one sensitivity check"""
    a = dict(alpha=.05); kw = {}; least = 100
    if name.startswith("alpha"): a["alpha"] = float(name.split()[1])
    if name.startswith("eligible"): least = int(name.split()[1])
    if name.startswith("watch"): kw["watch"] = int(name.split()[1])
    if name.startswith("ridge"): kw["ridge"] = float(name.split()[1])
    if name == "extra lag": X = {c: x.shift(1) for c, x in X.items()}
    f = {c: dv.entry(X[c], Y[c], least) for c in X}; f = {c: v for c, v in f.items() if v is not None}; D = dv.build(X, Y, f, **kw); P, g = dv.summarise({c: D[c] for c in f}, {c: Y[c] for c in f}, alpha=a["alpha"]); e = pn.evidence(P); L, _ = dv.rule_losses(D, P, g)
    return dict(check=name, markets=len(f), info=e["info"], theta=e["theta"], se=e["se"], se_robust=e["se_robust"], opened=str(P.index[g["opened"][0]]) if g["opened"][0] >= 0 else "no", full_excluded=dv.when(.5, g, P)[0] or "no", half_excluded=dv.when(.25, g, P)[0] or "no", lower=g["lower"][-1], upper=g["upper"][-1], d_half=L.half.mean(), d_full=L["full"].mean(), d_state_v3=L.state_v3.mean())
CHECKS = ["as planned", "alpha 0.01", "alpha 0.10", "eligible 50", "watch 3", "watch 12", "ridge 3", "ridge 48", "extra lag"]
