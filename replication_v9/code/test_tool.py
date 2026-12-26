"""The stand-alone tool evidence_gate.py against the functions of the analysis (streams.py), on simulated and on actual records.
    python code/test_tool.py"""
import math, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_gate as G, streams as S, centre_grid as CG

rng = np.random.default_rng(0); worst = dict(lower=0., upper=0., ledgers=0., average=0., pool=0.); n = 0
def compare(e, q, v, c, damped):
    global n; g = S.gate(e, q, v, damped, c); a = G.EvidenceGate(c=c, damped=damped); m = G.AverageGain(c=c); r = G.AverageGain(c=c, weight="raw"); on = q != 0; i = np.where(on, q * q / v, 0.); L, U = S.average_bounds(np.where(on, q * e / v, 0.), i, i, c=c); L2, U2 = S.average_bounds(q * e, q * q, np.where(on, q * q * v, 0.), c=c)
    more = []
    for w, (X, b, s2) in (("information", (np.where(on, q * e / v, 0.), i, i)), ("raw", (q * e, q * q, np.where(on, q * q * v, 0.)))):
        for cen in (.25, "running"): more.append((G.AverageGain(c=c, weight=w, centre=cen), CG.bounds(X, b, s2, c, CG.running(X, b, s2) if cen == "running" else cen)))
    for t in range(len(q)):
        a.update(e[t], q[t], v[t]); m.update(e[t], q[t], v[t]); r.update(e[t], q[t], v[t]); worst["lower"] = max(worst["lower"], abs(a.lower - g["lower"][t])); worst["upper"] = max(worst["upper"], abs(a.upper - g["upper"][t])); assert a.is_open == bool(g["opened"][t]); n += 1
        if on[t]: worst["ledgers"] = max(worst["ledgers"], np.abs(np.log(a.e_values) - g["ledgers"][t]).max())
        for x, _ in more: x.update(e[t], q[t], v[t])
        for (lo, up), (l, u) in ((m.bounds(), (L[t], U[t])), (r.bounds(), (L2[t], U2[t])), *((x.bounds(), (y[0][t], y[1][t])) for x, y in more)):
            if np.isfinite(l) and abs(l) < 1e3: worst["average"] = max(worst["average"], abs(lo - l), abs(up - u))
for k in range(12):
    T = 150; q = rng.normal(0, 1.5, T) * (rng.random(T) < .6); v = np.exp(rng.normal(3, .4, T)); e = rng.choice([0, .5, 1.]) * q + np.sqrt(v) * rng.standard_t(5, T) * math.sqrt(.6); compare(e, q, v, (1., 1.5)[k % 2], bool(k % 4 > 1))
keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); f = next((p for p in (os.path.join(keep, "panels6.pkl"), "out/panels6.pkl") if os.path.exists(p)), None)
if f:
    import compat, analysis as A
    D, Y = pickle.load(open(f, "rb")); D, Y = D["first set"], Y["first set"]; idx = A.calendar(D)[-60:]; Z = S.targets({k: d.loc[d.index >= idx[0]] for k, d in D.items()}, Y, idx, kinds=("portfolio", "raw", "efficient"))[0]; import pandas as pd
    for t in idx:
        ks = [k for k in D if t in D[k].index and D[k].in_ledger[t]]; e, q, s2 = (np.array([D[k][c][t] for k in ks], float) for c in ("e", "q", "s2")); q = np.where(np.abs(q) < 1e-8, 0., q); past = np.column_stack([Y[k].reindex(pd.period_range(t - 120, t - 1, freq="M")).to_numpy(float) for k in ks])
        for w, k in (("simple", "portfolio"), ("efficient", "efficient")): eP, qP, vP = G.pool_month(e, q, s2, past, w); z = Z[k].loc[t]; worst["pool"] = max(worst["pool"], abs(eP * qP / vP - z.X), abs(qP * qP / vP - z.b))
        eP, qP, vP = G.pool_month(e, q, s2, past, "raw"); z = Z["raw"].loc[t]; worst["pool"] = max(worst["pool"], abs(eP - z.X), abs(qP - z.b), abs(vP / z.s2 - 1))
def history(good, bad, **kw):
    """a perfect correction for `good` months, then one with the wrong sign for `bad` months"""
    m = G.Monitor(**kw); w = [m.update((1. if t < good else -1.) * .8 + rng.standard_normal(), .8, 1.) for t in range(good + bad)]; assert max(w) <= 1; return m, [s for _, s, _, _ in m.log]
m, st = history(200, 200, expiry=None, stop=False); assert st[0] == "watching" and st[199] == "exposed" and m.closed >= 1 and m.expired == 0                     # the reversed ledgers end a harmful exposure
m, st = history(200, 100, expiry=24, stop=False); assert st[199] == "exposed" and st[-1] == "watching" and m.expired + m.closed >= 1                              # without new evidence an opening expires
m, st = history(0, 300); assert "exposed" not in st and st[-1] == "stopped" and m.exposure == 0                                                                  # a harmful correction ends the watch
print("%d months compared; largest differences:" % n, {k: float("%.2g" % v) for k, v in worst.items()}); assert max(worst.values()) < 1e-6; print("the tool agrees with the analysis; the monitoring rule opens, renews, expires, closes and stops as it should")
