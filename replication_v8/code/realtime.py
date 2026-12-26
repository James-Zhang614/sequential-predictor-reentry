"""Real-time records: a market is forecast in month t if, at the end of month t-1, its training window is complete. Markets may enter, leave and return."""
import ctypes as ct, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat
from core import LAM, HERE, dp, ip

SO, SRC = os.path.join(HERE, "libengine.so"), os.path.join(HERE, "engine.c")
if not os.path.exists(SO) or os.path.getmtime(SO) < max(os.path.getmtime(SRC), os.path.getmtime(os.path.join(HERE, "dropped.c"))):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-w", "-o", SO, SRC, "-lm"], check=True)
E = ct.CDLL(SO)
E.pipeline_rt.argtypes = [ct.c_int, ct.c_int, dp, dp, ip, ct.c_int, ct.c_int, dp, ct.c_double, ct.c_int, ct.c_int, ct.c_double, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p] + [dp] * 3 + [ip] + [dp] * 3 + [ip] * 3 + [ct.c_void_p]
RIDGE = np.array([12, 120, 1200, 12000, 120000.]); ENET = np.array([.12, .20, .32, .44, .60])


def windows(X, y, n=120, least=100):
    """number of predictors observed on the n+1 dates that a forecast for month t needs (the training dates and the current one), and whether month t can be forecast"""
    T = len(y); f = np.isfinite(X); s = np.cumsum(np.vstack([np.zeros((1, f.shape[1]), int), f]), 0); g = np.concatenate([[0], np.cumsum(np.isfinite(y))])
    k = np.array([(s[t] - s[t - n - 1] == n + 1).sum() if t > n else 0 for t in range(T)]); ok = np.array([t > n and g[t] - g[t - n] == n for t in range(T)]) & (k >= least); return k, ok


def run(X, y, avail, lam=LAM, l1=1., n=120, cvw=60, watch=6, ridge=12., mode=0, theta=None, xi=None, kappas=None):
    """one series through the C engine; arrays by month. mode 1 adds theta q to the outcome, mode 2 draws it as base + theta q + xi (theta a number or one value a month)"""
    X, y = np.ascontiguousarray(X, float), np.array(y, float, order="C", copy=True); T, p = X.shape; nl = len(lam); nr = 0 if kappas is None else len(kappas); f, i = lambda *s: np.zeros(s), lambda: np.zeros(T, np.int32)
    o = dict(pred=f(T, nl), mean=f(T), comb=f(T), choice=i(), base=f(T), q=f(T), qm=f(T), active=i(), watch=i(), eligible=i(), ridge=f(T, max(nr, 1))); xi = None if xi is None else np.ascontiguousarray(xi, float); th = np.array(np.broadcast_to(0. if theta is None else theta, (T,)), float, order="C", copy=True); kp = None if nr == 0 else np.ascontiguousarray(kappas, float)
    E.pipeline_rt(T, p, X, y, np.ascontiguousarray(avail, np.int32), n, nl, np.ascontiguousarray(lam, float), l1, cvw, watch, ridge, mode, th.ctypes.data, None if xi is None else xi.ctypes.data, nr, None if kp is None else kp.ctypes.data, *[o[k] for k in ("pred", "mean", "comb", "choice", "base", "q", "qm", "active", "watch", "eligible")], o["ridge"].ctypes.data); o["y"] = y; return o


def trailing(y, m):
    """variance of the m months before each month"""
    v = np.full(len(y), np.nan); w = np.lib.stride_tricks.sliding_window_view(np.asarray(y, float), m).var(-1); v[m:] = w[:-1]; return v


def tuned(pred, y, avail, cvw=60):
    """rolling-origin choice among candidate forecasts, with the same rule as the engine (ties go to the last column)"""
    out, past = np.full(len(y), np.nan), []
    for t in np.where(avail)[0]:
        if len(past) >= cvw: h = past[-cvw:]; out[t] = pred[t, pred.shape[1] - 1 - int(np.argmin(((y[h, None] - pred[h]) ** 2).sum(0)[::-1]))]
        if np.isfinite(y[t]): past.append(t)
    return out


def record(x, y, first, last, least=100, rivals=False, **kw):
    """monthly record of one market from the first month that can have a candidate forecast (`first`) to `last`; months without a tuned forecast or without an outcome have in_ledger = False"""
    idx = pd.period_range(pd.Period(str(first), "M") - 121, pd.Period(str(last), "M"), freq="M"); X, Y = x.reindex(idx).to_numpy(float), y.reindex(idx).to_numpy(float); k, ok = windows(X, Y, least=least); o = run(X, Y, ok, kappas=RIDGE if rivals else None, **kw); Y = o["y"]
    d = pd.DataFrame(dict(y=Y, **{c: o[c] for c in ("mean", "comb", "base", "q", "qm", "active", "watch", "eligible")}), index=idx); d["forecast"] = ok; d["s2"] = np.fmax(trailing(Y, 120), trailing(Y, 12)); d["e"] = d.y - d.base; d["in_ledger"] = np.isfinite(d.e); lam = kw.get("lam", LAM); d["penalty"] = np.where(o["choice"] >= 0, lam[np.maximum(o["choice"], 0)], np.nan)
    if rivals:
        d["ridge"] = tuned(o["ridge"], Y, ok); z = run(X, Y, ok, lam=ENET, l1=.5); d["enet"], d["q_enet"], d["watch_enet"] = z["base"], z["q"], z["watch"]
    return d.iloc[121:]
