"""The centre and the envelope of the average bounds in the 2,400 simulated histories with an exactly known alignment (Section 5.1 and Supplement).
Theorem 4 holds for a centre that is known before each month. Four constants are tried and one running centre: the prior-based weight of equation (24),
computed from the earlier months only (sceptical prior, s0 = 1/1.645). Target: the pooled portfolio. Counts of histories, for every case, centre and envelope constant:
    miss_upper, miss_lower         a bound was at some time on the wrong side of the true average alignment
    wrong_full, wrong_half         full or half exposure was at some time rejected although it had lowered risk on average up to then
    rejected_full, rejected_half   the exposure is rejected at the end of the record
centre_moments.csv splits the second moment around the centre, in units of the variance estimate, into noise and signal (the conditional mean of every month is known). The signal of months whose
alignment lies above the centre enters the condition for the upper bound, that of months below it the condition for the lower bound (Assumption 3).
    python code/centre_grid.py        after exact_panel.py; writes out/centre_grid.csv and out/centre_moments.csv; about a minute on four cores"""
import math, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streams as S

keep = next((d for d in ("runs", os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"), "out") if os.path.exists(os.path.join(d, "exact_monthly.npz"))), "runs")        # monthly records of the simulated histories, written by exact_panel.py
CENTRES = (0., .25, .5, 1., "running"); ENVELOPES = (1., 1.5, 2., 3.); PRIOR = 1.645 ** 2


def running(X, b, s2):
    """prior-based weight of equation (24) from the months before each month: sum X b / s2 over (sum b^2 / s2 + 1 / s0^2), cut to [0, 1]"""
    on = b > 0; w = np.where(on, b / np.where(on, s2, 1.), 0.); num, den = np.cumsum(np.where(on, X, 0.) * w), np.cumsum(b * w)
    return np.clip(np.concatenate([[0.], num[:-1]]) / (np.concatenate([[0.], den[:-1]]) + PRIOR), 0., 1.)


def bounds(X, b, s2, c, centre, alpha=.05, ladder=S.LADDER):
    """Theorem 4 with a centre that may change from month to month; equals streams.average_bounds if it is constant"""
    on = b > 0; T = len(X); t0 = np.broadcast_to(np.asarray(centre, float), (T,)); i = int(np.argmax(on)); lam = b[i] / s2[i] * ladder; K = len(lam); h = math.log(1 / alpha)
    y = np.where(on, X - t0 * b, 0.)[:, None] * lam; pen = c * lam ** 2 * np.where(on, s2, 0.)[:, None] / 2; B = np.cumsum(np.where(on, b, 0.)); A = np.cumsum(np.where(on, t0 * b, 0.)); out = []
    for sg in (1., -1.):
        a, g = np.cumsum(S.logK(sg * y) - pen, 0)[i:], lam * B[i:, None]; lo, hi = ((a - h - math.log(K)) / g).max(1), ((a - h) / g).max(1)
        for _ in range(50): mid = (lo + hi) / 2; up = S._lse(a - mid[:, None] * g) - math.log(K) >= h; lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        out.append((lo + hi) / 2)
    m = A[i:] / B[i:]; L, U = np.full(T, -np.inf), np.full(T, np.inf); L[i:], U[i:] = m + out[0], m - out[1]; return L, U


def one(a):
    case, o = a; X, m, b, v, _ = o[:, 0].astype(float).T; on = b > 0; w = np.where(on, b / np.where(on, v, 1.), 0.); X, m, b = np.where(on, X * w, 0.), np.where(on, m * w, 0.), b * w; v = b.copy()        # risk in units of the portfolio's own variance
    B = np.cumsum(b); seen = B > 0; true = np.cumsum(m) / np.maximum(B, 1e-300); rows, mom, e = [], [], 1e-9
    for cen in CENTRES:
        t0 = running(X, b, v) if cen == "running" else np.full(len(X), cen); d = m - t0 * b; mom.append((case, str(cen), ((X - m) ** 2).sum() / v.sum(), (np.maximum(d, 0.) ** 2).sum() / v.sum(), (np.maximum(-d, 0.) ** 2).sum() / v.sum()))
        for c in ENVELOPES:
            L, U = bounds(X, b, v, c, t0); wrong = lambda lim: bool(((U[seen] <= lim) & (true[seen] > lim + e)).any())
            rows.append((case, str(cen), c, 1, bool((U[seen] < true[seen] - e).any()), bool((L[seen] > true[seen] + e).any()), wrong(.5), wrong(.25), bool(U[-1] <= .5), bool(U[-1] <= .25)))
    return rows, mom


if __name__ == "__main__":
    t0 = time.time(); Z = np.load(os.path.join(keep, "exact_monthly.npz")); x, case = Z["x"], Z["case"]
    X, m, b, v, _ = x[700][:, 1].astype(float).T; s = np.where(b > 0, v, 0.); assert max(np.abs((p - q)[np.isfinite(p)]).max() for p, q in zip(S.average_bounds(X, b, s, .05, 1.5, centre=.25), bounds(X, b, s, 1.5, .25))) < 1e-9        # a constant centre gives the bounds of the paper's program
    with Pool(os.cpu_count() or 2) as pool: r = pool.map(one, [(str(k), o) for k, o in zip(case, x)], chunksize=10)
    G = pd.DataFrame([d for l in r for d in l[0]], columns="case centre c runs miss_upper miss_lower wrong_full wrong_half rejected_full rejected_half".split()).groupby(["case", "centre", "c"], sort=False).sum().astype(int).reset_index(); G.to_csv("out/centre_grid.csv", index=False)
    M = pd.DataFrame([d for l in r for d in l[1]], columns="case centre noise above below".split()).groupby(["case", "centre"], sort=False).mean().round(4).reset_index(); M.to_csv("out/centre_moments.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500); print(M.to_string()); print(G.to_string()); print("%.0f s" % (time.time() - t0))
