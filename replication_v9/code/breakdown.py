"""How much the average bounds depend on the envelope (Section 6.3), and how the damage of an exit is spread over histories (Corollary 4).
1. Breakdown value: the largest envelope constant c at which the claim that an exposure lowered risk on average is still rejected in December 2025 (or at the end of the record).
   By Theorem 4 a rejection holds at level 5% if the second moments stay below c times the variance estimates on cumulative average; it survives every c up to the breakdown value.
   A value below 1.5 says at which smaller constant the claim would just have been rejected.  Centre zero, as in the reference design, and the running centre of centre_grid.py.
2. The one-sided Wald test closes a useless exposure when its likelihood ratio reaches 1/alpha_c. With little information in every month the information at closing has an
   inverse Gaussian law, and the damage is four times that information in units of the innovation variance.
    python code/breakdown.py        after all_panels.py; writes out/breakdown.csv and out/exit_law.csv"""
import math, os, pickle, sys
import numpy as np, pandas as pd
from scipy import stats, optimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streams as S
from centre_grid import bounds, running

keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.exists(os.path.join(keep, "streams_all.pkl")) else "out"


def breakdown(X, b, s2, centre, limit):
    """largest c with U_T(c) <= limit; U_T increases in c"""
    f = lambda c: bounds(X, b, s2, c, centre)[1][-1] - limit
    if f(.01) > 0: return 0.
    if f(200.) <= 0: return math.inf
    return float(optimize.brentq(f, .01, 200., xtol=1e-6))


def exit_law(alpha_c=.10, shares=(.05, .25, .5, .75, .95)):
    """law of the damage 4 * Lambda at the first passage of W(L) + L / 2 to log(1 / alpha_c)"""
    a, m = math.log(1 / alpha_c), .5; F = lambda t: stats.norm.cdf((m * t - a) / math.sqrt(t)) + math.exp(2 * m * a) * stats.norm.cdf(-(m * t + a) / math.sqrt(t))
    q = {("q%02d" % round(100 * p)): 4 * optimize.brentq(lambda t: F(t) - p, 1e-6, 1e4) for p in shares}; return dict(alpha_c=alpha_c, mean=4 * a / m, share_below_mean=F(a / m), **q)


if __name__ == "__main__":
    Z = pickle.load(open(os.path.join(keep, "streams_all.pkl"), "rb")); rows = []
    for p in ("first set", "second set"):
        for k in ("portfolio", "standardised", "raw", "cross"):
            z = Z[p][k]; X, b, s2 = z.X.to_numpy(float), z.b.to_numpy(float), z.s2.to_numpy(float); on = b > 0; e = S.estimate(X, b, s2)
            for name, cen in (("0", 0.), ("0.25", .25), ("running", running(X, b, s2))):
                L, U = bounds(X, b, s2, 1.5, cen); t0 = np.broadcast_to(cen, X.shape); r = dict(panel=p, target=k, centre=name, lower=L[-1], upper=U[-1], second_moment=float(((X - t0 * b)[on] ** 2).sum() / s2[on].sum()))
                for nm, lim in (("full", .5), ("half", .25)): r.update({nm + "_breakdown": breakdown(X, b, s2, cen, lim), nm + "_month": S.first(U <= lim)[1]})
                rows.append(r)
    T = pd.DataFrame(rows); T.to_csv("out/breakdown.csv", index=False); pd.set_option("display.width", 220); print(T.round(3).to_string())
    E = pd.DataFrame([exit_law(a) for a in (.05, .10, .20)]); E.to_csv("out/exit_law.csv", index=False); print(E.round(3).to_string())
    rng = np.random.default_rng(20261225); step = .002; a = math.log(10); n = 20000; w = np.zeros(n); t = np.zeros(n); live = np.ones(n, bool); k = 0          # check of the law by simulation in small steps
    while live.any() and k < 60000: k += 1; w[live] += step / 2 + math.sqrt(step) * rng.standard_normal(live.sum()); hit = live & (w >= a); t[hit] = k * step; live &= ~hit
    d = 4 * t[~live]; print("simulated damage of the Wald test: mean %.2f, quantiles 5, 50, 95%%: %s, still open %d" % (d.mean(), np.round(np.quantile(d, [.05, .5, .95]), 2), live.sum()))
