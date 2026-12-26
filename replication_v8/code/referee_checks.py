"""Checks of the derivations that do not reuse the code of the paper: worst-case laws by linear programming, the panel results,
the cost bounds with random information, and a stress test in which one of the two assumptions of the gate is badly broken."""
import math, os, sys
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

BETS = np.array([1 / 8, 1 / 4, 1 / 2, 1.])
MANY = np.r_[BETS, .031, .09, .33, .77]                # damped bets can be any number in (0, 1]
f = lambda u: 1 + np.tanh(u)
K = lambda u: np.where(u >= -1, 1 + u + u * u / 2, .5)

def worst_case():
    """largest one-step expectation of each factor over every law its assumption allows, with the alignment at or below break-even"""
    var, sym = 0., 0.
    for iota in (.01, .1, 1., 5., 20.):
        s = np.unique(np.r_[-np.geomspace(1e-4, 60, 700), 0., np.geomspace(1e-4, 60, 700)]) * math.sqrt(iota)
        for g in MANY:
            for delta in (0., -.25 * iota, -iota):
                r = linprog(-K(g * (delta + s)), A_ub=[s * s / iota], b_ub=[1.], A_eq=[np.ones_like(s), s / math.sqrt(iota)], b_eq=[1., 0.], bounds=(0, None), method="highs"); assert r.status == 0
                var = max(var, -r.fun / (1 + g * g * iota / 2)); sym = max(sym, ((f(g * (delta + s)) + f(g * (delta - s))) / 2).max())
    return var, sym

def panel(R=200000, seed=3, total=4.):
    """information of portfolios in a panel (identity and maximum), and the best test when the design of six correlated series reacts to the evidence and stops at a fixed total"""
    rng = np.random.default_rng(seed); gap = worst = 0.; low = high = True
    for _ in range(2000):
        M = rng.integers(2, 20); A = rng.standard_normal((M, M + 3)); V = A @ A.T / M; q = rng.standard_normal(M); v = np.diag(V); a = q / v; own = (q * q / v).sum(); x = q / np.sqrt(v) / math.sqrt(own); C = V / np.sqrt(np.outer(v, v)); pooled = (a @ q) ** 2 / (a @ V @ a); gap = max(gap, abs(pooled * (x @ C @ x) / own - 1)); worst = max(worst, pooled / (q @ np.linalg.solve(V, q)))
        r = rng.random() * .99; E = r * np.ones((M, M)) + (1 - r) * np.eye(M); i = own / (x @ E @ x); low &= i >= own / (1 + (M - 1) * r) - 1e-9; high &= i <= own / (1 - r) + 1e-9
    M, g = 6, .5; C = .6 * np.ones((M, M)) + .4 * np.eye(M); Lc = np.linalg.cholesky(C); Ci = np.linalg.inv(C); out = []
    for drift in (0., g):
        num, info = np.zeros(R), np.zeros(R)
        for t in range(400):
            q = .25 * rng.standard_normal((R, M)) * (1 + (num > 0)[:, None]); w = q @ Ci; i = g * g * (w * q).sum(1); k = np.sqrt(np.minimum(1, np.maximum(total - info, 0) / i)); q *= k[:, None]; w *= k[:, None]; e = drift * q + rng.standard_normal((R, M)) @ Lc.T; num += g * (w * e).sum(1); info += i * k * k
            if (info > total - 1e-9).all(): break
        out.append(float(np.mean(num > math.sqrt(total) * norm.ppf(.95))))
    return gap, worst, low and high, out[0], out[1], float(norm.cdf(math.sqrt(total) - norm.ppf(.95)))

def cost(R=20000, n=6000, seed=5):
    """mean use of information against the bounds, Student t5 errors whose variance is c times the assumed one, random monthly information; fixed bets need c + g^2 top < 2, damped bets need nothing"""
    rng = np.random.default_rng(seed); out = []; h = math.log(20) + math.log(4)
    for g, top, c, damp in ((.5, .3, 1., False), (1., .3, 1., False), (.5, 1., 1., False), (.5, 1., 1., True), (.5, 20., 1., True), (1., 20., 1., True), (.5, 20., 3., True), (1., 2., 3., True)):
        Ls, Lv = np.zeros((R, 4)), np.zeros((R, 4)); I = np.zeros(R); ds, dv = np.zeros(R, bool), np.zeros(R, bool); Is, Iv, both, months = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)
        for t in range(n):
            i = top * rng.beta(1, 2, R) + 1e-12; z = g * i + np.sqrt(c * i) * rng.standard_t(5, R) / math.sqrt(5 / 3); I += i / (c + g * g * i) if damp else i; B = BETS / (c + BETS ** 2 * i[:, None]) if damp else BETS[None, :]; u = B * z[:, None]; Ls += math.log(2) - np.logaddexp(0, -2 * u); Lv += np.log(K(u)) - np.log1p(c * B ** 2 * i[:, None] / 2)
            a = (np.exp(Ls).mean(1) >= 20) & ~ds; Is[a] = I[a]; ds |= a; a = (np.exp(Lv).mean(1) >= 20) & ~dv; Iv[a] = I[a]; dv |= a; months += ~(ds & dv)
            if ds.all() and dv.all(): break
        assert ds.all() and dv.all(); bs, bv = (2 * (h + math.log(2)) / g ** 2, 2.5 * (h + 2.5) / g ** 2) if damp else (2 * (h + math.log(2)) / (g * g * (2 - c - g * g * top)), 2 * (h + 2.5) / (g * g * (2 - 1.2 * c - g * g * top / 5)))
        out.append(dict(margin=g, largest=top, c=c, bets="damped" if damp else "fixed", sym=Is.mean(), bound_sym=bs, var=Iv.mean(), bound_var=bv, gate=np.maximum(Is, Iv).mean(), months=months.mean() + 1, fewest=months.min() + 1))
    return pd.DataFrame(out)

def stress(R=20000, n=600, seed=9):
    """useless corrections that always point the same way, claimed R2 of 9%, 600 informative months; share of histories in which each ledger ever reaches 20"""
    two = lambda r, s: np.where(r.random(R) < .1, -3., 1 / 3) * s
    laws = (("Both hold: Gaussian", lambda r: r.standard_normal(R)), ("Symmetry fails: rare large losses", lambda r: two(r, 1.)), ("Symmetry fails: rare large gains", lambda r: two(r, -1.)), ("Envelope fails: variance four times too low", lambda r: 2 * r.standard_normal(R)),
            ("Envelope fails: infinite variance (Cauchy)", lambda r: r.standard_cauchy(R)), ("Both fail: rare large losses, variance four times too low", lambda r: 2 * two(r, 1.)))
    out = []
    for j, (nm, law) in enumerate(laws):
        rng = np.random.default_rng(seed + j); Ls, Lv, Ds, Dv = (np.zeros((R, 4)) for _ in range(4)); ms, mv, ns, nv = (np.zeros(R) for _ in range(4)); A, B = np.zeros(R), np.zeros(R); t1 = np.zeros(R, bool); lz = rng.standard_normal(R)
        for t in range(n):
            lz = .7 * lz + math.sqrt(.51) * rng.standard_normal(R); q = .3 * np.exp(.5 * lz - .25); z = q * law(rng); u = BETS * z[:, None]; lf = lambda u: math.log(2) - np.logaddexp(0, -2 * u); Ls += lf(u); Lv += np.log(K(u)) - np.log1p(BETS ** 2 * (q * q)[:, None] / 2); g = BETS / (1 + BETS ** 2 * (q * q)[:, None]); u = g * z[:, None]; Ds += lf(u); Dv += np.log(K(u)) - np.log1p(g ** 2 * (q * q)[:, None] / 2); ns = np.maximum(ns, np.exp(Ds).mean(1)); nv = np.maximum(nv, np.exp(Dv).mean(1))
            ms = np.maximum(ms, np.exp(Ls).mean(1)); mv = np.maximum(mv, np.exp(Lv).mean(1)); A += z; B += z * z
            if t >= 23: t1 |= A > 1.6448536 * np.sqrt(B)
        out.append(dict(law=nm, gate=np.mean((ms >= 20) & (mv >= 20)), sym=np.mean(ms >= 20), var=np.mean(mv >= 20), damped=np.mean((ns >= 20) & (nv >= 20)), t_test=t1.mean()))
    return pd.DataFrame(out)

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True); v, s = worst_case(); print("largest one-step expectation over all allowed laws: variance factor %.9f, symmetric factor %.9f" % (v, s)); assert max(v, s) <= 1 + 1e-7
    a, b, c, d, e, f_ = panel(); print("panel: identity gap %.1e, portfolio over best information at most %.6f, range for equal correlations respected: %s, best test: size %.4f, power %.4f, ceiling %.4f" % (a, b, c, d, e, f_)); assert a < 1e-10 and b <= 1 + 1e-12 and c
    x = cost(); print(x.round(1).to_string()); assert (x["sym"] <= x.bound_sym).all() and (x["var"] <= x.bound_var).all() and x.fewest.min() >= 5; x.to_csv("out/check_cost.csv", index=False)
    y = stress(); print(y.round(4).to_string()); y.to_csv("out/stress.csv", index=False)
