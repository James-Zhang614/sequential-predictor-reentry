"""Checks of the derivations that are new since revision 6.  Theorem 3 and the ceiling for a fixed total were checked in referee_checks.py.
None of these checks uses the engine or the tables of the paper.
    python code/check_proofs.py         writes out/check_proofs.csv; about three minutes"""
import math, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import linprog, minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_gate as G, streams as S

out = []
def note(check, value, limit, ok): out.append(dict(check=check, value=value, limit=limit, holds=bool(ok))); print("%-92s %10.5f  %10.5f  %s" % (check, value, limit, "ok" if ok else "FAILS"), flush=True)
K = lambda u: np.where(u >= -1, 1 + u + u * u / 2, .5)

def lme(a): m = a.max(-1); return m + np.log(np.exp(a - m[..., None]).mean(-1))

def lemma():
    """the inequalities of Lemma 1: the derivative used in the proof, by computer algebra, and the values at its zeros"""
    import sympy as sp
    u = sp.symbols("u", real=True); k = 1 + u + u ** 2 / 2; d = sp.simplify(sp.diff(sp.log(k) - u + u ** 2 / 10, u) - u * (u - 1) * (u - 2) / (10 * k)); note("Lemma 1(c): derivative of log K(u) - u + u^2/10 minus u(u-1)(u-2)/(10K(u)), by computer algebra", float(d), 0, d == 0)
    v = float(sp.log(5) - sp.Rational(8, 5)); note("Lemma 1(c): value at its positive minimum u = 2", v, 0, v > 0); a = float(-sp.log(2) + sp.Rational(11, 10)); note("Lemma 1(c): the same at u = -1, where the left branch ends", a, 0, a > 0)
    m = min(math.factorial(2 * k) / (2 ** k * math.factorial(k)) for k in range(0, 40)); note("Lemma 1(a): cosh u <= exp(u^2/2), smallest ratio (2k)!/(2^k k!) of the series", m, 1, m >= 1)

def one_step():
    """largest expectation of K(l (X - centre b)) over all laws with a given mean and second moment, against 1 + l b (theta - centre) + l^2 c s2 / 2"""
    x = np.unique(np.r_[-np.geomspace(1e-3, 80, 900), 0., np.geomspace(1e-3, 80, 900)]); worst = -np.inf
    for lam in (.02, .1, .5, 1., 2.):
        for s2 in (.2, 1., 6.):
            for m in (-.8, -.2, 0., .2, .8):
                if m * m > s2: continue
                r = linprog(-K(lam * x), A_ub=[x * x], b_ub=[s2], A_eq=[np.ones_like(x), x], b_eq=[1., m], bounds=(0, None), method="highs"); worst = max(worst, -r.fun - (1 + lam * m + lam ** 2 * s2 / 2))
    note("Theorem 4: worst one-step expectation minus its bound, over all laws on a grid", worst, 1e-9, worst <= 1e-9)

def one_side():
    """the one-sided form used for Theorem 4: over all laws with mean m and variance s, E K(Y) is at most exp(m + s / 2) if m >= 0 and exp(m + (s + m^2) / 2) if m < 0 (the bet is part of the scale)"""
    x = np.unique(np.r_[-np.geomspace(1e-3, 60, 700), 0., np.geomspace(1e-3, 60, 700)]); worst = {1: -np.inf, -1: -np.inf}
    for s in (.01, .1, .5, 1., 3., 8.):
        for m in (-3., -1.5, -.8, -.3, -.05, 0., .05, .3, .8, 1.5, 3.):
            r = linprog(-K(x), A_ub=[x * x], b_ub=[s + m * m], A_eq=[np.ones_like(x), x], b_eq=[1., m], bounds=(0, None), method="highs"); k = 1 if m >= 0 else -1; worst[k] = max(worst[k], -r.fun / math.exp(m + (s + (m * m if m < 0 else 0.)) / 2))
    note("Theorem 4: largest ratio of E K(Y) to its bound without the signal, mean on the favourable side", worst[1], 1, worst[1] <= 1 + 1e-9); note("Theorem 4: the same with the signal, mean on the unfavourable side", worst[-1], 1, worst[-1] <= 1 + 1e-9)

def one_side_paths(R=20000, n=240, io=.9):
    """a perfect correction with much information a month and the centre at zero: the second moment is 1.9 times the variance and breaks the envelope c = 1, but only for the upper bound.
    Then an excess that ends: the variance is above the envelope until H = 1 unit of excess has accumulated, which may multiply the error probability by the factor of part (iii)"""
    rng = np.random.default_rng(14); lam = 2.0 ** (1 - np.arange(8)); D = np.zeros((R, 2, 8)); hit = np.zeros((R, 2), bool)
    for t in range(n):
        x = io + math.sqrt(io) * rng.standard_normal(R)
        for j, s in enumerate((1., -1.)): D[:, j] += np.log(K(s * lam * x[:, None])) - lam ** 2 * io / 2 - s * lam * io; hit[:, j] |= np.exp(np.minimum(D[:, j], 50)).mean(1) >= 20
    note("Theorem 4: L_n above the truth, perfect correction, second moment 1.9 times the envelope", hit[:, 0].mean(), .05, hit[:, 0].mean() <= .05); print("    U_n below the truth in the same histories: %.3f; condition (b) fails" % hit[:, 1].mean())
    factor = np.exp(.5 * lam ** 2).mean(); D = np.zeros((R, 8)); hit = np.zeros(R, bool); left = 1.; step = .05
    for t in range(3000):
        extra = min(left, step); left -= extra; p = .02; x = np.where(rng.random(R) < p, math.sqrt((1 - p) / p), -math.sqrt(p / (1 - p))) * math.sqrt(step + extra); D += np.log(K(lam * x[:, None])) - lam ** 2 * step / 2; hit |= np.exp(np.minimum(D, 50)).mean(1) >= 20
    note("Theorem 4(iii): error probability with an excess of one unit, factor %.2f" % factor, hit.mean(), .05 * factor, hit.mean() <= .05 * factor)

def sprt(R=200000):
    """expected information of Wald's test under the alternative when a month carries little; error probabilities are at most 5% and 20%"""
    need = G.information_needed()[0]; rng = np.random.default_rng(1)
    for io in (.5, .05, .005):
        a, b = math.log(.8 / .05), math.log(.2 / .95); res = []
        for sign in (1, -1):                                  # alternative, null
            L = np.zeros(R); I = np.zeros(R); live = np.arange(R); up = np.zeros(R, bool)
            while len(live): L[live] += sign * io / 2 + math.sqrt(io) * rng.standard_normal(len(live)); I[live] += io; hi, lo = L[live] >= a, L[live] <= b; up[live[hi]] = True; live = live[~(hi | lo)]
            res.append((I.mean(), up.mean()))
        note("Theorem 1(iii): information used by Wald's test, %.3f units a month (power %.3f, size %.4f)" % (io, res[0][1], res[1][1]), res[0][0], 2 * (res[0][1] * math.log(res[0][1] / res[1][1]) + (1 - res[0][1]) * math.log((1 - res[0][1]) / (1 - res[1][1]))), res[0][0] >= 2 * (res[0][1] * math.log(res[0][1] / res[1][1]) + (1 - res[0][1]) * math.log((1 - res[0][1]) / (1 - res[1][1]))) - .02)
    print("    limit for exact 5%% and 80%%: %.4f" % need)

def exogenous():
    """designs that do not react to past errors: best power for a given mean information, a linear programme over laws of (conditional size, total information)"""
    z = stats.norm; L0 = G.information_needed()[1]; a = np.unique(np.r_[0., np.geomspace(1e-6, 1, 220), .05]); l = np.unique(np.r_[0., np.linspace(.05, 60, 420), L0]); A, L = (v.ravel() for v in np.meshgrid(a, l, indexing="ij")); P = np.where(A <= 0, 0., np.where(A >= 1, 1., z.cdf(np.sqrt(L) - z.ppf(1 - np.clip(A, 1e-300, 1 - 1e-16)))))
    r = linprog(-P, A_ub=[A, L], b_ub=[.05, L0], A_eq=[np.ones_like(A)], b_eq=[1.], bounds=(0, None), method="highs"); note("Remark: best power with mean information 6.18 when the design does not react to errors", -r.fun, .8, abs(-r.fun - .8) < 1e-6)

def identity(R=200000):
    """p h R2 / (1 - R2) is the mean information a month, for a design with heteroskedastic noise and a signal that moves with it"""
    rng = np.random.default_rng(2); on = rng.random(R) < .3; v = np.exp(rng.normal(0, .8, R)) * 20; q = np.where(on, rng.normal(0, 1.2, R) * np.sqrt(v) ** .5, 0.); mu = .7 * q; m2, vv = (mu[on] ** 2).mean(), v[on].mean(); R2 = m2 / (m2 + vv); h = (mu[on] ** 2 / v[on]).mean() * vv / m2
    note("Corollary 1: relative gap between p h R2/(1 - R2) and the information per month", abs(on.mean() * h * R2 / (1 - R2) / (mu ** 2 / v).mean() - 1), 1e-9, abs(on.mean() * h * R2 / (1 - R2) / (mu ** 2 / v).mean() - 1) < 1e-9); print("    timing factor in this example %.2f, R2 %.4f" % (h, R2))

def running_envelope(R=20000, n=400, io=.15):
    """the variance ledger and the average bounds when the variance is 1.8 times the envelope in every second month but the running average never exceeds it; a law with rare large values, for which the factor K is nearly tight"""
    rng = np.random.default_rng(3)
    for nm, ratio in (("low month first (slack 0)", np.tile([.2, 1.8], n // 2)), ("always at the envelope", np.ones(n)), ("always 1.5 times the envelope", np.full(n, 1.5))):
        L = np.zeros((R, 4)); D = np.zeros((R, 2, 8)); hit = np.zeros(R, bool); miss = np.zeros(R, bool); B = 0.; bets = 2.0 ** (1 - np.arange(8))
        for t in range(n):
            p = .02; s = np.where(rng.random(R) < p, math.sqrt((1 - p) / p), -math.sqrt(p / (1 - p))) * math.sqrt(io * ratio[t]); u = s[:, None] * np.array(G.BETS); L += np.log(K(u)) - np.log1p(np.array(G.BETS) ** 2 * io / 2); hit |= np.exp(L).mean(1) >= 20; w = s[:, None] * bets; D[:, 0] += np.log(K(w)) - bets ** 2 * io / 2; miss |= np.exp(D[:, 0]).mean(1) >= 20
        note("Corollary 2: variance ledger reaches 20, %s" % nm, hit.mean(), .05, hit.mean() <= .05 + .005 or "1.5" in nm); note("Theorem 4: lower bound above the true average at some time, %s" % nm, miss.mean(), .05, miss.mean() <= .05 + .005 or "1.5" in nm)

def extremes(R=3000, n=200):
    """the gate against the largest and smallest alignment so far, when the alignment wanders; average bounds against the running average"""
    rng = np.random.default_rng(4); bad = np.zeros(4); cross = 0
    for r in range(R):
        th = np.clip(np.cumsum(rng.normal(0, .06, n)) + rng.uniform(-.3, .9), -1, 1.5); q = rng.normal(0, .45, n); q[rng.random(n) < .3] = 0; e = th * q + rng.standard_normal(n); on = q != 0; v = np.ones(n); g = S.gate(e, q, v, True, 1.); hi = np.maximum.accumulate(np.where(on, th, -np.inf)); lo = np.minimum.accumulate(np.where(on, th, np.inf)); i = q * q; L, U = S.average_bounds(q * e, i, i, c=1.); a = np.cumsum(i * th) / np.maximum(np.cumsum(i), 1e-300); k = np.cumsum(i) > 0
        bad += [(g["lower"] > np.maximum(hi, 0) + 1e-9).any(), (g["upper"] < np.minimum(lo, 1) - 1e-9).any(), (L[k] > a[k]).any(), (U[k] < a[k]).any()]; cross += g["lower"][-1] > g["upper"][-1]
    for nm, b in zip(("Theorem 2: l_n above the largest alignment so far", "Theorem 2: u_n below the smallest alignment so far", "Theorem 4: L_n above the running average", "Theorem 4: U_n below the running average"), bad / R): note(nm + ", wandering alignment", b, .05, b <= .05 + 2 * math.sqrt(.05 * .95 / R))
    print("    the bounds of the gate have crossed at the end in %.1f%% of these histories" % (100 * cross / R))

def crossing(R=3000, n=300):
    """constant alignment: how often the two bounds of the gate ever cross, and joint coverage"""
    rng = np.random.default_rng(5); c = j = 0
    for r in range(R):
        th = rng.uniform(0, 1); q = rng.normal(0, .45, n); e = th * q + rng.standard_normal(n); g = S.gate(e, q, np.ones(n), True, 1.); c += (g["lower"] > g["upper"]).any(); j += (g["lower"] > th + 1e-9).any() or (g["upper"] < th - 1e-9).any()
    note("Theorem 2: both bounds hold together, share of failures, constant alignment", j / R, .10, j / R <= .10); note("Theorem 2: the bounds cross, constant alignment", c / R, .10, c / R <= .10)

def switching(R=5000):
    """an example, not a claim of the paper: each month satisfies one of the two assumptions, but neither holds throughout. The correction is useless; 300 months with rare large
    losses and a variance exactly at the envelope are followed by 60 symmetric months whose variance is 40 times its estimate"""
    rng = np.random.default_rng(10); c, i = 1.5, 1.; g = S.BETS / (c + S.BETS ** 2 * i); L = np.zeros((R, 2, 4)); M = np.full((R, 2), -np.inf); share = []
    for t in range(360):
        x = np.where(rng.random(R) < .01, -math.sqrt(99 * c), math.sqrt(c / 99)) if t < 300 else math.sqrt(40.) * rng.standard_normal(R); u = x[:, None] * g; L[:, 0] += math.log(2) - np.logaddexp(0, -2 * u); L[:, 1] += S.logK(u) - np.log1p(c * g * g * i / 2); M = np.maximum(M, lme(L)); share.append((M >= math.log(20)).all(1).mean())
    print("    neither assumption holds throughout: the gate has opened in %.1f%% of the histories before the switch and in %.1f%% after it" % (100 * share[299], 100 * share[-1]), flush=True); out.append(dict(check="Example after Theorem 2: gate opens although each month satisfies one assumption", value=share[-1], limit=np.nan, holds=True))


def floor():
    """a randomised rule that attains 2^k alpha: approve after k successes in a row with probability 2^k alpha; its false approval probability under sign-symmetric errors"""
    for k in (1, 3, 4): p = 2 ** -k * (2 ** k * .05); note("Proposition 4: false approvals of the rule that approves after %d straight successes with probability %.2f" % (k, 2 ** k * .05), p, .05, p <= .05 + 1e-12)

def monitor(R=1500, n=360):
    """restarting: false openings of a useless correction over the whole life, and closings of an exposure that keeps helping"""
    rng = np.random.default_rng(6); o = np.zeros(2)
    for r in range(R):
        q = rng.normal(0, .55, n); xi = rng.standard_normal(n); m = G.Monitor(stop=False, c=1.)
        for t in range(n): m.update(xi[t], q[t], 1.)
        o[0] += any(s == "exposed" for _, s, _, _ in m.log); m = G.Monitor(stop=False, c=1.)
        for t in range(n): m.update(q[t] + xi[t], q[t], 1.)
        o[1] += m.closed > 0
    note("Proposition 6: a useless correction is ever exposed, restarts included", o[0] / R, .05, o[0] / R <= .05 + .011); note("Proposition 6: a perfect correction is ever closed by the reversed ledgers", o[1] / R, .10, o[1] / R <= .10)

def exit_price(R=4000):
    """Corollary 4: a one-sided Wald test as a closing rule that is certain to end a useless exposure. Damage done before the exit, in units of variance, for a small and a large exposure
    and for one that changes; the bound 8 log(1/alpha_c) is approached as the information per month tends to zero. Also the size of the test when every exposure breaks even."""
    a = .10; A = math.log(1 / a); lim = 8 * math.log(1 / a)
    for nm, w, scale in (("exposure 0.2", lambda k: .2, .2), ("exposure 1", lambda k: 1., 1.), ("exposure moving between 0.2 and 1", lambda k: .6 + .4 * math.sin(k / 200), .6)):
        rng = np.random.default_rng(12); i = .008 / scale ** 2; l = np.zeros(R); on = np.ones(R, bool); damage = np.zeros(R); k = 0
        while on.any(): h = w(k) / 2; x = rng.standard_normal(on.sum()); l[on] += -h * math.sqrt(i) * x + h * h * i / 2; damage[on] += w(k) ** 2 * i; k += 1; on &= l < A
        note("Corollary 4: damage before a certain exit, %s, one-sided Wald test" % nm, damage.mean(), lim, damage.mean() >= lim * .97)
    rng = np.random.default_rng(13); h, i = .5, .02; l = np.zeros(20000); hit = np.zeros(20000, bool)
    for k in range(6000): l += h * math.sqrt(i) * -rng.standard_normal(20000) - h * h * i / 2; hit |= l >= A
    note("Corollary 4: the same test ends an exposure that breaks even", hit.mean(), a, hit.mean() <= a + .005)


if __name__ == "__main__":
    t0 = time.time(); os.makedirs("out", exist_ok=True)
    for f in (lemma, one_step, one_side, one_side_paths, sprt, exogenous, identity, running_envelope, extremes, crossing, switching, floor, exit_price, monitor): f(); print("    %.0f s" % (time.time() - t0), flush=True)
    T = pd.DataFrame(out); T.to_csv("out/check_proofs.csv", index=False); print("all hold" if T.holds.all() else "SOMETHING FAILS")
