"""Stress tests with an exactly known conditional mean: volatility breaks, two volatility regimes, skewed Student t errors, errors in the variance estimate,
crises that hit all markets at once, both assumptions broken together, and alignments that change over time.
    python code/stress.py            writes out/stress_single.csv, stress_grid.csv, varying.csv, crisis.csv; about ten minutes on two cores"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulate as M

LONG = dict(T=600, share=.9, run=60, onesign=1); hit = lambda d, c: float((d[c] > 0).mean())
CRISIS = dict(vol=3, level=6., enter=.02, leave=.12); SKEW = dict(law=2, gamma=.7)


def skewness(gamma, df=5., n=4000000, seed=0):
    """skewness of the standardised skewed t law"""
    r = np.random.default_rng(seed); t = np.abs(r.standard_t(df, n)); x = np.where(r.random(n) < gamma ** 2 / (1 + gamma ** 2), gamma * t, -t / gamma); x = (x - x.mean()) / x.std(); return float((np.clip(x, -60, 60) ** 3).mean())


def rates(**kw):
    """false statements about a useless correction: the gate of the first plan, the reference gate, each ledger of the reference gate, the average bounds, a repeated t-test;
    ratio: information-weighted mean of squared errors over variance estimates; exceeded: share of histories in which the weighted average of the true variance over its estimate is above c = 1.5 at some time"""
    a, b = M.exact(20000, seed=11, **{**LONG, **kw}), M.exact(20000, seed=11, **{**LONG, **kw}, c=1.5, damped=1, c_avg=1.5)
    return dict(info=float(b["info"].mean()), gate_first=hit(a, "some_both"), gate=hit(b, "some_both"), sym=hit(b, "some_sym"), var=hit(b, "some_var"), avg_first=float(a.std_miss_lower.mean()), avg=float(b.std_miss_lower.mean()), avg_raw=float(b.raw_miss_lower.mean()), t_test=hit(b, "t_test"), ratio=float(b.ratio.mean()), exceeded=float((b.slack > 0).mean()))


def single():
    rows = [("Constant variance, Gaussian errors", {}), ("GARCH(1,1), Student $t_5$ errors", dict(vol=1, law=1)), ("GARCH with level breaks, variance $\\times4$", dict(vol=2, level=4., enter=.02, law=1)), ("Two regimes, crisis variance $\\times6$", dict(CRISIS, law=1)), ("Skewed $t_5$ errors, constant variance", SKEW),
            ("Random error in the variance estimate", dict(vol=1, law=1, error=.5)), ("Skewed errors in two regimes, random error in the estimate", dict(SKEW, **CRISIS, error=.5)), ("Variance estimate half of the truth", dict(understate=2.)), ("Skewed errors, estimate half of the truth", dict(SKEW, understate=2.)), ("Skewed errors, estimate a quarter of the truth", dict(SKEW, understate=4.))]
    T = pd.DataFrame([dict(case=n, **rates(**k)) for n, k in rows]); T.to_csv("out/stress_single.csv", index=False); print(T.round(4).to_string(), flush=True)


def grid():
    rows = []
    for g in (1., .9, .8, .7, .6):
        sk = skewness(g)
        for u in (1., 1.5, 2., 3., 4.): rows.append(dict(gamma=g, skewness=sk, understate=u, **rates(law=2, gamma=g, understate=u)))
    T = pd.DataFrame(rows); T.to_csv("out/stress_grid.csv", index=False); print(T.pivot(index="gamma", columns="understate", values="gate").round(4).to_string(), flush=True)


def varying():
    """claims about every month against claims about the average when the alignment changes"""
    rows, base = [], dict(T=600, share=.9, run=20, vol=1, law=1, c=1.5, damped=1, c_avg=1.5, react=0.)
    for nm, k in (("Constant, $\\theta=0$", {}), ("Constant, $\\theta=\\frac14$", dict(th1=.25)), ("Constant, $\\theta=1$", dict(th1=1.)), ("Switches between $-1$ and $1$, five years on average", dict(pattern=1, th1=-1., th2=1., duration=60)), ("$1$ in calm, $-1$ in turbulent months", dict(pattern=3, th1=1., th2=-1.)), ("$-1$ in calm, $1$ in turbulent months", dict(pattern=3, th1=-1., th2=1.)), ("Falls steadily from $1$ to $-1$", dict(pattern=2, th1=1., th2=-1.)), ("Rises steadily from $-1$ to $1$", dict(pattern=2, th1=-1., th2=1.))):
        d = M.exact(20000, seed=23, **{**base, **k}); s = d.std_theta; raw = d.raw_theta
        rows.append(dict(path=nm, info=float(d["info"].mean()), average=float(s.mean()), average_raw=float(raw.mean()), opens=hit(d, "some_both"), opens_average_negative=float(((d.some_both > 0) & (s <= 0)).mean()), gain_end=float(d.std_end_gain_some.mean()), gain_end_wrong=float(((d.std_end_gain_some > 0) & (s <= 0)).mean()), full_persistent=hit(d, "full_persistent_both"), full_average_end=float(d.std_end_full_average.mean()), full_average_wrong=float(((d.std_end_full_average > 0) & (s >= .5)).mean()),
                         full_persistent_average_above=float(((d.full_persistent_both > 0) & (s >= .5)).mean()), miss_lower=float(d.std_miss_lower.mean()), miss_upper=float(d.std_miss_upper.mean()), raw_miss_lower=float(d.raw_miss_lower.mean()), raw_miss_upper=float(d.raw_miss_upper.mean()), raw_gain_end=float(d.raw_end_gain_some.mean())))
    T = pd.DataFrame(rows); T.to_csv("out/varying.csv", index=False); print(T.round(3).to_string(), flush=True)


def crisis(R=3000, T=300, K=18, seed=7):
    """a panel of 18 markets with useless corrections; in a crisis volatility and correlation rise everywhere and the common shock is skewed to the left"""
    from streams import logK; rows = []; B = np.array([.125, .25, .5, 1.]); lad = 2. ** (1 - np.arange(8)); lme = lambda a: (lambda m: m + np.log(np.exp(a - m[..., None]).mean(-1)))(a.max(-1))
    def draw(rng, size, gamma, df=5.):
        t = np.abs(rng.standard_t(df, size)); x = np.where(rng.random(size) < gamma ** 2 / (1 + gamma ** 2), gamma * t, -t / gamma); m1 = 2 * math.sqrt(df) * math.gamma((df + 1) / 2) / (math.sqrt(math.pi) * (df - 1) * math.gamma(df / 2)); m = m1 * (gamma - 1 / gamma); v = df / (df - 2) * (gamma ** 3 + gamma ** -3) / (gamma + 1 / gamma) - m * m; return (x - m) / math.sqrt(v)
    for lab, on, gamma in (("Calm throughout", False, 1.), ("Crises, symmetric shocks", True, 1.), ("Crises, common shock skewed to the left", True, .6)):
        for sg in ("agree", "disagree"):
            rng = np.random.default_rng(seed); N = 120 + T; st = np.zeros((R, N), bool); s = np.zeros(R, bool)
            for t in range(N): u = rng.random(R); s = np.where(s, u > .12, u < .02) if on else s; st[:, t] = s
            sig, rho = np.where(st, 9., 4.), np.where(st, .9, .55); f = np.where(st, draw(rng, (R, N), gamma), draw(rng, (R, N), 1.)); Y = sig[..., None] * (np.sqrt(rho)[..., None] * f[..., None] + np.sqrt(1 - rho)[..., None] * draw(rng, (R, N, K), 1.))
            sign = np.where(rng.random((R, 1 if sg == "agree" else K)) < .5, 1., -1.) * np.ones((R, K)); live = rng.random((R, K)) < .55; z = rng.standard_normal((R, K)); L = {k: np.zeros((R, 2, 4)) for k in ("first", "ref")}; hitS = {k: np.zeros((R, 2), bool) for k in L}; D = {k: np.zeros((R, 2, 8)) for k in L}; miss = {k: np.zeros((R, 2), bool) for k in L}; num = {k: 0. for k in L}; den = {k: 0. for k in L}; info = np.zeros(R)
            for t in range(120, N):
                flip = rng.random((R, K)) < .11; live = np.where(flip, rng.random((R, K)) < .55, live); new = np.where(rng.random((R, 1 if sg == "agree" else K)) < .11, -1., 1.); sign = sign * new; z = .7 * z + math.sqrt(.51) * rng.standard_normal((R, K)); q = live * sign * 1.3 * np.exp(.5 * z - .25); P = Y[:, t - 120:t]; own = np.maximum(P.var(1), P[:, -12:].var(1)); a = q / own; e, b = (a * Y[:, t]).sum(1), (a * q).sum(1); r = (P * a[:, None, :]).sum(2); v0 = np.maximum(r.var(1), r[:, -12:].var(1))
                X = (P - P.mean(1, keepdims=True)) / P.std(1, keepdims=True); C = np.matmul(X.transpose(0, 2, 1), X) / 120; X2 = X * X; noise = ((np.matmul(X2.transpose(0, 2, 1), X2) / 120 - C ** 2).sum((1, 2)) / 120); spread = ((C - np.eye(K)) ** 2).sum((1, 2)); k_ = np.minimum(1, noise / spread)[:, None, None]; C = (1 - k_) * C + k_ * np.eye(K); d = a * np.sqrt(own); v1 = np.maximum(v0, np.einsum("ri,rij,rj->r", d, C, d)); ok = b > 0
                for nm, v, c, damp in (("first", v0, 1., False), ("ref", v1, 1.5, True)):
                    v = np.where(ok, v, 1.); io = np.where(ok, b * b / v, 0.); x = np.where(ok, b * e / v, 0.); g = B / (c + B ** 2 * io[:, None]) if damp else B[None] * np.ones((R, 1)); u = g * x[:, None]; L[nm][:, 0] += math.log(2) - np.logaddexp(0, -2 * u); L[nm][:, 1] += logK(u) - np.log1p(c * g ** 2 * io[:, None] / 2); hitS[nm] |= lme(L[nm]) >= math.log(20)
                    for j, sgn in enumerate((1., -1.)): D[nm][:, j] += logK(sgn * lad * x[:, None]) - c * lad ** 2 * io[:, None] / 2
                    miss[nm] |= lme(D[nm]) >= math.log(20); num[nm] += x * x; den[nm] += io
                info += np.where(ok, b * b / v1, 0.)
            rows.append(dict(case=lab, corrections=sg, info=float(info.mean()), **{"%s_%s" % (p, k): val for k in L for p, val in (("gate", float(hitS[k].all(1).mean())), ("sym", float(hitS[k][:, 0].mean())), ("var", float(hitS[k][:, 1].mean())), ("avg", float(miss[k].any(1).mean())), ("ratio", float((num[k] / den[k]).mean())))})); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("out/crisis.csv", index=False)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    for k in sys.argv[1:] or ("single", "grid", "varying", "crisis"): t = time.time(); globals()[k](); print(k, "%.0f s" % (time.time() - t), flush=True)
