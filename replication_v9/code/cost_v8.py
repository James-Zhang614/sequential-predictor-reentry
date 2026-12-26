"""How much information a decision takes: the two lower bounds of Theorem 1 next to the gate and the average bounds, in simulations with a known variance.
    python code/cost.py [paths]       writes out/cost.csv and out/cost_curves.csv; about four minutes on one core"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streams import logK, BETS, LADDER
import evidence_gate as G

STRICT, FIXED = G.information_needed(.05, .80); H = math.log(20.)
QUESTIONS = (("some exposure helps", 1., 0., 1), ("full exposure helps", 1., .5, 1), ("full exposure does not help", 0., .5, -1), ("some exposure helps", .25, 0., 1), ("half exposure does not help", 0., .25, -1))
RULES = (("gate, first plan", 1., False), ("gate, reference", 1.5, True)), (("average bound, $c=1$", 1.), ("average bound, reference", 1.5))


def lme(a): m = a.max(-1); return m + np.log(np.exp(a - m[..., None]).mean(-1))


def run(R, theta, tau, side, units, seed, mean_info=.1, share=.9):
    """first information total at which every rule answers the question; side +1: alignment above tau, -1: below tau"""
    rng = np.random.default_rng(seed); info = np.zeros(R); L = {n: np.zeros((R, 2, 4)) for n, *_ in RULES[0]}; M = {n: np.full((R, 2), -np.inf) for n in L}; D = {n: np.zeros((R, 8)) for n, _ in RULES[1]}; T = {n: np.full(R, np.nan) for n in (*L, *D)}; q0 = None
    while True:
        q = rng.standard_normal(R) * math.sqrt(mean_info) * (rng.random(R) < share); xi = rng.standard_normal(R); i = q * q; info += i; x = q * (theta * q + xi); z = side * (x - tau * i)
        for n, c, damp in RULES[0]:
            g = BETS / (c + BETS ** 2 * i[:, None]) if damp else BETS[None]; u = g * z[:, None]; L[n][:, 0] += math.log(2) - np.logaddexp(0, -2 * u); L[n][:, 1] += logK(u) - np.log1p(c * g * g * i[:, None] / 2); M[n] = np.maximum(M[n], lme(L[n])); new = np.isnan(T[n]) & (M[n] >= H).all(1); T[n][new] = info[new]
        for n, c in RULES[1]:
            D[n] += logK(side * LADDER * x[:, None]) - c * LADDER ** 2 * i[:, None] / 2; v = lme(D[n] - side * LADDER * tau * info[:, None]); new = np.isnan(T[n]) & (v >= H); T[n][new] = info[new]
        if (info.min() > units) or all(np.isfinite(t).all() for t in T.values()): return T


if __name__ == "__main__":
    t0 = time.time(); R = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; rows, curves = [], []; os.makedirs("out", exist_ok=True)
    for k, (nm, th, tau, side) in enumerate(QUESTIONS):
        g = abs(th - tau); T = run(R, th, tau, side, 90 / g ** 2, 100 + k)
        for n, t in T.items(): f = np.where(np.isfinite(t), t, np.inf); rows.append(dict(question=nm, theta=th, tau=tau, margin=g, rule=n, strict=STRICT / g ** 2, fixed=FIXED / g ** 2, median=float(np.quantile(f, .5)), q80=float(np.quantile(f, .8)), decided=float(np.isfinite(t).mean()), mean=float(np.mean(np.where(np.isfinite(t), t, 90 / g ** 2)))))
        x = np.linspace(0, 150, 301); curves += [pd.DataFrame(dict(question=nm, theta=th, rule=n, information=x, decided=[(t <= v).mean() for v in x])) for n, t in T.items()]
        print(pd.DataFrame(rows[-4:]).round(2).to_string(), "%.0f s" % (time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv("out/cost.csv", index=False); pd.concat(curves).to_csv("out/cost_curves.csv", index=False)
