"""How much information a decision takes: Table 4, Figure 1 and two tables of the supplement.  Errors are normal with a known variance of one.
Two designs, five seeds of 10,000 histories each:
    fixed     every active month carries exactly 0.1 units of information
    varying   the size of the correction is normal, so that an active month carries 0.1 units on average; this is the design that version 8 had used
Months without a correction multiply every ledger by one and add no information. They are left out, and time is counted in active months.
One record is kept for every history: the active month in which each ledger first reaches 1/alpha. The gate opens at the later of its two first passages.
Table 4 and Figure 1 are both computed from this record.  A quantile is the smallest amount of information by which that share of the histories has decided.
    python code/cost.py        writes runs/cost_paths.npz (the record), out/cost.csv, out/cost_curves.csv and out/cost_errors.csv; about ten minutes on two cores"""
import math, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streams import logK, BETS, LADDER
import evidence_gate as G

SEEDS = tuple(range(20261224, 20261229)); N, CHUNK, STEP, H = 10000, 125, .1, math.log(20.)
QUESTIONS = (("some exposure helps", 1., 0., 400), ("full exposure helps", 1., .5, 1400), ("full exposure does not help", 0., .5, 1400), ("half exposure does not help", 0., .25, 5000))   # true alignment, alignment to be exceeded or undercut, active months simulated
LEDGERS = ("gate c=1: symmetric", "gate c=1: variance", "average c=1", "gate c=1.5: symmetric", "gate c=1.5: variance", "average c=1.5"); RULES = {"gate, first plan": (0, 1), "gate, reference": (3, 4), "average bound, $c=1$": (2,), "average bound, reference": (5,)}
CENTRES = ((1., 0.), (1., .25), (1.5, 0.), (1.5, .25))


def lme(a): m = a.max(-1); return m + np.log(np.exp(a - m[..., None]).mean(-1))
def passage(hit): return np.where(hit.any(1), hit.argmax(1) + 1, 0)                          # active month of the first passage, 0 if there is none


def ledgers(x, i, tau, side):
    """first passages of the six ledgers.  x: q e / v and i: q^2 / v by history and active month; side +1: the alignment exceeds tau, -1: it lies below tau"""
    z, o = side * (x - tau * i), []
    for c, damped in ((1., False), (1.5, True)):
        g = BETS / (c + BETS ** 2 * i[..., None]) if damped else BETS; u = g * z[..., None]
        o += [passage(lme(np.cumsum(f, 1)) >= H) for f in (math.log(2) - np.logaddexp(0, -2 * u), logK(u) - np.log1p(c * g * g * i[..., None] / 2))]
        o.append(passage(lme(np.cumsum(logK(side * LADDER * x[..., None]) - c * LADDER ** 2 * i[..., None] / 2 - side * LADDER * tau * i[..., None], 1)) >= H))
    return np.stack(o, 1)


def misses(x, i, theta):
    """first months in which an average bound lies on the wrong side of the true average alignment theta: upper and lower bound for every pair of envelope constant and centre"""
    return np.stack([passage(lme(np.cumsum(logK(s * LADDER * (x - t0 * i)[..., None]) - c * LADDER ** 2 * i[..., None] / 2 - s * LADDER * (theta - t0) * i[..., None], 1)) >= H) for c, t0 in CENTRES for s in (-1., 1.)], 1)


def job(a):
    """the four questions for one design and one seed; the fixed design draws its numbers in the order of the public reimplementation, so that both see the same histories"""
    design, seed = a; rng = np.random.default_rng(seed if design == "fixed" else [seed, 1]); T, I, M = [], [], []
    for _, theta, tau, months in QUESTIONS:
        t, inf, m = [], [], []
        for _ in range(N // CHUNK):
            if design == "fixed": x = rng.normal(STEP * theta, math.sqrt(STEP), (CHUNK, months)); i = np.full_like(x, STEP)
            else: i = STEP * rng.standard_normal((CHUNK, months)) ** 2; x = theta * i + np.sqrt(i) * rng.standard_normal((CHUNK, months))
            p = ledgers(x, i, tau, 1 if theta > tau else -1); t.append(p); C = np.cumsum(i, 1); d = decided(p); inf.append(np.where(d > 0, np.take_along_axis(C, np.maximum(d, 1) - 1, 1), np.inf))
            m.append(misses(x, i, theta) if months in (400, 1400) else np.zeros((CHUNK, 8), int))
        T.append(np.concatenate(t)); I.append(np.concatenate(inf)); M.append(np.concatenate(m))
    return np.stack(T).astype(np.int16), np.stack(I).astype(np.float32), np.stack(M).astype(np.int16)


def decided(p):
    """active month of the decision of each of the four rules: the later first passage of its ledgers, 0 if one of them is missing"""
    return np.stack([np.where((p[:, list(k)] > 0).all(1), p[:, list(k)].max(1), 0) for k in RULES.values()], 1)


def quantile(x, share): return float(np.sort(x)[int(math.ceil(share * len(x) - 1e-9)) - 1])


if __name__ == "__main__":
    t0 = time.time(); strict, fixed = G.information_needed(.05, .80); jobs = [(d, s) for d in ("fixed", "varying") for s in SEEDS]; os.makedirs("runs", exist_ok=True)
    with Pool(os.cpu_count() or 2) as p: r = p.map(job, jobs, chunksize=1)
    rec = {d: tuple(np.concatenate([x[k] for j, x in zip(jobs, r) if j[0] == d], 1) for k in range(3)) for d in ("fixed", "varying")}
    np.savez_compressed("runs/cost_paths.npz", questions=np.array([q[0] for q in QUESTIONS]), ledgers=np.array(LEDGERS), rules=np.array(list(RULES)), seeds=np.array(SEEDS), centres=np.array(CENTRES), **{d + "_" + k: v for d in rec for k, v in zip(("passage", "information", "missed"), rec[d])})
    rows, curves, err = [], [], []; grid = np.linspace(0, 150, 301)
    for d, (T, I, M) in rec.items():
        for k, (nm, th, tau, months) in enumerate(QUESTIONS):
            g = abs(th - tau)
            for j, rule in enumerate(RULES):
                x = np.round(I[k, :, j].astype(float), 6); ok = np.isfinite(x); by = [quantile(x[s * N:(s + 1) * N], .8) for s in range(len(SEEDS))]
                rows.append(dict(design=d, question=nm, theta=th, tau=tau, rule=rule, paths=len(x), strict=strict / g ** 2, fixed=fixed / g ** 2, median=quantile(x, .5), q80=quantile(x, .8), median_seed_min=min(quantile(x[s * N:(s + 1) * N], .5) for s in range(len(SEEDS))), median_seed_max=max(quantile(x[s * N:(s + 1) * N], .5) for s in range(len(SEEDS))), q80_seed_min=min(by), q80_seed_max=max(by), undecided=int((~ok).sum()), horizon=months * STEP))
                curves.append(pd.DataFrame(dict(design=d, question=nm, theta=th, rule=rule, information=grid, decided=[(x <= v + 1e-6).mean() for v in grid])))
            if months in (400, 1400):
                for a, (c, cen) in enumerate(CENTRES):
                    for b, bound in enumerate(("upper", "lower")): m = M[k, :, 2 * a + b]; err.append(dict(design=d, question=nm, theta=th, c=c, centre=cen, bound=bound, second_moment_ratio=1 + (th - cen) ** 2 * STEP * (1 if d == "fixed" else 3), months=months, **{"wrong_by_%d_units" % (u * STEP): float(((m > 0) & (m <= u)).mean()) for u in (250, 400, 1400) if u <= months}))
    pd.DataFrame(rows).to_csv("out/cost.csv", index=False); pd.concat(curves).to_csv("out/cost_curves.csv", index=False); pd.DataFrame(err).to_csv("out/cost_errors.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(rows).drop(columns=["strict", "fixed", "tau"]).round(2).to_string()); print(pd.DataFrame(err).round(4).to_string()); print("%.0f s" % (time.time() - t0))
