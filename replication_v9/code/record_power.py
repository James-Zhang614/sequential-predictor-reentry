"""What could these two records have shown?  Histories with the actual information path of the pooled portfolio and of the average market of each set, but with a known constant alignment.
Also the bounds of the actual records at stricter error probabilities.
    python code/record_power.py [histories]       after design.py; writes out/record_power.csv and out/levels.csv; about one minute on one core"""
import math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streams as S

H = math.log(20.); C = 1.5; GRID = (0., .25, .5)
def lme(a): m = a.max(-1); return m + np.log(np.exp(a - m[..., None]).mean(-1))


def histories(b, s2, theta, R, rng, tails):
    """reference design on R histories; returns the share in which each statement is made by the end of the record"""
    on = b > 0; b, s2 = b[on], s2[on]; T = len(b); lam = b[0] / s2[0] * S.LADDER; A = np.zeros((R, 2, len(GRID), 2, 4)); M = np.full((R, 2, len(GRID), 2), -np.inf); D = np.zeros((R, 2, 8)); B = V = 0.
    for t in range(T):
        x = rng.standard_normal(R) if tails is None else rng.standard_t(tails, R) * math.sqrt((tails - 2) / tails)
        X = theta * b[t] + math.sqrt(s2[t]) * x; i = b[t] ** 2 / s2[t]; g = S.BETS / (C + S.BETS ** 2 * i); pen = np.log1p(C * g * g * i / 2); B += b[t]; V += s2[t]
        for k, tau in enumerate(GRID):
            z = b[t] * (X - tau * b[t]) / s2[t]
            for j, sg in enumerate((1., -1.)): u = sg * z[:, None] * g; A[:, j, k, 0] += math.log(2) - np.logaddexp(0, -2 * u); A[:, j, k, 1] += S.logK(u) - pen; M[:, j, k] = np.maximum(M[:, j, k], lme(A[:, j, k]))
        for j, sg in enumerate((1., -1.)): D[:, j] += S.logK(sg * X[:, None] * lam) - C * lam ** 2 * s2[t] / 2
    done = (M >= H).all(3); L = lambda tau: lme(D[:, 0] - lam * tau * B) >= H; U = lambda tau: lme(D[:, 1] + lam * tau * B) >= H
    return dict(units=float((b ** 2 / s2).sum()), effective=B * B / V, gate_opens=done[:, 0, 0].mean(), full_approved=done[:, 0, 2].mean(), full_rejected_every_month=done[:, 1, 2].mean(), some_helped_on_average=L(0.).mean(), full_helped_on_average=L(.5).mean(), full_rejected_on_average=U(.5).mean(), half_rejected_on_average=U(.25).mean())


if __name__ == "__main__":
    t0 = time.time(); R = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; Z = pd.read_csv("out/bounds_monthly.csv"); rows, lev = [], []
    for p in ("first set", "second set"):
        for k in ("portfolio", "raw"):
            d = Z[(Z.panel == p) & (Z.target == k)]; b, s2, X = d.b.to_numpy(float), d.s2.to_numpy(float), d.X.to_numpy(float)
            for nm, tails in (("normal", None), ("Student t5", 5)):
                for th in (0., .25, .5, 1.): rows.append(dict(panel=p, target=k, errors=nm, theta=th, **histories(b, s2, th, R, np.random.default_rng([6, len(rows)]), tails)))
            for a in (.05, .025, .05 / 3, .01, .05 / 6):
                L, U = S.average_bounds(X, b, s2, a, C); lev.append(dict(panel=p, target=k, alpha=a, lower=L[-1], upper=U[-1], full_rejected=S.first(U <= .5)[1], half_rejected=S.first(U <= .25)[1]))
            print(p, k, "%.0f s" % (time.time() - t0), flush=True)
    pd.set_option("display.width", 250, "display.max_columns", 30); T = pd.DataFrame(rows); T.to_csv("out/record_power.csv", index=False); print(T.round(3).to_string()); T = pd.DataFrame(lev); T.to_csv("out/levels.csv", index=False); print(T.round(4).to_string())
