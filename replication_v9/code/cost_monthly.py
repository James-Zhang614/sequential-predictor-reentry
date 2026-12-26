"""The first column of Table 4 at other amounts of information a month (Supplement).  Table 4 uses 0.1 units in every active month. A correction that is worth an R^2 of 1% brings 0.0101 units
a month, the pooled portfolio of the first set about 0.9. The question is whether some exposure helps, the true alignment one, the errors are normal with known variance.
    python code/cost_monthly.py        writes out/cost_monthly.csv; about a minute"""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost
from streams import logK, BETS, LADDER

STEPS, UNITS, R = (.01 / .99, .1, .9), 60., 10000


def first_units(step, seed=20261225, chunk=500):
    """information at which each rule has shown that some exposure helps; month by month, so that long histories need little memory"""
    rng = np.random.default_rng([seed, int(1e6 * step)]); T = int(math.ceil(UNITS / step)); H = cost.H; out = []
    for _ in range(R // chunk):
        when = np.zeros((chunk, 6), int); L = {c: np.zeros((chunk, 2, 4)) for c in (1., 1.5)}; D = {c: np.zeros((chunk, 8)) for c in L}
        for t in range(1, T + 1):
            x = step + math.sqrt(step) * rng.standard_normal(chunk)
            for k, c in enumerate(L):
                g = BETS / (c + BETS ** 2 * step) if c > 1 else BETS; u = g * x[:, None]; L[c][:, 0] += math.log(2) - np.logaddexp(0, -2 * u); L[c][:, 1] += logK(u) - np.log1p(c * g * g * step / 2); D[c] += logK(LADDER * x[:, None]) - c * LADDER ** 2 * step / 2
                for j, a in enumerate((L[c][:, 0], L[c][:, 1], D[c])): new = (when[:, 3 * k + j] == 0) & (cost.lme(a) >= H); when[new, 3 * k + j] = t
            if (when > 0).all(): break
        out.append(when)
    return np.concatenate(out)


if __name__ == "__main__":
    rows = []
    for s in STEPS:
        d = cost.decided(first_units(s)); 
        for j, rule in enumerate(cost.RULES): x = np.where(d[:, j] > 0, d[:, j] * s, np.inf); rows.append(dict(step=s, rule=rule, median=cost.quantile(x, .5), q80=cost.quantile(x, .8), undecided=int((d[:, j] == 0).sum()), years_median=cost.quantile(x, .5) / s / 12))
    T = pd.DataFrame(rows); T.to_csv("out/cost_monthly.csv", index=False); print(T.round(3).to_string())
