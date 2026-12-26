"""The centre of the average bounds (Section 5.3) in the experiments with an exactly known alignment: how often each bound is ever wrong, and what is decided by the end.
Applies streams.average_bounds to the monthly streams that exact_panel.py has saved.
    python code/centre_check.py        writes out/centre_exact.csv; about one minute on two cores"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streams as S

keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.exists(os.path.join(keep, "exact_monthly.npz")) else "out"


def one(a):
    k, case, o = a; r = []
    for j, target in enumerate(("portfolio", "raw")):
        X, m, b, v, _ = o[:, j].astype(float).T; on = b > 0
        if target == "portfolio": w = np.where(on, b / np.where(on, v, 1.), 0.); X, m, b, v = X * w, m * w, b * w, b * w        # risk in units of the portfolio's own variance
        else: v = np.where(on, v, 0.)
        true = np.cumsum(m) / np.maximum(np.cumsum(b), 1e-300); seen = np.cumsum(b) > 0
        for c in (0., .25, .5): L, U = S.average_bounds(X, b, v, .05, 1.5, centre=c); r.append(dict(run=k, case=case, target=target, centre=c, miss_lower=bool((L[seen] > true[seen] + 1e-9).any()), miss_upper=bool((U[seen] < true[seen] - 1e-9).any()), full_rejected=U[-1] <= .5, half_rejected=U[-1] <= .25, some_helped=L[-1] > 0, wrong_verdict=bool(((U[seen] <= .5) & (true[seen] > .5 + 1e-9)).any())))
    return r


if __name__ == "__main__":
    t0 = time.time(); Z = np.load(os.path.join(keep, "exact_monthly.npz")); x, case = Z["x"], Z["case"]
    with Pool(os.cpu_count() or 2) as p: r = p.map(one, [(k, str(case[k]), x[k]) for k in range(len(x))], chunksize=20)
    T = pd.DataFrame([d for l in r for d in l]); G = T.groupby(["target", "case", "centre"], sort=False)[["miss_lower", "miss_upper", "full_rejected", "half_rejected", "some_helped", "wrong_verdict"]].mean().reset_index(); G.to_csv("out/centre_exact.csv", index=False); pd.set_option("display.width", 250); print(G.round(4).to_string()); print("%.0f s" % (time.time() - t0))
