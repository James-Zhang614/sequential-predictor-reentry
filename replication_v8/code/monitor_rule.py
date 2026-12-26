"""The complete monitoring rule in the experiments with an exactly known alignment: exposures, their true gains, and how they end.
Applies evidence_gate.Monitor to the monthly streams that exact_panel.py has saved.
    python code/monitor_rule.py        writes out/monitor_rule.csv; about five minutes on two cores"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_gate as G

keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.exists(os.path.join(keep, "exact_monthly.npz")) else "out"
RULES = {"none": dict(expiry=None, stop=False), "36": dict(expiry=36, stop=False), "60": dict(expiry=60, stop=False), "84": dict(expiry=84, stop=False), "120": dict(expiry=120, stop=False), "60 stop": dict(expiry=60, stop=True)}


def one(a):
    """gains are sums over the ledger of the conditional expectation of the reduction in risk, in units of the variance estimate; the alignment is known"""
    k, case, o = a; X, m, b, v1, _ = o[:, 0].astype(float).T; q = np.where(b > 0, b, 0.); v = np.where(b > 0, v1, 1.); i, g = q * q / v, m * q / v; gain = lambda w: float((2 * w * g - w * w * i).sum()); r = []
    for nm, kw in RULES.items():
        rule = G.Monitor(alpha=.05, alpha_close=.10, target=1., c=1.5, **kw); w = np.zeros(len(q) + 1)
        for t in range(len(q)): w[t + 1] = rule.update(X[t], q[t], v[t])
        st = [s for _, s, _, _ in rule.log]; r.append(dict(run=k, case=case, rule=nm, gain=gain(w[:-1]), gain_half=gain(.5), gain_full=gain(1.), opened=st.index("exposed") + 1 if "exposed" in st else -1, openings=rule.k - 1, expired=rule.expired, closed=rule.closed, stopped=st.index("stopped") + 1 if "stopped" in st else -1, months_exposed=int((w[:-1] > 0).sum()), mean_exposure=float(w[:-1][w[:-1] > 0].mean()) if (w[:-1] > 0).any() else 0.))
    return r


if __name__ == "__main__":
    t0 = time.time(); Z = np.load(os.path.join(keep, "exact_monthly.npz")); x, case = Z["x"], Z["case"]
    with Pool(os.cpu_count() or 2) as p: r = p.map(one, [(k, str(case[k]), x[k]) for k in range(len(x))], chunksize=20)
    T = pd.DataFrame([d for l in r for d in l]); T.to_csv("out/monitor_rule.csv", index=False); pd.set_option("display.width", 250)
    print(T.assign(opened_share=T.opened > 0, stopped_share=T.stopped > 0, loss=T.gain < 0).groupby(["case", "rule"], sort=False)[["gain", "gain_half", "gain_full", "opened_share", "openings", "expired", "closed", "stopped_share", "months_exposed", "mean_exposure", "loss"]].mean().round(3).to_string()); print("%.0f s" % (time.time() - t0))
