"""Why the historical mean is hard to beat, and what watching without using is worth (Sections 6.5 and 7.2).
1. With d the deviation of a forecast from its baseline and e the baseline error, the extra squared error is mean(d^2) - 2 mean(d e): the forecast pays for its own variability and earns twice its
   covariance with what the baseline misses. Averages are taken over the markets of a month and then over months, intervals from the circular block bootstrap of the paper (12 months, 10,000 draws).
   break_even_r2 is a quarter of mean(d^2) / mean(e^2): by Proposition 2 the full deviation cannot lower average risk unless at least this share of the squared error is predictable.
   estimation_cost is k sigma^2 / 120 with k the average number of selected predictors: what an unpenalised regression on k unrelated predictors would add.
   turbulent_share is the part of the extra error that comes from the tenth of the months with the highest average variance estimate.
2. Break-even beliefs: a forecaster gives probability p to corrections that are right and 1 - p to useless ones. Immediate exposure beats the monitoring rule only if p is above the value reported.
   The gains are the exactly known ones of the simulated histories behind Table 6 (out/monitor_summary.csv).
    python code/why_mean.py        after all_panels.py; writes out/decomposition.csv and out/waiting.csv"""
import os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panel import block_ci

keep = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); keep = keep if os.path.exists(os.path.join(keep, "panels6.pkl")) else "out"
FORECASTS = (("Lasso", "base", "mean"), ("elastic net", "enet", "mean"), ("ridge", "ridge", "mean"), ("combination", "comb", "mean"), ("dropped predictors", None, "base"))


def parts(P, col, base):
    """monthly averages over markets of d^2, 2 d e, e^2 and the variance estimate; share of market-months with a deviation and share of these with the right sign"""
    o = []
    for g in P.values(): f = g.q.to_numpy(float) if col is None else (g[col] - g[base]).to_numpy(float); e = (g.y - g[base]).to_numpy(float); on = np.abs(f) > 1e-8; o.append(pd.DataFrame(dict(month=g.index, own=f * f, cov=2 * f * e, e2=e * e, s2=g.s2.to_numpy(float), on=on, right=np.where(on, np.sign(f) == np.sign(e), np.nan))))
    t = pd.concat(o); return t.groupby("month")[["own", "cov", "e2", "s2"]].mean(), float(t.on.mean()), float(np.nanmean(t.right.astype(float)))


if __name__ == "__main__":
    D, _ = pickle.load(open(os.path.join(keep, "panels6.pkl"), "rb")); rows = []
    for p in ("first set", "second set", "development", "US market", "industries"):
        P = {k: g[g.in_ledger] for k, g in D[p].items()}; number = float(pd.concat([g.active for g in P.values()]).mean()); better = sum(((g.y - g["mean"]) ** 2).mean() < ((g.y - g.base) ** 2).mean() for g in P.values())
        for nm, col, base in FORECASTS:
            m, on, right = parts(P, col, base); x = m.own - m["cov"]; (a, b), (c, d) = block_ci(x), block_ci(m["cov"]); top = m.s2 >= m.s2.quantile(.9); mse = m.e2.mean()
            rows.append(dict(panel=p, forecast=nm, baseline={"mean": "mean", "base": "Lasso"}[base], months=len(m), mse_baseline=mse, extra=x.mean(), extra_lo=a, extra_hi=b, own=m.own.mean(), twice_cov=m["cov"].mean(), cov_lo=c, cov_hi=d, sd=np.sqrt(m.own.mean()), own_share=m.own.mean() / mse, break_even_r2=m.own.mean() / mse / 4, extra_share=x.mean() / mse, active=on, right_sign=right,
                             turbulent_share=x[top].sum() / x.sum(), selected=number, estimation_cost=number * mse / 120, markets=len(P), mean_better_than_lasso=better))
    T = pd.DataFrame(rows); T.to_csv("out/decomposition.csv", index=False); pd.set_option("display.width", 260, "display.max_columns", 40); print(T.round(4).to_string())
    M = pd.read_csv("out/monitor_summary.csv", dtype={"rule": str}).set_index(["case", "rule"]); o = []; zero = M.loc[("useless", "60")]
    for case, w in (("perfect", "full"), ("perfect", "half"), ("half right", "half")):
        r = M.loc[(case, "60")]; now, bad, rule = r["gain_" + w], zero["gain_" + w], r.gain; o.append(dict(case=case, exposure=w, immediate_if_right=now, immediate_if_useless=bad, rule_if_right=rule, rule_if_useless=zero.gain, break_even_belief=(zero.gain - bad) / ((now - rule) + (zero.gain - bad))))
    W = pd.DataFrame(o); W.to_csv("out/waiting.csv", index=False); print(W.round(3).to_string())
