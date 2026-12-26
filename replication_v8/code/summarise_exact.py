"""One line per case from the run-level results of the experiments with an exactly known alignment: everything the tables and the text quote.
    python code/summarise_exact.py        after exact_panel.py and monitor_rule.py; writes out/exact_summary.csv and out/monitor_summary.csv"""
import numpy as np, pandas as pd

share = lambda x: float((x > 0).mean()); med = lambda x: float(x[x > 0].median()) if (x > 0).any() else np.nan


def main():
    T = pd.read_csv("out/exact_runs.csv"); o = []
    for c, d in T.groupby("case", sort=False):
        r = dict(case=c, runs=len(d), info=d["info"].mean(), true_average=d.true_average.mean(), theta=d.theta.mean(), theta_sd=d.theta.std(), ratio=d.ratio.mean(), ratio_weighted=d.ratio_weighted.mean(), info_opened=d.info_opened.median())
        for k in ("opened", "full_approved", "full_persistent", "half_persistent", "full_average", "half_average", "gain_some", "t_test"): r[k] = share(d[k]); r[k + "_month"] = med(d[k])
        for k in ("full_average_end", "half_average_end", "miss_lower", "miss_upper", "raw_miss_lower", "raw_miss_upper", "raw_full_end", "raw_half_end", "plan1_miss_lower", "plan1_miss_upper"): r[k] = d[k].mean()
        r["plan1_opened"] = share(d.plan1_opened); o.append(r)
    S = pd.DataFrame(o).round(6); S.to_csv("out/exact_summary.csv", index=False)
    M = pd.read_csv("out/monitor_rule.csv", dtype={"rule": str}); o = []
    for (c, k), d in M.groupby(["case", "rule"], sort=False): o.append(dict(case=c, rule=k, runs=len(d), gain=d.gain.mean(), gain_half=d.gain_half.mean(), gain_full=d.gain_full.mean(), opened=share(d.opened), opened_month=med(d.opened), openings=d.openings.mean(), expired=d.expired.mean(), closed=d.closed.mean(), stopped=share(d.stopped), stopped_month=med(d.stopped), months_exposed=d.months_exposed.mean(), mean_exposure=d.mean_exposure.mean(), loses=float((d.gain < 0).mean())))
    G = pd.DataFrame(o).round(6); G.to_csv("out/monitor_summary.csv", index=False); return S, G


if __name__ == "__main__": main(); print("out/exact_summary.csv and out/monitor_summary.csv written")
