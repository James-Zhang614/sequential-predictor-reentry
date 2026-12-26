"""Where the difference between Table 4 of version 8 and the later recomputations comes from.
Version 8 printed 8.1 / 13 units for the first gate; the public reimplementation gives 7.4 / 12.0 and the author's check (table4_first_cell_check.py) 7.5 / 12.1.
1. The program of version 8 (cost_v8.py, unchanged) is run again for this cell.
2. The histories of the author's check are compared one by one with the record of cost.py: five seeds, 50,000 histories.
3. All 16 simulated cells of the public reimplementation (out/public_table4.csv) are compared with the same 10,000 histories in the record.
4. The first cell is computed under other readings of the rule: size of the correction, both ledgers above the threshold in one and the same month, time counted in calendar months.
    python code/check_table4.py        after cost.py; writes out/check_table4.csv (all cells side by side) and out/check_table4_readings.csv; about two minutes"""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost, cost_v8, table4_first_cell_check as author
from streams import logK, BETS

NAMES = {"gate, first plan": "gate_fixed", "gate, reference": "gate_damped", "average bound, $c=1$": "average_c1", "average bound, reference": "average_c1.5"}; q = cost.quantile


def paths(seed, varying, share=1., months=400, n=10000):
    """capital of the two ledgers (log) and information for the claim that some exposure helps, true alignment one, c = 1, fixed bets"""
    rng = np.random.default_rng([seed, 9]); on = rng.random((n, months)) < share; i = cost.STEP * (rng.standard_normal((n, months)) ** 2 if varying else 1.) * on; x = i + np.sqrt(i) * rng.standard_normal((n, months)); u = BETS * x[..., None]
    S, V = (cost.lme(np.cumsum(f, 1)) for f in (math.log(2) - np.logaddexp(0, -2 * u), logK(u) - np.log1p(BETS ** 2 * i[..., None] / 2))); return S >= cost.H, V >= cost.H, np.cumsum(i, 1)


def at(p, C): return np.where(p > 0, np.take_along_axis(C, np.maximum(p, 1)[:, None] - 1, 1)[:, 0], np.inf)


if __name__ == "__main__":
    T, old, pub = pd.read_csv("out/cost.csv"), pd.read_csv("out/cost_v8.csv").set_index(["question", "theta", "rule"]), pd.read_csv("out/public_table4.csv").set_index(["theta", "threshold", "method"]); Z = np.load("runs/cost_paths.npz"); P, seeds = Z["fixed_passage"], list(Z["seeds"]); N = cost.N
    t = cost_v8.run(10000, 1., 0., 1, 90., 100)["gate, first plan"]; r = old.loc[("some exposure helps", 1., "gate, first plan")]; v = (np.quantile(t, .5), np.quantile(t, .8)); assert abs(v[0] - r["median"]) < 1e-9 and abs(v[1] - r.q80) < 1e-9; print("1. program of version 8, seed 100: %.3f / %.3f units, as stored" % v)
    d = cost.decided(P[0])[:, 0].astype(int); same = 0
    for k, s in enumerate(seeds): a = author.run(int(s)); b = d[k * N:(k + 1) * N]; same += int((np.where(a > author.HORIZON, 0, a) == b).sum())
    share = float(((d > 0) & (d <= 80)).mean()); print("2. author's check: %d of %d histories reach the decision in the same month; median %.1f, 80%% %.1f units; share decided by 8.0 units %.5f" % (same, len(d), q(np.where(d > 0, d, 9999), .5) * cost.STEP, q(np.where(d > 0, d, 9999), .8) * cost.STEP, share)); assert same == len(d)
    rows, bad = [], 0
    for k, (nm, th, tau, months) in enumerate(cost.QUESTIONS):
        D = cost.decided(P[k])[:N].astype(int)
        for j, rule in enumerate(cost.RULES):
            x = np.where(D[:, j] > 0, D[:, j], 10 ** 6); mine = (q(x, .5) * cost.STEP, q(x, .8) * cost.STEP); g = pub.loc[(th, tau, NAMES[rule])]; bad += abs(mine[0] - g["median"]) > 1e-9 or abs(mine[1] - g.p80) > 1e-9 or int((D[:, j] == 0).sum()) != g.censored; o = old.loc[(nm, th, rule)]; f = T[(T.question == nm) & (T.theta == th) & (T.rule == rule)].set_index("design")
            rows.append(dict(question=nm, theta=th, rule=rule, v8_median=o["median"], v8_q80=o.q80, varying_median=f["median"]["varying"], varying_q80=f.q80["varying"], fixed_median=f["median"]["fixed"], fixed_q80=f.q80["fixed"], public_median=g["median"], public_q80=g.p80))
    print("3. public reimplementation: %d of 16 cells differ from the record of the same seed" % bad); assert bad == 0; R = pd.DataFrame(rows); R.to_csv("out/check_table4.csv", index=False); pd.set_option("display.width", 220); print(R.round(2).to_string())
    out = []
    for varying in (False, True):
        for share in (1., .9):
            A = [paths(s, varying, share) for s in seeds]; S, V, C = (np.concatenate([a[k] for a in A]) for k in range(3)); later = np.where((S.any(1)) & (V.any(1)), np.maximum(S.argmax(1), V.argmax(1)) + 1, 0); both = cost.passage(S & V); name = "size varies" if varying else "size fixed"
            for reading, x in (("each ledger once, information", at(later, C)), ("both in the same month, information", at(both, C)), ("each ledger once, 0.1 units for every calendar month", np.where(later > 0, later * cost.STEP, np.inf))): out.append(dict(size=name, active_share=share, reading=reading, median=q(x, .5), q80=q(x, .8), undecided=int((~np.isfinite(x)).sum())))
    O = pd.DataFrame(out); O.to_csv("out/check_table4_readings.csv", index=False); print(O.round(2).to_string())
