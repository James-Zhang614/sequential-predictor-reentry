"""The prospective test of plan3.txt: only months from January 2026 on enter the ledgers.
    python code/prospective.py FACTORS.zip MARKET.zip [first month]
The two files are those of Global Factor Data (all countries, monthly, capped value weights) in a release that contains months after December 2025.
Writes out/prospective_*.csv and prints the answers to the three primary questions."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat, analysis as A, streams as S, developed as dv, second_set as ss
CENTRE = .25                                              # centre of the average bounds, the only change to the reference design


def main(factors, market, first="2026-01"):
    first = pd.Period(first, "M"); codes = ss.countries(market); Y = {k: v.iloc[:, 0] for k, v in dv.read_jkp(market, codes).items() if v.shape[1]}; X = {k: v for k, v in dv.read_jkp(factors, codes).items() if v.shape[1] and k in Y}; end = max(y.dropna().index[-1] for y in Y.values())
    if end < first: sys.exit("The files end in %s. No month from %s on is available yet." % (end, first))
    D = {}
    for k, d in A.records(X, Y, end=str(end)).items():
        d = d.copy(); d["in_ledger"] &= d.index >= first; d.loc[~d.in_ledger, [q for q, _ in A.CANDIDATES.values()]] = np.nan
        if d.in_ledger.any(): D[k] = d
    print("%d markets, %s to %s, %d market-months: %s" % (len(D), first, end, sum(int(d.in_ledger.sum()) for d in D.values()), " ".join(sorted(D)))); first_two = {k: A.CANDIDATES[k] for k in ("dropped, on Lasso", "Lasso, on mean")}
    T, Z, L, change, M = A.study(D, Y, "prospective", first_two, kinds=S.TARGETS); os.makedirs("out", exist_ok=True); o, rows = [], []
    for (nm, k), z in Z.items():
        l, u = S.average_bounds(z.X, z.b, z.s2, A.ALPHA, A.C, centre=CENTRE); g = S.gate(*S.as_portfolio(z), damped=True, c=A.C, alpha=A.ALPHA); e = S.estimate(z.X, z.b, z.s2); o.append(z.assign(candidate=nm, target=k, avg_lower=l, avg_upper=u, lower=g["lower"], upper=g["upper"]))
        rows.append(dict(candidate=nm, target=k, months=e["months"], information=e["clock"], theta=e["theta"], hac=e["hac"], lower=g["lower"][-1], upper=g["upper"][-1], opened=S.first(g["opened"])[0], avg_lower=l[-1], avg_upper=u[-1], full_rejected_on_average=S.first(u <= .5)[1], half_rejected_on_average=S.first(u <= .25)[1], some_gain_on_average=S.first(l > 0)[1], c_rejected=S.monitor(z.X, z.b, z.s2)))
    R = pd.DataFrame(rows); R.to_csv("out/prospective_streams.csv", index=False); L.to_csv("out/prospective_losses.csv", index=False); pd.concat(o).rename_axis("month").to_csv("out/prospective_monthly.csv"); p = R[(R.candidate == "dropped, on Lasso") & (R.target == "portfolio")].iloc[0]
    print("information %.1f units in %d months; average alignment %.3f, bounds [%.3f, %.3f]" % (p.information, p.months, p.theta, p.avg_lower, p.avg_upper)); yes = lambda k: "yes, after %d ledger months" % k if k > 0 else "not yet"
    print("P1 gate open:", yes(p.opened)); print("P2 full exposure did not lower risk on average:", yes(p.full_rejected_on_average)); print("P3 some positive exposure lowered risk on average:", yes(p.some_gain_on_average))


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    main(*sys.argv[1:4])
