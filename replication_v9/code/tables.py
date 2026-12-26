"""Writes every table of the paper and of the supplement that holds a computed number as LaTeX into tex/, from the files in out/ (and out5/, the results of revision 5 that are quoted)."""
import math, os
import numpy as np, pandas as pd
from scipy import stats

z = stats.norm.ppf; OLD = "out5" if os.path.isdir("out5") else "../r5/out"; os.makedirs("tex", exist_ok=True)
kl = lambda a, b: a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)); STRICT, FIXED = 2 * kl(.8, .05), (z(.95) + z(.80)) ** 2
def write(name, s): open(f"tex/{name}.tex", "w", encoding="utf-8").write(s)
def table(name, caption, label, size, cols, head, body, note, extra="", tail=""):
    write(name, "\\begin{table}[htbp]\n\\caption{%s}\\label{%s}\n\\%s\n%s\\begin{tabularx}{\\linewidth}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabularx}\n\\tnote{%s}\n\\end{table}\n" % (caption, label, size, extra, cols, head, body, note))
def two(name, caption, label, size, blocks, note):
    """a table with several panels; blocks: (title, extra, cols, head, body)"""
    write(name, "\\begin{table}[htbp]\n\\caption{%s}\\label{%s}\n\\%s\n" % (caption, label, size) + "\\par\\vspace{7pt}\n".join("{%s\\emph{%s}\\par\\vspace{2pt}\n\\begin{tabularx}{\\linewidth}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabularx}}\n" % (e, t, c, h, b) for t, e, c, h, b in blocks) + "\\tnote{%s}\n\\end{table}\n" % note)
def rows(items): return "\n".join("\\midrule" if r is None else (r[0] if len(r) == 1 else r[0] + " & " + " & ".join(r[1:])) + r"\\" for r in items)
FIRST = lambda w: r"@{}>{\raggedright\arraybackslash}p{%s\linewidth}" % w; TIGHT = "\\setlength{\\tabcolsep}{3.5pt}\n"
pc0 = lambda x: "%.0f\\%%" % (100 * x); pc1 = lambda x: "%.1f\\%%" % (100 * x); pc2 = lambda x: "%.2f\\%%" % (100 * x)
s2 = lambda x: "$%.2f$" % (0 if abs(x) < .005 else x); s3 = lambda x: "$%s%.3f$" % ("+" if x > .0005 else ("-" if x < -.0005 else ""), abs(x)); iv2 = lambda a, b: "$[%.2f,\\,%.2f]$" % (a, b); iv3 = lambda a, b: "$[%s,\\,%s]$" % ("%+.3f" % a, "%+.3f" % b)
num = lambda x: ("%.1f" % x) if x < 9.95 else f"{x:,.0f}"; mon = lambda k: "%d" % k if k > 0 else "--"; big = lambda x: f"{int(x):,}"
head = lambda t: "\\multicolumn{%d}{@{}l}{\\emph{%s}}"
LASSO = "dropped, on Lasso"; streams = lambda: pd.read_csv("out/panels_streams.csv")


def breakeven():
    k, lam = 120 / 132, (.06, .10, .16, .22, .30)
    table("tab_breakeven", "Predictability needed from one freshly dropped predictor", "tab:breakeven", "small", "@{}lRRRRR@{}", "Lasso penalty $\\lambda$ & .06 & .10 & .16 & .22 & .30\\\\",
          rows([("Correction-to-error ratio $\\kappa^2\\lambda^2$", *[pc2((k * l) ** 2) for l in lam]), ("True $\\Rt$ at which full exposure breaks even", *[pc2((k * l / 2) ** 2) for l in lam]), ("True $\\Rt$ at which half exposure breaks even", *[pc2((k * l / 4) ** 2) for l in lam]), ("Best weight if the true $\\Rt$ is 1\\%", *["%.2f" % min(1, .1 / (k * l)) for l in lam])]),
          "\\Cref{cor:lasso} with $n=120$, $\\kappa=120/132$ and the residual score at the selection boundary. All values refer to months in which the predictor is on the list.")


def horizon():
    R = (.0025, .005, .01, .02, .04); f = lambda k, r, p: num(k / (p * r / (1 - r)) / 12); nm = lambda r: ("%.2f" % (100 * r)).rstrip("0").rstrip(".") + "\\%"
    table("tab_horizon", "Years of monthly data before some positive exposure can be certified", "tab:horizon", "small", "@{}lRRRRRRRR@{}", " & \\multicolumn{4}{c}{Strict bound for every rule} & \\multicolumn{4}{c}{Planning value, fixed total}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nPredictability $\\Rt$ & $p=1$ & $p=.6$ & $p=.3$ & $p=.15$ & $p=1$ & $p=.6$ & $p=.3$ & $p=.15$\\\\",
          rows([(nm(r), *[f(STRICT, r, p) for p in (1, .6, .3, .15)], *[f(FIXED, r, p) for p in (1, .6, .3, .15)]) for r in R]), "Necessary lengths of the record by \\cref{cor:horizon}, under the conditions of \\cref{rem:conditions}: normal errors, false approval probability 5\\%, power 80\\%, timing factor $h=1$. For other values the entries are divided by $h$. $p$ is the share of months in which the correction is active, and $\\Rt$ refers to those months. The claim that the best exposure helps needs four times as long.")


def baselines():
    T = pd.read_csv("out/panels_mse.csv").set_index("panel"); nm = {"development": "Development markets", "first set": "First set", "second set": "Second set", "US market": "US market index", "industries": "US industries, relative returns"}; st = {k: v for k, v in streams()[lambda d: (d.candidate == LASSO) & (d.target == "portfolio") & (d.design == "reference")].set_index("panel")[["start", "end"]].iterrows()}
    B = []
    for k, n in nm.items(): r = T.loc[k]; v = {m: r[m] for m in ("mean", "comb", "ridge", "enet", "base")}; lo = min(v.values()); B.append((n, "%d" % r.series, st[k].start[:4] + "--" + st[k].end[:4], big(r.series_months), *["\\textbf{%.2f}" % x if x == lo else "%.2f" % x for x in v.values()]))
    table("tab_baselines", "Mean squared error of five baseline forecasts", "tab:baselines", "small", FIRST(.24) + "Rl" + "RRRRRR@{}", "Panel & Series & Ledger & Series-months & Mean & Combi\\-nation & Ridge & Elastic net & Lasso\\\\", rows(B),
          "Squared percentage points, averaged over the series in the ledger in each month and then over months. Mean: average of the last 120 months. Combination: equal-weighted average of one-predictor regressions. All penalties are chosen with the same rolling rule. Bold: lowest value of the row.", TIGHT)


RULES4 = (("gate, first plan", "Gate, $c=1$, fixed bets"), ("gate, reference", "Gate, $c=1.5$, damped bets"), ("average bound, $c=1$", "Average bound, $c=1$"), ("average bound, reference", "Average bound, $c=1.5$")); ASK4 = [("some exposure helps", 1.), ("full exposure helps", 1.), ("full exposure does not help", 0.), ("half exposure does not help", 0.)]


def cost():
    T = pd.read_csv("out/cost.csv"); T = T[T.design == "fixed"]; g = lambda q, th, r, c: T[(T.question == q) & (T.theta == th) & (T.rule == r)][c].iloc[0]; f = lambda x: "%.1f" % x if np.isfinite(x) else "--"; any_ = "gate, first plan"; assert (T.paths == 50000).all()
    B = [("Every rule, expected information, strict bound", *[f(g(q, t, any_, "strict")) for q, t in ASK4]), ("One look, total fixed in advance", *[f(g(q, t, any_, "fixed")) for q, t in ASK4]), None] + [(n, *["%s\\,/\\,%s" % (f(g(q, t, r, "median")), f(g(q, t, r, "q80"))) for q, t in ASK4]) for r, n in RULES4]
    table("tab_cost", "Units of information needed for a decision, $\\alpha=5\\%$", "tab:cost", "small", FIRST(.33) + "RRRR@{}", " & \\multicolumn{2}{c}{Correction is perfect, $\\theta=1$} & \\multicolumn{2}{c}{Correction is useless, $\\theta=0$}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nTo be shown & some exposure helps & full exposure helps & full does not help & half does not help\\\\", rows(B),
          "First two rows: \\cref{thm:ceiling} for 80\\% power. Other rows: information at which half\\,/\\,80\\% of 50,000 simulated histories (five seeds of 10,000) have reached the decision, counted in active months, each of which carries exactly 0.1 units. Normal errors with known variance. A gate opens in the month in which the second of its two ledgers reaches 20 for the first time. Histories without a decision, at most \\CostOpen{} in any cell, stay in the count. The gate answers for every month, the average bound for the average.")


def cost_versions():
    T, V, M = pd.read_csv("out/cost.csv"), pd.read_csv("out/check_table4.csv"), pd.read_csv("out/cost_monthly.csv"); pair = lambda a, b: "%.1f\\,/\\,%.1f" % (a, b); B = []; ask = {"some exposure helps": "Perfect correction: some exposure helps", "full exposure helps": "Perfect correction: full exposure helps", "full exposure does not help": "Useless correction: full exposure does not help", "half exposure does not help": "Useless correction: half exposure does not help"}
    for q, _ in ASK4:
        if B: B.append(None)
        B.append(["\\multicolumn{5}{@{}l}{\\emph{%s}}" % ask[q]])
        for r, n in RULES4: v = V[(V.question == q) & (V.rule == r)].iloc[0]; B.append((n, *[pair(v[k + "_median"], v[k + "_q80"]) for k in ("fixed", "varying", "v8", "public")]))
    m = lambda st, r: M[(np.abs(M.step - st) < 1e-3) & (M.rule == r)].iloc[0]; C = [(n, *[pair(m(st, r)["median"], m(st, r).q80) for st in (.0101, .1, .9)], "%.0f" % m(.0101, r).years_median) for r, n in RULES4]
    two("tab_cost_versions", "Information needed for a decision under other designs of the simulation", "tab:cost-versions", "footnotesize", [
        ("Panel A. All cells of Table~\\ref*{M-tab:cost} of the paper", TIGHT, FIRST(.29) + "RRRR@{}", " & 0.1 units in every active month & 0.1 units on average, size varies & Earlier version, size varies & Public code, 0.1 units in every month\\\\\nHistories & 50,000 & 50,000 & 10,000 & 10,000\\\\", rows(B)),
        ("Panel B. Perfect correction, some exposure helps, by information in a month", TIGHT, FIRST(.29) + "RRRR@{}", " & 0.0101 units & 0.1 units & 0.9 units & 0.0101 units, median in years\\\\", rows(C))],
        "Units at which half\\,/\\,80\\% of the histories have reached the decision. First column of Panel A: Table~\\ref*{M-tab:cost} of the paper. Size varies: the correction is drawn from a normal distribution, so that the information of a month is 0.1 times a squared standard normal variable. Panel B: 10,000 histories; 0.0101 units a month correspond to $\\Rt=1\\%$, 0.9 units to the pooled portfolio of the first set.")


def stress():
    T = pd.read_csv("out/stress_single.csv"); B = []
    for i, r in T.iterrows():
        if i in (5, 7): B.append(None)
        B.append((r.case, "no" if "kewed" in r.case else "yes", "%.2f" % r.ratio, pc0(r.exceeded), pc1(r.t_test), pc1(r["sym"]), pc1(r["var"]), pc1(r["gate"]), pc1(r.gate_first), pc1(r.avg), pc1(r.avg_first)))
    table("tab_stress", "False statements about a useless correction in fifty years of monthly data", "tab:stress", "footnotesize", FIRST(.29) + "RRRRRRRRRR@{}", " & \\multicolumn{3}{c}{Assumptions} & & \\multicolumn{3}{c}{Reference design} & First plan & \\multicolumn{2}{c}{Average bound $L_n$}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}\\cmidrule(lr){9-9}\\cmidrule(l){10-11}\nErrors and variance estimate & Sym\\-metry & Ratio & $>1.5$ & Repeated $t$-test & Symm. ledger & Variance ledger & Gate & Gate & $c=1.5$ & $c=1$\\\\", rows(B),
          "Share of 20,000 histories of 600 months in which a correction with $\\theta=0$ is ever approved (gate, ledgers, $t$-test after 24 active months) or in which $L_n$ ever exceeds the true average alignment. Nominal level 5\\%. Assumptions: symmetry of the errors; information-weighted ratio of squared errors to variance estimates, mean over histories; share of histories in which the weighted average of $v_i/\\hs_i^2$ exceeds $c=1.5$ at some time. A ratio above 1.5 marks a stress test beyond the envelope, for which only symmetry protects the gate and nothing protects $L_n$. The correction is always positive and active in 90\\% of months, the worst case for the symmetric ledger. The baseline is the 120-month mean and the variance estimate the larger of the 12- and 120-month variance of simulated returns. Skewed errors: $t_5$ with inverse scale factors \\citep{FernandezSteel1998}, $\\gamma=0.7$, tail to the left.", "\\setlength{\\tabcolsep}{3pt}\n")


def varying():
    T = pd.read_csv("out/varying.csv"); B = []
    for i, r in T.iterrows():
        if i == 3: B.append(None)
        B.append((r.path, s2(r.average), pc1(r.opens), pc1(r.opens_average_negative), pc1(r.gain_end), pc1(r.full_persistent), pc1(r.full_average_end), pc1(r.miss_lower), pc1(r.miss_upper)))
    table("tab_varying", "Claims about every month and claims about the average when the alignment moves", "tab:varying", "footnotesize", FIRST(.27) + "RRRRRRRR@{}", " & & \\multicolumn{2}{c}{Gate opens} & $L_n>0$ & \\multicolumn{2}{c}{Full exposure rejected} & \\multicolumn{2}{c}{Bound ever wrong}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\nPath of $\\theta_t$ & Average alignment & in all & average $\\le0$ & at the end & every month & on average & $L_n$ & $U_n$\\\\", rows(B),
          "20,000 histories of 600 months with $t_5$ GARCH errors, active in 90\\% of months, reference design. Average alignment: weighted by information, mean over histories. Average $\\le0$: the gate opens although the average alignment over the whole history is not positive. Such an opening is still correct, because it rejects only the claim that the correction was never useful.", TIGHT)


def exact():
    T = pd.read_csv("out/exact_summary.csv"); B = []; med = lambda s, m: "%.0f" % m if s > .5 else "--"; sh = lambda x: pc0(x) if x in (0., 1.) or .0095 < x < .9905 else pc1(x)
    lab = {"useless": "Useless, $\\theta=0$", "half right": "Half right, $\\theta=\\frac12$", "perfect": "Perfect, $\\theta=1$", "perfect in half of the markets": "Perfect in half of the markets", "perfect until 2012, then useless": "Perfect until 2012, then useless", "useless until 2012, then perfect": "Useless until 2012, then perfect"}
    for i, d in T.iterrows():
        if i == 3: B.append(None)
        B.append((lab[d.case], "%d" % d.runs, "%.0f" % d["info"], s2(d.true_average), s2(d.theta), sh(d.opened), med(d.opened, d.opened_month), sh(d.full_approved), sh(d.full_persistent), pc0(d.full_average_end), pc0(d.half_average_end), pc1(d.miss_lower), pc1(d.miss_upper), sh(d.t_test)))
    G, M = pd.read_csv("out/centre_grid.csv"), pd.read_csv("out/centre_moments.csv"); G["centre"], M["centre"] = G.centre.astype(str), M.centre.astype(str); G = G[G.c == 1.5].set_index(["case", "centre"]); M = M.set_index(["case", "centre"]); C = []
    for z, n in (("0.0", "$0$ (reference design)"), ("0.25", "$\\frac14$"), ("0.5", "$\\frac12$"), ("1.0", "$1$"), ("running", "Running, \\eqref{eq:posterior}")):
        p, u, a, b = G.loc[("perfect", z)], G.loc[("useless", z)], M.loc[("perfect", z)], M.loc[("useless", z)]; assert a.below == 0 and b.above == 0; f2 = lambda x: "%.2f" % x if x else "0"; C.append((n, f2(a.noise), f2(a.above), "%.2f" % (a.noise + a.above), pc1(p.miss_upper / p.runs), pc1(p.wrong_full / p.runs), f2(b.noise), f2(b.below), "%.2f" % (b.noise + b.below), pc1(u.miss_lower / u.runs), pc1(u.rejected_full / u.runs), pc1(u.rejected_half / u.runs)))
    two("tab_exact", "The whole procedure when the conditional mean is known exactly", "tab:exact", "footnotesize", [
        ("Panel A. Reference design, centre of the average bounds at zero", "\\setlength{\\tabcolsep}{2.6pt}\n", FIRST(.2) + "RRRRRRRRRRRRR@{}", " & & & \\multicolumn{2}{c}{Average $\\theta$} & \\multicolumn{3}{c}{Gate} & \\multicolumn{3}{c}{Rejected by 2025} & \\multicolumn{2}{c}{Ever wrong} & \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-13}\nCorrections are & Runs & Units & true & est. & opens & me\\-dian month & full appr. & full, each month & full, avg. & half, avg. & $L_n$ & $U_n$ & $t$-test\\\\", rows(B)),
        ("Panel B. Centre of the average bounds: condition of \\cref{thm:average} and error rates, $c=1.5$", "\\setlength{\\tabcolsep}{2.6pt}\n", FIRST(.2) + "RRRRRRRRRRR@{}", " & \\multicolumn{5}{c}{Perfect corrections, $\\theta=1$: upper bound $U_n$} & \\multicolumn{6}{c}{Useless corrections, $\\theta=0$: lower bound $L_n$}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-12}\nCentre $\\tau_0$ & noise & signal & sum & $U_n$ ever wrong & full wrongly rejected & noise & signal & sum & $L_n$ ever wrong & full rejected & half rejected\\\\", rows(C))],
          "Portfolio target, reference design. Predictors, availability and correlations of the nineteen markets of the first set; returns drawn month by month as $y=B+\\theta q+\\sigma\\varepsilon$ with $t_5$ errors and GARCH volatility, so that $B$, $q$ and $\\sigma$ depend on the simulated past and the alignment equals $\\theta$ by construction. Full approved (appr.): $\\ell_n\\ge\\frac12$ at some time. Rejected: the claim that full or half exposure helped in each month, or on average (avg.). $t$-test: a one-sided 5\\% test consulted every month ever approves. Panel B, 500 runs each: noise and signal are the two parts of \\cref{as:avg} in units of the variance estimate, averaged over the runs. The assumption allows a sum of 1.5 in every month. Where the sum is larger, \\cref{thm:average} gives no guarantee and the error rate is only a simulation result. Wrongly rejected: full exposure had lowered risk on average.")


def rule():
    T = pd.read_csv("out/monitor_summary.csv", dtype={"rule": str}); lab = {"useless": "Useless, $\\theta=0$", "half right": "Half right, $\\theta=\\frac12$", "perfect": "Perfect, $\\theta=1$", "perfect in half of the markets": "Perfect in half of the markets", "perfect until 2012, then useless": "Perfect until 2012, then useless", "useless until 2012, then perfect": "Useless until 2012, then perfect"}; B = []; f = lambda x: "$%+.1f$" % x if abs(x) >= .05 else "$0$"; m = lambda s, x: "%.0f" % x if s > .1 else "--"
    for i, (c, d) in enumerate(T.groupby("case", sort=False)):
        if i == 3: B.append(None)
        g = d.set_index("rule"); n, s = g.loc["none"], g.loc["60 stop"]; B.append((lab[c], pc0(n.opened), m(n.opened, n.opened_month), f(n.gain_full), f(n.gain_half), *[f(g.gain[k]) for k in ("none", "120", "60", "36")], pc0(s.stopped), m(s.stopped, s.stopped_month), f(s.gain)))
    table("tab_rule", "The complete monitoring rule in the experiments of \\cref{tab:exact}", "tab:rule", "footnotesize", FIRST(.22) + "RRRRRRRRRRR@{}", " & \\multicolumn{2}{c}{Opening} & \\multicolumn{2}{c}{Fixed exposure} & \\multicolumn{4}{c}{Rule, openings expire after} & \\multicolumn{3}{c}{60 months, futility stop}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-12}\nCorrections are & runs & month & full & half & never & 120 & 60 & 36 & stops & month & gain\\\\", rows(B),
          "Entries without a unit are true gains: the sum over the ledger of the conditional expectation of the reduction in portfolio risk, in units of the portfolio's variance estimate, averaged over the runs. Positive is better. Opening: share of runs with at least one opening and median month of the first. $\\alpha=5\\%$, $\\alpha_c=10\\%$, no cap. The futility stop ends the watch when full exposure is rejected for every month.", "\\setlength{\\tabcolsep}{3pt}\n")


def procedure():
    O = pd.concat([pd.read_csv(OLD + "/simD_procedure.csv"), pd.read_csv(OLD + "/simD2_factor.csv")]).set_index("scenario"); lab = {"No predictability": "None", "One lasting predictor, R2 1%": "One lasting predictor, 1\\%", "One lasting predictor, R2 2%": "One lasting predictor, 2\\%", "One lasting predictor, R2 4%": "One lasting predictor, 4\\%", "One lasting predictor, R2 8%": "One lasting predictor, 8\\%", "Five lasting predictors, R2 4%": "Five lasting predictors, 4\\%", "One predictor, R2 4%, changes every 5 years": "One, replaced every 5 years, 4\\%"}; B = []
    for k in [*lab, *[x for x in O.index if x not in lab]]: r = O.loc[k]; B.append((lab.get(k) or "Factor shared by all, %s\\%%" % k.split("R2 ")[1].rstrip("%"), pc0(r.list_share), pc1(r.claimed), "$%.3f$" % r.theta, s3(r.lasso_vs_mean), s3(r.risk_half), s3(r.risk_full), s3(r.risk_skeptical), "$%.3f$" % abs(r.risk_gate), pc1(r.gate_open)))
    table("tab_procedure", "Alignment of the corrections with simulated predictors", "tab:procedure", "footnotesize", FIRST(.25) + "RRRRRRRRR@{}", " & & & & \\multicolumn{5}{c}{Change in risk} & \\\\\n\\cmidrule(lr){5-9}\nSource of predictability, monthly $\\Rt$ & List months & Ratio $\\Cr$ & Align\\-ment & Lasso$-$ mean & Half exp. & Full exp. & Sceptical prior & Gate & Gate opens\\\\", rows(B),
          "400 samples of 312 scored months, 150 predictors with three common factors, monthly variance 20, $t_5$ GARCH innovations, settings of the first plan. Alignment: $\\sum\\mu_tq_t/\\sum q_t^2$ over all samples, from the true conditional mean; its standard errors are between 0.003 and 0.010. The first risk column compares the Lasso with the 120-month mean, the others compare a rule with the Lasso. Negative is better. The last column counts samples with any exposure.", TIGHT)


def realtime():
    T = pd.read_csv("out/realtime_entry.csv").set_index(["design", "entry", "target"]); cols = [("first plan", "first plan"), ("first plan", "real time"), ("reference", "first plan"), ("reference", "real time")]; p = lambda c, f, t="portfolio": [f(T.loc[(*k, t)][c]) for k in cols]; per = lambda c: [("%d (%s)" % (T.loc[(*k, "portfolio")][c], T.loc[(*k, "portfolio")][c + "_date"])) for k in cols]; avg = lambda c: [("%d (%s)" % (T.loc[(*k, "portfolio")][c + "_for_good"], T.loc[(*k, "portfolio")][c + "_for_good_date"])) for k in cols]
    B = [("Markets", *p("markets", big)), ("Market-months in the ledger", *p("market_months", big)), ("Average alignment (Newey--West)", *["$%.3f$ (%.3f)" % (T.loc[(*k, "portfolio")].theta, T.loc[(*k, "portfolio")].hac) for k in cols]), ("Units of information", *p("clock", lambda x: "%.1f" % x)), ("Gate opens", *["never" if x <= 0 else str(x) for x in [T.loc[(*k, "portfolio")].opened for k in cols]]), None,
         ("Every month: full exposure rejected", *per("full_persistent")), ("Every month: half exposure rejected", *per("half_persistent")), ("Bounds $[L_n,U_n]$ in December 2025", *[iv2(T.loc[(*k, "portfolio")].avg_lower, T.loc[(*k, "portfolio")].avg_upper) for k in cols]), ("On average: full exposure rejected", *avg("full_average")), ("On average: half exposure rejected", *avg("half_average")), None,
         ("Change in mean squared error, half", *p("change_half", s3)), ("Change in mean squared error, full", *p("change_full", s3))]
    table("tab_realtime", "First set: entry rule of the first plan and entry in real time", "tab:realtime", "footnotesize", FIRST(.31) + "RRRR@{}", " & \\multicolumn{2}{c}{Settings of the first plan} & \\multicolumn{2}{c}{Reference design}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n & entry looks ahead & entry in real time & entry looks ahead & entry in real time\\\\", rows(B),
          "Pooled portfolio. Entries such as 34 (2008-09) give the number of ledger months until the claim is rejected, for the average claims for good, and the calendar month. Settings of the first plan: $c=1$, fixed bets, variance of the portfolio over 12 or 120 months. The average bounds were not part of the first plan.", TIGHT)


NAME = {"portfolio": "Pooled portfolio", "standardised": "Average market, standardised", "raw": "Average market", "common": "\\quad common part", "cross": "\\quad relative part", "efficient": "Pooled portfolio, efficient weights"}
def target_rows(T, kinds): return [(NAME[k], s2(T.loc[k].theta), "(%.2f)" % T.loc[k].hac, num(T.loc[k].clock), num(T.loc[k].clock_average), iv2(T.loc[k].avg_lower, T.loc[k].avg_upper), mon(T.loc[k].full_persistent), mon(T.loc[k].full_average_for_good), mon(T.loc[k].half_persistent), mon(T.loc[k].half_average_for_good)) for k in kinds]
TH = " & & & \\multicolumn{2}{c}{Information} & Average & \\multicolumn{2}{c}{Full rejected} & \\multicolumn{2}{c}{Half rejected}\\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}\nTarget & $\\hat\\theta$ & (N--W) & clock & eff. & alignment $[L_n,U_n]$ & each & avg. & each & avg.\\\\"
def targets():
    T = streams(); T = T[(T.design == "reference") & (T.candidate == LASSO)]; g = lambda p: T[T.panel == p].set_index("target"); kinds = ("portfolio", "standardised", "raw", "common", "cross"); sec = lambda p, t: ["\\multicolumn{10}{@{}l}{\\emph{%s}}" % t]
    a, b = g("first set"), g("second set"); B = [sec(0, "First set, nineteen developed markets, December 2005 to December 2025 (241 months)")] + target_rows(a, kinds) + [None, sec(0, "Second set, nineteen emerging markets, January 2008 to December 2025 (216 months)")] + target_rows(b, kinds)
    table("tab_targets", "Corrections by dropped predictors: results by target", "tab:targets", "footnotesize", FIRST(.21) + "RRRRcRRRR@{}", TH, rows(B),
          "Reference design. A single test at the 5\\% level for each bound (threshold 20); \\cref{alg:monitor} allocates 2.5\\% to its first opening test and halves the allocation at each restart (\\cref{tab:levels}). The gate never opens for any target. Full and half rejected: number of months until the claim that this exposure helped in \\emph{each} active month, or on \\emph{average}, is rejected; for average claims the month from which it stays rejected. A dash means not rejected by December 2025. Clock: $\\sum b_t^2/\\varsigma_t^2$, which drives claims about each month. Effective (eff.): $(\\sum b_t)^2/\\sum\\varsigma_t^2$, which drives claims about the average. Units of different targets do not add up. N--W: Newey--West error.", "\\setlength{\\tabcolsep}{3pt}\n")


def candidates():
    T = streams(); T = T[(T.design == "reference")]; L = pd.read_csv("out/panels_losses.csv"); order = [LASSO, "dropped, on elastic net", "dropped, on mean", None, "Lasso, on mean", "ridge, on mean", "elastic net, on mean", "combination, on mean"]; nm = {LASSO: "Dropped predictors, on Lasso", "dropped, on elastic net": "Dropped predictors, on elastic net", "dropped, on mean": "Dropped predictors, on mean", "Lasso, on mean": "Lasso, on mean", "ridge, on mean": "Ridge, on mean", "elastic net, on mean": "Elastic net, on mean", "combination, on mean": "Combination, on mean"}; B = []
    for p, t in (("first set", "First set"), ("second set", "Second set")):
        if B: B.append(None)
        B.append(["\\multicolumn{8}{@{}l}{\\emph{%s}}" % t])
        for c in order:
            if c is None: continue
            r = T[(T.panel == p) & (T.candidate == c) & (T.target == "portfolio")].iloc[0]; l = L[(L.panel == p) & (L.candidate == c)].set_index("rule"); assert r.opened < 0; B.append((nm[c], s2(r.theta), num(r.clock), iv2(r.avg_lower, r.avg_upper), mon(r.full_average_for_good), mon(r.half_average_for_good), "%s %s" % (s2(l.change["half"]).replace("$", "$+", 1) if l.change["half"] >= .005 else s2(l.change["half"]), iv2(l.lo["half"], l.hi["half"])), "%s %s" % (s2(l.change["full"]).replace("$", "$+", 1) if l.change["full"] >= .005 else s2(l.change["full"]), iv2(l.lo["full"], l.hi["full"]))))
    W = pd.read_csv("out/decomposition.csv"); C = []; plus = lambda x: s2(x).replace("$", "$+", 1) if x >= .005 else s2(x)
    for p, t in (("first set", "First set, mean squared error of the mean 39.54"), ("second set", "Second set, mean squared error of the mean 40.38")):
        if C: C.append(None)
        w = W[W.panel == p].set_index("forecast"); assert "%.2f" % w.mse_baseline["Lasso"] in t; C.append(["\\multicolumn{8}{@{}l}{\\emph{%s}}" % t])
        for k, n in (("Lasso", "Lasso"), ("ridge", "Ridge"), ("elastic net", "Elastic net"), ("combination", "Combination")): r = w.loc[k]; C.append((n, "%.2f" % r.own, "%s %s" % (plus(r.twice_cov), iv2(r.cov_lo, r.cov_hi)), "%s %s" % (plus(r.extra), iv2(r.extra_lo, r.extra_hi)), "%.2f" % r.sd, pc2(r.break_even_r2), pc0(r.active), pc1(r.right_sign)))
    two("tab_candidates", "Other baselines and other corrections", "tab:candidates", "footnotesize", [
        ("Panel A. Sequential tests and changes in average squared error", "\\setlength{\\tabcolsep}{3pt}\n", FIRST(.23) + "RRcRRcc@{}", " & \\multicolumn{5}{c}{Pooled portfolio} & \\multicolumn{2}{c}{Change in average squared error}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-8}\nCorrection, on baseline & $\\hat\\theta$ & units & $[L_n,U_n]$ & full rej. & half rej. & half exposure & full exposure\\\\", rows(B)),
        ("Panel B. Where the change from replacing the mean by a forecast comes from", "\\setlength{\\tabcolsep}{3pt}\n", FIRST(.23) + "RccRRRR@{}", " & Variability $\\overline{d^2}$ & Twice the covariance $2\\overline{de}$ & Change $\\overline{d^2}-2\\overline{de}$ & S.d. of $d$ & Break-even $\\Rt$ & Active & Right sign\\\\", rows(C))],
          "Panel A, reference design. The gate stays closed in every row. Full and half rejected: month from which the claim that the exposure lowered risk on average stays rejected. Changes in squared percentage points relative to the baseline, higher is worse, with 95\\% intervals from circular blocks of 12 months, conditional on the realised forecasts. Panel B: $d$ is the difference between the forecast and the historical mean and $e$ the error of the mean; averages over the markets of a month and then over months. Break-even $\\Rt$: by \\cref{prop:cap} the forecast cannot beat the mean at full weight unless a larger share of the squared error is predictable. Active: share of market-months in which the forecast differs from the mean. Right sign: share of these in which $d$ and $e$ have the same sign.")


def plan():
    T = pd.read_csv("out/design.csv").set_index(["case", "record"]); C = ["US index, anomaly portfolios", "US index, own history since 1946", "First set, portfolio", "Second set, portfolio", "US industries, portfolio"]; f1 = lambda x: "%.2f" % x; y = lambda x: num(x); B = []
    for rec, t in (("first 36 months", "First 36 months of the ledger: known when monitoring starts in earnest"), ("whole ledger", "Whole ledger: retrospective illustration")):
        if B: B.append(None)
        B.append(["\\multicolumn{8}{@{}l}{\\emph{%s}}" % t])
        for c in C: r = T.loc[(c, rec)]; B.append((c, pc0(r.availability), pc1(r.ratio), f1(r.timing), f1(r.cap), y(r.rate_year) if r.rate_year >= 1 else f1(r.rate_year), "%s\\,/\\,%s" % (y(r.some_strict), y(r.some_fixed)), "%s\\,/\\,%s" % (y(r.full_strict), y(r.full_fixed))))
    table("tab_plan", "What can be known before any comparison with outcomes", "tab:plan", "footnotesize", FIRST(.27) + "RRRRRRR@{}", " & & & & Weight & Units & \\multicolumn{2}{c}{Years needed, strict\\,/\\,planning}\\\\\n\\cmidrule(l){7-8}\nPanel & Active months & $\\Cr$ & $h$ & cap & a year & some exposure & full exposure\\\\", rows(B),
          "Credible $\\Rt=1\\%$. $\\Cr$, the timing factor $h$ and the rate use the variance estimate in place of the unknown variance. For portfolios, risk is in units of the portfolio's own variance, so that $h=1$. Some exposure: years until a benefit of some positive exposure can be shown if the true $\\Rt$ is 1\\%. Full exposure: years until a benefit of full exposure can be shown if the correction is perfect. $\\alpha=5\\%$, power 80\\%.", TIGHT)


# ---------------------------------------------------------------- supplement
market_names = dict(AUS="Australia", AUT="Austria", BEL="Belgium", CHE="Switzerland", DEU="Germany", DNK="Denmark", ESP="Spain", FIN="Finland", FRA="France", HKG="Hong Kong", IRL="Ireland", ISR="Israel", ITA="Italy", NLD="Netherlands", NOR="Norway", NZL="New Zealand", PRT="Portugal", SGP="Singapore", SWE="Sweden", BRA="Brazil", CHL="Chile", CHN="China", COL="Colombia", IDN="Indonesia", IND="India", KOR="South Korea", MEX="Mexico", MYS="Malaysia", PER="Peru", PHL="Philippines", POL="Poland", QAT="Qatar", RUS="Russia", SAU="Saudi Arabia", THA="Thailand", TUR="Turkey", TWN="Taiwan", ZAF="South Africa")


def market_tables():
    M = pd.read_csv("out/panels_markets.csv"); N = market_names
    for p, t, l in (("first set", "First set", "first"), ("second set", "Second set", "second")):
        m = M[M.panel == p].assign(nm=lambda d: d.market.map(N)).sort_values("nm"); B = [(r.nm, r.ledger_first + " -- " + r.ledger_last[:4] if r.ledger_last.endswith("-12") else r.ledger_first + " -- " + r.ledger_last, "%d" % r.ledger_months, "%d--%d" % (r.eligible_min, r.eligible_max), pc0(r.list_share), "%.1f" % r["info"], "--" if not np.isfinite(r.theta) or r["info"] < .05 else "%s (%.2f)" % (s2(r.theta), r.se), "%.1f" % r.mse_mean, "%.1f" % r.mse_base, s2(r.half), s2(r.full)) for _, r in m.iterrows()]
        table("tab_markets_" + l, t + ": market by market", "tab:markets-" + l, "footnotesize", "@{}llrcrrcRRRR@{}", " & & & & & & & \\multicolumn{2}{c}{Mean sq. error} & \\multicolumn{2}{c}{Change}\\\\\n\\cmidrule(lr){8-9}\\cmidrule(l){10-11}\nMarket & Ledger & Months & Predictors & Active & Units & $\\hat\\theta$ (s.e.) & mean & Lasso & half & full\\\\", rows(B),
              "Entry in real time. Predictors: smallest and largest number of eligible portfolios in ledger months. Active: share of ledger months with a list that is not empty. Standard error implied by the information. A dash marks markets whose list was empty, or nearly so, in every ledger month. Changes in squared error relative to the Lasso.", "\\setlength{\\tabcolsep}{4.5pt}\n")


def sensitivity():
    S = pd.read_csv("out/second_streams.csv"); S = S[S.candidate == LASSO]; T = streams(); T = T[T.candidate == LASSO]; B = []; f = lambda r, n: (n, s2(r.theta), num(r.clock), iv2(r.avg_lower, r.avg_upper), mon(r.full_persistent), mon(r.full_average_for_good), mon(r.half_persistent), mon(r.half_average_for_good))
    def add(D, title, designs, target):
        if B: B.append(None)
        B.append(["\\multicolumn{8}{@{}l}{\\emph{%s}}" % title])
        for d, n in designs: r = D[(D.design == d) & (D.target == target)].iloc[0]; assert r.opened < 0; B.append(f(r, n))
    d2 = [("reference", "Reference design"), ("c = 1", "$c=1$"), ("c = 2", "$c=2$"), ("variance and bets of the first plan", "Settings of the first plan"), ("at least 50 predictors", "At least 50 predictors"), ("one more month of lag", "One more month of lag")]; d1 = [("reference", "Reference design"), ("c = 1", "$c=1$"), ("c = 2", "$c=2$"), ("c = 3", "$c=3$"), ("first plan", "Settings of the first plan")]
    CE = pd.read_csv("out/centre.csv")
    def centre(p, k): r = CE[(CE.panel == p) & (CE.target == k) & (CE.centre == .25)].iloc[0]; B.append(("Bounds centred at $\\frac14$ (added later)", "", "", iv2(r.avg_lower, r.avg_upper), "", mon(r.full_average), "", mon(r.half_average)))
    add(S, "Second set, pooled portfolio (checks listed in the second plan)", d2, "portfolio"); centre("second set", "portfolio"); add(S, "Second set, average market", d2, "raw"); centre("second set", "raw"); F = T[T.panel == "first set"]; add(F, "First set, pooled portfolio", d1, "portfolio"); centre("first set", "portfolio"); add(F, "First set, average market", d1, "raw"); centre("first set", "raw")
    table("tab_sensitivity", "Sensitivity of the main results", "tab:sensitivity", "footnotesize", FIRST(.3) + "RRcRRRR@{}", " & & & & \\multicolumn{2}{c}{Full exposure rejected} & \\multicolumn{2}{c}{Half exposure rejected}\\\\\n\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\nCheck & $\\hat\\theta$ & units & $[L_n,U_n]$ & every month & on average & every month & on average\\\\", rows(B), "Months until the claim is rejected, for average claims for good. The gate stays closed in every row.", TIGHT)


CASES6 = (("useless", "Useless, $\\theta=0$"), ("half right", "Half right, $\\theta=\\frac12$"), ("perfect", "Perfect, $\\theta=1$"), ("perfect in half of the markets", "Perfect in half of the markets"), ("perfect until 2012, then useless", "Perfect until 2012, then useless"), ("useless until 2012, then perfect", "Useless until 2012, then perfect"))
def centre():
    G, M = pd.read_csv("out/centre_grid.csv"), pd.read_csv("out/centre_moments.csv"); G["centre"], M["centre"] = G.centre.astype(str), M.centre.astype(str); G = G.set_index(["case", "centre", "c"]); M = M.set_index(["case", "centre"]); B = []; E = (1., 1.5, 2., 3.); p = lambda k, n: "%.1f" % (100. * k / n) if k else "0"
    for k, t in CASES6:
        if B: B.append(None)
        B.append(["\\multicolumn{15}{@{}l}{\\emph{%s, %d runs}}" % (t, G.loc[(k, "0.0", 1.)].runs)])
        for z, n in (("0.0", "$0$"), ("0.25", "$\\frac14$"), ("0.5", "$\\frac12$"), ("1.0", "$1$"), ("running", "Running")): m = M.loc[(k, z)]; g = [G.loc[(k, z, c)] for c in E]; B.append(("\\quad " + n, "%.2f" % (m.noise + m.above), *[p(x.miss_upper, x.runs) for x in g], "%.2f" % (m.noise + m.below), *[p(x.miss_lower, x.runs) for x in g], *[p(x.rejected_half, x.runs) for x in g]))
    table("tab_centre", "Average bounds under other centres and envelope constants", "tab:centre", "footnotesize", FIRST(.11) + "RRRRRRRRRRRRRR@{}", " & \\multicolumn{5}{c}{$U_n$ ever wrong, percent} & \\multicolumn{5}{c}{$L_n$ ever wrong, percent} & \\multicolumn{4}{c}{Half exposure rejected, percent}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(l){12-15}\nCentre & sum (b) & $c=1$ & $1.5$ & $2$ & $3$ & sum (a) & $c=1$ & $1.5$ & $2$ & $3$ & $c=1$ & $1.5$ & $2$ & $3$\\\\", rows(B),
          "The runs of Table~\\ref*{M-tab:exact} of the paper, portfolio target. Sum (a) and sum (b): noise plus signal in the two parts of Assumption~\\ref*{M-as:avg}, in units of the variance estimate, averaged over the runs. A bound is covered by Theorem~\\ref*{M-thm:average} if its sum stays below $c$ in every month. Half exposure rejected: $U_n\\le\\frac14$ in December 2025, which is the right verdict for useless corrections.", "\\setlength{\\tabcolsep}{2.6pt}\n")


def breakdown():
    T = pd.read_csv("out/breakdown.csv"); T["centre"] = T.centre.astype(str); B = []; f = lambda x: "%.1f" % x if x >= .05 else "--"
    for p, t in (("first set", "First set"), ("second set", "Second set")):
        for k, n in (("portfolio", "pooled portfolio"), ("raw", "average market"), ("cross", "relative part")): d = T[(T.panel == p) & (T.target == k)].set_index("centre"); a, r = d.loc["0"], d.loc["running"]; B.append(("%s, %s" % (t, n), "%.2f" % a.second_moment, iv2(a.lower, a.upper), f(a.full_breakdown), f(a.half_breakdown), "%.2f" % r.second_moment, iv2(r.lower, r.upper), f(r.full_breakdown), f(r.half_breakdown)))
        if p == "first set": B.append(None)
    table("tab_breakdown", "Largest envelope constant at which a claim about the average is still rejected", "tab:breakdown", "footnotesize", FIRST(.25) + "RcRRRcRR@{}", " & \\multicolumn{4}{c}{Centre zero, reference design} & \\multicolumn{4}{c}{Running centre}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nPanel and target & Second moment & $[L_n,U_n]$ & full & half & Second moment & $[L_n,U_n]$ & full & half\\\\", rows(B), "Second moment: sum of the squared centred statistics divided by the sum of their variance estimates, both over the whole record. The bounds use $c=1.5$. Full and half: largest $c$ at which the claim that this exposure lowered risk on average is rejected in December 2025. Values below 1.5 mean that the claim is not rejected in the reference design; a dash means that no positive $c$ would reject it.", TIGHT)


def decomposition():
    W = pd.read_csv("out/decomposition.csv"); B = []; plus = lambda x: s2(x).replace("$", "$+", 1) if x >= .005 else s2(x)
    for p, t in (("first set", "First set"), ("second set", "Second set"), ("development", "Development markets"), ("US market", "US market index"), ("industries", "US industries, relative returns")):
        if B: B.append(None)
        w = W[W.panel == p]; r0 = w.iloc[0]; B.append(["\\multicolumn{8}{@{}l}{\\emph{%s: the mean has the lower error in %d of %d series, %.1f predictors selected on average}}" % (t, r0.mean_better_than_lasso, r0.markets, r0.selected)])
        for _, r in w.iterrows(): B.append(("\\quad " + {"dropped predictors": "Dropped predictors, on Lasso"}.get(r.forecast, r.forecast[0].upper() + r.forecast[1:] + ", on mean"), "%.2f" % r.mse_baseline, "%.2f" % r.own, "%s %s" % (plus(r.twice_cov), iv2(r.cov_lo, r.cov_hi)), "%s %s" % (plus(r.extra), iv2(r.extra_lo, r.extra_hi)), pc2(r.break_even_r2), pc0(r.active), pc1(r.right_sign)))
    table("tab_decomposition", "Extra squared error of a forecast over its baseline: variability and covariance", "tab:decomposition", "footnotesize", FIRST(.25) + "RRccRRR@{}", "Forecast, on baseline & Error of baseline & Variability $\\overline{d^2}$ & Twice the covariance $2\\overline{de}$ & Change & Break-even $\\Rt$ & Active & Right sign\\\\", rows(B), "Panel B of Table~\\ref*{M-tab:candidates} of the paper for all panels, with the dropped predictors added to the Lasso.", "\\setlength{\\tabcolsep}{3pt}\n")


def panels():
    T = streams(); T = T[(T.design == "reference") & (T.candidate == LASSO)]; B = []
    for p, t in (("development", "Development markets, July 1993 to December 2025 (390 months)"), ("industries", "Twelve US industries, January 1969 to October 2026 (694 months)"), ("US market", "US market index, July 1946 to October 2026 (964 months)"), ("all markets", "All 42 markets, July 1993 to December 2025 (390 months), descriptive")):
        g = T[T.panel == p].set_index("target"); kinds = ("portfolio", "raw", "common", "cross", "efficient") if p != "US market" else ("portfolio", "raw")
        if B: B.append(None)
        B += [["\\multicolumn{10}{@{}l}{\\emph{%s}}" % t]] + target_rows(g, kinds)
    B += [None, ["\\multicolumn{10}{@{}l}{\\emph{Efficient weights in the two sets}}"]] + [(n, *target_rows(T[T.panel == p].set_index("target"), ("efficient",))[0][1:]) for p, n in (("first set", "First set"), ("second set", "Second set"))]
    table("tab_panels", "Other panels by target, and pooling with efficient weights", "tab:panels", "footnotesize", FIRST(.21) + "RRRRcRRRR@{}", TH, rows(B), "The layout is that of Table~\\ref*{M-tab:targets} of the paper. For one series the portfolio target measures risk in units of its variance estimate.", "\\setlength{\\tabcolsep}{3pt}\n")


def blocks():
    T = pd.read_csv("out/panels_blocks.csv"); B = []
    for p, t in (("first set", "First set"), ("second set", "Second set")):
        for c, n in ((LASSO, "dropped predictors on Lasso"), ("Lasso, on mean", "Lasso on mean")):
            for r in ("half", "full"): d = T[(T.panel == p) & (T.candidate == c) & (T.rule == r)].set_index("block"); B.append(("%s, %s, %s" % (t, n, r), s2(d.change.iloc[0]), *[iv2(d.lo[b], d.hi[b]) for b in (3, 6, 12, 24, 36)]))
        if p == "first set": B.append(None)
    table("tab_blocks", "Block length and intervals for changes in average squared error", "tab:blocks", "footnotesize", FIRST(.3) + "Rccccc@{}", "Panel, correction, exposure & Change & 3 months & 6 months & 12 months & 24 months & 36 months\\\\", rows(B), "Circular block bootstrap of the monthly loss differences, 10,000 draws, conditional on the realised path of forecasts.", "\\setlength{\\tabcolsep}{2.5pt}\n")


def variance():
    T = pd.read_csv("out/panels_variance.csv"); nm = {"first set": "First set", "second set": "Second set", "development": "Development", "US market": "US market index", "industries": "US industries", "all markets": "All 42 markets"}; B = []
    for var, t in (("past", "Settings of the first plan: larger of the 12- and 120-month variance of today's portfolio"), ("cautious", "Reference design: the largest of three estimates")):
        if B: B.append(None)
        B.append(["\\multicolumn{10}{@{}l}{\\emph{%s}}" % t])
        for p in nm: r = T[(T.panel == p) & (T.variance == var) & (T.target == "portfolio")].iloc[0]; B.append((nm[p], "%.2f" % r.ratio, *["%.2f" % r["q%d" % k] for k in (1, 2, 3, 4)], "%.2f (%.2f)" % (r.weighted, r.weighted_se), "%.2f" % r["skew"], "%.1f" % r["kurt"], "%.2f" % r.rejected))
    table("tab_variance", "Adequacy of the variance estimate by information", "tab:variance", "footnotesize", FIRST(.19) + "RRRRRcRRR@{}", " & & \\multicolumn{4}{c}{By information in the month, quarters} & Weighted & & & Largest $c$\\\\\n\\cmidrule(lr){3-6}\nPooled portfolio & Mean & lowest & second & third & highest & mean (s.e.) & Skew\\-ness & Kurto\\-sis & rejected\\\\", rows(B), "Squared errors of the pooled portfolio divided by their variance estimates. Weighted: by information, the average that matters for the bounds. Largest $c$ rejected: by the monitor of Section~\\ref*{M-sec:variance} of the paper at 5\\%.", TIGHT)


def skewness(g, nu=5):
    """Exact skewness of the skewed Student law of Fernandez and Steel (1998), scale parameter g, nu degrees of freedom."""
    from math import gamma, pi, sqrt
    M = lambda r: gamma((r + 1) / 2) * gamma((nu - r) / 2) * nu ** (r / 2) / (sqrt(pi) * gamma(nu / 2)); E = lambda r: M(r) * (g ** (r + 1) + (-1) ** r / g ** (r + 1)) / (g + 1 / g)
    m, v = E(1), E(2) - E(1) ** 2; return (E(3) - 3 * m * v - m ** 3) / v ** 1.5


def grid():
    T = pd.read_csv("out/stress_grid.csv"); u = sorted(T.understate.unique()); B = []
    for col, t in (("gate", "Gate, reference design"), ("gate_first", "Gate, settings of the first plan"), ("avg", "Average bound $L_n$, $c=1.5$")):
        if B: B.append(None)
        B.append(["\\multicolumn{%d}{@{}l}{\\emph{%s}}" % (len(u) + 1, t)])
        for g in sorted(T.gamma.unique(), reverse=True): d = T[T.gamma == g].set_index("understate"); B.append(("Skewness %s" % (s2(skewness(g)) if g < 1 else "$0$"), *[pc1(d[col][k]) for k in u]))
    table("tab_grid", "False statements when symmetry and the variance envelope fail together", "tab:grid", "small", "@{}l" + "R" * len(u) + "@{}", "True variance relative to the estimate used & " + " & ".join("%g" % k for k in u) + "\\\\", rows(B), "Design of Table~\\ref*{M-tab:stress} of the paper, 20,000 histories per cell, nominal level 5\\%. The variance estimate is divided by the number in the column heading.")


def crisis():
    T = pd.read_csv("out/crisis.csv"); B = [("%s, corrections %s" % (r.case, r.corrections), "%.0f" % r["info"], "%.2f" % r.ratio_ref, pc1(r.gate_ref), pc1(r.sym_ref), pc1(r.var_ref), pc1(r.avg_ref), "%.2f" % r.ratio_first, pc1(r.gate_first), pc1(r.avg_first)) for _, r in T.iterrows()]
    table("tab_crisis", "Crises that raise volatility and correlation in all markets at once", "tab:crisis", "footnotesize", FIRST(.32) + "RRRRRRRRR@{}", " & & \\multicolumn{5}{c}{Reference design} & \\multicolumn{3}{c}{First plan}\\\\\n\\cmidrule(lr){3-7}\\cmidrule(l){8-10}\nScenario & Units & Ratio & Gate & Symm. & Var. & Avg. & Ratio & Gate & Avg.\\\\", rows(B), "3,000 histories of a panel of 18 markets and 300 months with useless corrections. Months are calm (volatility 4, correlation 0.55) or in crisis (volatility 9, correlation 0.9). Ratio: information-weighted mean of squared standardised errors of the portfolio. Gate, symmetric (symm.) and variance (var.) ledger: share of histories in which it ever approves the correction. Avg.: either average bound is ever wrong, nominal level 10\\%.", TIGHT)


def record_power():
    T = pd.read_csv("out/record_power.csv"); T = T[T.errors == "normal"]; B = []; W = {0.: "$0$", .25: "$\\frac14$", .5: "$\\frac12$", 1.: "$1$"}
    for (p, k), t in ((("first set", "portfolio"), "First set, pooled portfolio"), (("second set", "portfolio"), "Second set, pooled portfolio"), (("first set", "raw"), "First set, average market"), (("second set", "raw"), "Second set, average market")):
        d = T[(T.panel == p) & (T.target == k)]
        if B: B.append(None)
        B.append(["\\multicolumn{7}{@{}l}{\\emph{%s: %.0f units on the clock, %.0f effective}}" % (t, d.units.iloc[0], d.effective.iloc[0])])
        for _, r in d.iterrows(): B.append(("\\quad " + W[r.theta], pc0(r.gate_opens), pc0(r.full_approved), pc0(r.full_rejected_every_month), pc0(r.some_helped_on_average), pc0(r.full_rejected_on_average), pc0(r.half_rejected_on_average)))
    table("tab_power", "What the two records could have shown", "tab:power", "footnotesize", FIRST(.12) + "RRRRRR@{}", " & \\multicolumn{3}{c}{Claims about every month} & \\multicolumn{3}{c}{Claims about the average}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nTrue $\\theta$ & gate opens & full exposure approved & full exposure rejected & some exposure helped & full exposure rejected & half exposure rejected\\\\", rows(B),
          "Share of 10,000 simulated histories in which a statement is made by December 2025. Each history has the actual months, corrections and variance estimates of the record, normal errors with exactly that variance and a constant alignment $\\theta$. Reference design, 5\\% for each bound.", TIGHT)


def sources():
    B = [("Open Source Asset Pricing, release of October 2026, \\texttt{PredictorLSretWide}", "212 US long--short portfolio returns to December 2025", "fc01df25d438"), ("Global Factor Data, country files for Japan, the UK and Canada", "153 factor portfolios each; market returns of the UK and Canada", "ec25ff2a2148}, \\texttt{8d6f50bd585d}, \\texttt{01e808ee61d6"), ("Global Factor Data, all countries, all factors, monthly, capped value weights", "Factor portfolios of both sets", "c0c68ebfc612"), ("Global Factor Data, all countries, market", "Market excess returns of both sets", "5e2c34a8e011"),
         ("Kenneth French, US factors, July 1926 to October 2026", "Market, size and value factors, bill rate", "f1a8f8fbe751"), ("Kenneth French, Japanese factors", "Market excess return of Japan", "b1e51fe866d4"), ("Kenneth French, 12 industry portfolios", "Value-weighted monthly returns", "3b8d703f4835")]
    table("tab_sources", "Data files", "tab:sources", "footnotesize", "@{}>{\\raggedright\\arraybackslash}p{0.36\\linewidth}>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{0.2\\linewidth}@{}", "Source and file & Content used & SHA-256, first 12 digits\\\\", rows([(a, b, "\\texttt{%s}" % c) for a, b, c in B]), "Global Factor Data is distributed under CC BY-NC 4.0 and Open Source Asset Pricing under CC BY 4.0.", TIGHT)


def numbers():
    V = pd.read_csv("out/panels_variance.csv"); v = lambda s: V[(V.panel == "first set") & (V.variance == s) & (V.target == "portfolio")].iloc[0]; S = pd.read_csv("out/stress_single.csv"); P = pd.read_csv("out/check_proofs.csv").set_index("check").value; m = {"VarQOne": "%.2f" % v("past").q1, "VarQFour": "%.2f" % v("past").q4, "VarWPast": "%.2f" % v("past").weighted, "VarWCaut": "%.2f" % v("cautious").weighted, "TtestLow": "%.0f\\%%" % (100 * S.t_test.min()), "TtestHigh": "%.0f\\%%" % (100 * S.t_test.max()), "RawCentre": "%.2f" % pd.read_csv("out/centre.csv").query("panel == 'first set' and target == 'raw' and centre == .25").avg_upper.iloc[0], "SwitchShare": pc0(P["Example after Theorem 2: gate opens although each month satisfies one assumption"]), "MonRuns": "1,500", "MonOpen": pc1(P["Proposition 6: a useless correction is ever exposed, restarts included"]), "MonClose": "none" if P["Proposition 6: a perfect correction is ever closed by the reversed ledgers"] == 0 else pc1(P["Proposition 6: a perfect correction is ever closed by the reversed ledgers"])}
    C = pd.read_csv("out/cost.csv").set_index(["question", "theta", "rule", "design"]); r = np.concatenate([(C[k].unstack("design").varying / C[k].unstack("design").fixed - 1).to_numpy() for k in ("median", "q80")]); sg = lambda x: "$%s%.0f\\%%$" % ("-" if x < 0 else "+", abs(100 * x)); F = C[C.index.get_level_values("design") == "fixed"]; W = pd.read_csv("out/cost_monthly.csv"); W = W[W.step < .02].set_index("rule").years_median; X = pd.read_csv("out/exit_law.csv").set_index("alpha_c").loc[.1]; yr = lambda k: "%.2f" % (k * .99 / .01 / 12)
    m.update(CostVaryLow=sg(r.min()), CostVaryHigh=sg(r.max()), CostOpen="%.1f\\%%" % (100 * math.ceil(1000 * F.undecided.max() / 50000) / 1000), StrictYears=yr(STRICT), FixedYears=yr(FIXED), TfiveYears="%.0f" % (STRICT * 99 / 12 / 1.25), WaitFirst="%.0f" % W["gate, first plan"], WaitRef="%.0f" % W["gate, reference"], ExitMedian="%.1f" % X.q50, ExitLow="%.1f" % X.q05, ExitHigh="%.1f" % X.q95, ExitBelow=pc0(X.share_below_mean))
    write("numbers", "".join("\\newcommand{\\%s}{%s}\n" % kv for kv in m.items()))


ALL = (breakeven, horizon, baselines, cost, cost_versions, centre, breakdown, decomposition, stress, varying, exact, rule, procedure, realtime, targets, candidates, plan, market_tables, sensitivity, panels, blocks, variance, grid, crisis, record_power, sources, numbers)
if __name__ == "__main__":
    import sys
    for f in ALL:
        try: f()
        except (FileNotFoundError, AttributeError, KeyError) as x: print("skipped", f.__name__, repr(x)[:200])
    print("tables written")
