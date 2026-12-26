"""Every Monte Carlo experiment of the paper.  Seeds are fixed, so the output files are reproduced exactly.

    python code/simulations.py            all experiments (about 15 minutes on four cores)
    python code/simulations.py B C        selected experiments

A   false approvals under four noise laws, for the gate and for
    a conventional test that is consulted every month              out/simA_size.csv
A2  one-signed corrections under left-skewed noise                 out/simA2_onesided.csv
B   information used until the gate opens                          out/simB_information.csv, out/simB_curves.csv
C   losses of every rule at five constant alignments               out/simC_rules.csv
C2  the same with a change of alignment at mid-sample              out/simC2_switch.csv
D   the whole procedure with known predictability                  out/simD_procedure.csv, out/simD2_factor.csv
E   actual US returns to October 2026, pure-noise predictors      out/simE_real_noise.csv
"""
import math, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat
from core import *

# market: scored months, list months, mean run of list months, mean squared correction and mean squared error on list months
MARKETS = {"US": (312, 45, 7.5, 2.34416, 28.543), "Japan": (168, 76, 7.6, 1.553558, 13.859), "UK": (168, 97, 12.1, 1.505592, 24.736), "Canada": (168, 46, 4.6, 2.03207, 16.769)}
GARCH = dict(ga=.08, gb=.90)


def exp_A(R=20000):
    rows = []
    for kind, ga, gb, lab in ((0, 0., 0., "Gaussian, constant variance"), (1, .08, .90, "Student t5, GARCH"), (2, .08, .90, "Skewness -1, GARCH"), (3, .08, .90, "Skewed and heavy-tailed, GARCH")):
        for alpha in (.05, .10):
            for th, nm, ix in ((0., "no positive weight (tau=0)", (0, 1, 2)), (.5, "full exposure (tau=1/2)", (3, 4, 5))):
                r = mc_reduced(R, seed=101 + kind + int(1000 * th), T=1200, p=.5, run=9, q2=2.0, sig2=21.7, ga=ga, gb=gb, kind=kind, th1=th, alpha=alpha, naive=stats.norm.ppf(1 - alpha)); o = r["open"] >= 0
                rows.append(dict(noise=lab, null=nm, alpha=alpha, info=r["tot"][:, 0].mean(), gate=o[:, ix[0]].mean(), sym=o[:, ix[1]].mean(), var=o[:, ix[2]].mean(), repeated_test=(r["naive"][:, int(2 * th)] >= 0).mean()))
    pd.DataFrame(rows).to_csv("out/simA_size.csv", index=False)


def exp_A2(R=20000, T=600, pre=120, burn=200):
    def sim(kind, ga, gb, sign, seed):
        rng = np.random.default_rng(seed); N = burn + pre + T; g = -(rng.gamma(4., 1., (N, R)).astype(np.float32) - 4) / 2
        if kind == 3: g = g / np.sqrt(rng.chisquare(6, (N, R)).astype(np.float32) / 6) * math.sqrt(4 / 6)
        h = np.full(R, 21.7); xi = np.empty((N, R), np.float32)
        for t in range(N): xi[t] = np.sqrt(h) * g[t]; h = 21.7 * (1 - ga - gb) + ga * xi[t].astype(float) ** 2 + gb * h
        z = rng.standard_normal(R); q = np.empty((T, R))
        for t in range(T): z = .7 * z + math.sqrt(.51) * rng.standard_normal(R); q[t] = sign * math.sqrt(2.0) * math.exp(-.25) * np.exp(.5 * z)
        x = xi[burn:].astype(float); c1 = np.cumsum(np.vstack([np.zeros(R), x]), 0); c2 = np.cumsum(np.vstack([np.zeros(R), x ** 2]), 0)
        v = lambda m: ((c2[pre:pre + T] - c2[pre - m:pre + T - m]) / m - ((c1[pre:pre + T] - c1[pre - m:pre + T - m]) / m) ** 2)
        s2, v2, op, info = v(120), v(12), np.zeros(3), 0.
        for r in range(R): op += (run_rules(x[pre:, r], q[:, r], s2[:, r], v2[:, r], 0)[3][:3] >= 0); info += (q[:, r] ** 2 / np.maximum(s2[:, r], v2[:, r])).sum()
        return op / R, info / R
    rows = []
    for lab, kind, ga, gb in (("skewness -1", 2, 0., 0.), ("skewness -1, GARCH", 2, .08, .90), ("skewed and heavy-tailed, GARCH", 3, .08, .90)):
        for sign in (1, -1): o, i = sim(kind, ga, gb, sign, 11 + kind + (sign > 0)); rows.append(dict(noise=lab, sign=sign, info=i, gate=o[0], sym=o[1], var=o[2]))
    pd.DataFrame(rows).to_csv("out/simA2_onesided.csv", index=False)


def exp_B(R=10000):
    za, zb = stats.norm.ppf(.95), stats.norm.ppf(.8); kl = lambda a, b: a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)); h = math.log(20) + math.log(4)
    rows, curves = [], {}
    for noise in ("gauss", "t5garch"):
        kw = dict(ga=0., gb=0., kind=0) if noise == "gauss" else dict(kind=1, **GARCH)
        for th, tau, T in ((1., .5, 1600), (1., 0., 600), (.5, 0., 1600), (.25, 0., 6000)):
            g = th - tau; L.set_stop(1 if tau == 0 else 2)
            try: r = mc_reduced(R, seed=501, T=T, p=.9, run=90, q2=2.17, sig2=21.7, th1=th, **kw)
            finally: L.set_stop(0)
            for j, nm in enumerate(("gate", "sym", "var")):
                k = (0 if tau == 0 else 3) + j; op = r["open"][:, k] >= 0; ti = np.where(op, r["tinfo"][:, k], r["tot"][:, 1]); oi = np.where(op, r["oinfo"][:, k], r["tot"][:, 0])
                rows.append(dict(noise=noise, theta=th, tau=tau, g=g, ledger=nm, one_look=(za + zb) ** 2 / g ** 2, seq_lower=2 * kl(.8, .05) / g ** 2, bound_sym=2 * (h + math.log(2)) / (g ** 2 * (1 - .1 * g ** 2)),
                                 bound_var=2 * (h + 2.5) / (g ** 2 * (.8 - .02 * g ** 2)), total=r["tot"][:, 1].mean(), opened=op.mean(), mean_true=ti.mean(), median=np.median(ti), q80=np.quantile(ti, .8), mean_est=oi.mean()))
                if nm == "gate" and noise == "gauss" and th == 1.: curves["some" if tau == 0 else "full"] = np.sort(np.where(op, r["tinfo"][:, k], np.inf))
    pd.DataFrame(rows).to_csv("out/simB_information.csv", index=False)
    x = np.linspace(.1, 60, 600); pd.DataFrame(dict(information=x, **{k: np.searchsorted(v, x, side="right") / len(v) for k, v in curves.items()})).to_csv("out/simB_curves.csv", index=False)


def exp_C(R=20000):
    C = []
    for m, (T, nl, run, q2, s2) in MARKETS.items():
        for th in (0., .25, .5, .75, 1.):
            r = mc_reduced(R, seed=900 + len(m) * 7 + int(100 * th), T=T, warm=78, p=nl / T, run=run, q2=q2, sig2=s2, kind=1, th1=th, **GARCH)
            for j, nm in enumerate(RULES): C.append(dict(market=m, theta=th, rule=nm, risk=r["risk"][:, j].mean(), risk_se=r["risk"][:, j].std() / math.sqrt(R), real=r["real"][:, j].mean()))
            C.append(dict(market=m, theta=th, rule="opened", risk=(r["open"][:, 0] >= 0).mean(), risk_se=0, real=np.nan))
    pd.DataFrame(C).to_csv("out/simC_rules.csv", index=False)


def exp_C2(R=20000):
    rows = []
    for m, (T, nl, run, q2, s2) in MARKETS.items():
        for lab, a, b in (("1 then 0", 1., 0.), ("0 then 1", 0., 1.), ("1 then -1/2", 1., -.5)):
            r = mc_reduced(R, seed=7000 + len(m) * 11 + int(10 * a), T=T, warm=78, p=nl / T, run=run, q2=q2, sig2=s2, kind=1, th1=a, th2=b, sw=T // 2, **GARCH)
            for j, nm in enumerate(RULES): rows.append(dict(market=m, path=lab, rule=nm, risk=r["risk"][:, j].mean(), risk_se=r["risk"][:, j].std() / math.sqrt(R), wt=T))
    pd.DataFrame(rows).to_csv("out/simC2_switch.csv", index=False)


def _procedure(lab, r, R):
    S = r["stat"]; s = S.sum(0); bt = np.random.default_rng(0).integers(0, R, (2000, R))
    d = dict(scenario=lab, list_share=s[0] / s[23], empty=s[1] / s[23], n_on_list=s[11] / s[0], kkt=s[16] / s[0], claimed=s[2] / s[18], cred=s[4] / s[18], cap=math.sqrt(s[4] / s[2]), theta=s[3] / s[2], info=S[:, 15].mean(),
             lasso_vs_mean=(s[8] - s[9]) / s[23], gate_open=(r["open"][:, 0] >= 0).mean(), lam=s[19] / s[23], theta_se=(S[:, 3][bt].sum(1) / S[:, 2][bt].sum(1)).std())
    for j, nm in enumerate(RULES): d["risk_" + nm] = r["risk"][:, j].mean(); d["se_" + nm] = r["risk"][:, j].std() / math.sqrt(R)
    return d


def exp_D(R=400):
    sc = [("No predictability", 1, 0., 1e9), ("One lasting predictor, R2 1%", 1, .01, 1e9), ("One lasting predictor, R2 2%", 1, .02, 1e9), ("One lasting predictor, R2 4%", 1, .04, 1e9), ("Five lasting predictors, R2 4%", 5, .04, 1e9),
          ("One predictor, R2 4%, changes every 5 years", 1, .04, 60.), ("One lasting predictor, R2 8%", 1, .08, 1e9)]
    pd.DataFrame([_procedure(lab, mc_pipeline(R, seed=4000 + 100 * i, T=312, p=150, K=K, R2=R2, D=D, sig2=20.), R) for i, (lab, K, R2, D) in enumerate(sc)]).to_csv("out/simD_procedure.csv", index=False)
    pd.DataFrame([_procedure(lab, mc_pipeline(R, seed=6000 + 100 * i, T=312, p=150, K=0, R2=R2, D=1e9, sig2=20., ls=.45), R) for i, (lab, R2) in enumerate((("Common factor, R2 2%", .02), ("Common factor, R2 4%", .04)))]).to_csv("out/simD2_factor.csv", index=False)


def exp_E(R=300):
    from updates import factors
    y = factors()["Mkt-RF"].to_numpy(); r = mc_pipeline(R, seed=9001, p=150, yreal=y); o = r["open"] >= 0; S = r["stat"]; s = S.sum(0)
    pd.DataFrame([dict(reps=R, returns=len(y), scored=int(S[0, 23]), list_share=s[0] / s[23], info=S[:, 15].mean(), claimed=s[2] / s[18], theta_hat=s[5] / s[2], open_gate=o[:, 0].mean(), open_sym=o[:, 1].mean(), open_var=o[:, 2].mean(),
                       **{"real_" + nm: r["real"][:, j].mean() for j, nm in enumerate(RULES)})]).to_csv("out/simE_real_noise.csv", index=False)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True); todo = sys.argv[1:] or ["A", "A2", "B", "C", "C2", "D", "E"]
    for k in todo: t = time.time(); globals()["exp_" + k](); print(k, "%.0f s" % (time.time() - t), flush=True)
