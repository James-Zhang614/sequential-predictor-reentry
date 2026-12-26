"""Figures of the paper and the supplement, from the files in out/. Plain matplotlib; the font is Latin Modern Sans where it is installed.
    python code/figures.py            writes figures/fig_*.pdf"""
import math, os, shutil, subprocess
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy import stats
for f in ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf"):
    p = "/usr/share/texmf/fonts/opentype/public/lm/" + f
    if os.path.exists(p): fm.fontManager.addfont(p)
NAVY, TEAL, SLATE, GREY, RUST, PLUM = "#15334B", "#006E68", "#49657A", "#6B6B6B", "#AC5134", "#5E4A90"; GRID = dict(color="#E3E8EC", lw=.6); Phi = stats.norm.cdf; za = stats.norm.ppf(.95)


def style():
    plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "axes.unicode_minus": True, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42, "axes.titlelocation": "left"})


def power():
    C = pd.read_csv("out/cost_curves.csv"); C = C[(C.design == "fixed") & (C.question == "full exposure helps") & (C.information <= 140)]; x = np.linspace(.01, 140, 1200); fig, ax = plt.subplots(figsize=(6.6, 3.0)); fig.subplots_adjust(left=.075, right=.995, bottom=.135, top=.98); S = {k: d for k, d in C.groupby("rule")}
    ax.plot(x, Phi(.5 * np.sqrt(x) - za), color=NAVY, lw=2.0)
    for r, c, ls in (("gate, first plan", TEAL, (0, (6, 2))), ("average bound, $c=1$", PLUM, (0, (1.5, 1.2))), ("gate, reference", RUST, "-"), ("average bound, reference", GREY, (0, (5, 1.5, 1, 1.5)))): d = S[r]; ax.plot(d.information, d.decided, color=c, lw=1.7, ls=ls)
    for v, f in ((15.25, "white"), (24.73, NAVY)): ax.plot([v, v], [0, .8], color=GREY, lw=.9, ls=(0, (1, 1.5))); ax.plot(v, .8, "o", ms=5, color=f, mec=NAVY, mew=1.2, zorder=5)
    ax.legend(handles=[plt.Line2D([], [], color=c, lw=l, ls=s, label=t) for c, l, s, t in ((NAVY, 2., "-", "Bound for every rule, total fixed"), (TEAL, 1.7, (0, (6, 2)), "Gate, $c=1$, fixed bets"), (PLUM, 1.7, (0, (1.5, 1.2)), "Average bound, $c=1$"), (RUST, 1.7, "-", "Gate, $c=1.5$, damped bets"), (GREY, 1.7, (0, (5, 1.5, 1, 1.5)), "Average bound, $c=1.5$"))]
              + [plt.Line2D([], [], color="none", marker="o", ms=5, mfc=f, mec=NAVY, mew=1.2, label=t) for f, t in (("white", "Least expected information of any rule, 15.3"), (NAVY, "One look at a date fixed in advance, 24.7"))], loc="lower right", handlelength=2.8, bbox_to_anchor=(1.005, .0), labelspacing=.32)
    ax.set_xlim(0, 140); ax.set_ylim(0, 1.03); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.set_yticklabels(["0", "20%", "40%", "60%", "80%", "100%"]); ax.set_xlabel("Accumulated information (units)"); ax.set_ylabel("Probability of a decision"); ax.grid(axis="y", **GRID); ax.set_axisbelow(True); return fig


def bounds():
    T = pd.read_csv("out/bounds_monthly.csv"); fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.7), sharey="row", gridspec_kw=dict(hspace=.3, wspace=.07)); fig.subplots_adjust(left=.085, right=.995, bottom=.13, top=.96)
    for i, (k, kn, lim) in enumerate((("portfolio", "Pooled portfolio", 1.25), ("raw", "Average market", 2.0))):
        for j, (p, pn, c) in enumerate((("first set", "first set", TEAL), ("second set", "second set", PLUM))):
            ax = axs[i, j]; d = T[(T.panel == p) & (T.target == k)]; t = pd.PeriodIndex(d.month, freq="M").to_timestamp(); lo, up = d.avg_lower.clip(-lim, lim), d.avg_upper.clip(-lim, lim); ax.fill_between(t, lo, up, color=c, alpha=.18, lw=0); ax.plot(t, up, color=c, lw=1.2); ax.plot(t, lo, color=c, lw=1.2); e = d.estimate.where(d.information > 2); ax.plot(t, e.where(e.abs() < lim), color=NAVY, lw=1.6)
            ax.step(t, d.upper, where="post", color=RUST, lw=1.4, ls=(0, (4, 1.5)))
            for y in (.25, .5): ax.axhline(y, color=GREY, lw=.8, ls=(0, (1, 1.5)), zorder=1)
            ax.axhline(0, color=SLATE, lw=.7, zorder=1); ax.set_ylim(-lim, lim); ax.set_xlim(t[0], t[-1]); ax.set_title("%s, %s" % (kn, pn)); ax.grid(axis="y", **GRID); ax.set_axisbelow(True); ax.set_yticks([-1, -.5, 0, .25, .5, 1] if lim < 1.5 else [-2, -1, 0, .5, 1, 2])
            ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        axs[i, 0].set_yticklabels(["−1", "−0.5", "0", "0.25", "0.5", "1"] if lim < 1.5 else ["−2", "−1", "0", "0.5", "1", "2"]); axs[i, 0].set_ylabel("Alignment")
    fig.legend(handles=[plt.Line2D([], [], color=NAVY, lw=1.6, label="Average alignment so far"), matplotlib.patches.Patch(color=SLATE, alpha=.3, label="Bounds for the average"), plt.Line2D([], [], color=RUST, lw=1.4, ls=(0, (4, 1.5)), label="Gate, upper bound for every month")], loc="lower center", ncol=3, handlelength=2.4, bbox_to_anchor=(.54, -.005), columnspacing=2.); return fig


def markets():
    M = pd.read_csv("out/panels_markets.csv"); T = pd.read_csv("out/panels_streams.csv"); T = T[(T.design == "reference") & (T.candidate == "dropped, on Lasso") & (T.target == "portfolio")].set_index("panel"); from tables import market_names as N; fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.3), gridspec_kw=dict(wspace=.62)); fig.subplots_adjust(left=.135, right=.985, bottom=.115, top=.945); lo, hi = -2.6, 2.6
    for ax, p, t, c in ((axs[0], "first set", "First set", TEAL), (axs[1], "second set", "Second set", PLUM)):
        m = M[(M.panel == p) & (M["info"] > .05)].sort_values("theta", ascending=False); R = [(N[r.market], r.theta, r.se, r["info"], c, "o") for _, r in m.iterrows()] + [("Portfolio", T.theta[p], T.se[p], T.clock[p], NAVY, "D")]; y = 0.; ys, ns = [], []
        for x, ls in ((0, "-"), (.5, (0, (4, 3))), (1, (0, (1, 2)))): ax.axvline(x, color=SLATE, lw=.8, ls=ls, zorder=0)
        for nm, th, s, i, col, mk in R:
            if mk == "D": y -= .5
            a, b = th - 1.96 * s, th + 1.96 * s; ax.plot([max(a, lo), min(b, hi)], [y, y], color=col, lw=2.0 if mk == "D" else 1.3, solid_capstyle="butt")
            if a < lo: ax.plot(lo, y, "<", color=col, ms=4, clip_on=False)
            if b > hi: ax.plot(hi, y, ">", color=col, ms=4, clip_on=False)
            if lo <= th <= hi: ax.plot(th, y, mk, color=col, ms=5.5 if mk == "D" else 4.2)
            ax.text(3.65, y, "%.1f" % i, va="center", ha="right", fontsize=8, color="#333333"); ys.append(y); ns.append(nm); y -= 1
        ax.set_yticks(ys); ax.set_yticklabels(ns, fontsize=8); ax.tick_params(axis="y", length=0); ax.set_ylim(y + .3, .9); ax.set_xlim(lo - .05, 3.7); ax.set_xticks([-2, -1, 0, .5, 1, 2]); ax.set_xticklabels(["−2", "−1", "0", "0.5", "1", "2"]); ax.spines["left"].set_visible(False); ax.set_title(t); ax.text(3.65, 1.02, "Units", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=8.5, color="#333333"); ax.set_xlabel("Alignment, 95% interval", loc="left")
    return fig


def save(f):
    """draws one figure; pdftocairo, where installed, rewrites the embedded OpenType fonts in a form that every PDF reader accepts"""
    p = "figures/fig_%s.pdf" % f.__name__; fig = f(); fig.savefig(p); plt.close(fig)
    if shutil.which("pdftocairo") and subprocess.run(["pdftocairo", "-pdf", p, p + ".tmp"], stderr=subprocess.DEVNULL).returncode == 0: os.replace(p + ".tmp", p)


ALL = (power, bounds, markets)
if __name__ == "__main__":
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); style(); os.makedirs("figures", exist_ok=True)
    for f in ALL: save(f)
