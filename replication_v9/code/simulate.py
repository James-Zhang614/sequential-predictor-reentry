"""Monte Carlo with an exactly known conditional mean (engine.c, mc_exact)."""
import ctypes as ct, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realtime import E, dp
E.mc_exact.argtypes = [ct.c_int, ct.c_uint64, dp, dp]
_ev = ("some", "full_approved", "full_persistent", "half_persistent"); _av = ("miss_lower", "miss_upper", "full_average", "half_average", "any_average", "gain_some", "gain_half", "gain_full"); _end = _av[2:]
NAMES = ["%s_%s" % (a, b) for a in _ev for b in ("both", "sym", "var")] + ["info_%s_%s" % (a, b) for a in _ev for b in ("both", "sym", "var")] + ["%s_%s" % (t, a) for t in ("std", "raw") for a in _av] + ["%s_end_%s" % (t, a) for t in ("std", "raw") for a in _end] + ["std_theta", "raw_theta", "info_true", "info", "theta_hat", "ratio", "slack", "informative", "t_test", "t_test_reversed"]
DEFAULT = dict(T=600, share=.5, run=9, q2=2.0, lsd=.5, var=21.7, vol=0, level=4., enter=.01, leave=.1, law=0, gamma=1., df=5., pattern=0, th1=0., th2=0., duration=60., react=.3, onesign=0, understate=1., error=0., alpha=.05, c=1., damped=0, c_avg=1., known=0)
KEYS = ("T", "share", "run", "q2", "lsd", "var", "vol", "level", "enter", "leave", "law", "gamma", "df", "pattern", "th1", "th2", "duration", "react", "onesign", "understate", "error", "alpha", "c", "damped", "c_avg", "known")


def exact(R, seed=1, **kw):
    """R paths; returns a data frame with one row per path. Times are months (-1: never), info_* the true information used."""
    p = dict(DEFAULT, **kw); assert set(p) == set(KEYS); out = np.zeros((R, len(NAMES))); E.mc_exact(R, seed, np.array([p[k] for k in KEYS], float), out); return pd.DataFrame(out, columns=NAMES)
