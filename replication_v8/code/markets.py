"""The four market panels of revision 3, read from the original monthly files, and the forecasting procedure run with the C engine.

  US   212 long-short portfolio returns (Open Source Asset Pricing, release 2026.10), Kenneth French market excess return
  JP   153 long-short factors (Global Factor Data), Kenneth French Japanese market excess return
  GB   153 long-short factors and capped value-weighted market excess return (Global Factor Data)
  CA   the same for Canada
Returns are in percent. Predictors of month t are the portfolio returns of month t-1."""
import os, re, sys, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

FIRST = {"US": "1988-07", "JP": "2000-07", "GB": "2000-07", "CA": "2000-07"}   # first month with a candidate forecast, as in revision 3
LAST = "2025-12"; SCORED = {"US": "2000-01", "JP": "2012-01", "GB": "2012-01", "CA": "2012-01"}; NAMES = {"US": "United States", "JP": "Japan", "GB": "United Kingdom", "CA": "Canada"}
DATA = "data"

def french_monthly(path, col="Mkt-RF"):
    """first monthly block of a Kenneth French CSV file"""
    with zipfile.ZipFile(path) as z: lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    head = next(i for i, l in enumerate(lines) if col in l); names = [c.strip() for c in lines[head].split(",")][1:]; rows = {}
    for l in lines[head + 1:]:
        if not re.match(r"^\s*\d{6}\s*,", l): break
        c = l.split(","); rows[pd.Period(c[0].strip(), freq="M")] = [float(v) for v in c[1:len(names) + 1]]
    d = pd.DataFrame.from_dict(rows, orient="index", columns=names); return d.where(d > -99)

def months(d): d = d.copy(); d.index = pd.to_datetime(d.index).to_period("M"); assert d.index.is_unique; return d.sort_index()

def load(k):
    p = lambda f: os.path.join(DATA, f)
    if k == "US": x = months(pd.read_parquet(p("PredictorLSretWide.parquet")).set_index("date")); y = french_monthly(p("french.zip"))["Mkt-RF"]
    else:
        x = months(pd.read_parquet(p("jpn.parquet" if k == "JP" else k + "_x.parquet")).pivot(index="date", columns="name", values="ret")) * 100
        y = french_monthly(p("japan.zip"))["Mkt-RF"] if k == "JP" else months(pd.read_parquet(p(k + "_y.parquet")).set_index("date"))["ret"] * 100
    return x, y

def forecast(x, y, first, last=LAST, **kw):
    """aligns the panel so that the first candidate forecast is for month `first`; returns the monthly record from the first tuned month on"""
    idx = pd.period_range(pd.Period(first, "M") - 121, last, freq="M"); X = x.reindex(idx).to_numpy(float); Y = y.reindex(idx).to_numpy(float); assert np.isfinite(Y[1:]).all(); Y[0] = 0. if not np.isfinite(Y[0]) else Y[0]
    o = pipeline(X, Y, **kw); a0 = 181; lam = kw.get("lam", LAM); Y = o["y"]; d = pd.DataFrame(dict(y=Y, mean=o["mean"], base=o["B"], q=o["q"], active=o["nS"], watch=o["nW"], s2=tv(Y, 120), v2=tv(Y, 12)), index=idx)
    d["penalty"] = np.where(o["choice"] >= 0, lam[np.maximum(o["choice"], 0)], np.nan); fin = np.isfinite(X); c = np.cumsum(np.vstack([np.zeros(X.shape[1]), fin]), axis=0); d["eligible"] = [int((c[t] - c[t - 121] == 121).sum()) if t >= 121 else 0 for t in range(len(idx))]
    d = d.iloc[a0:].copy(); d["e"] = d.y - d.base; return d, o["pred"][a0:]
