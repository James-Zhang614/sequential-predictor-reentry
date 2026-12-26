"""The two US panels of revision 4 on current data: the long market panel and the twelve industries. The design is in plan.txt."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import markets as mk, panel as pn

IND = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]; HOR = (1, 3, 6, 12, 36, 60)

def predictors(F):
    X = {}
    for f in ["Mkt-RF", "SMB", "HML"]:
        for h in HOR: X[f"{f}_{h}"] = F[f].rolling(h).sum()
        X[f"{f}_vol"] = np.log(F[f].rolling(12).std())
    X["RF"] = F["RF"]; X["RF_gap"] = F["RF"] - F["RF"].rolling(12).mean()
    idx = np.log1p((F["Mkt-RF"] + F["RF"]) / 100).cumsum(); X["drawdown"] = idx - idx.rolling(60).max()
    return pd.DataFrame(X)

def record(X, y, index, **kw):
    """monthly record from the first tuned month on"""
    o = pipeline(X, y, **kw); a0 = 181; d = pd.DataFrame(dict(y=o["y"], mean=o["mean"], base=o["B"], q=o["q"], active=o["nS"], watch=o["nW"], s2=tv(o["y"], 120), v2=tv(o["y"], 12)), index=index).iloc[a0:].copy(); d["e"] = d.y - d.base; return d

def factors(): return mk.french_monthly(os.path.join(mk.DATA, "french.zip"))

def market(F):
    X = predictors(F); ok = X.notna().all(axis=1); return record(X[ok].to_numpy(), F["Mkt-RF"][ok].to_numpy(), X.index[ok])

def industries(F, I, first):
    """records of the twelve industries, returns relative to the market, data from month `first` on"""
    Y = I[IND].loc[first:].sub((F["Mkt-RF"] + F["RF"]).reindex(I[IND].loc[first:].index), axis=0); X = predictors(F).reindex(Y.index)
    Z = pd.concat([X] + [Y.rolling(h).sum().add_suffix(f"_{h}") for h in HOR], axis=1); ok = Z.notna().all(axis=1)
    return {k: record(Z[ok].to_numpy(), Y[k][ok].to_numpy(), Z.index[ok]) for k in IND}, {k: Y[k] for k in IND}

def only(P, keep):
    """the same portfolio, with the months outside `keep` made uninformative"""
    P = P.copy(); P.loc[~keep, ["e", "q"]] = 0.; return P
