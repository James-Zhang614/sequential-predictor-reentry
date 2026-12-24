"""Retrieve the public country-level JKP returns, keeping inputs out of git."""
from pathlib import Path
import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

GROUPS = {
    "developed": "aus aut bel dnk fin fra deu hkg irl isr ita nld nzl nor prt sgp esp swe che".split(),
    "emerging": "bra chl chn col ind idn mys mex per phl pol qat rus sau zaf kor twn tha tur".split(),
}
END = pd.Period("2025-12", "M")
SERIES = {"x":"all_factors", "y":"mkt"}


def download(job):
    root, country, kind, offline = job
    file = root / f"{country}_{kind}.parquet"
    url = (f"https://data.jkpfactors.com/public/%5B{country}%5D_%5B{SERIES[kind]}%5D"
           "_%5Bmonthly%5D_%5Bvw_cap%5D.parquet")
    if not file.exists():
        if offline:
            raise FileNotFoundError(file)
        for k in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    raw = response.read()
                if raw[:4] != b'PAR1' or raw[-4:] != b'PAR1':
                    raise ValueError('Unexpected file format')
                tmp = file.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(file)
                break
            except (OSError,ValueError):
                if k == 2:
                    raise
                time.sleep(2**k)
    return dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(), url=url)


def acquire(root, offline=False):
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(root,c,k,offline) for countries in GROUPS.values() for c in countries for k in SERIES]
    with ThreadPoolExecutor(4) as pool:
        return pd.DataFrame(pool.map(download,jobs))


def inputs(root, country):
    panels = []
    for kind in SERIES:
        f = pd.read_parquet(root / f"{country}_{kind}.parquet", use_threads=False)
        if any(set(f[col]) != {expected} for col,expected in
               [('location',country),('freq','monthly'),('weighting','vw_cap')]):
            raise ValueError(f"Wrong panel for {country}")
        f["date"] = pd.to_datetime(f.date).dt.to_period("M")
        d = f.pivot(index="date",columns="name",values="ret").sort_index()*100.
        panels.append(d.loc[:END])
    x, y = panels
    if list(y.columns)!=['mkt'] or 'mkt' in x.columns:
        raise ValueError('Market must be separate from predictors')
    idx = pd.period_range(min(x.index[0],y.index[0]),min(END,y.mkt.last_valid_index()),freq='M')
    return x.reindex(idx), y.mkt.reindex(idx)
