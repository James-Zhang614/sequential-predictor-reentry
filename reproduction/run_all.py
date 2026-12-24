"""Rebuild the two out-of-development panels and their sequential ledgers."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from rolling_lasso import country_job
from data_processing import GROUPS,acquire,inputs

HERE=Path(__file__).resolve().parent


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--data-dir',type=Path,default=HERE/'data')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Reuse local forecasts for diagnostics only')
    args=parser.parse_args()
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    raw=args.data_dir
    audit=acquire(raw,args.offline)
    cache=HERE/'cache'
    cache.mkdir(exist_ok=True)
    if args.resume:
        if not audit.equals(pd.read_csv(cache/'inputs.csv')):
            raise ValueError("Data files have changed, rerun without --resume")
    else:
        (cache/'inputs.csv').unlink(missing_ok=True)
        countries=sum(GROUPS.values(),[])
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for country,d in zip(countries,pool.map(country_job,[(raw,c) for c in countries])):
                print(country,len(d),flush=True)
                d.to_csv(cache/(country+'.csv'),index=False)
        audit.to_csv(cache/'inputs.csv',index=False)
    tables={}
    for group,countries in GROUPS.items():
        d=pd.concat([pd.read_csv(cache/(c+'.csv'),float_precision='round_trip') for c in countries],ignore_index=True)
        ret=pd.concat({c:inputs(raw,c)[1] for c in countries},axis=1).sort_index()
        tables[group]=(d,ret)
    audit.to_csv(out/'sources.csv',index=False)
    from report import report
    report(tables,out,cache)


if __name__=='__main__':
    run()
