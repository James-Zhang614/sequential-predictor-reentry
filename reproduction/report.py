"""Tables, checks against reported values and an aggregate diagnostic chart."""
import numpy as np
import pandas as pd
from empirical_analysis import baseline,targets,evaluate
from sequential_test import audit
from simulation import simulate

# Reference data are used only by compare(). '-' is a non-crossing, not a zero.
BASE={'developed':[3829,241,39.54,39.37,40.56,41.03,41.16],
      'emerging':[2155,216,40.38,40.50,41.28,41.66,41.52]}
REF9="""developed pooled -.09 .06 217 217 -.34 .15 - 45 38 103 105
developed standardised -.06 .08 217 90 -.46 .28 - 45 82 103 -
developed average -.01 .08 188 45 -.57 .48 - 59 224 110 -
developed common .41 .90 0.9 0.6 -4.70 4.58 - - - - -
developed relative -.05 .05 471 229 -.27 .21 - 35 43 43 156
emerging pooled -.19 .10 70 70 -.60 .27 - 138 146 201 -
emerging standardised -.14 .12 70 20 -.94 .69 - 138 - 201 -
emerging average -.04 .16 67 15 -1.04 .97 - 146 - 202 -
emerging common -.06 .32 3.0 2.7 -2.47 2.38 - - - - -
emerging relative -.02 .12 95 47 -.61 .55 - 107 - 154 -"""


REF10="""-.09 217 -.34 .15 38 105 .48 1.90
-.13 218 -.38 .11 40 72 .42 1.87
-.03 267 -.26 .19 40 142 .42 2.22
-.04 89 -.44 .34 104 - .39 1.62
.02 51 -.50 .53 - - .10 1.02
-.07 82 -.48 .34 104 - .36 1.49
.69 2.2 -1.82 3.16 - - -.10 -.17
-.19 70 -.60 .27 146 - .56 2.11
-.13 70 -.56 .32 137 - .03 1.07
-.09 87 -.48 .31 146 - .54 2.40
-.15 22 -.90 .65 - - .40 1.14
-.22 24 -.95 .56 - - .30 .90
-.14 23 -.89 .63 - - .46 1.27
-.55 1.5 -3.63 2.48 - - .05 .11"""


def compare(bases,ledgers,alts):
    rows=[]
    def add(table,g,label,key,actual,ref,tol):
        match=bool(pd.isna(actual)) if pd.isna(ref) else abs(float(actual)-ref)<=tol+1.e-10
        rows.append([table,g,label,key,ref,actual,tol,match])
    for g,refs in BASE.items():
        for j,(col,ref) in enumerate(zip(['observations','months','mean','combination','ridge','enet','lasso'],refs)):
            add(1,g,'baseline',col,bases.loc[g,col],ref,0 if j<2 else .005)
    for line in REF9.splitlines():
        g,target,*values=line.split()
        s=ledgers.loc[(g,target)]
        for i,(col,r) in enumerate(zip(['theta','nw','clock','effective','lower','upper','open_month',
                                      'full_each','full_avg','half_each','half_avg'],values,strict=True)):
            tol=(.05 if target=='common' else .5) if i in [2,3] else (.005 if i<6 else 0)
            add(9,g,target,col,s[col],np.nan if r=='-' else float(r),tol)
    for i,line in enumerate(REF10.splitlines()):
        g=['developed','emerging'][i//7]
        s=alts.loc[(g,i%7)]
        name=s.correction+' on '+s.baseline
        for col,r in zip(['theta','clock','lower','upper','full_avg','half_avg','half','full'],line.split(),strict=True):
            tol=(.05 if i%7==6 else .5) if col=='clock' else (0 if col.endswith('_avg') else .005)
            add(10,g,name,col,s[col],np.nan if r=='-' else float(r),tol)
        add(10,g,name,'open_month',s.open_month,np.nan,0)
    return pd.DataFrame(rows,columns=['table','panel','target','metric','manuscript','computed','tolerance','match'])


def alternatives(d,ret,seed):
    # Condition on the fitted paths and bootstrap the paired monthly changes only.
    rng=np.random.default_rng(seed)
    n=d.month.nunique()
    starts=rng.integers(n,size=(10000,(n+11)//12))
    idx=((starts[:,:,None]+np.arange(12))%n).reshape(len(starts),-1)[:,:n]
    pairs=[('dropped_lasso','lasso',d.q),('dropped_enet','enet',d.q_enet),
           ('dropped_lasso','mean',d.q_mean)]
    pairs += [(k,'mean',d[k]-d['mean']) for k in ('lasso','ridge','enet','combination')]
    for name,base,q in pairs:
        tmp=d.assign(q=q,e=d.y-d[base])
        port=targets(tmp,ret).query("target == 'pooled'")
        stats,_=audit(*(port[k].to_numpy() for k in ['x','b','v']))
        row=dict(correction=name,baseline=base,**stats)
        for what,w in [('half',.5),('full',1.)]:
            diff=((tmp.e-w*q)**2-tmp.e**2).groupby(tmp.month).mean().to_numpy()
            row[what]=diff.mean()
            row[what+'_lo'],row[what+'_hi']=np.quantile(diff[idx].mean(1),[.025,.975])
        yield row


def chart(paths,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'reentry','font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for ax,(g,t) in zip(axes,paths.items()):
        f=t[t.target=='pooled']
        ax.plot(range(1,len(f)+1),f.log_S,label='Symmetry',color='#146b68')
        ax.plot(range(1,len(f)+1),f.log_V,label='Variance',color='#ae542d')
        ax.axhline(np.log(20),color='#333333',ls='--',label='5% threshold')
        ax.set(title=g.title()+' markets',xlabel='Months since entry',ylabel='Log evidence')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Evidence for re-entry in the pooled portfolio',weight='bold')
    fig.savefig(path,metadata={'Date':None})
    plt.close(fig)


def report(panels,out,cache):
    bases,ledgers,paths,alts={},{},{},{}
    for j,(g,(d,ret)) in enumerate(panels.items()):
        if d.duplicated(['month','country']).any() or d.country.nunique()!=19:
            raise ValueError('Panel definition changed')
        bases[g]=dict(observations=len(d),months=d.month.nunique(),start=d.month.min(),end=d.month.max(),**baseline(d))
        s,trace=evaluate(d,ret)
        ledgers[g]=s.set_index('target').astype(float)
        paths[g]=trace
        trace.to_csv(cache/f'{g}_paths.csv',index=False)
        alts[g]=pd.DataFrame(alternatives(d,ret,20261224+j))
        for column in alts[g].columns[2:]:
            alts[g][column]=alts[g][column].astype(float)
    a=pd.DataFrame(bases).T.rename_axis('panel')
    b=pd.concat(ledgers,names=['panel','target'])
    a.to_csv(out/'table1.csv')
    b.to_csv(out/'table9.csv',float_format='%.9g')
    alt=pd.concat(alts,names=['panel','row'])
    alt.to_csv(out/'table10.csv',float_format='%.9g')
    chart(paths,out/'evidence.svg')
    checks=compare(a,b,alt)
    checks.to_csv(out/'verification.csv',index=False,float_format='%.10g')
    print(checks.groupby('table').match.agg(['sum','size']),flush=True)
    if not checks.match.all():
        raise ValueError('Discrepancies in results/verification.csv')
    simulate().to_csv(out/'table4_simulation.csv',index=False)
