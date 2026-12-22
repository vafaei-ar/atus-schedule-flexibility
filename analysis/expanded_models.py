"""Run OPENBLAS_NUM_THREADS=1 python expanded_models.py ../bls > expanded_results.txt"""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from patsy import dmatrices, build_design_matrices
from scipy.special import expit
from adjusted_unmet_leave import (WAVE_YEARS, join_adult_covariates, read_core_year,
                                 read_module, GROUPS, print_results)
from reviewer_sensitivity import BASE_TERMS, describe_reasons, format_estimate

root=Path(sys.argv[1])
weights=['LUFINLWGT']+[f'LUFINLWGT{i:03}' for i in range(1,161)]
job=BASE_TERMS.replace('TRMJOCGR','TRMJOCC1')+' + C(TRMJIND1) + C(TEERNHRY) + shift + C(quintile)'
results={}
def run(label,d,terms,outcome='any_unmet',home=False,ridge=0):
    print(label,'n',len(d),'events',d[outcome].sum())
    if home:
        d=d.assign(no_paid=1-d.home)

    y,x=dmatrices(outcome+' ~ no_paid * no_flex'+terms,d,NA_action='raise')
    scen=[np.asarray(build_design_matrices([x.design_info],d.assign(no_paid=a,no_flex=b))[0])
          for a,b in GROUPS]
    penalize=np.array([ridge if k.startswith(('C(TRMJOCC1)','C(TRMJIND1)')) else 0 for k in x.design_info.column_names])
    x=np.asarray(x); y=np.asarray(y).ravel()
    init=np.zeros(x.shape[1]); init[0]=-2.
    rates=[]; biggest=0
    for j,w in enumerate(d[weights].to_numpy(dtype=float).T):
        w=w/w.mean()
        beta=init.copy()
        # Newton scoring. Require small score even when a nuisance category separates.
        for iteration in range(50):
            prob=expit(x@beta)
            score=x.T@(w*(y-prob))-penalize*beta
            if np.max(abs(score))<1e-7: break
            info=x.T@((w*prob*(1-prob))[:,None]*x)+np.diag(penalize)
            step=np.linalg.lstsq(info,score,rcond=1e-13)[0]
            beta+=step/max(1,np.max(abs(step))/3)
        else: raise RuntimeError((wave,label,j,'score failed'))
        if not j:
            init=beta.clip(-6,6)
            print('Full max abs coefficient',round(max(abs(beta)),3),'rank',np.linalg.matrix_rank(x),x.shape[1])
        biggest=max(biggest,max(abs(beta)))
        rates.append([100*np.average(expit(s@beta),weights=w) for s in scen])
    print('Max abs coefficient across fits',round(biggest,3))
    rates=np.array(rates).T
    if biggest>12: print('CAUTION: possible separation. See stable checks.')
    if home:
        print('Gap with home option',format_estimate(rates[1]-rates[0]))
        print('Gap without home option',format_estimate(rates[3]-rates[2]))
        print('Without minus with home option',format_estimate(rates[3]-rates[2]-rates[1]+rates[0]))
    else: print_results(label,rates)
    results[wave,label]=rates[1]-rates[0]
    return rates

cps=root/'atuscps-0325.zip'
if cps.exists():
    with ZipFile(cps) as z:
        f,=[n for n in z.namelist() if n.lower().endswith('.dat')]
        with z.open(f) as src:
            dem=pd.concat(t.rename(columns=str.upper).query('TULINENO==1') for t in
                pd.read_csv(src,chunksize=50000,usecols=lambda k:k.upper() in
                    ['TUCASEID','TULINENO','TRATUSR','PEEDUCA','PTDTRACE','PEHSPNON']))
else: print('No combined CPS file. Job-adjusted models provisional.')
for wave,years in WAVE_YEARS.items():
    print('WAVE',wave)
    v=read_module(root,'resp',wave).merge(read_module(root,'wgts',wave),on='TUCASEID',validate='1:1')
    a=join_adult_covariates(v[v.LUPAID.isin([1,2])],root,True,years)
    core=pd.concat([read_core_year(root,y,'resp',['TUCASEID','TUMONTH','TEERNHRY','TRERNWA']) for y in years])
    a=a.merge(core,on='TUCASEID',validate='1:1')
    assert len(a)=={'1718':9873,'2425':6478}[wave]
    a=a.assign(no_paid=a.LUPAID.eq(2).astype(int),no_flex=a.LEJF_1.eq(2).astype(int),
               any_unmet=a.LENOLV.eq(1).astype(int),shift=a.LRSCHEDULE.ne(1).astype(int))
    r=run('Original',a,BASE_TERMS)
    assert round(r[1,0]-r[0,0],2)=={'1718':3.54,'2425':4.05}[wave]
    describe_reasons(a,a[weights].to_numpy())
    a=a[a.LUJF_10.isin([1,2])].copy()
    a['home']=a.LUJF_10.eq(1).astype(int)
    print('no_paid no_flex home n events Kish_n largest_weight_share prevalence(%) and CI')
    for keys,g in a.groupby(['no_paid','no_flex','home']):
        w=g[weights].to_numpy(); p=w[:,0]/w[:,0].sum()
        print(tuple(map(int,keys)),len(g),g.any_unmet.sum(),round(1/(p@p)),round(p.max(),4),
              format_estimate(100*(g.any_unmet.to_numpy()@w)/w.sum(axis=0)))
    d=a[a.TRERNWA.gt(0)&a.TEERNHRY.isin([1,2])].copy()
    d['quintile']=pd.qcut(d.TRERNWA,5,labels=False)
    run('Fixed sample',d,BASE_TERMS)
    run('Home added',d,BASE_TERMS+' + home')
    for key in ['TRMJOCC1','TRMJIND1']:
        print('Job support',key)
        print(pd.crosstab(d[key],[d.no_paid,d.no_flex]).to_string())
        print(d.groupby(key).any_unmet.sum().to_dict())
    run('Job model',d,job+' + home')
    if cps.exists():
        d=d.merge(dem,on=['TUCASEID','TULINENO'],how='left',validate='1:1')
        assert d.TRATUSR.eq(1).all()
        good=d.PEEDUCA.between(31,46)&d.PTDTRACE.between(1,26)&d.PEHSPNON.isin([1,2])
        print(pd.crosstab([d.no_paid,d.no_flex,d.any_unmet],good))
        d=d[good].copy()
        d['edu']=pd.cut(d.PEEDUCA,[30,38,39,42,46])
        d['race']=np.where(d.PEHSPNON.eq(1),0,d.PTDTRACE.where(d.PTDTRACE.isin([1,2,4]),5))
        run('Job on linked',d,job+' + home')
        terms=job+' + C(edu) + C(race)'
        run('CPS',d,terms+' + home')
    else: terms=job
    d['use']=np.where(d.home.eq(0),0,np.where(d.LEJF_11.eq(1),2,1))
    assert d[d.home.eq(1)].LEJF_11.isin([1,2]).all()
    run('Home use',d,terms+' + C(use)')
    pay=d[d.no_paid.eq(0)]
    run('Home comparison',pay,terms,home=True)
    run('Common months',d[~d.TUMONTH.isin([9,10,11])],terms+' + home')
    h=d[d.no_paid.eq(1)|d.LEPDOIL.isin([1,2])].copy()
    h['no_paid']=(h.no_paid.eq(1)|h.LEPDOIL.eq(2)).astype(int)
    h['ill']=(h.any_unmet.eq(1)&h.LRNL1OIL.eq(1)).astype(int)
    run('Illness',h,terms+' + home','ill')
    broad=terms.replace('C(TRMJOCC1)','C(TRMJOCGR)').replace(' + C(TRMJIND1)','')
    for tag,formula,strength in [('Broad',broad,0),('Stabilized',terms,.16)]:
        run(tag,d,formula+' + home',ridge=strength)
        run(tag+' home option',pay,formula,home=True,ridge=strength)
        run(tag+' illness',h,formula+' + home','ill',ridge=strength)
        run(tag+' months',d[~d.TUMONTH.isin([9,10,11])],formula+' + home',ridge=strength)
    run('Stabilized use',d,terms+' + C(use)',ridge=.16)
for label in ['Original','Job model','Common months','Illness','CPS','Broad','Stabilized','Stabilized months','Stabilized illness']:
    if ('2425',label) not in results: continue
    x,y=[results[w,label] for w in WAVE_YEARS]
    diff=y[0]-x[0];margin=1.96*np.sqrt(sum(4*np.mean((v[1:]-v[0])**2) for v in [x,y]))
    print('Change later-earlier',label,np.round([diff,diff-margin,diff+margin],3))
