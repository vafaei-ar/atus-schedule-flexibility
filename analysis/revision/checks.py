"""Run OPENBLAS_NUM_THREADS=1 python checks.py ../../bls > checks.txt"""
import sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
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
report=[]
def run(label,d,terms,outcome='any_unmet',single=False,ridge=0):
    print(label,'n',len(d),'events',d[outcome].sum())


    y,x=dmatrices(outcome+(' ~ no_flex' if single else ' ~ no_paid * no_flex')+terms,d,NA_action='raise')
    scen=[np.asarray(build_design_matrices([x.design_info],d.assign(no_paid=a,no_flex=b))[0])
          for a,b in (GROUPS[:2] if single else GROUPS)]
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
    def record(key,r):
        ci=1.96*np.sqrt(4*np.mean((r[1:]-r[0])**2))
        report.append([wave,label,len(d),key,r[0],r[0]-ci,r[0]+ci,biggest])
        print(key,format_estimate(r))
    record('flexible',rates[0])
    record('inflexible',rates[1])
    record('schedule_gap',rates[1]-rates[0])
    if not single:
        record('no_paid_flexible',rates[2])
        record('no_paid_inflexible',rates[3])
        record('schedule_gap_no_paid',rates[3]-rates[2])
        record('interaction',rates[3]-rates[2]-rates[1]+rates[0])
        record('leave_gap_flexible',rates[2]-rates[0])
        record('leave_gap_inflexible',rates[3]-rates[1])
        record('diagonal',rates[1]-rates[2])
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
    a=a[a.LUJF_10.isin([1,2])].copy()
    a['home']=a.LUJF_10.eq(1).astype(int)
    d=a[a.TRERNWA.gt(0)&a.TEERNHRY.isin([1,2])].copy()
    d['quintile']=pd.qcut(d.TRERNWA,5,labels=False)
    if cps.exists():
        d=d.merge(dem,on=['TUCASEID','TULINENO'],how='left',validate='1:1')
        assert d.TRATUSR.eq(1).all()
        good=d.PEEDUCA.between(31,46)&d.PTDTRACE.between(1,26)&d.PEHSPNON.isin([1,2])
        print(pd.crosstab([d.no_paid,d.no_flex,d.any_unmet],good))
        d=d[good].copy()
        d['edu']=pd.cut(d.PEEDUCA,[30,38,39,42,46])
        d['race']=np.where(d.PEHSPNON.eq(1),0,d.PTDTRACE.where(d.PTDTRACE.isin([1,2,4]),5))

        terms=job+' + C(edu) + C(race)'


    else: raise FileNotFoundError(cps)
    broad=BASE_TERMS+' + C(TEERNHRY) + shift + C(quintile) + C(edu) + C(race) + home'
    d['taken']=d.LELEAVE.eq(1).astype(int)
    pay=d[d.no_paid.eq(0)]
    assert pay.LELEAVE.isin([1,2]).all()
    # Leave use is estimated only among paid-leave recipients. No exposure terms for coverage.
    run('Weekly',pay,terms+' + home','taken',single=True,ridge=.16)
    run('PaidOnly',pay,broad,single=True)
    run('Broad',d,broad)
    for penalty in [.01,.04,.08,.16,.5]:
        run(f'Ridge{penalty}',d,terms+' + home',ridge=2*penalty)
    h=d[d.no_paid.eq(1)|d.LEPDOIL.isin([1,2])].copy()
    h['no_paid']=(h.no_paid.eq(1)|h.LEPDOIL.eq(2)).astype(int)
    h['ill']=(h.any_unmet.eq(1)&h.LRNL1OIL.eq(1)).astype(int)
    run('Illness',h,terms+' + home','ill',ridge=.16)
    print('Wave complete',wave)
pd.DataFrame(report,columns=['wave','model','n','contrast','estimate','lower','upper','max_abs_beta']).to_csv('checks.csv',index=False)
