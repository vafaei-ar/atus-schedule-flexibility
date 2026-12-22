"""Independently check stabilized point estimates and export the rounded fit log."""
import sys
import re
from pathlib import Path
import pandas as pd
from zipfile import ZipFile
from patsy import dmatrices, build_design_matrices
import numpy as np
from adjusted_unmet_leave import WAVE_YEARS,read_module,read_core_year,join_adult_covariates
from reviewer_sensitivity import BASE_TERMS

root=Path(sys.argv[1])
text=Path('expanded_results.txt').read_text()
linked='No combined CPS' not in text
if linked:
    fields=['TUCASEID','TULINENO','TRATUSR','PEEDUCA','PTDTRACE','PEHSPNON']
    with ZipFile(root/'atuscps-0325.zip') as z, z.open('atuscps_0325.dat') as src:
        cps=pd.concat(t[t.TRATUSR.eq(1)] for t in pd.read_csv(src,chunksize=50000,usecols=fields))
    assert cps.TUCASEID.is_unique
rows=[]
for wave,years in WAVE_YEARS.items():
    block=text.split('WAVE '+wave+'\n')[1].split('WAVE ')[0]
    for chunk in re.split(r'(?m)^(?=[A-Z][A-Za-z ]+ n \d+ events \d+$)',block)[1:]:
        header=chunk.splitlines()[0]
        label,n,events=re.match(r'(.+) n (\d+) events (\d+)',header).groups()
        suspect='CAUTION' in chunk
        for line in chunk.splitlines():
            if not line.startswith(('  Paid leave,','  No paid leave,','  Schedule gap','  Difference between','Gap with','Without minus')): continue
            k,pt,low,high=re.match(r'(.+?)[: ]+(-?[\d.]+) \((-?[\d.]+), (-?[\d.]+)\)',line.strip()).groups()
            rows.append([wave,label,n,events,suspect,k,float(pt),float(low),float(high)])
    d=read_module(root,'resp',wave)
    d=join_adult_covariates(d[d.LUPAID.isin([1,2])&d.LUJF_10.isin([1,2])],root,True,years)
    core=pd.concat([read_core_year(root,y,'resp',['TUCASEID','TEERNHRY','TRERNWA']) for y in years])
    d=d.merge(core,on='TUCASEID',validate='1:1').query('TRERNWA > 0 and TEERNHRY in [1,2]').copy()
    d['quintile']=pd.qcut(d.TRERNWA,5,labels=False)
    d['shift']=d.LRSCHEDULE.ne(1).astype(int)
    d['no_paid']=d.LUPAID.eq(2).astype(int)
    d['no_flex']=d.LEJF_1.eq(2).astype(int)
    d['home']=d.LUJF_10.eq(1).astype(int)
    d['out']=d.LENOLV.eq(1).astype(int)
    terms=BASE_TERMS.replace('TRMJOCGR','TRMJOCC1')+' + C(TRMJIND1) + C(TEERNHRY) + shift + C(quintile) + home'
    if linked:
        d=d.merge(cps,on=['TUCASEID','TULINENO'],how='left',validate='1:1')
        assert d.TRATUSR.eq(1).all()
        d['edu']=np.select([d.PEEDUCA.le(38),d.PEEDUCA.eq(39),d.PEEDUCA.le(42)],[0,1,2],default=3)
        d['race']=d.PTDTRACE.map({1:1,2:2,4:4}).fillna(5).mask(d.PEHSPNON.eq(1),0)
        terms+=' + C(edu) + C(race)'
    y,x=dmatrices('out ~ no_paid * no_flex'+terms,d)
    pen=np.array([0.16 if k.startswith(('C(TRMJOCC1)','C(TRMJIND1)')) else 0 for k in x.design_info.column_names])
    # Independent penalized GLM via weighted pseudo observations is avoided.
    from scipy.optimize import minimize
    from scipy.special import expit
    w=d.LUFINLWGT.to_numpy(float); w/=w.mean()
    X=np.asarray(x); Y=np.asarray(y).ravel()
    def obj(b):
        eta=X@b
        return w@(np.logaddexp(0,eta)-Y*eta)+.5*pen@(b*b), X.T@(w*(expit(eta)-Y))+pen*b
    fit=minimize(obj,np.zeros(X.shape[1]),method='BFGS',jac=True,tol=1e-7)
    assert max(abs(fit.jac))<1e-4
    v=[]
    for a,b in [(0,0),(0,1),(1,0),(1,1)]:
        z=build_design_matrices([x.design_info],d.assign(no_paid=a,no_flex=b))[0]
        v.append(100*np.average(expit(np.asarray(z)@fit.x),weights=w))
    values=[r[6] for r in rows if r[0]==wave and r[1]=='Stabilized']
    np.testing.assert_allclose(v+[v[1]-v[0],v[3]-v[2],v[3]-v[2]-v[1]+v[0]],values,atol=.005)
    print(wave,'BFGS cross-check passed',v)
out=pd.DataFrame(rows,columns=['wave','model','n','events','possible_separation','measure','estimate','low','high'])
assert out.groupby(['wave','model']).size().isin([3,7]).all()
assert (out.model=='Stabilized use').sum()==14
out.to_csv('expanded_estimates.csv',index=False)
