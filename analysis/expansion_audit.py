"""Audit ATUS linked samples. All counts unweighted. No model fitting."""
import sys
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from adjusted_unmet_leave import read_core_year, join_adult_covariates, read_module, WAVE_YEARS

root = Path(sys.argv[1])
keys = ['TUCASEID','TULINENO']
cps = root/'atuscps-0325.zip'
if cps.exists():
    fields = keys+['PEEDUCA','PTDTRACE','PEHSPNON','TRATUSR']
    with ZipFile(cps) as z:
        name, = [n for n in z.namelist() if n.lower().endswith('.dat')]
        with z.open(name) as src:
            frames = (t.rename(columns=str.upper) for t in pd.read_csv(src, chunksize=50000,
                      usecols=lambda c:c.upper() in fields))
            dem = pd.concat(t[t.TULINENO.eq(1)] for t in frames)
else:
    print('Combined ATUS-CPS file unavailable. No demographic linkage attempted.')
for wave, years in WAVE_YEARS.items():
    v = read_module(root,'resp',wave)
    d = join_adult_covariates(v[v.LUPAID.isin([1,2])],root,years=years)
    fields = ['TUCASEID','TUMONTH','TEERNHRY','TRERNWA','TRMJOCC1','TRMJIND1']
    extra = pd.concat([read_core_year(root,y,'resp',fields).assign(year=y) for y in years])
    d = d.merge(extra,how='left',on='TUCASEID',validate='1:1')
    assert len(d)=={'1718':9873,'2425':6478}[wave] and d.year.notna().all()
    print(wave,len(d))
    print(pd.crosstab(d.year,d.TUMONTH).to_string())
    for c in ['LUJF_10','TEERNHRY','LEJF_11','TRMJOCC1','TRMJIND1']:
        print(c,d[c].value_counts(dropna=False).sort_index().to_dict())
    d['event'] = d.LENOLV.eq(1)
    d['illness'] = d.event & d.LRNL1OIL.eq(1)
    d['paid'] = d.LUPAID.eq(1)
    d['flex'] = d.LEJF_1.eq(1)
    d['home'] = d.LUJF_10.eq(1)
    d['complete'] = (d.TEERNHRY.isin([1,2]) & d.TRERNWA.gt(0) & d.TRMJOCC1.between(1,10)
                     & d.TRMJIND1.between(1,13) & d.LRSCHEDULE.between(1,7))
    d['common_months'] = ~d.TUMONTH.isin([9,10,11])
    if cps.exists():
        d = d.merge(dem,on=keys,how='left',validate='1:1',indicator=True)
        print('Linkage',d._merge.value_counts().to_dict())
        for k in ['PEEDUCA','PTDTRACE','PEHSPNON','TRATUSR']:
            if k in d:
                print(k,d[k].value_counts(dropna=False).sort_index().to_dict())
        d['demographics'] = d.PEEDUCA.between(31,46) & d.PTDTRACE.between(1,26) & d.PEHSPNON.isin([1,2])
        print('Valid CPS fields',d.demographics.sum())
        d['complete'] &= d.demographics
    print('Common months n, events',d.common_months.sum(),sum(d.common_months & d.event))
    valid = d[d.LUJF_10.isin([1,2])].copy()
    valid['complete_events'] = valid.complete & valid.event
    print(valid.groupby(['paid','flex','home']).agg(n=('event','size'),events=('event','sum'),
        illness=('illness','sum'),complete=('complete','sum'),complete_events=('complete_events','sum')).to_string())
    print('Valid home, complete',len(valid),valid.complete.sum())
