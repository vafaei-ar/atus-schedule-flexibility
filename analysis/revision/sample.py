from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adjusted_unmet_leave import *
root=Path(sys.argv[1])
rows=[]
for wave,years in WAVE_YEARS.items():
 v=read_module(root,'resp',wave)
 d=join_adult_covariates(v[v.LUPAID.isin([1,2])&v.LUJF_10.isin([1,2])],root,True,years)
 core=pd.concat([read_core_year(root,y,'resp',['TUCASEID','TEERNHRY','TRERNWA']) for y in years])
 d=d.merge(core,on='TUCASEID',validate='1:1').query('TRERNWA > 0 and TEERNHRY in [1,2]')
 assert len(d)=={'1718':9832,'2425':6457}[wave]
 for (paid,flex),g in d.groupby(['LUPAID','LEJF_1']):
  w=g.LUFINLWGT
  vals=[100*g.LENOLV.eq(1),g.TEAGE,100*g.TESEX.eq(2),100*g.TRDPFTPT.eq(1),100*g.government,100*g.children,100*g.LUJF_10.eq(1),100*g.TEERNHRY.eq(1)]
  rows.append([wave,paid,flex,len(g),g.LENOLV.eq(1).sum(),*(np.average(v,weights=w) for v in vals)])
pd.DataFrame(rows,columns=['wave','paid','flex','Workers, n','Unmet need, n','Unmet need, %','Age, years','Female, %','Full-time, %','Public sector, %','Child at home, %','Can work at home, %','Hourly pay, %']).to_csv('sample.csv',index=False)
