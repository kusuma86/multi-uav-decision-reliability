from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent
T=80;N_UAV=N_TASK=5;REQ=np.array([78.,67.,55.,43.,32.]);VALUE=np.array([10.,8.,6.,4.,2.])
src=(P/'original_audit.py').read_text();exec(src[src.index('def make_world'):src.index('METRICS=')])
rows=[]
for rep in range(60):
 seed=20261025+7000000+rep
 ref=make_world(seed,12,0)[0]
 for bias in [-20,-12,0,12,20]:
  cap,obs,_=make_world(seed,12,bias);assert np.array_equal(cap,ref)
  truth=cap[:,:,None]>=REQ;cache={}
  for rule,u in [('original',12 if bias==0 else 6),('nominal',12),('underestimated',6)]:
   for m in [0,.25,.5,1,1.645,2]:
    k=m*u
    if k not in cache:
     pred=obs[:,:,None]-k>=REQ
     d=simulate((cap,obs,np.full_like(obs,u)),m,0,0)
     cache[k]=dict(**d,far=(pred&~truth).sum()/(~truth).sum(),frr=(~pred&truth).sum()/truth.sum(),realized_bias=(obs-cap).mean(),mae=np.abs(obs-cap).mean())
    rows.append(dict(rep=rep,seed=seed,bias=bias,rule=rule,margin=m,effective_margin=k,**cache[k]))
df=pd.DataFrame(rows);assert len(df)==5400;df.to_csv(P/'runs.csv',index=False)
metrics=list(df.columns[6:]);df.groupby(['bias','rule','margin'])[metrics].mean().to_csv(P/'summary.csv')
rng=np.random.default_rng(20261025+7100000);out=[]
def compare(a,b,kind,**kw):
 a=a.sort_values('rep');b=b.sort_values('rep');assert np.array_equal(a.seed,b.seed);ix=rng.integers(0,60,(2000,60))
 for metric in metrics:
  d=a[metric].to_numpy()-b[metric].to_numpy();lo,hi=np.quantile(d[ix].mean(1),[.025,.975]);out.append(dict(kind=kind,**kw,metric=metric,mean=d.mean(),lo=lo,hi=hi))
for (rule,m),g in df.groupby(['rule','margin']):
 for b in [12,20]:compare(g[g.bias==b],g[g.bias==-b],'positive_minus_negative',rule=rule,margin=m,bias=b)
for (b,m),g in df.groupby(['bias','margin']):
 for r in ['original','underestimated']:compare(g[g.rule==r],g[g.rule=='nominal'],'rule_minus_nominal',rule=r,margin=m,bias=b)
for (b,r),g in df.groupby(['bias','rule']):
 for m in [.25,.5,1,1.645,2]:compare(g[g.margin==m],g[g.margin==0],'margin_minus_zero',rule=r,margin=m,bias=b)
pd.DataFrame(out).to_csv(P/'paired.csv',index=False)
print(df[(df.rule=='nominal') & df.margin.isin([0,1])].groupby(['bias','margin'])[metrics].mean().round(4).to_string())
