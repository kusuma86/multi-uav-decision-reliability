import numpy as np,pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parent.parent
for n,keys in [(5,['scenario','penalty']),(6,['sd','rho','policy']),(7,['bias','rule','margin']),(8,['scenario','alpha','policy','mode']),(9,['layout','scenario','policy','alpha'])]:
 p=root/f'Revision_E{n:02}'; d=pd.read_csv(p/'runs.csv'); s=pd.read_csv(p/'summary.csv'); g=d.groupby(keys); a=g.mean(numeric_only=True).reset_index(); cols=[c for c in s if c in a and c not in keys]; z=s.merge(a,on=keys,suffixes=('_old','_new')); err=max(abs(z[c+'_old']-z[c+'_new']).max() for c in cols); assert len(z)==len(s)==len(g) and (g.size()==60).all() and not d.duplicated(keys+['rep']).any() and err<1e-9; print(n,len(d),len(g),g.size().min(),g.size().max(),d.duplicated(keys+['rep']).sum(),err)
 if n>=8:
  assert abs(d.travel+d.execution+5*d.final_battery-600).max()<1e-7 and d.perfect_unsafe.max()==0 and abs(d.gap-d.perfect_utility+d.utility).max()<1e-9
  print('energy residual',abs(d.travel+d.execution+5*d.final_battery-600).max(),'PI',d.perfect_unsafe.max(),'gap residual',abs(d.gap-d.perfect_utility+d.utility).max())
for n in range(6,10):
 d=pd.read_csv(root/f'Revision_E{n:02}/runs.csv'); q=pd.read_csv(root/f'Revision_E{n:02}/paired.csv'); err=0; outside=0
 for r in q.itertuples(index=False):
  if n==6:
   g=d[(d.sd==r.sd)&(d.rho==r.rho)];a=g[g.policy==r.target];b=g[g.policy==r.reference]
  elif n==7:
   g=d[d.rule==r.rule];a=g[(g.bias==r.bias)&(g.margin==r.margin)]
   b=g[(g.bias==-r.bias)&(g.margin==r.margin)] if r.kind=='positive_minus_negative' else d[(d.rule=='nominal')&(d.bias==r.bias)&(d.margin==r.margin)] if r.kind=='rule_minus_nominal' else g[(g.bias==r.bias)&(g.margin==0)]
  elif n==8:
   g=d[d.scenario==r.scenario]; parts=r.contrast.split();a=g[(g.alpha==r.alpha)&(g.policy==parts[0])];b=g[(g.alpha==r.alpha)&(g.policy==parts[-1])] if len(parts)==3 else g[(g.alpha==18)&(g.policy==parts[0])];a=a[a['mode']==(parts[1] if len(parts)>3 else 'coupled')];b=b[b['mode']=='coupled']
  else:
   g=d[d.scenario==r.scenario];a=g[(g.layout==r.layout)&(g.policy==r.policy)&(g.alpha==r.alpha)];b=g[(g.layout==r.layout)&(g.policy==r.policy)&(g.alpha==0)] if r.contrast=='18 minus 0' else g[(g.layout==r.layout)&(g.policy=='baseline')&(g.alpha==r.alpha)] if r.contrast=='switching minus baseline' else g[(g.layout=='original')&(g.policy==r.policy)&(g.alpha==r.alpha)]
  a=a.sort_values('rep');b=b.sort_values('rep');assert len(a)==len(b)==60 and np.array_equal(a.seed,b.seed);v=a[r.metric].to_numpy()-b[r.metric].to_numpy();err=max(err,abs(v.mean()-r.mean));outside+=int(r.lo>r.mean+1e-10 or r.hi<r.mean-1e-10)
 assert err<1e-9 and outside==0
 print('paired',n,len(q),'mean residual',err,'CI excludes mean',outside)
