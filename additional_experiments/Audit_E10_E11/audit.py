from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent.parent
for e,keys,seed in [(10,['scenario','rho','alpha','policy'],30261025),(11,['n','k','profile','resource','p','scenario'],31261025)]:
 p=P/f'Revision_E{e}'; d=pd.read_csv(p/'runs.csv'); s=pd.read_csv(p/'summary.csv'); b=pd.read_csv(p/'paired.csv'); metrics=list(s.columns[len(keys):]); assert not d.duplicated(keys+['rep']).any(); assert (d.groupby(keys).size()==60).all(); assert (d.seed==seed+d.rep).all(); x=d.groupby(keys)[metrics].mean().sort_index(); y=s.set_index(keys).sort_index(); err=np.max(np.abs(x-y).to_numpy()); assert err<1e-9
 assert (d.perfect_unsafe==0).all(); assert np.allclose(d.gap,d.perfect_utility-d.utility); assert ((d.unsafe+d.deferral)<=1+1e-12).all(); assert ((d.utility>=0)&(d.utility<=1)).all()
 ix=np.random.default_rng(seed+(1 if e==10 else 1000)).integers(0,60,(2000,60)); groups={k:g.sort_values('rep') for k,g in d.groupby(keys)}; errors=[]
 for r in b.itertuples(index=False):
  if e==10:
   k=(r.scenario,r.rho,r.alpha,r.policy); k0=(r.scenario,r.rho,0,r.policy) if r.contrast=='alpha minus zero' else (r.scenario,r.rho,r.alpha,r.contrast.split(' minus ')[1]);
  else: k=(r.n,r.k,r.profile,r.resource,1.4,r.scenario); k0=(r.n,r.k,r.profile,r.resource,0.,r.scenario)
  a=groups[k]; z=groups[k0]; assert np.array_equal(a.seed,z.seed); delta=a[r.metric].to_numpy()-z[r.metric].to_numpy(); lo,hi=np.quantile(delta[ix].mean(1),[.025,.975]); errors.append(max(abs(delta.mean()-r.mean),abs(lo-r.lo),abs(hi-r.hi)))
 assert max(errors)<1e-9
 print(e,'rows',len(d),'conditions',len(s),'summary max error',err,'bootstrap rows',len(b),'max error',max(errors))
 if e==10:
  for prefix in ['', 'perfect_']:
   residual=600-5*d[prefix+'final_battery']-d[prefix+'travel']-d[prefix+'execution']; assert abs(residual).max()<1e-7; print(prefix,'energy residual',abs(residual).max())
  q=b[(b.contrast=='alpha minus zero')&(b.alpha==18)&(b.metric=='gap')]; print('positive gap CI',sum(q.lo>0),len(q));
 else:
  assert (d.capacity_utility<=1+1e-12).all(); assert np.allclose(d.switch_rate,100*d.switches/(80*d.k)); print('positive mean gaps',sum(s.gap>0));
  for resource in [False,True]:
   q=b[b.resource==resource]; print(resource,'switch reduction',sum((q.metric=='switch_rate')&(q.hi<0)),'utility gain',sum((q.metric=='utility')&(q.lo>0)),'utility loss',sum((q.metric=='utility')&(q.hi<0)))
  t=pd.read_csv(p/'timing.csv'); ts=pd.read_csv(p/'timing_summary.csv'); k=['n','k','resource']; assert (t.groupby(k).size()==800).all(); assert not t.duplicated(k+['rep','step']).any(); assert (t.allocation_ms>=t.solver_ms).all(); a=t.groupby(k).agg(mean_ms=('allocation_ms','mean'),median_ms=('allocation_ms','median'),p95_ms=('allocation_ms',lambda x:x.quantile(.95)),solver_mean_ms=('solver_ms','mean'),world_seconds=('world_seconds','mean')); err=np.max(abs(a-ts.set_index(k)).to_numpy()); assert err<1e-9; print('timing rows',len(t),'max error',err)
print('PASS')
