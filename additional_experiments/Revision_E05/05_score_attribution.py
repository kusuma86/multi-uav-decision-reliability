"""E05: matched-world score attribution; original model, explicit lexicographic tie rule."""
from pathlib import Path
import itertools as it
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent
# Load original definitions only, without executing experiment cells.
src=(P/'original_audit.py').read_text(); start=src.index('def make_world'); end=src.index('METRICS=')
T=80; N_UAV=N_TASK=5; REQ=np.array([78.,67.,55.,43.,32.]); VALUE=np.array([10.,8.,6.,4.,2.])
exec(src[start:end])
# Enumerate all feasible partial one-to-one assignments (dummy = -1).
A=np.array([a for a in it.product(range(-1,5),repeat=5) if len([i for i in a if i>=0])==len(set(i for i in a if i>=0))]); mask=A>=0; idx=np.maximum(A,0); J=np.arange(5); taskset=mask @ (2**J); uavset=((2**idx)*mask).sum(1)
# Exact primary scores in thousandths of a score unit, except continuous capability.
# Sum capability in UAV index order to avoid pairing-dependent floating-point rounding.
U=((uavset[:,None] & (2**J))>0).astype(float); base=mask@VALUE

def choose(obs,prev,p):
 eligible=np.all(~mask | (obs[idx]>=REQ),axis=1)
 score=base+.001*(U@obs)-p*((A!=prev)&mask&(prev>=0)).sum(1)
 score[~eligible]=-np.inf
 # np.argmax returns first maximum, lexicographic order; tolerance handles roundoff only.
 def best(s):return np.flatnonzero(s>=s.max()-1e-10)[0]
 return best(score),best(score+10*mask[:,0])

def compare(a,b):
 return [a!=b,taskset[a]!=taskset[b],uavset[a]!=uavset[b],a!=b and taskset[a]==taskset[b] and uavset[a]==uavset[b]]
rows=[]
for si,(name,sd,bias) in enumerate([('low_noise',5,0),('moderate_noise',12,0),('high_noise',22,0),('moderate_pessimistic_shift',18,-13),('severe_shift',22,-20),('biased_optimism',12,12),('very_high_noise',30,0)]):
 for rep in range(60):
  seed=20261025+5000000+si*10000+rep; cap,obs,sigma=make_world(seed,sd,bias)
  for p in [0,1.4]:
   prev=np.full((2,5),-1); counts=np.zeros(4); direct=np.zeros((2,4)); util=np.zeros(2); crit=np.zeros(2); unsafe=np.zeros(2); defer=np.zeros(2); switches=np.zeros(2)
   for t in range(T):
    a=choose(obs[t],prev[0],p); b=choose(obs[t],prev[1],p); direct[0]+=compare(*a);direct[1]+=compare(*b); x,y=a[0],b[1]; counts+=compare(x,y)
    for k,h in enumerate([x,y]):
     cur=A[h]; assigned=cur>=0; safe=assigned & (cap[t,np.maximum(cur,0)]>=REQ); util[k]+=VALUE[safe].sum();crit[k]+=safe[0];unsafe[k]+=(assigned&~safe).sum();defer[k]+=(~assigned).sum();switches[k]+=((cur!=prev[k])&assigned&(prev[k]>=0)).sum();prev[k]=cur
   r=dict(scenario=name,rep=rep,seed=seed,penalty=p)
   for j,n in enumerate(['assignment','task_set','uav_set','pairing_only']):r['trajectory_'+n]=counts[j]/T;r['direct_'+n]=direct[0,j]/T;r['direct_bonus_history_'+n]=direct[1,j]/T
   for n,v,d in [('utility',util,T*VALUE.sum()),('critical',crit,T),('unsafe',unsafe,T*5),('deferral',defer,T*5),('switches',switches,1)]:r[n+'_no_bonus']=v[0]/d;r[n+'_bonus']=v[1]/d;r[n+'_delta']=(v[1]-v[0])/d
   rows.append(r)
df=pd.DataFrame(rows);df.to_csv(P/'runs.csv',index=False)
assert len(df)==840 and (df.direct_pairing_only==0).all() and (df.direct_bonus_history_pairing_only==0).all()
cols=[c for c in df if c not in ['scenario','rep','seed','penalty']];df.groupby(['scenario','penalty'])[cols].mean().to_csv(P/'summary.csv')
rng=np.random.default_rng(20261025+5100000); out=[]
for (s,p),g in df.groupby(['scenario','penalty']):
 ix=rng.integers(0,len(g),(2000,len(g)))
 for c in cols:
  v=g[c].to_numpy();lo,hi=np.quantile(v[ix].mean(1),[.025,.975]);out.append(dict(scenario=s,penalty=p,metric=c,mean=v.mean(),ci_low=lo,ci_high=hi))
pd.DataFrame(out).to_csv(P/'bootstrap.csv',index=False)
print(df.groupby('penalty')[['direct_assignment','direct_task_set','direct_pairing_only','trajectory_assignment','trajectory_pairing_only','utility_delta','critical_delta']].mean().to_string())
