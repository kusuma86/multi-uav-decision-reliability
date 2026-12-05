from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent
T=80; N_UAV=N_TASK=5; REQ=np.array([78.,67.,55.,43.,32.]); VALUE=np.array([10.,8.,6.,4.,2.])
src=(P/'original_audit.py').read_text();exec(src[src.index('def make_world'):src.index('METRICS=')])
def world(seed,sd,rho):
 rng=np.random.default_rng(seed); cap=np.empty((T,5));cap[0]=rng.uniform(68,97,5);onset=rng.integers(12,52,5);rate=rng.uniform(.35,1.2,5)
 for t in range(1,T):cap[t]=np.clip(cap[t-1]+rng.normal(0,.65,5)-(t>=onset)*rate,0,100)
 z=rng.normal(0,sd,cap.shape);e=z.copy()
 for t in range(1,T):e[t]=rho*e[t-1]+np.sqrt(1-rho*rho)*z[t]
 return cap,np.clip(cap+e,0,100),e

def run(cap,obs,p):
 truth=cap[:,:,None]>=REQ;pred=obs[:,:,None]>=REQ;prev=np.full(5,-1);a=[]
 for t in range(T):
  curr=allocate(obs[t],np.zeros(5),prev,0,p,0);a.append(curr);prev=curr
 a=np.array(a);assigned=a>=0;safe=assigned & (np.take_along_axis(cap,np.maximum(a,0),axis=1)>=REQ)
 # Follow previously assigned, truly feasible pairs at a downward crossing; count consecutive retained unsafe steps until recovery, release, or horizon.
 lengths=[]; detect=[]; cens=0
 for t,j in zip(*np.where(safe[:-1] & (np.take_along_axis(cap[1:],np.maximum(a[:-1],0),axis=1)<REQ))):
  i=a[t,j]; k=t+1
  while k<T and not truth[k,i,j] and a[k,j]==i:k+=1
  lengths.append(k-t-1);cens+=int(k==T)
  k=t+1
  while k<T and not truth[k,i,j] and pred[k,i,j]:k+=1
  detect.append(k-t-1)
 return dict(utility=(safe*VALUE).sum()/(T*VALUE.sum()),unsafe=(assigned&~safe).mean(),deferral=(~assigned).mean(),critical=safe[:,0].mean(),switches=((a[1:]!=a[:-1])&assigned[1:]&assigned[:-1]).sum(),mae=np.abs(obs-cap).mean(),eligibility_transitions=(pred[1:]!=pred[:-1]).sum(),far=(pred&~truth).sum()/max(1,(~truth).sum()),frr=(~pred&truth).sum()/max(1,truth.sum()),crossings=len(lengths),retained_unsafe_steps=sum(lengths),eligible_after_crossing_steps=sum(detect),censored=cens)
rows=[]
for sd in [5,12,22]:
 for rep in range(60):
  seed=20261025+6000000+rep
  for rho in [0,.5,.9]:
   cap,raw,e=world(seed,sd,rho)
   if rho==0:
    c,o,_=make_world(seed,sd,0);assert np.array_equal(c,cap) and np.array_equal(o,raw)
   ema=raw.copy()
   for t in range(1,T):ema[t]=.5*raw[t]+.5*ema[t-1]
   for name,obs,p in [('raw',raw,0),('switch',raw,1.4),('ema',ema,0),('both',ema,1.4)]:
    rows.append(dict(sd=sd,rep=rep,seed=seed,rho=rho,policy=name,**run(cap,obs,p)))
df=pd.DataFrame(rows);assert len(df)==2160;df.to_csv(P/'runs.csv',index=False)
metrics=list(df.columns[5:]);df.groupby(['sd','rho','policy'])[metrics].mean().to_csv(P/'summary.csv')
rng=np.random.default_rng(20261025+6100000);out=[]
for (sd,rho),g in df.groupby(['sd','rho']):
 for target,ref in [('switch','raw'),('ema','raw'),('both','raw'),('both','ema'),('both','switch')]:
  a=g[g.policy==target].sort_values('rep');b=g[g.policy==ref].sort_values('rep');assert np.array_equal(a.seed,b.seed);ix=rng.integers(0,60,(2000,60))
  for m in metrics:
   d=a[m].to_numpy()-b[m].to_numpy();lo,hi=np.quantile(d[ix].mean(1),[.025,.975]);out.append(dict(sd=sd,rho=rho,target=target,reference=ref,metric=m,mean=d.mean(),lo=lo,hi=hi))
pd.DataFrame(out).to_csv(P/'paired.csv',index=False)
print(df.groupby(['sd','rho','policy'])[['utility','unsafe','switches','mae','eligibility_transitions']].mean().round(4).to_string())
