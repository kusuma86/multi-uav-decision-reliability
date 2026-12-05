from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent.parent;p=root/'Revision_E05'
src=(p/'05_score_attribution.py').read_text().split('rows=[]')[0].replace('P=Path(__file__).resolve().parent','P=p').replace('def choose(obs,prev,p):','def choose(obs,prev,p,eff):').replace('obs[idx]>=REQ','eff[idx]>=REQ');exec(src)
from concurrent.futures import ProcessPoolExecutor
scenarios=[('low_noise',5,0),('moderate_noise',12,0),('high_noise',22,0),('moderate_pessimistic_shift',18,-13),('severe_shift',22,-20),('biased_optimism',12,12),('very_high_noise',30,0)]
def job(k):
 si,rep=divmod(k,60);name,sd,bias=scenarios[si];seed=25261025+si*10000+rep;cap,obs,sigma=make_world(seed,sd,bias);rows=[]
 for m in [0,.25]:
  for pen in [0,1.4]:
   prev=np.full((2,2,5),-1);diff=np.zeros((2,4));u=np.zeros((2,2));c=u.copy();direct=0;fail=0
   for t in range(T):
    for s in range(2):
     for b in range(2):
      h=prev[s,b];x=choose(obs[t],h,pen,obs[t]-m*sigma[t]); opt=A[x[b]]
      if s==0:cur=opt;direct+=x[0]!=x[1]
      else:
       cur=allocate(obs[t],sigma[t],h,m,pen,b*10)
       def val(a):
        j=np.flatnonzero(a>=0);i=a[j];return VALUE[j].sum()+b*10*(a[0]>=0)+.001*obs[t,i].sum()-pen*((h[j]>=0)&(h[j]!=i)).sum()
       fail+=abs(val(cur)-val(opt))>1e-8
      safe=(cur>=0)&(cap[t,np.maximum(cur,0)]>=REQ);u[s,b]+=VALUE[safe].sum();c[s,b]+=safe[0];prev[s,b]=cur
     a,b=prev[s];ts=np.array_equal(a>=0,b>=0);us=set(a[a>=0])==set(b[b>=0]);ch=not np.array_equal(a,b);diff[s]+=[ch,not ts,not us,ch and ts and us]
   for s in range(2):rows.append(dict(scenario=name,rep=rep,seed=seed,margin=m,penalty=pen,solver=['lex','hungarian'][s],assignment=diff[s,0],task_set=diff[s,1],uav_set=diff[s,2],pairing_only=diff[s,3],utility_delta=(u[s,1]-u[s,0])/2400,critical_delta=(c[s,1]-c[s,0])/80,objective_fail=fail,direct_changes=direct))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=8) as pool: rows=[r for batch in pool.map(job,range(420)) for r in batch]
 df=pd.DataFrame(rows);df.to_csv(root/'Revision_Audit/E05_extended.csv',index=False);print(df.groupby(['margin','penalty','solver']).agg({'assignment':'sum','task_set':'sum','uav_set':'sum','pairing_only':'sum','utility_delta':'mean','critical_delta':'mean','objective_fail':'sum','direct_changes':'sum'}).to_string())
