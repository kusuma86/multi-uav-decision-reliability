"""Reconstruct battery sweep and energy decomposition using archived original model.
The original sensitivity driver was not located. No parameters were fitted.
"""
from pathlib import Path
import argparse, zipfile
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).parent/'generated');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
src=(ROOT/'experiments/04_resource_constrained.py').read_text();ns={};exec(src[:src.index('OUT=')]+src[src.index('def make_world'):src.index('w=make_world')],ns)
N,K,T=ns['N'],ns['K'],ns['T']; REQ,VALUE=ns['REQ'],ns['VALUE']; TASK,BASE=ns['TASK_XY'],ns['BASE_XY']; alpha,execution=ns['ENERGY_PER_DISTANCE'],ns['ENERGY_PER_TASK']
def instrument(w,params,perfect,b):
    cap,obs,sigma=w; pos=BASE.copy(); battery=np.full(N,float(b)); previous=np.full(K,-1,int)
    travel=execution_total=utility=0.; moves=second_deferrals=0; first=80
    for t in range(T):
        score=cap[t] if perfect else obs[t]; uncert=np.zeros(N) if perfect else sigma[t]
        chosen,energy=ns['allocate_resource'](score,uncert,previous,pos,battery,*params)
        assigned=chosen>=0; safe=np.zeros(K,bool); safe[assigned]=cap[t,chosen[assigned]]>=REQ[assigned];utility+=VALUE[safe].sum()
        if t>=T//2: second_deferrals+=(~assigned).sum()
        for j in np.flatnonzero(assigned):
            i=chosen[j]; dist=np.linalg.norm(pos[i]-TASK[j]); travel+=alpha*dist;execution_total+=execution;moves+=int(dist>0);battery[i]-=energy[i,j];pos[i]=TASK[j]
        if first==80 and (battery<5).sum()>=3: first=t
        previous=chosen
    assert np.isclose(N*b-battery.sum(),travel+execution_total,atol=1e-7)
    return dict(utility=utility/(T*VALUE.sum()),travel=travel,execution=execution_total,relocations=moves,first_three_below_five=first,second_half_deferral=second_deferrals/(T//2*K))
rows=[];energy_rows=[]
for si,(name,(sd,bias)) in enumerate(ns['SCENARIOS'].items()):
    for rep in range(30):
        seed=ns['SEED']+1400000+10000*si+rep;w=ns['make_world'](seed,sd,bias)
        for b in [120,240,480,1000000]:
            ns['BATTERY_INITIAL']=float(b)
            for pol in ['no_margin_stable','full']:
                pars=ns['POLICIES'][pol];x=ns['trace'](w,pars);y=ns['trace'](w,pars,True);row=dict(scenario=name,rep=rep,seed=seed,battery=b,policy=pol,utility=x['safe_utility_ratio'],perfect=y['safe_utility_ratio'],gap=y['safe_utility_ratio']-x['safe_utility_ratio']);rows.append(row)
                if b==120 and pol=='no_margin_stable':
                    for perfect in [False,True]:
                        z=instrument(w,pars,perfect,b);assert np.isclose(z['utility'],row['perfect' if perfect else 'utility']);energy_rows.append(dict(scenario=name,rep=rep,seed=seed,perfect=perfect,**z))
df=pd.DataFrame(rows);keys=['scenario','battery','policy'];summary=df.groupby(keys)[['utility','perfect','gap']].mean().reset_index();e=pd.DataFrame(energy_rows);es=e.groupby(['scenario','perfect']).agg(travel=('travel','mean'),execution=('execution','mean'),relocations=('relocations','mean'),median_first_three_below_five=('first_three_below_five','median'),second_half_deferral=('second_half_deferral','mean')).reset_index()
with zipfile.ZipFile(ROOT/'results/04_resource_constrained.zip') as z: orig=pd.read_csv(z.open('resource_audit_runs.csv'))
check=df[df.battery==120].merge(orig,on=['scenario','rep','seed','policy']);assert len(check)==240;assert np.allclose(check.utility,check.safe_utility_ratio,atol=1e-12,rtol=0);assert np.allclose(check.perfect,check.perfect_safe_utility_ratio,atol=1e-12,rtol=0)
for name,data in [('runs',df),('summary',summary),('energy_runs',e),('energy_summary',es)]:data.to_csv(args.out/(name+'.csv'),index=False)
print('PASS: all 240 baseline pairs match original archived utilities');print(summary.to_string(index=False));print(es.to_string(index=False))
