"""Reconstruction from manuscript protocol, not recovered original drivers."""
from pathlib import Path
import argparse, zipfile, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def load(name,stop):
    s=(ROOT/'experiments'/name).read_text(); ns={}; exec(s[:s.index('OUT=')]+s[s.index('def make_world'):s.index(stop)],ns); return ns

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'generated/original_sensitivities');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    n=load('01_initial_factorial.py','METRICS='); orig=n['allocate']; rows=[]
    for cohort,scenarios,reps,offset in [('replication',n['SCENARIOS'],60,900000),('robustness',n['ROBUST_SCENARIOS'],40,1800000)]:
        for si,(scenario,(sd,bias)) in enumerate(scenarios.items()):
            for rep in range(reps):
                seed=n['SEED']+offset+10000*si+rep; w=n['make_world'](seed,sd,bias)
                for mode in ['default','randomized']:
                    for penalty in [0.,1.4]:
                        rng=np.random.default_rng(np.random.SeedSequence([seed,20261205]))
                        def random_allocate(score,sigma,previous,margin,penalty,bonus):
                            eligible=(score-margin*sigma)[:,None]>=n['REQ'][None,:]
                            v=n['VALUE'].copy();v[0]+=bonus
                            u=np.where(eligible,v[None,:]+.001*score[:,None]+rng.uniform(0,1e-3,eligible.shape),-1e5)
                            if penalty:
                                for j in range(n['N_TASK']):
                                    if previous[j]>=0:u[:,j]-=np.where(np.arange(n['N_UAV'])==previous[j],0,penalty)
                            rr,cc=n['linear_sum_assignment'](-np.vstack([u,np.zeros((n['N_TASK'],n['N_TASK']))])); out=np.full(n['N_TASK'],-1,int)
                            for i,j in zip(rr,cc):
                                if i<n['N_UAV'] and eligible[i,j]:out[j]=i
                            return out
                        n['allocate']=orig if mode=='default' else random_allocate
                        rows.append(dict(cohort=cohort,scenario=scenario,rep=rep,seed=seed,mode=mode,penalty=penalty,**n['simulate'](w,0,penalty,10)))
    df=pd.DataFrame(rows); assert len(df)==1440
    with zipfile.ZipFile(ROOT/'results/01_initial_factorial.zip') as z:
        archived=pd.read_csv(z.open('experiment11_runs.csv'))
    check=df[df['mode']=='default'].assign(policy=lambda x:np.where(x.penalty==0,'M0S0C1','M0S1C1')).merge(archived,on=['cohort','scenario','rep','policy'],validate='one_to_one')
    assert len(check)==720
    for metric in ['safe_utility_ratio','unsafe_per_opportunity','deferral_rate','critical_safe_rate','switches']:
        assert np.allclose(check[metric+'_x'],check[metric+'_y'],atol=1e-12,rtol=0)
    print('PASS: 720 default-solver records match archived factorial data')
    df.to_csv(a.out/'tie_breaking_runs.csv',index=False)
    metrics=['safe_utility_ratio','unsafe_per_opportunity','deferral_rate','critical_safe_rate','switches']; wide=df.pivot(index=['cohort','scenario','rep','seed','mode'],columns='penalty',values=metrics); d=wide.xs(1.4,level=1,axis=1)-wide.xs(0.,level=1,axis=1);d=d.reset_index();d.to_csv(a.out/'tie_breaking_paired.csv',index=False);s=d.groupby(['mode','scenario'])[metrics].mean().reset_index();s.to_csv(a.out/'tie_breaking_summary.csv',index=False);print('Tie pooled means:',d.groupby('mode')[metrics].mean().to_string());print('Tie equal scenario means:',s.groupby('mode')[metrics].mean().to_string())
    r=load('04_resource_constrained.py','w=make_world'); rows=[]
    for rep in range(r['REPS']):
        seed=r['SEED']+1400000+rep
        for scenario,(sd,bias) in r['SCENARIOS'].items():
            w=r['make_world'](seed,sd,bias)
            for policy,params in r['POLICIES'].items():
                x=r['trace'](w,params);y=r['trace'](w,params,True);assert y['unsafe_per_opportunity']==0
                rows.append(dict(scenario=scenario,rep=rep,seed=seed,policy=policy,utility=x['safe_utility_ratio'],perfect=y['safe_utility_ratio'],gap=y['safe_utility_ratio']-x['safe_utility_ratio']))
    df=pd.DataFrame(rows);assert len(df)==360;assert (df.groupby(['rep','policy']).perfect.nunique()==1).all();df.to_csv(a.out/'common_random_runs.csv',index=False);s=df.groupby(['scenario','policy'])[['utility','perfect','gap']].mean().reset_index();s.to_csv(a.out/'common_random_summary.csv',index=False);print(s.to_string(index=False));w=df[df.policy=='no_margin_stable'].pivot(index='rep',columns='scenario',values='gap');d=(w.high_noise-w.low_noise).to_numpy();rng=np.random.default_rng(20261206);bs=d[rng.integers(0,len(d),(1000,len(d)))].mean(axis=1);ci=np.quantile(bs,[.025,.975]);pd.DataFrame([dict(mean=d.mean(),low=ci[0],high=ci[1])]).to_csv(a.out/'common_random_contrast.csv',index=False);print('High-low gap:',d.mean(),ci)
if __name__=='__main__':main()
