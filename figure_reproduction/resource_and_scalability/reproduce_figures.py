import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
OUT=Path('generated');OUT.mkdir(exist_ok=True)
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
D=Path('data'); a=pd.read_csv(D/'E10_summary.csv'); b=pd.read_csv(D/'E10_paired.csv'); c=pd.read_csv(D/'E11_summary.csv'); t=pd.read_csv(D/'timing_summary.csv')
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
sc=['low_noise','biased_optimism','high_noise','severe_shift']; names=['Low noise','Optimism','High noise','Severe pessimism']; marks=['o','s','^','D']; colors=['#0072B2','#009E73','#E69F00','#CC79A7']
f,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for s,n,m,col in zip(sc,names,marks,colors):
 q=a.query('scenario==@s and alpha==18 and policy=="constant"').sort_values('rho'); ax[0,0].plot(q.rho,100*q.utility,marker=m,color=col,label=n); ax[1,0].plot(q.rho,q.travel,marker=m,color=col)
 q=b.query('scenario==@s and alpha==18 and policy=="constant" and contrast=="alpha minus zero" and metric=="gap"').sort_values('rho'); ax[0,1].errorbar(q.rho,100*q['mean'],yerr=100*np.array([q['mean']-q.lo,q.hi-q['mean']]),marker=m,color=col,capsize=3)
ax[1,0].axhline(a.query('alpha==18 and policy=="constant"').perfect_travel.iloc[0],ls='--',color='black',label='Perfect information'); ax[1,0].legend(loc='best'); ax[0,0].legend(ncol=2); ax[0,1].axhline(0,color='gray',lw=.8)
for z,lab,ttl in zip([ax[0,0],ax[0,1],ax[1,0]],['Safe utility (%)','Gap increase (pp)','Travel energy (synthetic units)'],['(A) Mission utility','(B) Travel-cost amplification','(C) Travel expenditure']): z.set(xlabel='Error correlation, ρ',ylabel=lab,title=ttl,xticks=[0,.5,.9]); z.grid(alpha=.2)
q=b.query('alpha==18 and contrast=="travel_aware minus constant" and metric=="switches"');
for i,(s,n,col) in enumerate(zip(sc,names,colors)):
 r=q[q.scenario==s].sort_values('rho'); x=np.arange(3)+(i-1.5)*.17; ax[1,1].errorbar(x,r['mean'],yerr=np.array([r['mean']-r.lo,r.hi-r['mean']]),fmt=marks[i],color=col,capsize=3)
ax[1,1].axhline(0,color='gray',lw=.8);ax[1,1].set(xticks=range(3),xticklabels=['0','0.5','0.9'],xlabel='Error correlation, ρ',ylabel='Switches: travel-aware − constant',title='(D) Reassignment penalty contrast');ax[1,1].grid(alpha=.2)
f.savefig(OUT/'E10_Temporal_Resource.pdf');plt.close(f)
f,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained'); r=c.query('resource and p==1.4 and profile=="reference"');
for s,n,m,col in zip(['low','optimism','high','severe'],names,marks,colors):
 q=r.query('n==k and scenario==@s').sort_values('n');ax[0,0].plot(q.n,100*q.utility,marker=m,color=col,label=n)
ax[0,0].legend(ncol=2);ax[0,0].set(xticks=[5,10,20],xlabel='UAVs (= tasks)',ylabel='Safe utility (%)',title='(A) Balanced systems',ylim=(0,100))
q=r.query('scenario=="high"').sort_values(['n','k']); labels=[f'{n}:{k}' for n,k in zip(q.n,q.k)];x=np.arange(len(q));ax[0,1].bar(x,100*q.utility,label='Demand-normalized');ax[0,1].scatter(x,100*q.capacity_utility,color='black',marker='D',s=20,label='Capacity-normalized');ax[0,1].set(xticks=x,xticklabels=labels,ylabel='Safe utility (%)',title='(B) UAV-to-task configurations',ylim=(0,100));ax[0,1].legend()
for i,(profile,col) in enumerate(zip(['reference','heterogeneous'],colors)):
 q=c.query('resource and p==1.4 and scenario=="high" and n==20 and profile==@profile').sort_values('k');ax[1,0].bar(np.arange(3)+(i-.5)*.35,100*q.utility,width=.35,label=profile.capitalize(),color=col)
ax[1,0].set(xticks=range(3),xticklabels=['20:10','20:20','20:40'],ylabel='Safe utility (%)',title='(C) Joint heterogeneity profile',ylim=(0,100));ax[1,0].legend()
for res,col in zip([False,True],colors):
 q=t[t.resource==res].sort_values(['n','k']);ax[1,1].plot(x,q.median_ms,marker='o',color=col,label='Resource '+('on' if res else 'off'));ax[1,1].plot(x,q.p95_ms,marker='.',ls='--',color=col)
ax[1,1].set(xticks=x,xticklabels=labels,ylabel='Allocation latency (ms)',title='(D) Median (solid) and P95 (dashed)');ax[1,1].legend();
for z in ax.flat:z.grid(axis='y',alpha=.2)
f.savefig(OUT/'E11_Scalability.pdf');plt.close(f)

