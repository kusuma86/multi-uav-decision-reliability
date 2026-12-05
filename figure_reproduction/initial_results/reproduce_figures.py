from pathlib import Path
import argparse, zipfile, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path(__file__).parent/'generated'); args=p.parse_args(); args.out.mkdir(exist_ok=True,parents=True)
ROOT=Path(__file__).resolve().parents[2]
def read(exp,name):
    with zipfile.ZipFile(ROOT/'results'/(exp+'.zip')) as r: return pd.read_csv(r.open(name+'.csv'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'figure.facecolor':'white','savefig.facecolor':'white'})
order=['low_noise','moderate_noise','high_noise','moderate_pessimistic_shift','biased_optimism','severe_shift','very_high_noise']
labels=dict(zip(order,['Low noise','Moderate noise','High noise','Moderate pessimistic shift','Biased optimism','Severe pessimistic shift','Very high noise']))
def save(fig,name):
    fig.savefig(args.out/(name+'.pdf'),bbox_inches='tight',pad_inches=.08); plt.close(fig)
def style(ax):
    ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
# Figure 2: paired means and original bootstrap endpoints
D=read('01_initial_factorial','experiment11_paired'); D=D[(D.comparison=='without_margin')&(D.reference=='M0S1C1')&(D.candidate=='M1S1C1')].set_index('scenario').loc[order]; assert len(D)==7
fig,axs=plt.subplots(1,2,figsize=(9.1,3.65),sharey=True,layout='constrained'); y=np.arange(7)
for ax,k,title in zip(axs,['unsafe_per_opportunity','safe_utility_ratio'],['(A) Unsafe assignments','(B) Safe mission utility']):
    m,lo,hi=[D[k+'_'+s].to_numpy()*100 for s in ['delta','lo','hi']]; ax.errorbar(m,y,xerr=[m-lo,hi-m],fmt='o',color='#2166ac',capsize=3,lw=1.3,ms=5); ax.axvline(0,color='.4',ls='--',lw=.9); ax.set_title(title,loc='left',weight='bold'); ax.set_xlabel('Change (pp)'); ax.set_xlim(-4.1,1.25); ax.set_xticks([-4,-3,-2,-1,0,1]); style(ax)
axs[0].set_yticks(y,[labels[s] for s in order]); axs[0].invert_yaxis(); save(fig,'Safety_Utility_Tradeoff')
# Figure 3: same 84 contrasts, 28 per factor
D=read('01_initial_factorial','experiment11_factorial_contrasts'); assert D.groupby('factor').size().eq(28).all(); keys=['unsafe_per_opportunity_delta','safe_utility_ratio_delta','critical_safe_rate_delta']; M=D.groupby('factor')[keys].mean().loc[['M','S','C']]*100; print(M.to_string()); fig,axs=plt.subplots(1,3,figsize=(9.1,3.0),sharey=True,layout='constrained'); y=np.arange(3)
for ax,k,title in zip(axs,keys,['(A) Unsafe\nassignments','(B) Safe mission\nutility','(C) Critical-task\ncompletion']):
    vals=M[k].to_numpy(); ax.barh(y,vals,color=['#385f7d','#669c90','#b78c57'],height=.55); ax.axvline(0,color='.3',lw=.8); ax.set_xlim(-3.15,4.65); ax.set_xticks([-2,0,2,4]); ax.set_title(title,loc='left',weight='bold'); ax.set_xlabel('Change (pp)'); style(ax)
    for j,v in enumerate(vals): ax.text(v+(.12 if v>=0 else -.12),j,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=10)
axs[0].set_yticks(y,['Uncertainty margin','Switching penalty','Critical-task bonus']); axs[0].invert_yaxis(); save(fig,'Factorial_Ablation')
# Figure 4: original scenario-level means, combined policy
order4=['low_noise','moderate_noise','high_noise','very_high_noise','biased_optimism','moderate_pessimistic_shift','severe_shift']; D=read('02_decision_reliability_audit','decision_reliability_summary'); D=D[D.policy=='M1S1C1'].set_index('scenario').loc[order4]; assert len(D)==7
fig,axs=plt.subplots(1,2,figsize=(9.1,4.25),sharey=True,layout='constrained'); y=np.arange(7)
for ax,cols,names,title in zip(axs,[['eligibility_fpr','eligibility_fnr'],['unsafe_per_opportunity','missed_feasible_task_rate']],[['False acceptance','False rejection'],['Unsafe assignments','Missed feasible tasks']],['(A) Eligibility errors','(B) Allocation outcomes']):
    for col,name,marker,color in zip(cols,names,['o','s'],['#2166ac','#d97706']): ax.plot(D[col].to_numpy()*100,y,marker=marker,ms=5,lw=1.3,color=color,label=name)
    ax.set_title(title,loc='left',weight='bold'); ax.set_xlabel('Mean rate (%)'); ax.set_xlim(0,50); ax.set_xticks([0,10,20,30,40,50]); style(ax); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,ncol=1)
axs[0].set_yticks(y,[labels[s] for s in order4]); axs[0].invert_yaxis(); save(fig,'Decision_Level_Errors')
