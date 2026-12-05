import os
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
OUT=Path('generated');OUT.mkdir(exist_ok=True)
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':8})
D=Path('data')


d=pd.read_csv(D/'E06_paired.csv')
fig,axs=plt.subplots(3,3,figsize=(10,8),sharex=True)
for j,sd in enumerate([5,12,22]):
    for i,(metric,label,scale) in enumerate([('utility','Safe utility (pp)',100),('mae','MAE (capability units)',1),('switches','Switches (count)',1)]):
        ax=axs[i,j]
        for k,(policy,name) in enumerate([('switch','Switching'),('ema','EMA'),('both','Both')]):
            g=d[(d.sd==sd)&(d.target==policy)&(d.reference=='raw')&(d.metric==metric)].sort_values('rho')
            y=g['mean'].to_numpy()*scale
            ax.errorbar(g.rho+(k-1)*.025,y,yerr=[y-g.lo*scale,g.hi*scale-y],marker=['o','s','^'][k],capsize=2,label=name)
        ax.axhline(0,color='0.6',lw=.7); ax.set_xticks([0,.5,.9]); ax.grid(axis='y',alpha=.2)
        if i==0: ax.set_title(f'Noise SD = {sd}')
        if j==0: ax.set_ylabel(label)
        if i==2: ax.set_xlabel('AR(1) correlation')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'E06_Temporal_Correlation.pdf',bbox_inches='tight');plt.close(fig)

d=pd.read_csv(D/'E07_summary.csv');fig,axs=plt.subplots(1,3,figsize=(11,3.5))
g=d[(d.rule=='nominal')&(d.margin==0)].sort_values('bias')
for metric,name in [('far','FAR'),('frr','FRR')]: axs[0].plot(g.bias,100*g[metric],marker='o',label=name)
axs[0].set(xlabel='Prescribed bias',ylabel='Eligibility error (%)',title='(A) Matched bias');axs[0].legend(frameon=False)
for b in [-20,-12,0,12,20]:
    g=d[(d.rule=='nominal')&(d.bias==b)].sort_values('margin');axs[1].plot(g.margin,100*g.safe_utility_ratio,marker='o',label=f'{b:+d}')
axs[1].set(xlabel='Margin coefficient',ylabel='Safe utility (%)',title='(B) Uniform nominal uncertainty');axs[1].legend(title='Bias',frameon=False,ncol=2)
for rule,name in [('nominal','Nominal'),('underestimated','Half nominal')]:
    for b,ls in [(-12,'--'),(12,'-')]:
        g=d[(d.rule==rule)&(d.bias==b)].sort_values('margin');axs[2].plot(g.margin,100*g.safe_utility_ratio,marker='o',ls=ls,label=f'{name}, {b:+d}')
axs[2].set(xlabel='Margin coefficient',ylabel='Safe utility (%)',title='(C) Reporting sensitivity');axs[2].legend(frameon=False,fontsize=7)
for ax in axs: ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'E07_Symmetric_Bias.pdf',bbox_inches='tight');plt.close(fig)

d=pd.read_csv(D/'E08_summary.csv');p=pd.read_csv(D/'E08_paired.csv');fig,axs=plt.subplots(2,2,figsize=(9,6.5))
scenarios=[('low_noise','Low noise'),('high_noise','High noise'),('biased_optimism','Optimism'),('severe_shift','Severe pessimism')]
for s,name in scenarios:
    g=d[(d.scenario==s)&(d.policy=='switching')&(d['mode']=='coupled')].sort_values('alpha');axs[0,0].plot(g.alpha,100*g.gap,marker='o',label=name)
    h=d[(d.scenario==s)&(d.policy=='switching')&((d['mode']=='fixed_score')|(d.alpha==18))].sort_values('alpha');axs[0,1].plot(h.alpha,100*h.gap,marker='o',label=name)
    for ax,metric,scale in [(axs[1,0],'utility',100),(axs[1,1],'travel',1)]:
        g=p[(p.scenario==s)&(p.contrast=='switching minus baseline')&(p.metric==metric)].sort_values('alpha');y=g['mean'].to_numpy()*scale;ax.errorbar(g.alpha,y,yerr=[y-g.lo*scale,g.hi*scale-y],marker='o',capsize=2,label=name)
for ax,title,ylabel in zip(axs.flat,['(A) Coupled travel cost','(B) Fixed-score diagnostic','(C) Switching-only contrast','(D) Switching-only contrast'],['PI utility gap (pp)','PI utility gap (pp)','Safe utility difference (pp)','Travel energy difference (units)']):
    ax.set(title=title,xlabel='Travel-energy coefficient',ylabel=ylabel);ax.set_xticks([0,4.5,9,18,36]);ax.grid(axis='y',alpha=.2)
for ax in axs[1]: ax.axhline(0,color='0.5',lw=.7)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False);fig.tight_layout(rect=[0,0,1,.93]);fig.savefig(OUT/'E08_Travel_Sensitivity.pdf',bbox_inches='tight');plt.close(fig)
