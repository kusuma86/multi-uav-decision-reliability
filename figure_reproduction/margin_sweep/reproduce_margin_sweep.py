import zipfile, pathlib, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
ROOT=pathlib.Path(__file__).resolve().parents[2]
out=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent/'generated';out.mkdir(exist_ok=True,parents=True)
src=(ROOT/'experiments/01_initial_factorial.py').read_text()
ns={};exec(src[:src.index('OUT=')]+src[src.index('def make_world'):src.index('# Assert exact')],ns)
with zipfile.ZipFile(ROOT/'results/01_initial_factorial.zip') as z:
    original=pd.read_csv(z.open('experiment11_summary.csv'))
rows=[]
for scenarios,reps,offset,cohort in [(ns['SCENARIOS'],60,900000,'replication'),(ns['ROBUST_SCENARIOS'],40,1800000,'robustness')]:
    for i,(scenario,(sd,bias)) in enumerate(scenarios.items()):
        worlds=[ns['make_world'](ns['SEED']+offset+10000*i+j,sd,bias) for j in range(reps)]
        for m in [0,.25,.5,1,1.645,2]:
            a=pd.DataFrame([ns['simulate'](w,m,1.4,10) for w in worlds]).mean()
            rows.append(dict(scenario=scenario,cohort=cohort,n=reps,margin=m,**a.to_dict()))
df=pd.DataFrame(rows)
for _,r in df[df.margin.isin([0,.25])].iterrows():
    q=original[(original.scenario==r.scenario)&(original.policy==('M0S1C1' if r.margin==0 else 'M1S1C1'))].iloc[0]
    for k in ns['METRICS']: assert abs(r[k]-q[k])<1e-10,(r.scenario,k)
print('All 14 reference conditions match archived means for all five metrics.')
df.to_csv(out/'Margin_Sweep_reproduced.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
order=['low_noise','moderate_noise','high_noise','very_high_noise','biased_optimism','moderate_pessimistic_shift','severe_shift']
titles=['Low noise','Moderate noise','High noise','Very high noise','Biased optimism','Moderate pessimistic shift','Severe pessimistic shift']
fig,axs=plt.subplots(4,2,figsize=(9.1,10.8)); fig.subplots_adjust(left=.10,right=.97,bottom=.065,top=.905,hspace=.68,wspace=.30)
fig.text(.5,.975,'Independent axis scales in each panel',ha='center',weight='bold',fontsize=12)
for i,(s,title) in enumerate(zip(order,titles)):
    ax=axs.flat[i]; d=df[df.scenario==s]; x=d.unsafe_per_opportunity.to_numpy()*100;y=d.safe_utility_ratio.to_numpy()*100
    ax.plot(x,y,'o-',color='#2675cf',lw=1.8,ms=5,mec='white',mew=.6)
    ax.scatter(x[1],y[1],s=100,facecolors='none',edgecolors='black',linewidths=1.5,zorder=5)
    # Rounded local limits, displayed explicitly above each panel.
    import math
    def lim(v):
        span=np.ptp(v); step=10**math.floor(math.log10(span/4)); lo=math.floor((min(v)-.08*span)/step)*step; hi=math.ceil((max(v)+.08*span)/step)*step; return max(0,lo),min(100,hi)
    xl,yl=lim(x),lim(y);ax.set_xlim(xl);ax.set_ylim(yl)
    ax.set_title(f'({chr(65+i)}) {title}',loc='left',fontsize=11,weight='bold',pad=20)
    ax.text(0,1.025,f'X: {xl[0]:g}–{xl[1]:g}%   |   Y: {yl[0]:g}–{yl[1]:g}%',transform=ax.transAxes,fontsize=10,color='#444444')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5));ax.grid(alpha=.23);ax.set_axisbelow(True)
    for j in [0,3,5]:
        ax.annotate(f'm={d.margin.iloc[j]:g}',(x[j],y[j]),xytext=(-3 if j==0 else 7, 7 if j==0 else (7 if j==3 and i==4 else (-10 if j==3 else 3))),textcoords='offset points',ha='right' if j==0 else 'left',fontsize=10)
axs.flat[7].axis('off');axs.flat[7].legend(handles=[Line2D([0],[0],color='#2675cf',marker='o',label='Margin sweep'),Line2D([0],[0],marker='o',markerfacecolor='none',markeredgecolor='black',linestyle='none',markersize=10,label='m = 0.25')],loc='center',frameon=False,fontsize=11)
fig.supxlabel('Unsafe assignments (%)',y=.025,fontsize=12);fig.supylabel('Safe mission utility (%)',x=.015,fontsize=12)
fig.savefig(out/'Margin_Sweep.pdf');plt.close(fig)
