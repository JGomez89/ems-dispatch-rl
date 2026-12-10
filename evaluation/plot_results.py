import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

SEV = ['critical','urgent','non_urgent']
LABEL = {'D':'PPO (D)','A':'Reward A','B':'Reward B','C':'Reward C','BC':'BC only','BC-PPO':'BC + PPO','baseline-closest_road':'Closest road','baseline-closest_straight':'Closest straight'}
ORDER = list(LABEL)

def read(path):
    d = pd.read_csv(path / 'metrics.csv')
    if 'policy_group' not in d: d['policy_group'] = d['arm']
    d['group'] = d['policy_group'].fillna(d['arm'])
    mask = d.checkpoint.eq('baseline')
    d.loc[mask,'group'] = d.loc[mask,'model_id']
    return d

def stats(v):
    v = pd.to_numeric(v,errors='coerce').dropna().to_numpy()
    n = len(v)
    return (v.mean() if n else np.nan, t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n) if n>1 else np.nan,n)

def final(d):
    d = d[d.checkpoint.isin(['final_model','baseline'])].copy()
    if d.duplicated(['group','training_seed']).any(): raise ValueError('Duplicate final models for a policy/seed')
    return d

def save(fig,out,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def bars(d,metrics,labels,scale,ylabel,out,name):
    metrics_labels = [(m,l) for m,l in zip(metrics,labels) if m in d]
    if not metrics_labels or d.empty: return
    groups = [g for g in ORDER if g in set(d.group)]
    if not groups: return
    fig,ax=plt.subplots(figsize=(9,4.6)); x=np.arange(len(groups)); w=.8/len(metrics_labels)
    for i,(m,l) in enumerate(metrics_labels):
        s=[stats(d.loc[d.group.eq(g),m]*scale) for g in groups]
        pos=x+(i-(len(metrics_labels)-1)/2)*w
        ax.bar(pos,[a[0] for a in s],w,label=l)
        for p,(mean,ci,n) in zip(pos,s):
            if np.isfinite(ci): ax.errorbar(p,mean,yerr=ci,fmt='none',ecolor='black',capsize=3)
    ax.set_xticks(x,[LABEL[g] for g in groups],rotation=15,ha='right'); ax.set_ylabel(ylabel); ax.legend(); ax.grid(axis='y',alpha=.2)
    save(fig,out,name)

def suite(d,out,prefix):
    bars(d,[f'on_time_rate_{s}' for s in SEV],['Critical','Urgent','Non-urgent'],100,'On-time calls (%)',out,prefix+'_on_time')
    bars(d,[f'p90_response_s_{s}' for s in SEV],['Critical','Urgent','Non-urgent'],1/60,'P90 response (min)',out,prefix+'_p90')
    bars(d,['mean_lateness_s','worst_1pct_wait_s'],['Mean lateness','P99 wait'],1/60,'Minutes',out,prefix+'_lateness')
    bars(d,['nonclosest_rate','hold_rate'],['Nonclosest','HOLD'],100,'Eligible decisions (%)',out,prefix+'_dispatch')
    bars(d,['worst_zone_late_rate','zone_late_rate_spread'],['Worst zone','Zone spread'],100,'Late rate / spread (percentage points)',out,prefix+'_equity')

def curves(d,out,prefix):
    metric='on_time_rate_critical'; fig,ax=plt.subplots(figsize=(8,4.5)); plotted=False
    base=d.loc[d.group.eq('baseline-closest_road'),metric].dropna()
    if len(base): ax.axhline(base.iloc[0]*100,ls='--',color='black',label='Closest road')
    thresholds=[]
    for g in ['D','A','B','C','BC-PPO']:
        a=d[d.group.eq(g)].copy(); a['timesteps']=pd.to_numeric(a.timesteps,errors='coerce'); a=a.dropna(subset=['timesteps',metric,'training_seed'])
        a=a.sort_values('checkpoint').drop_duplicates(['training_seed','timesteps'],keep='last')
        if a.empty: continue
        series=[(b.timesteps.to_numpy(),b[metric].to_numpy()*100) for _,b in a.sort_values('timesteps').groupby('training_seed')]
        lo=max(x.min() for x,y in series); hi=min(x.max() for x,y in series)
        if hi<lo: continue
        grid=np.linspace(lo,hi,101) if hi>lo else np.array([lo]); vals=np.array([np.interp(grid,x,y) for x,y in series]); mean=vals.mean(axis=0)
        ax.plot(grid,mean,marker='o' if len(grid)==1 else None,label=f'{LABEL[g]} (n={len(series)})'); plotted=True
        if len(series)>1:
            ci=t.ppf(.975,len(series)-1)*vals.std(axis=0,ddof=1)/np.sqrt(len(series)); ax.fill_between(grid,mean-ci,mean+ci,alpha=.15)
        for seed,b in a.groupby('training_seed'):
            hit=b.loc[b[metric]>=base.iloc[0],'timesteps'] if len(base) else pd.Series(dtype=float)
            thresholds.append({'group':g,'seed':seed,'first_observed_steps':hit.min() if len(hit) else np.nan,'last_observed_steps':b.timesteps.max()})
    if plotted:
        ax.set(xlabel='PPO environment steps',ylabel='Critical on-time calls (%)'); ax.legend(); ax.grid(alpha=.2); save(fig,out,prefix+'_learning')
    else: plt.close(fig)
    if thresholds: pd.DataFrame(thresholds).to_csv(out/f'{prefix}_steps_to_baseline.csv',index=False)

def zones(d,out):
    cols=[f'late_rate_zone_{i:02d}' for i in range(16)]
    if not set(cols)<=set(d): return
    groups=[g for g in ORDER if g in set(d.group)]; fig,axes=plt.subplots(1,len(groups),figsize=(2.6*len(groups),3.2),squeeze=False,layout='constrained')
    for ax,g in zip(axes[0],groups):
        v=d.loc[d.group.eq(g),cols].mean().to_numpy()*100; im=ax.imshow(v.reshape(4,4),vmin=0,vmax=100,cmap='YlOrRd'); ax.set_title(LABEL[g]); ax.set_xticks([]); ax.set_yticks([])
        for i,z in enumerate(v): ax.text(i%4,i//4,f'{z:.0f}' if np.isfinite(z) else '–',ha='center',va='center',color='white' if z>65 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Late calls (%)',shrink=.7)
    for ext in ['png','pdf']: fig.savefig(out/f'e2_zones.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def table(d,out,name):
    rows=[]
    for g,b in d.groupby('group'):
        for m in d.columns:
            if not m.startswith(('on_time_rate_','p90_response_s_','late_rate_zone_')) and m not in ['mean_lateness_s','worst_1pct_wait_s','nonclosest_rate','hold_rate','teacher_agreement','worst_zone_late_rate','zone_late_rate_spread']: continue
            mean,ci,n=stats(b[m]); rows.append(dict(group=g,metric=m,n=n,mean=mean,ci95_low=mean-ci,ci95_high=mean+ci))
    pd.DataFrame(rows).to_csv(out/f'{name}_table.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--e12',type=Path); p.add_argument('--e3',type=Path); p.add_argument('--heldout',type=Path); p.add_argument('--surge',type=Path); p.add_argument('--output-dir',type=Path,default=Path('runs/report-figures')); a=p.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    if not any([a.e12,a.e3,a.heldout,a.surge]): p.error('Provide at least one evaluation directory')
    normal=None
    if a.e12:
        d=read(a.e12); f=final(d); e1=f[f.group.isin(['D','baseline-closest_road','baseline-closest_straight'])]; suite(e1,out,'e1'); table(e1,out,'e1'); curves(d[d.group.isin(e1.group)],out,'e1'); suite(f,out,'e2'); zones(f,out); table(f,out,'e2'); normal=e1
    if a.e3:
        d=read(a.e3); normal=final(d); suite(normal,out,'e3'); bars(normal,['teacher_agreement'],['Teacher agreement'],100,'Agreement (%)',out,'e3_teacher'); curves(d,out,'e3'); table(normal,out,'e3')
    conditions={}
    if normal is not None: conditions['Normal']=normal
    for label,path in [('Held-out',a.heldout),('Surge',a.surge)]:
        if path: conditions[label]=final(read(path)); table(conditions[label],out,'e4_'+label.lower())
    if a.heldout or a.surge:
        for m,scale,ylabel in [('on_time_rate_critical',100,'Critical on-time (%)'),('mean_lateness_s',1/60,'Mean lateness (min)'),('worst_zone_late_rate',100,'Worst-zone late rate (%)')]:
            fig,ax=plt.subplots(figsize=(9,4.5)); groups=[g for g in ORDER if any(g in set(d.group) for d in conditions.values())]; x=np.arange(len(groups)); w=.8/len(conditions)
            for i,(label,d) in enumerate(conditions.items()):
                s=[stats(d.loc[d.group.eq(g),m]*scale) for g in groups]; pos=x+(i-(len(conditions)-1)/2)*w; ax.bar(pos,[v[0] for v in s],w,label=label)
                for q,(mean,ci,n) in zip(pos,s):
                    if np.isfinite(ci): ax.errorbar(q,mean,yerr=ci,fmt='none',ecolor='black',capsize=3)
            ax.set_xticks(x,[LABEL[g] for g in groups],rotation=15,ha='right'); ax.set_ylabel(ylabel); ax.legend(); save(fig,out,'e4_'+m)
    print(f'Figures and tables saved to {out}')

if __name__=='__main__': main()
