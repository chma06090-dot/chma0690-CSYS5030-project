"""Export the evidence figures directly from the analysis CSV files.

Run: python code/make_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)
TEAL, AMBER, GRAY = '#007F87', '#B36816', '#83959F'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / (name + '.png'), dpi=180)
    fig.savefig(FIGURES / (name + '.pdf'))
    plt.close(fig)


def demand_profile():
    d = pd.read_csv(RESULTS / 'hourly_demand_profile.csv')
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.plot(d.hour,d.mean_Wh_per_10min,color=TEAL,marker='o',label='Mean')
    ax.plot(d.hour,d.median_Wh_per_10min,color=GRAY,linestyle='--',label='Median')
    ax.set(xlabel='Recorded hour of day',ylabel='Appliance energy (Wh per 10 minutes)',
           xticks=np.arange(0,24,3),ylim=(0,210),title='Analysis-period daily demand profile')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    finish(fig,'01_daily_demand_profile')


def marginal_information():
    d = pd.read_csv(RESULTS / 'shift_reference.csv').set_index('sensor').loc[['T2','RH_2','T6','RH_6','rv1']]
    fig, ax = plt.subplots(figsize=(9,4.8))
    y=np.arange(len(d))
    ax.hlines(y,d.null_q025,d.null_q975,color=GRAY,linewidth=4,label='Day-shifted sensors, 2.5–97.5%')
    ax.scatter(d.null_q95,y,color='black',marker='|',s=160,label='Shift 95th percentile')
    ax.scatter(d.observed,y,color=TEAL,marker='D',label='Observed')
    fam=pd.read_csv(RESULTS/'primary_tests_holm.csv'); fam=fam[fam.question=='RQ1'].set_index('sensor')
    holm=[fam.loc[s,'holm_adjusted_p'] if s in fam.index else np.nan for s in d.index]
    for yi,(obs,p,h) in enumerate(zip(d.observed,d.p_value,holm)):
        lab=f'p = {p:.3f}' + ('' if np.isnan(h) else f', Holm {h:.2f}')
        ax.text(max(obs,d.null_q975.iloc[yi])+.004,yi,lab,va='center',fontsize=9)
    ax.set(yticks=y,yticklabels=[s if s!='rv1' else 'rv1 (noise)' for s in d.index],xlabel='MI estimate (bits)',
           title='RQ1: observed MI against 999 circular-shift surrogates',xlim=(-.01,.17))
    ax.invert_yaxis();ax.legend(fontsize=9,frameon=False,loc='lower right')
    ax.axvline(0,color='black',linewidth=.7)
    off=d.psiN_offset_bits.iloc[0]
    fig.text(.5,.01,f'JIDT keeps psi(N) under a Theiler window: +{off:.3f} bits in observed and surrogate MI alike (p unchanged).',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.18)
    finish(fig,'02_marginal_information')


def contextual_information():
    d=pd.read_csv(RESULTS/'rq2_context_comparison.csv'); b=pd.read_csv(RESULTS/'baseline_sensitivity.csv')
    contexts=['clock','outdoor','outdoor_clock','T6_clock'];x=np.arange(4)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for j,(sensor,color) in enumerate([('T2',TEAL),('RH_2',AMBER)]):
        values=list(d[d.sensor==sensor].set_index('context').loc[contexts[:3]].bits)
        values.append(b[(b.sensor==sensor)&(b.baseline=='T6_clock')].bits.iloc[0])
        ax.bar(x+(j-.5)*.32,values,width=.32,label=sensor,color=color)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xticks=x,xticklabels=['Clock','Outdoors','Outdoors + clock','T6 + clock (no RH_6)'],
           ylabel='Estimated CMI (bits)',title='RQ2: same observations, four conditioning contexts')
    s=pd.read_csv(RESULTS/'rq2_significance.csv')
    lp=s[s.null=='local_permutation'].set_index('sensor').p_value
    fig.text(.5,.01,f'Outdoors + clock, local-permutation p (999): T2 {lp["T2"]:.2f}, RH_2 {lp["RH_2"]:.2f}.',ha='center',fontsize=9)
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.subplots_adjust(bottom=.16)
    finish(fig,'03_context_comparison')


def robustness():
    p=pd.read_csv(RESULTS/'primary.csv');s=pd.read_csv(RESULTS/'sensitivity.csv')
    n=pd.read_csv(RESULTS/'normalisation_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for sensor,color in [('T2',TEAL),('RH_2',AMBER)]:
        values=[]
        for L in [0,36,144,288]:
            row=p[(p.sensor==sensor)&(p.measure=='CMI')] if L==144 else s[(s.sensor==sensor)&(s.measure=='CMI')&(s['check']=='parameter')&(s.k==4)&(s.L==L)]
            values.append(row.bits.iloc[0])
        axes[0].plot([0,6,24,48],values,marker='o',color=color,label=sensor)
        rows=n[(n.sensor==sensor)&(n.measure=='CMI')].set_index('configuration').loc[
            ['A_development_fixed','B_analysis_rescaled_same_noise','C_JIDT_builtin']]
        offset=-.06 if sensor=='T2' else .06
        axes[1].errorbar(np.arange(3)+offset,rows['mean'],
            yerr=[rows['mean']-rows.minimum,rows.maximum-rows['mean']],fmt='o',color=color,
            capsize=5,label=sensor)
    axes[0].set(xticks=[0,6,24,48],xlabel='Temporal exclusion window (hours)',
                ylabel='CMI (bits)',title='Temporal-neighbour sensitivity')
    axes[1].set(xticks=np.arange(3),xticklabels=['A: development','B: analysis','C: JIDT built-in'],
                ylabel='CMI (bits)',title='Scaling and noise workflow comparison')
    for ax in axes:ax.axhline(0,color='black',linewidth=.8);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.suptitle('C: mean and min–max of five internal-noise runs, not a confidence interval',fontsize=12)
    finish(fig,'04_robustness')


def humidity_context():
    d=pd.read_csv(RESULTS/'humidity_monthly_comparison.csv')
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.plot(d.month,d.onsite_RH6_mean_percent,marker='o',color=TEAL,label='On-site RH_6')
    ax.plot(d.month,d.airport_RHout_mean_percent,marker='s',color=AMBER,label='Airport RH_out')
    ax.set(ylabel='Monthly mean relative humidity (%)',ylim=(0,100),
           title='Analysis-period humidity records diverge')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'February and May are partial months. Airport is not colocated ground truth.',ha='center',fontsize=9)
    finish(fig,'05_humidity_context')


def neighbour_count_sensitivity():
    d=pd.read_csv(RESULTS/'extended_k_sensitivity.csv')
    fig,ax=plt.subplots(figsize=(9,4.7))
    for sensor,color in [('T2',TEAL),('RH_2',AMBER),('rv1',GRAY)]:
        rows=d[d.sensor==sensor].sort_values('k')
        ax.plot(rows.k,rows.bits,marker='o',color=color,label=sensor)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xticks=[4,8,12,20,40],xlabel='Number of neighbours k',ylabel='Estimated CMI (bits)',
           title='Increasing k changes estimates; it does not prove convergence to zero')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'Fixed A observations, L = 24 h, outdoors + clock. Sensitivity only; no parameter selection or confidence interval.',ha='center',fontsize=8.5)
    finish(fig,'06_k_sensitivity')


def persistence_test():
    d=pd.read_csv(RESULTS/'persistence_sweep.csv')
    fig,ax=plt.subplots(figsize=(9,4.8))
    for sensor,color in [('T2',TEAL),('RH_2',AMBER)]:
        r=d[d.sensor==sensor].sort_values('L_hours')
        ax.fill_between(r.L_hours,r.shift_q025,r.shift_q975,color=color,alpha=.12)
        ax.plot(r.L_hours,r.observed_bits,marker='o',color=color,label=f'{sensor} observed')
        ax.plot(r.L_hours,r.shift_mean,linestyle='--',color=color,label=f'{sensor} shifted by days (mean, 95% band)')
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xticks=[0,6,24,48],xlabel='Temporal exclusion window (hours)',ylabel='CMI given outdoors + clock (bits)',
           title='Without exclusion, day-shifted sensors score as high as real ones')
    ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.2)
    finish(fig,'07_persistence_test')


def transfer_entropy():
    d=pd.read_csv(RESULTS/'transfer_entropy.csv'); d=d[d.L_samples==0]
    pairs=list(dict.fromkeys(zip(d.source,d.target)))
    lab={'Appliances':'E','T2':'T2','RH_2':'RH_2','rv1':'rv1'}
    fig,ax=plt.subplots(figsize=(9,4.8)); y=np.arange(len(pairs))
    for i,(s,t) in enumerate(pairs):
        g=d[(d.source==s)&(d.target==t)].set_index('null')
        ax.scatter(g.loc['random_permutation','null_q975'],i-.12,color=GRAY,marker='|',s=200)
        ax.scatter(g.loc['circular_shift','null_q975'],i+.12,color=AMBER,marker='|',s=200)
        ax.scatter(g.loc['random_permutation','observed_bits'],i,color=TEAL,marker='D')
        ax.text(max(g.observed_bits.max(),g.null_q975.max())+.003,i,
                f"p perm {g.loc['random_permutation','p_value']:.3f} | p shift {g.loc['circular_shift','p_value']:.2f}",va='center',fontsize=9)
    ax.scatter([],[],color=TEAL,marker='D',label='Observed TE (no exclusion)')
    ax.scatter([],[],color=GRAY,marker='|',s=200,label='97.5% random permutation')
    ax.scatter([],[],color=AMBER,marker='|',s=200,label='97.5% day shift')
    ax.set(yticks=y,yticklabels=[f'{lab[s]} → {lab[t]}' for s,t in pairs],xlabel='Conditional TE (bits)',
           title='The choice of null decides whether information flow looks significant')
    ax.invert_yaxis();ax.axvline(0,color='black',linewidth=.7);ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax.set_xlim(right=ax.get_xlim()[1]+.04)
    finish(fig,'08_transfer_entropy_nulls')


def model_check():
    d=pd.read_csv(RESULTS/'supplementary_gbm_splits.csv')
    order=['random_10min_rows','whole_days','whole_weeks']
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for i,s in enumerate(order):
        r=d[d.split==s]
        axes[0].scatter([i]*len(r),r.test_R2,color=TEAL); axes[0].plot([i-.2,i+.2],[r.test_R2.mean()]*2,color=NAVY_LINE)
        axes[1].scatter([i]*len(r),r.RH_2_rank,color=AMBER)
    for ax in axes: ax.set_xticks(range(3)); ax.set_xticklabels(['Random rows','Whole days','Whole weeks']); ax.grid(axis='y',alpha=.2)
    axes[0].axhline(0,color='black',linewidth=.8); axes[0].set(ylabel='Test R²',title='Test skill falls for held-out days and weeks')
    nf=int(d.n_features.iloc[0])
    axes[1].set(ylabel=f'RH_2 permutation-importance rank (of {nf})',title='RH_2 relative rank (not an effect size)',ylim=(nf+1,0))
    fig.text(.5,.01,'Supplementary scikit-learn check (3 seeds); not an information-theoretic estimate.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.15)
    finish(fig,'09_model_split_check')


def te_robustness():
    base=pd.read_csv(RESULTS/'transfer_entropy.csv'); base=base[base.L_samples==144]
    rob=pd.read_csv(RESULTS/'transfer_entropy_robustness.csv')
    fig,ax=plt.subplots(figsize=(9,4.6))
    for (src,dst),color,label in [(('Appliances','RH_2'),AMBER,'E → RH_2'),(('Appliances','T2'),TEAL,'E → T2')]:
        b=base[(base.source==src)&(base.target==dst)]
        r=rob[(rob.source==src)&(rob.target==dst)&(rob.k==4)&(rob.context=='outdoor_clock')&(rob.S<999)]
        lags=[10]+list(r.lag_minutes); ex=[float(b.observed_bits.iloc[0]-b.null_mean.iloc[0])]+list(r.excess_over_null_mean)
        ps=[float(b.p_value.iloc[0])]+list(r.p_value)
        o=np.argsort(lags); lags=np.array(lags)[o]; ex=np.array(ex)[o]; ps=np.array(ps)[o]
        ax.plot(lags,ex,marker='o',color=color,label=label)
        for x,y,p in zip(lags,ex,ps): ax.annotate(f'p={p:.3f}',(x,y),textcoords='offset points',xytext=(4,6),fontsize=8,color=color)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xlabel='Source–target lag (minutes)',ylabel='TE minus day-shift null mean (bits)',xticks=[10,20,30,60],
           title='Conditional TE with ±24 h exclusion: lag profile against 199 day-shifted sources')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    finish(fig,'10_te_lag_profile')


NAVY_LINE='#142B3C'

if __name__=='__main__':
    demand_profile();marginal_information();contextual_information();robustness();humidity_context();neighbour_count_sensitivity()
    persistence_test();transfer_entropy();model_check();te_robustness()
    print('Exported ten reproducible evidence figures as PNG and PDF')
