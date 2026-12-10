"""Reproducible JIDT analysis of appliance demand.

Run: python code/analyse.py --jvm PATH_TO_JVM_LIBRARY
Requires numpy, pandas, scipy, JPype1==1.5.2 and Java 8+.
All information estimates use the bundled, unmodified JIDT 1.6.1 jar.
RQ1 significance: circular-shift surrogates (S = 999, as planned) through
JIDT's computeSignificance; p = (1 + b)/(S + 1), Holm-adjusted within the four
sensors here and across the six planned primary tests in extended_analysis.py.
Shifts keep each series' persistence; they assume the shifted alignment is
otherwise exchangeable (approximate stationarity), a stated caveat.
"""
from pathlib import Path
import argparse, hashlib, json, os, platform, sys, time
import numpy as np
import pandas as pd
from scipy.special import digamma
import jpype

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
COLS = ['Appliances','T2','RH_2','T6','RH_6','sin_hour','cos_hour','rv1']
DEV, GAP, L, SEED = 5920, 289, 144, 5030
START = DEV + GAP
LN2 = np.log(2.)

def matrix(a):
    a=np.asarray(a,dtype=float)
    if a.ndim==1: a=a[:,None]
    return jpype.JArray(jpype.JDouble,2)(a)

def calculator(x,y,z=None,k=4,L=144):
    name=('MutualInfoCalculatorMultiVariateKraskov1' if z is None
          else 'ConditionalMutualInfoCalculatorMultiVariateKraskov1')
    calc=jpype.JClass('infodynamics.measures.continuous.kraskov.'+name)()
    for key,value in {'k':k,'NORMALISE':'false','NOISE_LEVEL_TO_ADD':0,
                      'DYN_CORR_EXCL':L,'NUM_THREADS':4}.items():
        calc.setProperty(key,str(value))
    xx,yy=matrix(x),matrix(y)
    if z is None:
        calc.initialise(len(xx[0]),len(yy[0])); calc.setObservations(xx,yy)
    else:
        zz=matrix(z); calc.initialise(len(xx[0]),len(yy[0]),len(zz[0]))
        calc.setObservations(xx,yy,zz)
    return calc

def estimate(x,y,z=None,k=4,L=144):
    return float(calculator(x,y,z,k,L).computeAverageLocalOfObservations())/LN2

def prepare(frame,devframe,seed=5030,jitter=5):
    # Independent dequantisation of the 10 Wh target, followed by a fixed
    # development-based metric. Tiny, seeded noise resolves remaining ties.
    # JIDT 1.6.1 has no supported noise-seed property, hence external tie noise.
    rng=np.random.default_rng(seed)
    a=frame[COLS].to_numpy(float).copy()
    base=devframe[COLS].to_numpy(float)
    a[:,0]+=rng.uniform(-jitter,jitter,len(a))
    a=(a-base.mean(0))/base.std(0,ddof=1)
    a+=rng.normal(0,1e-8,a.shape)
    return a

def all_metrics(a,k=4,L=144):
    rows=[]
    for c in [1,2,3,4,7]:
        rows.append({'sensor':COLS[c],'measure':'MI','bits':estimate(a[:,c],a[:,0],k=k,L=L)})
        if c in [1,2,7]:
            rows.append({'sensor':COLS[c],'measure':'CMI','bits':estimate(a[:,c],a[:,0],a[:,3:7],k,L)})
    return rows

def save_rows(name,rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--jvm'); p.add_argument('--surrogates',type=int,default=999)
    args=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True); t0=time.time()
    jar=ROOT/'code/infodynamics.jar'
    jpype.startJVM(args.jvm or jpype.getDefaultJVMPath(),'-Xmx3g',classpath=[str(jar)])
    d=pd.read_csv(ROOT/'data/energydata_complete.csv',parse_dates=['date'])
    assert len(d)==19735 and not d.isna().any().any()
    assert (d.date.diff().dropna()==pd.Timedelta(minutes=10)).all()
    assert d.date.is_unique and (d.Appliances%10==0).all()
    h=d.date.dt.hour+d.date.dt.minute/60
    d['sin_hour']=np.sin(2*np.pi*h/24); d['cos_hour']=np.cos(2*np.pi*h/24)
    dev=d.iloc[:DEV]; ev=d.iloc[START:].copy(); a=prepare(d,dev)[START:]
    audit={'n_total':len(d),'n_development':DEV,'n_gap':GAP,'n_analysis':len(ev),
      'first':str(d.date.iloc[0]),'last':str(d.date.iloc[-1]),
      'development_end':str(dev.date.iloc[-1]),'analysis_start':str(ev.date.iloc[0]),
      'missing_values':int(d.isna().sum().sum()),'duplicate_timestamps':int(d.date.duplicated().sum()),
      'data_exclusions':0,'RH6_boundary_all':int(d.RH_6.isin([1.,99.9]).sum()),
      'RH6_boundary_analysis':int(ev.RH_6.isin([1.,99.9]).sum()),
      'target_unique':int(d.Appliances.nunique()),
      'sha256_data':hashlib.sha256((ROOT/'data/energydata_complete.csv').read_bytes()).hexdigest(),
      'sha256_jar':hashlib.sha256(jar.read_bytes()).hexdigest(),
      'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
      'jpype':jpype.__version__,'java':str(jpype.java.lang.System.getProperty('java.version')),
      'primary':{'k':4,'L_samples':L,'L_hours':24,'seed':SEED,'jitter_Wh':5},
      'inference':'Circular-shift surrogate p-values (S=999), Holm-adjusted; approximate stationarity assumed.'}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    dev[COLS].agg(['mean','std']).to_csv(OUT/'development_scaling.csv')
    save_rows('acf.csv',[{'period':period,'sensor':c,'lag':lag,'hours':lag/6,'acf':frame[c].autocorr(lag)}
        for period,frame in [('development',dev),('analysis',ev)]
        for c in COLS[:5] for lag in [1,6,36,72,144,288,432,1008]])
    ev.set_index('date')[COLS[:5]].resample('MS').agg(['mean','median','std','count']).to_csv(OUT/'monthly_summary.csv')
    ev.set_index('date')[COLS[:5]].resample('D').mean().to_csv(OUT/'daily_means.csv')
    # Targeted diagnostic: locate boundary piles without deleting them
    # or labelling them as faults. Full-record and analysis denominators differ.
    boundary=[]
    for scope,frame in [('full_record',d),('analysis',ev)]:
        for month,g in frame.groupby(frame.date.dt.strftime('%Y-%m')):
            low=int(g.RH_6.eq(1.).sum()); high=int(g.RH_6.eq(99.9).sum())
            boundary.append({'scope':scope,'month':month,'n':len(g),
                'lower_count':low,'upper_count':high,
                'lower_percent':100*low/len(g),'upper_percent':100*high/len(g),
                'boundary_percent':100*(low+high)/len(g),
                'RH6_mean':float(g.RH_6.mean()),'first':str(g.date.iloc[0]),
                'last':str(g.date.iloc[-1])})
    save_rows('rh6_boundary_by_month.csv',boundary)
    primary=all_metrics(a)
    for row in primary:
        row.update(n=len(a),k=4,L=L)
        row['pearson_r']=float(ev[row['sensor']].corr(ev.Appliances))
    save_rows('primary.csv',primary); print('PRIMARY',primary,flush=True)
    sens=[]
    for k,window in [(4,0),(4,36),(4,288),(8,144),(12,144)]:
        for row in all_metrics(a,k,window):
            row.update(check='parameter',k=k,L=window,seed=SEED,jitter=5,n=len(a)); sens.append(row)
    for seed in range(SEED+1,SEED+10):
        for row in all_metrics(prepare(d,dev,seed)[START:]):
            row.update(check='seed',k=4,L=L,seed=seed,jitter=5,n=len(a)); sens.append(row)
    for row in all_metrics(prepare(d,dev,SEED,1)[START:]):
        row.update(check='jitter',k=4,L=L,seed=SEED,jitter=1,n=len(a)); sens.append(row)
    save_rows('sensitivity.csv',sens); print('Parameter/seed checks complete',flush=True)
    monthly=[]
    for month,inds in ev.groupby(ev.date.dt.strftime('%Y-%m')).indices.items():
        for row in all_metrics(a[inds]):
            row.update(month=month,n=len(inds)); monthly.append(row)
    save_rows('monthly_information.csv',monthly)
    # Nested baselines isolate which adjustments change the descriptive answer.
    bases={'clock':[5,6],'outdoor':[3,4],'outdoor_clock':[3,4,5,6],
           'T6_clock':[3,5,6],'outdoor_clock_other_sensor':None}
    extra=[]
    for sensor,c,other in [('T2',1,2),('RH_2',2,1)]:
        for label,zcols in bases.items():
            zcols=zcols if zcols is not None else [3,4,5,6,other]
            extra.append({'sensor':sensor,'baseline':label,'bits':estimate(a[:,c],a[:,0],a[:,zcols]),'n':len(a)})
        # Serial-memory control is a follow-up, not a transfer-entropy estimate.
        z=np.column_stack([a[1:,3:7],a[:-1,0]])
        extra.append({'sensor':sensor,'baseline':'outdoor_clock_E_previous','bits':estimate(a[1:,c],a[1:,0],z),'n':len(a)-1})
    save_rows('baseline_sensitivity.csv',extra)
    # Hourly sensitivity: keep only complete six-sample hours, sum energy.
    def hourly(f):
        g=f.set_index('date'); agg={c:'mean' for c in COLS if c not in ['Appliances','sin_hour','cos_hour']}
        agg['Appliances']='sum'; b=g.resample('h').agg(agg); counts=g.Appliances.resample('h').count()
        b=b[counts==6].reset_index(); h=b.date.dt.hour
        b['sin_hour']=np.sin(2*np.pi*h/24); b['cos_hour']=np.cos(2*np.pi*h/24)
        return b
    hd,he=hourly(dev),hourly(ev)
    hourly_rows=all_metrics(prepare(he,hd),L=24)
    for row in hourly_rows: row.update(n=len(he),L_hours=24)
    save_rows('hourly_information.csv',hourly_rows)
    # Coarse MI is a deliberately different estimand, not numerically comparable.
    disc=[]
    cls=jpype.JClass('infodynamics.measures.discrete.MutualInformationCalculatorDiscrete')
    bins={c:np.unique(np.quantile(dev[c],[1/3,2/3])) for c in COLS[:5]}
    ints={c:np.searchsorted(bins[c],ev[c],side='left').astype(np.int32) for c in COLS[:5]}
    for c in COLS[1:5]:
        calc=cls(len(bins[c])+1,len(bins['Appliances'])+1,0); calc.initialise()
        calc.addObservations(jpype.JArray(jpype.JInt)(ints[c]),jpype.JArray(jpype.JInt)(ints['Appliances']))
        disc.append({'sensor':c,'bits':float(calc.computeAverageLocalOfObservations()),
                     'sensor_thresholds':json.dumps(bins[c].tolist()),'energy_thresholds':json.dumps(bins['Appliances'].tolist())})
    save_rows('discrete_mi.csv',disc)
    # Quantify how development-fixed bins represent the later analysis sample.
    occupancy=[]
    for c in COLS[:5]:
        for b in range(len(bins[c])+1):
            count=int((ints[c]==b).sum())
            occupancy.append({'sensor':c,'bin_index':b,'count':count,'n':len(ev),
                'percent':100*count/len(ev),
                'cutpoints':json.dumps(bins[c].tolist())})
    save_rows('discrete_bin_occupancy.csv',occupancy)
    # JIDT's native surrogate interface accepts explicit circular permutations.
    # Reuse the exact noisy matrix. Shifts of more than one day preserve each
    # series' persistence but break its alignment with energy (the RQ1 null).
    rng=np.random.default_rng(SEED+100); shifts=rng.choice(np.arange(L+1,len(a)-L),size=args.surrogates,replace=False)
    orders=(np.arange(len(a))[None,:]+shifts[:,None])%len(a)
    jorders=jpype.JArray(jpype.JInt,2)(orders.astype(np.int32))
    nulls=[]; refs=[]
    for c in [1,2,3,4,7]:
        calc=calculator(a[:,c],a[:,0]); observed=float(calc.computeAverageLocalOfObservations())/LN2
        result=calc.computeSignificance(jorders); vals=np.asarray(result.distribution)/LN2
        exceed=(1+int((vals>=observed).sum()))/(len(vals)+1)
        refs.append({'sensor':COLS[c],'observed':observed,'null_mean':float(vals.mean()),
            'null_q025':float(np.quantile(vals,.025)),'null_q975':float(np.quantile(vals,.975)),
            'null_q95':float(np.quantile(vals,.95)),
            'excess_over_null_mean':observed-float(vals.mean()),'p_value':exceed,'S':len(vals),
            'status':'circular_shift_surrogate_test' if c!=7 else 'negative_control'})
        nulls.extend({'sensor':COLS[c],'shift_samples':int(s),'bits':float(v)} for s,v in zip(shifts,vals))
        print('Shift reference',COLS[c],refs[-1],flush=True)
    # Holm within the four RQ1 sensors (rv1 is a control). The planned family
    # of six primary tests (4 MI + 2 CMI) is adjusted in extended_analysis.primary_family.
    sens=np.array([r['p_value'] for r in refs[:4]]); order=np.argsort(sens); running=0.
    for rank,i in enumerate(order):
        running=max(running,(4-rank)*sens[i]); refs[i]['holm_within_RQ1']=min(1.,running)
    refs[4]['holm_within_RQ1']=np.nan
    save_rows('shift_reference.csv',refs); save_rows('shift_distributions.csv',nulls)
    # Inspect rather than silently modify the library's Theiler normalisation.
    n=len(a); idx=np.arange(n); excluded=np.minimum(L,idx)+np.minimum(L,n-1-idx)
    audit['JIDT_MI_Theiler_psiN_offset_bits']=float((digamma(n)-digamma(n-excluded)).mean()/LN2)
    # Analytical smoke tests use IID data and L=0. These do not calibrate the
    # time-series conditional-independence problem in the real observations.
    sim=[]; rng=np.random.default_rng(SEED)
    for rep in range(20):
        n=4000; z=rng.normal(size=n); u=rng.normal(size=n); v=rng.normal(size=n)
        x=z+u; y=z+v
        sim.append({'rep':rep,'scenario':'iid_common_driver','MI':estimate(x,y,L=0),
                    'CMI':estimate(x,y,z,L=0),'true_MI':-.5*np.log2(1-.5**2),'true_CMI':0.})
        ya=z+.7*u+v
        sim.append({'rep':rep,'scenario':'iid_conditional_link','MI':estimate(x,ya,L=0),
                    'CMI':estimate(x,ya,z,L=0),'true_MI':-.5*np.log2(1-1.7**2/(2*2.49)),
                    'true_CMI':.5*np.log2(1+.7**2)})
    save_rows('estimator_sanity_checks.csv',sim)
    s=pd.DataFrame(sim).groupby('scenario')[['MI','CMI','true_MI','true_CMI']].mean()
    assert np.all(np.abs(s.MI-s.true_MI)<.06) and np.all(np.abs(s.CMI-s.true_CMI)<.06)
    audit['elapsed_seconds']=time.time()-t0
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('DONE',audit['elapsed_seconds'],flush=True)

if __name__=='__main__': main()
