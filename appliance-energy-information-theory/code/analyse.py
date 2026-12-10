"""Reproduce the full analysis.

Run from any directory: python code/analyse.py --jvm PATH_TO_JVM_LIBRARY
base_analysis.py: preparation, primary MI/CMI, sensitivity checks and the RQ1
circular-shift significance test (S = 999). This entry point then adds scaling
and temporal-neighbour diagnostics, the household description, the RQ2
significance tests, the persistence test, conditional transfer entropy
(extended_analysis.py) and a supplementary non-IT model check (supplementary_gbm.py).
All MI/CMI/TE calculations use the accompanying unmodified JIDT 1.6.1.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import jpype
from scipy.spatial import cKDTree
import base_analysis as core
import extended_analysis
import supplementary_gbm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
SENSORS = ['T2', 'RH_2', 'T6', 'RH_6']


def read_data():
    data = pd.read_csv(ROOT / 'data/energydata_complete.csv', parse_dates=['date'])
    hour = data.date.dt.hour + data.date.dt.minute / 60
    data['sin_hour'] = np.sin(2 * np.pi * hour / 24)
    data['cos_hour'] = np.cos(2 * np.pi * hour / 24)
    return data


def builtin_estimate(x, y, z=None):
    """Explicit JIDT defaults for scaling/tie noise, with the same k and L.

    Java's internal noise RNG is unseeded in 1.6.1. Repetitions are therefore
    retained individually, rather than pretending that all decimals repeat.
    """
    class_name = ('MutualInfoCalculatorMultiVariateKraskov1' if z is None
                  else 'ConditionalMutualInfoCalculatorMultiVariateKraskov1')
    calc = jpype.JClass('infodynamics.measures.continuous.kraskov.' + class_name)()
    properties = {'k': '4', 'DYN_CORR_EXCL': '144', 'NUM_THREADS': '4',
                  'NORMALISE': 'true', 'NOISE_LEVEL_TO_ADD': '1e-8'}
    for key, value in properties.items():
        calc.setProperty(key, value)
    xx, yy = core.matrix(x), core.matrix(y)
    if z is None:
        calc.initialise(len(xx[0]), len(yy[0]))
        calc.setObservations(xx, yy)
    else:
        zz = core.matrix(z)
        calc.initialise(len(xx[0]), len(yy[0]), len(zz[0]))
        calc.setObservations(xx, yy, zz)
    return float(calc.computeAverageLocalOfObservations()) / np.log(2)


def normalisation_checks(data):
    """A/B isolate an affine metric change on identical prepared observations.

    C starts from the same energy perturbation but uses internal scaling/noise.
    A/C therefore differ in both scaling and tie treatment; they are not a
    controlled estimate of the effect of scaling alone.
    """
    dev = data.iloc[:core.DEV]
    a = core.prepare(data, dev)[core.START:]
    b = (a - a.mean(axis=0)) / a.std(axis=0, ddof=1)
    rng = np.random.default_rng(core.SEED)
    raw = data[core.COLS].to_numpy(float).copy()
    raw[:, 0] += rng.uniform(-5, 5, len(raw))
    raw = raw[core.START:]
    rows = []
    configurations = [
        ('A_development_fixed', a, core.estimate, 1),
        ('B_analysis_rescaled_same_noise', b, core.estimate, 1),
        ('C_JIDT_builtin', raw, builtin_estimate, 5),
    ]
    for label, matrix, estimator, repetitions in configurations:
        for repetition in range(repetitions):
            for index in [1, 2, 3, 4]:
                measures = [('MI', None)]
                if index in [1, 2]:
                    measures.append(('CMI', matrix[:, 3:7]))
                for measure, context in measures:
                    rows.append({
                        'sensor': core.COLS[index], 'measure': measure,
                        'configuration': label, 'repetition': repetition,
                        'n': len(matrix), 'k': 4, 'L': 144,
                        'dequantisation_seed': 5030, 'jitter_Wh': 5,
                        'tie_noise_seed': 'unseeded_Java' if label.startswith('C_') else '5030_shared_realisation',
                        'bits': estimator(matrix[:, index], matrix[:, 0], context),
                    })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'normalisation_comparison.csv', index=False)
    summary = result.groupby(['configuration', 'sensor', 'measure']).bits.agg(
        mean='mean', minimum='min', maximum='max', repetitions='count').reset_index()
    summary.to_csv(OUT / 'normalisation_summary.csv', index=False)
    scales = pd.DataFrame({
        'variable': core.COLS,
        'development_sd': dev[core.COLS].std().to_numpy(),
        'analysis_sd': data.iloc[core.START:][core.COLS].std().to_numpy(),
    })
    scales['analysis_to_development_ratio'] = scales.analysis_sd / scales.development_sd
    scales.to_csv(OUT / 'scale_comparison.csv', index=False)
    return a, b


def neighbourhood_checks(a, b):
    """Inspect the actual six-coordinate joint representation with max norm.

    This is an independent geometric diagnostic, not a replacement for JIDT's
    MI/CMI calculation or a calibration of that estimator's bias.
    """
    rows = []
    for label, matrix in [('A_development_fixed', a), ('B_analysis_rescaled_same_noise', b)]:
        for index in [1, 2]:
            joint = matrix[:, [index, 0, 3, 4, 5, 6]]
            tree = cKDTree(joint)
            distances, neighbours = tree.query(joint, k=5, p=np.inf, workers=1)
            # Nonzero seeded noise removes exact ties. Query returns self first.
            assert np.array_equal(neighbours[:, 0], np.arange(len(joint)))
            lags = np.abs(neighbours[:, 1:] - np.arange(len(joint))[:, None])
            for window in [4, 36, 144, 288]:
                ids = np.arange(len(joint))
                excluded = np.minimum(window, ids) + np.minimum(window, len(joint)-1-ids)
                rows.append({
                    'configuration': label, 'sensor': core.COLS[index],
                    'n': len(joint), 'neighbours': 4, 'window_samples': window,
                    'window_minutes': window * 10,
                    'fraction_of_four_nearest_within_window': float((lags <= window).mean()),
                    'fraction_of_all_candidates_within_window': float((excluded / (len(joint)-1)).mean()),
                })
    pd.DataFrame(rows).to_csv(OUT / 'neighbour_time_diagnostic.csv', index=False)


def describe_household(data):
    analysis = data.iloc[core.START:].copy()
    analysis['hour'] = analysis.date.dt.hour
    profile = analysis.groupby('hour').Appliances.agg(
        mean_Wh_per_10min='mean', median_Wh_per_10min='median', n='size').reset_index()
    profile.to_csv(OUT / 'hourly_demand_profile.csv', index=False)
    correlations = []
    for sensor in SENSORS + ['rv1']:
        correlations.append({'sensor': sensor, 'n': len(analysis),
            'pearson_r': analysis[sensor].corr(analysis.Appliances),
            'spearman_rho': analysis[sensor].corr(analysis.Appliances, method='spearman')})
    pd.DataFrame(correlations).to_csv(OUT / 'correlations.csv', index=False)
    energy = analysis.Appliances
    summary = {'n_analysis': len(analysis), 'mean_Wh': float(energy.mean()),
        'median_Wh': float(energy.median()), 'max_Wh': float(energy.max()),
        'sample_skewness': float(energy.skew()),
        'fraction_at_50_or_60_Wh': float(energy.isin([50, 60]).mean()),
        'profile_interpretation': 'Hour-of-day means of 10-minute Wh observations, not hourly sums or causal occupancy estimates.'}
    (OUT / 'household_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    # Airport humidity is interpolated in the source data. Compare long-period
    # means only, without treating it as a colocated ten-minute ground truth.
    airport = []
    for month, frame in analysis.groupby(analysis.date.dt.strftime('%Y-%m')):
        airport.append({'month': month, 'n': len(frame),
            'onsite_RH6_mean_percent': frame.RH_6.mean(),
            'airport_RHout_mean_percent': frame.RH_out.mean(),
            'RH6_at_1_count': int(frame.RH_6.eq(1.).sum())})
    pd.DataFrame(airport).to_csv(OUT / 'humidity_monthly_comparison.csv', index=False)


def export_direct_rq2_table():
    primary = pd.read_csv(OUT / 'primary.csv')
    baseline = pd.read_csv(OUT / 'baseline_sensitivity.csv')
    rows = []
    for sensor in ['T2', 'RH_2']:
        rows.append({'sensor': sensor, 'context': 'None (MI)',
            'bits': primary[(primary.sensor == sensor) & (primary.measure == 'MI')].bits.iloc[0]})
        for label in ['clock', 'outdoor', 'outdoor_clock']:
            value = baseline[(baseline.sensor == sensor) & (baseline.baseline == label)].bits.iloc[0]
            rows.append({'sensor': sensor, 'context': label, 'bits': value})
    pd.DataFrame(rows).to_csv(OUT / 'rq2_context_comparison.csv', index=False)


def extended_neighbour_count_check(data):
    """k sensitivity; keep A and L fixed, report every k.

    This is not parameter selection, a bias correction or a test of zero CMI.
    k=4/8/12 repeat existing checks; k=20/40 are added without cherry-picking.
    """
    a = core.prepare(data, data.iloc[:core.DEV])[core.START:]
    rows = []
    for k in [4, 8, 12, 20, 40]:
        for index in [1, 2, 7]:
            rows.append({'sensor': core.COLS[index], 'measure': 'CMI',
                'configuration': 'A_development_fixed', 'context': 'outdoor_clock',
                'n': len(a), 'k': k, 'L': 144, 'seed': 5030,
                'bits': core.estimate(a[:, index], a[:, 0], a[:, 3:7], k=k, L=144)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'extended_k_sensitivity.csv', index=False)
    print('Extended k sensitivity:', result.to_dict(orient='records'), flush=True)


def main():
    core.main()  # Parses --jvm and --surrogates, starts the JVM and reruns A.
    data = read_data()
    a, b = normalisation_checks(data)
    neighbourhood_checks(a, b)
    describe_household(data)
    export_direct_rq2_table()
    extended_neighbour_count_check(data)
    extended_analysis.main(data)
    supplementary_gbm.main()
    update_audit()
    print('Diagnostics complete', flush=True)


def update_audit():
    audit_path = OUT / 'audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    audit['diagnostics'] = {
        'primary_configuration': 'A_development_fixed',
        'A_B_pairing': 'B is an affine rescaling of the exact already-noisy A analysis matrix',
        'C_internal_noise': 'JIDT 1.6.1 NORMALISE=true, NOISE_LEVEL_TO_ADD=1e-8; five unseeded repetitions',
        'neighbour_diagnostic': 'scipy cKDTree, max norm, six-coordinate joint representation, self excluded',
        'inference': 'see significance_tests'}
    audit['k_sensitivity'] = {'extended_k_values': [4, 8, 12, 20, 40],
        'primary_changed': False,
        'interpretation': 'Sensitivity only; no k selection.'}
    audit['significance_tests'] = {
        'rq1': 'circular-shift p-values, S=999, Holm across four sensors',
        'rq2': 'local conditional permutation (Runge 2018, k_perm=5, candidates outside +-L) and circular shift, S=999',
        'family': 'Holm across the six planned primary tests (4 MI + 2 CMI)',
        'persistence_test': 'CMI at L=0/6/24/48 h against 199 day-shifted sources',
        'transfer_entropy': 'I(X_t; Y_t+1 | Y_t..t-2, Z_t+1), k=4, random-permutation vs circular-shift nulls, S=199',
        'te_robustness': 'E->RH_2 at +-24 h: 999 shifts; lags 20/30/60 min; k=8; context without RH_6; E->T2 lags 30/60 min',
        'te_sign_check': 'hour-demeaned correlation of E_t with later RH_2/T2 change (descriptive)',
        'checkpoints': 'results/checkpoints/*.npz allow interrupted runs to resume with identical results',
        'supplementary': 'scikit-learn gradient boosting under interval/day/week splits (not an information estimate)'}
    audit['transfer_entropy_checks'] = {
        'te_drift_checks': 'E->RH_2 against shifts restricted to 1-7 days (S=999) and with a 1-h target history; RH_2->E with 1-7-day shifts',
        'te_phase_check': 'E->RH_2 against all whole-day circular shifts, on the full TE sample and on the first 93 complete days (13,392 rows) where every shift keeps every row clock slot',
        'interpretation': 'TE reported as exploratory predictive information, not causal effect'}
    audit['surrogate_checks'] = {
        'local_permutation_diagnostics': 'share of swaps from candidate ranks 1-5, 6-55, beyond 55 in the pool, outside the pool; pool sizes; context distances',
        'rq2_detectable_excess': 'null 95th percentile minus null mean of the local-permutation distributions (a property of the reference, not a power analysis)',
        'calibration': '100 IAAFT-based null sources per test (E-like for TE; RH_2-like and T2-like for RQ2), 19 surrogates each, false-positive rate at 0.05 with Clopper-Pearson CI and rank uniformity',
        'calibrated_comparison': 'real statistic recomputed with the same 19 orderings as the synthetic null sources; reported as an empirical tail fraction relative to the generator'}
    audit_path.write_text(json.dumps(audit, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
