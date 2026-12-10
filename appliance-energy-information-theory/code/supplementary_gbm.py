"""Supplementary check linking the information results to the motivating study.

Candanedo et al. (2017) ranked living-room humidity highly in a gradient-boosting
model trained on a random 75/25 split of ten-minute rows. This script asks how
much of such a model's test skill, and of RH_2's apparent importance, depends on
test rows having temporal neighbours in the training set. It is NOT an
information-theoretic estimate and does not reproduce the original caret model.

Run: python code/supplementary_gbm.py   (no JVM needed)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def main():
    d = pd.read_csv(ROOT / 'data/energydata_complete.csv', parse_dates=['date'])
    d['NSM'] = d.date.dt.hour * 3600 + d.date.dt.minute * 60   # seconds from midnight, as in [1]
    d['day_of_week'] = d.date.dt.dayofweek
    features = [c for c in d.columns if c not in ['date', 'Appliances']]
    X = d[features].to_numpy(float); y = d.Appliances.to_numpy(float); n = len(d)
    day = (d.date.dt.normalize() - d.date.dt.normalize().iloc[0]).dt.days.to_numpy()
    rows = []
    for seed in range(3):
        rng = np.random.default_rng(5030 + seed)
        splits = {'random_10min_rows': rng.permutation(n)[:int(.75 * n)]}
        for block, label in [(1, 'whole_days'), (7, 'whole_weeks')]:
            groups = day // block; unique = np.unique(groups)
            chosen = rng.permutation(unique)[:int(round(.75 * len(unique)))]
            splits[label] = np.flatnonzero(np.isin(groups, chosen))
        for label, train in splits.items():
            test = np.setdiff1d(np.arange(n), train)
            model = HistGradientBoostingRegressor(max_iter=500, learning_rate=.05, random_state=0)
            model.fit(X[train], y[train])
            r2 = r2_score(y[test], model.predict(X[test]))
            imp = permutation_importance(model, X[test], y[test], n_repeats=5, random_state=0)
            ranking = pd.Series(imp.importances_mean, index=features).rank(ascending=False)
            rows.append({'split': label, 'seed': 5030 + seed, 'n_train': len(train), 'n_test': len(test),
                         'test_R2': r2, 'RH_2_rank': int(ranking['RH_2']), 'T2_rank': int(ranking['T2']),
                         'rv1_rank': int(ranking['rv1']), 'n_features': len(features)})
            print('GBM check', rows[-1], flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'supplementary_gbm_splits.csv', index=False)
    summary = result.groupby('split', sort=False).agg(
        mean_test_R2=('test_R2', 'mean'), min_test_R2=('test_R2', 'min'), max_test_R2=('test_R2', 'max'),
        RH_2_ranks=('RH_2_rank', lambda s: ' '.join(map(str, s))),
        rv1_ranks=('rv1_rank', lambda s: ' '.join(map(str, s)))).reset_index()
    summary.to_csv(OUT / 'supplementary_gbm_summary.csv', index=False)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
