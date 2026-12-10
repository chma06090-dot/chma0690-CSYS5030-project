"""Compare a fresh end-to-end run with the results committed in this repository.

Usage:
    python code/compare_results.py FRESH_COPY/results results

Expected differences: normalisation_comparison.csv / normalisation_summary.csv
(configuration C uses JIDT's unseeded internal noise) and audit.json (run times,
software versions). Everything else is seeded and should match to numerical
precision.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

fresh, sub = Path(sys.argv[1]), Path(sys.argv[2])
expected = {'normalisation_comparison.csv', 'normalisation_summary.csv'}
bad = []
for f in sorted(sub.glob('*.csv')):
    g = fresh / f.name
    if not g.exists():
        print(f'MISSING   {f.name}'); bad.append(f.name); continue
    a, b = pd.read_csv(g), pd.read_csv(f)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        print(f'SHAPE     {f.name}: {a.shape} vs {b.shape}'); bad.append(f.name); continue
    num = a.select_dtypes('number').columns
    d = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
    same_text = a.drop(columns=num).fillna('').astype(str).equals(b.drop(columns=num).fillna('').astype(str))
    ok = d <= 1e-9 and same_text
    tag = 'OK' if ok else ('EXPECTED' if f.name in expected else 'DIFFERS')
    print(f'{tag:<9} {f.name}: max |diff| = {d:.2e}')
    if not ok and f.name not in expected:
        bad.append(f.name)
print('\nAll seeded outputs match.' if not bad else f'\nCheck these files: {bad}')
