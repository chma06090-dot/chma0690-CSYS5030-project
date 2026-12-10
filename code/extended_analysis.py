"""Extended analysis: significance for RQ2, the persistence test and lagged information.

Called from analyse.py after the base analysis (the JVM is already running).
All MI, CMI and TE values are computed by the unmodified JIDT 1.6.1 KSG
estimators through base_analysis.calculator(); surrogate distributions use
JIDT's native computeSignificance(int[][] newOrderings) interface.

Three surrogate schemes are used, each reordering only the source variable:
  * circular shift (>= 1 day): keeps the source's own persistence and daily
    structure but breaks its alignment with energy;
  * local conditional permutation (Runge 2018): swaps source values only
    between times with similar context Z (outside the temporal exclusion
    window), so it also keeps the source-context relationship -> CMI null;
  * random permutation: JIDT's default for TE; destroys persistence.
"""
import numpy as np
import pandas as pd
import jpype
from scipy.spatial import cKDTree
import base_analysis as core

OUT = core.OUT
LN2 = core.LN2
MIN_SHIFT = 145           # > 1 day, as in the base RQ1 test
S_TEST = 999              # planned tests
S_SWEEP = 199             # descriptive reference ranges across windows
S_TE = 199                # 9-dimensional TE estimates are slower
K_PERM = 5                # Runge (2018) local-permutation neighbourhood
CONTEXT = [3, 4, 5, 6]    # T6, RH_6, sin, cos
CONTEXT_NO_RH6 = [3, 5, 6]


def holm(pvalues):
    p = np.asarray(pvalues, float); order = np.argsort(p); m = len(p)
    adjusted = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx]); adjusted[idx] = min(1.0, running)
    return adjusted


CHECKPOINTS = OUT / 'checkpoints'


def run_test(make_calc, make_orders, key):
    """Observed value, surrogate distribution and p for one test.

    Each finished test is saved to results/checkpoints/<key>.npz so that an
    interrupted run resumes (all orderings are seeded, so results are
    identical). Delete the folder to recompute everything.
    """
    path = CHECKPOINTS / f'{key}.npz'
    if path.exists():
        saved = np.load(path)
        return float(saved['observed']), saved['dist'], float(saved['p'])
    calc = make_calc()
    observed = float(calc.computeAverageLocalOfObservations()) / LN2
    result = calc.computeSignificance(jpype.JArray(jpype.JInt, 2)(make_orders().astype(np.int32)))
    dist = np.asarray(result.distribution) / LN2
    p = (1 + int((dist >= observed).sum())) / (len(dist) + 1)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    np.savez(path, observed=observed, dist=dist, p=p)
    return observed, dist, p


class Lazy:
    """Build an ordering set only if a test actually needs it."""
    def __init__(self, build):
        self.build, self.value = build, None

    def __call__(self):
        if self.value is None:
            self.value = self.build()
        return self.value


def shift_orders(n, S, seed):
    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(MIN_SHIFT, n - MIN_SHIFT), size=S, replace=False)
    return (np.arange(n)[None, :] + shifts[:, None]) % n


def random_orders(n, S, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n) for _ in range(S)])


def local_permutation_orders(z, S, L, seed, k_perm=K_PERM, reserve=50):
    """Runge-style local permutations among context neighbours.

    Candidates must lie outside +-L samples, matching the estimator's temporal
    exclusion; otherwise persistent series would be 'permuted' with themselves.
    Each surrogate is a true permutation (no duplicated source values).
    """
    n = len(z)
    _, idx = cKDTree(z).query(z, k=2 * L + 1 + k_perm + reserve, p=np.inf)
    admissible = [row[np.abs(row - i) > L] for i, row in enumerate(idx)]
    rng = np.random.default_rng(seed)
    orders = np.empty((S, n), dtype=np.int32)
    for s in range(S):
        used = np.zeros(n, bool); perm = np.empty(n, dtype=np.int64)
        for i in rng.permutation(n):
            first = admissible[i][:k_perm]
            choice = -1
            for j in first[rng.permutation(len(first))]:
                if not used[j]:
                    choice = j; break
            if choice < 0:
                for j in admissible[i][k_perm:]:
                    if not used[j]:
                        choice = j; break
            if choice < 0:   # rare: pick any unused time outside the window
                free = np.flatnonzero(~used & (np.abs(np.arange(n) - i) > L))
                if len(free) == 0:
                    free = np.flatnonzero(~used)
                choice = free[rng.integers(len(free))]
            perm[i] = choice; used[choice] = True
        orders[s] = perm
    return orders


def rq2_significance(a):
    """Formal RQ2 tests at the primary setting (k=4, L=24 h, outdoors + clock)."""
    n = len(a); rows = []; dists = []
    local = Lazy(lambda: local_permutation_orders(a[:, CONTEXT], S_TEST, core.L, seed=5230))
    local_no_rh6 = Lazy(lambda: local_permutation_orders(a[:, CONTEXT_NO_RH6], S_TEST, core.L, seed=5231))
    shifts = Lazy(lambda: shift_orders(n, S_TEST, seed=5130))
    for c in [1, 2, 7]:
        for label, cols, orders in [('local_permutation', CONTEXT, local),
                                    ('circular_shift', CONTEXT, shifts),
                                    ('local_permutation_no_RH6', CONTEXT_NO_RH6, local_no_rh6)]:
            observed, dist, p = run_test(lambda: core.calculator(a[:, c], a[:, 0], a[:, cols]), orders,
                                         f'rq2_{core.COLS[c]}_{label}')
            rows.append({'sensor': core.COLS[c], 'context': 'T6_clock' if cols is CONTEXT_NO_RH6 else 'outdoor_clock',
                         'null': label, 'observed_bits': observed, 'null_mean': dist.mean(),
                         'null_q025': np.quantile(dist, .025), 'null_q975': np.quantile(dist, .975),
                         'p_value': p, 'S': len(dist), 'k': 4, 'L': core.L, 'n': n})
            dists.extend({'sensor': core.COLS[c], 'null': label, 'bits': v} for v in dist)
            print('RQ2 test', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'rq2_significance.csv', index=False)
    pd.DataFrame(dists).to_csv(OUT / 'rq2_null_distributions.csv', index=False)
    return pd.DataFrame(rows)


def primary_family(rq2):
    """Holm across the six planned primary tests (4 MI + 2 CMI)."""
    ref = pd.read_csv(OUT / 'shift_reference.csv').set_index('sensor')
    rows = [{'question': 'RQ1', 'test': 'MI, circular shift', 'sensor': s,
             'estimate_bits': ref.loc[s, 'observed'], 'p_value': ref.loc[s, 'p_value']}
            for s in ['T2', 'RH_2', 'T6', 'RH_6']]
    sel = rq2[(rq2.null == 'local_permutation') & rq2.sensor.isin(['T2', 'RH_2'])]
    rows += [{'question': 'RQ2', 'test': 'CMI, local permutation', 'sensor': r.sensor,
              'estimate_bits': r.observed_bits, 'p_value': r.p_value} for r in sel.itertuples()]
    family = pd.DataFrame(rows)
    family['holm_adjusted_p'] = holm(family.p_value)
    family['reject_at_familywise_0.05'] = family.holm_adjusted_p < .05
    family.to_csv(OUT / 'primary_tests_holm.csv', index=False)
    print(family, flush=True)


def persistence_sweep(a):
    """Is the apparent CMI at small windows reproduced by day-shifted sensors?"""
    n = len(a); rows = []
    shifts = Lazy(lambda: shift_orders(n, S_SWEEP, seed=5330))
    for c in [1, 2]:
        for L in [0, 36, 144, 288]:
            observed, dist, p = run_test(lambda: core.calculator(a[:, c], a[:, 0], a[:, CONTEXT], L=L), shifts,
                                         f'sweep_{core.COLS[c]}_L{L}')
            rows.append({'sensor': core.COLS[c], 'L_samples': L, 'L_hours': L / 6,
                         'observed_bits': observed, 'shift_mean': dist.mean(),
                         'shift_q025': np.quantile(dist, .025), 'shift_q975': np.quantile(dist, .975),
                         'p_value': p, 'S': len(dist)})
            print('Persistence sweep', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'persistence_sweep.csv', index=False)


def te_inputs(a, src, dst, k_hist=3, u=1, context=CONTEXT):
    """TE_{src->dst} = I(src_{t+1-u} ; dst_{t+1} | dst_t, dst_{t-1}, dst_{t-2}, Z_{t+1}).

    u is the source-target delay in samples (u = 1: ten minutes)."""
    t = np.arange(max(k_hist - 1, u - 1), len(a) - 1)
    history = np.column_stack([a[t - j, dst] for j in range(k_hist)])
    cond = np.column_stack([history, a[t + 1][:, context]])
    return a[t + 1 - u, src], a[t + 1, dst], cond


def lagged_information(a):
    """Conditional transfer entropy, 10-minute source-target lag, with three nulls."""
    rows = []
    pairs = [(0, 1), (0, 2), (1, 0), (2, 0), (7, 0)]
    for src, dst in pairs:
        x, y, z = te_inputs(a, src, dst)
        n = len(x)
        settings = [(0, 'random_permutation', Lazy(lambda: random_orders(n, S_TE, 5430))),
                    (0, 'circular_shift', Lazy(lambda: shift_orders(n, S_TE, 5431)))]
        if src != 7:
            settings.append((core.L, 'circular_shift', Lazy(lambda: shift_orders(n, S_TE, 5432))))
        for L, label, orders in settings:
            observed, dist, p = run_test(lambda: core.calculator(x, y, z, L=L), orders,
                                         f'te_{core.COLS[src]}_to_{core.COLS[dst]}_L{L}_{label}')
            rows.append({'source': core.COLS[src], 'target': core.COLS[dst], 'L_samples': L,
                         'null': label, 'observed_bits': observed, 'null_mean': dist.mean(),
                         'null_q975': np.quantile(dist, .975), 'p_value': p, 'S': len(dist),
                         'k_history': 3, 'source_lag_samples': 1, 'conditioned_on': 'T6,RH_6,sin,cos at t+1',
                         'n': n})
            print('TE', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'transfer_entropy.csv', index=False)


def te_robustness(a):
    """Checks on the one flow that survives the +-24 h persistence-preserving
    test (E -> RH_2), plus the lag profile of E -> T2 (heat may act slower)."""
    rows = []
    checks = [  # (src, dst, u, k, context label, S, seed)
        (0, 2, 1, 4, 'outdoor_clock', S_TEST, 5433),
        (0, 2, 2, 4, 'outdoor_clock', S_TE, 5432), (0, 2, 3, 4, 'outdoor_clock', S_TE, 5432),
        (0, 2, 6, 4, 'outdoor_clock', S_TE, 5432), (0, 2, 1, 8, 'outdoor_clock', S_TE, 5432),
        (0, 2, 1, 4, 'T6_clock', S_TE, 5432),
        (0, 1, 3, 4, 'outdoor_clock', S_TE, 5432), (0, 1, 6, 4, 'outdoor_clock', S_TE, 5432)]
    for src, dst, u, k, ctx_label, S, seed in checks:
        ctx = CONTEXT if ctx_label == 'outdoor_clock' else CONTEXT_NO_RH6
        x, y, z = te_inputs(a, src, dst, u=u, context=ctx)
        n = len(x)
        observed, dist, p = run_test(lambda: core.calculator(x, y, z, k=k, L=core.L),
                                     Lazy(lambda: shift_orders(n, S, seed)),
                                     f'te_rob_{core.COLS[src]}_to_{core.COLS[dst]}_u{u}_k{k}_{ctx_label}_S{S}')
        rows.append({'source': core.COLS[src], 'target': core.COLS[dst], 'lag_minutes': 10 * u, 'k': k,
                     'context': ctx_label, 'L_samples': core.L, 'null': 'circular_shift', 'S': len(dist),
                     'observed_bits': observed, 'null_mean': dist.mean(), 'null_q975': np.quantile(dist, .975),
                     'excess_over_null_mean': observed - dist.mean(), 'p_value': p, 'n': n})
        print('TE robustness', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'transfer_entropy_robustness.csv', index=False)


def near_shift_orders(n, S, seed, max_shift=1008):
    """Circular shifts of 1-7 days in either direction: misaligned but within
    the same season, so slow drift is largely shared by observed and surrogates."""
    rng = np.random.default_rng(seed)
    pool = np.concatenate([np.arange(MIN_SHIFT, max_shift + 1), n - np.arange(MIN_SHIFT, max_shift + 1)])
    shifts = rng.choice(pool, size=S, replace=False)
    return (np.arange(n)[None, :] + shifts[:, None]) % n


def te_drift_checks(a):
    """Checks of the exploratory E -> RH_2 result against the two main objections:
    seasonal drift (shifts restricted to 1-7 days) and target under-embedding
    (one-hour target history); the reverse direction is tested the same way."""
    rows = []
    checks = [(0, 2, 3, 'near_shift_1to7d', S_TEST, 5434), (0, 2, 6, 'circular_shift', S_TE, 5432),
              (2, 0, 3, 'near_shift_1to7d', S_TE, 5435)]
    for src, dst, k_hist, null, S, seed in checks:
        x, y, z = te_inputs(a, src, dst, k_hist=k_hist)
        n = len(x)
        make = (lambda: near_shift_orders(n, S, seed)) if null.startswith('near') else (lambda: shift_orders(n, S, seed))
        observed, dist, p = run_test(lambda: core.calculator(x, y, z, L=core.L), Lazy(make),
                                     f'te_drift_{core.COLS[src]}_to_{core.COLS[dst]}_h{k_hist}_{null}_S{S}')
        rows.append({'source': core.COLS[src], 'target': core.COLS[dst], 'target_history': k_hist, 'null': null,
                     'S': len(dist), 'observed_bits': observed, 'null_mean': dist.mean(),
                     'null_q975': np.quantile(dist, .975), 'excess_over_null_mean': observed - dist.mean(), 'p_value': p})
        print('TE drift check', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'transfer_entropy_drift_checks.csv', index=False)


def local_permutation_diagnostics(a):
    """How local the RQ2 local permutations actually are. Each point's candidate pool
    is its 2L + 1 + K_PERM + 50 nearest context neighbours (max norm) minus those
    within +-L samples (about 260-340 candidates). A swap comes from the five nearest
    admissible candidates if possible, otherwise from the next unused candidate
    anywhere in the pool, and only then from any unused time outside +-L (needed to
    keep each surrogate a true permutation). Four categories are reported: candidate
    ranks 1-5, 6-55, beyond 55 within the pool, and outside the pool."""
    rows = []
    for cols, label, seed in [(CONTEXT, 'outdoor_clock', 5230), (CONTEXT_NO_RH6, 'T6_clock', 5231)]:
        z = a[:, cols]; n = len(z)
        _, idx = cKDTree(z).query(z, k=2 * core.L + 1 + K_PERM + 50, p=np.inf)
        admissible = [row[np.abs(row - i) > core.L] for i, row in enumerate(idx)]
        pool = np.array([len(r) for r in admissible])
        orders = local_permutation_orders(z, 20, core.L, seed=seed)   # first 20 of the 999 surrogates
        counts = np.zeros(4); max_rank = 0
        for o in orders:
            for i in range(n):
                pos = np.flatnonzero(admissible[i] == o[i])
                if len(pos):
                    r = int(pos[0]); max_rank = max(max_rank, r + 1)
                    counts[0 if r < K_PERM else (1 if r < K_PERM + 50 else 2)] += 1
                else:
                    counts[3] += 1
        share = counts / counts.sum()
        rows.append({'context': label, 'surrogates_inspected': len(orders),
                     'share_rank_1_5': share[0], 'share_rank_6_55': share[1],
                     'share_rank_over_55_in_pool': share[2], 'share_outside_pool': share[3],
                     'pool_size_min': int(pool.min()), 'pool_size_median': float(np.median(pool)), 'pool_size_max': int(pool.max()),
                     'max_rank_used': max_rank,
                     'mean_context_distance': np.mean([np.abs(z[o] - z).max(1).mean() for o in orders]),
                     'random_pair_context_distance': np.abs(z[np.random.default_rng(0).permutation(n)] - z).max(1).mean()})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'local_permutation_diagnostics.csv', index=False)


def day_shift_orders(n, max_days=None):
    """All whole-day circular shifts (multiples of 144 samples, both directions).
    The clock phase is preserved exactly only when n is a multiple of 144; otherwise
    the wrapped-around rows are offset by n mod 144 samples (see te_phase_check)."""
    days = np.arange(1, (n // 144) // 2 + 1) if max_days is None else np.arange(1, max_days + 1)
    shifts = np.concatenate([144 * days, n - 144 * days])
    return (np.arange(n)[None, :] + shifts[:, None]) % n


def phase_misaligned_share(orders):
    """Mean share of rows whose source sample comes from a different 10-min clock slot."""
    idx = np.arange(orders.shape[1])[None, :]
    return float(((orders - idx) % 144 != 0).mean())


def te_phase_check(a):
    """E -> RH_2 (+-24 h) against whole-day circular shifts, on two samples: the full
    TE sample (n = 13,523, not a multiple of 144, so wrapped rows lose clock
    alignment by n mod 144 samples) and the first 93 complete days (13,392 rows),
    where every whole-day shift keeps every row's clock slot exactly."""
    x, y, z = te_inputs(a, 0, 2)
    rows = []
    for label, m in [('whole_day_shifts_full_sample', len(x)), ('whole_day_shifts_complete_days', (len(x) // 144) * 144)]:
        xs, ys, zs = x[:m], y[:m], z[:m]
        key = 'te_phase_Appliances_to_RH_2_whole_day_shifts' if m == len(x) else 'te_phase_exact_Appliances_to_RH_2_complete_days'
        orders = day_shift_orders(m)
        observed, dist, p = run_test(lambda: core.calculator(xs, ys, zs, L=core.L), Lazy(lambda: day_shift_orders(m)), key)
        rows.append({'source': 'Appliances', 'target': 'RH_2', 'null': label, 'rows': m, 'S': len(dist),
                     'share_rows_clock_misaligned': phase_misaligned_share(orders),
                     'observed_bits': observed, 'null_mean': dist.mean(), 'null_q975': np.quantile(dist, .975),
                     'excess_over_null_mean': observed - dist.mean(), 'p_value': p})
        print('TE phase check', label, m, p, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'transfer_entropy_phase_check.csv', index=False)


# ---------------------------------------------------------------------------
# Calibration of the surrogate tests (design and reading rule fixed before running)
#
# Question: under a true null with realistic temporal structure, how often do
# the two key tests give p <= 0.05?
#   (1) TE shift test (+-24 h, full circular shifts) used for E -> RH_2.
#       Null sources X* = daily profile of E + E's 7-day trend + IAAFT surrogate
#       of E's residual: same clock profile, slow drift, amplitude distribution
#       and autocorrelation as E, but no fast coupling to RH_2.
#   (2) RQ2 local-permutation CMI test (outdoors + clock).
#       Null sensors X* = linear fit of RH_2 on Z + IAAFT surrogate of the
#       residual: X* depends on Z exactly as the fit does and is independent of
#       E given Z, so H0 holds exactly; persistence is retained.
# Design: 100 null sources per test, S = 19 surrogates each (smallest p = 0.05).
# Report: false-positive rate at alpha = 0.05 with Clopper-Pearson 95% CI, and
# a chi-square test of the uniformity of observed ranks (1..20).
# Pre-specified interpretation: CI containing 0.05 -> no evidence of
# miscalibration at this resolution; CI above 0.05 -> liberal test, treat the
# corresponding p-values as optimistic; CI below 0.05 -> conservative test,
# lower power for detecting effects (relevant to RQ2 non-detection).
# ---------------------------------------------------------------------------
N_CAL, S_CAL = 100, 19



def iaaft(x, rng, iterations=60):
    """Iterative amplitude-adjusted Fourier transform surrogate."""
    amplitudes = np.sort(x); spectrum = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(iterations):
        phases = np.angle(np.fft.rfft(y))
        y = np.fft.irfft(spectrum * np.exp(1j * phases), n=len(x))
        y = amplitudes[np.argsort(np.argsort(y))]
    return y


def calibration_checks(a, data):
    from scipy.stats import beta, chisquare
    d = data.iloc[core.START:].reset_index(drop=True)
    slot = (d.date.dt.hour * 6 + d.date.dt.minute // 10).to_numpy()
    rows, ranks = [], {'te_shift': [], 'rq2_local_permutation': []}
    scores = {'te_shift': [], 'rq2_local_permutation': []}   # standardised excess (observed - null mean)/null SD
    # (1) TE: E-like null sources
    e = a[:, 0]
    profile = pd.Series(e).groupby(slot).transform('mean').to_numpy()
    trend = pd.Series(e - profile).rolling(1008, center=True, min_periods=1).mean().to_numpy()
    resid = e - profile - trend
    _, y, z = te_inputs(a, 0, 2)
    n_te = len(y)
    shifts = Lazy(lambda: shift_orders(n_te, S_CAL, seed=6100))
    for i in range(N_CAL):
        rng = np.random.default_rng(6000 + i)
        fake = profile + trend + iaaft(resid, rng) + rng.normal(0, 1e-8, len(e))
        t = np.arange(2, len(a) - 1)
        observed, dist, p = run_test(lambda: core.calculator(fake[t], y, z, L=core.L), shifts, f'cal_te_{i:03d}')
        ranks['te_shift'].append(1 + int((dist < observed).sum()))
        scores['te_shift'].append((observed - dist.mean()) / dist.std(ddof=1))
    # (2) RQ2: RH_2-like null sensors, conditionally independent of E given Z
    zc = a[:, CONTEXT]; x = a[:, 2]
    design = np.column_stack([np.ones(len(x)), zc])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    fitted = design @ coef; resid_x = x - fitted
    local = Lazy(lambda: local_permutation_orders(zc, S_CAL, core.L, seed=6200))
    for i in range(N_CAL):
        rng = np.random.default_rng(6300 + i)
        fake = fitted + iaaft(resid_x, rng) + rng.normal(0, 1e-8, len(x))
        observed, dist, p = run_test(lambda: core.calculator(fake, a[:, 0], zc), local, f'cal_rq2_{i:03d}')
        ranks['rq2_local_permutation'].append(1 + int((dist < observed).sum()))
        scores['rq2_local_permutation'].append((observed - dist.mean()) / dist.std(ddof=1))
    for test, r in ranks.items():
        r = np.array(r); k = int((r == S_CAL + 1).sum()); m = len(r)
        lo = beta.ppf(0.025, k, m - k + 1) if k > 0 else 0.0
        hi = beta.ppf(0.975, k + 1, m - k) if k < m else 1.0
        counts = np.bincount(r, minlength=S_CAL + 2)[1:]
        rows.append({'test': test, 'null_sources': m, 'surrogates_each': S_CAL,
                     'false_positives_at_0.05': k, 'false_positive_rate': k / m, 'ci95_low': lo, 'ci95_high': hi,
                     'rank_uniformity_chi2_p': chisquare(counts).pvalue})
        print('Calibration', rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'surrogate_calibration.csv', index=False)
    pd.DataFrame(ranks).to_csv(OUT / 'surrogate_calibration_ranks.csv', index=False)
    pd.DataFrame(scores).to_csv(OUT / 'surrogate_calibration_scores.csv', index=False)


def calibration_t2like(a):
    """RQ2 calibration with T2-like null sensors (T2 fitted on Z + IAAFT residual),
    same 19 local-permutation orderings as the RH_2-like set, so that T2 is
    compared with a reference of its own kind."""
    from scipy.stats import beta, chisquare
    zc = a[:, CONTEXT]; x = a[:, 1]
    design = np.column_stack([np.ones(len(x)), zc])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    fitted = design @ coef; resid_x = x - fitted
    local = Lazy(lambda: local_permutation_orders(zc, S_CAL, core.L, seed=6200))
    r, sc = [], []
    for i in range(N_CAL):
        rng = np.random.default_rng(6500 + i)
        fake = fitted + iaaft(resid_x, rng) + rng.normal(0, 1e-8, len(x))
        observed, dist, p = run_test(lambda: core.calculator(fake, a[:, 0], zc), local, f'cal_rq2_t2like_{i:03d}')
        r.append(1 + int((dist < observed).sum())); sc.append((observed - dist.mean()) / dist.std(ddof=1))
    r = np.array(r); k = int((r == S_CAL + 1).sum()); m = len(r)
    row = {'test': 'rq2_local_permutation_T2like', 'null_sources': m, 'surrogates_each': S_CAL,
           'false_positives_at_0.05': k, 'false_positive_rate': k / m,
           'ci95_low': beta.ppf(0.025, k, m - k + 1) if k > 0 else 0.0,
           'ci95_high': beta.ppf(0.975, k + 1, m - k) if k < m else 1.0,
           'rank_uniformity_chi2_p': chisquare(np.bincount(r, minlength=S_CAL + 2)[1:]).pvalue}
    summ = pd.read_csv(OUT / 'surrogate_calibration.csv')
    summ = pd.concat([summ[summ.test != row['test']], pd.DataFrame([row])], ignore_index=True)
    summ.to_csv(OUT / 'surrogate_calibration.csv', index=False)
    for name, v in [('surrogate_calibration_ranks.csv', r), ('surrogate_calibration_scores.csv', sc)]:
        t = pd.read_csv(OUT / name); t['rq2_local_permutation_T2like'] = v; t.to_csv(OUT / name, index=False)
    print('Calibration', row, flush=True)


def calibrated_comparison(a):
    """Place each real test's standardised excess z = (observed - null mean)/null SD
    within the same statistic for 100 synthetic null sources of the same kind
    (E-like for TE; T2-like or RH_2-like for RQ2). The real statistic is
    recomputed with exactly the 19 orderings used for the synthetic sources, so
    both sides of the comparison are the same statistic. The result is an
    empirical tail fraction relative to the stated generator, not a
    model-free p-value. The real z from the full 199/999 surrogates is kept
    as a sensitivity column (unmatched)."""
    null = pd.read_csv(OUT / 'surrogate_calibration_scores.csv')
    tail = lambda ref, zz: (1 + int((ref >= zz).sum())) / (len(ref) + 1)
    zs = lambda o, d: (o - d.mean()) / d.std(ddof=1)
    rows = []
    for src, dst in [(0, 1), (0, 2), (1, 0), (2, 0)]:
        x, y, z = te_inputs(a, src, dst); n = len(x)
        o_f, d_f, _ = run_test(lambda: core.calculator(x, y, z, L=core.L), Lazy(lambda: shift_orders(n, S_TE, 5432)),
                               f'te_{core.COLS[src]}_to_{core.COLS[dst]}_L{core.L}_circular_shift')
        o_m, d_m, p_m = run_test(lambda: core.calculator(x, y, z, L=core.L), Lazy(lambda: shift_orders(n, S_CAL, seed=6100)),
                                 f'matched_te_{core.COLS[src]}_to_{core.COLS[dst]}')
        ref = null.te_shift.to_numpy()
        rows.append({'test': 'TE shift', 'source': core.COLS[src], 'target': core.COLS[dst], 'reference': 'E-like',
                     'null_sources': len(ref), 'z_matched_19': zs(o_m, d_m), 'p_vs_synthetic_null': tail(ref, zs(o_m, d_m)),
                     'z_full_S': zs(o_f, d_f), 'S_full': len(d_f), 'p_vs_synthetic_null_unmatched': tail(ref, zs(o_f, d_f))})
    zc = a[:, CONTEXT]
    local = Lazy(lambda: local_permutation_orders(zc, S_CAL, core.L, seed=6200))
    sig = pd.read_csv(OUT / 'rq2_null_distributions.csv'); obs = pd.read_csv(OUT / 'rq2_significance.csv')
    for sensor, col, refcol, refname in [('T2', 1, 'rq2_local_permutation_T2like', 'T2-like'),
                                         ('RH_2', 2, 'rq2_local_permutation', 'RH_2-like')]:
        o_m, d_m, p_m = run_test(lambda: core.calculator(a[:, col], a[:, 0], zc), local, f'matched_rq2_{sensor}')
        d_f = sig[(sig.sensor == sensor) & (sig.null == 'local_permutation')].bits.to_numpy()
        o_f = obs[(obs.sensor == sensor) & (obs.null == 'local_permutation')].observed_bits.iloc[0]
        ref = null[refcol].to_numpy(); ref_rh = null.rq2_local_permutation.to_numpy()
        rows.append({'test': 'RQ2 local permutation', 'source': sensor, 'target': 'Appliances | Z', 'reference': refname,
                     'null_sources': len(ref), 'z_matched_19': zs(o_m, d_m), 'p_vs_synthetic_null': tail(ref, zs(o_m, d_m)),
                     'z_full_S': zs(o_f, d_f), 'S_full': len(d_f), 'p_vs_synthetic_null_unmatched': tail(ref_rh, zs(o_f, d_f))})
    pd.DataFrame(rows).to_csv(OUT / 'calibrated_comparison.csv', index=False)
    print(pd.DataFrame(rows).to_string(), flush=True)


def rq2_detectable_excess():
    """Smallest excess over the null centre that the RQ2 local-permutation test
    would flag at alpha = 0.05 (null 95th percentile minus null mean)."""
    d = pd.read_csv(OUT / 'rq2_null_distributions.csv')
    rows = []
    for sensor in ['T2', 'RH_2']:
        v = d[(d.sensor == sensor) & (d.null == 'local_permutation')].bits.to_numpy()
        rows.append({'sensor': sensor, 'null_mean': v.mean(), 'null_q95': np.quantile(v, .95),
                     'detectable_excess_bits': np.quantile(v, .95) - v.mean()})
    pd.DataFrame(rows).to_csv(OUT / 'rq2_detectable_excess.csv', index=False)


def te_sign_check(data):
    """TE gives no sign. Descriptive check of direction: correlation between
    E_t and the later change in RH_2 / T2, after removing hour-of-day means."""
    d = data.iloc[core.START:].reset_index(drop=True)
    E, hour = d.Appliances.to_numpy(float), d.date.dt.hour.to_numpy()
    rows = []
    for sensor in ['RH_2', 'T2']:
        x = d[sensor].to_numpy(float)
        for u in [1, 2, 3, 6]:
            change, e, hh = x[u:] - x[:-u], E[:-u], hour[:-u]
            demean = lambda v: v - pd.Series(v).groupby(hh).transform('mean').to_numpy()
            rows.append({'sensor': sensor, 'lag_minutes': 10 * u,
                         'corr_E_with_later_change': np.corrcoef(e, change)[0, 1],
                         'corr_hour_demeaned': np.corrcoef(demean(e), demean(change))[0, 1]})
    pd.DataFrame(rows).to_csv(OUT / 'transfer_entropy_sign_check.csv', index=False)


def offset_adjusted_mi():
    """JIDT 1.6.1 keeps psi(N) when a Theiler window is set (source TODO in
    MutualInfoCalculatorMultiVariateKraskov1). The exact average difference
    mean[psi(N) - psi(N - e_i)] is a constant for a given N and L, so it shifts
    observed and surrogate MI equally (p-values unchanged)."""
    ref = pd.read_csv(OUT / 'shift_reference.csv')
    n = 13526; idx = np.arange(n); e = np.minimum(core.L, idx) + np.minimum(core.L, n - 1 - idx)
    from scipy.special import digamma
    offset = float((digamma(n) - digamma(n - e)).mean() / LN2)
    ref['psiN_offset_bits'] = offset
    ref['observed_offset_adjusted'] = ref.observed - offset
    ref['null_mean_offset_adjusted'] = ref.null_mean - offset
    ref.to_csv(OUT / 'shift_reference.csv', index=False)


def main(data):
    a = core.prepare(data, data.iloc[:core.DEV])[core.START:]
    offset_adjusted_mi()
    rq2 = rq2_significance(a)
    primary_family(rq2)
    persistence_sweep(a)
    lagged_information(a)
    te_robustness(a)
    te_sign_check(data)
    te_drift_checks(a)
    local_permutation_diagnostics(a)
    te_phase_check(a)
    rq2_detectable_excess()
    calibration_checks(a, data)
    calibration_t2like(a)
    calibrated_comparison(a)
