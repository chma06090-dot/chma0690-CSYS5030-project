# Reproduce the JIDT analysis

All mutual information (MI), conditional mutual information (CMI) and transfer entropy (TE) values are computed by the bundled, unmodified JIDT 1.6.1 (KSG estimators). Significance tests use JIDT's native `computeSignificance(int[][] newOrderings)` with explicit, seeded orderings.

## Run

Use Python 3.12, Java 8 or later and the packages in `requirements.txt`. From the repository root:

```powershell
python -m pip install -r code/requirements.txt
python code/analyse.py
python code/make_figures.py
```

If Java is not found automatically:

```powershell
python code/analyse.py --jvm 'C:\path\to\jdk\jre\bin\server\jvm.dll'
```

Newer Windows JDKs often use `jdk\bin\server\jvm.dll`. With Java 8 on Windows, an ASCII-only Python/JPype installation path avoids a possible `UnsatisfiedLinkError`. Inputs are located relative to the source files, so the working directory can differ. Run in a **copy** of the repository: the scripts overwrite `results/` and `figures/`. To check a fresh run against the committed results: `python code/compare_results.py COPY/results results` (only the two `normalisation_*` files should differ, because configuration C uses JIDT's unseeded noise).

Runtime: the 999-surrogate RQ1/RQ2 tests, the persistence sweep, the TE tests and the synthetic-null checks dominate. On a 2-core machine the full run takes about 3–3.5 hours; more cores are faster (`NUM_THREADS=4`). Long tests are checkpointed, so an interrupted run can simply be restarted.

## Source organisation

- `base_analysis.py`: data audit, preparation (seeded ±5 Wh dequantisation of energy, development-period scaling, seeded 1e-8 tie noise), primary MI/CMI (k = 4, Theiler window ±144 samples = ±24 h), parameter/seed/jitter checks, monthly/hourly/discrete checks, **RQ1 circular-shift significance test (S = 999, Holm across four sensors)** and IID estimator checks.
- `analyse.py`: entry point. Runs the base analysis, then the A/B/C scaling comparison, the nearest-neighbour time diagnostic, the household description, k = 4–40 sensitivity, then `extended_analysis.py` and `supplementary_gbm.py`.
- `extended_analysis.py`:
  - **RQ2 significance**: local conditional permutation (after Runge 2018: source values reassigned preferentially among the five nearest unused context neighbours outside ±24 h, falling back to the next unused candidate anywhere in its pool of about 260–340 nearest context matches outside ±24 h, and then to any unused time outside ±24 h, so that each surrogate is a true permutation) and circular shift, S = 999 each; also without RH_6. Transfer entropy is exploratory and measures predictive information transfer, not causal effect.
  - **Holm family** over the six planned primary tests (4 MI + 2 CMI): `primary_tests_holm.csv`.
  - **Persistence test**: CMI at Theiler windows 0, 6, 24 and 48 h against 199 day-shifted sources: `persistence_sweep.csv`.
  - **Conditional TE**, I(X_t ; Y_{t+1} | Y_t, Y_{t−1}, Y_{t−2}, Z_{t+1}) with Z = outdoor sensors + clock, for E→T2, E→RH_2, T2→E, RH_2→E and the control rv1→E; random-permutation and circular-shift nulls (S = 199): `transfer_entropy.csv`.
  - **TE robustness** for the one flow that survives ±24 h exclusion (E → RH_2): 999 shifts, lags 20/30/60 min, k = 8, context without RH_6; and the E → T2 lag profile: `transfer_entropy_robustness.csv`. A descriptive sign check (TE has no sign): `transfer_entropy_sign_check.csv`.
  - **Further TE checks** of the exploratory E → RH_2 result: shifts restricted to 1–7 days (seasonal drift), a one-hour target history (embedding) and the reverse direction (`transfer_entropy_drift_checks.csv`); a test against all whole-day shifts on the full TE sample (13,523 rows, where wrapped-around rows are misaligned by 130 min) and on the first 93 complete days (13,392 rows, where every whole-day shift keeps every row's clock slot) (`transfer_entropy_phase_check.csv`).
  - **Local-permutation diagnostics**: share of swaps from candidate ranks 1–5, 6–55, farther within the pool, or outside it; pool sizes; context distances (`local_permutation_diagnostics.csv`). The RQ2 detectable excess, i.e. the null 95th percentile minus the null mean (`rq2_detectable_excess.csv`; a property of the reference, not a power analysis).
  - **Calibration** (design and reading rule fixed before running) of the TE shift test and the RQ2 local-permutation test on synthetic null sources (IAAFT-based): 100 E-like sources for TE and 100 RH_2-like plus 100 T2-like sensors for RQ2, 19 surrogates each (`surrogate_calibration.csv`, `surrogate_calibration_ranks.csv`, per-source standardised excesses in `surrogate_calibration_scores.csv`). The RQ2 local-permutation null proved imbalanced for persistent sensors (rank uniformity rejected), so its p-values are treated as diagnostic. Each real statistic is also recomputed with the same 19 orderings and ranked among the synthetic null sources of the same kind, tail fraction = (1 + #null ≥ z)/101 (`calibrated_comparison.csv`, columns `z_matched_19`, `p_vs_synthetic_null`; the values from the full 199/999 surrogates are kept as `z_full_S`, `p_vs_synthetic_null_unmatched`). These tail fractions are relative to the stated generators, not model-free p-values; the E-like reference is matched only for E → RH_2.
  - **ψ(N) offset**: JIDT 1.6.1's KSG MI keeps ψ(N) when a Theiler window is set (see the TODO in `MutualInfoCalculatorMultiVariateKraskov1.java`). The exact average offset (0.031 bits here) is reported and subtracted descriptively in `shift_reference.csv`; it shifts observed and surrogate MI equally, so p-values are unchanged.
- `supplementary_gbm.py`: scikit-learn gradient boosting under random-row, whole-day and whole-week splits, with permutation importance. It does not need the JVM and is **not** an information-theoretic estimate.
- `make_figures.py`: ten figures (PNG + PDF) generated directly from the result tables.
- `infodynamics.jar`, `JIDT_source_1.6.1.zip`, `license-gplv3.txt`: third-party JIDT binary, source and licence (https://github.com/jlizier/jidt/releases/tag/v1.6.1).

## Seeds and reproducibility

Preparation seed 5030; RQ1/RQ2 shifts 5130; local permutations 5230/5231; persistence sweep 5330; TE 5430–5435; synthetic null sources 6000–6599; GBM 5030–5032. All outputs except configuration C (JIDT's unseeded internal noise, five saved runs) are deterministic.

Long tests save each finished test to `results/checkpoints/*.npz`; an interrupted run resumes from them with identical results. Delete `results/checkpoints/` to recompute everything from scratch.

## Interpretation notes

- p = (1 + b)/(S + 1), b = number of surrogates at least as large as the observed value.
- Circular shifts preserve each series' persistence and daily structure but assume the shifted alignment is otherwise exchangeable; seasonal drift makes shift p-values approximate.
- Negative CMI/TE estimates are finite-sample estimator bias (population values are ≥ 0). The surrogates pass through the same estimator, which removes constant offsets but does not by itself guarantee a valid null (see the synthetic-null checks).
- The analysis window (N = 13,526) follows 5,920 development rows and a 289-row gap; it is a descriptive sample, not a forecasting test set.

Data: UCI Appliances Energy Prediction, https://doi.org/10.24432/C5VC8G, CC BY 4.0. Full method and results: `../METHODS_AND_RESULTS.md`.
