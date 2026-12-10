# Indoor sensors and appliance energy use — methods and results

## Summary

- **RQ1 (marginal information).** With 999 circular-shift surrogates, T2 (p = 0.041) and T6 (p = 0.035) are nominally significant, RH_6 is borderline (p = 0.051) and RH_2 is not (p = 0.722). After Holm correction no sensor is significant (shift p-values assume approximate stationarity). Living-room humidity has the lowest estimate (0.018 bits), so the initial expectation that RH_2 is informative is not supported.
- **RQ2 (added information).** Given outdoor conditions and clock time, both indoor CMI estimates are ≤ 0 and non-significant under a local conditional permutation test (p = 1.000 for T2, 0.690 for RH_2) and, as a sensitivity check, a circular-shift test (shifting X also breaks its dependence on Z, so this tests a broader null than conditional independence and is not used as RQ2 evidence). Point estimates stay near zero without the suspect RH_6 channel, for k = 4–40 (at most +0.0047 bits; point estimates only, not tested at every k), and across ten seeds, ±1 Wh dequantisation and JIDT's built-in scaling/noise. Because the synthetic-null checks below show the local-permutation reference is imbalanced for persistent sensors, its p-values are treated as diagnostic. Both tested values lie below their null means. The references' upper 5% thresholds lie about 0.006 bits above their means; this describes the reference distribution, not a power-based minimum detectable effect or a confidence bound. The result is no reliable evidence of added information, not proof of conditional independence. On 100 synthetic RH_2-like and 100 T2-like sensors that are independent of E given Z, the local-permutation test gave 7 and 11 false positives at 0.05 (the T2-like 95% CI, 0.06–0.19, lies above 0.05), and its p-values were far from uniform: 58 and 45 null sensors fell below all their surrogates, because permuting destroys the sensor's persistence and shifts the null upwards. Compared with null sensors of their own kind, using the same 19 orderings on both sides, T2 and RH_2 are typical (empirical tail fractions 0.85 and 0.27). These fractions are relative to the stated generator, not model-free p-values.
- **Persistence test (key insight).** Without temporal exclusion the CMI jumps to 0.133 (T2) and 0.166 (RH_2) bits, but the same sensors circularly shifted by at least a day (no longer aligned with current energy) score 0.159 and 0.165. Under this estimator the shifted sensors reproduce the apparent information, showing how strongly temporal structure (persistence, shared daily cycle and trend) can drive the estimate; no alignment-specific contribution is established.
- **Exploratory follow-up (transfer entropy; predictive information transfer, not causal effect [16]).** Without exclusion, JIDT's default random-permutation null declares every energy↔sensor flow significant, but persistence-preserving shift surrogates reproduce them. With a ±24 h window one direction keeps predictive information: appliance energy → later living-room humidity (p = 0.005 with 199 shifts, Holm over four directions 0.020; 0.001 with 999 shifts; 0.001 with shifts restricted to 1–7 days; 0.005 with a one-hour target history). It also exceeds all 92 whole-day shifts computed on the first 93 complete days (13,392 rows), where every shift keeps every row's clock slot (p = 0.011, the smallest possible). It holds at 20–30 min lags, for k = 8 and without RH_6, and the TE comparison does not detect it at 60 min, although the hour-demeaned correlation with the later humidity change is still positive there (the two statistics answer different questions). The four-direction test uses S = 199, and the context is taken at the target time (Z at t + 1), so this is conditional predictive information given that context, not a deployable forecast. A circular shift keeps E's own temporal structure but also breaks E's link to humidity's past and to the context, so it is not a full conditional-independence test of TE = 0; the result is an exploratory sign under this reference. The raw TE estimate is close to zero (−0.0023 bits); the signal is its position 0.0065 bits above the shift reference, i.e. small. On 100 synthetic null sources with E's daily profile, drift and autocorrelation, the shift test gave 9 false positives at 0.05 (95% CI 0.04–0.16: consistent with 0.05 but imprecise, possibly mildly liberal; mean standardised excess +0.33), and E → RH_2's standardised excess, recomputed with the same 19 shifts (z = +3.42), was placed among them (empirical tail fraction 0.010). No TE was detected for T2 or in the reverse direction (RH_2 → E with 1–7-day shifts: p = 0.17); non-detection does not show absence, and a difference between directions was not tested.
- **Supplementary model check.** Gradient-boosting test R² falls from 0.48 (random ten-minute rows) to 0.17 (whole days held out) and -0.17 (whole weeks), reflecting both temporal similarity and distribution change, while RH_2 ranks 2nd–3rd in permutation importance in eight of nine split/seed runs (6th in one): model importance describes model use, not information. This is not a replication of Candanedo et al. and does not show that their study had leakage.

## Questions, motivation and related work

Appliances release heat, cooking/washing/drying release moisture, and occupants drive both, so living-room temperature T2 and relative humidity RH_2 could carry information about appliance energy E (Wh per ten-minute interval). Candanedo et al. (2017) [1] found RH_2 almost uncorrelated with E (r ≈ −0.06) but highly ranked in a gradient-boosting model trained on a random 75/25 split (caret `createDataPartition`, 10-fold CV). Other studies of the same data ask different questions: correlation/regression comparisons [2] and daily sequences predicting daily energy [3]. Information-theoretic feature relevance is inherently conditional [4], and normalised MI has been used to select inputs for building thermal models [5]. Random cross-validation on dependent time series places temporal neighbours in training; blocked schemes are recommended [6].

- RQ1: Which of T2, RH_2, T6, RH_6 share information with current E? (Initial expectation: RH_2 is informative.)
- RQ2: Does T2 or RH_2 add information beyond the outdoor sensors and clock time, Z = (T6, RH_6, sin θ, cos θ), θ = 2π × fractional hour / 24?
- Follow-up suggested by the results: is there lagged, directed information (transfer entropy) between E and the living-room sensors?

## Data

UCI Appliances Energy Prediction [7] (CC BY 4.0): 19,735 regular ten-minute records, 11 Jan 2016 17:00 – 27 May 2016 18:00, no missing values. Rows 0–5,919 are the development period (they only fix scaling); a 289-row gap follows; rows 6,209–19,734 (N = 13,526, from 23 Feb 19:50) are the analysis sample. No analysis rows are removed. E has 10 Wh increments; median 60 Wh, max 900 Wh, skewness 3.57; 41.9% of readings are 50 or 60 Wh. Mean E rises from 50 Wh (03:00) to 185 Wh (18:00).

The house is a passive-house design with heat-recovery ventilation (90–95 % efficiency), mostly wood-stove heating and four occupants [1]. T6/RH_6 are outside, on the north side of the building. Development autocorrelation after 24 h is 0.69 (T2) and 0.68 (RH_2).

**RH_6 data quality.** In May, RH_6 equals its 1 % floor in 31.3% of readings while the airport monthly mean is 71%; the on-site monthly mean falls from 62.8 % (Feb) to 21.3 % (May) while the airport stays at 71–81 %. Outdoor humidity of 1 % is implausible in Belgium, so saturation is suspected; the airport is a different, interpolated location and not ground truth, so a fault is not proven. As planned, RH_6 is kept in the primary context; RQ2 is repeated with Z = (T6, sin θ, cos θ).

## Methods

**Estimator.** JIDT 1.6.1 [8, 15], unmodified: `MutualInfoCalculatorMultiVariateKraskov1` (KSG [9]) and `ConditionalMutualInfoCalculatorMultiVariateKraskov1` (Frenzel–Pompe [10]); k = 4; `DYN_CORR_EXCL` = 144 samples (Theiler window ±24 h [11]); `NORMALISE` = false, `NOISE_LEVEL_TO_ADD` = 0; nats → bits.

**Preparation (fixed before any test).** Seed 5030: E receives independent U(−5, 5) Wh dequantisation; all variables are standardised by development means/SDs; Gaussian tie noise (SD 1e-8). The same prepared matrix is used for all estimates and surrogates. JIDT's own normalisation and noise (configuration C, `normalisation_comparison.csv`) lead to the same conclusions; the seeded preparation is used so that every value reproduces exactly, because JIDT 1.6.1's internal noise is unseeded.

**Significance.** All surrogates use JIDT's `computeSignificance(int[][] newOrderings)`, which reorders the source only. p = (1 + b)/(S + 1).
- Circular shift by at least 145 samples (> 1 day), S = 999: keeps each sensor's persistence and daily structure, breaks its alignment with E [14]. Used for RQ1 and as a secondary RQ2 test. Assumes the shifted alignment is otherwise exchangeable (approximate stationarity).
- Local conditional permutation, S = 999 (after Runge 2018 [13]): for each time (in random order), the source value is taken preferentially from one of the five nearest context neighbours (max norm in Z) that lie outside ±24 h and are still unused; if all five are used, from the next unused candidate anywhere in its pool (the 2L + 1 + 5 + 50 = 344 nearest context neighbours minus those within ±24 h, i.e. 256–342 candidates, median 309), and otherwise from any unused time outside ±24 h, so that each surrogate is a true permutation. Diagnostics on 20 surrogates (`local_permutation_diagnostics.csv`): 70% of swaps come from candidate ranks 1–5, 23% from ranks 6–55, 4.4% from farther within the pool and 2.2% from outside it (T6 + clock context: 82/14/2.5/1.4%); mean context distance 0.31 versus 3.10 for random pairs. The scheme keeps most of the source–context relationship but does not preserve the source's serial dependence; the synthetic-null checks below show its reference is imbalanced for persistent sensors.
- Holm correction over the six planned primary tests (4 MI + 2 CMI).

**Persistence test.** CMI given Z at Theiler windows 0, 6, 24, 48 h, each against 199 day-shifted sources.

**Transfer entropy (exploratory, result-motivated; not part of the original plan).** TE_X→Y = I(X_t ; Y_t+1 | Y_t, Y_t−1, Y_t−2, Z_t+1) [12], computed with the same CMI estimator (k = 4), for E→T2, E→RH_2, T2→E, RH_2→E and the control rv1→E; at 0 h against random permutations (JIDT's default null) and circular shifts, and at ±24 h against circular shifts; S = 199 each.

**Controls and checks.** rv1 (a random variable supplied with the data) is processed identically. Twenty IID Gaussian common-driver simulations (N = 4,000, L = 0) give MI 0.205 (true 0.208), null CMI -0.0011 (true 0) and alternative CMI 0.289 (true 0.288).

**JIDT ψ(N) term.** With a Theiler window, JIDT 1.6.1's KSG-MI still adds ψ(N) rather than ψ(N − e_i) (see the TODO in `MutualInfoCalculatorMultiVariateKraskov1.java`). The exact average difference here is 0.031 bits. It is the same constant for observed and surrogate MI (p-values unchanged) and it does not enter the CMI formula. rv1's MI (0.027 bits) is almost exactly this constant.

## RQ1 results: marginal information (bits)

| Sensor | MI | Shift mean | Shift 95th pct | p | Holm p (6 tests) | Holm p (RQ1 only) | Net of ψ(N) term | r | ρ |
|---|---|---|---|---|---|---|---|---|---|
| T2 | 0.0879 | 0.0476 | 0.0861 | 0.041 | 0.210 | 0.140 | 0.0570 | +0.131 | +0.294 |
| RH_2 | 0.0176 | 0.0346 | 0.0815 | 0.722 | 1.000 | 0.722 | -0.0133 | -0.059 | -0.110 |
| T6 | 0.0858 | 0.0375 | 0.0819 | 0.035 | 0.210 | 0.140 | 0.0549 | +0.176 | +0.311 |
| RH_6 | 0.1105 | 0.0550 | 0.1102 | 0.051 | 0.210 | 0.140 | 0.0796 | -0.169 | -0.311 |
| rv1 | 0.0267 | 0.0305 | 0.0435 | 0.682 | — | — | -0.0042 | -0.013 | -0.012 |

Shift surrogates: S = 999. Holm is applied, as planned, across the six primary tests (4 MI + 2 CMI); the within-RQ1 adjustment is shown for comparison (rv1 is a control). "Net of ψ(N) term" subtracts the constant 0.031 bits.

## RQ2 results: added information (bits)

Point estimates, identical rows, k = 4, L = ±24 h:

| Context | T2 | RH_2 |
|---|---|---|
| Clock (sin, cos) | -0.0271 | -0.0258 |
| Outdoors (T6, RH_6) | -0.0321 | -0.0425 |
| Outdoors + clock (primary) | -0.0278 | -0.0041 |
| T6 + clock (RH_6 dropped) | -0.0112 | -0.0215 |

Planned tests (S = 999), reported as diagnostic. The local permutation was the planned conditional-independence test (and is the one in the Holm family), but the synthetic-null checks show its reference is imbalanced for persistent sensors, so it does not support a confirmatory conclusion; the circular shift also breaks X's dependence on Z, so it tests the broader null X ⊥ (E, Z) and is reported only as a sensitivity check:

| Sensor | Context | Null | CMI | Null mean | Null 97.5% | p |
|---|---|---|---|---|---|---|
| T2 | outdoor_clock | local_permutation | -0.0278 | -0.0087 | -0.0013 | 1.000 |
| T2 | outdoor_clock | circular_shift | -0.0278 | -0.0138 | 0.0107 | 0.836 |
| T2 | T6_clock | local_permutation_no_RH6 | -0.0112 | -0.0102 | 0.0004 | 0.568 |
| RH_2 | outdoor_clock | local_permutation | -0.0041 | -0.0023 | 0.0055 | 0.690 |
| RH_2 | outdoor_clock | circular_shift | -0.0041 | -0.0172 | 0.0103 | 0.167 |
| RH_2 | T6_clock | local_permutation_no_RH6 | -0.0215 | -0.0067 | 0.0037 | 1.000 |
| rv1 | outdoor_clock | local_permutation | 0.0067 | -0.0002 | 0.0067 | 0.026 |
| rv1 | outdoor_clock | circular_shift | 0.0067 | -0.0012 | 0.0063 | 0.021 |
| rv1 | T6_clock | local_permutation_no_RH6 | -0.0023 | 0.0004 | 0.0094 | 0.744 |

The noise control rv1 gives p = 0.026 (local permutation) and 0.021 (shift) in the primary context, but 0.744 without RH_6. rv1 is i.i.d. (lag-1 autocorrelation ≈ 0.004), so this is most plausibly a chance result (about 1 in 40); the two tests share the same observed value, so they are not independent evidence. It is a reminder not to over-read single p-values near 0.05; the indoor sensors are far from that threshold.

Holm family of the six planned primary tests:

| Question | Test | Sensor | Estimate | p | Holm p |
|---|---|---|---|---|---|
| RQ1 | MI, circular shift | T2 | 0.0879 | 0.041 | 0.210 |
| RQ1 | MI, circular shift | RH_2 | 0.0176 | 0.722 | 1.000 |
| RQ1 | MI, circular shift | T6 | 0.0858 | 0.035 | 0.210 |
| RQ1 | MI, circular shift | RH_6 | 0.1105 | 0.051 | 0.210 |
| RQ2 | CMI, local permutation | T2 | -0.0278 | 1.000 | 1.000 |
| RQ2 | CMI, local permutation | RH_2 | -0.0041 | 0.690 | 1.000 |

Negative estimates are finite-sample bias of the six-dimensional estimator (population CMI ≥ 0); the local-permutation null passes through the same estimator and is itself centred below zero; using the same estimator removes constant offsets but does not by itself guarantee a valid null (see the synthetic-null checks).

Robustness of the primary CMI:

| k | T2 | RH_2 | rv1 |
|---|---|---|---|
| 4 | -0.0278 | -0.0041 | +0.0067 |
| 8 | -0.0093 | +0.0021 | +0.0025 |
| 12 | -0.0011 | +0.0011 | +0.0044 |
| 20 | +0.0034 | -0.0001 | +0.0045 |
| 40 | +0.0047 | -0.0030 | +0.0021 |

- Ten dequantisation seeds: T2 [-0.0315, -0.0264], RH_2 [-0.0047, -0.0003]; ±1 Wh: -0.0270 / -0.0028.
- Scaling/noise workflows (mean CMI): A development scaling -0.0278 / -0.0041; B analysis rescaling -0.0288 / -0.0022; C JIDT built-in NORMALISE + NOISE (five runs) -0.0285 / -0.0024.
- Hourly aggregation (2,254 complete hours, L = 24 h): T2 0.0065, RH_2 −0.0025.

## Persistence test

| Sensor | Window (h) | Observed CMI | Shift mean | Shift 2.5% | Shift 97.5% | p |
|---|---|---|---|---|---|---|
| T2 | 0 | 0.1333 | 0.1591 | 0.1435 | 0.1738 | 1.000 |
| T2 | 6 | -0.0298 | -0.0169 | -0.0474 | 0.0114 | 0.835 |
| T2 | 24 | -0.0278 | -0.0145 | -0.0436 | 0.0127 | 0.855 |
| T2 | 48 | -0.0259 | -0.0215 | -0.0544 | 0.0044 | 0.655 |
| RH_2 | 0 | 0.1661 | 0.1653 | 0.1504 | 0.1774 | 0.480 |
| RH_2 | 6 | -0.0057 | -0.0195 | -0.0458 | 0.0048 | 0.160 |
| RH_2 | 24 | -0.0041 | -0.0177 | -0.0441 | 0.0077 | 0.190 |
| RH_2 | 48 | -0.0091 | -0.0220 | -0.0495 | 0.0027 | 0.195 |

At 0 h, the same sensors circularly shifted by at least a day (no longer aligned with current E) reach the same CMI as the real sensors. In the six-coordinate joint space, 77.9% (T2) and 80.2% (RH_2) of each point's four nearest neighbours lie within ±40 min, although such times are only 0.059% of candidates. Slowly varying sensors can act as time proxies in nearest-neighbour estimation, letting the estimator exploit E's short-term memory.

## Follow-up: transfer entropy (bits)

| Source | Target | Window | Null | TE | Null mean | Null 97.5% | p |
|---|---|---|---|---|---|---|---|
| E | T2 | 0 h | random_permutation | 0.0053 | -0.0061 | -0.0042 | 0.005 |
| E | T2 | 0 h | circular_shift | 0.0053 | 0.0054 | 0.0075 | 0.530 |
| E | T2 | ±24 h | circular_shift | -0.0079 | -0.0077 | -0.0044 | 0.575 |
| E | RH_2 | 0 h | random_permutation | 0.0135 | -0.0052 | -0.0027 | 0.005 |
| E | RH_2 | 0 h | circular_shift | 0.0135 | 0.0133 | 0.0162 | 0.485 |
| E | RH_2 | ±24 h | circular_shift | -0.0023 | -0.0088 | -0.0054 | 0.005 |
| T2 | E | 0 h | random_permutation | 0.0464 | -0.0040 | 0.0005 | 0.005 |
| T2 | E | 0 h | circular_shift | 0.0464 | 0.0514 | 0.0550 | 0.995 |
| T2 | E | ±24 h | circular_shift | -0.0150 | -0.0159 | -0.0091 | 0.395 |
| RH_2 | E | 0 h | random_permutation | 0.0540 | -0.0039 | 0.0003 | 0.005 |
| RH_2 | E | 0 h | circular_shift | 0.0540 | 0.0500 | 0.0554 | 0.100 |
| RH_2 | E | ±24 h | circular_shift | -0.0128 | -0.0167 | -0.0107 | 0.115 |
| rv1 | E | 0 h | random_permutation | -0.0035 | -0.0038 | 0.0006 | 0.445 |
| rv1 | E | 0 h | circular_shift | -0.0035 | -0.0042 | 0.0003 | 0.405 |

Random permutations destroy the source's persistence, so at 0 h they declare every flow significant; persistence-preserving shifts reproduce the observed values. The rv1 control (no persistence) behaves the same under both nulls. With ±24 h exclusion, E → RH_2 exceeds every day-shifted surrogate (Holm over the four ±24 h directions: E → T2 0.79, E → RH_2 0.020, T2 → E 0.79, RH_2 → E 0.35). Raw TE values are negative because of estimator bias; the result is a comparison relative to the chosen reference (excess over the null mean, 0.0065 bits), not a positive amount of information flow. The primary lag (10 min), target history (3) and four directions were fixed before testing; the other lags, k, history and null variants below are follow-up checks, all reported.

Checks against seasonal drift and target under-embedding (`transfer_entropy_drift_checks.csv`):

| Source | Target | Target history | Null | S | TE | Excess over null mean | p |
|---|---|---|---|---|---|---|---|
| E | RH_2 | 3 | near_shift_1to7d | 999 | -0.0023 | 0.0063 | 0.001 |
| E | RH_2 | 6 | circular_shift | 199 | -0.0037 | 0.0042 | 0.005 |
| RH_2 | E | 3 | near_shift_1to7d | 199 | -0.0128 | 0.0036 | 0.175 |

Robustness of the surviving flow and the E → T2 lag profile (±24 h, circular-shift null):

| Source | Target | Lag (min) | k | Context | S | TE | Excess over null mean | p |
|---|---|---|---|---|---|---|---|---|
| E | RH_2 | 10 | 4 | outdoor_clock | 999 | -0.0023 | 0.0064 | 0.001 |
| E | RH_2 | 20 | 4 | outdoor_clock | 199 | 0.0011 | 0.0100 | 0.005 |
| E | RH_2 | 30 | 4 | outdoor_clock | 199 | 0.0020 | 0.0110 | 0.005 |
| E | RH_2 | 60 | 4 | outdoor_clock | 199 | -0.0070 | 0.0020 | 0.125 |
| E | RH_2 | 10 | 8 | outdoor_clock | 199 | -0.0003 | 0.0041 | 0.005 |
| E | RH_2 | 10 | 4 | T6_clock | 199 | -0.0102 | 0.0041 | 0.025 |
| E | T2 | 30 | 4 | outdoor_clock | 199 | -0.0065 | 0.0012 | 0.235 |
| E | T2 | 60 | 4 | outdoor_clock | 199 | -0.0066 | 0.0010 | 0.280 |

TE carries no sign. A descriptive check (`transfer_entropy_sign_check.csv`) shows the direction is positive: the hour-demeaned correlation between E_t and the later change in RH_2 is +0.12, +0.20, +0.22, +0.13 at 10/20/30/60 min (T2: +0.05, +0.07, +0.08, +0.08, not significant in TE once T2's own history and the context are known). High appliance use tends to be followed by a rise in living-room humidity. This is predictive, not causal: occupant activities such as cooking or washing may drive both [16].

Phase-preserving check (`transfer_entropy_phase_check.csv`). Applied to all 13,523 TE rows, whole-day circular shifts misalign the wrapped-around rows by 13 clock slots (130 min), because this is not a multiple of 144: on average 25% of rows per shift (p = 0.011). On the first 93 complete days (13,392 rows), all 92 whole-day shifts keep every row's clock slot exactly: E → RH_2 (raw TE −0.0012 bits on this sample) still exceeds every surrogate (p = 0.011; excess +0.0082 bits).

Multiplicity: TE is exploratory. Four directions were pre-set, but several lags, k, histories, contexts and nulls were then examined as checks. Holm over the four directions does not cover every choice; the result is reported as a robust-looking exploratory signal, not a confirmed effect.

## Synthetic-null stress tests of the surrogate tests

Design, written into `extended_analysis.calibration_checks` before running: 100 synthetic null sources per test, 19 surrogates each (smallest p = 0.05), false-positive rate at α = 0.05 with a Clopper–Pearson 95% CI, and a chi-square test of rank uniformity.

- TE shift test: null sources = E's daily profile + E's 7-day rolling trend + an IAAFT surrogate of E's residual (same value distribution and autocorrelation), so they share E's clock pattern, slow drift and memory but have no fast coupling to RH_2.
- RQ2 local-permutation test: null sensors = linear fit of RH_2 on Z + an IAAFT surrogate of the residual, so they are exactly independent of E given Z while keeping RH_2-like persistence. The same construction is used for T2 (T2-like null sensors, seeds 6500–6599, same 19 orderings); this sensor-matched set was added after the first results rather than pre-specified.

| Test | Null sources | False positives | Rate | 95% CI low | 95% CI high | Rank-uniformity p |
|---|---|---|---|---|---|---|
| te_shift | 100 | 9 | 0.090 | 0.042 | 0.164 | 0.419 |
| rq2_local_permutation | 100 | 7 | 0.070 | 0.029 | 0.139 | < 0.001 |
| rq2_local_permutation_T2like | 100 | 11 | 0.110 | 0.056 | 0.188 | < 0.001 |

Pre-specified reading: a CI containing 0.05 means no evidence of miscalibration at this resolution; a CI above 0.05 means a liberal test (p-values optimistic); a CI below 0.05 means a conservative test (lower power).

Results. The **TE shift test** shows no evidence of miscalibration at this resolution: its false-positive rate CI contains 0.05 (but is wide, so this is not a demonstration of equivalence) and ranks are compatible with uniformity (p = 0.42), although ranks lean slightly towards small p-values (18 of 100 at p ≤ 0.10; mean standardised excess +0.33), i.e. mildly liberal. The **RQ2 local-permutation test** passes the false-positive criterion only by accident: its ranks are grossly non-uniform (p < 0.001), with 58 RH_2-like null sensors below all surrogates and 7 above all (mean standardised excess −2.49); the T2-like set shows the same pattern (45 below all, 11 above all; rank-uniformity p < 0.001), and its false-positive rate, 11/100 (95% CI 0.06–0.19), lies above 0.05: for T2-like sensors the test is also liberal in its upper tail. The null is thus unreliable in both directions for persistent sensors. Permuting a persistent sensor among context matches removes its serial structure, and the KSG estimator then gives systematically higher CMI for the surrogates; the null is mis-centred. Its p-values are therefore not used as primary RQ2 evidence. Instead each real statistic is placed within the distribution of the same standardised statistic for 100 null sources of the same kind (E-like for TE; T2-like or RH_2-like for RQ2). The real statistic is recomputed with exactly the 19 orderings used for the null sources, so both sides are the same statistic (values from the real tests' full 199/999 surrogates are kept below as an unmatched sensitivity column). The result is an empirical tail fraction relative to the stated generator (`calibrated_comparison.csv`). The E-like synthetic sources were built for E → RH_2; the rows for the other three directions use the same reference and are shown for comparison only, not as matched calibrations:

| Test | Source | Target | Null generator | z (same 19 orderings) | Tail fraction | z (full 199/999 surrogates) | Tail fraction (unmatched) |
|---|---|---|---|---|---|---|---|
| TE shift | Appliances | T2 | E-like | -0.62 | 0.812 | -0.11 | 0.604 |
| TE shift | Appliances | RH_2 | E-like | +3.42 | 0.010 | +3.88 | 0.010 |
| TE shift | T2 | Appliances | E-like | +0.80 | 0.347 | +0.29 | 0.535 |
| TE shift | RH_2 | Appliances | E-like | +0.63 | 0.396 | +1.15 | 0.238 |
| RQ2 local permutation | T2 | Appliances | Z | T2-like | -5.69 | 0.851 | -5.16 | 0.822 |
| RQ2 local permutation | RH_2 | Appliances | Z | RH_2-like | -0.47 | 0.267 | -0.46 | 0.267 |

Limits of the check: it covers the TE shift test and the RQ2 local-permutation test only (not the RQ1 MI shift tests); with 19 surrogates per source it checks error control at the 0.05 level only, not at p = 0.005 or at the Holm thresholds; stationary IAAFT residuals do not reproduce every nonstationary feature of the record; the RQ2 null sensors use a linear dependence on Z; 19 surrogates per source make each standardised excess noisy; and 100 sources give a resolution of about 0.01. The tail fractions therefore support, but do not establish, the conclusions within the tested null models.

The distance from each RQ2 reference's mean to its 95th percentile (`rq2_detectable_excess.csv`; a property of the reference, not a power-based minimum detectable effect) is 0.0059 bits for T2 and 0.0065 for RH_2.

## Supplementary model check (not an information estimate)

scikit-learn `HistGradientBoostingRegressor` (500 iterations, learning rate 0.05) on all 29 inputs (lights, all room sensors, weather, rv1/rv2, seconds from midnight, day of week), 75 % train; permutation importance on the test rows (5 repeats).

| Split | Seed | Test R² | RH_2 rank | T2 rank | rv1 rank |
|---|---|---|---|---|---|
| random_10min_rows | 5030 | 0.457 | 6 | 23 | 29 |
| whole_days | 5030 | 0.119 | 2 | 20 | 24 |
| whole_weeks | 5030 | -0.331 | 3 | 5 | 18 |
| random_10min_rows | 5031 | 0.482 | 2 | 17 | 29 |
| whole_days | 5031 | 0.183 | 2 | 9 | 28 |
| whole_weeks | 5031 | -0.043 | 2 | 8 | 25 |
| random_10min_rows | 5032 | 0.505 | 2 | 24 | 28 |
| whole_days | 5032 | 0.194 | 3 | 17 | 29 |
| whole_weeks | 5032 | -0.145 | 2 | 9 | 17 |

Test skill depends strongly on the evaluation design. The drop from random rows to held-out days and weeks reflects both temporal similarity between neighbouring rows and distribution change across days and weeks; it is not attributed to leakage alone. RH_2 keeps a high relative importance rank even when out-of-sample performance is poor; a relative rank is neither an effect size nor information about energy. This is not a replication of the original caret model and does not show that the original study was flawed.

## Interpretation

- **The house.** Demand is spiky (to 900 Wh per 10 min) on a low base. Living-room humidity tends to rise 10–30 minutes after high appliance use and the TE comparison does not detect it at one hour although the descriptive correlation stays positive, consistent with moisture from cooking, washing and drying, although occupant behaviour and ventilation could drive both. No comparable TE was detected for T2 under the tested settings, plausibly because the passive-house envelope, heat-recovery ventilation and wood-stove heating smooth room temperature. The selected contemporaneous and lagged tests did not establish predictive value of RH_2 for energy beyond outdoor conditions and clock time.
- **The puzzle.** Without temporal exclusion RH_2 shows the largest apparent CMI (0.166 bits), and a day-shifted RH_2 scores the same, so under this estimator the apparent information is reproduced without alignment to current energy. A random split of ten-minute rows similarly leaves temporal neighbours in training (an analogy, not an identical procedure). High importance under random splits therefore need not indicate information about energy.
- **Strength of evidence.** Holm-corrected tests, persistence-preserving nulls, an estimator validated on known MI/CMI, synthetic-null stress tests of both key surrogate tests (which exposed a mis-centred conditional permutation null, so the RQ2 statistics are read against same-kind synthetic nulls), and many robustness checks. Limits: shift nulls assume approximate stationarity and the calibration sources are only partly nonstationary; non-detection in RQ2 is not evidence of independence (no power analysis was done); monthly point estimates differ (RH_2 CMI +0.021 bits in April but negative in the other months; with no monthly tests and noisy small-sample estimates this shows only that the full-period estimate need not represent every month); TE is exploratory, with several directions, lags and settings examined; KSG bias grows in 6–9 dimensions; one house, February–May; RH_6 is suspect.
- **Next steps.** Larger calibration and power studies, including nonstationary null sources; blocked/chronological model evaluation; event-level TE with occupancy information; multiple houses and seasons; on-site check of RH_6.
- **Lesson.** Marginal relevance, conditional information and lagged predictive information answer different questions. In this household, temporal persistence distorts both the estimates (through temporal neighbours) and permutation-based nulls (by removing serial structure), so temporal exclusion and synthetic-null stress tests of the surrogates are a minimum before reading any of them as sensor value; they do not by themselves guarantee a valid null. Relevance is conditional [4] and, here, also temporal: MI-based input selection for buildings [5] and random-split model importance [6] can reward persistence rather than information.

## Planned and added analyses

Planned before any test: KSG MI/CMI with k = 4 (8, 12 and up to 40 checked), a Theiler window with 2L sensitivity, seeds 5030–5039, ±1 Wh dequantisation, S = 999 surrogates, Holm over the six primary tests, local conditional permutations for CMI [13], the rv1 negative control, three-bin MI and hourly aggregation. All surrogates use JIDT's native `computeSignificance` interface. Block-bootstrap drift bands were considered but not built; IID estimator checks were run instead.

Added after seeing the results: the persistence test, conditional transfer entropy with its robustness checks (reported as an exploratory follow-up), the synthetic-null checks of the two key surrogate tests, and the supplementary model check.

## Reproduction

See `code/README.md`. Every value in `results/` was produced by the code in `code/` with the unmodified JIDT 1.6.1 jar. A fresh end-to-end run from empty `results/` and `figures/` folders reproduced every seeded output exactly; only configuration C, which uses JIDT's unseeded internal noise, varies (by at most 0.0024 bits).
