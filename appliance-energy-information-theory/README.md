# Do indoor sensors carry information about appliance energy use?

An information-theoretic study of one passive house: mutual information, conditional mutual information and transfer entropy between indoor sensors and appliance energy, estimated with [JIDT](https://github.com/jlizier/jidt) on the UCI *Appliances Energy Prediction* data.

The short answer: once temporal neighbours are excluded, living-room humidity and temperature show no reliable information about current appliance energy beyond outdoor conditions and time of day. Most of the information they appear to carry comes from their slow, persistent dynamics. There is one exploratory directed signal: appliance energy predicts the next change in living-room humidity.

## The question

Appliances release heat, cooking, washing and drying release moisture, and occupants drive both. So living-room temperature (T2) and relative humidity (RH_2) could carry information about appliance energy (E, Wh per ten minutes).

The original study of this dataset raises a puzzle. Candanedo et al. (2017) found RH_2 almost uncorrelated with E (r ≈ −0.06), yet it ranked near the top of a gradient-boosting model trained on a random 75/25 split of ten-minute rows. Does RH_2 really tell us something about energy use?

- **RQ1, marginal information.** Which of T2, RH_2, T6 and RH_6 (outdoor) share information with current E? Initial expectation: RH_2 is informative.
- **RQ2, added information.** Do T2 or RH_2 add information beyond outdoor conditions and clock time, Z = (T6, RH_6, sin θ, cos θ)?
- **Follow-up suggested by the results.** Is there lagged, directed information (transfer entropy) between E and the living-room sensors?

## Data

The data are 19,735 regular ten-minute records from 11 January to 27 May 2016, with no missing values. The first 5,920 rows only fix the scaling. After a 289-row gap, the remaining N = 13,526 rows (23 February to 27 May) form the analysis sample.

![Daily demand profile](figures/01_daily_demand_profile.png)

Demand is spiky on a low base: the median is 60 Wh, the maximum is 900 Wh, and the mean rises from 50 Wh at 03:00 to 185 Wh at 18:00. The house has a passive-house design, heat-recovery ventilation and mostly wood-stove heating, with four occupants. Both living-room sensors are slow: their autocorrelation after 24 h is 0.69 (T2) and 0.68 (RH_2).

The outdoor humidity sensor RH_6 is suspect. In May it sits at its 1 % floor in 31 % of readings, while the airport record (a different, interpolated location) averages 71 %. It is kept in the main context as planned, and RQ2 is repeated without it.

## Method

- **Estimators.** All estimates use JIDT 1.6.1, unmodified. MI uses the KSG estimator and CMI the Frenzel–Pompe estimator, with k = 4. A Theiler window of ±24 h stops each point from using temporally adjacent points as neighbours.
- **Significance.** Every test runs through JIDT's `computeSignificance` with time-aware surrogate orderings:
  - Circular shifts of at least one day keep each sensor's persistence and daily cycle but break its alignment with energy. S = 999 for MI and S = 199 for transfer entropy.
  - A local conditional permutation (after Runge, 2018) swaps sensor values only between times with a similar outdoor and clock context. S = 999, used for CMI.
  - Holm correction is applied over the six planned primary tests.
- **Checks of the checks.** On synthetic null sources, sensors built to carry no information but with realistic persistence, I measured how often each surrogate test falsely rejects.

Full details are in [`METHODS_AND_RESULTS.md`](METHODS_AND_RESULTS.md).

## Findings

**RQ1: small marginal information, none significant after Holm correction.** The MI estimates are T2 0.088 bits (p = 0.041), T6 0.086 (p = 0.035), RH_6 0.110 (p = 0.051) and RH_2 0.018 (p = 0.722). After Holm correction every p is at least 0.21. Living-room humidity has the lowest estimate, so the initial expectation is not supported.

![RQ1](figures/02_marginal_information.png)

**RQ2: no reliable evidence of added information.** Given outdoor conditions and the clock, both CMI estimates are at or below zero (T2 −0.028 bits, RH_2 −0.004 bits). The planned local-permutation tests did not reject. However, the synthetic-null checks showed that this permutation reference is imbalanced for persistent sensors, so those p-values are read as diagnostic only. Compared with null sensors of the same kind, T2 and RH_2 look typical. This is a non-detection, not proof of independence.

**The persistence trap (key finding).** Without the temporal exclusion window, the CMI jumps to 0.133 bits (T2) and 0.166 bits (RH_2). This looks like strong evidence, but the same sensors shifted by at least a day, so no longer aligned with current energy, score 0.159 and 0.165. The apparent information is reproduced without any alignment to energy. About 78–80 % of each point's nearest neighbours lie within ±40 minutes, so slowly varying sensors can act as time proxies that let the estimator exploit energy's own short-term memory.

![Persistence test](figures/07_persistence_test.png)

**Follow-up: one directed, predictive signal.** JIDT's default random-permutation null declares every energy↔sensor transfer-entropy flow significant. Persistence-preserving day shifts reproduce all of them.

![Transfer entropy nulls](figures/08_transfer_entropy_nulls.png)

With ±24 h exclusion, one direction remains: appliance energy → later living-room humidity (p = 0.005, Holm over four directions 0.020).
- It holds against 999 shifts, against shifts restricted to 1–7 days, at 20–30 min lags, with k = 8 and without RH_6.
- It also exceeds every whole-day shift that keeps each row's clock time.
- The effect is small: about 0.0065 bits above the shift reference, with raw TE close to zero.
- The test does not detect it at 60 min, although the plain correlation with the later humidity change is still positive there.
- Nothing comparable was found for temperature or in the reverse direction.

Transfer entropy measures predictive information transfer, not causal effect, and several settings were examined, so this is reported as an exploratory signal.

![TE lag profile](figures/10_te_lag_profile.png)

**Supplementary model check (not an information estimate).** A gradient-boosting model's test R² falls from 0.48 on random ten-minute rows to 0.17 when whole days are held out and −0.17 for whole weeks. Yet RH_2 still ranks 2nd–3rd in permutation importance in eight of nine runs. A relative importance rank is neither an effect size nor information about energy.

![Model split check](figures/09_model_split_check.png)

## Reflection

- **What it means for the house.** Living-room humidity tends to rise 10–30 minutes after high appliance use, consistent with moisture from cooking, washing and drying. Occupant activity could drive both. Nothing comparable appears for temperature, plausibly because the passive-house envelope, heat-recovery ventilation and stove heating smooth room temperature.
  - The contrast between the two analyses is informative: humidity seems to follow appliance activity without revealing current energy use at the time.
- **The puzzle, revisited.** A random split of ten-minute rows leaves temporal neighbours in the training set, much like the zero-window CMI. High model importance under random splits therefore need not indicate information about energy.
- **Strength of evidence and limits.**
  - Strengths: Holm-corrected tests, an estimator checked against known MI/CMI values, surrogate tests stress-tested on synthetic nulls, and many robustness checks.
  - Limits: shift nulls assume approximate stationarity, and RQ2 non-detection is not independence (no power analysis was done). Transfer entropy is exploratory. KSG bias grows in 6–9 dimensions. The data cover one house from February to May, and RH_6 is suspect.
- **Next steps.**
  - Larger calibration and power studies, including nonstationary null sources.
  - Blocked or chronological model evaluation.
  - Event-level transfer entropy with occupancy data.
  - Several houses and seasons.
  - An on-site check of RH_6.
- **Lesson for sensor systems.** Relevance is conditional and, in this record, also temporal. Persistence can make a sensor look informative to MI-based input selection or to random-split model importance. Exclude temporal neighbours and check the surrogate null before reading either as sensor value.

## Repository layout

```
├── METHODS_AND_RESULTS.md   full methods, every result table, interpretation
├── code/                    analysis pipeline (Python + JIDT via JPype)
│   ├── analyse.py           entry point: runs the whole analysis
│   ├── base_analysis.py     preparation, primary MI/CMI, RQ1 tests, sensitivity checks
│   ├── extended_analysis.py RQ2 tests, persistence test, transfer entropy, synthetic-null checks
│   ├── supplementary_gbm.py gradient-boosting split check (no JVM needed)
│   ├── make_figures.py      figures from the result tables
│   ├── compare_results.py   compare a fresh run with the committed results
│   └── infodynamics.jar     JIDT 1.6.1 (unmodified; source and GPLv3 licence alongside)
├── data/                    UCI Appliances Energy Prediction (CC BY 4.0)
├── results/                 every result table (CSV/JSON) used in the text
├── figures/                 ten figures (PNG + PDF)
└── references/              reference list
```

## Reproduce

Requires Python 3.12, Java 8 or later, and the packages in `code/requirements.txt`.

```bash
python -m pip install -r code/requirements.txt
python code/analyse.py          # add --jvm PATH_TO_JVM if Java is not found
python code/make_figures.py
```

The full run takes about 3–3.5 hours on two cores. Long tests are checkpointed, so an interrupted run resumes where it stopped. All outputs are seeded and reproduce exactly, except one scaling comparison that uses JIDT's unseeded internal noise. See [`code/README.md`](code/README.md) for details.

## Data, software and licences

- **Data:** Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G. Licensed CC BY 4.0.
- **JIDT:** Lizier, J. T. (2014). JIDT: An information-theoretic toolkit for studying the dynamics of complex systems. *Frontiers in Robotics and AI*, 1, 11. Version 1.6.1 is bundled unmodified under GPLv3 (`code/license-gplv3.txt`, source in `code/JIDT_source_1.6.1.zip`).
- Full reference list: [`references/REFERENCES.md`](references/REFERENCES.md).
