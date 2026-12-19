# Does an Additional Data Source Improve Analytical Performance?

**A leakage-controlled and placebo-calibrated ablation design, applied to weather data in bike-sharing demand forecasting**

Author: Kartheek Budime

Paper (IEEEtran journal format): [`paper/main.pdf`](paper/main.pdf). Source: `paper/main.tex` and `paper/references.bib`.

> **Problem statement.** Design an experiment to determine whether adding an additional data source improves analytical performance. Define the baseline, ablation conditions, leakage controls, statistical comparison, cost measures, and criteria for practical significance.

This repository contains every part the assignment guidelines ask for:
- problem formulation
- literature context
- methodology
- results and analysis
- discussion
- conclusion
- references
- reproducibility materials: executable Python code, environment and package details, and instructions that regenerate every reported number

---

## Where each assessment criterion is addressed

| Criterion (weight) | Paper | This README |
|---|---|---|
| Research problem formulation and relevance (15%) | Sec. I, Sec. III-A–C | §1 |
| Theoretical depth and literature engagement (20%) | Sec. II, Sec. III (Eqs. 1–8) | §2, §3 |
| Methodological design and technical correctness (20%) | Sec. III-D–E, Sec. IV, Fig. 1 | §3, §4 |
| Experiments, analysis and validation (20%) | Sec. V, Tables III–VI, Figs. 2–5 | §5 |
| Critical discussion, limitations and originality (15%) | Sec. VI | §6 |
| Reproducibility, presentation and referencing (10%) | Reproducibility statement, 42 references | §8, §9 |

---

## 1. Problem formulation

**The decision.** An organisation has a working forecasting model and is offered an extra data source. The question is whether to adopt it. Adopting a source costs money, engineering effort and maintenance. The usual evidence, one validation score that is a little lower, is not enough to justify that cost.

**The case study.** The model forecasts hourly bike-rental demand in Washington, DC, **24 hours ahead**. This horizon matters for overnight repositioning of bicycles. The candidate data source is **weather**.

**The estimand.** The target is the oracle incremental value of the source S given the baseline information B:

$$V(S\mid B) = R(B) - R(B,S) = \mathbb{E}\big[\mathrm{Var}(\mathbb{E}[Y\mid B,S]\mid B)\big] \ge 0.$$

This value is zero exactly when Y is mean-independent of S given B. A learned model, however, measures

$$\hat\Delta = V(S\mid B) + (A_B - A_{B,S}) + (E_B - E_{B,S}),$$

where A is approximation error and E is estimation error. The second and third terms can make an uninformative source look useful, or make a useful one look useless. The design has to separate them (paper Sec. III-B).

**Effect size.** The effect size is the relative RMSE reduction

$$g = 100\,(1 - \mathrm{RMSE}_T/\mathrm{RMSE}_B)\ \%.$$

The hypotheses are:
- statistical significance: H0: g ≤ 0 against H1: g > 0;
- practical significance: g > δ, where δ = 3% is the smallest effect size of interest (SESOI);
- equivalence: the 90% CI of g lies inside (−δ, δ).

## 2. Literature context

The paper reviews 42 peer-reviewed sources, all checked against Crossref, in four groups:
- **Ablation and the incremental value of inputs.** Multimodal learning (Baltrušaitis et al., TPAMI 2019), model reliance (Fisher et al., JMLR 2019), leave-one-covariate-out inference (Lei et al., JASA 2018).
- **Statistical comparison of predictive models.**
  - Dietterich (1998), Nadeau & Bengio (2003), Demšar (2006).
  - Bates, Hastie & Tibshirani (JASA 2024) on what cross-validation actually estimates.
  - Diebold & Mariano (1995), Harvey–Leybourne–Newbold (1997), Newey–West (1987), West (1996), Clark & West (2007), Giacomini & White (2006).
- **Leakage and temporal validation.** Kaufman et al. (TKDD 2012), Kapoor & Narayanan (Patterns 2023), Tashman (2000), Bergmeir et al. (2012, 2018), Cerqueira et al. (2020), Roberts et al. (2017), Varma & Simon (2006).
- **Practical significance, pre-registration and cost.**
  - Equivalence testing: Schuirmann (1987), Lakens (2017).
  - Pre-registration and A/A tests: Nosek et al. (2018), Kohavi et al. (2020).
  - The value of forecasts: Katz & Murphy (1997).
  - Cost of ML systems: Sculley et al. (2015), Schwartz et al. (2020).

**Gap.** Applied evaluations of a new source usually compare against an informally chosen baseline. They ignore the variability that comes from refitting the model, and they leave practical relevance and cost to the reader. This work combines a baseline-selection rule, placebo calibration motivated by the decomposition above, leakage probes, a SESOI and a cost condition into one protocol. It then checks the protocol's error rates by simulation.

## 3. Methodology

The protocol has four stages (paper Fig. 1).

| Stage | Data | What happens |
|---|---|---|
| 0. Pilot | 2011 only | Baseline selection rule, power/MDE, analysis plan frozen with data hash (`results/preregistration.json`) |
| 1. Confirmatory run | 2012 | 12 expanding-window monthly folds, 24 h purge gap |
| 2. Inference | 2012 predictions | DM–HAC–HLN test + Holm, block bootstrap CI, Wilcoxon on folds, placebo distribution |
| 3. Decision | — | Statistical + practical + placebo + cost criteria |

### 3.1 Baseline
The baseline is not chosen by judgement. Three admissible baselines that do not use weather were compared on six forward-chaining folds covering July–December 2011:

| Candidate | Pilot RMSE |
|---|---|
| Calendar only | **71.05** |
| Calendar + raw demand lags | 79.76 |
| Calendar + level-normalised lags | 79.63 |

The pre-specified rule (lowest pilot RMSE) selected **calendar only**. Two naive references were also reported: the seasonal naive forecast y(t−168), with RMSE 103.99 on 2012, and the daily naive forecast y(t−24), with RMSE 128.45.

### 3.2 Ablation conditions
| ID | Features | Purpose |
|---|---|---|
| A0 | baseline B* | reference |
| A1 | B* + weather observed at the forecast origin (persistence) | **deployable treatment, primary comparison** |
| A2 | B* + weather at the target hour (oracle) | upper bound = value of a perfect forecast |
| A3 | B* + day-permuted weather (20 seeds) | negative control: same marginals, no alignment |
| A4 | B* + 5 persistent AR(1) noise series (20 seeds) | placebo: same dimension and persistence |
| S(k) | B* + oracle weather with synthetic forecast error of scale k | value as a function of forecast quality |
| L1–L3 | deliberately leaky designs | measure what leakage would have done |

The analysis also covers two kinds of robustness:
- **Baseline sensitivity:** the A1 and A2 contrasts repeated on the two rejected baselines.
- **Second learner:** gradient boosting is the primary learner, and ridge regression is used to check how far conclusions depend on model flexibility.

### 3.3 Leakage controls
1. Every feature has an explicit availability time and must be known 24 h before the target hour.
2. Forward-chaining evaluation: 12 monthly folds, each trained only on earlier data.
3. A 24 h purge gap separates training and test targets.
4. Imputation, scaling and encoding are fitted inside each training fold.
5. Hyperparameters are fixed a priori and identical across conditions, so no tuning happens on test data.
6. The analysis plan and the data hash are frozen before the test year is used.
7. Leakage probes:
   - **L1:** the same-hour casual + registered counts, whose sum is the target.
   - **L2:** 1 h and 2 h demand lags in a 24 h task.
   - **L3:** shuffled 5-fold cross-validation.

### 3.4 Statistical comparison
- **Primary test:** one-sided Diebold–Mariano test on the squared-error loss differential over 8,734 test hours, with:
  - Bartlett HAC variance, lag 168 h;
  - the Harvey–Leybourne–Newbold correction, h = 24;
  - Holm adjustment over the A1–A4 family.
- **Interval:** moving-block bootstrap of g (2,000 resamples, one-week blocks, paired).
- **Refit-level evidence:** the exact Wilcoxon signed-rank test on 12 monthly RMSE differences, and the empirical placebo distribution of 40 refits. Under exchangeability, the probability that the treatment gain beats all K placebo gains is at most 1/(K+1).
- **For comparison only:** a naive paired t-test that treats hours as independent.

### 3.5 Criteria for practical significance
A source is declared **practically significant** only if all three conditions hold:
- the Holm-adjusted DM p < 0.05;
- the one-sided 95% lower bound of g exceeds δ = 3%;
- g exceeds the 95th percentile of the placebo gains.

It is declared **negligible (equivalent)** if the 90% CI lies inside ±3%. Otherwise the decision is *significant within the placebo range*, *significant below the SESOI*, or *inconclusive*.

The pilot gives the minimum detectable effect: MDE = (z₀.₉₅ + z₀.₈₀)·SE ≈ 8.1% against zero, and 11.1% for the SESOI criterion.

### 3.6 Cost measures
- **Computational cost:** single-thread fitting time over the 12 folds, and prediction latency per 1,000 rows.
- **Data volume:** the extra variables and records per year.
- **Acquisition, engineering and maintenance:** covered by a break-even condition. Adopt only if c_e · N_h · ΔRMSE_lower > C_acq + C_eng + C_comp, where:
  - c_e is the value of one unit of RMSE reduction;
  - N_h is the number of forecast hours.

### 3.7 Validation of the statistics by simulation
A documented synthetic data-generating process uses the real 2011–2012 calendar with a known weather effect β:
- log μ_t = m(hour, working day) + season + trend + β·w_t + u_t, with y_t ~ Poisson(μ_t);
- w_t and u_t are AR(1) processes.

Each setting has 300 replicates; the placebo procedures have 200. The study measures the false-positive rate under an A/A null and a nested null, and power as β grows.

## 4. Data

| Item | Details |
|---|---|
| Source | UCI Machine Learning Repository, *Bike Sharing Dataset* (id 275), https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. Original: Fanaee-T & Gama, *Prog. Artif. Intell.* 2(2–3):113–127, 2013, doi:10.1007/s13748-013-0040-3 |
| License | CC BY 4.0 |
| File | `hour.csv`, 17,379 hourly records, 2011-01-01 to 2012-12-31, SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f` (verified by `run_all.sh`) |
| Target | `cnt` = hourly rentals (casual + registered) |
| Calendar variables | `hr`, `weekday`, `workingday`, `holiday`, `mnth`, `season`, `yr` |
| Candidate source (weather) | `weathersit` (category 1–4), `temp`, `atemp`, `hum`, `windspeed` (normalised by fixed maxima 41 °C, 50 °C, 100 %, 67 km/h) |
| Excluded | `casual`, `registered` (components of the target; used only as leakage probe L1) |

**Sampling limitations:**
- The data cover a single city, a single operator and a single weather station, over only two years.
- The system grew strongly between 2011 and 2012.
- Ridership is aggregated over the whole system, not by station.
- 165 hours (0.9%) are missing, mostly during outages such as Hurricane Sandy in October 2012.

Absolute error levels therefore do not transfer to other systems. The design does transfer.

**Preprocessing decisions:**
1. The data were re-indexed onto the complete 17,544-hour grid, so that a lag of k rows is always a lag of k hours. Missing hours stay missing and are never scored.
2. Calendar fields were rebuilt from the timestamp.
3. Weather keeps the source's fixed-constant normalisation. This carries no information from the test period.
4. Features built from the history were derived with explicit availability times (`code/common.py::build_features`):
   - demand lags of 24, 48, 168 and 336 h;
   - 24 h and 168 h means at the origin;
   - persistence weather and oracle weather.
5. The rejected baseline B_rel uses demand lags normalised by the trailing one-week mean, with that mean as a Poisson exposure.

**Synthetic data:**
- the forecast-error emulation S(k) (`common.add_noisy_oracle`);
- the simulation data-generating process (`code/03_simulation.py`).

Both are fully specified in the code and the paper.

## 5. Results and analysis

### 5.1 Confirmatory comparison against A0 (2012, 8,734 hours)

| Learner | Condition | RMSE | g (%) | 95% CI | p_DM | p_Holm | p_Wilcoxon | p_placebo | Months better | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| HGB | A0 baseline | 91.19 | — | — | — | — | — | — | — | — |
| HGB | A1 persistence weather | 90.90 | 0.32 | [−6.25, 6.71] | 0.461 | 1.000 | 0.285 | 0.293 | 7/12 | inconclusive |
| HGB | A2 oracle weather | 62.16 | **31.84** | [26.49, 36.87] | <10⁻⁴ | <10⁻⁴ | <10⁻³ | 0.024 | 12/12 | practically significant |
| HGB | A3 permuted weather | 92.45 | −1.38 | [−5.99, 2.56] | 0.738 | 1.000 | 0.633 | 0.537 | 5/12 | inconclusive |
| HGB | A4 noise | 94.32 | −3.43 | [−9.14, 0.43] | 0.921 | 1.000 | 0.968 | 0.829 | 2/12 | inconclusive |
| Ridge | A1 persistence weather | 112.92 | 1.08 | [−0.26, 2.46] | 0.059 | — | 0.076 | — | 7/12 | negligible (equivalent) |
| Ridge | A2 oracle weather | 103.64 | 9.21 | [2.47, 16.00] | 0.003 | — | 0.001 | — | 10/12 | practically significant |

The 40 placebo gains have mean −1.2%, SD 2.2 points and range −5.4% to +4.0%. Their 95th percentile is 2.7%.

### 5.2 Further analyses

- **Baseline sensitivity.** Against the weak raw-lag baseline, persistence weather appears to help: +3.68% [1.2, 6.5], p = 0.007. Against the two adequate baselines it gives 0.32% and 0.02%. Oracle weather is worth 32–34% on every baseline. A weak baseline lets the approximation term pass for information.
- **Forecast quality.** The gain falls as the synthetic forecast error grows:

  | Forecast-error scale k | Gain over A0 |
  |---|---|
  | 0 | 31.8% |
  | 2 | 25.6% |
  | 4 | 17.0% |
  | 8 | 6.4% |

  Persistence lies far below this curve. Weather is valuable as a forecast feed, not as an observation archive used as persistence.
- **Leakage probes.**

  | Probe | RMSE (correct design: 91.19) |
  |---|---|
  | L1 same-hour casual + registered | 12.69 |
  | L2 1 h and 2 h lags | 47.54 |
  | L3 shuffled CV | 41.12 |

  Shuffled CV also *lowers* the measured oracle-weather gain, from 31.8% to 12.3%. Leakage biases incremental value in either direction.
- **Simulation (false-positive rate at nominal 5%, A/A null).**

  | Procedure | Rate |
  |---|---|
  | Naive paired t | 41.3% |
  | Block bootstrap | 20.3% |
  | DM–HAC–HLN | 18.3% |
  | Wilcoxon on folds | 3.3% |
  | Placebo rank | 8.0% |
  | DM + placebo | 7.0% |

  Under the nested null, DM + placebo rejects in 5.5% of replicates. At β = 0.12 (mean gain 7.8%) its power is 0.90, and the full practical criterion has power 0.66.
- **Cost.** Weather adds 5 variables × 8,760 hourly records per year. HGB fitting time over 12 folds rises from 17.8 s to 22.3 s, and latency stays near 30 ms per 1,000 rows, so computational cost is negligible. For A1, the lower bound of the absolute RMSE reduction is −5.7 rentals per hour, so no positive acquisition cost is justified. A forecast feed near k = 2 would cut RMSE by about 23 rentals per hour.

## 6. Discussion

- **Association, not causation.** All results concern *predictive association*. Weather information reduces forecast error. The design does not identify how much a change in weather *causes* demand to change.
- **What determines a source's value:**
  - the **baseline**, which decides how much of the measured gain is a repair of misspecification;
  - the **learner** (ridge 9.2% vs. boosting 31.8% for the same oracle weather);
  - above all, the **form in which the source is available at decision time**.
- **Limitations:**
  1. The study uses one dataset and one city.
  2. The forecast-error emulation is synthetic and probably optimistic for precipitation timing.
  3. The test year gives an MDE of about 8% (11% for the practical criterion), so A1 is *inconclusive*, not negative.
  4. The placebos are not exactly exchangeable with real weather. The placebo rank test ran about 2 Monte Carlo SE above its nominal level.
  5. Hyperparameters were fixed rather than tuned in nested temporal validation.
- **Computational cost** is reported in paper Table VI. The whole pipeline runs in about 20 minutes on a laptop.
- **Threats to validity:**
  - **Internal validity: protocol history.** Version 1 of the plan fixed the raw-lag baseline by judgement and used five control seeds. On 2012 that baseline was worse than calendar-only, and a pure-noise placebo came out "significant" (+4.3%, Holm p = 0.041). Version 2 added the pilot-only baseline rule and the 40-refit placebo distribution, and was frozen before it was run. Adding the rule after seeing test output is a researcher degree of freedom. Both versions are therefore reported (`results/v1_*`, `code/archive/`).
  - **Statistical conclusion validity.** The DM test is anti-conservative under refitting, so it is never used alone. The subgroup analyses are exploratory.
  - **Construct validity.** RMSE targets the conditional mean, which suits repositioning decisions driven by peaks.
  - **External validity.** The data come from one system and one period, ending in 2012.

## 7. Conclusion

A credible test of whether a data source helps needs six elements:
- a baseline chosen by rule on pilot data;
- the source evaluated in its deployable form, with an oracle upper bound;
- negative and placebo controls;
- explicit availability and temporal leakage controls;
- a dependence-robust test backed by refit-level evidence;
- a SESOI with a power check, and a cost condition.

On day-ahead bike-sharing demand, weather known at forecast time added nothing measurable, while perfect weather cut error by about a third. A weak baseline or a shuffled split would each have led to a different and misleading conclusion.

## 8. References (selection; full list of 42 in `paper/references.bib`)

1. H. Fanaee-T and J. Gama, "Event labeling combining ensemble detectors and background knowledge," *Prog. Artif. Intell.*, 2(2–3):113–127, 2013. doi:10.1007/s13748-013-0040-3
2. F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Statist.*, 13(3):253–263, 1995. doi:10.1080/07350015.1995.10524599
3. D. Harvey, S. Leybourne, and P. Newbold, "Testing the equality of prediction mean squared errors," *Int. J. Forecast.*, 13(2):281–291, 1997. doi:10.1016/S0169-2070(96)00719-4
4. K. D. West, "Asymptotic inference about predictive ability," *Econometrica*, 64(5):1067–1084, 1996. doi:10.2307/2171956
5. R. Giacomini and H. White, "Tests of conditional predictive ability," *Econometrica*, 74(6):1545–1578, 2006. doi:10.1111/j.1468-0262.2006.00718.x
6. C. Nadeau and Y. Bengio, "Inference for the generalization error," *Mach. Learn.*, 52(3):239–281, 2003. doi:10.1023/A:1024068626366
7. S. Bates, T. Hastie, and R. Tibshirani, "Cross-validation: What does it estimate and how well does it do it?," *J. Amer. Statist. Assoc.*, 119(546):1434–1445, 2024. doi:10.1080/01621459.2023.2197686
8. S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining," *ACM Trans. Knowl. Discov. Data*, 6(4):1–21, 2012. doi:10.1145/2382577.2382579
9. S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804
10. L. J. Tashman, "Out-of-sample tests of forecasting accuracy," *Int. J. Forecast.*, 16(4):437–450, 2000. doi:10.1016/S0169-2070(00)00065-0
11. D. Lakens, "Equivalence tests," *Soc. Psychol. Personal. Sci.*, 8(4):355–362, 2017. doi:10.1177/1948550617697177
12. K. Gebhart and R. B. Noland, "The impact of weather conditions on bikeshare trips in Washington, DC," *Transportation*, 41(6):1205–1225, 2014. doi:10.1007/s11116-014-9540-7

## 9. Reproducibility

### Environment and package details
| Item | Version |
|---|---|
| OS | Fedora Linux 44 (kernel 7.1) |
| Hardware | Intel Core Ultra 7 255H, 16 logical cores, 30 GB RAM |
| Python | 3.14.7 |
| Packages (`requirements.txt`) | scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, joblib 1.6.0, matplotlib 3.11.2, threadpoolctl 3.8.0 |
| LaTeX | tectonic (IEEEtran class); latexmk/pdflatex also work |

### Instructions
```bash
git clone https://github.com/kartheek0107/data-source-ablation.git
cd data-source-ablation
bash run_all.sh              # creates .venv, downloads + verifies data, runs everything, builds the PDF (~20 min)
bash run_all.sh --with-v1    # additionally re-runs the archived protocol version 1
```

To run the steps by hand, after `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` and downloading the data:
```bash
.venv/bin/python code/01_pilot_and_preregistration.py   # Stage 0 (2011 pilot), ~10 s
.venv/bin/python code/02_main_experiment.py             # Stages 1–2 (2012), ~5–7 min
.venv/bin/python code/03_simulation.py                  # Monte Carlo validation, ~11 min
.venv/bin/python code/04_figures.py                     # figures -> paper/figures/
cd paper && tectonic -X compile main.tex
```

**Parallelism.** Each fit uses one OpenMP thread, and folds run in parallel. Set `N_JOBS` to change the number of worker processes. On hybrid P/E-core CPUs, leaving OpenMP unpinned slows fitting by about 30×.

**Determinism.** All seeds are fixed:

| Use | Seeds |
|---|---|
| Learner | `random_state=0` |
| Placebos | 100–119 (permuted weather) and 200–219 (noise) |
| Forecast-error sweep | 300–302 |
| Bootstrap | 0 |
| Simulation | `10000·setting + replicate` |

A clean re-run reproduced every result file exactly. Only timings vary.

**Frozen plan.** `results/preregistration.json` is never overwritten. A re-run of step 0 writes `results/preregistration_rerun.json` instead.

### Output map
| Paper element | Produced by | File |
|---|---|---|
| Fig. 1 protocol | TikZ | `paper/main.tex` |
| Table III, Fig. 2 | `02_main_experiment.py`, `04_figures.py` | `results/comparisons.csv`, `results/extras.json` |
| Table IV | `01_…py`, `02_…py` | `results/pilot.json`, `results/baseline_sensitivity.csv` |
| Fig. 3 | `02_…py` | `results/forecast_quality_sweep.csv` |
| Fig. 4 | `02_…py` | `results/heterogeneity.csv` |
| Table V | `02_…py` | `results/leakage.csv` |
| Table VI | `02_…py` | `results/absolute_accuracy.csv` |
| Fig. 5 | `03_simulation.py` | `results/simulation_summary.csv`, `results/simulation_placebo_summary.csv` |
| Sec. VI-D (v1) | `code/archive/02_main_experiment_v1.py` | `results/v1_*.csv` |

### Repository structure
```
code/
  common.py                       protocol: data, features, conditions, learners, splits, tests, decision rule
  01_pilot_and_preregistration.py Stage 0
  02_main_experiment.py           Stages 1–2
  03_simulation.py                Monte Carlo validation
  04_figures.py                   figures
  archive/02_main_experiment_v1.py superseded protocol v1 (kept for transparency)
results/                          all result tables, frozen plan, raw simulation output
paper/                            main.tex, references.bib, figures/, main.pdf
run_all.sh                        one-command reproduction
requirements.txt                  pinned package versions
```

The dataset is not redistributed in this repository. `run_all.sh` downloads it from UCI and verifies its checksum.
