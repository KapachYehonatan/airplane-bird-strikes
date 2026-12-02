# Analysis log

> Scripts cited below under `results/step_runs/` were removed in the final cleanup (2026-12-02) and are kept in git
> history at commit `e6ab25e`. The adopted results are reproduced by `src/` and the notebooks.

## 2026-11-27 Q1 restarted
- **Why:** the user found the first Q1 attempt (airport ranking and forecast, 2026-11-22 to 2026-11-23) hard to
  follow; the model choices were not clear. Its code, notebook 04, results and full log are archived in git commit
  `67a6863` and removed from the project.
- **New holdout (project-wide):** incident years 2024–2026, excluded from all EDA and modelling until each
  question's final confirmation.
- **Already seen (caveat for every later result):**
  - The first attempt analysed 2016–2025 and used 2024–25 as its holdout twice. Known results on 2024–25 for its
    final model: R² (deviance) 0.862, 95% coverage 0.84, national level under-forecast by 7%.
  - Its findings are known and can steer the restart (e.g. local traffic share and flyway explained most
    between-airport differences; counts are overdispersed). Any such choice must be re-motivated by evidence
    from the training years.
  - EDA notebooks 01–03 covered 1990–2025 and are rerun without 2024–2026.
  - 2026 has never been analysed.

## 2026-11-27 EDA (exploratory): notebooks 01–03 rerun without the holdout
- **Data:** incident years up to 2023 only (296,741 cleaned reports; notebook 03 uses 2016–2023, 125,796 reports).
  `src/filters.py::drop_holdout` removes 2024–2026 right after loading. Cleaning still runs on all rows; it applies
  fixed rules and fits nothing.
- **What changed compared with the 1990–2025 version** (all conclusions and modelling implications stay the same):
  - Growth since the early 1990s: all reports 7.8x (was 9.7x), damaging reports 1.8x (was 2.3x).
  - Undetermined severity among damaging reports since 2017: 74–85% (was 80–85%).
  - Time of strike: the drop to 57% in 2024–25 was holdout data and is removed. Within 2016–2023, completeness
    rose from under 60% (2016–2018) to 87–93% (2020–2023).
  - Damage share: small 3.0%, medium 19.3%, large 43.6% (was 2.9 / 19.1 / 43.4%); airborne 9.5% vs ground 5.0%
    (was 9.0 vs 4.8%).
  - Costed strikes in the 2016–2023 window: 1,185 (was 1,468); the top 1% hold 49% of repair cost (was 48%).

## 2026-11-27 Q1 protocol approved
- **Structure check (2016–2023, no outcome patterns):** 516 ATADS airports with operations in every year
  (4,128 airport-years, no duplicate keys). Strike IDs link to ATADS through OurAirports ICAO codes for all of them,
  including 22 in Alaska, Hawaii and the territories; Palm Beach needs the KDJT/DJT → PBI alias. About 81% of
  strike rows link to a sample airport.
- **Protocol:** see the project `CLAUDE.md` (Q1). Rolling-origin CV (test years 2019–2023), primary metric mean
  CRPS, paired bootstrap over airports with Holm, δ = 3%, success = beats the naive forecast by ≥ δ and 95% coverage
  0.93–0.97. Final confirmation on 2024–2025; the user dropped the 2026 check.

## 2026-11-27 EDA (exploratory): Q1 airport-years
- **Data:** 4,128 airport-years (516 ATADS airports × 2016–2023), 101,643 linked strikes; holdout 2024–2026 excluded.
  Notebook `04_eda_airport_years.ipynb`; table built by `src/airport_year.py`.
- **Findings → implications:**
  1. Airports differ hugely and most airport-years are small: the 90th-percentile airport has a 35x higher 8-year rate
     than the 10th; between-airport SD of the log rate 1.36; 41.8% of airport-years have < 5 strikes
     → airport-specific rates with partial pooling, not raw rates.
  2. Overdispersion grows with the mean: Pearson χ²/df 2.68 after airport and year effects (Poisson); variance / Poisson
     variance 0.90 → 4.59 from the lowest to the highest decile of the mean; variance ∝ mean^1.36; zeros 446 observed
     vs 434 expected → negative binomial likelihood, no zero-inflation; check coverage by size quartile.
  3. The national rate per operation drifts up: adjusted for airport mix 1.00 (2016) → 1.33 (2023), +4.1% a year,
     rising every year except 2020 (1.17 → 1.15 while traffic fell 16%) → national time term with drift.
  4. Airport rates persist but drift: lag correlation of the year-centred log rate 0.85 (1 year) → 0.66 (7 years),
     148 airports with ≥ 20 strikes a year → persistent airport effect; recency is a candidate.
  5. Strikes don't scale 1:1 with traffic: within-airport elasticity 0.62 [0.46, 0.78] (SEs clustered by airport),
     between airports 1.22 [1.12, 1.33] → the baseline keeps the offset; a free elasticity is a candidate.
  6. Strikes are concentrated: the top 10% of airports hold 57% → CRPS is driven by big airports; report coverage
     and calibration by size quartile.
  7. Traffic mix is static and collinear: within-airport SD of the air-carrier share 0.017 vs 0.24 between airports;
     local vs air-carrier share Spearman −0.77; the five shares sum to 1 → airport-level attributes from training
     years, chosen by the pre-specified selection.
  8. The data are consistent: no key breaks; 2 of 896 rate jumps > 3x (both IWA); 5 one-off traffic jumps, all at
     airports with 0–3 strikes a year → no exclusions; IWA flagged for diagnostics.
- **Candidate hypotheses (to test later, not tested here):**
  1. Partial pooling of airport rates forecasts better than the airport's own last-year rate (findings 1, 4).
  2. A national drift term forecasts better than carrying the last national level forward (finding 3).
  3. A free within-airport traffic elasticity forecasts better than the operations offset (finding 5).
  4. Letting airport rates drift forecasts better than a constant airport effect (finding 4).
  5. Between-airport covariates (size, traffic mix, flyway, elevation) explain part of the between-airport variance.
  6. A size-dependent dispersion improves interval coverage, only if coverage by size quartile fails (finding 2).

## 2026-11-27 Step 1: Baselines for the airport ranking and forecast
- **Question:** Does an empirical-Bayes airport rate with negative binomial year noise (EB) forecast next year's strikes
  better than the national rate (no-skill) and the airport's own last-year rate (naive)?
- **Motivation:** EDA (Q1 airport-years) findings 1–2: large between-airport spread (SD of log rate 1.36) with many
  small counts (41.8% of airport-years < 5), and overdispersion (Pearson χ²/df 2.68). Protocol reference points.
- **Plan (as approved):**
  - **Models:** no-skill $\mathrm{Poisson}(r_T n_{i,T+1})$; naive $\mathrm{Poisson}((y_{iT}/n_{iT}) n_{i,T+1})$; EB with
    $\theta_i \sim \mathrm{Gamma}(k, k)$ and $y_{it} \mid \theta_i \sim \mathrm{NB}(\theta_i r_t n_{it}, \psi)$, $(k, \psi)$ by
    maximum marginal likelihood in each fold, posterior predictive with the national level held at $r_T$.
  - **CV:** rolling origin, fit 2016..T, forecast T+1, T = 2018–2022 (2,580 airport-years).
  - **Test:** mean CRPS; paired bootstrap over airports (B = 10,000, seed 42); Holm across EB vs no-skill and EB vs
    naive. EB becomes current best if it beats both.
- **Deviations:** p reported as < 0.0002 (no bootstrap draw crossed 0); Spearman CIs from 2,000 of the draws;
  shrinkage weight defined as $(\hat\theta_i - 1)/(\mathrm{SMR}_i - 1)$ for airports with $|\mathrm{SMR}_i - 1| > 0.2$;
  CIs for $k$ and $\psi$ from B = 200 refits on the last fold only (compute).
- **Result (per airport-year):**

| Metric | No-skill | Naive | EB |
|---|---|---|---|
| CRPS | 19.056 [16.513, 22.003] | 5.645 [4.967, 6.395] | 4.897 [4.319, 5.569] |
| 95% coverage | 0.303 | 0.710 | 0.933 [0.921, 0.943] |
| Calibration (obs/forecast) | 1.027 | 1.029 | 1.054 [1.025, 1.083] |
| Deviance (2,428 airport-years where naive is finite) | 28.061 | 4.285 | 3.952 |
| R² (deviance) vs no-skill | 0 | −∞ (152 zero forecasts with strikes) | 0.862 [0.838, 0.882] |
| Spearman, forecast vs observed rate | — | 0.866 [0.842, 0.882] | 0.886 [0.868, 0.898] |

  - **A: EB − no-skill:** −14.160 [−16.583, −12.025], −74.3% [−76.4, −71.9], Holm p < 0.0002.
  - **B: EB − naive:** −0.748 [−1.037, −0.463], −13.2% [−17.5, −8.6], Holm p < 0.0002.
- **Pre-specified checks:**
  1. By size quartile (smallest → largest): EB CRPS 2.16 / 3.37 / 4.15 / 9.91 vs naive 2.52 / 3.82 / 5.06 / 11.18;
     EB coverage 0.921 / 0.936 / 0.933 / 0.940; EB calibration 1.013 / 1.065 / 1.019 / 1.066.
  2. By test year: EB beats naive every year (−0.51 to −1.02). 2020: coverage 0.934, calibration 0.976. Worst
     calibration 2021 (1.159 vs naive 1.069), after the crude 2020 national rate was carried forward.
  3. EB estimates: $\hat k$ 0.73–0.79 (SD of $\theta$ ≈ 1.13); $\hat\psi$ falls from 23.1 (T = 2018) to 11.6 (T = 2022);
     median weight on the airport's own history 0.98 (10–90%: 0.94–1.02).
     Last fold (fit 2016–2022), bootstrap over airports (B = 200, all converged): $\hat k$ 0.791 [0.732, 0.846],
     SD of $\theta$ 1.124 [1.087, 1.169], $\hat\psi$ 11.6 [9.8, 13.8].
- **Answer:** EB forecasts clearly better than both references (13% better than naive, CI entirely above δ = 3%) with
  near-nominal intervals. Success criterion: (a) met; (b) narrowly not met (smallest-airport quartile coverage 0.921);
  EB under-forecasts by 5%.
- **Decision:** the user adopted EB as the current best (2026-11-27); next `diagnose-model` on EB.

## 2026-11-27 Diagnostics (exploratory): EB
- **Data:** Step 1 out-of-fold predictions (5 folds, test years 2019–2023, 2,580 airport-years) recomputed with the
  same $(k, \psi)$ (CRPS 4.897, identical to Step 1); 15 EB refits with shorter training windows (test years
  2021–2023); a LightGBM benchmark on the same folds. Holdout not used.
- **Headroom:**
  - CRPS: EB 4.897; EB's own expected CRPS 4.623. Floor if the mean were known: 4.210 with NB($\hat\psi$) year noise,
    2.086 with Poisson noise. The NB floor is too high, because $\hat\psi$ absorbs airport drift (finding 1).
  - Flexible benchmark (LightGBM, Poisson, airport history + traffic mix + location, 100 rounds, seed 42): deviance
    3.650 vs EB 3.805, −0.155 [−0.339, 0.013] (−4.1%), calibration 0.984 vs 1.054. The features add little beyond
    what fixing the failures below can give.
- **Findings (ranked by share of the out-of-fold deviance they explain, one term at a time on log(forecast) as offset):**
  1. **Airport drift (8.2%).** Last year's deviation from the airport's long-run estimate predicts the miss:
     1.219 [1.182, 1.258] per SD; observed/forecast runs from 0.83 to 1.30 across its quintiles. Shorter training
     windows beat the full history in all three test years (2021: 5.093 at 2 years vs 5.255 at 5; 2022: 4.960 at 4 vs
     5.112 at 6; 2023: 5.599 at 5 vs 5.741 at 7), and $\hat\psi$ halves (23.1 → 11.6) as the window lengthens. Train
     deviance rises with the window (1.36 → 2.23) while CV deviance stays 3.2–4.3: a constant airport effect is a
     bias, not a variance problem → **time-varying airport effect** (down-weight old years or an airport random walk).
  2. **National level (2.0%).** Under-forecast by 5.4% overall; log(obs/forecast) by test year 0.026, −0.024,
     0.148, 0.026, 0.074. The 2021 miss follows the crude 2020 rate (crude −11% vs mix-adjusted −2% in the EDA)
     → **national time term**: drift and/or a mix-adjusted level instead of the crude rate.
  3. **Variance shape.** Calibration slope 0.996 [0.972, 1.020] (means fine), but squared error / predictive
     variance is 1.4–2.4 in forecast deciles 1–8 and 0.70 in the top decile. 95% coverage 0.876–0.895 in deciles 6–8,
     0.981 in the top decile; 50% intervals cover 0.57; PIT: 5.7% above 0.975 (ideal 2.5%), 3.3% below 0.025. Part of
     the mid-size excess is likely drift (finding 1) → **dispersion model** (variance ∝ mean^p or size-dependent ψ),
     re-check after fixing drift.
  4. **Island airports.** 95% coverage 0.771 (territories), 0.857 (Hawaii), 70 airport-years in total; negligible
     share of the loss → segment term, low priority.
  5. **Covariates and traffic elasticity: small.** Air-carrier share 0.7%, local share 0.7%, flyway 0.4%,
     elevation 0.3%, traffic change 0.2% (1.016 [0.999, 1.034] per SD; the EDA's within-airport elasticity 0.62 does
     not show up as a forecast failure), size 0.1% → not worth a step now.
- **Stability and influence:** $\hat k$ stable (0.73–0.79). The top 10 airports carry 15.9% of total CRPS (DEN 3.7%);
  IWA, flagged in the EDA for rate jumps, ranks 6th (1.3%).

## 2026-11-27 Why does the national rate rise? (exploratory)
- **Data:** linked strikes at the 516 airports, 2016–2023; crude rate per operation by report type (2016 = 1).
- **Findings:** damaging strikes step up in 2017 and then stay flat (1.09–1.17; 383–468 a year); the rise sits in
  reports without damage information (carcass found 1.28 by 2023, damage unknown 1.38), consistent with the long-run
  EDA (all reports 7.8x vs damaging 1.8x since the early 1990s).
- **Interpretation (not tested):** mostly growing search and reporting effort, not rising risk per flight.
- **Implications:** do not build in a monotone national drift; if the national level is fixed later, prefer a better
  level (mix-adjusted or local level) over a slope. Airport rankings are relative and unaffected. The next step
  (discounting older years per airport) assumes no direction.

## 2026-11-27 Step 2: Down-weight older years in the airport update (discounted EB)
- **Question:** Does down-weighting older years in each airport's EB update forecast next year's strikes better than EB?
- **Motivation:** Diagnostics finding 1 (airport-level change in the reported rate, 8.2% of out-of-fold deviance;
  shorter windows beat the full history in all test years). The national level is left alone (log: "Why does the
  national rate rise?"). Renamed from "airport drift" at the user's prompt: the change may be reporting, not risk.
- **Plan (as approved):** EB with each training year's likelihood weighted $\lambda^{T-t}$; $(k, \psi)$ by discounted
  marginal likelihood for given $\lambda$; $\lambda$ from the grid 0.40–1.00 (step 0.05) by inner one-step-ahead log
  score (origins 2017..T−1). Comparator EB (Step 1 out-of-fold). Mean CRPS, paired bootstrap over airports
  (B = 10,000, seed 42, same draws as Step 1); adopt if ≥ 3% better with p < 0.05.
- **Deviations:** none.
- **Result:**

| | EB | Discounted EB |
|---|---|---|
| Mean CRPS | 4.897 [4.319, 5.569] | 4.838 [4.258, 5.499] |
| Deviance | 3.805 | 3.491 |
| Calibration (obs/forecast) | 1.054 | 1.035 |
| 95% / 80% / 50% coverage | 0.933 / 0.804 / 0.570 | 0.967 / 0.872 / 0.640 |

  - **Discounted − EB:** −0.059 [−0.152, 0.031], −1.20% [−3.10, +0.64], p = 0.197.
- **Pre-specified checks:**
  1. $\hat\lambda$ = 0.70, 0.65, 0.60, 0.60, 0.65 (T = 2018–2022), sharply identified ($\lambda$ = 1 is 7.5–136 inner
     log-score units worse). $\hat k$ 0.74–0.82; $\hat\psi$ 16.9, 13.0, 8.8, 8.0, 8.7, lower than EB's (23.1 → 11.6):
     with a shared $\psi$, old years look like noise around the recent-weighted $\theta$, so drift moves into $\psi$.
  2. Calibration improved in every test year and size quartile (2021: 1.159 → 1.124; lowest forecast decile
     1.475 → 1.112). Coverage went from too narrow to too wide: 0.961–0.972 by size quartile (largest 0.972 > 0.97),
     1.000 in the top forecast decile.
  3. Which source moves: under EB, last year's deviation in carcass-found reports explains 6.7% of out-of-fold
     deviance (1.118 [1.086, 1.150] per SD) vs 1.8% for other reports (1.091 [1.057, 1.125]); 7.6% together. Under
     discounted EB: carcass 1.6%, other 0.0%.
- **Answer:** not significant and below δ; discounting improves the point forecasts (deviance −8.3%, secondary,
  not tested) but widens the intervals, so CRPS barely moves. The airport-level change is mostly in carcass-found
  reports, i.e. plausibly search and reporting effort.
- **Decision:** the user kept EB as the current best (2026-11-27); next `next-step`.

## 2026-11-27 Protocol change: stopping rule removed
- **Change:** the user removed the Q1 stopping rule ("stop when a round gives no candidate that lowers mean CRPS by
  ≥ δ with Holm p < 0.05"). Reason given: one failed candidate (Step 2) does not mean other models can't improve.
- **Deviation:** the rule was part of the approved protocol and fired after Step 2; it was removed after seeing that
  null. δ, the comparison test and the success criterion are unchanged.
- **Consequence:** the protection against an open-ended search is that each candidate is motivated by a logged
  finding and the holdout is used once, at the end.

## 2026-11-27 Step 3: Airport-level random walk (state-space EB)
- **Question:** Does letting each airport's relative rate follow a random walk forecast next year's strikes better
  than EB?
- **Motivation:** Step 2 check 1: discounting fixed the mean (deviance −8.3%) but a shared $\psi$ absorbed the
  airport-level change (ψ̂ 8.0–16.9), widening the intervals; drift and year noise need separate parameters.
- **Plan (as approved):** $\theta_{i,2016} \sim \mathrm{Gamma}(k, k)$, $\log\theta_{it} = \log\theta_{i,t-1} + \eta_{it}$,
  $\eta_{it} \sim N(0, \sigma^2)$, $y_{it} \mid \theta_{it} \sim \mathrm{NB}(\theta_{it} r_t n_{it}, \psi)$; $(k, \psi, \sigma)$ by
  maximum marginal likelihood (forward filter, 800-point log grid 1e-6–1e2); forecast = filtered θ moved one year
  ahead. Comparator EB. Mean CRPS, paired bootstrap over airports (B = 10,000, seed 42, same draws); adopt if ≥ 3%
  better with p < 0.05. Implementation check: σ at its lower bound must reproduce EB within 0.5%.
- **Deviations:** none in the run. Implementation check passed (CRPS 4.897 vs 4.897; $(k, \psi)$ identical per fold).
  The σ profile grid was coarse, so the reported 95% CI is approximate (true bounds within (0.178, 0.316)).
- **Result:**

| | EB | Random walk |
|---|---|---|
| Mean CRPS | 4.897 [4.319, 5.569] | 4.752 [4.205, 5.362] |
| Deviance | 3.805 | 3.555 |
| Calibration (obs/forecast) | 1.054 | 0.994 |
| 95% coverage | 0.933 [0.921, 0.943] | 0.948 [0.939, 0.957] |
| 95% coverage by size quartile | 0.921 / 0.936 / 0.933 / 0.940 | 0.936 / 0.949 / 0.952 / 0.957 |
| 80% / 50% coverage | 0.804 / 0.570 | 0.830 / 0.594 |

  - **Random walk − EB:** −0.145 [−0.336, 0.023], −2.96% [−6.54, +0.48], p = 0.090.
- **Pre-specified checks:**
  1. σ̂ = 0.208, 0.232, 0.253, 0.248, 0.239 (T = 2018–2022); profile 95% CI (T = 2022) ≈ [0.215, 0.261], σ = 0
     rejected (likelihood-ratio statistic 203). $\hat k$ 0.72–0.78; ψ̂ 65.5, 79.3, 77.0, 55.4, 51.3 (EB 23.1–11.6).
  2. Calibration 0.994 (2021: 1.159 → 1.056; 2020: 0.976 → 0.939); 95% coverage 0.936–0.957 in every size quartile
     (success criterion b met); mid forecast deciles 0.876–0.895 → 0.907–0.930; lowest decile still 1.483.
  3. Recency signals: carcass 6.7% → 0.1%, other reports 1.8% → 0.3% of out-of-fold deviance.
- **Answer:** better on every secondary metric and on CRPS by 2.96%, but not significant (p = 0.090) and just below
  δ; the CI (−6.5% to +0.5%) cannot separate a 3% gain from none. By the approved decision rule EB stays. σ̂ ≈ 0.24
  mostly measures changing reporting effort (Step 2 check 3), not changing risk.
- **Post-hoc breakdown (exploratory, after the user removed the decision rules):**
  - CRPS change by test year: +2.2%, 0.0%, −7.1%, −7.1%, −1.6% (2019–2023); by size quartile −4.2%, −5.5%, −0.2%,
    −3.0%; 95.5% of bootstrap draws favour the random walk.
  - Concentrated: better at 47.7% of airports. The 10 most-improved (DEN, IAH, ATL, ORD, MSP, ...) gain 489 CRPS units,
    more than the net 374; the 10 most-worsened (DFW, DTW, IWA, TEB, SJC, ...) lose 300.
  - Deviance −0.251 [−0.455, −0.069] per airport-year (−11.5% to −1.9%): point forecasts clearly better.
  - PIT deciles 0.085–0.124 (EB 0.081–0.150).
- **Decision:** the user adopted the random walk as the current best (2026-11-27), judged on the evidence: clearly
  better calibration, coverage and point forecasts, the diagnosed failure fixed, one extra interpretable
  parameter; CRPS gain modest and concentrated at big hubs. The ranking now reflects the current reported rate.

## 2026-11-27 Protocol change: no fixed decision rules
- **Change:** the user removed δ (3%) and every fixed acceptance / rejection rule, including the thresholded success
  criterion. Reason given: a single rule is never accurate for decisions; each step is judged critically.
- **Deviation:** made after seeing Steps 2–3 (Step 3 missed the old rule narrowly: −2.96%, p = 0.090).
- **Now:** decisions are argued from the CRPS effect and CI, the secondary metrics, whether the diagnosed failure is
  fixed, and the added complexity. Q1's goal: clearly better than naive, 95% coverage close to 0.95 overall and across
  sizes, confirmed once on the holdout.

## 2026-11-27 Diagnostics (exploratory): random-walk EB
- **Data:** Step 3 out-of-fold predictions (5 folds, test years 2019–2023, 2,580 airport-years); one-step-ahead
  predictions inside each fold's training years; the LightGBM benchmark from the EB diagnostics. Holdout not used.
- **Headroom:**
  - CRPS 4.752; floor if the mean were known: 2.929 with NB(ψ̂) noise, 2.126 with Poisson noise (38% of CRPS above the
    NB floor). That floor is not reachable: next year's airport rate also moves by the random-walk innovation
    (σ̂ ≈ 0.24), which history cannot predict.
  - LightGBM (airport history, traffic mix, location) is now worse than the random walk: deviance 3.650 vs 3.555,
    +0.096 [−0.050, 0.244]. The features add nothing beyond the current model.
- **Bias vs variance:** in-sample one-step deviance 3.41–3.49 per fold vs CV 3.16–4.11, no systematic gap: no
  overfitting.
- **Findings (ranked):**
  1. **National year shocks (1.1% of out-of-fold deviance).** log(obs/forecast) by test year −0.003, −0.063, +0.055,
     −0.044, +0.016: zero-mean shocks of ±4–6% (2020 COVID and its rebound), no trend left. The forecast carries the
     national level flat with no uncertainty → national-level uncertainty in the intervals (e.g. a random walk on
     the national level); the means can't be improved much.
  2. **Variance shape.** Squared error / predictive variance 1.3–1.8 for forecasts below about 25 strikes, 0.99 at
     ~45 and 0.53 for the largest decile; 95% coverage 0.907–0.977 by decile, 0.988 at the largest. A single NB ψ
     makes intervals too narrow for small and mid airports, too wide for the largest → dispersion model
     (variance ∝ mean^p or size-dependent ψ). Coverage stays near nominal overall (0.948), so the cost is modest.
  3. **Forecasts slightly too extreme.** Calibration slope 0.975 [0.962, 0.988]; lowest forecast decile observed/
     forecast 1.483 (258 airport-years, forecast 0.59 vs observed 0.87 strikes), largest 0.981. Only 1.2% of total
     CRPS → more shrinkage at the smallest airports; low priority.
  4. **Island airports.** 95% coverage 0.829 (territories), 0.914 (Hawaii); 70 airport-years → segment term, low
     priority.
  5. **Nothing else.** Recency 0.006%, traffic change 0.02%, every traffic-mix, size and location term ≤ 0.14%.
- **Stability and influence:** $\hat k$ 0.72–0.78, $\hat\psi$ 51–79, σ̂ 0.21–0.25. The top 10 airports carry 15.1% of
  CRPS (DEN 2.8%, DFW 2.0%, DTW 1.7%, IWA 1.6%).

## 2026-11-28 Consolidation of the random-walk EB into the project
- **Code:** `src/rate_model.py` (forward filter, fit, forecast and scoring per fold, airport rates; σ fixed at 0.001
  gives EB) and `src/scoring.py` (CRPS and intervals from a pmf, Poisson deviance, paired bootstrap, Holm), with
  `tests/test_rate_model.py`; 30 tests pass. `src/airport_year.py` now keeps the airport name.
- **Reproduction:** notebook `05_airport_ranking.ipynb` reproduces the logged Step 1–3 numbers exactly (CRPS no-skill
  19.056, naive 5.645, EB 4.897, random walk 4.752; coverage 0.303 / 0.710 / 0.933 / 0.948; every fold's (k, ψ, σ);
  every bootstrap CI and p).
- **New number:** random walk vs naive −0.893 [−1.084, −0.712] per airport-year, −15.8% [−17.7, −13.7], p < 0.0002.
- **Ranking (fit 2016–2023; k 0.781, ψ 39.6, σ 0.229):** highest current rates RSW 16.0 [12.0, 21.3], HVN 14.7, MEM
  14.2, SUX 14.1, MCI 14.0, SMF 13.7 per 10,000 operations; national rate 2.81, median airport 1.32. For the median
  airport the 95% upper bound is 2.8x the lower one, so the order within the top 10–15 is not determined. Saved to
  `results/tables/05_airport_ranking.csv`.

## 2026-11-28 Step 4: Holdout confirmation of the random walk (2024–2025, run once)
- **Question:** Does the frozen random-walk model forecast unseen years as well as CV suggested (beat naive, with
  calibrated intervals)?
- **Motivation:** Q1 protocol: single final confirmation on the holdout; random walk is the current best (Step 3,
  consolidated 2026-11-28).
- **Plan (as approved):** rolling forecasts of 2024 (fit 2016–2023) and 2025 (fit 2016–2024) with `src/rate_model.py`
  unchanged; comparators naive (protocol), EB (previous best), no-skill (R² reference). 514 airports with operations
  in every year 2016–2025 (AEX, CYS left out: no 2024–25 operations). Primary: random walk vs naive, mean CRPS, paired
  bootstrap over airports (B = 10,000, seed 42); random walk vs EB descriptive. Judged against the CV estimates.
- **Deviations:** none. `drop_holdout` bypassed on purpose for this step only; 2026 not used.
- **Result (1,028 airport-years):**

| Model | CRPS | Deviance | Calibration | 95% coverage | R² (deviance) |
|---|---|---|---|---|---|
| No-skill | 25.613 | 36.839 | 1.075 | 0.296 | 0 |
| Naive | 7.072 | ∞ (53 zero forecasts with strikes) | 1.068 | 0.680 | −∞ |
| EB | 7.118 | 5.776 | 1.078 | 0.911 | 0.843 |
| Random walk | 5.994 | 4.047 | 1.025 | 0.942 | 0.890 |

  - **Random walk − naive:** −1.078 [−1.535, −0.661], −15.3% [−19.4, −10.5], p < 0.0002 (CV: −15.8%).
  - **Random walk − EB:** −1.124 [−2.065, −0.437], −15.8% [−23.8, −7.2], p < 0.0002 (CV: −3.0%).
  - Fits: random walk k 0.784 / 0.791, ψ 39.8 / 40.3, σ 0.229 / 0.236; EB ψ 10.6 / 9.6. All converged.
- **Pre-specified checks:**
  1. By year: random walk calibration 1.044 (2024), 1.008 (2025); coverage 0.928, 0.955. By size quartile: coverage
     0.922 / 0.910 / 0.957 / 0.977, calibration 0.956 / 0.983 / 0.986 / 1.050.
  2. National rate +9.2% into 2024 and +5.9% into 2025, held flat by the model; the random walk missed by only 4.4%
     and 0.8%.
  3. 2023 ranking vs observed rates: Spearman 0.889 / 0.884 (all 514), 0.838 / 0.813 (airports with ≥ 20 strikes);
     top-25 overlap 11 and 13 of 25.
- **Answer:** confirmed. The gain over naive matches CV, calibration and coverage are close to nominal, and EB went
  stale on the later years (no better than naive), so CV understated the random walk's advantage over EB. Coverage
  varies by size (0.91–0.98) and the top-25 list churns from year to year.
- **Caveat:** 2024–25 was the first Q1 attempt's holdout, so it is not fully unseen; with 2 years the national-level
  uncertainty is barely in the CIs. The holdout is now used.
- **Decision:** the user closed Q1 with these holdout numbers as its reported performance (2026-11-28). The
  holdout section and a forecast-vs-observed figure (2019–2025; 4 busiest airports and the median-traffic airport of
  each size quartile, chosen on 2016–2023 data) were added to notebook 05, reproducing the numbers above exactly.
  Next: Q2 (damage drivers).

## 2026-11-28 Q2 protocol approved: what drives damage when a strike happens?
- **Structure check (no damage-by-covariate tables):** carcass-found reports never have a damage level (0 of 41,319
  in 2016–2023); 72,006 reports with known damage in 2016–2023 (69,287 airplanes), 29,759 in 2024–25, 10,348 in
  Jan–Aug 2026. Missing among reports with known damage: size 20%, phase 20%, height 37%, time of day 25%, speed 61%.
  1,703 airports (23% of reports without one), 701 species, 359 operators.
- **Protocol:** see the project `CLAUDE.md` (Q2). Airplane strikes with known damage; outcome any damage. Build on
  2016–2025, confirm once on Jan–Aug 2026. Start with logistic regression and scale with evidence (splines,
  interactions, GBM as benchmark). 5-fold GroupKFold by airport, log loss, paired bootstrap over airports.
  Confirmatory effects from the final specification refitted on 2026 alone.
- **Changes from the first proposal (user):** 2024–25 used for building instead of left out; model family not fixed
  in advance (a pre-specified logistic model was judged too conservative).

## 2026-11-28 EDA (exploratory): Q2 damage on airplane strike reports
- **Data:** 98,061 airplane strike reports with a known damage level, 2016–2025 (`src/damage_data.py`); 2026 (the
  confirmation set) excluded. Notebook `06_eda_damage.ipynb`.
- **Findings → implications:**
  1. Animal size dominates: any damage 2.8% (small), 18.5% (medium), 42.9% (large), 4.6% (unknown) → categorical
     size; size × aircraft and size × phase interactions are candidates.
  2. Missingness is informative, not at random: damage 4.6% vs 7.3% when size is missing vs recorded, 4.2% vs 7.4%
     (phase), 5.9% vs 10.0% (height, airborne), 5.1% vs 8.1% (species unidentified). Phase, height and time go missing
     together (indicator correlations 0.55–0.80), and missingness follows the reporter (towers omit size in 67%) and
     rises over the years (size 19% → 33%) → no imputation; an "unknown" level per factor, read as reporting.
  3. Strong airport clustering: among 326 airports with ≥ 30 reports, damage shares vary 5.4x more than binomial
     (10th–90th percentile 2.5%–16.4%); the top 10 operators file 72% of reports → grouped CV and clustered SEs by
     airport; airport random effect is a candidate; operator clustering as the sensitivity check.
  4. Non-linear forms: damage by airborne height is about 7% to 500 ft, 12–14% at 500–2,000 ft, 11–12% to 10,000 ft
     and 23% above (390 reports); aircraft mass class is non-monotone (22%, 19%, 9%, 5%, 8% for classes 1–5) → height
     in bands or a spline on log height, with ground and unknown levels; aircraft class as categories. Engine count is
     nearly redundant with mass class → not used.
  5. Damage share falls from about 8% (2017–2020) to 5.4% (2025) as reporting grows → year term.
  6. Rare outcome: 6.7% (6,581 of 98,061); 81% of damage has undetermined severity → binary any-damage outcome,
     log loss and calibration, no resampling.
  7. Leakage: `indicated_damage`, `dam_*`, `effect`, costs, remains handling and the reporter are post-outcome; species
     identification is selected by damage (8.1% vs 5.1%) → only pre-strike conditions; size class over species-level
     features.
  8. Seasonality opposite to volume: damage 12% in December–March vs 5% in May–September → month as a diagnostic
     candidate once size is in the model.
- **Candidate hypotheses (to test later, not tested here):**
  1. Size effects differ by aircraft class and by phase (interactions).
  2. Height bands or a spline beat a linear log-height term.
  3. Month (migration season) adds to size.
  4. An airport random effect improves log loss and calibration.
  5. A GBM finds structure the logistic model misses (flexible benchmark).

## 2026-11-28 Q2 Step 1: Baselines for any damage
- **Question:** Does a logistic model with the EDA's factors predict which strikes cause damage better than the
  base rate?
- **Motivation:** Q2 EDA findings 1, 4–6 (size dominates; non-linear height and aircraft class; falling damage share;
  rare outcome).
- **Plan (as approved):** no-skill (training-fold damage rate) vs unpenalised logistic regression with categorical
  size, phase group, height band (airborne), aircraft mass class, number struck, time of day and year. 5-fold
  GroupKFold by airport (seed 42; reports without an airport as their own groups). Primary metric log loss; also
  ROC-AUC, PR-AUC, Brier (skill), log-loss skill, accuracy at 0.5, calibration. Paired bootstrap over airport groups
  (B = 10,000, seed 42). Exploratory ORs from a full fit, SEs clustered by airport, BH across factor tests.
- **Deviations:**
  1. The first run did not converge: phase (reference ground) and height (reference "not airborne") both encoded the
     airborne contrast, so the design was rank-deficient. The run was stopped; with the user's approval height was
     recoded with 0–100 ft as the reference, also used for non-airborne reports (same model, identifiable). Rank 35
     of 35; all folds converged.
  2. No-skill ROC-AUC is 0.49, not 0.50, because its constant differs slightly between folds.
  3. scikit-learn 1.9.1 installed into `.venv` and added to `requirements.txt` (as planned).
- **Result (out-of-fold, 98,061 reports):**

| Metric | No-skill | Logistic |
|---|---|---|
| Log loss | 0.2461 | 0.1902 |
| Log-loss skill | 0 | 0.227 [0.216, 0.238] |
| Brier / Brier skill | 0.0626 / 0 | 0.0504 / 0.195 [0.183, 0.207] |
| ROC-AUC | 0.49 | 0.815 [0.807, 0.822] |
| PR-AUC | 0.066 | 0.380 [0.362, 0.398] |
| Accuracy at 0.5 | 0.933 | 0.938 |
| Calibration | 1.000 | 1.000 [0.957, 1.044], slope 0.995 |

  - **Logistic − no-skill log loss:** −0.0559 [−0.0602, −0.0519], p < 0.0002.
- **Pre-specified checks:**
  1. Calibration by year 0.996–1.004; by decile close throughout (top decile observed 0.340 vs predicted 0.344;
     bottom 0.014 vs 0.011).
  2. Per fold: AUC 0.806–0.819, log loss 0.183–0.201.
  3. Operator clustering widens some CIs (approach/descent 1.24 [0.95, 1.62]; mass class 3 1.79 [1.03, 3.11]); all
     factor joint tests stay significant.
- **Effects (exploratory; ORs, airport-clustered 95% CIs):** size medium 7.0 [6.4, 7.7], large 21.7 [19.6, 24.1],
  unknown 1.6 (vs small); struck 2–10 2.1 [1.9, 2.3], 11+ 5.7 [4.0, 8.0] (vs 1); mass class 1 4.2 [3.8, 4.7], 2 3.6
  [3.2, 4.2], 3 1.8 [1.6, 2.0], 5 1.3 [0.98, 1.85] (vs 4); climb/departure 1.8 [1.6, 2.1], en route 1.9 [1.6, 2.3],
  approach 1.2 [1.1, 1.4] (vs ground, at 0–100 ft); airborne height 101–500 1.25, 501–1,000 1.8, 1,001–3,000 2.2,
  3,001–10,000 2.2, > 10,000 5.9 [4.4, 7.8] (vs 0–100 ft); dusk 1.24 [1.06, 1.45] (vs day). Joint tests significant
  after BH for every factor except year (q = 0.064): the raw decline in damage share is explained by the other factors.
- **Answer:** the logistic model clearly beats the base rate (log-loss skill 23%, AUC 0.815) and is well calibrated;
  the top predicted-risk decile has 34% damage vs 1.4% in the bottom decile.
- **Candidate steps raised:** whether phase and height are both needed or should be merged into one feature (user,
  2026-11-28); whether the year term can be dropped.
- **Decision:** the user adopted the logistic model as Q2's current best (2026-11-28); next `diagnose-model`.

## 2026-11-28 Diagnostics (exploratory): Q2 logistic damage model
- **Data:** Step 1 out-of-fold predictions (98,061 reports, 5 folds grouped by airport; log loss 0.1902 reproduced);
  LightGBM benchmarks on the same folds; terms added one at a time to the logit of the out-of-fold prediction
  (offset). 2026 not used.
- **Headroom:**
  - LightGBM on the same features: log loss 0.1877, −1.3% [−1.7, −0.9] vs the logistic model; AUC 0.825 vs 0.815.
  - LightGBM plus omitted features (month, engines, engine type, sky, precipitation, warned): −2.6% [−3.1, −2.2];
    AUC 0.831.
  - So functional form (interactions, non-linearity) is worth about 1.3%; the larger potential is in group-level
    and omitted information (below).
- **Bias vs variance:** train 0.188–0.191 vs CV 0.183–0.201 log loss per fold; no variance problem.
- **Calibration:** observed/predicted 0.996–1.008 in every size, phase, height, aircraft-mass, struck and year level
  (mass class 5: 0.96). The exception is **month**: under-forecast in November–April (1.09–1.29), over-forecast in
  May–September (0.79–0.89), in every size class.
- **Findings (ranked by share of out-of-fold deviance explained; group effects are in-sample upper bounds, noise
  alone would explain about df / 37,300):**
  1. **Species within size class (5.9%, 216 species with ≥ 30 reports; ~0.6% of that is noise).** Residual
     chi²/df 11.4; e.g. rock pigeon and American robin damage 3.2–3.4x the prediction, several warblers and bats
     never. Size class (S/M/L) is too coarse → a species-level term: hierarchical species effect shrunk to the size
     class, or body mass (AVONET). Caveat: species identification is selected by damage (EDA 7).
  2. **Airport (2.2%, 326 airports; ~0.9% noise) and operator (1.6%, 82 operators; ~0.2% noise).** Residual chi²/df
     2.3 (airports, down from 5.4 raw) and 7.1 (operators) → random effects for airport and operator; these mostly
     reflect inspection and reporting practice, not risk.
  3. **Season (month 0.6%, 11 df; season 0.2%).** Same pattern in small, medium and large animals, so not only the
     size mix → a month or season term (possibly absorbed by a species term).
  4. **Interactions (each ≤ 0.4%).** Size × height 0.39%, aircraft mass × phase 0.37%, size × aircraft mass 0.11%,
     size × phase 0.10% → small; LightGBM's 1.3% bounds them.
  5. **Nothing else.** Phase × height 0.065% (22 df, at noise level), finer height bands 0.03%, engine count 0.05%,
     engine type 0.01%, warned 0.09%, sky and precipitation ≤ 0.03%.
- **On the user's redundancy question (phase vs height):** combining them into one feature adds nothing (phase ×
  height 0.065%, noise level), and each carries its own signal in the fitted model (Step 1 joint Wald tests: phase
  χ² 232 on 4 df, height χ² 229 on 6 df), so neither can be dropped without losing information.
- **Stability:** odds ratios stable across folds (largest max/min ratio 1.76, for the 74 reports with unknown number
  struck; all main terms ≤ 1.25). The top 10 airports carry 13.5% of the log loss.

## 2026-11-28 Q2 Step 2: Species effect shrunk toward the size class
- **Question:** Does adding a species random intercept to the logistic model improve out-of-fold prediction of damage?
- **Motivation:** Q2 diagnostics finding 1: species within size class (residual chi²/df 11.4; ≤ 5.9% of deviance).
- **Plan (as approved):** logistic GLMM, Step 1 fixed terms plus a species random intercept, fitted by variational
  Bayes (statsmodels `BinomialBayesMixedGLM`, fixed-effect prior SD 10) in each training fold; unseen species get 0.
  Comparator: Step 1 out-of-fold predictions on the same folds. Mean log loss; paired bootstrap over airport groups
  (B = 10,000, seed 42).
- **Deviations:** a code bug (design-info lookup) stopped the first run before any result; fixed, method unchanged.
- **Result (out-of-fold, 98,061 reports):**

| Metric | Logistic | + Species effect |
|---|---|---|
| Log loss | 0.1902 | 0.1803 |
| Log-loss skill | 0.227 | 0.267 [0.255, 0.279] |
| ROC-AUC | 0.815 | 0.844 [0.837, 0.851] |
| PR-AUC | 0.380 | 0.430 [0.412, 0.448] |
| Calibration, slope | 1.000, 0.995 | 1.020 [0.983, 1.056], 0.982 |

  - **Species − logistic:** −0.0098 [−0.0111, −0.0086], −5.18% [−5.81, −4.53], p < 0.0002.
  - τ̂ 1.06, 1.09, 1.04, 1.02, 1.07 per fold (1.08 full fit); 42–75 test reports per fold had an unseen species.
- **Pre-specified checks:**
  1. Species ORs vs size class (full fit, n ≥ 30, approximate VB intervals): highest blue-winged teal 17.1 [9.7, 30.2]
     (coded small), white-tailed deer 9.6 [7.0, 13.1], pectoral sandpiper 9.3, green-winged teal 7.3, black vulture 4.4
     [3.3, 5.9]; lowest striped skunk 0.12, tree swallow 0.13, Virginia opossum 0.17, American pipit 0.18, red fox 0.20.
     Shrinkage weight median 1.01 (10–90%: 0.66–1.6).
  2. Species residual chi²/df 11.4 → 0.30; month calibration winter 1.17–1.29 → 1.10–1.22, summer 0.79–0.89 →
     0.87–0.96; deciles still close (top 0.371 vs 0.364); small-animal reports now 1.052 (was 0.998).
  3. Size ORs change meaning (typical species in class): large 21.7 → 13.1, medium 7.0 → 10.8, unknown 1.6 → 2.2;
     phase, height, aircraft class and number struck within about 10% of Step 1.
- **Answer:** the species effect clearly improves prediction (−5.2% log loss, AUC 0.815 → 0.844); species differ
  strongly within size classes (τ ≈ 1.08), and the FAA size class mixes very different animals (deer and vultures vs
  ground mammals; teal coded small).
- **Caveat:** species identification is selected by damage, so species effects are exploratory and mix risk with
  identification practice; VB intervals are approximate.
- **Decision:** the user adopted the species model as Q2's current best (2026-11-28); next `diagnose-model`.

## 2026-11-28 Diagnostics (exploratory): Q2 species model
- **Data:** Step 2 out-of-fold predictions (98,061 reports, same airport-grouped folds; log loss 0.1803 reproduced);
  LightGBM benchmarks with species on the same folds; one full 2016–2025 fit for the in-sample comparison; terms added
  one at a time to the out-of-fold logit (offset). 2026 not used.
- **Headroom:**
  - LightGBM with the same features plus species: log loss 0.1792, −0.6% [−1.1, −0.1] vs the species model;
    AUC 0.847 vs 0.844. With the omitted features too (month, engines, sky, precipitation, warned): −1.0%
    [−1.5, −0.4], AUC 0.849. The species model is near what flexible models get from these features.
- **Bias vs variance:** in-sample 0.1762 vs out-of-fold 0.1803 (2.3% gap); the gap sits in species with < 30 reports
  (3,423 reports: 0.249 vs 0.301), as expected for rare species; for the rest 0.1736 vs 0.1760.
- **Calibration:** a small uniform under-forecast (observed/predicted 1.012–1.032 by year, 1.00–1.05 in every factor
  level), concentrated in identified species (1.032; small identified species 1.070, n = 42,895) while the "unknown
  bird" groups are calibrated (0.999). Month still shows the seasonal pattern: 1.10–1.22 in November–April,
  0.87–0.96 in May–September.
- **Findings (ranked by share of out-of-fold deviance, net of what noise alone would explain):**
  1. **Operator (1.31%, noise 0.23%) and airport (1.93%, noise 0.92%)**, in-sample upper bounds → random effects;
     mostly inspection and reporting practice (a nuisance for the "what drives damage" question, though adjusting
     for them could sharpen the other effects).
  2. **Interactions:** aircraft mass × phase 0.49% (noise 0.08%), size × height 0.24% (0.08%), size × aircraft mass
     0.19% (0.07%) → small; LightGBM bounds all functional-form gains at about 0.6%.
  3. **Season:** month 0.31% (noise 0.03%), with the calibration pattern above → a month or season term; directly
     relevant to the client's "when" question.
  4. **Under-forecast of 2–3% for identified species** → recalibration (intercept) or a check of the variational fit;
     negligible share of the loss.
  5. **Nothing else:** engines, warned, sky, precipitation, species-known × size all at noise level.
- **Stability:** τ̂ 1.02–1.09 across folds; the top 10 airports carry 13.0% of the log loss.

## 2026-11-28 Q2 next step: operator random intercept (Step 3)
- **Decision (next-step):** continue; the user asked for a diagnose → decide → fix loop until nothing is left to
  improve meaningfully, and gave standing approval to plan and run each step. The largest remaining failure is
  operator heterogeneity (≈ 1.1% net, in-sample bound). Operators span airports (162 at ≥ 5 airports), so their
  effects transfer to held-out airports. An airport effect cannot be tested under airport-grouped CV (every test
  airport is unseen, so its effect would be 0).
- **Plan (pre-specified before running):** species model + operator random intercept $v_o \sim N(0, \tau_o^2)$ (386
  operators; missing operator as its own group); variational Bayes as in Step 2; same folds; comparator the Step 2
  out-of-fold predictions. Primary: mean log loss, paired bootstrap over airport groups (B = 10,000, seed 42); AUC,
  PR-AUC and calibration CIs from the first 2,000 draws (compute). Judged on the gain and its CI against the cost of
  one variance and ~380 shrunk effects. Checks: (1) τ̂ per fold and the operator effects; (2) calibration by size,
  aircraft mass class and year; (3) whether fixed effects (especially aircraft mass class, which follows fleets)
  change. Caveat fixed in advance: operator effects mainly describe inspection and reporting practice.

## 2026-11-28 Q2 Step 3: Operator random intercept
- **Plan:** as pre-specified in the entry above.
- **Deviations:** none. All 5 folds converged (τ̂_species 1.02–1.08, τ̂_operator 0.50–0.54).
- **Result (out-of-fold):** log loss 0.1777 vs 0.1803 (species model), −0.0026 [−0.0034, −0.0020], −1.46%
  [−1.88, −1.12], p < 0.0002. AUC 0.852 [0.845, 0.859] vs 0.844; PR-AUC 0.441 [0.422, 0.459] vs 0.430; log-loss skill
  0.278; calibration 1.023 [0.993, 1.054], slope 0.981.
- **Checks:**
  1. Full fit τ̂_operator 0.533 (τ̂_species 1.068). Operators with ≥ 300 reports: lowest FedEx 0.28, Piedmont 0.39,
     Southwest 0.50, PSA 0.50, Envoy 0.56, American 0.61; highest privately owned 2.13, business 1.83, government
     1.47, missing 1.21, Frontier 1.15.
  2. Calibration unchanged in pattern: by size 1.007–1.058 (small 1.058), by year 1.014–1.029.
  3. Aircraft mass class ORs fall sharply: class 1 4.14 → 1.62, class 2 3.70 → 1.61, class 3 1.85 → 1.22 (vs class 4);
     other fixed effects move ≤ 12% (height > 10,000 ft 6.30 → 6.64).
- **Answer:** the operator effect improves prediction by 1.5%. It absorbs most of the aircraft-class effect: general
  aviation owner groups (private, business) carry the highest operator effects, airlines the lowest, consistent with
  airlines reporting all strikes and private owners mainly damaging ones.
- **Decision (Claude, under the user's standing loop instruction):** adopt. The gain is clear, and adjusting for
  operator removes part of the outcome-dependent reporting selection from the strike-characteristic effects. Aircraft
  vulnerability must now be read net of owner type (class 1–2 about 1.6x class 4, not 4x).

## 2026-11-28 Diagnostics (exploratory): Q2 operator model
- **Data:** Step 3 out-of-fold predictions; LightGBM with species and operator on the same folds; offset terms.
- **Headroom:** LightGBM with the same information ties the model (log loss 0.1777, +0.0% [−0.6, +0.6]); adding
  month, engines, engine type, sky, precipitation and warned gives no gain either (+0.1%). The model is at the
  flexible benchmark.
- **Calibration:** intercept recalibration explains 0.014% of deviance, intercept + slope 0.025% (the 2% overall
  under-forecast is negligible). Month still misses: 1.10–1.21 in November–April, 0.88–0.96 in May–September.
- **Findings (net of noise, in-sample):** airport 0.70% (326 df; not testable under airport-grouped CV, and mostly
  reporting practice); aircraft mass × phase 0.39%; size × month 0.36%; month 0.26%; size × height 0.17%; everything
  else ≤ 0.12%. LightGBM, which captures interactions and had month, found none of these out of fold.

## 2026-11-28 Q2 next step: month term (Step 4)
- **Decision (next-step):** one last candidate. The model is at the flexible benchmark, but month is the only failure
  visible in calibration and answers the client's "when" question; a direct test settles whether it transfers.
  Interactions get no step (LightGBM captures them and found no out-of-fold gain).
- **Plan (pre-specified):** operator model + month as a categorical fixed effect (reference January, 11 df); same
  folds, VB fit and comparison as Step 3 (comparator: Step 3 out-of-fold predictions). Checks: calibration by month
  and size; month ORs from a full fit; other fixed effects. If the gain is negligible, the loop stops.

## 2026-11-28 Q2 Step 4: Month term
- **Plan:** as pre-specified in the entry above.
- **Deviations:** the variational optimiser reported `success=False` in folds 1, 2 and 4. Checked before judging:
  refits of those folds reproduce the stored out-of-fold predictions to ≤ 1.6e-7, and a 10x longer, tighter fit of
  fold 1 gives identical predictions (gradient norm 1.8e-5). The flags are BFGS precision-loss stops at the optimum;
  results stand.
- **Result (out-of-fold):** log loss 0.1772 vs 0.1777 (operator model), −0.0005 [−0.0007, −0.0002], −0.27%
  [−0.40, −0.13], p < 0.0002. AUC 0.853 [0.846, 0.860]; PR-AUC 0.443 [0.425, 0.461]; skill 0.280; calibration 1.024,
  slope 0.979.
- **Checks:** monthly calibration 0.88–1.21 → 1.01–1.03 in every month; by size unchanged (small 1.059). Month ORs
  (vs January, full fit): February 1.05, March 1.13, April 0.97, May 0.67, June 0.72, July 0.76, August 0.72,
  September 0.72, October 0.84, November 1.02, December 0.99. Other fixed effects move ≤ 8%.
- **Answer:** month adds little to log loss but removes the seasonal miscalibration completely: for the same animal,
  phase, height and aircraft, a May–September strike has 25–33% lower odds of damage than a winter strike.
- **Decision (Claude, under the user's standing loop instruction):** adopt. Small but clear gain, a calibration
  failure fixed, 11 interpretable parameters, and it answers the client's "when" question.

## 2026-11-28 Diagnostics (exploratory): Q2 month model, and the decision to stop
- **Data:** Step 4 out-of-fold predictions; LightGBM with species and operator on the same folds; offset terms.
- **Headroom:** LightGBM with the same information is worse than the model (log loss 0.1777 vs 0.1772, +0.3%
  [−0.3, +0.9]); with the omitted features also +0.3%. The model is at or above the flexible benchmark.
- **Calibration:** 1.00–1.06 in every size, phase, aircraft, height, year and month level; intercept and slope
  recalibration would explain 0.015% and 0.028% of deviance.
- **Remaining signals (net of noise, in-sample):** airport 0.72% (not testable under airport-grouped CV; mostly
  reporting practice); aircraft mass × phase 0.37% and size × height 0.15% (LightGBM, which captures interactions,
  found no out-of-fold gain); everything else ≤ 0.1%; month and season now at noise level.
- **Next-step decision (Claude, under the user's loop instruction): stop.** The flexible benchmark no longer beats
  the model, calibration is within a few percent everywhere, and every remaining signal is either untestable
  (airport), not transferable out of fold (interactions), or at noise. Next: consolidate the month model into the
  project and run the one-time confirmation on Jan–Aug 2026.
- **Loop summary (out-of-fold log loss):** no-skill 0.2461 → logistic 0.1902 (Step 1) → + species 0.1803 (Step 2,
  −5.2%) → + operator 0.1777 (Step 3, −1.5%) → + month 0.1772 (Step 4, −0.3%). AUC 0.815 → 0.853, PR-AUC 0.380 → 0.443.

## 2026-11-28 Fitter comparison for the Q2 final model (implementation, not a model change)
- **Why:** the variational fit (statsmodels `BinomialBayesMixedGLM.fit_vb`, dense BFGS over ~2,300 variational
  parameters) took 6–9 minutes per fold; the user judged that unreasonable for a GLMM on ~80k rows.
- **Compared on the same folds and model:** variational Bayes with L-BFGS-B, and a Laplace approximation (lme4-style
  penalized IRLS with sparse random-effect design; random-effect SDs maximise the Laplace marginal likelihood by
  Nelder–Mead).
- **Result:**
  - Fold 0: variational L-BFGS-B 149 s, predictions identical to the current fit (max |Δp| 0.002). Laplace 18 s,
    τ̂ 1.033 / 0.497 vs 1.035 / 0.500, mean |Δp| 0.0016 (max 0.047).
  - All folds, Laplace: 18–44 s per fold; out-of-fold log loss 0.1771 vs 0.1772 (−0.08% [−0.14, −0.02]); AUC 0.854
    vs 0.853; PR-AUC 0.443 vs 0.443; calibration 1.001 vs 1.024 (the 2% under-forecast was a variational artefact).
  - Fixed effects agree closely except the size-class ORs and intercept (fold 0: large 11.2 vs 12.9, medium 8.6 vs
    9.8), which trade off against the average species effect within each size class; size ORs are weakly identified
    once species is in the model.
- **Recommendation:** switch the project fitter to Laplace (same model, 10–25x faster, slightly better calibrated).
- **Decision:** the user switched the project fitter to Laplace (2026-11-28).

## 2026-11-28 Consolidation of the Q2 model into the project
- **Code:** `src/damage_model.py` (model columns, folds, Step 1 logistic, Laplace GLMM fit and prediction, fixed-effect
  table) and `src/scoring.py::grouped_bootstrap`; tests in `tests/test_damage_model.py` (incl. recovery of simulated
  effects by the Laplace fitter); 36 tests pass.
- **Notebook `07_damage_model.ipynb`** (runs in about 6 minutes): reproduces no-skill 0.2461 and logistic 0.1902 (Step 1)
  and the Laplace refit of Step 4: log loss 0.1771, AUC 0.854, PR-AUC 0.443, calibration 1.001, slope 0.995.
  Final vs logistic −0.0131 [−0.0146, −0.0117], −6.9% [−7.7, −6.1]; vs no-skill −28.0% [−29.2, −26.8].
- **Effects (full 2016–2025 fit, exploratory; Wald intervals conditional on τ̂, too narrow):** τ̂ species 1.05,
  operator 0.53. Medium 8.7 [6.5, 11.7], large 10.7 [7.6, 15.0] (vs small; weakly identified once species is in);
  2–10 struck 1.9, 11+ 4.9 [3.4, 7.0]; climb 1.9, en route 2.0 (vs ground); airborne > 10,000 ft 6.8 [5.1, 9.1],
  1,001–10,000 ft 2.4–2.6 (vs 0–100 ft); aircraft mass class 1–2 1.6 (vs 4); May–September 0.68–0.76 (vs January).
  Tables in `results/tables/07_*.csv`.

## 2026-11-28 Q2 Step 5 plan: one-time confirmation on Jan–Aug 2026 (pre-specified before loading 2026)
- **Question:** Do the final model's predictive quality and its main effects hold on data never analysed?
- **Data:** airplane reports with a known damage level, January–August 2026 (10,076 reports, 3,251 airport groups;
  September onward incomplete). Loaded here only.
- **Part A — out-of-time prediction:** the final model, the Step 1 logistic model and no-skill, each fitted once on
  all of 2016–2025, predict 2026. The unseen year level is set to 2025 (carried forward); unseen species and operators
  get effect 0. Metrics: log loss (primary), AUC, PR-AUC, calibration (overall, slope, by month, size and phase).
  Comparisons: paired bootstrap over airport groups (B = 10,000, seed 42; AUC/PR-AUC/calibration CIs from 2,000).
  Judged against the CV estimates (log-loss skill 0.281, AUC 0.854, calibration 1.00).
- **Part B — confirmatory effects:** the frozen specification refitted on 2026 alone (year term dropped: one year;
  month levels January–August, reference January), Laplace fit. 95% CIs: percentile bootstrap over airport groups
  (B = 200, seed 42, groups resampled as case weights). Joint test per factor: Wald with the bootstrap covariance;
  Benjamini–Hochberg FDR across factors. Each OR compared with the 2016–2025 estimate (direction, overlap, size).
- **Pre-specified checks:** (1) calibration by month, size and phase in 2026; (2) reports with unknown animal size
  (41% of 2026 vs 23% before): calibration and OR in that group; (3) species replication: correlation of species
  effects (2016–2025 fit vs 2026 refit) for species with ≥ 30 reports in 2026.
- **Expected limits:** no autumn months; only 612 medium and 296 large animals, 94 en-route and 24 flock (11+)
  strikes in 2026, so those CIs will be wide; this is a single, final use of 2026.

## 2026-11-28 Q2 Step 5: Confirmation on Jan–Aug 2026 (run once)
- **Plan:** as pre-specified in the entry above. **Deviations:** none. The 2026 damage share is 4.8% (2016–2025: 6.7%).
- **Part A — out-of-time prediction (10,076 reports, 484 damaging):**

| | No-skill | Logistic | Final |
|---|---|---|---|
| Log loss | 0.1959 | 0.1542 | 0.1462 |
| Skill | 0 | 0.213 | 0.254 (CV 0.281) |
| AUC | 0.500 | 0.792 | 0.826 [0.803, 0.848] (CV 0.854) |
| PR-AUC | 0.048 | 0.311 | 0.369 [0.324, 0.421] |
| Calibration | 0.716 | 0.963 | 0.990 [0.902, 1.078], slope 0.987 |

  - Final − logistic −0.0080 [−0.0105, −0.0053], −5.2% [−6.9, −3.4]; final − no-skill −25.4% [−28.9, −21.9]; p < 0.0002.
  - Calibration by segment: month 0.87–1.21 (June 1.21); size small 0.90, medium 1.14, large 1.01, unknown 0.94;
    phase ground 1.24, unknown 0.71, others 0.94–1.01.
- **Part B — frozen specification refitted on 2026 (bootstrap over airports, B = 200; BH across factors):**
  size q < 0.001 (large 17.0 [14.9, 34.5], medium 8.5 [6.6, 16.7]); number struck q < 0.001 (2–10 1.58 [1.13, 2.44];
  11+ not estimable, 24 reports); height q = 0.021 (1,001–3,000 ft 1.98 [1.16, 3.27], > 10,000 ft 5.8 [1.1, 15.4]);
  aircraft mass q = 0.010 (class 1 2.53 [1.41, 3.77], class 2 2.47 [1.30, 4.20]); phase q = 0.24 (climb 1.72
  [0.90, 2.75]); month q = 0.39 (May–August 0.62–0.87); time of day q = 0.92. The "unknown" levels did not replicate
  (size unknown 2.04 → 0.94, phase unknown 2.12 → 0.95). Species effects: r = 0.56 (Spearman 0.51) over 38 species
  with ≥ 30 reports in 2026. Table: `results/tables/07_confirmation_2026_effects.csv`.
- **Answer:** confirmed. Predictive quality transfers to unseen data with a modest drop (AUC 0.826 vs 0.854) and stays
  calibrated; the physical effects (animal size, multiple animals, height, small aircraft) replicate with overlapping
  intervals; phase and season keep their direction but are not significant on eight months; the "unknown" effects
  behave like reporting artefacts. 2026 is now used.
- **Decision:** Q2 closed (user asked to finish Q2, 2026-11-28).

## 2026-12-02 Q3 protocol approved: what drives repair cost of a damaging strike?
- **Structure check (from the proposal session, 2026-11-28; no cost-by-covariate tables):** 5,396 costed airplane
  reports 1990–2025 (1.6% of all, 24.6% of damaging; 110–240 a year), no zero costs; 65 in Jan–Aug 2026. Business and
  private owners report a cost for 37.9% of their damaging strikes, other operators for 17.5%. Costed reports by damage
  level: minor 2,102, substantial 1,668, undetermined 1,560, destroyed 37.
- **Protocol:** see the project `CLAUDE.md` (Q3). Severity model of log `cost_repairs_infl_adj` given a reported cost;
  build on 1990–2023, confirm once on January 2024 – August 2026. 5-fold GroupKFold by airport; primary metric mean
  CRPS of the log-cost predictive distribution; paired bootstrap over airport groups, Holm within a round; effects as
  cost multipliers, confirmatory from the frozen specification refitted on the holdout (BH across factors).
- **Decisions (user):** expected annual loss per airport dropped from the README plan (cost reporting is selected on
  operator type, so it would mostly measure general-aviation share and reporting propensity); holdout 2024–2026 kept.
- **Amendments to the first proposal (Claude, accepted by the user):** primary metric CRPS instead of RMSE of log cost
  (RMSE ignores the predicted spread, which the dollar-scale mean depends on, and would force a metric switch if a
  heteroscedastic model or GBM is compared later); holdout ends August 2026 (September onward incomplete), with 2026
  calibration checked separately because costs may be entered with a lag; operator type is a covariate; post-outcome
  fields listed as excluded predictors; the EDA checks for a residual cost trend within 1990–2023.

## 2026-12-02 EDA (exploratory): Q3 repair cost of costed airplane strikes
- **Data:** 4,680 airplane strike reports with a repair cost > 0, 1990–2023 (`src/cost_data.py::build_cost_table`);
  holdout (2024 onward) dropped on loading. 1,945 CV groups (1,160 airports + 785 reports without an airport).
  Notebook `08_eda_cost.ipynb`; filters in `results/tables/08_eda_cost_filters.csv`.
- **Findings → implications:**
  1. Log cost is close to Gaussian: mean 9.87, SD 2.24, skew −0.07, excess kurtosis 0.10; top 1% of reports hold 42% of
     cost → Gaussian model on log cost; CRPS on the log scale as planned. 59% of nominal costs are whole thousands
     (estimates); rounding error is negligible on the log scale.
  2. Residual spread grows with aircraft size: OLS residual SD 1.59 (mass class 1) vs 2.18 (class 4); piston 1.64 vs
     turbofan 2.04 → a constant-variance model is miscalibrated in dollars by a factor ≈ 3.0 between classes 1 and 4.
     First candidate after the baseline: a variance model (log σ by mass class or engine type).
  3. Main drivers (descriptive OLS, all candidate factors, in-sample R² 0.254, residual SD 1.94): large vs small animal
     ×3.6, medium ×1.7; 2–10 animals ×2.0, 11+ ×4.2; piston vs turbofan ×0.15, turboprop ×0.44; mass class 1 vs 4 ×0.46,
     class 5 ×2.1; airborne vs ground ×0.6; height bands flat among airborne strikes (×1.35–1.6 vs 0 ft each) → all in
     the baseline; airborne height bands are a pooling candidate.
  4. Animal size is masked marginally (×2.0 large vs small) by aircraft size: within mass class it is ×3.7–5.8 →
     report adjusted effects only.
  5. Operator type reverses after adjustment: private ×0.38 marginally, ×1.91 vs airline/other with aircraft held fixed
     (business ×1.45) → consistent with fuller costing by owners (selection); keep as a control, not a cost driver.
  6. Cost level flat over time (era means 9.78, 10.00, 9.83, 9.77; within mass class up to ±0.5 with no direction),
     but cost-reporting propensity is not (airline 7% → 26% → 14%, business/private 24% → 51% → 29% of damaging strikes)
     → era (4 levels) as a reporting control; carrying the last level forward to the holdout is supported.
  7. Costs are entered late: 26% / 47% / 58% of 2016–2023 costed reports were last updated within 90 / 180 / 300 days;
     reports updated after 2 years cost ×1.6 more → the Jan–Aug 2026 holdout reports are likely the early, cheaper
     subset; report 2026 calibration separately (as pre-stated).
  8. Missing fields go with lower cost (unidentified species ×0.51, no airport ×0.46, missing size ×0.80); missingness
     is lower than in Q2 (size 3%, phase 9%, airborne height 7%, time of day 12%, species 32%) → missing as its own
     level; pool unknown mass (10), engine (15) and number struck (6) into the modal level.
  9. Residual clustering is small: ICC airport 0.000, species 0.038, named operator 0.023, aircraft type 0.038 →
     random intercepts for species and aircraft type are later candidates; airport-grouped CV costs little.
  10. Collinearity: private owners fly class 1 (373 of 439), airlines class 4 (1,515 of 2,115); engine type nests in
     mass; en-route strikes are 68% class 1 → marginal operator, phase and engine contrasts are aircraft contrasts.
  11. Damage level would dominate (substantial vs minor ×16) but is post-outcome; excluded with `aos`, `cost_other*`
     → expect R² ≈ 0.25.
- **Candidate hypotheses (to test later, not tested here):** heteroscedastic variance by mass/engine (finding 2);
  random intercepts for species and aircraft type (finding 9); pooled airborne height (finding 3); size × mass
  interaction (finding 4); GBM benchmark.

## 2026-12-02 Q3 Step 1: Baselines for log repair cost
- **Question:** Does a linear model on the EDA's factors predict the distribution of log repair cost better than the
  mean log cost alone?
- **Motivation:** Q3 EDA findings 1 (log cost ≈ Gaussian), 3 (mass, engine, number struck, size drive cost),
  6 (reporting-era shift).
- **Plan (as approved):** no-skill (training-fold mean and SD of log cost, Gaussian) vs OLS on log cost with constant
  variance, predictive N(x'β̂, σ̂²(1 + h)). Factors: mass (ref 4; unknown → 4), engine (jet = turbofan + turbojet +
  unknown, piston, turboprop; **added beyond the protocol's list, approved**), animal size, number struck (unknown → 1),
  phase group, Q2 nested height band, time of day, operator type, era (4 levels); 32 parameters. 5-fold GroupKFold by
  airport (seed 42). Primary: mean CRPS (Gaussian closed form); secondary RMSE, out-of-fold R², median absolute log
  error, 95% coverage, dollar calibration Σ exp(μ + σ²/2) / Σ cost. Paired bootstrap over airport groups (B = 10,000,
  seed 42; secondary CIs from the first 2,000). Exploratory effects from the full fit, airport-clustered SEs, joint
  Wald test per factor, BH across 9 factors. Script: `results/step_runs/q3_step1_baselines.py`.
- **Deviations:** none in method. One implementation fix before any result: the test-fold design matrix is built with
  patsy directly (statsmodels no longer exposes `design_info`). All test-fold levels were seen in training.
- **Result (out-of-fold, 4,680 reports, 1,945 groups):**

| Metric | No-skill | Linear |
|---|---|---|
| CRPS (log units) | 1.258 [1.230, 1.286] | 1.091 [1.065, 1.116] |
| RMSE | 2.239 | 1.955 [1.907, 2.001] |
| Out-of-fold R² | 0 | 0.238 [0.214, 0.262] |
| Median absolute log error | 1.432 | 1.215 |
| 95% coverage | 0.943 [0.935, 0.950] | 0.939 [0.931, 0.946] |
| Dollar calibration | 1.070 [0.896, 1.307] | 1.032 [0.877, 1.224] |

  - **Linear − no-skill CRPS:** −0.168 [−0.187, −0.148], −13.3% [−14.7, −11.9], p < 0.0002.
  - Dollar calibration by predicted decile: 1.45–1.91 in deciles 1–3, 0.96–1.36 in 4–9, 0.86 in decile 10; mean log
    residual within ±0.13 in every decile.
- **Pre-specified checks:**
  1. By mass class, the log-scale mean residual is ≈ 0 (−0.005 to 0.031) but dollar calibration is 2.375 (class 1),
     1.572 (2), 1.791 (3), 0.746 (4), 1.004 (5), and 95% coverage 0.975, 0.947, 0.954, 0.902, 0.912: intervals too wide
     for small aircraft and too narrow for airliners, as the EDA (finding 2) predicted. By era: dollar calibration
     0.93–1.13, coverage 0.935–0.950.
  2. CRPS per fold: linear 1.073–1.120, no-skill 1.244–1.283; linear better in every fold.
  3. Clustering SEs by species or aircraft type widens CIs by up to ×1.4–1.7 (mass class 1, piston, night); every
     factor's significance is unchanged except height (q = 0.084 clustered by species; 0.030 by airport).
- **Effects (exploratory; full fit R² 0.248, residual SD 1.947; multipliers, airport-clustered 95% CIs):**
  engine piston 0.143 [0.108, 0.191], turboprop 0.425 [0.338, 0.533] (vs jet); mass class 1 0.512 [0.358, 0.733],
  3 0.750, 5 2.150 [1.430, 3.234] (vs 4); large animal 3.609 [3.005, 4.336], medium 1.659 (vs small); 2–10 animals
  1.999 [1.714, 2.331], 11+ 4.265 [2.751, 6.612]; approach/descent 0.411, climb 0.706, en route 0.459 (vs ground, at
  0–100 ft); airborne height bands 1.35–1.63 vs 0–100 ft with no gradient; business 1.377 [1.147, 1.653], private
  1.815 [1.403, 2.348] (vs airline/other). BH q < 0.001 for mass, engine, size, struck, phase, operator type; height
  q = 0.030; time of day q = 0.764 and era q = 0.825 (not significant).
- **Answer:** the linear model clearly beats no-skill (CRPS −13.3%, out-of-fold R² 0.24, better in every fold) and is
  calibrated on the log scale, but its constant variance makes dollar-scale predictions wrong by aircraft class
  (×2.4 too high for mass class 1, ×0.75 too low for class 4).
- **Decision:** the user adopted the linear model as Q3's current best (2026-12-02); next `diagnose-model`.

## 2026-12-02 Diagnostics (exploratory): Q3 linear model
- **Data:** Step 1 out-of-fold predictions, 4,680 reports, same folds; holdout not used. Script
  `results/step_runs/q3_diag_linear.py` (plus an inline bootstrap of dollar calibration by mass class).
- **Headroom:**
  - OOF CRPS 1.091 sits at the Gaussian floor for its own residual SD (σ/√π = 1.103): gains must come from a smaller
    residual SD (more mean structure) or a better-shaped predictive distribution.
  - LightGBM, same information, spread fixed at the linear SD: CRPS −1.3% [−2.0, −0.6] (RMSE 1.931 vs 1.955). With
    omitted features (species, aircraft type, named operator, engines, month, sky, region, warned): −2.2% [−3.3, −1.2].
  - Variance shape, upper bounds (SD estimated on the OOF residuals themselves): SD by mass class −0.31%, by operator
    type −0.33%, all factors −0.62% CRPS.
- **Bias vs variance:** in-fold train RMSE 1.939 vs OOF 1.955; learning curve flat (CRPS 1.105 at 25% of training
  groups, 1.092 at 75%, 1.091 at 100%) → bias, not variance; more of the same data or regularisation will not help.
- **Findings (ranked by share of log-scale loss):**
  1. Omitted grouping structure: share of OOF residual variance aircraft type 4.6% (329 types), species 3.8% (260,
     identified only), named operator 3.2% (224, operator reports only); airport 0.0%, FAA region 0.6%. GBM with these
     features gains 0.9 points more than without → random intercepts (aircraft type, species, operator).
  2. Missing interaction: phase × mass in-sample R² +0.011 (adjusted +0.009, F p < 1e−8); engine × size +0.003
     (p = 0.004); size × mass +0.002 (p = 0.26, the EDA's Simpson pattern is additive on the log scale); the
     same-information GBM gains −1.3% → phase × mass interaction.
  3. **Wrong predictive distribution for dollars (largest failure on the dollar scale, small on the log scale):** dollar
     calibration by mass class 2.375 [2.051, 2.785] (class 1), 1.572 [1.116, 2.167] (2), 1.791 [1.509, 2.132] (3),
     0.746 [0.596, 0.945] (4), while the geometric (log-scale) calibration is 0.994–1.005 in every class. Residual SD
     1.61 (class 1) to 2.20 (class 4). With each class's own SD the dollar calibration is still 1.28, 1.42, 1.61, 1.24:
     the residuals have a lighter upper tail than the Gaussian (skew −0.32; z > 3 in 0.06% vs 0.13% expected, z < −3
     in 0.32%), so exp(μ + σ²/2) overstates dollar means even with the right σ. The overall 1.032 is a cancellation of
     class 4 against classes 1–3 → distributional fix: variance by class plus a non-Gaussian or empirical residual
     distribution (e.g. smearing within class). Worth ≤ 0.6% of log CRPS, so it must be judged on dollar calibration.
  4. Shape on the log scale: 50% interval coverage 0.535, PIT middle deciles 0.11–0.125, calibration slope 0.977
     [0.927, 1.027], 95% coverage 0.939 → small; covered by the distributional fix in 3.
- **Not problems:** residual trend +0.011 per decade [−0.056, +0.079]; model-feature levels OOF mean residual ≤ 0.063;
  month −0.16 to +0.23 (about ±2 SE, no seasonal shape); fold-to-fold coefficient SD ≤ 0.15 (log); max Cook's D
  0.0076; top 1% of reports hold 4.4% of CRPS.
- **Correction to an earlier expectation (protocol amendment, 2026-12-02):** I expected CRPS on log cost to reward a
  variance model clearly. It rewards it, but by ≤ 0.6%, while the same change moves dollar means by ×1.3–2.4 per class.
  A variance or distribution step therefore has to be argued mainly from dollar calibration by mass class (a
  pre-specified secondary metric), with CRPS as the check that the log-scale fit is not worse.

## 2026-12-02 Q3 Step 2: Empirical residual distribution by aircraft mass class
- **Question:** Does replacing the constant Gaussian residual with the in-fold empirical residual distribution of the
  report's mass class correct dollar-scale calibration by class without worsening CRPS?
- **Motivation:** Q3 diagnostics 2026-12-02, finding 3 (dollar calibration by class 2.38 / 1.57 / 1.79 / 0.75 with exact
  log-scale calibration; residual SD 1.61–2.20; lighter-than-Gaussian upper tail).
- **Plan (as approved):** same mean model and folds as Step 1. Predictive distribution of report i in class c (mass 1, 2,
  3, 4–5) = μ̂_i + the training fold's class-c OLS residuals scaled by 1/√(1 − h). Dollar mean by smearing within class;
  intervals from class residual quantiles; exact empirical CRPS. Paired bootstrap over airport groups of the CRPS
  difference (B = 10,000, seed 42); dollar calibration and coverage overall and by class with CIs from the first 2,000
  draws (per-class CIs not multiplicity-adjusted; judged as a pattern). Checks: calibration by predicted decile and
  operator type; engine-type classes as a reported-only sensitivity; 50% and 80% coverage by class.
  Script: `results/step_runs/q3_step2_empirical.py`.
- **Deviations:** none. The out-of-fold means equal Step 1's exactly.
- **Result (out-of-fold, 4,680 reports):**
  - **CRPS:** 1.0907 (Gaussian) → 1.0850; difference −0.0057 [−0.0077, −0.0036], −0.52% [−0.71, −0.33], p < 0.0002.
  - **Overall:** dollar calibration 1.032 [0.877, 1.224] → 0.973 [0.830, 1.143]; coverage 50/80/95% 0.535 / 0.810 /
    0.939 → 0.497 / 0.799 / 0.947.

| Mass class | n | Dollar calibration, Gaussian | Dollar calibration, empirical | 95% coverage G → E | 50% coverage G → E |
|---|---|---|---|---|---|
| 1 | 1,102 | 2.375 [2.039, 2.757] | 1.027 [0.882, 1.191] | 0.975 → 0.946 | 0.601 → 0.494 |
| 2 | 869 | 1.572 [1.102, 2.142] | 1.121 [0.783, 1.530] | 0.947 → 0.945 | 0.537 → 0.489 |
| 3 | 990 | 1.791 [1.511, 2.144] | 1.083 [0.914, 1.298] | 0.954 → 0.943 | 0.530 → 0.502 |
| 4–5 | 1,719 | 0.765 [0.623, 0.946] | 0.929 [0.755, 1.147] | 0.903 → 0.950 | 0.494 → 0.499 |

  - Smearing factor per class (fold mean) vs Gaussian exp(σ²/2): 2.93 vs 3.65 (class 1), 4.84 vs 6.03 (2), 4.08 vs 6.01
    (3), 8.23 vs 11.02 (4–5): the Gaussian overstates every class's dollar mean by 25–34% at equal σ (light upper tail).
- **Pre-specified checks:**
  1. By predicted decile, dollar calibration 0.74–1.29 (Gaussian 0.86–1.91); decile 6 1.289 [1.019, 1.704], others'
     CIs cover 1; 95% coverage 0.938–0.955 in every decile (Gaussian 0.900–0.974). By operator type: business 1.270
     [1.043, 1.548] (Gaussian 1.834), private 1.206 [0.769, 1.965] (2.233), airline/other 0.884 [0.727, 1.084]
     (0.781), government 1.024; coverage 0.932–0.954.
  2. Engine-type classes instead (reported only): CRPS −0.40%, overall dollar calibration 0.953, but by mass class
     1.199 / 1.377 / 1.708 [1.441, 2.043] / 0.732 [0.595, 0.904] — mass classes fix the mass pattern and also the
     engine pattern (piston 1.044), not the other way round.
  3. 50% / 80% coverage by class 0.489–0.502 / 0.797–0.801 (Gaussian 0.494–0.601 / 0.754–0.890).
- **Answer:** yes. The class-specific empirical distribution removes the dollar miscalibration by mass class (all four
  CIs now cover 1; was 0.77–2.38), brings 50/80/95% coverage to nominal in every class, and improves CRPS slightly
  (−0.52%). Remaining: business owners' dollar means 27% too high [4%, 55%], probably the operator-type spread
  difference (residual SD 1.77 business vs 2.16 airline) not captured by mass class.
- **Decision:** the user adopted the class-specific empirical distribution as Q3's current best (2026-12-02); next `diagnose-model`.

## 2026-12-02 Diagnostics (exploratory): Q3 Step 2 model (linear mean + empirical residuals by mass class)
- **Data:** Step 2 out-of-fold predictions, 4,680 reports, same folds; holdout not used. Script
  `results/step_runs/q3_diag_step2.py`. Mean model unchanged from Step 1, so the Step 1 bias–variance, drift and
  influence findings still hold (bias, flat learning curve, no drift, no influential reports).
- **Headroom (CRPS vs current 1.0850, spread = the current class residual sets):** LightGBM same information −1.38%
  [−2.13, −0.65]; with omitted features (species, aircraft type, operator, engines, month, sky, region, warned) −2.37%
  [−3.45, −1.32]. Out-of-fold shrunken group means of training residuals added to the mean (two-stage, a headroom
  estimate, not a candidate): aircraft type (τ̂ 0.41) −0.78% [−1.19, −0.39], species (τ̂ 0.38) −0.59% [−0.90, −0.30],
  named operator (τ̂ 0.31) −0.12% [−0.31, +0.06]; all three −1.37% [−1.94, −0.83].
- **Findings (ranked by share of CRPS):**
  1. Omitted groupings, aircraft type and species (≈ −1.4% together; operator adds nothing detectable) → random
     intercepts for aircraft type and species (hierarchical structure).
  2. Mean form: the same-information GBM gains −1.4%; the Step 1 diagnostics located it mainly in phase × mass
     (in-sample R² +0.011) and engine × size (+0.003) → interaction terms.
  3. Segment: business/private owners in mass class 4–5 (99 reports) dollar calibration 2.27 (geometric 1.17), class 2
     1.22; operator type overall: business 1.27. Residual sets by mass class × owner fix it (business 0.995, airline
     0.936, classes 0.92–1.06) at CRPS +0.01% [−0.09, +0.12] → small segment; revisit after the mean model changes.
- **Not problems:** PIT flat in every mass class (decile shares 0.090–0.106); 95% coverage flat across terciles of the
  predicted mean within class (0.930–0.962) and residual SD does not depend on the mean within class (1.59–1.63 in
  class 1, 2.08–2.29 in 4–5); dollar calibration by era 0.87–1.08; smearing factors stable across folds (CV 2.5–5.3%),
  though the top 1% of residuals give 17–28% of each factor (the observed top 1% hold 20–35% of class cost).

## 2026-12-02 Point-prediction metrics of the Q3 current model (exploratory)
- **Why:** the user asked for MAE, RMSE and R² to judge whether per-report prediction is good enough or needs a major
  change. Out-of-fold, same folds, 4,680 reports; holdout not used. Script `results/step_runs/q3_point_metrics.py`.
- **Log scale (95% CIs over airport groups):** current model MAE 1.518 [1.481, 1.556], RMSE 1.955 [1.907, 2.001],
  R² 0.237 [0.213, 0.261], median absolute error 1.215 (typical factor ×3.4), Spearman 0.487; 31% / 46% / 78% of
  reports within a factor of 2 / 3 / 10. No-skill: MAE 1.761, RMSE 2.239, R² 0.
- **Ceiling with pre-strike information:** LightGBM with every pre-strike feature (incl. species, aircraft type,
  operator, month, weather, region) R² 0.269, MAE 1.486. Context only (post-outcome, not allowed): adding damage level
  to the linear model gives R² 0.443.
- **Dollar scale (expected cost):** MAE \$285k vs \$325k no-skill, R² 0.067; the top 1% of costs hold 42% of cost and 89%
  of the dollar squared error, so dollar R² measures a few dozen reports.
- **Reading:** per-report prediction is poor, but close to what the pre-strike information allows (R² 0.24 vs 0.27);
  the remaining variance is in the outcome given that information, so a larger model class cannot fix it. Q3's value is
  in the cost multipliers and calibrated averages over groups of strikes.

## 2026-12-02 How predictable is total reported repair cost per period and airport? (exploratory)
- **Why:** the user asked whether expected cost over a fixed period (month, year), even per airport, can be predicted
  accurately, since the client's decision is how much to set aside.
- **Method:** each costed report's cost simulated from its out-of-fold predictive distribution (current model, 4,000
  draws), summed per period; compared with the observed total, 1990–2023. The set of costed strikes is taken as known,
  so these intervals are a lower bound on a real forecast's uncertainty. Script `results/step_runs/q3_aggregate.py`.
- **Results (sum observed / sum predicted, median |observed / predicted − 1|, median 90% interval width relative to
  the mean, 90% coverage, largest report's share of the total):**
  - National, per year (median 147 costed reports, median total \$29M): 1.030; 27%; 1.3× (e.g. \$15M–\$59M); 0.88; 26%.
  - National, per month (11 reports): 1.030; 64%; 3.2×; 0.89; 55% (one report is > 50% of the month in 57% of months).
  - Airport-year with ≥ 1 costed report (median 1 report): 1.050; 85%; 3.9×; 0.89; 100%. Only 8% of airport-years of
    the 1,160 airports have any costed report; the busiest (Salt Lake City) has 3.3 a year.
  - The 10 airports with most costed reports, per year (median 2): 1.218; 83%; 4.2×; 0.91; 95%.
- **Reading:** the model's aggregate expectations are calibrated and its intervals honest (coverage 0.88–0.91 at 90%),
  but period totals are dominated by single heavy-tailed events. National annual totals are predictable to about ±30%;
  monthly and per-airport annual totals are not predictable beyond an expected value with a very wide interval. In
  addition, totals cover only costed reports (17.5% of airline and 37.9% of business/private damaging strikes), so they
  are not the total repair bill.

## 2026-12-02 Protocol change (Q3): goal is expected cost by strike profile; the project ends with Q3
- **Decision (user):** the project finishes with Q3; quasi-experiments and monthly forecasting are dropped. Next-year
  per-airport cost prediction is not a goal. Q3's main output is expected repair cost by strike profile.
- **Why:** per-report R² is about 0.24 out of fold, near the 0.27 reached by LightGBM with every pre-strike feature, and
  airport-year totals are dominated by single strikes (log entries above). Expected cost by profile is well
  discriminated and calibrated: out of fold, the top 10% / 20% of reports by predicted expected cost hold 50.8% / 64.8%
  of observed cost (perfect ranking: 83.0% / 91.3%), normalised Gini 0.697; observed mean cost rises ×94 from the lowest
  to the highest predicted decile (\$11.9k to \$1.12M).
- **Changes:** goal amended to calibrated and discriminating expected cost by profile; cost capture (normalised Gini,
  top 10% / 20% share) and dollar calibration by mass class and predicted decile added as pre-specified secondary
  metrics. CRPS stays primary. Made before any Step 3 result.
- **Agreed next step (user, 2026-12-02):** Step 3, one round with two candidates against the current model (Holm): a
  mixed model with random intercepts for aircraft type and species, and a tuned CatBoost with every pre-strike feature.
  Struck-part flags and damage level stay excluded (consequences of the strike, not a profile the airport can act on).

## 2026-12-02 Q3 Step 3: Mixed model (A) and tuned CatBoost (B) vs the current model
- **Question:** Does a mixed model with random intercepts for aircraft type and species (A), or a tuned CatBoost with
  every pre-strike feature (B), predict the distribution of log repair cost better than the current model?
- **Motivation:** Step 2 diagnostics (two-stage aircraft type + species −1.37% CRPS; LightGBM with omitted features
  −2.37%); the user's question whether a non-linear model breaks the R² ≈ 0.27 ceiling.
- **Plan (as approved):** A = current fixed effects + crossed random intercepts (aircraft type 329, species 265 labels
  incl. "Unknown bird" sizes), exact Gaussian REML (own implementation; recovered simulated τ 0.48 / 0.32 vs 0.5 / 0.3).
  B = CatBoost (RMSE loss) on the current factors plus species, aircraft type, engine model (`ema`+`emo`), named
  operator, engines, month, sky, precipitation, FAA region, warned; tuned per outer fold by inner 3-fold GroupKFold over
  depth {4, 6, 8} × l2 {3, 10}, lr 0.05, early stopping. Both use class-specific empirical distributions of inner-fold
  OOF residuals. Paired bootstrap over airport groups (B = 10,000), Holm across A and B. Checks: current model with
  inner-OOF residuals; calibration and capture by operator type; B restricted to A's information. CatBoost 1.2.10
  installed into `.venv` (requirements updated, with LightGBM). Script and full output:
  `results/step_runs/q3_step3_models.py`, `q3_step3_output.txt` (run time 57 min).
- **Deviations:** none.
- **Result (out-of-fold, 4,680 reports):**

| Model | CRPS | vs current [95% CI] | R² | RMSE | MAE | Gini | Top 10% share | Dollar cal. | 95% cov. |
|---|---|---|---|---|---|---|---|---|---|
| Current (Step 2) | 1.0850 | — | 0.237 | 1.955 | 1.518 | 0.697 [0.643, 0.745] | 0.508 | 0.973 | 0.947 |
| A: mixed model | 1.0615 | −2.17% [−2.80, −1.54], Holm p < 0.001 | 0.267 | 1.916 | 1.487 | 0.714 [0.666, 0.758] | 0.479 | 0.994 | 0.951 |
| B: CatBoost | 1.0524 | −3.00% [−3.80, −2.22], Holm p < 0.001 | 0.280 | 1.900 | 1.475 | 0.730 [0.683, 0.772] | 0.516 | 0.976 | 0.948 |

  - B − A (descriptive): −0.0091 [−0.0161, −0.0020], −0.85%. Gini vs current: A +0.018 [+0.001, +0.033], B +0.033
    [+0.017, +0.052].
  - Dollar calibration by mass class 1 / 2 / 3 / 4–5: current 1.03 / 1.12 / 1.08 / 0.93; A 1.13 [0.98, 1.29] / 1.13 /
    1.16 [0.98, 1.39] / 0.94; B 1.05 / 1.05 / 1.09 / 0.94 (all CIs cover 1). By predicted decile: current 0.69–1.31,
    A 0.80–1.28, B 0.84–1.35.
  - A variance components (full fit): τ̂ aircraft type 0.403, τ̂ species 0.405, σ̂ 1.877 (folds: 0.37–0.43,
    0.38–0.46). Fixed effects close to Step 1 (piston 0.149, large animal 3.03, 11+ animals 4.22, mass 5 2.48); era
    0.96–1.05. Species: white-tailed deer ×2.00 (346 reports), mule deer ×1.75, gulls ×0.65 (245), unidentified small
    / medium birds ×0.48 / ×0.55. Aircraft: BA-31 Jetstream ×2.73 (31), B-737-700 ×0.62 (82).
  - B's tuned configs vary by fold (depth 4–8, 318–633 iterations): flat tuning surface.
- **Pre-specified checks:**
  1. Current model rescored with inner-OOF residual sets: +0.01% [−0.01, +0.03]; the residual source does not drive
     the comparison.
  2. By operator type, dollar calibration: current business 1.27 / private 1.21 / airline 0.88; A 1.33 / 1.20 / 0.90;
     B 1.17 / 1.00 / 0.92. Gini within type rises for both (airline 0.58 → 0.61 A, 0.63 B).
  3. B restricted to A's information: −2.70% [−3.41, −1.99] vs current, so of B's −3.00%, about 0.5 points come from
     flexibility (vs A's −2.17%) and 0.3 points from the extra features (engine model, month, weather, region, operator).
- **Answer:** both candidates beat the current model clearly (A −2.2%, B −3.0% CRPS; R² 0.267 and 0.280); CatBoost is
  better than the mixed model by a small, significant margin (−0.85%), mostly from flexibility on the same information,
  not from new features. The R² ceiling with pre-strike information stays near 0.28.
- **Decision:** the user adopted the mixed model (A) as Q3's current best (2026-12-02); CatBoost is recorded as the flexible benchmark (−0.85% CRPS vs A). Next: diagnose A.

## 2026-12-02 Diagnostics (exploratory): Q3 mixed model (Step 3 A)
- **Data:** Step 3 out-of-fold predictions of A, 4,680 reports, same folds; holdout not used. Script
  `results/step_runs/q3_diag_mixed.py`.
- **Headroom:** CatBoost with every pre-strike feature −0.85% CRPS vs A; with A's information only −0.54% (flexibility,
  i.e. interactions). Bias vs variance: in-fold train RMSE 1.83–1.86 vs OOF 1.86–1.96 (small gap; random effects
  partly fit noise); 97.4% of test reports have an aircraft type seen in training (OOF RMSE 1.91 vs 2.19 unseen).
- **Findings (ranked by relevance to the Q3 goal, expected cost by profile):**
  1. **Dollar calibration by flight phase is off, though the log-scale mean is right:** approach/descent 1.56,
     climb/departure 0.76, en route/local 2.09, ground 0.92, unknown 1.21; geometric calibration 0.99–1.01 in every
     phase. The spread differs by phase (Step 1 residual SD: climb 2.04, ground 2.09, approach 1.88, en route 1.57),
     and the residual sets vary by mass class only. Phase is a profile dimension, so expected costs by phase would be
     wrong by up to ×2 → spread (scale) model by phase and mass class (location-scale), not a mean change. Also by
     mass class A is 1.13 / 1.13 / 1.16 / 0.94 (Step 2: 1.03–1.08 / 0.93) and unknown animal size 3.08 (139 reports).
  2. Phase × mass interaction in the mean: explains 1.1% of OOF residual variance (F p < 1e−6); engine × size,
     operator × mass and size × mass explain nothing (p 0.21–0.98) → interaction term; consistent with CatBoost's
     −0.54% flexibility gain.
  3. Business/private owners in mass class 4–5 (99 reports): dollar calibration 2.26, geometric 1.17 (mean too high);
     overall business 1.33 → small segment; the operator × mass interaction is not significant overall (p = 0.98).
- **Not problems:** residual trend +0.008 per decade; airport, month 0% of residual variance; named operator 1.4%,
  engine model 0.7%, FAA region 0.4%; dollar calibration by era 0.89–1.11, by engine 0.99–1.26; 95% coverage 0.932–0.968
  in every segment checked; top 1% of reports hold 4.5% of CRPS; random effects: 73 aircraft types and 33 species with
  ≥ 20 reports cover 76% and 82% of reports.

## 2026-12-02 Q3 Step 4: Spread model by flight phase and mass class (location-scale)
- **Question:** does letting the predictive spread of log cost depend on flight phase and mass class fix the dollar
  calibration by phase of the mixed model (A), without worsening CRPS or calibration by mass class?
- **Motivation:** diagnostics of A (finding 1): dollar calibration by phase 0.76–2.09 while the geometric calibration is
  0.99–1.01, read as a spread problem (Step 1 residual SD by phase 1.57–2.09).
- **Plan (approved):** mean = A unchanged. Spread: Gamma GLM (log link) of squared inner-fold OOF residuals on phase
  group + mass class, fit inside each outer fold; predictive distribution $\hat\mu_i + \hat\sigma_i z$ with $z$ the pooled
  standardised inner-OOF residuals; dollar mean by smearing. Comparator A (class-specific residual sets). Primary: CRPS,
  paired bootstrap over airport groups (B = 10,000, seed 42); decision mainly on dollar calibration by phase and by mass
  class (CIs from 2,000 draws). Checks: (1) phase × class cells, operator type, animal size; (2) a wider scale model
  (+ animal size + operator type), reported only; (3) 50/80/95% coverage by phase. 4,680 reports 1990–2023, same folds;
  holdout not used. Script `results/step_runs/q3_step4_scale.py`, output `q3_step4_out.txt`.
- **Deviations:** none. A's rescoring reproduces Step 3 exactly (asserted).
- **Result:**
  - CRPS: S 1.0611 vs A 1.0615, −0.04% [−0.14, +0.07], p = 0.496. S_wide (check 2) −0.10% [−0.22, +0.01], p = 0.084.
  - Overall dollar calibration A 0.994 → S 1.031; Gini 0.714 → 0.720; 95% coverage 0.951 → 0.951.
  - Dollar calibration by phase, A → S: approach 1.56 → 1.30 [1.05, 1.61]; climb 0.76 → 0.80 [0.60, 1.07]; en route
    2.09 → 1.89 [1.53, 2.38]; ground 0.92 → 1.21 [0.97, 1.54]; unknown 1.21 → 0.89.
  - By mass class, A → S: 1.13 → 1.22 [1.07, 1.39]; 1.13 → 1.29; 1.16 → 1.39 [1.17, 1.65]; 0.94 → 0.92. By predicted
    decile S 0.78–1.42 (A 0.80–1.28).
  - Fitted SD multipliers (full 1990–2023 residuals): vs ground, approach 0.88, climb 0.94, en route 0.88, unknown 0.86;
    vs class 4–5, class 1 0.71, 2 0.84, 3 0.85. Predicted SD 1.46–2.38.
- **Pre-specified checks:**
  1. Cells: approach | 4–5 1.83 → 1.46, climb | 4–5 0.69 → 0.70, ground | 3 1.40 → 1.96, en route | 2 1.76 → 1.62.
     Operator type: business 1.33 → 1.51, private 1.20 → 1.34, airline 0.90 → 0.89. Size: unchanged except unknown (≈ 3).
  2. S_wide: phase 0.75–1.81, business 1.26; same pattern.
  3. Coverage by phase is more even under S (95%: 0.943–0.957; A ground 0.463 / 0.757 / 0.935 at 50 / 80 / 95%).
- **Exploratory follow-up (not in the plan):** mean log residual of A by phase × mass cell (n ≥ 50) is not zero:
  approach | 4–5 −0.28 (SE 0.08), climb | 4–5 +0.34 (0.11), climb | 1 −0.27 (0.11), climb | 2 −0.38 (0.14),
  ground | 3 −0.30 (0.13), ground | 4–5 +0.27 (0.13). Mass class 4–5 holds 73% of total cost, so these mean errors
  in the dominant class drive the phase-level dollar calibration.
- **Answer:** the spread model does not fix the phase miscalibration (approach and en route still 1.3–1.9, climb 0.8)
  and worsens it by mass class (1.22–1.39) and by operator type; CRPS is unchanged. The phase problem is not mainly
  spread: it sits in the mean, as a phase × mass interaction concentrated in the large aircraft that carry most cost.
- **Decision:** not adopted; A stays the current best (user, 2026-12-02). Next: phase × mass class interaction in A's mean (Step 5).

## 2026-12-02 Q3 Step 5: Phase group × mass class interaction in the mixed model's mean
- **Question:** does letting the flight-phase effect on log cost differ by mass class fix A's dollar calibration by
  phase and improve CRPS?
- **Motivation:** A's diagnostics (finding 2: phase × mass explains 1.1% of OOF residual variance, p < 1e−6; CatBoost
  flexibility gain 0.54 points) and Step 4 (the spread model did not fix phase calibration; A's mean log residual by
  cell reaches −0.28 in approach | 4–5 and +0.34 in climb | 4–5).
- **Plan:** run under the user's instruction to proceed step to step on their own judgement (2026-12-02); plan as
  drafted in chat. Candidate I = A's fixed effects + 12 phase × class interaction dummies (reference ground and class
  4–5), same crossed random intercepts (REML), same class-specific inner-OOF residual sets and smearing. Comparator A
  (Step 3 OOF rows). Primary: CRPS, paired bootstrap over airport groups (B = 10,000, seed 42), one candidate (no Holm).
  Decision jointly on CRPS and dollar calibration by phase and mass class (2,000 draws). Checks: (1) phase × class cells
  and operator type; (2) I_sparse without the en route | 3 (n 25) and unknown | 1 (n 10) terms, reported only;
  (3) train vs OOF RMSE. 4,680 reports 1990–2023, same folds; holdout not used. Interaction multipliers from the full
  fit with model-based REML SEs (as for A's effects in Step 3; the airport variance component of A's residuals is ≈ 0,
  so airport clustering adds little). Script `results/step_runs/q3_step5_interaction.py`, output `q3_step5_out.txt`;
  `fit_mixed` got a `formula` argument (default unchanged).
- **Deviations:** none.
- **Result:**
  - CRPS: I 1.0571 vs A 1.0615, −0.42% [−0.80, −0.04], p = 0.034. I_sparse −0.48% [−0.86, −0.10], p = 0.014.
  - R² 0.267 → 0.274; Gini 0.714 → 0.730 [0.682, 0.775]; top 10% capture 0.479 → 0.523; overall dollar calibration
    0.994 → 1.017; 95% coverage 0.951 → 0.952.
  - Dollar calibration by phase, A → I: approach 1.56 → 1.29 [1.04, 1.60]; climb 0.76 → 0.90 [0.67, 1.20]; en route
    2.09 → 1.76 [1.44, 2.19]; ground 0.92 → 0.99; unknown 1.21 → 1.13. By mass class: 1.11 / 1.20 / 1.16 / 0.96
    (A 1.13 / 1.13 / 1.16 / 0.94). By predicted decile 0.76–1.33 (A 0.80–1.28).
  - Joint Wald test of the 12 terms (full fit): χ² 70.1, p = 3e−10. Phase multipliers vs ground in class 4–5: approach
    0.29, climb 0.91, en route 0.26; the interaction multipliers for approach in classes 1–3 are 2.1–3.0 (CIs exclude
    1), so approach strikes are cheap relative to ground strikes for large aircraft only.
- **Pre-specified checks:**
  1. Mean log residual is ≈ 0 (|·| ≤ 0.02) in every cell with n ≥ 50 (A: up to ±0.38). Dollar calibration by cell
     improves where the log mean was off (approach | 4–5 1.83 → 1.25, climb | 1 1.26 → 0.96, ground | 3 1.40 → 1.09)
     but rises where A's errors had offset the smearing (approach | 1 1.17 → 1.36, | 2 1.33 → 1.66, unknown | 3 1.32 →
     1.68). Operator type unchanged (business 1.35, private 1.23, airline 0.92).
  2. I_sparse: −0.48%, same calibration and Gini; the two sparse terms change nothing.
  3. Train vs OOF RMSE gap: A 0.002–0.135, I 0.017–0.143; I's OOF RMSE is lower in every fold (no added overfitting).
- **Answer:** the interaction is real and improves the model modestly but significantly (CRPS −0.4%, Gini +0.016,
  top-10% capture +4 points) and removes the log-scale bias in every phase × class cell. Dollar calibration by phase
  improves but stays above 1 for approach (1.29) and en route (1.76) although the log mean there is now right, so the
  remaining dollar error is in the residual distribution (its right tail) by phase, not in the mean.
- **Decision:** adopted (auto-run, 2026-12-02): the CRPS gain is significant, the profile metrics improve, the fixed
  failure is the one diagnosed, and 12 interpretable terms add no overfitting. I is kept as planned rather than
  I_sparse (reported only; same scores). Next: diagnose I's dollar error by phase.

## 2026-12-02 Diagnostics (exploratory): Q3 interaction model (Step 5 I)
- **Data:** Step 5 out-of-fold predictions of I, 4,680 reports, same folds; holdout not used. Script
  `results/step_runs/q3_diag_interaction.py`, output `q3_diag_interaction_out.txt`.
- **Headroom:** CatBoost with A's information is only −0.12% CRPS vs I (was −0.54% vs A): the interaction took up nearly
  all the flexibility gain on this information; CatBoost with every pre-strike feature −0.44% vs I (extra features).
- **Findings (ranked by relevance to expected cost by profile):**
  1. **The spread differs by phase within mass class, and it alone explains the dollar error by phase.** OOF residual
     SD by phase: en route 1.59, approach 1.84, climb 1.96, unknown 1.97, ground 2.05; log r² on phase + class adj. R²
     0.012 (p = 3e−11). The class-level smearing factor over the factor of each cell's own residuals is 1.12–1.23 in
     every approach cell (matching approach dollar 1.29), 0.76–0.86 in climb classes 1, 2, 4–5 (climb 0.90), 0.73–0.83
     in ground classes 3, 4–5, 1.48 in en route | 2 (en route 1.76). Share above the predicted 90% quantile: ground
     0.139, climb 0.106, approach 0.083. With the mean now right in every cell (Step 5), this is a scale problem →
     phase-specific scale within the class residual sets (location-scale), which failed in Step 4 only while the mean
     was biased.
  2. Business 1.35 / private 1.23 dollar calibration: operator × mass and phase × operator explain nothing (p 0.99, 0.85)
     → nothing to add in the mean.
- **Not problems:** no remaining mean interaction (phase × size, phase × engine, size × mass, height × mass, struck ×
  mass, era × mass: adj. R² ≤ 0.0006, p ≥ 0.29); airport 0%, month 0.1%, named operator 1.3% of residual variance;
  trend +0.006 per decade; dollar calibration by phase is not driven by single reports (top 5 hold 18–36% of each
  phase's cost; removing them moves every ratio up, not toward 1).

## 2026-12-02 Q3 Step 6: Phase-specific scale on the interaction model (location-scale)
- **Question:** with the mean now right in every phase × class cell, does a phase-specific spread fix I's dollar
  calibration by phase (approach 1.29, en route 1.76)?
- **Motivation:** diagnostics of I (finding 1): residual SD by phase 1.59–2.05; log r² on phase + class p = 3e−11; the
  cell smearing factors match the phase dollar pattern. Step 4 tried this while the mean was biased.
- **Plan (auto-run):** mean = I unchanged. Candidate L: Gamma GLM (log link) of squared inner-OOF residuals on phase
  group + mass class, inside each outer fold; predictive distribution $\hat\mu_i + \hat\sigma_i z$ with $z$ the
  standardised residuals of the report's own mass class (keeps I's class shapes). Comparator I. Primary CRPS, paired
  group bootstrap (B = 10,000); decision jointly with dollar calibration by phase and mass class. Checks: (1) cells and
  operator type; (2) Step 4's pooled-shape form on I's mean (L_pooled), reported only; (3) 50/80/95% coverage and share
  above the predicted 90% quantile by phase. Same folds, holdout not used. Script `results/step_runs/q3_step6_scale.py`.
- **Deviations:** none (I's rescoring reproduces Step 5 exactly, asserted).
- **Result:**
  - CRPS: L 1.0564 vs I 1.0571, −0.07% [−0.13, −0.01], p = 0.035. L_pooled −0.07% [−0.16, +0.02], p = 0.13.
  - Overall dollar calibration 1.017 → 1.117 [0.951, 1.306]; Gini 0.730 → 0.731; coverage 0.506 / 0.801 / 0.949.
  - By phase, I → L: approach 1.29 → 1.13; climb 0.90 → 0.99; en route 1.76 → 1.60 [1.31, 1.99]; ground 0.99 → 1.33
    [1.06, 1.68]; unknown 1.13 → 0.94. By mass class 1.11 / 1.20 / 1.16 / 0.96 → 1.17 / 1.35 / 1.16 / 1.08.
  - SD multipliers (full fit): approach 0.88, climb 0.93, en route 0.89, unknown 0.87 vs ground; class 1 0.72, 2 0.84,
    3 0.85 vs 4–5.
- **Pre-specified checks:** (1) ground cells rise to 1.17–1.44, approach cells fall to 1.06–1.46; business 1.35 → 1.44,
  airline 0.92 → 1.02. (2) L_pooled: same phase pattern, class 3 worse (1.31). (3) Coverage by phase evens out (50%:
  0.484–0.519; ground's share above the 90% quantile 0.135 → 0.117).
- **Answer:** the phase-specific spread improves interval coverage by phase but not the dollar means: it moves the
  over-prediction from approach to ground, worsens overall (1.12) and mass-class calibration, and the CRPS gain is
  negligible (0.07%).
- **Decision:** not adopted (auto-run, 2026-12-02); I stays the current best. Before another attempt at phase dollar
  calibration, check whether the deviations exceed tail sampling noise (next entry).

## 2026-12-02 Diagnostics (exploratory): Is I's segment dollar miscalibration more than tail sampling noise?
- **Data:** Step 5 OOF predictions of I (4,680 reports); holdout not used. Script
  `results/step_runs/q3_diag_dollar_noise.py`.
- **Method:** simulate 2,000 data sets from I itself (log cost = OOF mean + a residual drawn from the report's mass class
  OOF residuals), and per segment the distribution of Σ predicted mean / Σ simulated cost; compare the observed ratio
  (two-sided simulation p; BH across the 29 phase, class, operator and phase × class segments, family fixed in the
  script before running). The simulation ignores estimation error in the mean, so its intervals are lower bounds.
- **Findings:**
  1. **Even a correct model shows large segment deviations in dollars:** 95% simulation ranges are 0.81–1.24 for
     approach (1,788 reports), 0.56–1.54 for en route (376), 0.72–1.40 for climb, 0.81–1.18 for mass class 1, and about
     0.5–2.0 for cells under 100 reports. The medians are above 1 (1.01–1.10), because a sample of a few hundred costs
     usually misses the rare largest events.
  2. **No segment deviation of I survives correction:** approach 1.29 (p = 0.032), en route 1.76 (0.017), business 1.35
     (0.024), approach | 1 (0.038) and approach | 2 (0.023) are nominal only; BH q < 0.05: none of 29. Mass classes
     p 0.37–0.69. Predicted deciles: lowest 0.76 (p = 0.016), others p ≥ 0.09.
  3. **Unknown animal size** (139 reports, outside the family): 3.15 vs a simulation range 0.51–2.17, p = 0.001: real
     over-prediction for strikes whose animal size is unknown.
- **Correction to earlier interpretation:** the airport-group bootstrap CIs of segment dollar calibration used since
  Step 2 resample only the observed costs and can understate uncertainty in small segments (en route: bootstrap
  [1.44, 2.19] vs simulation range 0.56–1.54 around 1; for approach the widths are similar). The phase dollar
  deviations that motivated Steps 4 and 6 (A's diagnostics, finding 1) were therefore partly tail noise. Step 5's
  adoption rests on CRPS and the log-scale bias (Wald p = 3e−10) and is unaffected.
- **Implication:** with these data, dollar calibration of segments of a few hundred reports cannot be checked more
  precisely than about ±25–50%; further changes aimed at phase dollar calibration cannot be validated in CV.

## 2026-12-02 Q3 next step: stop the model search (auto-run)
- **Evidence:** current best I: CRPS 1.0571 (no-skill 1.258, −16.0%; linear 1.091; A 1.0615), R² 0.274, Gini 0.730,
  top-10% capture 0.523, dollar calibration 1.017 overall and 0.96–1.20 by mass class (all within simulated noise),
  95% coverage 0.952. Headroom: CatBoost on the same information −0.12%, with every pre-strike feature −0.44%. No
  remaining mean interaction (p ≥ 0.29). Spread models (Steps 4, 6): ≤ 0.07% and no better dollar calibration. Remaining
  segment dollar deviations are not significant against tail noise (BH), except unknown animal size.
- **Decision:** stop. The Q3 goal criteria that CV can check are met (dollar calibration overall, by mass class and
  by decile within noise; cost capture Gini 0.73); the remaining headroom (≤ 0.44% CRPS) would need uninterpretable
  features or flexibility. Final model: I (Step 5). Known limits for the profile output: unknown-size profiles are
  over-predicted (×3, flag or exclude); phase- and operator-level dollar figures carry ±30–50% uncertainty from the tail.
- **Next:** consolidate I into `src/` and a notebook (reproduce CRPS 1.0571), then the one-time holdout confirmation
  (Jan 2024 – Aug 2026, 2026 separately), then expected cost by profile with CIs.

## 2026-12-02 Q3: Drop unknown-size reports from training? (exploratory)
- **Question (user):** should the 139 unknown-size reports (dollar calibration 3.15, dollar-noise diagnostics) be
  removed and the model refitted?
- **Data:** 4,680 reports 1990–2023, same folds; holdout not used. Script `results/step_runs/q3_check_unknown_size.py`.
- **Who they are:** 137 "Unknown bird" with no size recorded and 2 "Unknown bird or bat", 2000–2023; 3.0% of reports,
  0.7% of cost; mass classes and operators spread like the rest. OOF mean log residual −0.03 (log mean right), residual
  SD 1.69 (below the class SDs 1.84–2.15): the ×3 dollar over-prediction comes from a thinner right tail than their
  class's, on a segment holding 0.7% of cost.
- **Refit without them (K), scored on the 4,541 known-size reports vs I trained on all:** CRPS +0.06% [−0.04, +0.16];
  dollar calibration 1.003 → 1.039; by class 1.11 / 1.20 / 1.15 / 0.94 → 1.11 / 1.17 / 1.15 / 1.00; by phase unchanged
  (approach 1.28 → 1.30, en route 1.77 → 1.76); Gini 0.730 → 0.732. Full-fit coefficients: median |Δ| 0.017 on the log
  scale, max 0.34 (unknown phase | class 1, 10 reports); τ̂ unchanged.
- **Answer:** dropping them changes nothing for the other reports; they have their own size level, so they barely
  influence the rest of the model.
- **Decision:** keep them in training; leave unknown-size profiles out of the expected-cost-by-profile output, because
  they are not actionable and their dollar mean is over-predicted (user, 2026-12-02).

## 2026-12-02 Q3: Preview of the client output, expected repair cost by profile (exploratory)
- **Question (user):** what predicted cost can be given to a client from the final model?
- **Data:** final model I fitted on all 4,680 costed reports 1990–2023; damage rates from the Q2 table, airplane strikes
  2016–2023 with known damage (descriptive); holdout not used. Script `results/step_runs/q3_profile_preview.py`.
- **Method:** profile = animal size (small / medium / large) × phase (4 known groups) × mass class. Expected repair cost
  of a profile = mean model-expected cost ($\exp(\hat\mu_i)$ × class smearing factor, era set to 2016–23) over the
  profile's costed reports; 95% percentile CIs from an airport-group bootstrap with refit (B = 200); single-strike
  10/50/90% quantiles from the predictive mixture; expected cost per strike = expected cost × the profile's damage rate.
- **Results (2026 dollars):**
  - Expected repair cost of a damaging strike, mass class 4–5: large bird in climb $1.26M [1.06, 2.19], on ground
    $0.91M [0.66, 1.56], in approach $0.38M [0.30, 0.66]; medium bird in climb $0.66M, approach $0.19M; small bird in
    climb $0.41M, approach $0.13M. Class 1 (light aircraft): $6k–38k.
  - Single strikes are unpredictable: large bird, climb, class 4–5 has median $150k and 80% range $8k–2.4M.
  - Expected cost per strike (× damage rate): large bird, climb, class 4–5 $650k (damage rate 0.52); small bird,
    approach, class 4–5 $2.5k (0.020).
  - Summed over 2016–23 strikes: large birds are 8% of strikes and 56% of expected repair cost, small birds 76% and
    16%; large bird climb on class 4–5 aircraft alone is 0.8% of strikes and 23% of cost.
  - CIs are right-skewed (point estimate in the lower part of the interval); profiles with fewer than about 30 costed
    reports (most en route cells) have intervals spanning ×3–10.
- **Caveat:** costs are reported for 24.6% of damaging strikes, more often for expensive ones and for business/private
  owners, so cost per damaging strike and per strike are probably upper-leaning in level; the ranking between profiles
  is the more robust output. Damage rates are per reported and inspected strike (carcass-found reports have no damage
  level).

## 2026-12-02 Q3 consolidation
- Final model I consolidated in `src/cost_model.py` (`add_cost_model_columns`, `assign_folds`, `fit_mixed`,
  `predict_mixed`, `inner_residuals`, `score_predictive`, `cross_validate`, `crps_empirical`, `cost_capture`,
  bootstrap helpers) with `tests/test_cost_model.py` (40 tests pass). It reproduces the Step 5 out-of-fold scores
  exactly: identical folds, per-report CRPS and expected cost (max difference 0); CRPS 1.0571, dollar calibration
  1.017, Gini 0.730, top-10% 0.523, 95% coverage 0.952. The era level of 2016 onward is now named "2016+" (holdout
  years share it; values unchanged).

## 2026-12-02 Q3 holdout confirmation: plan (written before any holdout cost is looked at)
- **Data:** costed airplane reports January 2024 – August 2026 (`build_cost_table(years=(2024, 2026))`, 2026 months
  1–8): 321 reports (2024: 141, 2025: 123, 2026: 57), 242 airport groups; 96% of aircraft types and species seen in
  training. Covariate counts only were checked: unknown animal size is 12% of holdout reports (3% in training).
- **Frozen model:** I fitted once on all 4,680 reports 1990–2023; residual sets per mass class = the 1990–2023 5-fold
  out-of-fold residuals of I (the analogue of the inner-fold sets used in CV); expected cost by smearing within class;
  era of holdout reports = 2016+. No-skill: Gaussian with the 1990–2023 mean and SD of log cost. A (Step 3) fitted the
  same way as a secondary comparator.
- **Primary:** CRPS skill of I vs no-skill on the holdout (relative difference of mean CRPS), paired bootstrap over
  airport groups (B = 10,000, seed 42), 95% percentile CI; judged against the CV skill (−16.0%) without a threshold.
- **Secondary (descriptive), overall and separately for 2024–25 and Jan–Aug 2026:** RMSE, R², median absolute log
  error, mean log residual; dollar calibration Σ predicted / Σ observed with group-bootstrap CI and with the range
  simulated under the frozen model (2,000 draws; tail noise), overall and by mass class; Gini and top-10% / 20% cost
  capture; 50 / 80 / 95% coverage. I vs A CRPS (paired bootstrap), to see whether the interaction holds out of time.
- **Check (pre-specified):** the same metrics without unknown-size reports (they are left out of the profile output).
- **Confirmatory effects:** the frozen fixed-effect specification without era (one level in the holdout) refitted on
  the 321 reports with the same random intercepts (REML); all-zero design columns dropped if any. Joint Wald test per
  factor (mass, engine, size, number struck, phase, height, time of day, operator type, phase × mass), model-based SEs,
  Benjamini–Hochberg q < 0.05 across the 9 factors; and the share of levels (with ≥ 10 holdout reports) whose
  estimate has the same sign as in the 1990–2023 fit. Low power: about 320 reports for about 40 coefficients, so a
  non-significant factor is not evidence of non-replication.
- **Caveat to report:** 2024–25 strike counts and damage were used by Q1 and Q2 (not costs); costs of 2024–26 have never
  been modelled; 2026 costs may be entered with a lag.

## 2026-12-02 Q3 holdout confirmation: result (holdout used once)
- **Run:** `notebooks/09_cost_model.ipynb` section 6, exactly as planned (previous entry); no deviations. The notebook
  also reproduces the CV numbers (CRPS 1.0571, skill −16.0% [−17.4, −14.5] vs no-skill) and gives the effects and the
  profile table (`results/tables/09_*.csv`, figures `09_profile_costs_airliners.png`, `09_holdout_calibration.png`).
- **Data:** 321 costed airplane reports (2024: 141, 2025: 123, Jan–Aug 2026: 57), 242 airport groups.
- **Primary:** CRPS I 1.239 vs no-skill 1.523: −18.6% [−22.7, −14.4], p < 1e−4 (CV −16.0%). 2024–25 −18.5%, 2026 −19.4%.
  Absolute CRPS is higher than in CV (1.239 vs 1.057) because the holdout is more dispersed (no-skill 1.523 vs 1.258).
- **Secondary:**
  - R² (log) 0.283 (CV 0.274); median |log error| 1.35 (CV 1.20); mean log residual −0.24 (2024 −0.04, 2025 −0.45,
    2026 −0.29): typical recent costs are lower than predicted.
  - Coverage 50 / 80 / 95%: 0.433 / 0.729 / 0.919 (CV 0.505 / 0.804 / 0.952); residual SD by class 1.68 / 2.06 / 2.51 /
    2.44 (CV 1.55 / 1.84 / 1.87 / 2.15): intervals too narrow out of time.
  - Dollar calibration: 2024–25 0.96 [0.62, 1.69] (simulated range 0.55–1.91); all 0.52 [0.25, 1.55] (simulated
    0.56–1.81); 2026 0.16 (simulated 0.32–3.86). By class 0.72 / 1.34 / 1.69 / 0.48, each inside its simulated range
    except class 4–5 (0.48 vs 0.52–1.94). Descriptive (post hoc): one report, an A-330 Canada goose strike in climb in
    January 2026 with a $60M repair cost (predicted $1.9M), holds 52% of all holdout cost; without it the overall
    ratio is 1.05. By predicted quintile the holdout follows the CV curve except the top quintile.
  - Cost capture: Gini 0.857 overall (driven by the $60M report, which the model ranked near the top), 0.670 in
    2024–25 (CV 0.730); top-10% share 0.689 (2024–25 0.346).
  - I vs A (no interaction): −0.3% [−1.5, +0.9], p = 0.66: the interaction's CV gain (−0.42%) is not confirmed (low power).
- **Check (known size only, 281 reports):** skill and calibration as overall (dollar 0.50, R² 0.291, coverage 0.918).
- **Confirmatory effects (refit on the holdout, BH across 9 factors):** animal size χ² 15.0 (q = 0.017), engine type
  (q = 0.038), number struck (q = 0.038) replicate; mass (q = 0.37), phase (0.39), height (0.47), time of day (0.80),
  operator type (0.21), phase × mass (0.54) not significant. 23 of 28 levels with ≥ 10 holdout reports keep their sign.
  τ̂ species 0.91 on the holdout (0.42 in 1990–2023).
- **Answer:** out of time, the model ranks and discriminates costs as well as in CV (skill −18.6%, R² 0.28), and its
  dollar means are calibrated in 2024–25; the overall dollar shortfall is one $60M event, consistent with the heavy tail
  the model already assumes but at its edge. Two limits show up: the predictive intervals are too narrow out of time,
  and typical 2025–26 costs are about 25–35% below prediction (possibly entry lag). Size, engine and number struck
  replicate; the other factors are not significant on 321 reports.
- **Caveat:** 2024–25 strike counts and damage were used by Q1 and Q2 (not their costs); 2026 is the only never-analysed
  year. The holdout is now used and no longer clean.
- **Decision:** Q3 closed with model I (auto-run under the user's "Both", 2026-12-02); no model change after the holdout.

## 2026-12-02 Final cleanup
- **Removed:** `results/step_runs/` (47 step and diagnostics scripts and outputs as run; git history, commit `e6ab25e`),
  `src/scoring.py::holm_adjust` and its test (no final notebook uses it), unused requirements (lightgbm, catboost,
  plotly, streamlit), README rows for unused data sources and the superseded analysis plan.
- **Moved:** the Q2 one-time confirmation (`q2_step5_confirm.py`) into notebook 07 section 5. Rerun reproduces the
  logged numbers exactly (log loss 0.1462, AUC 0.826, calibration 0.990, BH q: size and number struck < 0.001, mass
  0.010, height 0.021, phase 0.24, month 0.39, time of day 0.92; species r 0.56); `07_confirmation_2026_effects.csv`
  unchanged.
