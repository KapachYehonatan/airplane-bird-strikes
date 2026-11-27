# Analysis log

## 2026-11-22 Step 1: Choosing the airport ranking model
- **Question:** Do shrinkage models predict each airport's future strike rate better than raw rates, and do peer covariates add to that?
- **Plan:**
  - **Models:** M1 is the raw observed/expected ratio. M2 is gamma–Poisson empirical Bayes shrinking toward the national rate. M3 is a negative binomial (NB) regression on peers (year, FAA region, traffic size quartile, air-carrier share) plus EB shrinkage toward the peer rate.
  - **Test:** fit on 2016–2021 and predict 2022–2025 strikes per airport at the national rates for 2022–25. The score is Poisson deviance per airport.
  - **Inference:** a paired bootstrap over airports (B = 10,000, seed 42) gives percentile CIs and a two-sided p from test inversion. Holm correction across 2 comparisons (A: M2 vs M1; B: M3 vs M2).
  - **Data:** ATADS airports with operations in all 10 years, all strikes; airport-years are summed per airport for scoring.
- **Deviations:**
  - **Join:** the approved ICAO-to-FAA rule (strip "K" / "PH" / "PA") failed for Hawaii, Alaska, the territories and Palm Beach (KDJT in the strike data, PBI in ATADS). Those airports would have had zero strikes. With the user's approval, the analysis was restricted to the contiguous US and KDJT was mapped to PBI. 22 ATADS airports were dropped, leaving 492 airports and 4,920 airport-years.
  - **Comparison A is degenerate:** M1 predicts 0 strikes for the 2 airports with no 2016–21 strikes, both of which had strikes in 2022–25, so M1's deviance is infinite. The test was not changed.
  - **Implementation:** the NB model was fitted with `statsmodels` `NegativeBinomial` (NB2, which also estimates the dispersion α).
- **Result (all strikes; 70,550 train and 63,077 test strikes):**

| Comparison | Mean deviance difference [95% CI] | % change in deviance [95% CI] | p | p (Holm) |
|---|---|---|---|---|
| A: M2 vs M1 | infinite (M1 deviance is infinite for 2 airports) | not estimable | < 0.001 | < 0.001 |
| B: M3 vs M2 | 0.103 [0.041, 0.169] | -0.671% [-1.160, -0.283] | < 0.001 | < 0.001 |

  - **Mean test deviance per airport:** M1 is infinite, M2 15.349, M3 15.246.
  - **Spearman correlation** of the 2016–21 risk with the 2022–25 observed rate: M1 0.922, M2 0.923, M3 0.923.
  - **Heterogeneity between airports** (from the fitted gamma prior):
    - Against the national rate: k = 0.783, so an airport at the 90th percentile has 3.944× the median airport's rate.
    - Against peers: k = 1.249, so the 90th percentile has 2.909× the median.
- **Pre-specified checks:**
  1. **Damaging strikes:**
     - M1 deviance is infinite for 46 airports (110 airports had zero damaging strikes in 2016–21).
     - M3 vs M2: -5.090% [-8.356, -1.781], p = 0.003.
     - Spearman correlation with the test period: M1 0.483, M2 0.487, M3 0.509.
     - Spearman correlation between the all-strike and damaging-strike rankings: M1 0.668, M2 0.688, M3 0.734.
  2. **Excluding carcass-found reports:** Spearman correlation with the main ranking is 0.958 for M1, 0.958 for M2 and 0.959 for M3.
  3. **Do strikes scale with traffic** (airport totals, NB)? The elasticity β = 1.113 [0.998, 1.227], and p = 0.054 for β = 1.
- **Answer:**
  - Raw rates fail outright for airports with no strikes in the training years.
  - Shrinking toward peers (M3) predicts future airport strikes significantly better than shrinking toward the national mean (M2). The gain is small for all strikes (0.7%) and larger for damaging strikes (5.1%).
- **Decision:** the user chose M3 (EB shrinkage toward peers) as the ranking model. Next is Step 2: flagging airports against their peer benchmark.

## 2026-11-22 Step 2: Flagging airports against their peer benchmark
- **Question:** Which airports have a strike rate per flight credibly above or below the rate expected for similar airports?
- **Plan:**
  - **Model:** the M3 peer model (NB2, refitted on 2016–2025) gives each airport's expected count $E_i$.
  - **Test:** $z_i = (O_i - E_i)/\sqrt{\phi E_i}$, two-sided. $\phi$ is the within-airport overdispersion: Pearson χ²/df of a Poisson model with airport and year fixed effects.
  - **Decision rule:** BH FDR, q < 0.05, across airports.
  - **Effect size:** EB-shrunk relative risk vs peers with a gamma 95% interval, plus excess strikes per year.
  - **Data:** 492 contiguous-US airports, 133,627 strikes.
- **Deviations:** none in how the plan was run. **However, a problem was found:** the NB2 peer model is miscalibrated. Pooled observed/expected is 0.643 overall and 0.538 in the largest size quartile. NB2's estimating equations down-weight large expected counts, so the benchmark fits small and medium airports and overpredicts the hubs.
- **Result:**
  - **Fitted values:** $\phi$ = 3.174, $k_3$ = 1.364, NB α = 0.873. The BH cut-off is |z| ≥ 2.135.
  - **Flags:** 122 airports above peers, 206 below, 164 not flagged.
  - **By expected count:** 34 of the 44 airports with $E_i$ > 1,000 are flagged *below*.
  - **Airports flagged above:** they hold 38.0% of strikes, with about 2,209 excess strikes per year in total.
  - **Top airports by excess strikes per year:**
    - Sacramento (SMF): RR 2.266 [2.157, 2.376], 91.8 excess strikes per year.
    - Teterboro (TEB): RR 6.127 [5.736, 6.530], 76.4 per year.
    - Denver (DEN): RR 1.127 [1.099, 1.156], 67.9 per year.
- **Pre-specified checks:**
  1. **φ = 1:** 153 above, 260 below, 79 not flagged.
  2. **Damaging strikes:** φ = 0.914; 33 above and 19 below; 22 of the 33 are also flagged above on all strikes. The top airports are SMF (RR 7.138 [5.988, 8.388]), SLC (2.788) and SFB (2.396).
  3. **No carcass reports:** 129 above and 190 below; 97 of the 122 above-peer flags remain.
- **Answer:** the run flags most airports, but because the benchmark is miscalibrated, the flags are **not reliable**. This is especially true of "below peers", which is largely an artefact for the big hubs. The flags should not be reported to a client yet.
- **Decision:** the user approved Step 2b, which fixes the benchmark calibration.

## 2026-11-22 Step 2b: Flagging airports with a calibrated peer benchmark
- **Question:** the same as Step 2.
- **Plan:** the same as Step 2, with one change: the peer expectation $E_i$ comes from a Poisson GLM (quasi-likelihood) with the same covariates (year, FAA region, size quartile, air-carrier share). Its estimating equations make the fitted totals equal the observed totals within each year, region and size class. $\phi$, $k_3$ (marginal NB ML), BH FDR and the three checks are unchanged.
- **Deviations:** none.
- **Result:**
  - **Calibration:** observed/expected is 1.000 overall and in each size quartile.
  - **Fitted values:** $\phi$ = 3.174, $k_3$ = 1.243. The BH cut-off is |z| ≥ 2.108.
  - **Flags:** 121 airports above peers, 233 below, 138 not flagged. Flags are now spread over all size quartiles (above/below: Q1 20/54, Q2 29/57, Q3 34/66, Q4 38/56).
  - **Effect sizes:** among the 121 flagged above, 95 have shrunk RR ≥ 1.5 and 56 have RR ≥ 2.
  - **Airports flagged above:** they hold 51.9% of strikes and account for about 3,259 excess strikes per year; the top 10 account for 32.9% of that excess.
  - **Top airports by excess strikes per year:**
    - Denver (DEN): RR 1.770 [1.725, 1.815], +261.7 a year.
    - Memphis (MEM): RR 2.140 [2.058, 2.223], +138.3 a year.
    - Sacramento (SMF): RR 4.466 [4.252, 4.684], +127.5 a year.
    - Cincinnati (CVG): RR 2.033, +89.7 a year.
    - Dallas Love Field (DAL): RR 1.990, +85.7 a year.
  - **Largest deficits:** Atlanta (ATL), RR 0.520, -260.5 a year; Seattle (SEA), RR 0.365; Miami (MIA), RR 0.323.
  - **Shape of the distribution:** the median airport has O/E = 0.715, against a mean of 0.956. The distribution of O/E is right-skewed, so the peer *mean* sits above the typical airport.
- **Pre-specified checks:**
  1. **φ = 1:** 154 above, 273 below, 65 not flagged.
  2. **Damaging strikes:** φ = 0.914, $k_3$ = 2.580. 34 airports flagged above and 11 below; 25 of the 34 are also flagged above on all strikes. The top airports are SMF (RR 8.608 [7.220, 10.116]), SLC (2.781) and MCO (1.653).
  3. **No carcass reports:** 127 above and 213 below; 99 of the 121 above-peer flags remain, and 196 of the 233 below-peer flags.
- **Answer:**
  - With a calibrated benchmark, about 72% of airports differ from their peer expectation by more than chance and normal year-to-year variation, so between-airport differences are real and large.
  - Statistical significance therefore barely separates airports. Effect size (RR and excess strikes per year) is what distinguishes them.
  - "Below peers" partly reflects the right skew: most airports sit below the peer mean.
- **Decision:** the user asked for a full model evaluation, so Step 1b reruns Step 1 with the calibrated benchmark and the full set of metrics.

## 2026-11-22 Step 1b: Re-evaluating the ranking models with the calibrated benchmark
- **Question:** With the calibrated (Poisson GLM) peer benchmark, does M3 forecast airports' future strikes better than M2? And how good are the forecasts in absolute terms?
- **Plan:**
  - **Models:** M0 (no skill, every airport at the national rate), M1 (raw rate), M2 (EB shrinkage toward the national rate) and M3 (EB shrinkage toward the Poisson-GLM peer benchmark). Covariates are computed from the training years only.
  - **Split:** fit on 2016–2021, evaluate on 2022–2025; 492 airports.
  - **Primary test:** M3 vs M2 mean Poisson deviance, paired bootstrap over airports (B = 10,000, seed 42), two-sided.
  - **Descriptive metrics:** mean deviance, out-of-sample $R^2_{dev}$ against M0, Spearman rank stability (bootstrap CIs), calibration slope (quasi-Poisson Wald CI), calibration by decile, and 95% predictive-interval coverage (Wilson CI).
  - **Check:** damaging strikes as the outcome.
- **Deviations:**
  - Not a deviation, but expected: M1 gives an infinite mean deviance (and $R^2_{dev}$ of −∞) because 2 airports (all strikes) and 46 (damaging) were forecast at 0 and then had strikes.
  - M1's calibration slope is fitted on airports with a forecast above 0: 490 for all strikes, 382 for damaging.
- **Result (all strikes; 70,550 train and 63,077 test strikes; k2 = 0.783, k3 = 1.154):**

| Metric | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| Mean deviance | 128.768 [107.868, 153.085] | inf | 15.349 [10.927, 21.763] | 15.267 [10.871, 21.670] |
| R2_dev | 0 | -inf | 0.881 [0.833, 0.915] | 0.881 [0.834, 0.916] |
| Spearman | n/a | 0.922 [0.906, 0.934] | 0.923 [0.907, 0.935] | 0.923 [0.908, 0.935] |
| Calibration slope | 1.248 [1.139, 1.356] | 0.992 [0.965, 1.020] | 0.998 [0.971, 1.025] | 0.999 [0.972, 1.025] |
| 95% PI coverage | 0.128 [0.101, 0.160] | 0.539 [0.494, 0.582] | 0.681 [0.638, 0.721] | 0.675 [0.632, 0.715] |

  - **Primary test (M3 vs M2):** the mean deviance difference (M2 − M3) is 0.083 [0.034, 0.135]; M3's deviance is −0.538% [−0.934, −0.234] lower; p = 0.001.
  - **Calibration by decile (M3):** 1.290 in the lowest-risk decile; 0.923 to 1.157 in the other deciles.
- **Pre-specified check (damaging strikes; 2,395 train and 1,965 test strikes):**

| Metric | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| Mean deviance | 3.502 | inf | 1.767 | 1.691 |
| R2_dev | 0 | -inf | 0.495 [0.353, 0.616] | 0.517 [0.381, 0.632] |
| Spearman | n/a | 0.483 | 0.487 | 0.505 [0.435, 0.569] |
| Calibration slope | 1.172 | 0.913 [0.854, 0.971] | 0.991 [0.942, 1.041] | 0.969 [0.923, 1.016] |
| 95% PI coverage | 0.866 | 0.825 | 0.967 [0.948, 0.980] | 0.961 [0.940, 0.975] |

- **Answer:**
  - M3 forecasts significantly better than M2, but the gain is tiny (0.5%).
  - For all strikes, both models explain 88% of the no-skill model's out-of-sample deviance, rank airports stably (Spearman 0.923) and are well calibrated (slope ≈ 1).
  - However, their 95% intervals cover only about 68% of airports, so they are too narrow.
  - For damaging strikes, forecasts are much weaker ($R^2_{dev}$ ≈ 0.5), but the intervals are well calibrated.
- **Decision:** the user chose to step back and check the rate model's assumptions before going further.

## 2026-11-22 Diagnostics (exploratory): checking the strike-rate model's assumptions
- **Data:** training years only (2016–2021), 492 airports, 2,952 airport-years, 70,550 strikes. The 2022–25 test years were not looked at.
- **Findings:**
  1. **Proportional to traffic: fails.** The elasticity is 1.198 [1.153, 1.243] (quasi-Poisson, airport-years; the CI ignores clustering within airports, so it is too narrow). Pooled observed/expected by traffic octile is non-monotone (0.70–1.19). Traffic explains little compared with airport identity.
  2. **Poisson or constant φ within airports: fails.** The year-to-year variance/mean ratio rises with the mean, from 0.844 (mean 0.5 per year) to 5.664 (mean 138). The log-log slope is 1.367, between Poisson (1) and NB2 (2). The constant φ = 3.174 is too large for small airports and too small for large ones.
  3. **Stable airport rates: mostly holds.** The correlation of airport log rate ratios across years is 0.903 at lag 1 and 0.863 at lag 5. There is slight drift: the implied true SD of airport trends is 0.084 per year.
  4. **Gamma-distributed airport differences: fails.** For 240 airports with E ≥ 100, log(O/E) has skewness −0.393; a gamma prior with k = 0.783 implies −1.283, and a lognormal implies 0. The normal Q-Q plot is close to straight, with a lighter upper tail.
  5. **Excess zeros: none.** 317 zero airport-years were observed against 324.7 expected under Poisson.
- **Decision:** the user approved M4, an NB GLMM fitted with PyMC. Covariates: traffic mix, flyway and elevation (from OurAirports, with Palm Beach's DJT mapped to PBI). Covariate selection by backward elimination on PSIS-LOO, within 2 SE (Step 3a), then out-of-sample evaluation (Step 3b).

## 2026-11-22 Step 3a (in progress): Covariate selection for M4
- **Plan:** as approved.
  - **Model:** NB GLMM with year effects and an airport random effect.
  - **Candidates:** size, air-carrier, air-taxi, military and local shares, elevation, and flyway.
  - **Metric:** PSIS-LOO ELPD per airport-year, training years 2016–2021 only.
  - **Rule:** backward elimination, dropping the term whose removal costs least while the loss is < 2 SE.
  - **Stopping rule:** stop if R-hat ≥ 1.01, ESS < 400, any divergences, or > 1% of Pareto k > 0.7.
- **Environment:** PyMC was first installed into the global Python by mistake, which upgraded numpy, scipy and matplotlib and broke pyarrow. The global environment was restored; PyMC now runs in the project's `.venv`. `requirements.txt` gained `lxml`, `pymc` and `arviz`, and pandas is pinned below 3.
- **Attempt 1 (non-centred $u_i$, year effects without an intercept):** the full model failed (R-hat 1.02, minimum bulk ESS 192, no divergences). The slowest parameters were the year effects, the flyway effects and the $u_i$ of the largest airports. The run stopped as planned.
- **Deviation (approved by the user, one fit only):** the model was reparameterised without changing the likelihood: centred $u_i$, centred flyway indicators, and $eta_t = eta_0 + 	au_t$ with $	au_{2016} = 0$, $eta_0 \sim N(0, 2.5)$ and $	au \sim N(0, 1)$.
- **Attempt 2 (full model, 5.0 min):**
  - **Convergence:** still below the criteria. R-hat reached 1.01 (8 coefficients, $eta_0$ and 34 airport effects); the minimum bulk ESS was 278 (air-carrier share); no divergences; Pareto k > 0.7 for 0.37% of points.
  - **Variance terms:** $\sigma_u$ = 0.881 [0.819, 0.949]; $\psi$ = 0.076 [0.066, 0.086].
  - **Rate ratios per 1 SD:** size 0.850 [0.756, 0.949]; air-carrier share 1.567 [1.328, 1.856]; air-taxi share 1.178 [1.047, 1.314]; military share 1.071 [0.980, 1.169]; local share 0.606 [0.509, 0.716]; elevation 0.958 [0.874, 1.051].
  - **Flyways vs the average airport:** Pacific 0.708 [0.565, 0.900]; Central 1.144 [0.867, 1.479]; Mississippi 1.190 [0.951, 1.453].
  - **ELPD-LOO:** −8,302.8 (SE 76.9).
  - **Status:** these estimates are provisional until the fit meets the convergence criteria.
- **Exploratory LOO predictive checks of attempt 2** (training years only; provisional because convergence was not met):
  - **95% LOO interval coverage:** 0.961 [0.953, 0.967]. By quartile of predicted count: 0.988, 0.947, 0.940, 0.969.
  - **PIT tails:** 0.025 of values below 0.025 and 0.035 above 0.975 (ideal: 0.025 each); KS test against uniform, p = 0.447.
  - **Point accuracy:** LOO deviance per airport-year 2.905, against 25.220 for the national-rate model, so $R^2_{dev}$ = 0.885.
  - **Calibration:** observed/predicted 0.985.
  - **Bug found and fixed:** the first computation passed the PSIS weights to `psislw` transposed. Those results were discarded.
- **Further deviations (approved by the user):**
  - **Attempt 3 (no-covariate model, reparameterised as in attempt 2):** still failed (ESS 183). The cause was a redundancy between $eta_0$ and the mean of the $u_i$ (posterior correlation −0.934). $eta_0 + u_i$ was well estimated, so predictions were unaffected. The proposed fix is to write the model with one level per airport: $lpha_i \sim N(\mu_lpha + x_i^	op\gamma, \sigma_u)$.
  - **Covariates explain 55.1% [49.5, 60.1] of between-airport variance** (full model, provisional).
  - **Change of approach (user):** no exhaustive refitting. Time-varying covariates are added, the selection is done with fast GLMs, and year effects become a nuisance term to be tested in the forecast.

## 2026-11-22 Step 3a (fast selection): which covariates matter
- **Data:** training years 2016–2021 only; 492 airports, 2,952 airport-years.
- **Within-airport (time-varying) terms**, each a deviation from the airport's own 2016–21 mean and scaled by its SD:
  - **Candidates:** traffic (log operations) and the air-carrier, air-taxi, military and local shares.
  - **Method:** Poisson GLM with airport fixed effects and no time term; rolling one-year-ahead forecasts for 2018–2021; total Poisson deviance; all 32 subsets; one-SE rule with the SE across airports.
  - **Result:**
    - No within terms gives a deviance of 6,928.2. The best subset is **the air-carrier share deviation alone**: 6,658.9 (−3.89%).
    - Every two-term subset is within 1 SE of it, so the one-SE rule **selects air-carrier deviation only**.
    - Effects, as rate ratios per 1 SD of yearly change (all 5 terms together, quasi-Poisson CIs): air carrier 1.052 [1.037, 1.067]; air taxi 1.027 [1.006, 1.049]; traffic 0.977 [0.966, 0.989]; military 0.983 [0.966, 1.001]; local 0.999 [0.974, 1.025].
- **Between-airport (fixed) terms:**
  - **Method:** airport effects from a Poisson GLM with airport and year fixed effects (quasi-Poisson SEs). ASG and TOP had no training strikes, so they were excluded, leaving 490 airports. These effects were then regressed on the candidates with weights $1/(\mathrm{sd}^2 + 	au^2)$, where the DerSimonian–Laird $	au^2$ = 0.298. All 128 subsets were scored with 10-fold CV R² and the one-SE rule.
  - **Deviation:** the user approved weights of $1/\mathrm{sd}^2$. Those were changed to $1/(\mathrm{sd}^2 + 	au^2)$, the standard meta-regression weights, so the big airports don't dominate; $1/\mathrm{sd}^2$ is reported as a sensitivity analysis.
  - **Main result:**
    - The best subset (5 terms: size, air-carrier, air-taxi and local shares, flyway) has CV R² 0.543 (SE 0.030). The one-SE rule **selects local share + flyway**, with CV R² 0.518. The best single term reaches 0.488 and the full 7-term model 0.541.
    - **Dominance (share of explained R²):** local 0.442, air carrier 0.305, air taxi 0.117, flyway 0.078, size 0.042, military 0.013, elevation 0.002.
    - **Effects (full model):** local 0.654 [0.557, 0.768]; air carrier 1.543 [1.326, 1.796]; air taxi 1.172 [1.058, 1.298]; size 0.783 [0.707, 0.866]; Pacific 0.717 [0.577, 0.891]; elevation 0.972 [0.895, 1.055].
  - **Sensitivity ($1/\mathrm{sd}^2$ weights):** selects size + local share + flyway (CV R² 0.476 against a best of 0.500). The dominance ranking is the same at the top: local, then air carrier.
- **Answer:**
  - **Between airports:** traffic mix explains most of the explainable differences, mainly the local (training) share and the air-carrier share, which are strongly correlated (r = −0.74) and largely interchangeable. Flyway adds a little. Elevation and military share add nothing.
  - **Over time:** yearly changes in an airport's air-carrier share improve one-year-ahead forecasts by about 4%. The other time-varying terms add nothing beyond it.
- **Decision:** the user approved the final GLMMs A and B.

## 2026-11-22 Step 3b: Final GLMMs, full forecasts of 2022–2025
- **Question:** With the selected covariates, does keeping year effects (B) forecast airports' 2022–25 strikes better than a model with no time term (A), when neither model is given the test years' national rate?
- **Plan:**
  - **Model:** $\log\mu_{it} = \log(n_{it}/10^4) + lpha_i + \delta \cdot 	ext{ac\_dev}_{it}$ [+ $	au_t$ in B]. The airport levels are $lpha_i \sim N(\mu_lpha + \gamma \cdot z(	ext{local share}) + 	ext{flyway}, \sigma_u)$, and the noise is NB with dispersion $\psi$.
  - **Fitting:** PyMC, 4 × (1,000 + 1,000) draws, seed 42, on 2016–21.
  - **Forecast:** posterior predictive 4-year totals for 2022–25. In B the future national level is fixed at 2021.
  - **Metrics:** deviance per airport, $R^2_{dev}$ against M0 (the 2021 national rate × test operations), calibration, Spearman (forecast vs observed rate per operation), and 95% predictive coverage.
  - **Primary test:** A vs B mean deviance, paired bootstrap over airports (B = 10,000, seed 42), two-sided.
- **Deviations:**
  - **Convergence check bug:** the script compared rounded R-hat values ("1.01") and wrongly reported the criteria as failed. Unrounded, the max R-hat is 1.0091 (A) and 1.0092 (B), so both fits meet the criteria. Minimum bulk ESS is 4,210 (A) and 815 (B), with 0 divergences.
  - **Earlier attempts:** the earlier failures stand, because their ESS (183–278) also failed.
  - **Output file:** saving the forecast CSV failed (a pandas merge error); the fitted models were saved.
- **Estimates (A ≈ B):**
  - **Local share:** RR 0.408 [0.375, 0.443] per SD.
  - **Flyways vs the average airport:** Pacific 0.695 [0.546, 0.871]; Mississippi 1.264 [1.012, 1.561]; Central 1.120 [0.874, 1.418].
  - **Air-carrier share change:** RR 1.050 [1.037, 1.063] per SD in A; 1.037 [1.024, 1.051] in B.
  - **Variance terms:** $\sigma_u$ = 0.904; $\psi$ = 0.075 (A) / 0.073 (B).
  - **Year effects in B (vs 2016):** 2017 1.035, 2018 1.075, 2019 1.106, 2020 1.088, 2021 1.178.
- **Result (492 airports, 63,077 test strikes):**

| Metric | M0 | A (no time term) | B (year effects, level = 2021) |
|---|---|---|---|
| Mean deviance per airport | 130.904 | 15.565 | 14.560 |
| R2_dev vs M0 | 0 | 0.881 [0.836, 0.915] | 0.889 [0.846, 0.921] |
| Calibration (obs / forecast) | 1.140 | 1.087 | 1.028 |
| Spearman, rate per operation | n/a | 0.930 | 0.929 |
| 95% PI coverage | n/a | 0.809 [0.772, 0.841] | 0.821 [0.785, 0.852] |

  - **Primary test:** the mean deviance difference (A − B) is 1.005 [0.330, 1.737], p = 0.002, in favour of B.
  - **Context:** Step 1b's M3 was *given* the test years' national rate and had a mean deviance of 15.267. B (14.560) and A (15.565) do about as well or better without it.
- **Answer:**
  - Keeping year effects and carrying the 2021 level forward forecasts significantly better than no time term (a 6.5% lower deviance), mainly because A under-forecasts the national level (calibration 1.087 vs 1.028).
  - Both models rank airports well (Spearman 0.93) and explain about 88–89% of the baseline error.
  - 95% intervals cover 81–82% out of time, against 96% in the training LOO. They are too narrow for real forecasts.
- **Decision:** the user approved Step 3c, a random-walk national level.

## 2026-11-22 Step 3c: Random-walk national level (Model C)
- **Question:** Does modelling the future national level as a random walk, instead of fixing it at 2021, give better-calibrated 2022–25 predictive intervals without hurting point forecasts?
- **Plan:**
  - **Model C:** same as B, but $	au_t = 	au_{t-1} + arepsilon_t$ with $arepsilon_t \sim N(0, \sigma_	au)$, $\sigma_	au \sim$ HalfNormal(0.2), $	au_{2016} = 0$, and no drift. Forecasts simulate the walk forward from 2021.
  - **Primary test:** mean 95% interval score per airport (4-year totals), C − B, paired bootstrap over airports (B = 10,000, seed 42), two-sided.
  - **Descriptive:** coverage, coverage by size quartile, width, deviance, calibration.
  - **Checks:** $\sigma_	au$ prior HalfNormal(0.5); where the misses are.
- **Deviations:**
  - **Monte Carlo noise in B:** B's intervals were re-simulated from the saved posterior, so B's coverage (0.819) differs slightly from Step 3b's (0.821).
  - **Known limitation (pre-stated):** the test period has one national path, so coverage CIs that treat airports as independent understate uncertainty.
- **Fit:** C met the criteria (max R-hat 1.0063, min ESS 878, 0 divergences). $\sigma_	au$ = 0.055 [0.021, 0.129]. The national level vs 2016 is 1.027, 1.063, 1.090, 1.090, 1.155 for 2017–2021.
- **Result:**

| Metric | B (level fixed at 2021) | C (random walk) | C, prior HalfNormal(0.5) |
|---|---|---|---|
| Mean interval score | 314.4 | 300.5 | 300.3 |
| 95% coverage | 0.819 [0.783, 0.851] | 0.837 [0.802, 0.867] | 0.839 [0.804, 0.869] |
| Mean interval width | 101.4 | 110.2 | 111.6 |
| Mean deviance | 14.560 | 14.615 | 14.619 |
| Calibration (obs/forecast) | 1.028 | 1.031 | 1.029 |

  - **Primary test:** the mean interval score difference (C − B) is −13.90 [−26.49, −3.71], −4.42%, p = 0.003, in favour of C.
- **Check 1 (prior):** $\sigma_	au$ = 0.058 [0.022, 0.143], with near-identical intervals, so the result is insensitive to the prior.
- **Check 2 (where the misses are, for C):** coverage by forecast-size quartile is Q1 0.878, Q2 0.797, Q3 0.821, Q4 0.854. The share of misses that are under-forecasts is 0.867, 0.720, 0.727, 0.389. Small and medium airports mostly had *more* strikes than forecast; the largest airports mostly had *fewer*.
- **Answer:**
  - The random-walk national level gives modestly but significantly better intervals and leaves the point forecasts unchanged.
  - Coverage stays at 0.84, well below 0.95.
  - The remaining misses go in opposite directions by airport size. That points to airport-specific (or size-specific) drift, not national-level uncertainty.
- **Decision:** the user asked for a free sequential model search that stops when nothing improves significantly, using a CV-like method.

## 2026-11-22 Step 4: Sequential model search with rolling-origin CV
- **Design:** set before any results.
  - **Folds:** fit 2016..t and forecast t+1..t+2, for t = 2019, 2020 and 2021. All folds are within 2016–2023; 2024–25 is held back for a single final confirmation.
  - **Per-airport scores:** the 95% interval score and Poisson deviance of 2-year totals, summed over folds.
  - **Comparison with the current model:** paired bootstrap over airports (B = 10,000, seed 42), two-sided.
  - **Acceptance:** a change is accepted if the interval score improves at p < 0.05, the deviance is not significantly worse, and all folds converge.
  - **Stopping:** the search stops when a round has no accepted change.
- **Deviations:**
  - **Single-fold run stopped:** a first single-fold version (fit 2016–21, forecast 2022–23) was stopped after 2 of 4 candidates when the user asked about CV. Its partial results (C: coverage 0.907, IS 91.2; airport random walk: coverage 0.953, IS 93.6, not converged) were not used.
  - **Multiplicity:** the round's rule did not specify a correction across the 3 candidates. Holm was applied after seeing the results, in the conservative direction, in line with the user's standing preference for multiple-testing correction. Both versions are reported.
- **Round 1:**

| Model | Interval score | Coverage (by fold) | Width | Deviance | Converged |
|---|---|---|---|---|---|
| C | 86.397 | 0.895 (0.909, 0.870, 0.907) | 54.4 | 5.640 | yes |
| C + size-specific national RW | 85.684 | 0.892 | 53.1 | 5.630 | yes |
| C + psi by size | 83.323 | 0.902 | 51.3 | 5.630 | yes |
| C + airport RW | 88.514 | 0.945 | 73.2 | 5.663 | no (R-hat up to 1.032, ESS 123) |

  - **Interval score vs C:**
    - Size-specific national RW: −2.14 [−4.25, −0.08], p = 0.042 (−0.8%).
    - psi by size: −9.22 [−18.62, 1.96], p = 0.099 (−3.6%); psi slope ≈ −0.32, so smaller dispersion at large airports.
    - Airport RW: +6.35 [−14.91, 26.89], p = 0.562.
  - **Deviance vs C:** no difference was significant.
  - **With Holm across the 3 candidates:** the smallest adjusted p is 0.125, so no change is accepted.
- **Answer:** none of the three refinements improves on C significantly. The size-specific national walk would pass uncorrected, but its gain (0.8%) is negligible. The search stops, and **C is the final model**.
- **Final confirmation (run once):**
  - **Run:** model C refitted on 2016–2023 (max R-hat 1.0061, min ESS 2,160, 0 divergences), forecasting 2024–2025 for 492 airports.
  - **Bug fixed first:** the first run hung for hours because the script had no `if __name__ == "__main__"` guard, which Windows multiprocessing needs. It was stopped and rerun; the rerun is the only one with results.
  - **Totals:** 34,622 strikes observed against 32,368 forecast, so calibration is 1.070. M0 (2023 national rate × operations) gives 1.125.
  - **Point accuracy:** mean deviance per airport is 10.120 for C and 73.337 for M0, so $R^2_{dev}$ = 0.862 [0.809, 0.903]. Spearman for the rate per operation is 0.911.
  - **Intervals:** 95% coverage is 0.846 [0.811, 0.875], mean width 69.9 and mean interval score 183.8. By size quartile, coverage is Q1 0.854, Q2 0.837, Q3 0.789 and Q4 0.902. 75% of misses are under-forecasts.
- **Answer:**
  - On untouched years, C keeps strong point accuracy and ranking ($R^2_{dev}$ 0.862, Spearman 0.911).
  - It under-forecasts the national level by 7%: strikes kept rising and the random walk has no drift.
  - Its 95% intervals cover about 85%. In practice they behave like roughly 85% intervals, mostly missing on the low side.
- **Decision:** the user chose to keep model C (no drift check, no damaging-strike comparison) and consolidate it into the project.

## 2026-11-23 Consolidation of model C into the project
- **Code:** `src/airport_data.py` (airport-year table, with every filter logged) and `src/rate_model.py` (inputs, fit, convergence, forecast, metrics, ranking quantities). Tests are in `tests/test_airport_data.py`; 23 tests pass.
- **Reproduction:** the project code rebuilds the scratchpad airport-year table exactly (492 airports, 4,920 airport-years, 133,627 strikes, identical counts in every row).
- **Bug fixed:** ATADS operations were stored as int32 (numpy's Windows default). Multiplying operations by the national strike total overflowed, which gave negative baselines and an R² of NaN. The loader now stores int64, and the notebook computes the national rate before multiplying. Earlier analyses computed the rate first and were not affected.
- **Validation reported (user's choice: one method):** the held-out test, fit on 2016–2023 and forecast 2024–2025. It reproduces the Step 4 confirmation: R² (deviance) 0.862, Spearman 0.911, calibration 1.070, 95% coverage 0.841, interval score 183.7.
- **Production fit (2016–2025):** max R-hat 1.0070, minimum ESS 1,370, 0 divergences.
  - $\sigma_u$ = 0.887 [0.828, 0.949]; $\psi$ = 0.105 [0.097, 0.115]; $\sigma_	au$ = 0.054 [0.029, 0.097].
  - Rate ratios: local share 0.407 [0.375, 0.442]; Pacific 0.706 [0.567, 0.873]; Central 1.065 [0.829, 1.341]; Mississippi 1.274 [1.042, 1.545]; air-carrier change 1.058 [1.045, 1.072].
- **Ranking:**
  - **Peer flags:** 178 airports above peers, 152 below, 162 in line. A flag means the airport's 95% credible interval of its rate relative to peers excludes 1; partial pooling is used instead of a multiple-testing correction.
  - **Top absolute rates:** RSW, MCI, SMF, MEM and CVG.
  - **2026 forecast:** 18,047 strikes at the 492 airports, using 2025 operations.
- **Known limitation found:** the single dispersion parameter $\psi$ overstates year-to-year noise at the largest airports. At Denver the model implies an SD of about 287 against an observed SD of about 120, so their intervals are too wide; at small and medium airports intervals are too narrow. This is the issue the "psi by size" candidate addressed (−3.6% interval score, not significant). The user chose to keep model C.

## 2026-11-23 All models on one setup, without the true test-year national rate
- **Setup:** fit 2016–2023, forecast 2024–2025 (2-year totals per airport), 492 airports, 34,622 observed strikes.
- **National level:** the 2023 national rate for M0–M3, A and B. C continues its random walk from 2023.
- **Intervals:** M0 and M1 use Poisson intervals; M2 and M3 gamma-Poisson predictive intervals; A, B and C posterior predictive intervals.
- **Convergence:** A (max R-hat 1.008, ESS 4,465), B (1.007, 532) and C (1.009, 2,324) all met the criteria, with 0 divergences.
- **Caveat:** 2024–25 was also used to report C's quality, so if a model is now chosen from this table, the test is no longer clean for that model.

| Model | Mean deviance | R2_dev | Spearman | Calibration | Coverage 95% | Width | Interval score |
|---|---|---|---|---|---|---|---|
| M0 | 73.337 | 0 | — (constant rate) | 1.125 | 0.197 | 28.2 | 1778.8 |
| M1 | inf | −inf | 0.905 | 1.140 | 0.604 | 23.1 | 400.3 |
| M2 | 10.982 | 0.850 | 0.905 | 1.139 | 0.681 | 26.5 | 368.1 |
| M3 | 10.957 | 0.851 | 0.906 | 1.140 | 0.677 | 26.5 | 368.3 |
| A | 10.728 | 0.854 | 0.912 | 1.113 | 0.831 | 66.5 | 202.6 |
| B | 10.056 | 0.863 | 0.911 | 1.062 | 0.843 | 68.8 | 184.5 |
| C | 10.125 | 0.862 | 0.911 | 1.070 | 0.841 | 69.9 | 183.7 |

- **Answer:**
  - **Point accuracy and ranking:** all models with shrinkage (M2, M3, A, B, C) are close (R² 0.850–0.863, Spearman 0.905–0.912).
  - **Calibration and intervals:** the mixed models are much better. M2 and M3 under-forecast by 14% and their intervals cover only about 68%, because they assume Poisson noise and have no yearly air-carrier term.
  - **B vs C:** tied on this test.
  - **Coverage:** no model reaches 95%.
  - These are single-test point estimates; no significance tests were run.
- **Decision:** the user chose to stay with the mixed models. The benchmark comparison followed in Step 5.


## 2026-11-23 Step 5: Naive benchmark and LightGBM against model C (1-year-ahead CV)
- **Question:** On rolling-origin CV, does model C forecast next-year airport strikes better than (a) the naive benchmark (N) and (b) a non-parametric global LightGBM model (G)?
- **Plan (as approved):**
  - **Folds:** fit 2016..T and forecast year T+1, for T = 2019–2022; 492 airports; 2024–25 untouched.
  - **N:** last training-year rate × next-year operations.
  - **G:** direct LightGBM, Poisson loss with log(operations) offset, LightGBM defaults (100 rounds), seed 42, no tuning. Features: rate at t, rate at t−1, mean rate up to t, local share, flyway, air-carrier change, log operations at t.
  - **N and G intervals:** split conformal on $r = (y - \hat{y}) / \sqrt{\hat{y} + 1}$, asymmetric 2.5% and 97.5% quantiles with the (n+1) correction. Residuals come from earlier origins (N) and from 5-fold out-of-fold predictions by airport (G).
  - **Test:** per-airport 95% interval score summed over folds; paired bootstrap vs C (B = 10,000, seed 42, two-sided); Holm across the 2 comparisons.
  - **Checks:** coverage by size quartile; G feature importance; conformal coverage per fold; 2-year-ahead horizon (T = 2019–2021).
- **Deviations:**
  - **G training rows:** 1,476, 1,968, 2,460 and 2,952, not the 492–1,968 stated in the plan. The plan miscounted the origins $t \le T-1$.
  - **G starting value:** with an offset supplied, LightGBM skips `boost_from_average` and starts from 0, so the first test run over-forecast about 30×. G now starts from the training log-rate, which is LightGBM's standard behaviour without an offset. This was fixed in a smoke test before the evaluation was run.
  - **Dependency:** LightGBM's native API was used instead of the scikit-learn wrapper, to avoid adding scikit-learn. lightgbm 4.7.0 is installed in the venv only.
- **Convergence (C):** all 4 folds pass (max R-hat 1.0049–1.0085, min ESS 866–1,261, 0 divergences).
- **Result (1 year ahead, per airport-year means):**

| Model | Interval score | Deviance | Coverage 95% | Width |
|---|---|---|---|---|
| C | 47.371 | 3.612 | 0.937 | 34.6 |
| N | 54.662 | inf (113 airport-folds forecast 0 but had strikes); 4.689 on the rest | 0.940 | 30.9 |
| G | 52.380 | 3.494 | 0.952 | 28.8 |

  - **N vs C:** interval score +7.29 per airport-year [+0.86, +14.60], +15.4% [+1.8, +30.8], p = 0.024, Holm p = 0.048. Deviance, on the 393 airports where it is finite: +0.668 per airport-year [+0.328, +1.006].
  - **G vs C:** interval score +5.01 [−3.25, +16.47], +10.6% [−6.9, +34.8], p = 0.347, Holm p = 0.347. Deviance −0.119 [−0.316, +0.082], p = 0.249.
  - **Calibration by fold (C / N / G):** 0.970 / 0.961 / 0.955; 1.044 / 1.076 / 1.042; 0.960 / 1.007 / 0.993; 1.018 / 1.060 / 1.039.
  - **Spearman by fold (C / N / G):** 0.881 / 0.863 / 0.879; 0.893 / 0.866 / 0.902; 0.889 / 0.867 / 0.892; 0.892 / 0.857 / 0.892.
- **Answer:**
  - C forecasts next-year strikes better than the naive benchmark, though only just significant after Holm.
  - LightGBM is not significantly different from C on either intervals or point forecasts.
- **Checks:**
  1. **Coverage by size quartile (Q1–Q4):**
     - C: 0.941, 0.921, 0.939, 0.947 (even across sizes).
     - N: 0.957, 0.945, 0.941, 0.915.
     - G: 0.978, 0.961, 0.957, 0.911.
     - The $\sqrt{\hat{y} + 1}$ scaling gives conformal intervals that are too wide at small airports and too narrow at large ones. This is the reason G has the narrowest average width but a worse interval score: misses at large airports are costly.
  2. **G feature importance (gain share, h = 1):** mean rate up to t 0.716, rate at t 0.233, and every other feature ≤ 0.017. G is almost entirely an airport-history model.
  3. **Conformal coverage per fold:** N 0.953, 0.941, 0.951, 0.913; G 0.961, 0.947, 0.955, 0.943. It holds, except N in the last fold.
  4. **2 years ahead (T = 2019–2021):**
     - Interval score C 54.360, N 72.394, G 55.068.
     - N vs C: +33.2% [+14.2, +54.4], p = 0.0002.
     - G vs C: +1.3% [−12.4, +17.4], p = 0.914.
     - Coverage C 0.922, N 0.932, G 0.966.
     - N degrades fastest with horizon. C and G stay tied.
- **What this does not show:**
  - The interval comparison mixes the point model with the interval method (posterior for C, conformal for N and G).
  - All models are given the actual target-year operations.
  - C's 1-year coverage here (0.937) is much better than its 0.84 on the 2-year 2024–25 totals. That years-ahead gap is not explained by this step.
- **Decision:** the user chose model C. The model search ends here.

## 2026-11-23 Model C finalized in the project (notebook 04 rebuilt)
- **Code:** `src/benchmarks.py` (naive and LightGBM forecasters with split-conformal intervals) and `src/rate_model.py` (`paired_bootstrap`, `holm_adjust`). `lightgbm>=4.0` is added to `requirements.txt`. 3 new tests; 25 pass.
- **Validation reported in notebook 04 (one method):** the Step 5 setup, a 1-year-ahead rolling-origin CV (origins 2019–2022), with the naive and LightGBM benchmarks. It replaces the 2024–25 holdout, because the client's use is a 1-year-ahead forecast.
- **Notebook results:**
  - **Convergence:** all 5 fits pass (4 folds and the final fit).
  - **C:** interval score 47.450, deviance 3.614, R² (deviance) 0.871, calibration 0.998, coverage 0.936 (by size quartile 0.941, 0.919, 0.933, 0.951), Spearman 0.889.
  - **Naive:** interval score 54.662, coverage 0.940.
  - **LightGBM:** interval score 52.380, R² 0.876, coverage 0.952, Spearman 0.891.
  - **Tests (per airport-year, vs C):**
    - Naive: +7.212 [+0.846, +14.466], +15.2%, p = 0.026, Holm p = 0.052.
    - LightGBM: +4.930 [−3.311, +16.426], +10.4%, p = 0.358, Holm p = 0.358.
- **Difference from the Step 5 run:** Holm p for naive vs C is 0.052 here and was 0.048 in Step 5. Everything else is identical: the data, the C posterior (same seed), and the N and G forecasts. Only the Monte Carlo draws used for C's predictive intervals differ, because the project's `simulate_forecast` uses its random generator in a different order. So the evidence that C's intervals beat the naive benchmark is **borderline** and should be reported as such. The point-forecast evidence is clearer: in Step 5, the deviance difference was +0.668 per airport-year [+0.328, +1.006].
- **Correction to earlier entries:** the 2026-11-23 consolidation entry and the earlier notebook text said intervals were "too wide at the largest airports, too narrow at small and medium airports". That was not supported for coverage: on the 2024–25 2-year totals, coverage was below 95% in every size quartile (0.854, 0.837, 0.789, 0.902). On the 1-year CV, coverage is even across sizes (0.919–0.951). What holds is narrower: at the very largest airports the intervals are wide. For example, Denver's 2023 interval was 375–1,269 around 732, because one $\psi$ is shared by all airports.
- **Production fit (2016–2025):** unchanged from the consolidation entry. The ranking and the 2026 forecast (18,047) are also unchanged.

## 2026-11-23 Naming
- In the project code, notebook 04 and the README, model C is now called the **strike-rate mixed model** ("Mixed model" in tables). The log entries above keep the name "model C" as it was used at the time.
