# Analysis log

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
