# Sleep Quality Propensity Score Matching

An example propensity score matching (PSM) exercise that uses outcomes from the NHANES_Sleep_Quality exercise to guide patient interventions.

**NOTE: this example is meant to showcase the author's technical and analytical reasoning abilities only. Results do not represent peer-reviewed research findings and should not be interpreted as evidence for behavioral changes to improve sleep quality or used as medical advice. All data is synthetic, generated for this exercise; no real patients are included. Analysis is a work in progress and results are subject to change.**

**Main research question:** Among sleep-clinic patients, do lifestyle programs (diet quality, physical activity, alcohol reduction, weight loss) reduce daytime sleepiness at follow-up?

## Key findings

All four programs reduced excessive daytime sleepiness (Epworth Sleepiness Scale, ESS > 10) after matching on baseline characteristics. The weight-loss program had the largest effect, about twice that of the others.

| Program | Treated (n) | Excessive sleepiness, risk difference (95% CI) | ESS change, points (95% CI) |
|---|---:|---|---|
| Diet | 584 | **−8.0 pp** (−12.1, −4.0) | **−1.00** (−1.29, −0.71) |
| Physical activity | 718 | **−12.7 pp** (−16.4, −8.9) | **−1.47** (−1.74, −1.20) |
| Alcohol reduction | 703 | **−12.1 pp** (−15.9, −8.4) | **−1.28** (−1.54, −1.02) |
| Weight loss | 411 | **−20.9 pp** (−25.9, −16.0) | **−2.29** (−2.62, −1.95) |

*Estimates are the average effect among program participants (ATT) from the matched sample with doubly robust covariate adjustment. pp = percentage points. Prevalence of excessive sleepiness at follow-up: 36.4% (n = 5,000). Full results: [`effects.csv`](03-data-outputs/effects.csv).*

![Forest plot of program effects](04-figures/effects_forest.png)

- **Matching changed the diet estimate the most.** The crude difference (−12.9 pp) shrank to −8.0 pp after adjustment. Before matching, diet-program participants had higher income-poverty ratios (SMD 0.46) and were more likely to be in the weight-loss program (SMD 0.38), which overstated the unadjusted benefit.
- **The other programs were fairly stable.** Crude, matched, doubly robust and ATT-weighted estimates agree within about 2 pp for activity, alcohol and weight loss.
- **Effects differed across patient subgroups** (Holm-adjusted, 5% level):
  - **Weight loss:** larger benefit with BMI ≥ 30 (−18.2 pp more than BMI < 30; −1.7 additional ESS points), and per 1 SD higher BMI and baseline ESS.
  - **Diet:** larger benefit with income-poverty ratio < 1.3 (−17.7 pp; −1.3 ESS points).
  - **Activity:** larger benefit per 1 SD higher baseline ESS on the binary outcome only (−5.7 pp).
  - **Alcohol:** no effect modification detected.

  Full table: [`effect_modification.csv`](03-data-outputs/effect_modification.csv).

## Methods

| Step | Approach |
|---|---|
| Data | 5,000 simulated sleep-clinic patients with ~6-month follow-up ([`sleep_clinic_psm.csv`](02-source-data/sleep_clinic_psm.csv)) |
| Treatments | Each program analyzed as its own binary treatment (program vs. no program). Patients can be in several programs, so the other three program flags are included as co-treatment confounders. |
| Confounders | Age, sex, BMI, income-poverty ratio, baseline diet quality (HEI), log activity minutes/week, log drinks/week, non-drinker flag, baseline ESS. Post-treatment variables (`*_followup`, `weight_change_kg`) are excluded because they are mediators. |
| Propensity models | Four candidates compared on post-match balance: (A) logistic, main effects; (B) logistic + likelihood-ratio-screened interactions; (C) L1-penalized logistic over all main, squared and interaction terms; (D) gradient-boosted trees |
| Matching | Greedy 1:1 nearest neighbor on logit(PS), no replacement, caliper 0.2 SD |
| Outcomes | Primary: excessive sleepiness at follow-up (ESS > 10), risk difference and odds ratio. Secondary: change in ESS (mean difference). |
| Estimators | Crude; matched; matched + doubly robust adjustment (primary); ATT weighting + doubly robust adjustment (sensitivity). Cluster-robust SEs on matched sets. |

### Propensity model selection

Model A (logistic, main effects) gave the best post-match balance for diet, alcohol and weight loss; model C (lasso) was best for activity. The likelihood-ratio screen selected no interaction terms for any program, so model B was identical to A. Gradient boosting had the highest AUC but the worst balance and retained the fewest treated patients. A higher AUC does not mean a better propensity score for matching.

| Program | Selected model | AUC | Treated retained | Max \|SMD\| (all 84 terms) |
|---|---|---:|---:|---:|
| Diet | A: logistic, main effects | 0.676 | 99.5% | 0.116 |
| Activity | C: lasso, all terms | 0.675 | 99.9% | 0.100 |
| Alcohol | A: logistic, main effects | 0.621 | 100% | 0.077 |
| Weight loss | A: logistic, main effects | 0.714 | 99.3% | 0.139 |

Full comparison: [`model_comparison.csv`](03-data-outputs/model_comparison.csv). Interaction screening: [diet](03-data-outputs/interaction_screen_diet_program.csv) · [activity](03-data-outputs/interaction_screen_activity_program.csv) · [alcohol](03-data-outputs/interaction_screen_alcohol_program.csv) · [weight loss](03-data-outputs/interaction_screen_weight_loss_program.csv).

### Balance and overlap

After matching, all main-effect covariates had |SMD| ≤ 0.113 (the conventional threshold is 0.10). A few interaction terms remained slightly above the 0.10 threshold:
- **Diet:** 3 terms, max 0.116
- **Activity:** 1 term, max 0.100
- **Alcohol:** none
- **Weight loss:** 5 terms, max 0.139 (largest: diet × alcohol program)

The doubly robust adjustment accounts for this residual imbalance.

Weight loss had the strongest confounding before matching. BMI had an SMD of about 0.56, and co-enrollment in the diet and activity programs was also imbalanced. Matching balanced BMI and the program flags.

| Weight-loss program: covariate balance | Weight-loss program: propensity score overlap |
|---|---|
| ![Love plot, weight-loss program](04-figures/love_plot_weight_loss_program.png) | ![PS overlap, weight-loss program](04-figures/ps_overlap_weight_loss_program.png) |

| Program | Balance (love plot) | PS overlap | Balance table | Matched sample |
|---|---|---|---|---|
| Diet | [figure](04-figures/love_plot_diet_program.png) | [figure](04-figures/ps_overlap_diet_program.png) | [csv](03-data-outputs/balance_diet_program.csv) | [csv](03-data-outputs/matched_diet_program.csv) |
| Activity | [figure](04-figures/love_plot_activity_program.png) | [figure](04-figures/ps_overlap_activity_program.png) | [csv](03-data-outputs/balance_activity_program.csv) | [csv](03-data-outputs/matched_activity_program.csv) |
| Alcohol | [figure](04-figures/love_plot_alcohol_program.png) | [figure](04-figures/ps_overlap_alcohol_program.png) | [csv](03-data-outputs/balance_alcohol_program.csv) | [csv](03-data-outputs/matched_alcohol_program.csv) |
| Weight loss | [figure](04-figures/love_plot_weight_loss_program.png) | [figure](04-figures/ps_overlap_weight_loss_program.png) | [csv](03-data-outputs/balance_weight_loss_program.csv) | [csv](03-data-outputs/matched_weight_loss_program.csv) |

## Validation against the simulated truth

The data was generated with known effects (generator defaults, seed 42), so the estimates can be checked against the truth:

| Program | True RD | Estimated RD | True ESS effect | Estimated ESS effect | Built-in effect modifier | Detected? |
|---|---:|---:|---:|---:|---|---|
| Diet | −9.4 pp | −8.0 pp | −1.04 | −1.00 | PIR < 1.3 (×1.5) | Yes |
| Activity | −11.7 pp | −12.7 pp | −1.39 | −1.47 | Age ≥ 65 (×0.5) | No |
| Alcohol | −11.2 pp | −12.1 pp | −1.30 | −1.28 | Male sex (×1.5) | No |
| Weight loss | −24.3 pp | −20.9 pp | −2.63 | −2.29 | BMI ≥ 30 (×1.6) | Yes |

- Diet, activity and alcohol estimates fall within their confidence intervals of the true values. PSM removed most of the confounding bias in the diet estimate.
- Weight loss is **underestimated by about 0.3 ESS points**. The true value (−2.63) falls just outside the 95% CI. This is likely because true benefit is concentrated in high-BMI patients, who are hardest to match well.
- Effect modification by age (activity) and sex (alcohol) was missed. Their built-in effects are smaller (about ±0.5–0.7 ESS points), and the matched samples lack the power to detect them after Holm correction. The baseline ESS modifiers that were detected for activity and weight loss are likely a ceiling/threshold artifact of the ESS > 10 cutoff, not true heterogeneity.

## Repository structure

```
01-analysis/
  generate_sleep_clinic_data.py   # synthetic data generator (known true effects)
  psm_sleep_programs.py           # PSM analysis pipeline
02-source-data/
  sleep_clinic_psm.csv            # analysis dataset (n = 5,000)
  sleep_clinic_psm_truth.csv      # ground truth per patient: untreated counterfactual ESS,
                                  #   individual treatment effects, hidden confounder
  sleep_clinic_psm_truth.json     # ground truth summary: true ATTs, naive differences,
                                  #   built-in effects and effect modifiers
03-data-outputs/
  summary.txt                     # full text summary of results
  effects.csv                     # all effect estimates (RD, OR, MD) by method
  effect_modification.csv         # treatment × covariate interaction tests
  model_comparison.csv            # propensity model comparison
  balance_<program>.csv           # SMDs and variance ratios before/after matching
  interaction_screen_<program>.csv
  matched_<program>.csv           # matched samples
04-figures/
  effects_forest.png
  love_plot_<program>.png
  ps_overlap_<program>.png
```

Full text output: [`summary.txt`](03-data-outputs/summary.txt).

## Reproducing the analysis

Requires Python 3.9+ with `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn` and `matplotlib`.

```bash
pip install numpy pandas scipy statsmodels scikit-learn matplotlib

# 1. Generate data (default seed 42 reproduces 02-source-data/sleep_clinic_psm.csv)
python 01-analysis/generate_sleep_clinic_data.py --out 02-source-data/sleep_clinic_psm

# 2. Run the PSM analysis (CSV and PNG outputs are written to --out)
python 01-analysis/psm_sleep_programs.py --data 02-source-data/sleep_clinic_psm.csv --out 03-data-outputs
```

The generator also writes `sleep_clinic_psm_truth.csv` and `sleep_clinic_psm_truth.json`, which contain the counterfactual outcomes and true effects used in the validation section. Options: `--unmeasured 0.5` adds a hidden confounder for sensitivity-analysis practice, and `--missing 0.05` adds random missingness.

Analysis settings (caliper, matching ratio, exact matching, whether to include baseline ESS) are set at the top of `psm_sleep_programs.py`.

## Limitations

- Data is simulated. Effect sizes reflect the generator's assumptions, not clinical evidence.
- The analysis assumes no unmeasured confounding. Real-world program enrollment is likely influenced by motivation and other factors not captured here.
- Each program is analyzed separately with co-enrollment as a confounder. Estimates are the effect of adding one program given a participant's other enrollments, not the effect of combinations of programs.
