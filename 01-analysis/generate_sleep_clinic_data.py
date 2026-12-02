#!/usr/bin/env python3
"""
Synthetic outpatient sleep-clinic data for propensity score matching (PSM).

Research question
-----------------
Do lifestyle interventions (diet quality, physical activity, alcohol reduction,
weight loss program) reduce daytime sleepiness, measured by the Epworth
Sleepiness Scale (ESS, 0-24)?

Design built into the data
---------------------------
* Confounding: the chance of joining each intervention depends on age, sex, BMI,
  and income-poverty ratio (PIR). Those same variables also affect ESS, so a
  naive treated-vs-untreated comparison is biased.
* Treatment cohort: patients in one or more interventions (`any_intervention`).
* Known true effects: each intervention lowers follow-up ESS by a set amount.
* Effect modification:
    - Weight loss program: larger effect when BMI >= 30
    - Physical activity:   smaller effect at age >= 65
    - Alcohol reduction:   larger effect in males
    - Diet quality:        larger effect when PIR < 1.3
* Optional unmeasured confounding (`--unmeasured`) through a hidden "motivation"
  variable that is NOT written to the dataset, for sensitivity-analysis practice.

Outputs
-------
1. <out>.csv              Analysis dataset (what you would get from the EHR)
2. <out>_truth.csv        Counterfactual outcomes and individual effects
3. <out>_truth.json       True ATT values and the parameters used

Variables in the analysis dataset
---------------------------------
Pre-treatment (valid for the propensity model):
    age, sex, bmi, bmi_category, pir, pir_category,
    ess_baseline, hei_baseline, mvpa_baseline, drinks_wk_baseline
Treatment indicators:
    diet_program, activity_program, alcohol_program, weight_loss_program,
    any_intervention, n_interventions
Post-treatment (do NOT put these in the propensity model):
    hei_followup, mvpa_followup, drinks_wk_followup, weight_change_kg,
    bmi_followup
Outcome:
    ess_followup, ess_change, excessive_sleepiness_followup (ESS > 10)

Usage
-----
    python generate_sleep_clinic_data.py                     # 5,000 patients
    python generate_sleep_clinic_data.py -n 2000 --seed 7
    python generate_sleep_clinic_data.py --unmeasured 0.5    # hidden confounder
    python generate_sleep_clinic_data.py --missing 0.05      # 5% MCAR missing
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# True effects on follow-up ESS (negative = less sleepy). Edit these freely.
# ---------------------------------------------------------------------------
TRUE_EFFECTS = {
    "diet_program": -1.0,
    "activity_program": -1.5,
    "alcohol_program": -1.0,
    "weight_loss_program": -2.0,
}

EFFECT_MODIFIERS = {
    # multiplier applied to the base effect for the subgroup
    "weight_loss_program": ("bmi >= 30", 1.6),
    "activity_program": ("age >= 65", 0.5),
    "alcohol_program": ("sex == 'M'", 1.5),
    "diet_program": ("pir < 1.3", 1.5),
}


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int, seed: int, unmeasured: float, missing: float):
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Baseline covariates (confounders / effect modifiers)
    # ------------------------------------------------------------------
    # Sleep clinics skew male (OSA referrals): ~58% male
    male = rng.binomial(1, 0.58, n)
    sex = np.where(male == 1, "M", "F")

    # Age 18-85, centered in the 40s-50s
    age = np.clip(rng.normal(52, 14, n), 18, 85).round().astype(int)

    # Income-poverty ratio: NHANES-style, 0-5 (top-coded at 5)
    pir = np.clip(rng.gamma(shape=2.2, scale=1.1, size=n), 0.0, 5.0).round(2)

    # BMI: higher in middle age, slightly higher in men, inversely related to PIR
    bmi = (
        27.5
        + 0.08 * (age - 50)
        - 0.0025 * (age - 50) ** 2
        + 1.2 * male
        - 0.9 * (pir - 2.4)
        + rng.normal(0, 5.5, n)
    )
    bmi = np.clip(bmi, 17, 60).round(1)

    # Hidden motivation (unmeasured confounder). Only matters if --unmeasured > 0
    motivation = rng.normal(0, 1, n)

    # Baseline lifestyle measures (pre-treatment)
    # HEI-2020 diet quality score, 0-100
    hei_baseline = np.clip(
        52 + 3.0 * (pir - 2.4) - 4.0 * male + 0.10 * (age - 50)
        - 0.25 * (bmi - 29) + rng.normal(0, 10, n), 15, 95
    ).round(1)
    # Moderate-to-vigorous physical activity, minutes/week
    mvpa_baseline = np.clip(
        rng.lognormal(
            mean=np.log(90) + 0.12 * (pir - 2.4) - 0.015 * (bmi - 29)
            - 0.008 * (age - 50) + 0.15 * male,
            sigma=0.8,
        ), 0, 900
    ).round()
    # Alcoholic drinks/week (zero-inflated)
    drinker = rng.binomial(1, expit(0.3 + 0.5 * male + 0.15 * (pir - 2.4)
                                    - 0.01 * (age - 50)))
    drinks_wk_baseline = (
        drinker * np.clip(rng.lognormal(np.log(4) + 0.5 * male, 0.8), 0, 60)
    ).round(1)

    # Baseline ESS (0-24). Higher with BMI, male sex, lower PIR
    ess_base_cont = (
        10.5 + 0.18 * (bmi - 29) + 0.9 * male - 0.35 * (pir - 2.4)
        - 0.02 * (age - 50) + rng.normal(0, 3.8, n)
    )
    ess_baseline = np.clip(np.round(ess_base_cont), 0, 24).astype(int)

    # ------------------------------------------------------------------
    # 2. Treatment assignment (confounded by age, sex, BMI, PIR)
    # ------------------------------------------------------------------
    u = unmeasured * motivation

    # Weight loss program: driven strongly by BMI; more uptake with higher PIR
    p_wl = expit(-2.3 + 0.13 * (bmi - 29) + 0.25 * (pir - 2.4)
                 - 0.015 * (age - 50) - 0.3 * male + u)
    weight_loss_program = rng.binomial(1, p_wl)

    # Diet program: more likely with higher PIR, women, and if in WL program
    p_diet = expit(-1.9 + 0.30 * (pir - 2.4) - 0.40 * male
                   + 0.05 * (bmi - 29) + 0.9 * weight_loss_program + u)
    diet_program = rng.binomial(1, p_diet)

    # Activity program: younger, higher PIR, higher BMI, if in WL program
    p_act = expit(-1.8 - 0.025 * (age - 50) + 0.25 * (pir - 2.4)
                  + 0.04 * (bmi - 29) + 0.8 * weight_loss_program + u)
    activity_program = rng.binomial(1, p_act)

    # Alcohol program: mostly men; uses sex/age/PIR (the measured drivers)
    p_alc = expit(-2.4 + 0.9 * male + 0.10 * (pir - 2.4)
                  - 0.01 * (age - 50) + 0.5 * u)
    alcohol_program = rng.binomial(1, p_alc)

    treat = {
        "diet_program": diet_program,
        "activity_program": activity_program,
        "alcohol_program": alcohol_program,
        "weight_loss_program": weight_loss_program,
    }
    any_intervention = (sum(treat.values()) > 0).astype(int)
    n_interventions = sum(treat.values()).astype(int)

    # ------------------------------------------------------------------
    # 3. Individual treatment effects (with effect modification)
    # ------------------------------------------------------------------
    env = {"bmi": bmi, "age": age, "sex": sex, "pir": pir}
    unit_effect = {}
    for k, base in TRUE_EFFECTS.items():
        cond, mult = EFFECT_MODIFIERS[k]
        in_subgroup = eval(cond, {}, env)  # noqa: S307 (controlled strings)
        unit_effect[k] = np.where(in_subgroup, base * mult, base)

    # ------------------------------------------------------------------
    # 4. Potential outcomes for follow-up ESS
    # ------------------------------------------------------------------
    noise = rng.normal(0, 2.5, n)  # shared across potential outcomes
    y0_cont = (
        2.0 + 0.70 * ess_base_cont          # strong tracking from baseline
        + 0.08 * (bmi - 29)                 # residual BMI effect
        + 0.4 * male
        - 0.20 * (pir - 2.4)
        + 0.01 * (age - 50)
        - 0.6 * unmeasured * motivation     # hidden confounder lowers ESS
        + noise
    )
    tx_effect = sum(unit_effect[k] * treat[k] for k in treat)
    y_obs_cont = y0_cont + tx_effect

    def to_ess(x):
        return np.clip(np.round(x), 0, 24).astype(int)

    ess_y0 = to_ess(y0_cont)              # if no interventions
    ess_followup = to_ess(y_obs_cont)      # observed

    # Per-intervention counterfactual: remove only intervention k
    ess_without = {k: to_ess(y_obs_cont - unit_effect[k] * treat[k])
                   for k in treat}

    # ------------------------------------------------------------------
    # 5. Post-treatment lifestyle measures (mediators; not for PS model)
    # ------------------------------------------------------------------
    hei_followup = np.clip(hei_baseline + 8 * diet_program
                           + 3 * weight_loss_program + rng.normal(0, 5, n),
                           0, 100).round(1)
    mvpa_followup = np.clip(mvpa_baseline * (1 + 0.6 * activity_program
                                             + 0.2 * weight_loss_program)
                            + rng.normal(0, 25, n), 0, 1200).round()
    drinks_wk_followup = np.clip(drinks_wk_baseline
                                 * (1 - 0.5 * alcohol_program)
                                 + rng.normal(0, 0.8, n) * (drinks_wk_baseline > 0),
                                 0, 60).round(1)
    weight_change_kg = (-5.0 * weight_loss_program - 1.5 * diet_program
                        - 1.0 * activity_program + rng.normal(0, 3, n)).round(1)
    height_m = np.where(male == 1, rng.normal(1.76, 0.07, n),
                        rng.normal(1.62, 0.065, n))
    bmi_followup = (bmi + weight_change_kg / height_m ** 2).round(1)

    # ------------------------------------------------------------------
    # 6. Administrative fields
    # ------------------------------------------------------------------
    start = date(2023, 1, 1)
    enroll_offsets = rng.integers(0, 730, n)
    enroll = [start + timedelta(days=int(d)) for d in enroll_offsets]
    fu_days = rng.integers(150, 210, n)  # ~6-month follow-up
    followup = [e + timedelta(days=int(d)) for e, d in zip(enroll, fu_days)]

    df = pd.DataFrame({
        "patient_id": [f"SC{100000 + i}" for i in range(n)],
        "enrollment_date": enroll,
        "followup_date": followup,
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "bmi_category": pd.cut(bmi, [0, 18.5, 25, 30, 35, 100], right=False,
                               labels=["underweight", "normal", "overweight",
                                       "obese_I", "obese_II_plus"]),
        "pir": pir,
        "pir_category": pd.cut(pir, [-0.01, 1.3, 3.5, 5.01],
                               labels=["<1.3", "1.3-3.5", ">3.5"]),
        "ess_baseline": ess_baseline,
        "hei_baseline": hei_baseline,
        "mvpa_baseline": mvpa_baseline,
        "drinks_wk_baseline": drinks_wk_baseline,
        **treat,
        "any_intervention": any_intervention,
        "n_interventions": n_interventions,
        "hei_followup": hei_followup,
        "mvpa_followup": mvpa_followup,
        "drinks_wk_followup": drinks_wk_followup,
        "weight_change_kg": weight_change_kg,
        "bmi_followup": bmi_followup,
        "ess_followup": ess_followup,
        "ess_change": ess_followup - ess_baseline,
        "excessive_sleepiness_followup": (ess_followup > 10).astype(int),
    })

    # Optional MCAR missingness in a few realistic fields
    if missing > 0:
        for col in ["pir", "hei_baseline", "mvpa_baseline",
                    "drinks_wk_baseline"]:
            mask = rng.random(n) < missing
            df.loc[mask, col] = np.nan
        df.loc[df["pir"].isna(), "pir_category"] = np.nan

    # ------------------------------------------------------------------
    # 7. Ground truth
    # ------------------------------------------------------------------
    truth = pd.DataFrame({
        "patient_id": df["patient_id"],
        "ess_followup_observed": ess_followup,
        "ess_followup_if_untreated": ess_y0,
        "ite_any_intervention": ess_followup - ess_y0,
        **{f"ite_{k}": ess_followup - ess_without[k] for k in treat},
        "hidden_motivation": motivation.round(3),
    })

    t = any_intervention == 1
    summary = {
        "n": n,
        "seed": seed,
        "unmeasured_confounding_strength": unmeasured,
        "missing_rate": missing,
        "base_effects": TRUE_EFFECTS,
        "effect_modifiers": {k: {"subgroup": c, "multiplier": m}
                             for k, (c, m) in EFFECT_MODIFIERS.items()},
        "n_treated_any": int(t.sum()),
        "true_ATT_any_intervention": float((ess_followup - ess_y0)[t].mean()),
        "naive_diff_any_intervention": float(
            ess_followup[t].mean() - ess_followup[~t].mean()),
        "per_intervention": {},
    }
    for k in treat:
        tk = treat[k] == 1
        summary["per_intervention"][k] = {
            "n_treated": int(tk.sum()),
            # Effect of k among those who got k (other interventions as observed)
            "true_ATT": float((ess_followup - ess_without[k])[tk].mean()),
            "naive_diff": float(ess_followup[tk].mean()
                                - ess_followup[~tk].mean()),
        }
    return df, truth, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=5000, help="number of patients")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unmeasured", type=float, default=0.0,
                    help="strength of hidden confounding (0 = none; try 0.5)")
    ap.add_argument("--missing", type=float, default=0.0,
                    help="MCAR missing rate for PIR and baseline lifestyle vars")
    ap.add_argument("--out", default="sleep_clinic_psm",
                    help="output file prefix")
    args = ap.parse_args()

    df, truth, summary = simulate(args.n, args.seed, args.unmeasured,
                                  args.missing)
    df.to_csv(f"{args.out}.csv", index=False)
    truth.to_csv(f"{args.out}_truth.csv", index=False)
    with open(f"{args.out}_truth.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {args.out}.csv ({len(df):,} patients), "
          f"{args.out}_truth.csv, {args.out}_truth.json\n")
    print(f"Treated (any intervention): {summary['n_treated_any']:,} "
          f"({summary['n_treated_any'] / args.n:.1%})")
    print(f"{'Intervention':<22}{'N treated':>10}{'True ATT':>10}{'Naive':>10}")
    print(f"{'any_intervention':<22}{summary['n_treated_any']:>10}"
          f"{summary['true_ATT_any_intervention']:>10.2f}"
          f"{summary['naive_diff_any_intervention']:>10.2f}")
    for k, v in summary["per_intervention"].items():
        print(f"{k:<22}{v['n_treated']:>10}{v['true_ATT']:>10.2f}"
              f"{v['naive_diff']:>10.2f}")


if __name__ == "__main__":
    main()
