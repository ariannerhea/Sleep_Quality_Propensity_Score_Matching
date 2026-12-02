#!/usr/bin/env python
"""
Propensity score matching (PSM) - sleep clinic lifestyle programs vs. excessive
daytime sleepiness at follow-up.

Design
------
* Four non-exclusive treatments (diet, activity, alcohol, weight-loss programs).
  Patients can be in any combination (16 cells, some with < 15 people), so a
  single multinomial / generalized propensity score is too sparse. Instead each
  program is analysed as its own binary treatment (program vs. no program) and
  the OTHER three program flags enter the propensity model as co-treatment
  confounders. Estimand: ATT of each program, holding co-enrolment comparable.

* Confounders (baseline only):
      age, sex, BMI, income-poverty ratio (PIR),
      diet       -> hei_baseline (Healthy Eating Index)       + diet_program flag
      activity   -> log(1 + mvpa_baseline minutes/wk)         + activity_program flag
      alcohol    -> log(1 + drinks/wk) and non-drinker flag   + alcohol_program flag
      weight loss-> BMI                                       + weight_loss_program flag
      ess_baseline (baseline Epworth score) - strongest prognostic factor for the
                   outcome; set INCLUDE_BASELINE_ESS = False to drop it.
  weight_change_kg / *_followup columns are post-treatment (mediators) and are
  deliberately NOT used: adjusting for them would block part of the effect.

* Interactions: every pairwise product and every squared continuous term is
  (1) screened with a likelihood-ratio test in the propensity model, and
  (2) checked for balance after matching (an unbalanced interaction is
      residual confounding even if every main effect looks balanced).
  Treatment-effect modification (treatment x confounder) is tested in the
  matched sample.

* Candidate propensity score models, compared on post-match balance:
      A  logistic, main effects
      B  logistic, main effects + LRT-screened interactions / squares (Holm 5%)
      C  L1-penalised logistic over all main + interaction + squared terms (5-fold CV)
      D  gradient-boosted trees (captures interactions non-parametrically)
  The recommended model per program is the one with the smallest maximum
  |SMD| across ALL main + interaction + squared terms that still retains
  >= MIN_TREATED_RETAINED of treated patients.

* Matching: greedy 1:k nearest neighbour on logit(PS), without replacement,
  caliper = 0.2 SD of logit(PS) (Austin 2011), highest-PS treated matched first.

* Effects (ATT): risk difference (primary) and odds ratio for
  excessive_sleepiness_followup (ESS > 10), mean difference for ess_change.
  Matched estimate, doubly-robust matched estimate (+ covariate adjustment),
  and an ATT-weighting sensitivity estimate. SEs are cluster-robust on matched set.

Usage
-----
    py psm_sleep_programs.py                    # uses sleep_clinic_psm.csv next to this file
    py psm_sleep_programs.py --data path.csv --out psm_output --ratio 2

Outputs (in --out): model_comparison.csv, balance_<program>.csv,
interaction_screen_<program>.csv, effects.csv, effect_modification.csv,
matched_<program>.csv, PNG plots, summary.txt
"""

from __future__ import annotations

import argparse
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
TREATMENTS = {
    "diet_program": "Diet program",
    "activity_program": "Activity program",
    "alcohol_program": "Alcohol program",
    "weight_loss_program": "Weight-loss program",
}
OUTCOME_BINARY = "excessive_sleepiness_followup"   # ESS > 10 at follow-up
OUTCOME_CONT = "ess_change"                         # follow-up minus baseline ESS

INCLUDE_BASELINE_ESS = True
CALIPER_SD = 0.2              # caliper in SDs of logit(PS)
MATCH_RATIO = 1               # controls per treated (1:k)
EXACT_MATCH_ON: list[str] = []  # e.g. ["male"] or other program flags
MIN_TREATED_RETAINED = 0.90   # a PS model must keep >= 90% of treated to be "best"
SMD_THRESHOLD = 0.10
MIN_BINARY_CELL = 20          # skip binary x binary interactions with < 20 positives
SEED = 20261201

CONTINUOUS = ["age", "bmi", "pir", "hei", "log_mvpa", "log_drinks", "ess_baseline"]
LABELS = {
    "age": "Age",
    "male": "Male sex",
    "bmi": "BMI",
    "pir": "Income-poverty ratio",
    "hei": "Diet quality (HEI)",
    "log_mvpa": "Activity (log MVPA)",
    "log_drinks": "Alcohol (log drinks/wk)",
    "nondrinker": "Non-drinker",
    "ess_baseline": "Baseline ESS",
    "age_65plus": "Age >= 65",
    "obese_bmi30": "BMI >= 30",
    "low_income_pir1.3": "PIR < 1.3",
    **TREATMENTS,
}

# chart tokens (reference palette, slots 1-2 are a validated adjacent pair)
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.dpi": 130,
})


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def build_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline person-level confounders (raw scale, transformed where skewed)."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"].astype(float)
    X["male"] = (df["sex"].str.upper() == "M").astype(int)
    X["bmi"] = df["bmi"].astype(float)
    X["pir"] = df["pir"].astype(float)
    X["hei"] = df["hei_baseline"].astype(float)
    X["log_mvpa"] = np.log1p(df["mvpa_baseline"].astype(float))
    X["log_drinks"] = np.log1p(df["drinks_wk_baseline"].astype(float))
    X["nondrinker"] = (df["drinks_wk_baseline"] == 0).astype(int)
    if INCLUDE_BASELINE_ESS:
        X["ess_baseline"] = df["ess_baseline"].astype(float)
    for t in TREATMENTS:
        X[t] = df[t].astype(int)
    return X


def standardize(X: pd.DataFrame) -> pd.DataFrame:
    """z-score continuous columns; leave binaries as 0/1."""
    Z = X.copy()
    for c in X.columns:
        if c in CONTINUOUS:
            Z[c] = (X[c] - X[c].mean()) / X[c].std(ddof=0)
    return Z


def is_binary(s: pd.Series) -> bool:
    return set(np.unique(s)) <= {0, 1}


def expand_terms(Z: pd.DataFrame) -> pd.DataFrame:
    """All squared continuous terms and pairwise products of the main covariates.
    Drops constant, too-sparse, and near-collinear terms."""
    terms = {}
    for c in Z.columns:
        if c in CONTINUOUS:
            terms[f"{c}^2"] = Z[c] ** 2
    for a, b in combinations(Z.columns, 2):
        prod = Z[a] * Z[b]
        if is_binary(Z[a]) and is_binary(Z[b]) and prod.sum() < MIN_BINARY_CELL:
            continue
        terms[f"{a} x {b}"] = prod
    E = pd.DataFrame(terms)
    E = E.loc[:, E.std() > 1e-8]
    # drop terms almost perfectly collinear with a main effect (e.g. nondrinker x log_drinks)
    keep = []
    for c in E.columns:
        r = Z.corrwith(E[c]).abs().max()
        if r < 0.98:
            keep.append(c)
    return E[keep]


def label(term: str) -> str:
    if term.endswith("^2"):
        return f"{LABELS.get(term[:-2], term[:-2])}²"
    if " x " in term:
        a, b = term.split(" x ")
        return f"{LABELS.get(a, a)} × {LABELS.get(b, b)}"
    return LABELS.get(term, term)


# --------------------------------------------------------------------------- #
# Propensity score models
# --------------------------------------------------------------------------- #
def fit_logit(X: pd.DataFrame, t: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.GLM(t, sm.add_constant(X, has_constant="add"),
                      family=sm.families.Binomial()).fit()


def screen_interactions(Zmain: pd.DataFrame, E: pd.DataFrame, t: np.ndarray) -> pd.DataFrame:
    """One-at-a-time LRT of each interaction/square added to the main-effects PS model."""
    base = fit_logit(Zmain, t)
    rows = []
    for c in E.columns:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # separation / non-convergence -> skip
                m = sm.GLM(t, sm.add_constant(pd.concat([Zmain, E[[c]]], axis=1)),
                           family=sm.families.Binomial()).fit()
            lr = max(2 * (m.llf - base.llf), 0.0)
            rows.append((c, m.params[c], lr, stats.chi2.sf(lr, 1)))
        except Exception:
            rows.append((c, np.nan, np.nan, np.nan))
    out = pd.DataFrame(rows, columns=["term", "coef", "lr_chi2", "p_value"])
    ok = out["p_value"].notna()
    out["p_holm"] = np.nan
    out.loc[ok, "p_holm"] = multipletests(out.loc[ok, "p_value"], method="holm")[1]
    out["selected"] = out["p_holm"] < 0.05
    out["label"] = out["term"].map(label)
    return out.sort_values("p_value").reset_index(drop=True)


def propensity_models(Xraw, Zmain, E, t, screen) -> dict[str, np.ndarray]:
    ps = {}
    # A: main effects
    ps["A_logit_main"] = fit_logit(Zmain, t).predict()

    # B: main + screened interactions (fall back to A if none selected)
    sel = screen.loc[screen["selected"], "term"].tolist()
    ps["B_logit_screened"] = fit_logit(pd.concat([Zmain, E[sel]], axis=1), t).predict() if sel \
        else ps["A_logit_main"].copy()

    # C: L1-penalised logistic over everything
    full = pd.concat([Zmain, E], axis=1)
    full = (full - full.mean()) / full.std(ddof=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        l1 = LogisticRegressionCV(Cs=np.logspace(-3, 1, 20), l1_ratios=(1.0,), solver="saga",
                                  cv=5, scoring="neg_log_loss", max_iter=5000,
                                  random_state=SEED, use_legacy_attributes=False).fit(full, t)
    ps["C_lasso_all_terms"] = l1.predict_proba(full)[:, 1]

    # D: gradient boosting
    gbm = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_depth=3,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.2,
                                         n_iter_no_change=25, random_state=SEED)
    ps["D_gradient_boosting"] = gbm.fit(Xraw, t).predict_proba(Xraw)[:, 1]

    return {k: np.clip(v, 1e-6, 1 - 1e-6) for k, v in ps.items()}, sel


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def nn_match(ps: np.ndarray, t: np.ndarray, exact: pd.DataFrame | None,
             ratio: int = MATCH_RATIO, caliper_sd: float = CALIPER_SD) -> pd.DataFrame:
    """Greedy 1:k nearest-neighbour matching on logit(PS) without replacement."""
    lp = np.log(ps / (1 - ps))
    caliper = caliper_sd * lp.std()
    treated = np.where(t == 1)[0]
    controls = np.where(t == 0)[0]
    order = treated[np.argsort(-ps[treated])]
    groups = (exact.astype(str).agg("|".join, axis=1).to_numpy()
              if exact is not None and exact.shape[1] else np.zeros(len(t), dtype=str))
    available = np.ones(len(t), dtype=bool)
    matches: dict[int, list[int]] = {i: [] for i in treated}
    for r in range(ratio):
        for i in order:
            if len(matches[i]) < r:          # failed an earlier round
                continue
            cand = controls[available[controls] & (groups[controls] == groups[i])]
            if cand.size == 0:
                continue
            d = np.abs(lp[cand] - lp[i])
            j = d.argmin()
            if d[j] <= caliper:
                matches[i].append(cand[j])
                available[cand[j]] = False
    rows = []
    for sub, (i, cs) in enumerate((i, cs) for i, cs in matches.items() if cs):
        rows.append((i, sub, 1, 1.0))
        rows += [(c, sub, 0, 1.0 / len(cs)) for c in cs]
    return pd.DataFrame(rows, columns=["row", "subclass", "treat", "weight"])


# --------------------------------------------------------------------------- #
# Balance diagnostics
# --------------------------------------------------------------------------- #
def wmean(x, w):
    return np.sum(w * x) / np.sum(w)


def wvar(x, w):
    m = wmean(x, w)
    return np.sum(w * (x - m) ** 2) / np.sum(w)


def balance_table(M: pd.DataFrame, t: np.ndarray, matched: pd.DataFrame) -> pd.DataFrame:
    """SMD before/after (denominator = pre-match pooled SD, held fixed) and variance ratios."""
    out = []
    rows, tm, wm = matched["row"].to_numpy(), matched["treat"].to_numpy(), matched["weight"].to_numpy()
    for c in M.columns:
        x = M[c].to_numpy(float)
        xt, xc = x[t == 1], x[t == 0]
        sd = np.sqrt((xt.var() + xc.var()) / 2) or 1.0
        smd_pre = (xt.mean() - xc.mean()) / sd
        xm = x[rows]
        mt = wmean(xm[tm == 1], wm[tm == 1])
        mc = wmean(xm[tm == 0], wm[tm == 0])
        smd_post = (mt - mc) / sd
        binary = is_binary(M[c])
        vr_pre = np.nan if binary else xt.var() / xc.var()
        vr_post = np.nan if binary else wvar(xm[tm == 1], wm[tm == 1]) / wvar(xm[tm == 0], wm[tm == 0])
        out.append((c, label(c), "main" if (" x " not in c and "^2" not in c) else "interaction",
                    smd_pre, smd_post, vr_pre, vr_post))
    return pd.DataFrame(out, columns=["term", "label", "type", "smd_before", "smd_after",
                                      "var_ratio_before", "var_ratio_after"])


def summarize_balance(bal: pd.DataFrame) -> dict:
    a = bal["smd_after"].abs()
    main = bal["type"] == "main"
    vr = bal["var_ratio_after"].dropna()
    return {
        "max_abs_smd_main": a[main].max(),
        "max_abs_smd_all": a.max(),
        "mean_abs_smd_all": a.mean(),
        "n_terms_smd_gt_0.1": int((a > SMD_THRESHOLD).sum()),
        "n_var_ratio_outside_0.5_2": int(((vr < 0.5) | (vr > 2)).sum()),
    }


# --------------------------------------------------------------------------- #
# Effect estimation
# --------------------------------------------------------------------------- #
def _fit(y, X, w, groups, binary_glm):
    X = sm.add_constant(X, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if binary_glm:
            return sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
        return sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": groups})


def estimate(y, T, w, groups, adjust: pd.DataFrame | None, kind: str) -> dict:
    X = pd.DataFrame({"T": T})
    if adjust is not None:
        X = pd.concat([X.reset_index(drop=True), adjust.reset_index(drop=True)], axis=1)
    m = _fit(y, X, w, groups, binary_glm=(kind == "OR"))
    b, se = m.params["T"], m.bse["T"]
    lo, hi = b - 1.96 * se, b + 1.96 * se
    if kind == "OR":
        b, lo, hi = np.exp(b), np.exp(lo), np.exp(hi)
    return {"estimate": b, "ci_low": lo, "ci_high": hi, "p_value": m.pvalues["T"]}


def clinical_subgroups(df: pd.DataFrame) -> pd.DataFrame:
    """Conventional cut-points, tested as modifiers alongside the linear (per-SD) terms."""
    return pd.DataFrame({
        "age_65plus": (df["age"] >= 65).astype(int),
        "obese_bmi30": (df["bmi"] >= 30).astype(int),
        "low_income_pir1.3": (df["pir"] < 1.3).astype(int),
    }, index=df.index)


def effect_modification(md: pd.DataFrame, y: np.ndarray, Zm: pd.DataFrame, treat: str,
                        outcome: str) -> pd.DataFrame:
    """Treatment x modifier interaction in the matched sample (additive scale:
    risk difference for the binary outcome, ESS points for ess_change).
    Each model adjusts for all covariates; Holm correction across modifiers."""
    rows = []
    T = md["treat"].to_numpy()
    for m in Zm.columns:
        X = Zm.copy()
        X.insert(0, "T", T)
        X["T_x_mod"] = T * Zm[m].to_numpy()
        fit = _fit(y, X, md["weight"].to_numpy(), md["subclass"].to_numpy(), binary_glm=False)
        rows.append((treat, outcome, m, label(m), "per 1 SD" if m in CONTINUOUS else "yes vs no",
                     fit.params["T_x_mod"], fit.bse["T_x_mod"], fit.pvalues["T_x_mod"]))
    out = pd.DataFrame(rows, columns=["treatment", "outcome", "modifier", "label", "scale",
                                      "interaction", "se", "p_value"])
    out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_overlap(ps, t, md, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    bins = np.linspace(0, max(ps.max(), 0.05), 40)
    sets = [("All patients (before matching)", np.arange(len(t)), np.ones(len(t))),
            ("Matched sample", md["row"].to_numpy(), md["weight"].to_numpy())]
    for ax, (sub, idx, w) in zip(axes, sets):
        tt = t[idx]
        for grp, col, name in [(1, C_BLUE, "Program"), (0, C_ORANGE, "No program")]:
            sel = tt == grp
            ax.hist(ps[idx][sel], bins=bins, weights=w[sel], density=True, histtype="stepfilled",
                    color=col, alpha=0.22, linewidth=0)
            ax.hist(ps[idx][sel], bins=bins, weights=w[sel], density=True, histtype="step",
                    color=col, linewidth=2, label=name)
        ax.set_title(sub, fontsize=10, loc="left")
        ax.set_xlabel("Propensity score")
    axes[0].set_ylabel("Density")
    axes[1].legend(loc="upper right")
    fig.suptitle(f"{title}: propensity score overlap", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_love(bal, title, path, n_inter=12):
    main = bal[bal["type"] == "main"]
    inter = bal[bal["type"] == "interaction"].reindex(
        bal[bal["type"] == "interaction"]["smd_before"].abs().sort_values(ascending=False).index
    ).head(n_inter)
    d = pd.concat([main, inter]).iloc[::-1]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(d) + 1.4))
    ax.hlines(y, d["smd_before"].abs(), d["smd_after"].abs(), color=GRID, linewidth=2, zorder=1)
    ax.scatter(d["smd_before"].abs(), y, s=42, color=C_ORANGE, edgecolor="white", linewidth=1.5,
               label="Before matching", zorder=2)
    ax.scatter(d["smd_after"].abs(), y, s=42, color=C_BLUE, edgecolor="white", linewidth=1.5,
               label="After matching", zorder=3)
    ax.axvline(SMD_THRESHOLD, color=INK2, linestyle="--", linewidth=1)
    ax.set_yticks(y, d["label"], fontsize=8.5)
    ax.set_xlabel("|Standardized mean difference|")
    ax.grid(axis="y", visible=False)
    n_main = len(main)
    ax.axhline(len(d) - n_main - 0.5, color=GRID, linewidth=1)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title(f"{title}: covariate balance\nmain effects (top) and {n_inter} most "
                 f"imbalanced interactions (bottom)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_forest(eff, path):
    d = eff[(eff["outcome"] == OUTCOME_BINARY) & (eff["measure"] == "RD")]
    methods = [("Crude (unmatched)", C_ORANGE), ("Matched", C_BLUE), ("Matched + DR adjustment", C_AQUA)]
    progs = list(TREATMENTS)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for k, (meth, col) in enumerate(methods):
        r = d[d["method"] == meth].set_index("treatment").reindex(progs)
        yy = np.arange(len(progs))[::-1] + (1 - k) * 0.22
        ax.errorbar(r["estimate"] * 100, yy,
                    xerr=[(r["estimate"] - r["ci_low"]) * 100, (r["ci_high"] - r["estimate"]) * 100],
                    fmt="o", color=col, ecolor=col, elinewidth=2, capsize=0, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=meth)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(np.arange(len(progs))[::-1], [TREATMENTS[p] for p in progs])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Risk difference in excessive sleepiness (ESS > 10), percentage points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
    ax.set_title("Effect of each program on excessive daytime sleepiness (ATT, 95% CI)",
                 loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(here / "sleep_clinic_psm.csv"))
    ap.add_argument("--out", default=str(here / "psm_output"))
    ap.add_argument("--ratio", type=int, default=MATCH_RATIO)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    Xall = build_covariates(df)
    yb = df[OUTCOME_BINARY].to_numpy(float)
    yc = df[OUTCOME_CONT].to_numpy(float)

    comparison, effects, modif, report = [], [], [], []
    report.append(f"Data: {args.data}  (n = {len(df)})")
    report.append(f"Outcome: {OUTCOME_BINARY} (prevalence {yb.mean():.1%}); secondary: {OUTCOME_CONT}")
    report.append(f"Matching: greedy 1:{args.ratio} NN on logit(PS), caliper {CALIPER_SD} SD, "
                  f"no replacement\n")

    for treat, tname in TREATMENTS.items():
        t = df[treat].to_numpy(int)
        Xraw = Xall.drop(columns=[treat])                   # other programs stay as confounders
        Zmain = standardize(Xraw)
        E = expand_terms(Zmain)
        Mall = pd.concat([Zmain, E], axis=1)               # everything balance is checked on

        screen = screen_interactions(Zmain, E, t)
        screen.to_csv(out / f"interaction_screen_{treat}.csv", index=False)
        ps_dict, selected_terms = propensity_models(Xraw, Zmain, E, t, screen)

        exact = Xraw[EXACT_MATCH_ON] if EXACT_MATCH_ON else None
        results = {}
        for name, ps in ps_dict.items():
            md = nn_match(ps, t, exact, ratio=args.ratio)
            bal = balance_table(Mall, t, md)
            s = summarize_balance(bal)
            n_t = int(t.sum())
            n_mt = int((md["treat"] == 1).sum())
            rows, T, w, g = md["row"].to_numpy(), md["treat"].to_numpy(), md["weight"].to_numpy(), md["subclass"].to_numpy()
            dr = estimate(yb[rows], T, w, g, Zmain.iloc[rows], "RD")
            results[name] = (ps, md, bal)
            comparison.append({"treatment": treat, "ps_model": name, "auc": roc_auc_score(t, ps),
                               "n_treated": n_t, "n_treated_matched": n_mt,
                               "pct_treated_retained": n_mt / n_t, **s,
                               "rd_dr_matched": dr["estimate"], "rd_dr_ci_low": dr["ci_low"],
                               "rd_dr_ci_high": dr["ci_high"]})

        cmp_t = pd.DataFrame([c for c in comparison if c["treatment"] == treat])
        eligible = cmp_t[cmp_t["pct_treated_retained"] >= MIN_TREATED_RETAINED]
        pool = eligible if len(eligible) else cmp_t
        best = pool.sort_values(["max_abs_smd_all", "mean_abs_smd_all"]).iloc[0]["ps_model"]
        for c in comparison:
            if c["treatment"] == treat:
                c["recommended"] = c["ps_model"] == best

        ps, md, bal = results[best]
        bal.to_csv(out / f"balance_{treat}.csv", index=False)
        matched_df = df.iloc[md["row"]].assign(subclass=md["subclass"].to_numpy(),
                                               match_weight=md["weight"].to_numpy(),
                                               propensity_score=ps[md["row"]])
        matched_df.to_csv(out / f"matched_{treat}.csv", index=False)

        rows, T, w, g = md["row"].to_numpy(), md["treat"].to_numpy(), md["weight"].to_numpy(), md["subclass"].to_numpy()
        ones = np.ones(len(t))
        Zm = Zmain.iloc[rows]
        # ATT weights for sensitivity analysis
        att_w = np.where(t == 1, 1.0, ps / (1 - ps))
        ids = np.arange(len(t))
        specs = [
            ("Crude (unmatched)", slice(None), t, ones, ids, None),
            ("Matched", rows, T, w, g, None),
            ("Matched + DR adjustment", rows, T, w, g, Zm),
            ("ATT weighting + DR adjustment", slice(None), t, att_w, ids, Zmain),
        ]
        for meth, idx, TT, ww, gg, adj in specs:
            for outcome, y, kinds in [(OUTCOME_BINARY, yb, ["RD", "OR"]), (OUTCOME_CONT, yc, ["MD"])]:
                for kind in kinds:
                    r = estimate(y[idx], TT, ww, gg, adj, kind)
                    effects.append({"treatment": treat, "ps_model": best, "method": meth,
                                    "outcome": outcome, "measure": kind, **r,
                                    "n": int(len(TT))})

        mods = pd.concat([Zm, clinical_subgroups(df).iloc[rows]], axis=1)
        em_b = effect_modification(md, yb[rows], mods, treat, OUTCOME_BINARY)
        em_c = effect_modification(md, yc[rows], mods, treat, OUTCOME_CONT)
        modif += [em_b, em_c]

        plot_overlap(ps, t, md, tname, out / f"ps_overlap_{treat}.png")
        plot_love(bal, tname, out / f"love_plot_{treat}.png")

        # ---- text report
        b = cmp_t.set_index("ps_model").loc[best]
        report.append(f"=== {tname} (treated n = {int(t.sum())}) ===")
        report.append(f"  LRT-selected PS interaction terms (Holm 5%): "
                      f"{', '.join(label(s) for s in selected_terms) or 'none'}")
        report.append("  PS model comparison (post-match balance):")
        report.append(cmp_t[["ps_model", "auc", "pct_treated_retained", "max_abs_smd_main",
                             "max_abs_smd_all", "mean_abs_smd_all", "n_terms_smd_gt_0.1",
                             "rd_dr_matched"]].round(3).to_string(index=False)
                      .replace("\n", "\n    ").join(["    ", ""]))
        report.append(f"  -> Recommended: {best}  (max|SMD| all terms = {b['max_abs_smd_all']:.3f}, "
                      f"{b['pct_treated_retained']:.0%} treated retained)")
        e = pd.DataFrame([x for x in effects if x["treatment"] == treat and x["measure"] == "RD"])
        for _, r in e.iterrows():
            report.append(f"     RD {r['method']:<30s} {r['estimate']*100:+6.1f} pp "
                          f"[{r['ci_low']*100:+.1f}, {r['ci_high']*100:+.1f}]  p={r['p_value']:.3g}")
        md_rows = [x for x in effects if x["treatment"] == treat and x["measure"] == "MD"]
        for r in md_rows:
            report.append(f"     ESS change {r['method']:<30s} {r['estimate']:+5.2f} pts "
                          f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]")
        for em, unit, scale in [(em_b, "pp", 100), (em_c, "ESS pts", 1)]:
            sig = em[em["p_holm"] < 0.05]
            report.append(f"  Effect modification on {em['outcome'].iat[0]} (Holm 5%): " +
                          (", ".join(f"{r.label} ({r.interaction*scale:+.1f} {unit}, {r.scale})"
                                     for r in sig.itertuples()) if len(sig) else "none detected"))
        report.append("")

    comp = pd.DataFrame(comparison)
    comp.to_csv(out / "model_comparison.csv", index=False)
    eff = pd.DataFrame(effects)
    eff.to_csv(out / "effects.csv", index=False)
    pd.concat(modif).to_csv(out / "effect_modification.csv", index=False)
    plot_forest(eff, out / "effects_forest.png")

    # overall recommendation
    wins = comp[comp["recommended"]]["ps_model"].value_counts()
    rank = comp.groupby("ps_model")[["max_abs_smd_all", "mean_abs_smd_all", "pct_treated_retained"]].mean()
    report.append("=== Overall PS model ranking (mean across programs) ===")
    report.append(rank.sort_values("max_abs_smd_all").round(3).to_string())
    report.append(f"Recommended per program: {wins.to_dict()}")
    text = "\n".join(report)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
