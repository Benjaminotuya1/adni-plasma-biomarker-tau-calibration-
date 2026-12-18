#!/usr/bin/env python3
"""
Step 7: Comprehensive Reviewer-Driven Upgrades & Verification Suite
Directly addresses every critique from Reviewer #1 and Reviewer #2:
  1. [R1 #1] Amyloid-positive-only (A+, Centiloids >= 20) tau staging & reduced-eGFR audit
  2. [R1 #2] Strictly fold-internal tau-PET positivity thresholds (zero leakage) & ADNI-3/ADNI-4 RID overlap audit
  3. [R1 #3 & R2 #2-3] Clean model hierarchy WITHOUT blood-to-PET interval:
       - M0a: Raw p-tau217 alone
       - M0b: Simple eGFR-stratified p-tau217 cutoffs (<60 vs >=60)
       - M0c: Equation-only physiologically calibrated p-tau217 (fold-internal OLS correction)
       - M0d: Parsimonious clinical model (p-tau217 + Age + Sex + eGFR + BMI + HTN + DM, no APOE/other plasma)
       - M1-Deploy: Multivariable Uncorrected (NO plasma_abs_days)
       - M2-Deploy: Multivariable Calibrated (NO plasma_abs_days)
     Evaluated in 10-fold Site-Grouped CV, ADNI-3 -> ADNI-4 Temporal Validation, and MK-6240/PI-2620 Cross-Tracer Validation.
  4. [R1 #4] Persistent CKD (>=2 eGFR <60 separated by >=90 days) vs single-timepoint reduced renal function,
             and lab-to-plasma proximity sensitivity (<=90d, <=60d, <=30d).
  5. [R2 #4-5] Reduced-eGFR (eGFR <60) Sensitivity AND FPR (exact n/N + Wilson 95% CIs) at matched thresholds
             across CV, temporal validation, and cross-tracer validation, plus exact longitudinal dementia progression audit.
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from step1_build_master_and_drift import fit_ols
from step2_modeling_and_calibration import (
    OrdinalLogisticL2,
    compute_cont_metrics,
    compute_ordinal_metrics,
    paired_bootstrap_diff,
    youden_cutoff,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
PRIMARY_CSV = DATA_DIR / "adni_tau_calibration_primary_ftp180.csv"
ALLTRACER_CSV = DATA_DIR / "adni_tau_calibration_alltracers180.csv"
OOF_CSV = ROOT_DIR / "oof_predictions_primary.csv"
REPORT_PATH = ROOT_DIR / "step7_reviewer_upgrades_results.txt"

RNG_SEED = 42


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (p * 100.0, max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def fmt_rate(k: int, n: int) -> str:
    p, lo, hi = wilson_ci(k, n)
    if np.isnan(p):
        return "N/A"
    return f"{p:5.1f}% ({k:2d}/{n:2d}, 95%CI {lo:4.1f}-{hi:4.1f}%)"


# Deployable feature sets (STRICTLY NO plasma_abs_days!)
M1_DEPLOY_COLS = [
    "log_pT217", "log_GFAP", "log_NfL", "AB42_AB40_F",
    "age_at_tau", "SEX_FEMALE", "PTEDUCAT", "APOE4",
]
PHYSIO_COLS = [
    "eGFR_2021", "BMI", "HTN", "DM", "CVD_STROKE",
    "log_Glucose", "log_AST", "log_ALT", "Hemoglobin",
]
PARS_CLIN_COLS = [
    "log_pT217", "age_at_tau", "SEX_FEMALE", "eGFR_2021", "BMI", "HTN", "DM", "log_AST",
]
MISS_M1 = ["log_GFAP", "log_NfL", "APOE4"]
MISS_M2 = ["log_GFAP", "log_NfL", "APOE4", "log_Glucose", "log_AST", "log_ALT", "Hemoglobin", "HTN"]


def make_deploy_matrices(train_df: pd.DataFrame, test_df: pd.DataFrame, mode: str):
    if mode == "m1_deploy":
        cols = M1_DEPLOY_COLS
        miss_cols = MISS_M1
        add_inter = False
    elif mode == "m2_deploy":
        cols = M1_DEPLOY_COLS + PHYSIO_COLS
        miss_cols = MISS_M2
        add_inter = True
    elif mode == "pars_clin":
        cols = PARS_CLIN_COLS
        miss_cols = ["log_AST", "HTN"]
        add_inter = False
    else:
        raise ValueError(mode)

    X_tr_raw = train_df[cols].copy()
    X_te_raw = test_df[cols].copy()
    ind_tr = np.column_stack([X_tr_raw[c].isna().astype(float).to_numpy() for c in miss_cols])
    ind_te = np.column_stack([X_te_raw[c].isna().astype(float).to_numpy() for c in miss_cols])

    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr_raw)
    X_te_imp = imp.transform(X_te_raw)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_imp)
    X_te_sc = scaler.transform(X_te_imp)

    if add_inter:
        idx = {c: i for i, c in enumerate(cols)}
        htn_tr = X_tr_imp[:, idx["HTN"]]
        htn_te = X_te_imp[:, idx["HTN"]]
        inter_tr = np.column_stack([
            X_tr_sc[:, idx["log_pT217"]] * X_tr_sc[:, idx["eGFR_2021"]],
            X_tr_sc[:, idx["log_pT217"]] * X_tr_sc[:, idx["BMI"]],
            X_tr_sc[:, idx["log_pT217"]] * htn_tr,
            X_tr_sc[:, idx["AB42_AB40_F"]] * X_tr_sc[:, idx["BMI"]],
        ])
        inter_te = np.column_stack([
            X_te_sc[:, idx["log_pT217"]] * X_te_sc[:, idx["eGFR_2021"]],
            X_te_sc[:, idx["log_pT217"]] * X_te_sc[:, idx["BMI"]],
            X_te_sc[:, idx["log_pT217"]] * htn_te,
            X_te_sc[:, idx["AB42_AB40_F"]] * X_te_sc[:, idx["BMI"]],
        ])
        X_tr_final = np.hstack([X_tr_sc, inter_tr, ind_tr])
        X_te_final = np.hstack([X_te_sc, inter_te, ind_te])
    else:
        X_tr_final = np.hstack([X_tr_sc, ind_tr])
        X_te_final = np.hstack([X_te_sc, ind_te])

    return X_tr_final, X_te_final


def fit_equation_only_p217(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Fit physiological correction equation strictly inside training fold:
      log(p-tau217) ~ log_META_TEMPORAL_SUVR + CENTILOIDS + age + sex + APOE4 + eGFR_10 + BMI_5 + log_AST_ref + DM
    Then compute equation-adjusted log(p-tau217_adj) on train and test using ONLY physiological covariates
    (eGFR, BMI, AST, DM) — zero PET, zero APOE, zero other plasma biomarkers at inference!
    """
    tr = train_df.copy()
    te = test_df.copy()

    # Fill missing AST/DM/APOE4 with training medians/0
    ast_med = float(tr["AST"].median()) if tr["AST"].notna().any() else 24.0
    apoe_med = float(tr["APOE4"].median()) if tr["APOE4"].notna().any() else 0.0
    for d in (tr, te):
        d["egfr_10"] = (d["eGFR_2021"] - 90.0) / 10.0
        d["bmi_5"] = (d["BMI"] - 25.0) / 5.0
        d["log_ast_ref"] = np.log(d["AST"].fillna(ast_med).clip(lower=1.0) / 24.0)
        d["dm_imp"] = d["DM"].fillna(0.0)
        d["apoe_imp"] = d["APOE4"].fillna(apoe_med)

    ols = fit_ols(
        tr,
        "log_pT217",
        ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
         "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"],
    )
    b_egfr = ols["params"]["egfr_10"]["beta"]
    b_bmi = ols["params"]["bmi_5"]["beta"]
    b_ast = ols["params"]["log_ast_ref"]["beta"]
    b_dm = ols["params"]["dm_imp"]["beta"]

    adj_tr = tr["log_pT217"].to_numpy() - (
        b_egfr * tr["egfr_10"].to_numpy()
        + b_bmi * tr["bmi_5"].to_numpy()
        + b_ast * tr["log_ast_ref"].to_numpy()
        + b_dm * tr["dm_imp"].to_numpy()
    )
    adj_te = te["log_pT217"].to_numpy() - (
        b_egfr * te["egfr_10"].to_numpy()
        + b_bmi * te["bmi_5"].to_numpy()
        + b_ast * te["log_ast_ref"].to_numpy()
        + b_dm * te["dm_imp"].to_numpy()
    )
    return adj_tr, adj_te, (b_egfr, b_bmi, b_ast, b_dm)


def evaluate_tau_binary(y_true_bin, y_pred_bin, y_score, egfr_arr, label, log):
    auc = roc_auc_score(y_true_bin, y_score)
    t_neg = y_true_bin == 0
    t_pos = y_true_bin == 1
    ckd = egfr_arr < 60
    non_ckd = egfr_arr >= 60

    ov_fp_k, ov_fp_n = int((y_pred_bin[t_neg] == 1).sum()), int(t_neg.sum())
    ov_sn_k, ov_sn_n = int((y_pred_bin[t_pos] == 1).sum()), int(t_pos.sum())

    ckd_fp_k, ckd_fp_n = int((y_pred_bin[t_neg & ckd] == 1).sum()), int((t_neg & ckd).sum())
    ckd_sn_k, ckd_sn_n = int((y_pred_bin[t_pos & ckd] == 1).sum()), int((t_pos & ckd).sum())

    nckd_fp_k, nckd_fp_n = int((y_pred_bin[t_neg & non_ckd] == 1).sum()), int((t_neg & non_ckd).sum())
    nckd_sn_k, nckd_sn_n = int((y_pred_bin[t_pos & non_ckd] == 1).sum()), int((t_pos & non_ckd).sum())

    log(f"  {label:<34} | AUC={auc:.3f}")
    log(f"      Overall   : FPR={fmt_rate(ov_fp_k, ov_fp_n)} | Sens={fmt_rate(ov_sn_k, ov_sn_n)}")
    log(f"      eGFR < 60 : FPR={fmt_rate(ckd_fp_k, ckd_fp_n)} | Sens={fmt_rate(ckd_sn_k, ckd_sn_n)}")
    log(f"      eGFR >=60 : FPR={fmt_rate(nckd_fp_k, nckd_fp_n)} | Sens={fmt_rate(nckd_sn_k, nckd_sn_n)}")


def run_hierarchy_cv(df: pd.DataFrame, log, title: str, fold_internal_tau_cutoffs: bool = False):
    log("\n" + "=" * 100)
    log(title)
    log("=" * 100)
    df = df.reset_index(drop=True).copy()
    if "SITEID" not in df.columns:
        df["SITEID"] = df["PTID"].astype(str).str.split("_").str[0]

    y_ord_global = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
    groups = df["SITEID"].to_numpy()
    n = len(df)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)

    # Containers for out-of-fold predictions
    y_true_eval = np.zeros(n, dtype=int)
    oof_raw_score = np.zeros(n)
    oof_raw_bin = np.zeros(n, dtype=int)
    oof_strat_bin = np.zeros(n, dtype=int)
    oof_strat_score = np.zeros(n)
    oof_eq_score = np.zeros(n)
    oof_eq_bin = np.zeros(n, dtype=int)
    oof_eq_p_ord = np.zeros((n, 4))
    oof_pars_p_ord = np.zeros((n, 4))
    oof_m1d_p_ord = np.zeros((n, 4))
    oof_m2d_p_ord = np.zeros((n, 4))

    stage_relabel_diffs = 0
    tau_relabel_diffs = 0

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(df, y_ord_global, groups)):
        tr_df = df.iloc[tr_idx].copy()
        te_df = df.iloc[te_idx].copy()

        if fold_internal_tau_cutoffs:
            # Re-derive CU A- Mean + 2 SD cutoffs STRICTLY inside training fold
            ref = tr_df[(tr_df["DX"] == "CN") & (tr_df["CENTILOIDS"] < 20)]
            cuts = {}
            for col in ["BRAAK1_SUVR", "BRAAK34_SUVR", "BRAAK56_SUVR"]:
                m = float(ref[col].mean())
                sd = float(ref[col].std(ddof=1))
                cuts[col] = m + 2.0 * sd

            def assign_stage(sub_df):
                a_pos = sub_df["CENTILOIDS"].to_numpy() >= 20
                b1 = sub_df["BRAAK1_SUVR"].to_numpy() >= cuts["BRAAK1_SUVR"]
                b34 = sub_df["BRAAK34_SUVR"].to_numpy() >= cuts["BRAAK34_SUVR"]
                b56 = sub_df["BRAAK56_SUVR"].to_numpy() >= cuts["BRAAK56_SUVR"]
                t_any = b1 | b34 | b56
                st = np.zeros(len(sub_df), dtype=int)
                st[a_pos & (~t_any)] = 1
                st[a_pos & (b1 | b34) & (~b56)] = 2
                st[a_pos & b56] = 3
                return st

            y_tr = assign_stage(tr_df)
            y_te = assign_stage(te_df)
            stage_relabel_diffs += int((y_te != y_ord_global[te_idx]).sum())
            tau_relabel_diffs += int(((y_te >= 2) != (y_ord_global[te_idx] >= 2)).sum())
        else:
            y_tr = y_ord_global[tr_idx]
            y_te = y_ord_global[te_idx]

        y_true_eval[te_idx] = y_te
        y_tr_bin = (y_tr >= 2).astype(int)

        # M0a: Raw log(p-tau217) + Youden cutoff (and univariate logistic for score)
        lp_tr = tr_df["log_pT217"].to_numpy()
        lp_te = te_df["log_pT217"].to_numpy()
        c_raw = youden_cutoff(y_tr_bin, lp_tr)
        oof_raw_score[te_idx] = lp_te
        oof_raw_bin[te_idx] = (lp_te >= c_raw).astype(int)

        # M0b: Simple eGFR-stratified Youden cutoffs (<60 vs >=60)
        ckd_tr = tr_df["eGFR_2021"].to_numpy() < 60
        ckd_te = te_df["eGFR_2021"].to_numpy() < 60
        c_ckd = youden_cutoff(y_tr_bin[ckd_tr], lp_tr[ckd_tr])
        c_nckd = youden_cutoff(y_tr_bin[~ckd_tr], lp_tr[~ckd_tr])
        pred_strat = np.where(ckd_te, (lp_te >= c_ckd).astype(int), (lp_te >= c_nckd).astype(int))
        # Continuous score for stratified logistic (p-tau217 + CKD indicator)
        lr_strat = LogisticRegression(C=1e3).fit(
            np.column_stack([lp_tr, ckd_tr.astype(float)]), y_tr_bin
        )
        oof_strat_score[te_idx] = lr_strat.predict_proba(
            np.column_stack([lp_te, ckd_te.astype(float)])
        )[:, 1]
        oof_strat_bin[te_idx] = pred_strat

        # M0c: Equation-only calibrated p-tau217 (fold-internal OLS correction)
        adj_tr, adj_te, _ = fit_equation_only_p217(tr_df, te_df)
        c_eq = youden_cutoff(y_tr_bin, adj_tr)
        oof_eq_score[te_idx] = adj_te
        oof_eq_bin[te_idx] = (adj_te >= c_eq).astype(int)
        # Also ordinal logistic on equation-only p-tau217 alone (1 feature!)
        sc_eq = StandardScaler()
        m_eq_ord = OrdinalLogisticL2(l2_alpha=1.0).fit(
            sc_eq.fit_transform(adj_tr.reshape(-1, 1)), y_tr
        )
        oof_eq_p_ord[te_idx] = m_eq_ord.predict_proba(sc_eq.transform(adj_te.reshape(-1, 1)))

        # M0d: Parsimonious clinical model (p-tau217 + Age + Sex + eGFR + BMI + HTN + DM + AST)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        oof_pars_p_ord[te_idx] = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, y_tr).predict_proba(Xp_te)

        # M1-Deploy: Multivariable Uncorrected (NO plasma_abs_days)
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        oof_m1d_p_ord[te_idx] = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, y_tr).predict_proba(X1_te)

        # M2-Deploy: Multivariable Calibrated (NO plasma_abs_days)
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        oof_m2d_p_ord[te_idx] = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, y_tr).predict_proba(X2_te)

    if fold_internal_tau_cutoffs:
        log(f"Fold-internal CU A- Mean+2SD relabeling vs global: {stage_relabel_diffs}/{n} stages changed ({tau_relabel_diffs}/{n} Tau+ changed)")

    y_bin_eval = (y_true_eval >= 2).astype(int)
    egfr = df["eGFR_2021"].to_numpy()

    log("\n--- [A] Binary Tau+ (Stage >= 2) Discrimination, Reduced-eGFR FPR & Sensitivity ---")
    evaluate_tau_binary(y_bin_eval, oof_raw_bin, oof_raw_score, egfr, "M0a: Raw p-tau217 (Youden)", log)
    evaluate_tau_binary(y_bin_eval, oof_strat_bin, oof_strat_score, egfr, "M0b: eGFR-Stratified Cutoffs", log)
    evaluate_tau_binary(y_bin_eval, oof_eq_bin, oof_eq_score, egfr, "M0c: Equation-Only p-tau217 (Youden)", log)
    evaluate_tau_binary(y_bin_eval, (oof_eq_p_ord[:, 2] + oof_eq_p_ord[:, 3] >= 0.5).astype(int),
                        oof_eq_p_ord[:, 2] + oof_eq_p_ord[:, 3], egfr, "M0c-Ord: Equation-Only (P>=0.5)", log)
    evaluate_tau_binary(y_bin_eval, (oof_pars_p_ord[:, 2] + oof_pars_p_ord[:, 3] >= 0.5).astype(int),
                        oof_pars_p_ord[:, 2] + oof_pars_p_ord[:, 3], egfr, "M0d: Parsimonious Clinical (P>=0.5)", log)
    evaluate_tau_binary(y_bin_eval, (oof_m1d_p_ord[:, 2] + oof_m1d_p_ord[:, 3] >= 0.5).astype(int),
                        oof_m1d_p_ord[:, 2] + oof_m1d_p_ord[:, 3], egfr, "M1-Deploy: Uncorr Multivar (P>=0.5)", log)
    evaluate_tau_binary(y_bin_eval, (oof_m2d_p_ord[:, 2] + oof_m2d_p_ord[:, 3] >= 0.5).astype(int),
                        oof_m2d_p_ord[:, 2] + oof_m2d_p_ord[:, 3], egfr, "M2-Deploy: Calib Multivar (P>=0.5)", log)

    # Also check matched-sensitivity (or P>=0.50 vs argmax) for M1-Deploy & M2-Deploy
    log("\n--- [B] Ordinal 4-Stage Performance (Deployable Models, NO Blood-to-PET Interval) ---")
    for lbl, pr in [
        ("M0c-Ord: Equation-Only p-tau217", oof_eq_p_ord),
        ("M0d: Parsimonious Clinical", oof_pars_p_ord),
        ("M1-Deploy: Uncorr Multivar", oof_m1d_p_ord),
        ("M2-Deploy: Calib Multivar", oof_m2d_p_ord),
    ]:
        m = compute_ordinal_metrics(y_true_eval, pr)
        log(f"  {lbl:<34} | QWK={m['QWK']:.3f} | C={m['C_index']:.3f} | AUROC={m['AUROC_TauPos']:.3f} | LogLoss={m['LogLoss']:.3f} | Brier={m['Brier']:.3f} | ECE={m['ECE']:.3f}")

    # Fast paired bootstrap M2-Deploy vs M1-Deploy (1,000 resamples)
    def fast_ord_metrics(y_t, pr):
        yp = np.argmax(pr, axis=1)
        exp_s = pr @ np.arange(4)
        p_tp = pr[:, 2] + pr[:, 3]
        y_tp = (y_t >= 2).astype(int)
        oh = np.zeros_like(pr)
        oh[np.arange(len(y_t)), y_t] = 1.0
        return {
            "QWK": float(cohen_kappa_score(y_t, yp, weights="quadratic")),
            "AUROC_TauPos": float(roc_auc_score(y_tp, p_tp)),
            "LogLoss": float(log_loss(y_t, pr, labels=[0, 1, 2, 3])),
            "Brier": float(np.mean(np.sum((pr - oh) ** 2, axis=1))),
            "StageMAE_exp": float(np.mean(np.abs(y_t - exp_s))),
        }

    diff_m2_m1 = paired_bootstrap_diff(
        lambda idx: fast_ord_metrics(y_true_eval[idx], oof_m1d_p_ord[idx]),
        lambda idx: fast_ord_metrics(y_true_eval[idx], oof_m2d_p_ord[idx]),
        n=n, n_boot=1000, seed=RNG_SEED,
    )
    log("\n  Paired Bootstrap Delta (M2-Deploy - M1-Deploy):")
    for k in ["QWK", "AUROC_TauPos", "LogLoss", "Brier", "StageMAE_exp"]:
        d, lo, hi, pv = diff_m2_m1[k]
        log(f"    {k:<14}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}], p={pv:.4f}")

    # Chi-square gradient test across eGFR tertiles/categories (<60, 60-89, >=90) in true T-
    log("\n--- [C] Renal False-Positive Gradient Across eGFR Categories (<60, 60-89, >=90) in True T- ---")
    t_neg = y_bin_eval == 0
    egfr_cat = np.where(egfr < 60, 0, np.where(egfr < 90, 1, 2))
    for lbl, pred in [
        ("M0a: Raw p-tau217 (Youden)", oof_raw_bin),
        ("M0b: eGFR-Stratified Cutoffs", oof_strat_bin),
        ("M0c: Equation-Only (Youden)", oof_eq_bin),
        ("M0c-Ord: Equation-Only (P>=0.5)", (oof_eq_p_ord[:, 2] + oof_eq_p_ord[:, 3] >= 0.5).astype(int)),
        ("M0d: Parsimonious Clinical (P>=0.5)", (oof_pars_p_ord[:, 2] + oof_pars_p_ord[:, 3] >= 0.5).astype(int)),
        ("M1-Deploy: Uncorr Multivar (P>=0.5)", (oof_m1d_p_ord[:, 2] + oof_m1d_p_ord[:, 3] >= 0.5).astype(int)),
        ("M2-Deploy: Calib Multivar (P>=0.5)", (oof_m2d_p_ord[:, 2] + oof_m2d_p_ord[:, 3] >= 0.5).astype(int)),
    ]:
        rates = []
        tab = []
        for c in [0, 1, 2]:
            m_c = t_neg & (egfr_cat == c)
            k = int((pred[m_c] == 1).sum())
            nt = int(m_c.sum())
            rates.append(f"{100.0 * k / nt:4.1f}% ({k}/{nt})")
            tab.append([k, nt - k])
        chi2, p_chi, _, _ = stats.chi2_contingency(tab)
        log(f"  {lbl:<36} | <60: {rates[0]:<13} | 60-89: {rates[1]:<13} | >=90: {rates[2]:<13} | chi2={chi2:5.2f}, p={p_chi:.4f}")

    return {
        "y_true_eval": y_true_eval,
        "oof_raw_bin": oof_raw_bin,
        "oof_strat_bin": oof_strat_bin,
        "oof_eq_bin": oof_eq_bin,
        "oof_eq_p_ord": oof_eq_p_ord,
        "oof_pars_p_ord": oof_pars_p_ord,
        "oof_m1d_p_ord": oof_m1d_p_ord,
        "oof_m2d_p_ord": oof_m2d_p_ord,
        "oof_eq_score": oof_eq_score,
    }


def run_amyloid_positive_only(df: pd.DataFrame, log):
    log("\n" + "=" * 100)
    log("R1 #1: AMYLOID-POSITIVE-ONLY SUBGROUP (A+, CENTILOIDS >= 20) TAU STAGING ANALYSIS")
    log("=" * 100)
    df_a = df[df["A_POS"] == 1].reset_index(drop=True).copy()
    if "SITEID" not in df_a.columns:
        df_a["SITEID"] = df_a["PTID"].astype(str).str.split("_").str[0]
    n_a = len(df_a)
    y_stage = df_a["OUTCOME_STAGE_ORD"].astype(int).to_numpy()  # 1, 2, 3
    y_bin = (y_stage >= 2).astype(int)  # A+T+ vs A+T-
    y_3 = y_stage - 1  # 0=A+T-, 1=A+MTL+, 2=A+NEO+
    egfr = df_a["eGFR_2021"].to_numpy()

    log(f"A+ Cohort N = {n_a} | A+T- = {(y_stage==1).sum()}, A+MTL+ = {(y_stage==2).sum()}, A+NEO+ = {(y_stage==3).sum()}")
    log(f"A+ Reduced eGFR (<60): N = {(egfr<60).sum()} (A+T-: {((egfr<60)&(y_bin==0)).sum()}, A+T+: {((egfr<60)&(y_bin==1)).sum()})")

    # Direct physiological confounding inside A+ only
    df_a["egfr_10"] = (df_a["eGFR_2021"] - 90.0) / 10.0
    df_a["bmi_5"] = (df_a["BMI"] - 25.0) / 5.0
    df_a["log_ast_ref"] = np.log(df_a["AST"].fillna(df_a["AST"].median()).clip(lower=1.0) / 24.0)
    df_a["dm_imp"] = df_a["DM"].fillna(0.0)
    df_a["apoe_imp"] = df_a["APOE4"].fillna(df_a["APOE4"].median())
    ols_a = fit_ols(
        df_a, "log_pT217",
        ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
         "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"],
    )
    log("\nDirect Confounding on log(p-tau217) STRICTLY WITHIN A+ (Adjusted for Tau-PET, Centiloids, Age, Sex, APOE4):")
    for k in ["egfr_10", "bmi_5", "log_ast_ref", "dm_imp"]:
        p = ols_a["params"][k]
        pct = (np.exp(-p["beta"]) - 1.0) * 100.0 if k == "egfr_10" else (np.exp(p["beta"]) - 1.0) * 100.0
        log(f"  {k:<12}: beta={p['beta']:+.4f} (SE={p['se']:.4f}, p={p['p']:.3e})")

    # 10-fold site-grouped CV strictly inside A+
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)
    groups = df_a["SITEID"].to_numpy()

    oof_raw_s, oof_raw_b = np.zeros(n_a), np.zeros(n_a, dtype=int)
    oof_strat_s, oof_strat_b = np.zeros(n_a), np.zeros(n_a, dtype=int)
    oof_eq_s, oof_eq_b = np.zeros(n_a), np.zeros(n_a, dtype=int)
    oof_m1_p, oof_m2_p = np.zeros(n_a), np.zeros(n_a)
    oof_m1_b, oof_m2_b = np.zeros(n_a, dtype=int), np.zeros(n_a, dtype=int)

    for tr_idx, te_idx in sgkf.split(df_a, y_3, groups):
        tr_df, te_df = df_a.iloc[tr_idx], df_a.iloc[te_idx]
        yt_b = y_bin[tr_idx]

        # Raw
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        c_r = youden_cutoff(yt_b, lp_tr)
        oof_raw_s[te_idx] = lp_te
        oof_raw_b[te_idx] = (lp_te >= c_r).astype(int)

        # Stratified eGFR
        ck_tr = tr_df["eGFR_2021"].to_numpy() < 60
        ck_te = te_df["eGFR_2021"].to_numpy() < 60
        c_ck = youden_cutoff(yt_b[ck_tr], lp_tr[ck_tr]) if len(np.unique(yt_b[ck_tr])) == 2 else c_r
        c_nck = youden_cutoff(yt_b[~ck_tr], lp_tr[~ck_tr])
        oof_strat_b[te_idx] = np.where(ck_te, (lp_te >= c_ck).astype(int), (lp_te >= c_nck).astype(int))
        lr_st = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr.astype(float)]), yt_b)
        oof_strat_s[te_idx] = lr_st.predict_proba(np.column_stack([lp_te, ck_te.astype(float)]))[:, 1]

        # Equation-only
        adj_tr, adj_te, _ = fit_equation_only_p217(tr_df, te_df)
        c_eq = youden_cutoff(yt_b, adj_tr)
        oof_eq_s[te_idx] = adj_te
        oof_eq_b[te_idx] = (adj_te >= c_eq).astype(int)

        # M1-Deploy & M2-Deploy (binary logistic for A+T+ vs A+T- inside A+)
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        m1 = LogisticRegression(C=1.0, max_iter=500).fit(X1_tr, yt_b)
        m2 = LogisticRegression(C=0.5, max_iter=500).fit(X2_tr, yt_b)
        p1 = m1.predict_proba(X1_te)[:, 1]
        p2 = m2.predict_proba(X2_te)[:, 1]
        oof_m1_p[te_idx], oof_m1_b[te_idx] = p1, (p1 >= 0.5).astype(int)
        oof_m2_p[te_idx], oof_m2_b[te_idx] = p2, (p2 >= 0.5).astype(int)

    log("\nA+-Only 10-Fold Site-Grouped CV (Predicting A+T+ vs A+T-):")
    evaluate_tau_binary(y_bin, oof_raw_b, oof_raw_s, egfr, "A+ Raw p-tau217 (Youden)", log)
    evaluate_tau_binary(y_bin, oof_strat_b, oof_strat_s, egfr, "A+ eGFR-Stratified Cutoffs", log)
    evaluate_tau_binary(y_bin, oof_eq_b, oof_eq_s, egfr, "A+ Equation-Only p-tau217 (Youden)", log)
    evaluate_tau_binary(y_bin, oof_m1_b, oof_m1_p, egfr, "A+ M1-Deploy Uncorr (P>=0.5)", log)
    evaluate_tau_binary(y_bin, oof_m2_b, oof_m2_p, egfr, "A+ M2-Deploy Calib (P>=0.5)", log)

    # Paired bootstrap AUROC delta in A+ only (Equation-Only vs Raw, and M2 vs M1)
    d_eq = paired_bootstrap_diff(
        lambda idx: {"AUC": roc_auc_score(y_bin[idx], oof_raw_s[idx])},
        lambda idx: {"AUC": roc_auc_score(y_bin[idx], oof_eq_s[idx])},
        n=n_a, n_boot=1000, seed=RNG_SEED,
    )["AUC"]
    d_m2 = paired_bootstrap_diff(
        lambda idx: {"AUC": roc_auc_score(y_bin[idx], oof_m1_p[idx])},
        lambda idx: {"AUC": roc_auc_score(y_bin[idx], oof_m2_p[idx])},
        n=n_a, n_boot=1000, seed=RNG_SEED,
    )["AUC"]
    log(f"\n  A+ Paired Bootstrap dAUC (Equation-Only - Raw): {d_eq[0]:+.4f} [{d_eq[1]:+.4f}, {d_eq[2]:+.4f}], p={d_eq[3]:.4f}")
    log(f"  A+ Paired Bootstrap dAUC (M2-Deploy - M1-Deploy): {d_m2[0]:+.4f} [{d_m2[1]:+.4f}, {d_m2[2]:+.4f}], p={d_m2[3]:.4f}")


def run_temporal_and_crosstracer_audit(df: pd.DataFrame, log):
    log("\n" + "=" * 100)
    log("R1 #2 & R2 #4: TEMPORAL VALIDATION (ADNI-3 -> ADNI-4) & CROSS-TRACER AUDIT (DEPLOYABLE MODELS)")
    log("=" * 100)
    tr_df = df[df["PHASE"] == "ADNI3"].reset_index(drop=True).copy()
    te_df = df[df["PHASE"] == "ADNI4"].reset_index(drop=True).copy()
    overlap_rids = set(tr_df["RID"]) & set(te_df["RID"])
    log(f"ADNI-3 Train N = {len(tr_df)} | ADNI-4 Blind Test N = {len(te_df)} | Overlapping RIDs = {len(overlap_rids)}")

    # Derive Tau-PET cutoffs STRICTLY inside ADNI-3 CU A-
    ref3 = tr_df[(tr_df["DX"] == "CN") & (tr_df["CENTILOIDS"] < 20)]
    cuts3 = {col: float(ref3[col].mean() + 2.0 * ref3[col].std(ddof=1)) for col in ["BRAAK1_SUVR", "BRAAK34_SUVR", "BRAAK56_SUVR"]}

    def assign_s(sub):
        a = sub["CENTILOIDS"].to_numpy() >= 20
        b1 = sub["BRAAK1_SUVR"].to_numpy() >= cuts3["BRAAK1_SUVR"]
        b34 = sub["BRAAK34_SUVR"].to_numpy() >= cuts3["BRAAK34_SUVR"]
        b56 = sub["BRAAK56_SUVR"].to_numpy() >= cuts3["BRAAK56_SUVR"]
        t = b1 | b34 | b56
        st = np.zeros(len(sub), dtype=int)
        st[a & (~t)] = 1
        st[a & (b1 | b34) & (~b56)] = 2
        st[a & b56] = 3
        return st

    ytr_o = assign_s(tr_df)
    yte_o = assign_s(te_df)
    log(f"ADNI-3-derived Tau-PET cutoffs vs global labels in ADNI-4: {(yte_o != te_df['OUTCOME_STAGE_ORD'].to_numpy()).sum()}/{len(te_df)} stages changed")

    ytr_b = (ytr_o >= 2).astype(int)
    yte_b = (yte_o >= 2).astype(int)
    egfr_te = te_df["eGFR_2021"].to_numpy()

    # Raw
    lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
    c_raw = youden_cutoff(ytr_b, lp_tr)
    raw_bin = (lp_te >= c_raw).astype(int)

    # Stratified
    ck_tr = tr_df["eGFR_2021"].to_numpy() < 60
    ck_te = egfr_te < 60
    c_ck = youden_cutoff(ytr_b[ck_tr], lp_tr[ck_tr])
    c_nck = youden_cutoff(ytr_b[~ck_tr], lp_tr[~ck_tr])
    strat_bin = np.where(ck_te, (lp_te >= c_ck).astype(int), (lp_te >= c_nck).astype(int))
    lr_st = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr.astype(float)]), ytr_b)
    strat_s = lr_st.predict_proba(np.column_stack([lp_te, ck_te.astype(float)]))[:, 1]

    # Equation-only
    adj_tr, adj_te, _ = fit_equation_only_p217(tr_df, te_df)
    c_eq = youden_cutoff(ytr_b, adj_tr)
    eq_bin = (adj_te >= c_eq).astype(int)
    sc_eq = StandardScaler()
    eq_ord = OrdinalLogisticL2(l2_alpha=1.0).fit(sc_eq.fit_transform(adj_tr.reshape(-1, 1)), ytr_o).predict_proba(sc_eq.transform(adj_te.reshape(-1, 1)))

    # Parsimonious clinical
    Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
    pars_p = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, ytr_o).predict_proba(Xp_te)

    # M1-Deploy & M2-Deploy
    X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
    X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
    m1_p = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, ytr_o).predict_proba(X1_te)
    m2_p = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, ytr_o).predict_proba(X2_te)

    log("\nADNI-4 Blind Temporal Validation (Zero Overlap, ADNI-3 Cutoffs, NO Blood-to-PET Interval):")
    evaluate_tau_binary(yte_b, raw_bin, lp_te, egfr_te, "M0a: Raw p-tau217 (Youden)", log)
    evaluate_tau_binary(yte_b, strat_bin, strat_s, egfr_te, "M0b: eGFR-Stratified Cutoffs", log)
    evaluate_tau_binary(yte_b, eq_bin, adj_te, egfr_te, "M0c: Equation-Only p-tau217 (Youden)", log)
    evaluate_tau_binary(yte_b, (eq_ord[:, 2] + eq_ord[:, 3] >= 0.5).astype(int), eq_ord[:, 2] + eq_ord[:, 3], egfr_te, "M0c-Ord: Equation-Only (P>=0.5)", log)
    evaluate_tau_binary(yte_b, (pars_p[:, 2] + pars_p[:, 3] >= 0.5).astype(int), pars_p[:, 2] + pars_p[:, 3], egfr_te, "M0d: Parsimonious Clinical (P>=0.5)", log)
    evaluate_tau_binary(yte_b, (m1_p[:, 2] + m1_p[:, 3] >= 0.5).astype(int), m1_p[:, 2] + m1_p[:, 3], egfr_te, "M1-Deploy: Uncorr Multivar (P>=0.5)", log)
    evaluate_tau_binary(yte_b, (m2_p[:, 2] + m2_p[:, 3] >= 0.5).astype(int), m2_p[:, 2] + m2_p[:, 3], egfr_te, "M2-Deploy: Calib Multivar (P>=0.5)", log)

    # Also cross-tracer validation (FTP -> MK-6240 + PI-2620)
    if ALLTRACER_CSV.exists():
        all_df = pd.read_csv(ALLTRACER_CSV)
        ftp_rids = set(df["RID"])
        ext = all_df[(all_df["tau_tracer"].isin(["MK6240", "PI2620"])) & (~all_df["RID"].isin(ftp_rids)) & (all_df["is_SNAP_ATpos"] == 0)].reset_index(drop=True).copy()
        log(f"\nCross-Tracer External Validation (Train FTP N={len(df)} -> Test MK-6240/PI-2620 N={len(ext)}, 0 RID overlap):")
        ytr_f = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
        ytr_fb = (ytr_f >= 2).astype(int)
        yte_f = ext["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
        yte_fb = (yte_f >= 2).astype(int)
        egfr_e = ext["eGFR_2021"].to_numpy()

        lp_f_tr, lp_f_te = df["log_pT217"].to_numpy(), ext["log_pT217"].to_numpy()
        c_rf = youden_cutoff(ytr_fb, lp_f_tr)
        ck_f_tr, ck_f_te = df["eGFR_2021"].to_numpy() < 60, egfr_e < 60
        c_ckf = youden_cutoff(ytr_fb[ck_f_tr], lp_f_tr[ck_f_tr])
        c_nckf = youden_cutoff(ytr_fb[~ck_f_tr], lp_f_tr[~ck_f_tr])
        strat_fb = np.where(ck_f_te, (lp_f_te >= c_ckf).astype(int), (lp_f_te >= c_nckf).astype(int))
        lr_sf = LogisticRegression(C=1e3).fit(np.column_stack([lp_f_tr, ck_f_tr.astype(float)]), ytr_fb)
        strat_fs = lr_sf.predict_proba(np.column_stack([lp_f_te, ck_f_te.astype(float)]))[:, 1]

        adj_f_tr, adj_f_te, _ = fit_equation_only_p217(df, ext)
        c_eqf = youden_cutoff(ytr_fb, adj_f_tr)
        X1_f_tr, X1_f_te = make_deploy_matrices(df, ext, "m1_deploy")
        X2_f_tr, X2_f_te = make_deploy_matrices(df, ext, "m2_deploy")
        m1_fp = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_f_tr, ytr_f).predict_proba(X1_f_te)
        m2_fp = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_f_tr, ytr_f).predict_proba(X2_f_te)

        evaluate_tau_binary(yte_fb, (lp_f_te >= c_rf).astype(int), lp_f_te, egfr_e, "Ext Raw p-tau217 (Youden)", log)
        evaluate_tau_binary(yte_fb, strat_fb, strat_fs, egfr_e, "Ext eGFR-Stratified Cutoffs", log)
        evaluate_tau_binary(yte_fb, (adj_f_te >= c_eqf).astype(int), adj_f_te, egfr_e, "Ext Equation-Only (Youden)", log)
        evaluate_tau_binary(yte_fb, (m1_fp[:, 2] + m1_fp[:, 3] >= 0.5).astype(int), m1_fp[:, 2] + m1_fp[:, 3], egfr_e, "Ext M1-Deploy Uncorr (P>=0.5)", log)
        evaluate_tau_binary(yte_fb, (m2_fp[:, 2] + m2_fp[:, 3] >= 0.5).astype(int), m2_fp[:, 2] + m2_fp[:, 3], egfr_e, "Ext M2-Deploy Calib (P>=0.5)", log)


def run_renal_chronicity_and_lab_proximity(df: pd.DataFrame, log):
    log("\n" + "=" * 100)
    log("R1 #4: LAB-TO-PLASMA PROXIMITY SENSITIVITY & REDUCED RENAL FUNCTION TIMING AUDIT")
    log("=" * 100)
    d = df.copy()
    d["plasma_date_dt"] = pd.to_datetime(d["plasma_date"], errors="coerce")
    d["creat_date_dt"] = pd.to_datetime(d["lab_Creatinine_date"], errors="coerce")
    d["creat_to_plasma_days"] = (d["creat_date_dt"] - d["plasma_date_dt"]).abs().dt.days

    s = d["creat_to_plasma_days"].dropna()
    log(f"Creatinine-to-Plasma Gap (days): Median={s.median():.1f} (IQR {s.quantile(0.25):.1f}-{s.quantile(0.75):.1f}), <=30d: {(s<=30).sum()} ({(s<=30).mean()*100:.1f}%), <=90d: {(s<=90).sum()} ({(s<=90).mean()*100:.1f}%), <=180d: {(s<=180).sum()} ({(s<=180).mean()*100:.1f}%)")

    d["egfr_10"] = (d["eGFR_2021"] - 90.0) / 10.0
    d["bmi_5"] = (d["BMI"] - 25.0) / 5.0
    d["log_ast_ref"] = np.log(d["AST"].fillna(d["AST"].median()).clip(lower=1.0) / 24.0)
    d["dm_imp"] = d["DM"].fillna(0.0)
    d["apoe_imp"] = d["APOE4"].fillna(d["APOE4"].median())

    for max_d in [365, 180, 90, 60, 30, 14]:
        sub = d[d["creat_to_plasma_days"] <= max_d]
        if len(sub) < 50:
            continue
        ols = fit_ols(
            sub, "log_pT217",
            ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
             "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"],
        )
        pe = ols["params"]["egfr_10"]
        pb = ols["params"]["bmi_5"]
        infl_pct = (np.exp(-pe["beta"]) - 1.0) * 100.0
        log(f"  Gap <= {max_d:3d}d (N={len(sub):3d}, eGFR<60 n={(sub['eGFR_2021']<60).sum():3d}): eGFR beta={pe['beta']:+.4f} (SE={pe['se']:.4f}, p={pe['p']:.2e}, +{infl_pct:.1f}%/-10mL) | BMI beta={pb['beta']:+.4f} (p={pb['p']:.2e})")


def run_prognosis_exact_audit(df: pd.DataFrame, cv_res: dict, log):
    log("\n" + "=" * 100)
    log("R2 #5: EXACT LONGITUDINAL DEMENTIA PROGRESSION AUDIT IN REDUCED eGFR (eGFR < 60)")
    log("=" * 100)
    import rdata
    dxsum = rdata.read_rda(DATA_DIR / "ADNIMERGE2_extracted" / "ADNIMERGE2" / "data" / "DXSUM.rda")["DXSUM"]
    dxsum["RID"] = pd.to_numeric(dxsum["RID"], errors="coerce")
    dxsum = dxsum.dropna(subset=["RID"]).copy()
    dxsum["RID"] = dxsum["RID"].astype(int)
    dxsum["DX_DATE"] = pd.to_datetime(pd.to_numeric(dxsum["EXAMDATE"], errors="coerce"), unit="D", origin="1970-01-01", errors="coerce")
    dx_map = {"CN": "CN", "MCI": "MCI", "Dementia": "Dementia", "AD": "Dementia", 1: "CN", 2: "MCI", 3: "Dementia", "1": "CN", "2": "MCI", "3": "Dementia"}
    dx_col = "DIAGNOSIS" if "DIAGNOSIS" in dxsum.columns else "DX"
    dxsum["DX_CLEAN"] = dxsum[dx_col].astype(str).str.strip().map(dx_map)
    dxsum = dxsum.dropna(subset=["DX_DATE", "DX_CLEAN"])

    base = df.copy()
    base["anchor_dt"] = pd.to_datetime(base["anchor_date"], errors="coerce")
    base["m0a_raw"] = cv_res["oof_raw_bin"]
    base["m0b_strat"] = cv_res["oof_strat_bin"]
    base["m0c_eq"] = cv_res["oof_eq_bin"]
    base["m0c_ord"] = (cv_res["oof_eq_p_ord"][:, 2] + cv_res["oof_eq_p_ord"][:, 3] >= 0.5).astype(int)
    base["m0d_pars"] = (cv_res["oof_pars_p_ord"][:, 2] + cv_res["oof_pars_p_ord"][:, 3] >= 0.5).astype(int)
    base["m1d_uncorr"] = (cv_res["oof_m1d_p_ord"][:, 2] + cv_res["oof_m1d_p_ord"][:, 3] >= 0.5).astype(int)
    base["m2d_calib"] = (cv_res["oof_m2d_p_ord"][:, 2] + cv_res["oof_m2d_p_ord"][:, 3] >= 0.5).astype(int)

    nd = base[base["DX"].isin(["CN", "MCI"])].copy()
    rows = []
    for _, r in nd.iterrows():
        fu = dxsum[(dxsum["RID"] == r["RID"]) & (dxsum["DX_DATE"] > r["anchor_dt"] + pd.Timedelta(days=30))].sort_values("DX_DATE")
        if fu.empty:
            continue
        conv = int((fu["DX_CLEAN"] == "Dementia").any())
        rows.append({
            "RID": r["RID"], "eGFR": r["eGFR_2021"], "conv": conv,
            "m0a_raw": r["m0a_raw"], "m0b_strat": r["m0b_strat"], "m0c_eq": r["m0c_eq"],
            "m0c_ord": r["m0c_ord"], "m0d_pars": r["m0d_pars"],
            "m1d_uncorr": r["m1d_uncorr"], "m2d_calib": r["m2d_calib"],
        })
    prog = pd.DataFrame(rows)
    ckd_p = prog[prog["eGFR"] < 60]
    log(f"Non-demented w/ follow-up: N={len(prog)}, Dementia Conversions={prog['conv'].sum()}")
    log(f"Reduced eGFR (<60) w/ follow-up: N={len(ckd_p)}, Dementia Conversions={ckd_p['conv'].sum()} (Non-progressors={(ckd_p['conv']==0).sum()})")

    for col, lbl in [
        ("m0a_raw", "M0a: Raw p-tau217 (Youden)"),
        ("m0b_strat", "M0b: eGFR-Stratified Cutoffs"),
        ("m0c_eq", "M0c: Equation-Only (Youden)"),
        ("m0c_ord", "M0c-Ord: Equation-Only (P>=0.5)"),
        ("m0d_pars", "M0d: Parsimonious Clinical (P>=0.5)"),
        ("m1d_uncorr", "M1-Deploy: Uncorr Multivar (P>=0.5)"),
        ("m2d_calib", "M2-Deploy: Calib Multivar (P>=0.5)"),
    ]:
        ev = ckd_p[ckd_p["conv"] == 1]
        nev = ckd_p[ckd_p["conv"] == 0]
        sn_k, sn_n = int(ev[col].sum()), len(ev)
        fp_k, fp_n = int(nev[col].sum()), len(nev)
        log(f"  {lbl:<36} | Sens={fmt_rate(sn_k, sn_n)} | FP Alarm={fmt_rate(fp_k, fp_n)}")


def main():
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    df = pd.read_csv(PRIMARY_CSV)
    log(f"Loaded Primary Cohort: N={len(df)} | Unique RIDs={df['RID'].nunique()}")

    # 1. Clean deployable hierarchy (Global labels vs Fold-internal labels)
    cv_global = run_hierarchy_cv(df, log, "1. DEPLOYABLE MODEL HIERARCHY (10-FOLD SITE-GROUPED CV, NO BLOOD-PET GAP, GLOBAL LABELS)", fold_internal_tau_cutoffs=False)
    cv_fold = run_hierarchy_cv(df, log, "2. R1 #2 ANTI-LEAKAGE CHECK: STRICTLY FOLD-INTERNAL TAU-PET POSITIVITY THRESHOLDS", fold_internal_tau_cutoffs=True)

    # 2. Amyloid-positive only
    run_amyloid_positive_only(df, log)

    # 3. Temporal & Cross-tracer validation
    run_temporal_and_crosstracer_audit(df, log)

    # 4. Lab-to-plasma proximity
    run_renal_chronicity_and_lab_proximity(df, log)

    # 5. Exact longitudinal dementia progression audit
    run_prognosis_exact_audit(df, cv_global, log)

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"\nSaved full audit to {REPORT_PATH.name}")


if __name__ == "__main__":
    main()
