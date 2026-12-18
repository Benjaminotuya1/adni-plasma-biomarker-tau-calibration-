#!/usr/bin/env python3
"""
Step 8: Matched-Sensitivity (85% and 90% Overall Sensitivity) Head-to-Head Comparison
Including FDA-Cleared Lumipulse Plasma p-tau217/AB42 Ratio + Mechanistic Peptide Panel Audit.
Strictly zero-leakage:
  - Fold-internal CU A- Mean + 2 SD tau-PET thresholds in 10-fold site-grouped CV
  - ADNI-3-only CU A- Mean + 2 SD tau-PET thresholds in ADNI-3 -> ADNI-4 temporal validation
  - NO blood-to-PET interval (plasma_abs_days) in any deployable model
  - Exact n/N and Wilson 95% CIs for BOTH FPR and Sensitivity in eGFR < 60
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from step1_build_master_and_drift import fit_ols
from step2_modeling_and_calibration import OrdinalLogisticL2, paired_bootstrap_diff, youden_cutoff
from step7_reviewer_upgrades import (
    fit_equation_only_p217,
    fmt_rate,
    make_deploy_matrices,
    wilson_ci,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
PRIMARY_CSV = DATA_DIR / "adni_tau_calibration_primary_ftp180.csv"
ALLTRACER_CSV = DATA_DIR / "adni_tau_calibration_sens_alltracers180.csv"
REPORT_PATH = ROOT_DIR / "step8_matched_sens_and_ratio_results.txt"
OUT_JSON = ROOT_DIR / "step8_summary_metrics.json"

RNG_SEED = 42


def fixed_sens_cutoff(y_bin: np.ndarray, score: np.ndarray, target_sens: float = 0.85) -> float:
    """Find highest score threshold achieving >= target_sens on training fold."""
    fpr, tpr, thresh = roc_curve(y_bin, score)
    valid = np.where(tpr >= target_sens)[0]
    if len(valid) == 0:
        return float(np.min(score))
    # First index where tpr >= target_sens has the highest threshold (lowest FPR)
    return float(thresh[valid[0]])


def eval_models_at_target_sens(y_true_bin, scores_dict, egfr_arr, pred_bins_dict, title, log):
    log(f"\n--- {title} ---")
    t_neg = y_true_bin == 0
    t_pos = y_true_bin == 1
    ckd = egfr_arr < 60
    egfr_cat = np.where(egfr_arr < 60, 0, np.where(egfr_arr < 90, 1, 2))
    rows = []
    for name, pred_bin in pred_bins_dict.items():
        sc = scores_dict[name]
        auc = roc_auc_score(y_true_bin, sc)
        ov_fp_k, ov_fp_n = int((pred_bin[t_neg] == 1).sum()), int(t_neg.sum())
        ov_sn_k, ov_sn_n = int((pred_bin[t_pos] == 1).sum()), int(t_pos.sum())
        ck_fp_k, ck_fp_n = int((pred_bin[t_neg & ckd] == 1).sum()), int((t_neg & ckd).sum())
        ck_sn_k, ck_sn_n = int((pred_bin[t_pos & ckd] == 1).sum()), int((t_pos & ckd).sum())
        tab = []
        for c in [0, 1, 2]:
            mc = t_neg & (egfr_cat == c)
            k = int((pred_bin[mc] == 1).sum())
            nt = int(mc.sum())
            tab.append([k, nt - k])
        try:
            chi2, p_chi, _, _ = stats.chi2_contingency(tab)
        except Exception:
            chi2, p_chi = np.nan, np.nan
        log(
            f"  {name:<30} | AUC={auc:.3f} | OvSens={100*ov_sn_k/ov_sn_n:4.1f}% OvFPR={100*ov_fp_k/ov_fp_n:4.1f}% | "
            f"eGFR<60 FPR={fmt_rate(ck_fp_k, ck_fp_n)} | Sens={fmt_rate(ck_sn_k, ck_sn_n)} | chi2={chi2:5.2f} (p={p_chi:.4f})"
        )
        rows.append({
            "model": name, "auc": auc,
            "ov_sens": 100 * ov_sn_k / ov_sn_n, "ov_fpr": 100 * ov_fp_k / ov_fp_n,
            "ckd_fpr_k": ck_fp_k, "ckd_fpr_n": ck_fp_n, "ckd_fpr_ci": wilson_ci(ck_fp_k, ck_fp_n),
            "ckd_sens_k": ck_sn_k, "ckd_sens_n": ck_sn_n, "ckd_sens_ci": wilson_ci(ck_sn_k, ck_sn_n),
            "chi2": chi2, "p_chi": p_chi,
        })
    return rows


def main():
    import json
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    df = pd.read_csv(PRIMARY_CSV)
    df["SITEID"] = df["PTID"].astype(str).str.split("_").str[0]
    df["log_pT217_AB42"] = np.where(df["pT217_AB42_F"] > 0, np.log(df["pT217_AB42_F"]), np.nan)
    df["log_AB42"] = np.where(df["AB42_F"] > 0, np.log(df["AB42_F"]), np.nan)
    df["log_AB40"] = np.where(df["AB40_F"] > 0, np.log(df["AB40_F"]), np.nan)
    df["log_AB42_AB40"] = np.where(df["AB42_AB40_F"] > 0, np.log(df["AB42_AB40_F"]), np.nan)

    # =========================================================================
    # 1. MECHANISTIC PEPTIDE PANEL BIAS DECOMPOSITION (FOR FIG 1 & TABLE 2)
    # =========================================================================
    log("=" * 100)
    log("1. MECHANISTIC BIAS DECOMPOSITION ACROSS PLASMA BIOMARKERS (ADJUSTED FOR TAU-PET, CL, AGE, SEX, APOE4)")
    log("=" * 100)
    d = df.copy()
    for c in ["eGFR_2021", "BMI", "log_AST", "log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau"]:
        d[f"z_{c}"] = (d[c] - d[c].mean()) / d[c].std(ddof=1)
    d["apoe_imp"] = d["APOE4"].fillna(d["APOE4"].median())
    d["dm_imp"] = d["DM"].fillna(0.0)
    d["htn_imp"] = d["HTN"].fillna(0.0)
    d["egfr_10"] = (d["eGFR_2021"] - 90.0) / 10.0
    d["bmi_5"] = (d["BMI"] - 25.0) / 5.0

    panel_results = {}
    for col, lbl in [
        ("log_pT217", "p-tau217"),
        ("log_pT217_AB42", "p-tau217/AB42 ratio"),
        ("log_AB42", "AB42"),
        ("log_AB40", "AB40"),
        ("log_AB42_AB40", "AB42/AB40 ratio"),
        ("log_NfL", "NfL"),
        ("log_GFAP", "GFAP"),
    ]:
        sub = d.dropna(subset=[col]).copy()
        sub[f"z_{col}"] = (sub[col] - sub[col].mean()) / sub[col].std(ddof=1)
        # Standardized beta (SD outcome per 1 SD predictor)
        ols_z = fit_ols(
            sub, f"z_{col}",
            ["z_log_META_TEMPORAL_SUVR", "z_CENTILOIDS", "z_age_at_tau", "SEX_FEMALE", "apoe_imp",
             "z_eGFR_2021", "z_BMI", "z_log_AST", "dm_imp", "htn_imp"],
        )
        # Clinical-unit % shift per -10 eGFR and +5 BMI
        ols_raw = fit_ols(
            sub, col,
            ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
             "egfr_10", "bmi_5", "z_log_AST", "dm_imp", "htn_imp"],
        )
        pe_z = ols_z["params"]["z_eGFR_2021"]
        pb_z = ols_z["params"]["z_BMI"]
        pe_r = ols_raw["params"]["egfr_10"]
        pb_r = ols_raw["params"]["bmi_5"]
        egfr_pct = (np.exp(-pe_r["beta"]) - 1.0) * 100.0
        bmi_pct = (np.exp(pb_r["beta"]) - 1.0) * 100.0
        log(
            f"  {lbl:<20} (N={ols_z['n']:3d}) | eGFR z-b={pe_z['beta']:+.3f} (SE={pe_z['se']:.3f}, p={pe_z['p']:.2e}, {egfr_pct:+5.1f}%/-10mL) | "
            f"BMI z-b={pb_z['beta']:+.3f} (SE={pb_z['se']:.3f}, p={pb_z['p']:.2e}, {bmi_pct:+5.1f}%/+5BMI)"
        )
        panel_results[lbl] = {
            "n": ols_z["n"],
            "egfr_zb": pe_z["beta"], "egfr_zse": pe_z["se"], "egfr_p": pe_z["p"], "egfr_pct": egfr_pct,
            "bmi_zb": pb_z["beta"], "bmi_zse": pb_z["se"], "bmi_p": pb_z["p"], "bmi_pct": bmi_pct,
        }

    # =========================================================================
    # 2. ZERO-LEAKAGE 10-FOLD SITE-GROUPED CV AT MATCHED 85% & 90% SENSITIVITY
    # =========================================================================
    log("\n" + "=" * 100)
    log("2. ZERO-LEAKAGE 10-FOLD CV (FOLD-INTERNAL TAU-PET CUTOFFS, NO BLOOD-PET GAP): MATCHED SENSITIVITY")
    log("=" * 100)
    n = len(df)
    y_ord_global = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
    groups = df["SITEID"].to_numpy()
    egfr = df["eGFR_2021"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)

    model_keys = ["Raw p-tau217", "p-tau217/AB42 Ratio", "eGFR-Stratified p-tau217", "Equation-Only p-tau217",
                  "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]
    oof_scores = {k: np.zeros(n) for k in model_keys}
    oof_bin85 = {k: np.zeros(n, dtype=int) for k in model_keys}
    oof_bin90 = {k: np.zeros(n, dtype=int) for k in model_keys}
    oof_youden = {k: np.zeros(n, dtype=int) for k in model_keys}
    y_true_fold = np.zeros(n, dtype=int)

    for tr_idx, te_idx in sgkf.split(df, y_ord_global, groups):
        tr_df, te_df = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
        ref = tr_df[(tr_df["DX"] == "CN") & (tr_df["CENTILOIDS"] < 20)]
        cuts = {col: float(ref[col].mean() + 2.0 * ref[col].std(ddof=1)) for col in ["BRAAK1_SUVR", "BRAAK34_SUVR", "BRAAK56_SUVR"]}

        def assign_st(sub):
            a = sub["CENTILOIDS"].to_numpy() >= 20
            b1 = sub["BRAAK1_SUVR"].to_numpy() >= cuts["BRAAK1_SUVR"]
            b34 = sub["BRAAK34_SUVR"].to_numpy() >= cuts["BRAAK34_SUVR"]
            b56 = sub["BRAAK56_SUVR"].to_numpy() >= cuts["BRAAK56_SUVR"]
            t = b1 | b34 | b56
            st = np.zeros(len(sub), dtype=int)
            st[a & (~t)] = 1
            st[a & (b1 | b34) & (~b56)] = 2
            st[a & b56] = 3
            return st

        y_tr = assign_st(tr_df)
        y_te = assign_st(te_df)
        y_true_fold[te_idx] = y_te
        yt_b = (y_tr >= 2).astype(int)

        # Compute training & test continuous scores for all 7 models
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        rat_med = float(tr_df["log_pT217_AB42"].median())
        lr_tr = tr_df["log_pT217_AB42"].fillna(rat_med).to_numpy()
        lr_te = te_df["log_pT217_AB42"].fillna(rat_med).to_numpy()

        ck_tr = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float)
        ck_te = (te_df["eGFR_2021"].to_numpy() < 60).astype(float)
        m_strat = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), yt_b)
        st_tr = m_strat.predict_proba(np.column_stack([lp_tr, ck_tr]))[:, 1]
        st_te = m_strat.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]

        eq_tr, eq_te, _ = fit_equation_only_p217(tr_df, te_df)

        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        mp = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, y_tr)
        pp_tr = mp.predict_proba(Xp_tr)[:, 2:].sum(axis=1)
        pp_te = mp.predict_proba(Xp_te)[:, 2:].sum(axis=1)

        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        m1 = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, y_tr)
        p1_tr = m1.predict_proba(X1_tr)[:, 2:].sum(axis=1)
        p1_te = m1.predict_proba(X1_te)[:, 2:].sum(axis=1)

        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        m2 = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, y_tr)
        p2_tr = m2.predict_proba(X2_tr)[:, 2:].sum(axis=1)
        p2_te = m2.predict_proba(X2_te)[:, 2:].sum(axis=1)

        fold_pairs = {
            "Raw p-tau217": (lp_tr, lp_te),
            "p-tau217/AB42 Ratio": (lr_tr, lr_te),
            "eGFR-Stratified p-tau217": (st_tr, st_te),
            "Equation-Only p-tau217": (eq_tr, eq_te),
            "Parsimonious Clinical": (pp_tr, pp_te),
            "M1-Deploy (Uncorr)": (p1_tr, p1_te),
            "M2-Deploy (Calib)": (p2_tr, p2_te),
        }
        for name, (s_tr, s_te) in fold_pairs.items():
            oof_scores[name][te_idx] = s_te
            oof_bin85[name][te_idx] = (s_te >= fixed_sens_cutoff(yt_b, s_tr, 0.85)).astype(int)
            oof_bin90[name][te_idx] = (s_te >= fixed_sens_cutoff(yt_b, s_tr, 0.90)).astype(int)
            oof_youden[name][te_idx] = (s_te >= youden_cutoff(yt_b, s_tr)).astype(int)

    y_bin_fold = (y_true_fold >= 2).astype(int)
    cv_85 = eval_models_at_target_sens(y_bin_fold, oof_scores, egfr, oof_bin85, "Zero-Leakage CV @ Fixed 85% Overall Sensitivity", log)
    cv_90 = eval_models_at_target_sens(y_bin_fold, oof_scores, egfr, oof_bin90, "Zero-Leakage CV @ Fixed 90% Overall Sensitivity", log)

    # Paired bootstrap AUROC comparisons on Zero-Leakage CV
    log("\n  Zero-Leakage CV Paired Bootstrap AUROC Comparisons:")
    for a, b in [
        ("Raw p-tau217", "Equation-Only p-tau217"),
        ("Raw p-tau217", "p-tau217/AB42 Ratio"),
        ("p-tau217/AB42 Ratio", "Equation-Only p-tau217"),
        ("M1-Deploy (Uncorr)", "M2-Deploy (Calib)"),
    ]:
        d_auc = paired_bootstrap_diff(
            lambda idx: {"AUC": roc_auc_score(y_bin_fold[idx], oof_scores[a][idx])},
            lambda idx: {"AUC": roc_auc_score(y_bin_fold[idx], oof_scores[b][idx])},
            n=n, n_boot=1000, seed=RNG_SEED,
        )["AUC"]
        log(f"    {b} vs {a}: dAUC={d_auc[0]:+.4f} [{d_auc[1]:+.4f}, {d_auc[2]:+.4f}], p={d_auc[3]:.4f}")

    # =========================================================================
    # 3. AMYLOID-POSITIVE-ONLY (A+, N=282) AT MATCHED 85% SENSITIVITY
    # =========================================================================
    log("\n" + "=" * 100)
    log("3. AMYLOID-POSITIVE-ONLY (A+, N=282) AT MATCHED 85% SENSITIVITY (INCLUDING p-tau217/AB42 RATIO)")
    log("=" * 100)
    df_a = df[df["A_POS"] == 1].reset_index(drop=True).copy()
    na = len(df_a)
    ya_bin = (df_a["OUTCOME_STAGE_ORD"].astype(int).to_numpy() >= 2).astype(int)
    ya_3 = df_a["OUTCOME_STAGE_ORD"].astype(int).to_numpy() - 1
    ga = df_a["SITEID"].to_numpy()
    egfr_a = df_a["eGFR_2021"].to_numpy()

    a_scores = {k: np.zeros(na) for k in model_keys}
    a_bin85 = {k: np.zeros(na, dtype=int) for k in model_keys}
    for tr_idx, te_idx in StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED).split(df_a, ya_3, ga):
        tr_df, te_df = df_a.iloc[tr_idx], df_a.iloc[te_idx]
        yt_b = ya_bin[tr_idx]
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        rm = float(tr_df["log_pT217_AB42"].median())
        lr_tr, lr_te = tr_df["log_pT217_AB42"].fillna(rm).to_numpy(), te_df["log_pT217_AB42"].fillna(rm).to_numpy()
        ck_tr, ck_te = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float), (te_df["eGFR_2021"].to_numpy() < 60).astype(float)
        ms = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), yt_b)
        st_tr, st_te = ms.predict_proba(np.column_stack([lp_tr, ck_tr]))[:, 1], ms.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]
        eq_tr, eq_te, _ = fit_equation_only_p217(tr_df, te_df)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        mp = LogisticRegression(C=0.5, max_iter=500).fit(Xp_tr, yt_b)
        pp_tr, pp_te = mp.predict_proba(Xp_tr)[:, 1], mp.predict_proba(Xp_te)[:, 1]
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        m1 = LogisticRegression(C=1.0, max_iter=500).fit(X1_tr, yt_b)
        p1_tr, p1_te = m1.predict_proba(X1_tr)[:, 1], m1.predict_proba(X1_te)[:, 1]
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        m2 = LogisticRegression(C=0.5, max_iter=500).fit(X2_tr, yt_b)
        p2_tr, p2_te = m2.predict_proba(X2_tr)[:, 1], m2.predict_proba(X2_te)[:, 1]
        for name, (s_tr, s_te) in {
            "Raw p-tau217": (lp_tr, lp_te), "p-tau217/AB42 Ratio": (lr_tr, lr_te),
            "eGFR-Stratified p-tau217": (st_tr, st_te), "Equation-Only p-tau217": (eq_tr, eq_te),
            "Parsimonious Clinical": (pp_tr, pp_te), "M1-Deploy (Uncorr)": (p1_tr, p1_te), "M2-Deploy (Calib)": (p2_tr, p2_te),
        }.items():
            a_scores[name][te_idx] = s_te
            a_bin85[name][te_idx] = (s_te >= fixed_sens_cutoff(yt_b, s_tr, 0.85)).astype(int)

    ap_85 = eval_models_at_target_sens(ya_bin, a_scores, egfr_a, a_bin85, "A+-Only (N=282) @ Fixed 85% Overall Sensitivity", log)

    # =========================================================================
    # 4. ADNI-3 -> ADNI-4 BLIND TEMPORAL VALIDATION AT MATCHED 85% SENSITIVITY
    # =========================================================================
    log("\n" + "=" * 100)
    log("4. ADNI-3 -> ADNI-4 BLIND TEMPORAL VALIDATION (0 OVERLAP, ADNI-3 CUTOFFS) @ MATCHED 85% SENSITIVITY")
    log("=" * 100)
    tr_df = df[df["PHASE"] == "ADNI3"].reset_index(drop=True).copy()
    te_df = df[df["PHASE"] == "ADNI4"].reset_index(drop=True).copy()
    ref3 = tr_df[(tr_df["DX"] == "CN") & (tr_df["CENTILOIDS"] < 20)]
    cuts3 = {col: float(ref3[col].mean() + 2.0 * ref3[col].std(ddof=1)) for col in ["BRAAK1_SUVR", "BRAAK34_SUVR", "BRAAK56_SUVR"]}

    def assign_s3(sub):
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

    ytr_o, yte_o = assign_s3(tr_df), assign_s3(te_df)
    ytr_b, yte_b = (ytr_o >= 2).astype(int), (yte_o >= 2).astype(int)
    egfr_te = te_df["eGFR_2021"].to_numpy()

    lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
    rm3 = float(tr_df["log_pT217_AB42"].median())
    lr_tr, lr_te = tr_df["log_pT217_AB42"].fillna(rm3).to_numpy(), te_df["log_pT217_AB42"].fillna(rm3).to_numpy()
    ck_tr, ck_te = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float), (egfr_te < 60).astype(float)
    ms3 = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), ytr_b)
    st_tr, st_te = ms3.predict_proba(np.column_stack([lp_tr, ck_tr]))[:, 1], ms3.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]
    eq_tr, eq_te, _ = fit_equation_only_p217(tr_df, te_df)
    Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
    mp3 = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, ytr_o)
    pp_tr, pp_te = mp3.predict_proba(Xp_tr)[:, 2:].sum(axis=1), mp3.predict_proba(Xp_te)[:, 2:].sum(axis=1)
    X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
    m13 = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, ytr_o)
    p1_tr, p1_te = m13.predict_proba(X1_tr)[:, 2:].sum(axis=1), m13.predict_proba(X1_te)[:, 2:].sum(axis=1)
    X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
    m23 = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, ytr_o)
    p2_tr, p2_te = m23.predict_proba(X2_tr)[:, 2:].sum(axis=1), m23.predict_proba(X2_te)[:, 2:].sum(axis=1)

    t_scores, t_bin85 = {}, {}
    for name, (s_tr, s_te) in {
        "Raw p-tau217": (lp_tr, lp_te), "p-tau217/AB42 Ratio": (lr_tr, lr_te),
        "eGFR-Stratified p-tau217": (st_tr, st_te), "Equation-Only p-tau217": (eq_tr, eq_te),
        "Parsimonious Clinical": (pp_tr, pp_te), "M1-Deploy (Uncorr)": (p1_tr, p1_te), "M2-Deploy (Calib)": (p2_tr, p2_te),
    }.items():
        t_scores[name] = s_te
        t_bin85[name] = (s_te >= fixed_sens_cutoff(ytr_b, s_tr, 0.85)).astype(int)

    temp_85 = eval_models_at_target_sens(yte_b, t_scores, egfr_te, t_bin85, "ADNI-4 Blind Temporal Validation @ Fixed 85% ADNI-3 Sensitivity", log)

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "panel": panel_results, "cv_85": cv_85, "cv_90": cv_90, "ap_85": ap_85, "temp_85": temp_85,
    }, indent=2, default=str), encoding="utf-8")
    log(f"\nSaved {REPORT_PATH.name} and {OUT_JSON.name}")


if __name__ == "__main__":
    main()
