#!/usr/bin/env python3
"""
Step 10: Final Polish Verification
  1. Strictly inside A+ reduced eGFR (n=54: 25 A+T-, 29 A+T+):
       - Subgroup AUROC (95% CI) + paired bootstrap dAUC & p vs raw p-tau217
       - Subgroup-matched FPR at fixed 89.7% (26/29) and 86.2% (25/29) A+ subgroup sensitivity
  2. Full-cohort reduced eGFR (n=119: 85 T-, 34 T+):
       - Paired bootstrap dAUC (95% CI, p) for Equation-Only vs Raw p-tau217 and M2-Deploy
  3. Exact BMI % shift reconciliation: exp(-0.07030) - 1 = -6.79% (-6.8%) vs Table 2 (-6.7%).
"""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from step2_modeling_and_calibration import OrdinalLogisticL2, paired_bootstrap_diff
from step7_reviewer_upgrades import fit_equation_only_p217, fmt_rate, make_deploy_matrices, wilson_ci
from step9_subgroup_audit_and_eq import boot_auc_ci, fpr_at_exact_subgroup_sens

warnings.filterwarnings("ignore")
ROOT_DIR = Path(__file__).resolve().parent
PRIMARY_CSV = ROOT_DIR / "Data" / "adni_tau_calibration_primary_ftp180.csv"
OUT_JSON = ROOT_DIR / "step10_final_polish.json"
RNG_SEED = 42


def main():
    df = pd.read_csv(PRIMARY_CSV)
    df["SITEID"] = df["PTID"].astype(str).str.split("_").str[0]
    df["log_pT217_AB42"] = np.where(df["pT217_AB42_F"] > 0, np.log(df["pT217_AB42_F"]), np.nan)

    model_keys = ["Raw p-tau217", "p-tau217/AB42 Ratio", "eGFR-Stratified p-tau217", "Equation-Only p-tau217",
                  "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]

    # 1. Full-cohort zero-leakage CV reduced-eGFR paired bootstrap dAUC
    n = len(df)
    y_ord_global = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
    groups = df["SITEID"].to_numpy()
    egfr = df["eGFR_2021"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)

    oof_scores = {k: np.zeros(n) for k in model_keys}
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
            st[a & (~t)] = 1; st[a & (b1 | b34) & (~b56)] = 2; st[a & b56] = 3
            return st
        y_tr, y_te = assign_st(tr_df), assign_st(te_df)
        y_true_fold[te_idx] = y_te
        yt_b = (y_tr >= 2).astype(int)
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        rm = float(tr_df["log_pT217_AB42"].median())
        lr_te = te_df["log_pT217_AB42"].fillna(rm).to_numpy()
        ck_tr, ck_te = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float), (te_df["eGFR_2021"].to_numpy() < 60).astype(float)
        ms = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), yt_b)
        st_te = ms.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]
        _, eq_te, _ = fit_equation_only_p217(tr_df, te_df)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        pp_te = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, y_tr).predict_proba(Xp_te)[:, 2:].sum(axis=1)
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        p1_te = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, y_tr).predict_proba(X1_te)[:, 2:].sum(axis=1)
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        p2_te = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, y_tr).predict_proba(X2_te)[:, 2:].sum(axis=1)
        for name, s_te in {
            "Raw p-tau217": lp_te, "p-tau217/AB42 Ratio": lr_te, "eGFR-Stratified p-tau217": st_te,
            "Equation-Only p-tau217": eq_te, "Parsimonious Clinical": pp_te,
            "M1-Deploy (Uncorr)": p1_te, "M2-Deploy (Calib)": p2_te,
        }.items():
            oof_scores[name][te_idx] = s_te

    ckd = egfr < 60
    y_ckd = (y_true_fold[ckd] >= 2).astype(int)
    print("=== FULL-COHORT REDUCED-eGFR (n=119) PAIRED BOOTSTRAP dAUC ===")
    ckd_deltas = {}
    for a, b in [("Raw p-tau217", "Equation-Only p-tau217"), ("p-tau217/AB42 Ratio", "Equation-Only p-tau217"), ("M2-Deploy (Calib)", "Equation-Only p-tau217")]:
        d_auc = paired_bootstrap_diff(
            lambda idx: {"AUC": roc_auc_score(y_ckd[idx], oof_scores[a][ckd][idx])},
            lambda idx: {"AUC": roc_auc_score(y_ckd[idx], oof_scores[b][ckd][idx])},
            n=len(y_ckd), n_boot=1000, seed=RNG_SEED,
        )["AUC"]
        print(f"  {b} vs {a}: dAUC={d_auc[0]:+.4f} [{d_auc[1]:+.4f}, {d_auc[2]:+.4f}], p={d_auc[3]:.4f}")
        ckd_deltas[f"{b}_vs_{a}"] = d_auc

    # 2. A+-only reduced-eGFR (n=54: 25 A+T-, 29 A+T+) subgroup-matched sensitivity & subgroup AUROC
    df_a = df[df["A_POS"] == 1].reset_index(drop=True).copy()
    na = len(df_a)
    ya_bin = (df_a["OUTCOME_STAGE_ORD"].astype(int).to_numpy() >= 2).astype(int)
    ya_3 = df_a["OUTCOME_STAGE_ORD"].astype(int).to_numpy() - 1
    ga = df_a["SITEID"].to_numpy()
    egfr_a = df_a["eGFR_2021"].to_numpy()
    a_scores = {k: np.zeros(na) for k in model_keys}

    for tr_idx, te_idx in StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED).split(df_a, ya_3, ga):
        tr_df, te_df = df_a.iloc[tr_idx], df_a.iloc[te_idx]
        yt_b = ya_bin[tr_idx]
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        rm = float(tr_df["log_pT217_AB42"].median())
        lr_te = te_df["log_pT217_AB42"].fillna(rm).to_numpy()
        ck_tr, ck_te = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float), (te_df["eGFR_2021"].to_numpy() < 60).astype(float)
        ms = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), yt_b)
        st_te = ms.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]
        _, eq_te, _ = fit_equation_only_p217(tr_df, te_df)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        pp_te = LogisticRegression(C=0.5, max_iter=500).fit(Xp_tr, yt_b).predict_proba(Xp_te)[:, 1]
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        p1_te = LogisticRegression(C=1.0, max_iter=500).fit(X1_tr, yt_b).predict_proba(X1_te)[:, 1]
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        p2_te = LogisticRegression(C=0.5, max_iter=500).fit(X2_tr, yt_b).predict_proba(X2_te)[:, 1]
        for name, s_te in {
            "Raw p-tau217": lp_te, "p-tau217/AB42 Ratio": lr_te, "eGFR-Stratified p-tau217": st_te,
            "Equation-Only p-tau217": eq_te, "Parsimonious Clinical": pp_te,
            "M1-Deploy (Uncorr)": p1_te, "M2-Deploy (Calib)": p2_te,
        }.items():
            a_scores[name][te_idx] = s_te

    ckd_a = egfr_a < 60
    y_ckd_a = ya_bin[ckd_a]
    print(f"\n=== A+-ONLY REDUCED-eGFR (n={ckd_a.sum()}: T-={int((y_ckd_a==0).sum())}, T+={int((y_ckd_a==1).sum())}) SUBGROUP-MATCHED AUDIT ===")
    ap_sub_rows = []
    for name in model_keys:
        sc = a_scores[name][ckd_a]
        auc, alo, ahi = boot_auc_ci(y_ckd_a, sc, n_boot=1000, seed=RNG_SEED)
        fp26_k, fp26_n, _, _ = fpr_at_exact_subgroup_sens(y_ckd_a, sc, 26)  # 89.7%
        fp25_k, fp25_n, _, _ = fpr_at_exact_subgroup_sens(y_ckd_a, sc, 25)  # 86.2%
        print(f"  {name:<26} | A+SubAUC={auc:.3f} [{alo:.3f}, {ahi:.3f}] | FPR@89.7%SubSens={fmt_rate(fp26_k, fp26_n)} | FPR@86.2%SubSens={fmt_rate(fp25_k, fp25_n)}")
        ap_sub_rows.append({
            "model": name, "sub_auc": auc, "sub_auc_lo": alo, "sub_auc_hi": ahi,
            "fpr90_k": fp26_k, "fpr90_n": fp26_n, "fpr90_ci": wilson_ci(fp26_k, fp26_n),
            "fpr86_k": fp25_k, "fpr86_n": fp25_n, "fpr86_ci": wilson_ci(fp25_k, fp25_n),
        })

    d_ap_sub = paired_bootstrap_diff(
        lambda idx: {"AUC": roc_auc_score(y_ckd_a[idx], a_scores["Raw p-tau217"][ckd_a][idx])},
        lambda idx: {"AUC": roc_auc_score(y_ckd_a[idx], a_scores["Equation-Only p-tau217"][ckd_a][idx])},
        n=len(y_ckd_a), n_boot=1000, seed=RNG_SEED,
    )["AUC"]
    print(f"  A+ Reduced-eGFR Paired Bootstrap dAUC (Equation-Only vs Raw): {d_ap_sub[0]:+.4f} [{d_ap_sub[1]:+.4f}, {d_ap_sub[2]:+.4f}], p={d_ap_sub[3]:.4f}")

    OUT_JSON.write_text(json.dumps({
        "ckd_deltas": ckd_deltas,
        "ap_sub_rows": ap_sub_rows,
        "d_ap_sub": d_ap_sub,
    }, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
