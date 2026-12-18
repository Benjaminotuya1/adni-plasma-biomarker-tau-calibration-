#!/usr/bin/env python3
"""
Step 9: Surgical Audit for Clinica Chimica Acta Pre-Submission Blockers & Critiques:
  1. Within reduced eGFR (<60, n=119: 85 T-, 34 T+):
       - Subgroup AUROC (with 1,000 bootstrap 95% CI) for all 7 deployable strategies
       - Subgroup-matched sensitivity FPR at fixed 88.2% (30/34) and 85.3% (29/34) subgroup sensitivity
  2. Exact physiological standardization equation coefficients (beta, SE, 95% CI, p) on full cohort
     + two worked clinical laboratory examples (eGFR 45/BMI 32 vs eGFR 95/BMI 22 at observed 0.25 pg/mL)
  3. Matched-threshold (fixed 85% overall sensitivity) longitudinal dementia progression audit in eGFR < 60
     (N=80, 6 conversions) so EVERY model is compared on the exact same threshold basis (no Youden vs P>=0.50 mix).
"""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import rdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from step1_build_master_and_drift import fit_ols
from step2_modeling_and_calibration import OrdinalLogisticL2
from step7_reviewer_upgrades import fit_equation_only_p217, fmt_rate, make_deploy_matrices, wilson_ci
from step8_matched_sens_and_ratio import fixed_sens_cutoff

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
PRIMARY_CSV = DATA_DIR / "adni_tau_calibration_primary_ftp180.csv"
REPORT_PATH = ROOT_DIR / "step9_subgroup_and_eq_results.txt"
OUT_JSON = ROOT_DIR / "step9_summary.json"
RNG_SEED = 42


def boot_auc_ci(y, s, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    pt = float(roc_auc_score(y, s))
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return pt, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fpr_at_exact_subgroup_sens(y_sub, s_sub, target_k):
    """Find highest score threshold inside subgroup that captures >= target_k of true positives."""
    pos_scores = np.sort(s_sub[y_sub == 1])
    # To capture at least target_k positives (out of len(pos_scores)), threshold is the (n_pos - target_k)-th smallest positive score
    idx = len(pos_scores) - target_k
    thr = float(pos_scores[max(0, idx)])
    pred = (s_sub >= thr).astype(int)
    t_neg = y_sub == 0
    t_pos = y_sub == 1
    fp_k, fp_n = int((pred[t_neg] == 1).sum()), int(t_neg.sum())
    sn_k, sn_n = int((pred[t_pos] == 1).sum()), int(t_pos.sum())
    return fp_k, fp_n, sn_k, sn_n


def main():
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    df = pd.read_csv(PRIMARY_CSV)
    df["SITEID"] = df["PTID"].astype(str).str.split("_").str[0]
    df["log_pT217_AB42"] = np.where(df["pT217_AB42_F"] > 0, np.log(df["pT217_AB42_F"]), np.nan)
    df["anchor_dt"] = pd.to_datetime(df["anchor_date"], errors="coerce")

    # =========================================================================
    # 1. EXACT PHYSIOLOGICAL CORRECTION EQUATION WITH 95% CIs + WORKED EXAMPLES
    # =========================================================================
    log("=" * 96)
    log("1. EXACT PHYSIOLOGICAL STANDARDIZATION EQUATION (FULL COHORT N=668, 95% CIs) & WORKED EXAMPLES")
    log("=" * 96)
    d = df.copy()
    ast_med = float(d["AST"].median())
    apoe_med = float(d["APOE4"].median())
    d["egfr_10"] = (d["eGFR_2021"] - 90.0) / 10.0
    d["bmi_5"] = (d["BMI"] - 25.0) / 5.0
    d["log_ast_ref"] = np.log(d["AST"].fillna(ast_med).clip(lower=1.0) / 24.0)
    d["dm_imp"] = d["DM"].fillna(0.0)
    d["apoe_imp"] = d["APOE4"].fillna(apoe_med)

    ols = fit_ols(
        d, "log_pT217",
        ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
         "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"],
    )
    eq_params = {}
    for k in ["Intercept", "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"]:
        p = ols["params"][k]
        lo, hi = p["beta"] - 1.96 * p["se"], p["beta"] + 1.96 * p["se"]
        eq_params[k] = {"beta": p["beta"], "se": p["se"], "lo": lo, "hi": hi, "p": p["p"]}
        log(f"  {k:<12}: beta = {p['beta']:+.5f} (SE={p['se']:.5f}, 95% CI [{lo:+.5f}, {hi:+.5f}], p={p['p']:.3e})")

    b_egfr = eq_params["egfr_10"]["beta"]
    b_bmi = eq_params["bmi_5"]["beta"]
    b_ast = eq_params["log_ast_ref"]["beta"]
    b_dm = eq_params["dm_imp"]["beta"]

    # Worked examples at observed p-tau217 = 0.25 pg/mL, AST = 24 U/L, DM = 0
    ex1 = 0.25 * np.exp(-(b_egfr * ((45 - 90) / 10.0) + b_bmi * ((32 - 25) / 5.0) + b_ast * np.log(24 / 24.0) + b_dm * 0))
    ex2 = 0.25 * np.exp(-(b_egfr * ((95 - 90) / 10.0) + b_bmi * ((22 - 25) / 5.0) + b_ast * np.log(24 / 24.0) + b_dm * 0))
    ex3 = 0.25 * np.exp(-(b_egfr * ((45 - 90) / 10.0) + b_bmi * ((22 - 25) / 5.0) + b_ast * np.log(24 / 24.0) + b_dm * 0))
    log(f"\nWorked Examples (Observed p-tau217 = 0.250 pg/mL, AST = 24 U/L, DM = 0):")
    log(f"  Patient A (eGFR=45, BMI=32): Adjusted p-tau217 = {ex1:.3f} pg/mL ({(ex1/0.25 - 1)*100:+.1f}%)")
    log(f"  Patient B (eGFR=95, BMI=22): Adjusted p-tau217 = {ex2:.3f} pg/mL ({(ex2/0.25 - 1)*100:+.1f}%)")
    log(f"  Patient C (eGFR=45, BMI=22): Adjusted p-tau217 = {ex3:.3f} pg/mL ({(ex3/0.25 - 1)*100:+.1f}%)")

    # =========================================================================
    # 2. ZERO-LEAKAGE 10-FOLD CV: SUBGROUP AUROC & SUBGROUP-MATCHED SENSITIVITY
    # =========================================================================
    log("\n" + "=" * 96)
    log("2. REDUCED-eGFR (<60) SUBGROUP AUROC & SUBGROUP-MATCHED SENSITIVITY (ZERO-LEAKAGE CV)")
    log("=" * 96)
    n = len(df)
    y_ord_global = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
    groups = df["SITEID"].to_numpy()
    egfr = df["eGFR_2021"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)

    model_keys = ["Raw p-tau217", "p-tau217/AB42 Ratio", "eGFR-Stratified p-tau217", "Equation-Only p-tau217",
                  "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]
    oof_scores = {k: np.zeros(n) for k in model_keys}
    oof_bin85 = {k: np.zeros(n, dtype=int) for k in model_keys}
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

        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        rm = float(tr_df["log_pT217_AB42"].median())
        lr_tr, lr_te = tr_df["log_pT217_AB42"].fillna(rm).to_numpy(), te_df["log_pT217_AB42"].fillna(rm).to_numpy()
        ck_tr, ck_te = (tr_df["eGFR_2021"].to_numpy() < 60).astype(float), (te_df["eGFR_2021"].to_numpy() < 60).astype(float)
        ms = LogisticRegression(C=1e3).fit(np.column_stack([lp_tr, ck_tr]), yt_b)
        st_tr, st_te = ms.predict_proba(np.column_stack([lp_tr, ck_tr]))[:, 1], ms.predict_proba(np.column_stack([lp_te, ck_te]))[:, 1]
        eq_tr, eq_te, _ = fit_equation_only_p217(tr_df, te_df)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        mp = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, y_tr)
        pp_tr, pp_te = mp.predict_proba(Xp_tr)[:, 2:].sum(axis=1), mp.predict_proba(Xp_te)[:, 2:].sum(axis=1)
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        m1 = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, y_tr)
        p1_tr, p1_te = m1.predict_proba(X1_tr)[:, 2:].sum(axis=1), m1.predict_proba(X1_te)[:, 2:].sum(axis=1)
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        m2 = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, y_tr)
        p2_tr, p2_te = m2.predict_proba(X2_tr)[:, 2:].sum(axis=1), m2.predict_proba(X2_te)[:, 2:].sum(axis=1)

        for name, (s_tr, s_te) in {
            "Raw p-tau217": (lp_tr, lp_te), "p-tau217/AB42 Ratio": (lr_tr, lr_te),
            "eGFR-Stratified p-tau217": (st_tr, st_te), "Equation-Only p-tau217": (eq_tr, eq_te),
            "Parsimonious Clinical": (pp_tr, pp_te), "M1-Deploy (Uncorr)": (p1_tr, p1_te), "M2-Deploy (Calib)": (p2_tr, p2_te),
        }.items():
            oof_scores[name][te_idx] = s_te
            oof_bin85[name][te_idx] = (s_te >= fixed_sens_cutoff(yt_b, s_tr, 0.85)).astype(int)

    y_bin = (y_true_fold >= 2).astype(int)
    ckd_mask = egfr < 60
    y_ckd = y_bin[ckd_mask]
    log(f"Reduced-eGFR (<60) Subgroup: N={ckd_mask.sum()} (T-={int((y_ckd==0).sum())}, T+={int((y_ckd==1).sum())})")

    sub_rows = []
    for name in model_keys:
        s_ckd = oof_scores[name][ckd_mask]
        auc, alo, ahi = boot_auc_ci(y_ckd, s_ckd, n_boot=1000, seed=RNG_SEED)
        fp30_k, fp30_n, sn30_k, sn30_n = fpr_at_exact_subgroup_sens(y_ckd, s_ckd, 30)  # 88.2%
        fp29_k, fp29_n, sn29_k, sn29_n = fpr_at_exact_subgroup_sens(y_ckd, s_ckd, 29)  # 85.3%
        log(f"  {name:<26} | SubAUC={auc:.3f} [{alo:.3f}, {ahi:.3f}] | FPR@88.2%SubSens={fmt_rate(fp30_k, fp30_n)} | FPR@85.3%SubSens={fmt_rate(fp29_k, fp29_n)}")
        sub_rows.append({
            "model": name, "sub_auc": auc, "sub_auc_lo": alo, "sub_auc_hi": ahi,
            "fpr88_k": fp30_k, "fpr88_n": fp30_n, "fpr88_ci": wilson_ci(fp30_k, fp30_n),
            "fpr85_k": fp29_k, "fpr85_n": fp29_n, "fpr85_ci": wilson_ci(fp29_k, fp29_n),
        })

    # =========================================================================
    # 3. MATCHED-THRESHOLD (FIXED 85% OVERALL SENS) PROGRESSION AUDIT IN eGFR < 60
    # =========================================================================
    log("\n" + "=" * 96)
    log("3. MATCHED-THRESHOLD (FIXED 85% OVERALL SENS) LONGITUDINAL DEMENTIA PROGRESSION IN eGFR < 60")
    log("=" * 96)
    dxsum = rdata.read_rda(DATA_DIR / "ADNIMERGE2_extracted" / "ADNIMERGE2" / "data" / "DXSUM.rda")["DXSUM"]
    dxsum["RID"] = pd.to_numeric(dxsum["RID"], errors="coerce")
    dxsum = dxsum.dropna(subset=["RID"]).copy()
    dxsum["RID"] = dxsum["RID"].astype(int)
    dxsum["DX_DATE"] = pd.to_datetime(pd.to_numeric(dxsum["EXAMDATE"], errors="coerce"), unit="D", origin="1970-01-01", errors="coerce")
    dx_map = {"CN": "CN", "MCI": "MCI", "Dementia": "Dementia", "AD": "Dementia", 1: "CN", 2: "MCI", 3: "Dementia", "1": "CN", "2": "MCI", "3": "Dementia"}
    dx_col = "DIAGNOSIS" if "DIAGNOSIS" in dxsum.columns else "DX"
    dxsum["DX_CLEAN"] = dxsum[dx_col].astype(str).str.strip().map(dx_map)
    dxsum = dxsum.dropna(subset=["DX_DATE", "DX_CLEAN"])

    for k in model_keys:
        df[f"b85_{k}"] = oof_bin85[k]

    nd = df[df["DX"].isin(["CN", "MCI"])].copy()
    rows = []
    for _, r in nd.iterrows():
        fu = dxsum[(dxsum["RID"] == r["RID"]) & (dxsum["DX_DATE"] > r["anchor_dt"] + pd.Timedelta(days=30))].sort_values("DX_DATE")
        if fu.empty:
            continue
        conv = int((fu["DX_CLEAN"] == "Dementia").any())
        row = {"RID": r["RID"], "eGFR": r["eGFR_2021"], "conv": conv}
        for k in model_keys:
            row[k] = r[f"b85_{k}"]
        rows.append(row)
    prog = pd.DataFrame(rows)
    ckd_p = prog[prog["eGFR"] < 60]
    log(f"Reduced eGFR (<60) w/ follow-up: N={len(ckd_p)}, Dementia Conversions={ckd_p['conv'].sum()} (Non-progressors={(ckd_p['conv']==0).sum()})")

    prog_rows = []
    for k in model_keys:
        ev = ckd_p[ckd_p["conv"] == 1]
        nev = ckd_p[ckd_p["conv"] == 0]
        sn_k, sn_n = int(ev[k].sum()), len(ev)
        fp_k, fp_n = int(nev[k].sum()), len(nev)
        log(f"  {k:<26} | Sens={fmt_rate(sn_k, sn_n)} | FP Alarm={fmt_rate(fp_k, fp_n)}")
        prog_rows.append({
            "model": k, "sn_k": sn_k, "sn_n": sn_n, "sn_ci": wilson_ci(sn_k, sn_n),
            "fp_k": fp_k, "fp_n": fp_n, "fp_ci": wilson_ci(fp_k, fp_n),
        })

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps({
        "eq_params": eq_params,
        "worked_examples": {"ex1_e45_b32": ex1, "ex2_e95_b22": ex2, "ex3_e45_b22": ex3},
        "subgroup_ckd": sub_rows,
        "prog_matched85": prog_rows,
    }, indent=2, default=str), encoding="utf-8")
    log(f"\nSaved {REPORT_PATH.name} and {OUT_JSON.name}")


if __name__ == "__main__":
    main()
