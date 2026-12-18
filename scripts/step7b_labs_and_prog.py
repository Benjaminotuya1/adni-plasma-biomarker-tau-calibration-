#!/usr/bin/env python3
"""
Step 7B: Lab-to-Plasma Proximity, Persistent CKD Chronicity Audit,
Cross-Tracer Validation (Deployable Models), and Exact Longitudinal Progression Audit.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import rdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from step1_build_master_and_drift import ckd_epi_2021, fit_ols, load_source_tables
from step2_modeling_and_calibration import OrdinalLogisticL2, youden_cutoff
from step7_reviewer_upgrades import (
    evaluate_tau_binary,
    fit_equation_only_p217,
    fmt_rate,
    make_deploy_matrices,
)

warnings.filterwarnings("ignore")
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
PRIMARY_CSV = DATA_DIR / "adni_tau_calibration_primary_ftp180.csv"
ALLTRACER_CSV = DATA_DIR / "adni_tau_calibration_sens_alltracers180.csv"
REPORT_PATH = ROOT_DIR / "step7b_labs_and_prog_results.txt"
RNG_SEED = 42


def main():
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    df = pd.read_csv(PRIMARY_CSV)
    df["SITEID"] = df["PTID"].astype(str).str.split("_").str[0]
    df["anchor_dt"] = pd.to_datetime(df["anchor_date"], errors="coerce")
    df["plasma_dt"] = pd.to_datetime(df["plasma_date"], errors="coerce")

    # -------------------------------------------------------------------------
    # 1. R1 #4: LAB-TO-PLASMA PROXIMITY & PERSISTENT CKD CHRONICITY AUDIT
    # -------------------------------------------------------------------------
    log("=" * 100)
    log("R1 #4: LAB-TO-PLASMA PROXIMITY SENSITIVITY & PERSISTENT CKD (>=2 eGFR<60, >=90d APART)")
    log("=" * 100)
    tables = load_source_tables()
    creat_labs = tables["labs"][tables["labs"]["analyte"] == "Creatinine"].copy()
    creat_labs = creat_labs.merge(tables["demo"][["RID", "DOB", "AGE_bl", "EXAMDATE_bl", "PTGENDER"]], on="RID", how="left")
    age_dob = (creat_labs["lab_date"] - creat_labs["DOB"]).dt.days / 365.25
    age_am = creat_labs["AGE_bl"] + (creat_labs["lab_date"] - creat_labs["EXAMDATE_bl"]).dt.days / 365.25
    creat_labs["age_at_lab"] = age_dob.fillna(age_am)
    creat_labs["egfr_lab"] = ckd_epi_2021(creat_labs["value"], creat_labs["age_at_lab"], creat_labs["PTGENDER"])
    creat_labs = creat_labs.dropna(subset=["lab_date", "egfr_lab"])

    # Match closest creatinine lab to anchor_date (same as primary) and compute gap to plasma_date
    m = df[["RID", "anchor_dt", "plasma_dt"]].merge(creat_labs[["RID", "lab_date", "egfr_lab"]], on="RID", how="inner")
    m["abs_to_anchor"] = (m["lab_date"] - m["anchor_dt"]).abs().dt.days
    m["abs_to_plasma"] = (m["lab_date"] - m["plasma_dt"]).abs().dt.days
    closest = m.sort_values(["RID", "abs_to_anchor", "lab_date"]).drop_duplicates("RID", keep="first")
    df = df.merge(closest[["RID", "lab_date", "abs_to_anchor", "abs_to_plasma"]], on="RID", how="left")

    s = df["abs_to_plasma"].dropna()
    log(f"Creatinine-to-Plasma Gap (days, N={len(s)}): Median={s.median():.1f} (IQR {s.quantile(0.25):.1f}-{s.quantile(0.75):.1f})")
    log(f"  <=7d: {(s<=7).sum()} ({(s<=7).mean()*100:.1f}%) | <=30d: {(s<=30).sum()} ({(s<=30).mean()*100:.1f}%) | <=90d: {(s<=90).sum()} ({(s<=90).mean()*100:.1f}%) | <=180d: {(s<=180).sum()} ({(s<=180).mean()*100:.1f}%)")

    # Persistent CKD check (>=2 eGFR <60 measurements separated by >=90 days across ADNI longitudinal labs)
    ckd_rids = set(df.loc[df["eGFR_2021"] < 60, "RID"])
    ckd_labs = creat_labs[creat_labs["RID"].isin(ckd_rids)].sort_values(["RID", "lab_date"])
    n_ge2_labs = 0
    n_persistent_ckd = 0
    for rid, grp in ckd_labs.groupby("RID"):
        if len(grp) >= 2:
            n_ge2_labs += 1
        low = grp[grp["egfr_lab"] < 60]
        if len(low) >= 2 and (low["lab_date"].max() - low["lab_date"].min()).days >= 90:
            n_persistent_ckd += 1
    log(f"Reduced eGFR (<60) at anchor: N = {len(ckd_rids)} | With >=2 total ADNI creatinine labs: {n_ge2_labs} | Confirmed persistent eGFR<60 (>=90d apart): {n_persistent_ckd} ({100.0*n_persistent_ckd/len(ckd_rids):.1f}% of all, {100.0*n_persistent_ckd/max(n_ge2_labs,1):.1f}% of those with repeat labs)")

    # Lab-to-plasma proximity sensitivity on eGFR drift
    d = df.copy()
    d["egfr_10"] = (d["eGFR_2021"] - 90.0) / 10.0
    d["bmi_5"] = (d["BMI"] - 25.0) / 5.0
    d["log_ast_ref"] = np.log(d["AST"].fillna(d["AST"].median()).clip(lower=1.0) / 24.0)
    d["dm_imp"] = d["DM"].fillna(0.0)
    d["apoe_imp"] = d["APOE4"].fillna(d["APOE4"].median())

    log("\nLab-to-Plasma Proximity Sensitivity (Direct eGFR & BMI Effect on log p-tau217, Adjusted for Tau-PET, Centiloids, Age, Sex, APOE4):")
    for max_d in [365, 180, 90, 60, 30, 7]:
        sub = d[d["abs_to_plasma"] <= max_d]
        if len(sub) < 50:
            continue
        ols = fit_ols(
            sub, "log_pT217",
            ["log_META_TEMPORAL_SUVR", "CENTILOIDS", "age_at_tau", "SEX_FEMALE", "apoe_imp",
             "egfr_10", "bmi_5", "log_ast_ref", "dm_imp"],
        )
        pe = ols["params"]["egfr_10"]
        pb = ols["params"]["bmi_5"]
        infl = (np.exp(-pe["beta"]) - 1.0) * 100.0
        log(f"  Gap <= {max_d:3d}d (N={len(sub):3d}, eGFR<60 n={(sub['eGFR_2021']<60).sum():3d}): eGFR beta={pe['beta']:+.4f} (SE={pe['se']:.4f}, p={pe['p']:.2e}, +{infl:.1f}%/-10mL) | BMI beta={pb['beta']:+.4f} (p={pb['p']:.2e})")

    # -------------------------------------------------------------------------
    # 2. CROSS-TRACER EXTERNAL VALIDATION (MK-6240 + PI-2620, DEPLOYABLE MODELS)
    # -------------------------------------------------------------------------
    log("\n" + "=" * 100)
    log("CROSS-TRACER VALIDATION (TRAIN FTP N=668 -> TEST MK-6240 + PI-2620, DEPLOYABLE MODELS)")
    log("=" * 100)
    all_df = pd.read_csv(ALLTRACER_CSV)
    ftp_rids = set(df["RID"])
    ext = all_df[(all_df["tau_tracer"].isin(["MK6240", "PI2620"])) & (~all_df["RID"].isin(ftp_rids)) & (all_df["is_SNAP_ATpos"] == 0)].reset_index(drop=True).copy()
    log(f"External Cross-Tracer Cohort: N = {len(ext)} (MK-6240={(ext['tau_tracer']=='MK6240').sum()}, PI-2620={(ext['tau_tracer']=='PI2620').sum()}, 0 RID overlap)")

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
    sc_eq = StandardScaler()
    eq_ord_f = OrdinalLogisticL2(l2_alpha=1.0).fit(sc_eq.fit_transform(adj_f_tr.reshape(-1, 1)), ytr_f).predict_proba(sc_eq.transform(adj_f_te.reshape(-1, 1)))
    Xp_tr, Xp_te = make_deploy_matrices(df, ext, "pars_clin")
    pars_fp = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, ytr_f).predict_proba(Xp_te)
    X1_f_tr, X1_f_te = make_deploy_matrices(df, ext, "m1_deploy")
    X2_f_tr, X2_f_te = make_deploy_matrices(df, ext, "m2_deploy")
    m1_fp = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_f_tr, ytr_f).predict_proba(X1_f_te)
    m2_fp = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_f_tr, ytr_f).predict_proba(X2_f_te)

    evaluate_tau_binary(yte_fb, (lp_f_te >= c_rf).astype(int), lp_f_te, egfr_e, "Ext M0a: Raw p-tau217 (Youden)", log)
    evaluate_tau_binary(yte_fb, strat_fb, strat_fs, egfr_e, "Ext M0b: eGFR-Stratified Cutoffs", log)
    evaluate_tau_binary(yte_fb, (adj_f_te >= c_eqf).astype(int), adj_f_te, egfr_e, "Ext M0c: Equation-Only (Youden)", log)
    evaluate_tau_binary(yte_fb, (eq_ord_f[:, 2] + eq_ord_f[:, 3] >= 0.5).astype(int), eq_ord_f[:, 2] + eq_ord_f[:, 3], egfr_e, "Ext M0c-Ord: Eq-Only (P>=0.5)", log)
    evaluate_tau_binary(yte_fb, (pars_fp[:, 2] + pars_fp[:, 3] >= 0.5).astype(int), pars_fp[:, 2] + pars_fp[:, 3], egfr_e, "Ext M0d: Parsim Clin (P>=0.5)", log)
    evaluate_tau_binary(yte_fb, (m1_fp[:, 2] + m1_fp[:, 3] >= 0.5).astype(int), m1_fp[:, 2] + m1_fp[:, 3], egfr_e, "Ext M1-Deploy Uncorr (P>=0.5)", log)
    evaluate_tau_binary(yte_fb, (m2_fp[:, 2] + m2_fp[:, 3] >= 0.5).astype(int), m2_fp[:, 2] + m2_fp[:, 3], egfr_e, "Ext M2-Deploy Calib (P>=0.5)", log)

    # -------------------------------------------------------------------------
    # 3. R2 #5: EXACT LONGITUDINAL DEMENTIA PROGRESSION AUDIT IN eGFR < 60
    # -------------------------------------------------------------------------
    log("\n" + "=" * 100)
    log("R2 #5: EXACT LONGITUDINAL DEMENTIA PROGRESSION AUDIT IN REDUCED eGFR (eGFR < 60)")
    log("=" * 100)
    # Recompute OOF deployable predictions cleanly
    y_ord = df["OUTCOME_STAGE_ORD"].astype(int).to_numpy()
    groups = df["SITEID"].to_numpy()
    n = len(df)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RNG_SEED)
    preds = {k: np.zeros(n, dtype=int) for k in ["m0a_raw", "m0b_strat", "m0c_eq", "m0c_ord", "m0d_pars", "m1d_uncorr", "m2d_calib"]}
    for tr_idx, te_idx in sgkf.split(df, y_ord, groups):
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]
        yt_b = (y_ord[tr_idx] >= 2).astype(int)
        lp_tr, lp_te = tr_df["log_pT217"].to_numpy(), te_df["log_pT217"].to_numpy()
        preds["m0a_raw"][te_idx] = (lp_te >= youden_cutoff(yt_b, lp_tr)).astype(int)
        ck_tr, ck_te = tr_df["eGFR_2021"].to_numpy() < 60, te_df["eGFR_2021"].to_numpy() < 60
        c_ck, c_nck = youden_cutoff(yt_b[ck_tr], lp_tr[ck_tr]), youden_cutoff(yt_b[~ck_tr], lp_tr[~ck_tr])
        preds["m0b_strat"][te_idx] = np.where(ck_te, (lp_te >= c_ck).astype(int), (lp_te >= c_nck).astype(int))
        adj_tr, adj_te, _ = fit_equation_only_p217(tr_df, te_df)
        preds["m0c_eq"][te_idx] = (adj_te >= youden_cutoff(yt_b, adj_tr)).astype(int)
        sc = StandardScaler()
        po_eq = OrdinalLogisticL2(l2_alpha=1.0).fit(sc.fit_transform(adj_tr.reshape(-1, 1)), y_ord[tr_idx]).predict_proba(sc.transform(adj_te.reshape(-1, 1)))
        preds["m0c_ord"][te_idx] = (po_eq[:, 2] + po_eq[:, 3] >= 0.5).astype(int)
        Xp_tr, Xp_te = make_deploy_matrices(tr_df, te_df, "pars_clin")
        po_p = OrdinalLogisticL2(l2_alpha=2.0).fit(Xp_tr, y_ord[tr_idx]).predict_proba(Xp_te)
        preds["m0d_pars"][te_idx] = (po_p[:, 2] + po_p[:, 3] >= 0.5).astype(int)
        X1_tr, X1_te = make_deploy_matrices(tr_df, te_df, "m1_deploy")
        po_1 = OrdinalLogisticL2(l2_alpha=1.0).fit(X1_tr, y_ord[tr_idx]).predict_proba(X1_te)
        preds["m1d_uncorr"][te_idx] = (po_1[:, 2] + po_1[:, 3] >= 0.5).astype(int)
        X2_tr, X2_te = make_deploy_matrices(tr_df, te_df, "m2_deploy")
        po_2 = OrdinalLogisticL2(l2_alpha=2.0).fit(X2_tr, y_ord[tr_idx]).predict_proba(X2_te)
        preds["m2d_calib"][te_idx] = (po_2[:, 2] + po_2[:, 3] >= 0.5).astype(int)

    for k, v in preds.items():
        df[k] = v

    dxsum = rdata.read_rda(DATA_DIR / "ADNIMERGE2_extracted" / "ADNIMERGE2" / "data" / "DXSUM.rda")["DXSUM"]
    dxsum["RID"] = pd.to_numeric(dxsum["RID"], errors="coerce")
    dxsum = dxsum.dropna(subset=["RID"]).copy()
    dxsum["RID"] = dxsum["RID"].astype(int)
    dxsum["DX_DATE"] = pd.to_datetime(pd.to_numeric(dxsum["EXAMDATE"], errors="coerce"), unit="D", origin="1970-01-01", errors="coerce")
    dx_map = {"CN": "CN", "MCI": "MCI", "Dementia": "Dementia", "AD": "Dementia", 1: "CN", 2: "MCI", 3: "Dementia", "1": "CN", "2": "MCI", "3": "Dementia"}
    dx_col = "DIAGNOSIS" if "DIAGNOSIS" in dxsum.columns else "DX"
    dxsum["DX_CLEAN"] = dxsum[dx_col].astype(str).str.strip().map(dx_map)
    dxsum = dxsum.dropna(subset=["DX_DATE", "DX_CLEAN"])

    nd = df[df["DX"].isin(["CN", "MCI"])].copy()
    rows = []
    for _, r in nd.iterrows():
        fu = dxsum[(dxsum["RID"] == r["RID"]) & (dxsum["DX_DATE"] > r["anchor_dt"] + pd.Timedelta(days=30))].sort_values("DX_DATE")
        if fu.empty:
            continue
        conv = int((fu["DX_CLEAN"] == "Dementia").any())
        row = {"RID": r["RID"], "eGFR": r["eGFR_2021"], "conv": conv}
        for k in preds:
            row[k] = r[k]
        rows.append(row)
    prog = pd.DataFrame(rows)
    ckd_p = prog[prog["eGFR"] < 60]
    log(f"Non-demented w/ follow-up: N={len(prog)}, Conversions={prog['conv'].sum()} | eGFR<60: N={len(ckd_p)}, Conversions={ckd_p['conv'].sum()}")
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
        log(f"  {lbl:<36} | Sens={fmt_rate(int(ev[col].sum()), len(ev))} | FP Alarm={fmt_rate(int(nev[col].sum()), len(nev))}")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
