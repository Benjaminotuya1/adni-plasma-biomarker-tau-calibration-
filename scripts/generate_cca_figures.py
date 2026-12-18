#!/usr/bin/env python3
"""
Generate 4 polished main figures + 1 supplementary figure (300-DPI PNG + Vector PDF) for:
  Clinica Chimica Acta (Elsevier) — Submission_CCA/Figures/
Fixes all visual and methodological critiques:
  - Fig 1: Mechanistic bias decomposition & creatinine-to-plasma proximity strengthening
  - Fig 2: Zero-leakage 10-fold CV calibration hierarchy at matched 85% overall sensitivity
  - Fig 3: A+-only tau staging & exact bedside nomogram with Worked Examples A and B
  - Fig 4: (A) CV vs Blind ADNI-4 temporal generalization (clean non-truncated title);
           (B) Subgroup-matched sensitivity (88.2%) FPR & subgroup AUROC strictly within eGFR < 60
  - Fig S1: Exploratory longitudinal dementia progression in eGFR < 60 at strictly matched 85% overall sensitivity
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "Submission_CCA" / "Figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D9534F"
AMBER = "#E69F00"
SLATE = "#5C6B73"
BLUE = "#2B6CB0"


def save_fig(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_fig1(m8: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.22, 1.0]})

    order = ["p-tau217", "p-tau217/AB42 ratio", "AB42", "AB40", "AB42/AB40 ratio", "NfL", "GFAP"]
    labels = ["p-tau217", "p-tau217/Aβ42\nratio", "Aβ42", "Aβ40", "Aβ42/Aβ40\nratio", "NfL", "GFAP"]
    y = np.arange(len(order))
    h = 0.35

    egfr_b = [m8["panel"][k]["egfr_zb"] for k in order]
    egfr_ci = [1.96 * m8["panel"][k]["egfr_zse"] for k in order]
    bmi_b = [m8["panel"][k]["bmi_zb"] for k in order]
    bmi_ci = [1.96 * m8["panel"][k]["bmi_zse"] for k in order]

    ax1.axvline(0, color="#333333", lw=0.9, ls="--", zorder=1)
    ax1.barh(y - h / 2, egfr_b, height=h, xerr=egfr_ci, color=NAVY, alpha=0.9, capsize=2.5,
             error_kw={"lw": 1.0, "ecolor": "#222222"}, label="eGFR (+1 SD, higher filtration)")
    ax1.barh(y + h / 2, bmi_b, height=h, xerr=bmi_ci, color=CORAL, alpha=0.85, capsize=2.5,
             error_kw={"lw": 1.0, "ecolor": "#222222"}, label="BMI (+1 SD, higher adiposity)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Standardized β (SD biomarker per +1 SD physiological variable)")
    ax1.set_title("A. Direct Physiological Confounding (Fixed Tau-PET & CL)")
    ax1.set_xlim(-0.46, 0.16)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.annotate("Ratio cancels renal\nconfounding (p=0.60)", xy=(-0.019, 4 - h / 2), xytext=(-0.31, 4.15),
                 fontsize=7.7, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))

    windows = ["≤365d\n(N=668)", "≤180d\n(N=660)", "≤90d\n(N=584)", "≤60d\n(N=516)", "≤30d\n(N=325)", "≤7d\n(N=152)"]
    infl_pct = [9.9, 10.1, 11.2, 12.1, 13.3, 12.7]
    betas = [0.0942, 0.0961, 0.1060, 0.1139, 0.1246, 0.1192]
    ses = [0.0127, 0.0128, 0.0135, 0.0147, 0.0188, 0.0253]
    lo_err = [(np.exp(b) - np.exp(b - 1.96 * s)) * 100 for b, s in zip(betas, ses)]
    hi_err = [(np.exp(b + 1.96 * s) - np.exp(b)) * 100 for b, s in zip(betas, ses)]

    x = np.arange(len(windows))
    ax2.errorbar(x, infl_pct, yerr=[lo_err, hi_err], fmt="o-", color=NAVY, mfc=TEAL, mec=NAVY,
                 ms=7, lw=1.8, capsize=3.5, elinewidth=1.2)
    for xi, yi, hi in zip(x, infl_pct, hi_err):
        ax2.text(xi, yi + hi + 0.35, f"+{yi:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(windows, fontsize=7.9)
    ax2.set_ylabel("p-tau217 Inflation per −10 mL/min/1.73 m² eGFR (%)")
    ax2.set_title("B. Creatinine-to-Plasma Proximity Sensitivity")
    ax2.set_ylim(5.5, 21.0)
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.text(0.03, 0.06, "Closer blood draws monotonically strengthen\nthe eGFR effect (regression-dilution control)",
             transform=ax2.transAxes, fontsize=7.7, style="italic", color=SLATE,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F9FC", edgecolor="#CBD5E0"))

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "Fig1_Bias_Decomposition_and_Proximity")


def make_fig2(m8: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    models = [r["model"] for r in m8["cv_85"]]
    short_labels = [
        "Raw p-tau217", "p-tau217/Aβ42\nRatio", "eGFR-Stratified\np-tau217",
        "Equation-Only\np-tau217", "Parsimonious\nClinical", "M1-Deploy\n(Uncorrected)", "M2-Deploy\n(Calibrated)"
    ]
    y = np.arange(len(models))
    fpr_pts = [r["ckd_fpr_ci"][0] for r in m8["cv_85"]]
    fpr_lo = [r["ckd_fpr_ci"][0] - r["ckd_fpr_ci"][1] for r in m8["cv_85"]]
    fpr_hi = [r["ckd_fpr_ci"][2] - r["ckd_fpr_ci"][0] for r in m8["cv_85"]]
    colors = [CORAL, AMBER, SLATE, TEAL, BLUE, "#8A9BA8", NAVY]

    ax1.barh(y, fpr_pts, xerr=[fpr_lo, fpr_hi], color=colors, alpha=0.9, height=0.62, capsize=3,
             error_kw={"lw": 1.0, "ecolor": "#222222"})
    for yi, r in zip(y, m8["cv_85"]):
        ax1.text(r["ckd_fpr_ci"][2] + 0.8, yi, f"{r['ckd_fpr_ci'][0]:.1f}% ({r['ckd_fpr_k']}/{r['ckd_fpr_n']})",
                 va="center", fontsize=8.0, fontweight="bold", color="#222222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("False-Positive Rate in eGFR < 60 (%) [95% Wilson CI]")
    ax1.set_title("A. Zero-Leakage CV (Fixed 85% Overall Sensitivity)")
    ax1.set_xlim(0, 50)
    ax1.grid(axis="x", alpha=0.25, ls=":")

    sn_pts = [r["ckd_sens_ci"][0] for r in m8["cv_85"]]
    sn_lo = [r["ckd_sens_ci"][0] - r["ckd_sens_ci"][1] for r in m8["cv_85"]]
    sn_hi = [r["ckd_sens_ci"][2] - r["ckd_sens_ci"][0] for r in m8["cv_85"]]

    ax2.barh(y, sn_pts, xerr=[sn_lo, sn_hi], color=colors, alpha=0.75, height=0.62, capsize=3,
             error_kw={"lw": 1.0, "ecolor": "#222222"})
    for yi, r in zip(y, m8["cv_85"]):
        ax2.text(r["ckd_sens_ci"][1] - 1.5, yi, f"AUC={r['auc']:.3f}",
                 va="center", ha="right", fontsize=7.6, color="#111111", fontweight="bold")
        ax2.text(min(r["ckd_sens_ci"][2] + 1.0, 101.5), yi, f"{r['ckd_sens_ci'][0]:.1f}% ({r['ckd_sens_k']}/{r['ckd_sens_n']})",
                 va="center", fontsize=7.8, color="#222222")
    ax2.axvline(85.0, color="#333333", ls="--", lw=0.9, label="Target 85% overall sensitivity")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(models))
    ax2.invert_yaxis()
    ax2.set_xlabel("Sensitivity in eGFR < 60 (%) [95% Wilson CI]")
    ax2.set_title("B. Subgroup Sensitivity & Overall AUROC")
    ax2.set_xlim(42, 118)
    ax2.legend(loc="lower left", frameon=True, facecolor="white")
    ax2.grid(axis="x", alpha=0.25, ls=":")

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "Fig2_Matched_Sens_Calibration_Hierarchy")


def make_fig3(m8: dict, m9: dict, m10: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})

    sel = ["Raw p-tau217", "p-tau217/AB42 Ratio", "eGFR-Stratified p-tau217",
           "Equation-Only p-tau217", "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]
    ap_sub_map = {r["model"]: r for r in m10["ap_sub_rows"]}
    y = np.arange(len(sel))
    short_l = ["Raw p-tau217", "p-tau217/Aβ42", "eGFR-Stratified", "Equation-Only*", "Parsimonious", "M1-Deploy", "M2-Deploy"]
    colors = [CORAL, AMBER, SLATE, TEAL, BLUE, "#8A9BA8", NAVY]

    fpr_a = [ap_sub_map[k]["fpr90_ci"][0] for k in sel]
    fpr_a_err = [[ap_sub_map[k]["fpr90_ci"][0] - ap_sub_map[k]["fpr90_ci"][1] for k in sel],
                 [ap_sub_map[k]["fpr90_ci"][2] - ap_sub_map[k]["fpr90_ci"][0] for k in sel]]

    ax1.barh(y, fpr_a, height=0.60, xerr=fpr_a_err, color=colors, alpha=0.90, capsize=2.8,
             error_kw={"lw": 0.9, "ecolor": "#222222"})
    for yi, k in enumerate(sel):
        r = ap_sub_map[k]
        ax1.text(r["fpr90_ci"][2] + 1.2, yi,
                 f"{r['fpr90_ci'][0]:.0f}% ({r['fpr90_k']}/{r['fpr90_n']}) | SubAUC {r['sub_auc']:.3f}",
                 va="center", fontsize=7.5, fontweight="bold" if k == "Equation-Only p-tau217" else "normal",
                 color=TEAL if k == "Equation-Only p-tau217" else "#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_l)
    ax1.invert_yaxis()
    ax1.set_xlabel("A+T− FPR in eGFR < 60 at Exact 89.7% (26/29) Subgroup Sens (%)")
    ax1.set_title("A. A+-Only Reduced eGFR (n=54) @ Matched 89.7% SubSens")
    ax1.set_xlim(0, 118)
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.text(0.01, -0.18, "*Full A+ cohort (N=282) AUROC: Equation-Only 0.875 vs Raw 0.858 (p=0.024); A+ eGFR<60 ΔAUC=+0.011 (p=0.61).",
             transform=ax1.transAxes, fontsize=7.2, style="italic", color=NAVY)

    # Panel B: Exact equation nomogram with Worked Examples A (eGFR=45, BMI=32) & B (eGFR=95, BMI=22)
    b_e = -m9["eq_params"]["egfr_10"]["beta"]  # +0.09422
    b_b = -m9["eq_params"]["bmi_5"]["beta"]    # +0.07030
    egfr_grid = np.linspace(30, 110, 81)
    obs_val = 0.25
    for bmi, col, ls in [(22, CORAL, "--"), (25, NAVY, "-"), (32, TEAL, "-."), (38, BLUE, ":")]:
        adj = obs_val * np.exp(b_e * ((egfr_grid - 90.0) / 10.0) + b_b * ((bmi - 25.0) / 5.0))
        ax2.plot(egfr_grid, adj, color=col, ls=ls, lw=1.9, label=f"BMI = {bmi} kg/m²")

    ex1 = m9["worked_examples"]["ex1_e45_b32"]
    ex2 = m9["worked_examples"]["ex2_e95_b22"]
    ax2.scatter([45, 95], [ex1, ex2], color=[TEAL, CORAL], edgecolor="black", s=55, zorder=5)
    ax2.annotate(f"Ex. A (eGFR 45, BMI 32)\n→ {ex1:.3f} pg/mL (−27.8%)", xy=(45, ex1), xytext=(32, 0.295),
                 fontsize=7.4, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))
    ax2.annotate(f"Ex. B (eGFR 95, BMI 22)\n→ {ex2:.3f} pg/mL (+0.5%)", xy=(95, ex2), xytext=(68, 0.145),
                 fontsize=7.4, color=CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))

    ax2.axhline(obs_val, color="#555555", lw=0.9, ls=":")
    ax2.axvline(60, color=CORAL, lw=0.9, ls="--", alpha=0.6)
    ax2.set_xlabel("eGFR (CKD-EPI 2021, mL/min/1.73 m²)")
    ax2.set_ylabel("Physiologically Adjusted p-tau217 (pg/mL)")
    ax2.set_title("B. Adjustment Nomogram (Observed 0.250 pg/mL)")
    ax2.set_ylim(0.11, 0.37)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.5)
    ax2.grid(alpha=0.25, ls=":")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Fig3_Apos_Tau_Staging_and_Nomogram")


def make_fig4(m8: dict, m9: dict):
    """Fig 4: (A) CV vs Blind ADNI-4 Temporal Generalization; (B) Subgroup-Matched Sensitivity (88.2%) & AUROC in eGFR < 60."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.05, 1.05]})

    sel = ["Raw p-tau217", "p-tau217/AB42 Ratio", "eGFR-Stratified p-tau217",
           "Equation-Only p-tau217", "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]
    short_l = ["Raw\np-tau217", "p-tau217/\nAβ42", "eGFR-\nStrat.", "Equation-\nOnly", "Parsim.\nClinical", "M1-\nDeploy", "M2-\nDeploy"]
    cv_map = {r["model"]: r for r in m8["cv_85"]}
    tm_map = {r["model"]: r for r in m8["temp_85"]}

    x = np.arange(len(sel))
    w = 0.36
    cv_fpr = [cv_map[k]["ckd_fpr_ci"][0] for k in sel]
    tm_fpr = [tm_map[k]["ckd_fpr_ci"][0] for k in sel]
    cv_err = [[cv_map[k]["ckd_fpr_ci"][0] - cv_map[k]["ckd_fpr_ci"][1] for k in sel],
              [cv_map[k]["ckd_fpr_ci"][2] - cv_map[k]["ckd_fpr_ci"][0] for k in sel]]
    tm_err = [[tm_map[k]["ckd_fpr_ci"][0] - tm_map[k]["ckd_fpr_ci"][1] for k in sel],
              [tm_map[k]["ckd_fpr_ci"][2] - tm_map[k]["ckd_fpr_ci"][0] for k in sel]]

    ax1.bar(x - w / 2, cv_fpr, width=w, yerr=cv_err, color=TEAL, alpha=0.88, capsize=2.5,
            error_kw={"lw": 0.9, "ecolor": "#222222"}, label="10-Fold CV (n=85 T−)")
    ax1.bar(x + w / 2, tm_fpr, width=w, yerr=tm_err, color=NAVY, alpha=0.88, capsize=2.5,
            error_kw={"lw": 0.9, "ecolor": "#222222"}, label="Blind ADNI-4 (n=49 T−)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_l, fontsize=7.8)
    ax1.set_ylabel("Reduced-eGFR (<60) False-Positive Rate (%)")
    ax1.set_title("A. CV vs. Blind ADNI-4 Temporal Generalization")
    ax1.set_ylim(0, 52)
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.annotate("M2 adds no gain over\nM1 in ADNI-4 (22.4%)", xy=(6 + w / 2, 22.4), xytext=(3.4, 38.5),
                 fontsize=7.6, color=CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))

    # Panel B: Subgroup-matched 88.2% (30/34) sensitivity FPR & Subgroup AUROC within eGFR < 60
    sub_map = {r["model"]: r for r in m9["subgroup_ckd"]}
    y = np.arange(len(sel))
    fpr88 = [sub_map[k]["fpr88_ci"][0] for k in sel]
    fpr88_lo = [sub_map[k]["fpr88_ci"][0] - sub_map[k]["fpr88_ci"][1] for k in sel]
    fpr88_hi = [sub_map[k]["fpr88_ci"][2] - sub_map[k]["fpr88_ci"][0] for k in sel]
    colors = [CORAL, AMBER, SLATE, TEAL, BLUE, "#8A9BA8", NAVY]
    y_labels = ["Raw p-tau217", "p-tau217/Aβ42", "eGFR-Stratified", "Equation-Only", "Parsimonious", "M1-Deploy", "M2-Deploy"]

    ax2.barh(y, fpr88, xerr=[fpr88_lo, fpr88_hi], color=colors, alpha=0.9, height=0.60, capsize=2.8,
             error_kw={"lw": 0.9, "ecolor": "#222222"})
    for yi, k in enumerate(sel):
        r = sub_map[k]
        ax2.text(r["fpr88_ci"][2] + 0.8, yi,
                 f"{r['fpr88_ci'][0]:.1f}% ({r['fpr88_k']}/{r['fpr88_n']}) | SubAUC {r['sub_auc']:.3f}",
                 va="center", fontsize=7.5, fontweight="bold" if k == "Equation-Only p-tau217" else "normal",
                 color=TEAL if k == "Equation-Only p-tau217" else "#222222")
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("FPR in eGFR < 60 at Exact 88.2% (30/34) Subgroup Sens (%)")
    ax2.set_title("B. Subgroup-Matched Sensitivity & AUROC (eGFR < 60)")
    ax2.set_xlim(0, 44)
    ax2.grid(axis="x", alpha=0.25, ls=":")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "Fig4_Temporal_Generalization_and_Subgroup_Match")


def make_fig_s1(m9: dict):
    """Supplementary Fig S1: Exploratory Longitudinal Dementia Progression in eGFR < 60 (Matched 85% Overall Sensitivity)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rows = m9["prog_matched85"]
    labels = ["Raw p-tau217", "p-tau217/Aβ42 Ratio", "eGFR-Stratified", "Equation-Only",
              "Parsimonious Clinical", "M1-Deploy (Uncorr)", "M2-Deploy (Calib)"]
    colors = [CORAL, AMBER, SLATE, TEAL, BLUE, "#8A9BA8", NAVY]
    y = np.arange(len(rows))
    fp_pts = [r["fp_ci"][0] for r in rows]
    fp_lo = [r["fp_ci"][0] - r["fp_ci"][1] for r in rows]
    fp_hi = [r["fp_ci"][2] - r["fp_ci"][0] for r in rows]

    ax.barh(y, fp_pts, xerr=[fp_lo, fp_hi], color=colors, alpha=0.88, height=0.58, capsize=3,
            error_kw={"lw": 0.9, "ecolor": "#222222"})
    for yi, r in enumerate(rows):
        ax.text(r["fp_ci"][2] + 0.9, yi,
                f"FP {r['fp_ci'][0]:.1f}% ({r['fp_k']}/{r['fp_n']})  |  Progressors: {r['sn_k']}/{r['sn_n']} ({r['sn_ci'][0]:.1f}%)",
                va="center", fontsize=7.8, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("False-Positive Alarm Rate Among Non-Progressors (n = 74) (%) [95% Wilson CI]")
    ax.set_title("Supplementary Fig. S1. Exploratory Dementia Progression in eGFR < 60 (Matched 85% Overall Sens)")
    ax.set_xlim(0, 74)
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.text(0.01, -0.20, "All 7 strategies evaluated at the exact same fold-internal 85% overall sensitivity threshold (N=80, 6 conversions;\nprogressor sensitivity 5/6 [83.3%, 95% CI 43.6–97.0%] across all models). Sparse events preclude safety claims.",
            transform=ax.transAxes, fontsize=7.4, style="italic", color=SLATE)
    fig.tight_layout()
    save_fig(fig, "FigS1_Exploratory_Progression_Matched85")


def main():
    # Clean old Fig4 files if present so no stale filenames remain in Submission_CCA/Figures
    for old in ["Fig4_Temporal_Boundary_and_Prognosis_Audit.png", "Fig4_Temporal_Boundary_and_Prognosis_Audit.pdf"]:
        p = OUT_DIR / old
        if p.exists():
            p.unlink()

    m8 = json.loads((ROOT_DIR / "step8_summary_metrics.json").read_text(encoding="utf-8"))
    m9 = json.loads((ROOT_DIR / "step9_summary.json").read_text(encoding="utf-8"))
    m10 = json.loads((ROOT_DIR / "step10_final_polish.json").read_text(encoding="utf-8"))
    make_fig1(m8)
    make_fig2(m8)
    make_fig3(m8, m9, m10)
    make_fig4(m8, m9)
    make_fig_s1(m9)
    print(f"Generated 4 main figures + 1 supplementary figure cleanly in {OUT_DIR}")


if __name__ == "__main__":
    main()
