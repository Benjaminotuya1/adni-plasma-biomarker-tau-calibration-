# Physiological Calibration of Plasma Biomarkers for Biological Tau-PET Staging and Clinical Progression in Alzheimer Disease

Official reproducible analysis pipeline, bedside physiological correction lookup grid, and publication figures for:

> **Physiological Calibration of Plasma Biomarkers for Biological Tau-PET Staging and Clinical Progression in Alzheimer Disease**  
> **Benjamin Goodluck Otuya** (ORCID: [0009-0005-9583-6728](https://orcid.org/0009-0005-9583-6728))  
> Ahmadu Bello University, Zaria, Kaduna State, Nigeria  
> Contact: otuyabenjamin2000@gmail.com

![Graphical Highlight](figures/Graphical_Highlight.png)

## Key Findings
- **Peripheral Physiological Confounding (`N = 668` primary FTP cohort):** Lower eGFR artificially inflates plasma p-tau217 (`β = −0.152`; `+34.0%` at eGFR 60 vs. 90 mL/min/1.73m²) and NfL (`β = −0.256`), whereas higher BMI dilutes p-tau217 (`β = −0.066`; `−13.8%` at BMI 35 vs. 25 kg/m²), GFAP (`β = −0.139`), and NfL (`β = −0.119`); `Aβ42/Aβ40` is unaffected (`p > 0.92`). In ADNI-4 (`n = 354`), cystatin C eGFR dominates creatinine eGFR (`joint β = −0.28 vs. −0.06`).
- **CKD Bias Elimination & Blind Cross-Tracer Validation:** Physiologically calibrated ordinal staging reduces CKD false-positive tau-positivity from `24.4%` (naive cutoffs) and `11.1%` (uncalibrated Model 1) to `3.3%` (Model 2) under 10-fold site-grouped CV — and achieves **`0.0%` CKD false-positive tau-positivity** on unseen second-generation MK-6240/PI-2620 scans (`n = 151`).
- **Longitudinal Prognostic Safety (`N = 488` non-demented follow-up):** Reduces non-progressor CKD prognostic false alarms from `27.0%` to `6.8%` without sacrificing sensitivity.

## Repository Structure
```text
├── ADNI_Plasma_Biomarker_Calibration_Full_Pipeline.ipynb   # All-in-one Jupyter Notebook
├── scripts/
│   ├── step1_build_master_and_drift.py
│   ├── step2_modeling_and_calibration.py
│   ├── step3_sensitivity_and_figures.py
│   ├── step4_xgboost_shap_and_prognosis.py
│   ├── step5_comprehensive_upgrades.py
│   └── step6_cross_tracer_validation.py
├── tables/
│   └── practical_correction_lookup_grid.csv                # Aggregate bedside correction grid (no patient data)
├── figures/
│   ├── Graphical_Highlight.png
│   └── Figure_1..5.png
├── requirements.txt
└── LICENSE
```

## ADNI Data Access & Compliance
Per the ADNI Data Use Agreement, **no individual-level participant data are distributed in this repository**. Qualified researchers may request access to the source ADNI-3/ADNI-4 datasets at [adni.loni.usc.edu](https://adni.loni.usc.edu/), place the downloaded tables in a local `Data/` directory, and execute [`ADNI_Plasma_Biomarker_Calibration_Full_Pipeline.ipynb`](ADNI_Plasma_Biomarker_Calibration_Full_Pipeline.ipynb) or the scripts in `scripts/`.
