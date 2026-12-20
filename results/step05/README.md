# RespiraDx STEP 05 — Post-hoc robustness analyses

Run with Python, pandas, numpy, scikit-learn and threadpoolctl:

```
python 06_robustness.py RespiraDx_STEP03.zip RespiraDx_STEP04 results/step05
```

The second argument is the directory containing STEP 04's `04_model.py`, `predictions.csv` and `final_model_genes.csv`. The supplied STEP 03 archive is not redistributed.

## Design
All analyses are post hoc, after external performance from STEP 04 was observed. Fixed-model five-fold CV uses the same splits as STEP 04 and no hyperparameter tuning. Feature screening/scaling are repeated within each training fold. Relative-order model selects 10 genes with the largest and 10 with the smallest case-control mean rank differences, then uses 100 binary comparisons (ties coded zero), standardized and fitted with L2 logistic regression (C=0.1). Within-stratum screening uses the absolute correlation of gene ranks and labels after demeaning within country/accession strata in training data only, selects 25 genes and trains a standardized L2 logistic regression (C=0.1) on original ranks. This adjusts screening, not all potential confounding. Both models are evaluated on held-out countries and external cohorts after fitting on all development subjects. No new clinical thresholds or probability calibration are estimated.

Fixed literature-inspired rank contrasts: rank(FAM89A)-rank(IFI44L) and rank(PI3)-rank(IFI44L), higher interpreted as more bacterial-like. These are not exact published scores or clinical assays. References: Herberg et al., JAMA 2016, doi:10.1001/jama.2016.11236; 2021 Lancet Digital Health two-transcript classifier, PMID 34325854. The latter is a different RT-PCR model; only gene identities and direction are used here.

Within-stratum AUROC is weighted by the number of positive-negative pairs within country/accession strata of the existing STEP 04 pooled OOF scores. Scores from different folds can differ in calibration, including the metadata-only model (constant within stratum and within fold); these are descriptive, not hypothesis tests. The distance diagnostic is the root mean square standardized deviation of the 25 selected STEP 04 ranks relative to their development means/scales. Cutoff is the empirical 95th percentile of the in-sample development distances, not an independently calibrated OOD or abstention threshold. All external GSE60244 samples in the two evaluated subsets are flagged. This demonstrates feature shift, not its cause or proof of a clinically valid abstention mechanism. Pediatric etiology is a different endpoint and small (31 bacterial, 6 viral). External cohorts already inspected are not untouched confirmatory data.

## Files
`performance.csv`, `predictions.csv`, `feature_shift.csv`, `within_stratum_auc.csv`, `within_stratum_summary.csv`, `run.log`, `06_robustness.py`.
