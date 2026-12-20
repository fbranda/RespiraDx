# RespiraDx — STEP 04: exploratory diagnostic modeling

## Reproduce
From a directory containing `RespiraDx_STEP03.zip`:
```
python 04_model.py RespiraDx_STEP03.zip --out results/step04
python 05_figures.py results/step04
```
Dependencies: Python, numpy, pandas, scipy, scikit-learn, matplotlib, threadpoolctl.
Seed: 2026. Data archive not redistributed here. All GSM records and predictions are derived from supplied public GEO datasets.

## Design
Primary endpoint: bacterial–viral coinfection vs viral infection in PREDICT-19 (451 subjects, 55 positive). A nested five-fold stratified design was used with four-fold inner selection over top 25/100/300 genes and L2 logistic regression C=0.01/0.1/1, maximizing mean inner-fold average precision. Gene screening used an absolute Welch-like standardized mean difference, followed by training-only scaling. Platt calibration and the threshold targeting at least 90% sensitivity were fit on selected-model inner out-of-fold predictions. Final model was trained on the entire primary development cohort before scoring external cohorts. Inner calibration is not an independent calibration sample; held-out evaluation is essential. Random forest and site/accession-only comparators have fixed hyperparameters and use 0.5 thresholds; compare AUROC/AP/Brier rather than threshold metrics at unequal operating points. No external labels were used for model selection, but the gene universe was defined by shared platform availability. Country-held-out tests only include countries with both classes; training includes all other eligible subjects.

## Main observations
Internal AUROC 0.766; AUPRC 0.351; sensitivity 50/55; specificity 152/396. Site/accession-only AUROC 0.800. External microarray coinfection AUROC 0.470; 0/25 positives classified positive at the frozen threshold. Pediatric definite etiology is exploratory and differs from the training endpoint. AUPRC is prevalence dependent. The score is not a clinically validated probability of bacterial infection.

## Interpretation and limitations
The microarray external validation failed. This cannot be attributed uniquely to assay platform because cohorts differ in patients, etiologies and reference labels. The retrospective confidence-ranked risk–coverage curve is not an independently validated prospective abstention policy. The bootstrap intervals for internal out-of-fold predictions are conditional on those predictions and do not account for refitting; the stratified bootstrap of sensitivity/specificity is degenerate at observed boundary values. Use threshold_exact_intervals.csv for exact binomial external sensitivity/specificity intervals, not the degenerate bootstrap intervals. Internal exact binomial intervals do not capture training dependence. The baseline model's higher AUROC is evidence of potential confounding, not proof of causal confounding. All results are exploratory; subsequent analysis using these external labels for methodological choices must be labeled post hoc and evaluated in a new untouched cohort where possible. No antibiotic recommendations or clinical utility claims are supported by this analysis. No differential expression or pathway enrichment, established signature benchmarking, XGBoost, or decision-curve analysis was performed in this step.
