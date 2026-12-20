# RespiraDx — Supplementary materials

All files are derived from the supplied experimental results; missing values in metrics are undefined rather than zero. The complete result tables retain their original file names and column names. No synthetic observations have been introduced.

## Supplementary figures (in ../figures)

- Figure S1: Distribution of predicted probabilities (`score_distribution.png`).
- Figure S2: Retrospective risk–coverage analysis (`risk_coverage.png`).
- Figure S3: Diagnostic transportability across holdouts and independent cohorts (`transportability.png`).
- Figure S4: Volcano plot of adjusted gene associations (`volcano.png`).
- Figure S5: Sensitivity to geographical/technical adjustment (`confounding_effects.png`).
- Figure S6: Pediatric rank-association concordance (`rank_GSE261482_definite_concordance.png`). The pediatric endpoint differs from the primary endpoint.
- Figure S7: Hallmark custom weighted preranked enrichment across representations (`hallmark_gsea_heatmap.png`). Signed normalized ES is based on the mean absolute random-set null, not conventional GSEA NES.
- Figure S8: Internal decision curve analysis (`decision_curve_nested_5fold.png`). Hypothetical net benefit only.

## Supplementary tables and electronic outputs

- Table S1 (step03): expression harmonization summary, shared gene mapping, count QC and provenance.
- Table S2 (step04/performance.csv): primary classifier and fixed comparator performance.
- Table S3 (step04/fold_performance.csv, model_selection.csv): fold performance and selected configurations.
- Table S4 (step04/bootstrap_intervals.csv, threshold_exact_intervals.csv): conditional bootstrap and exact binomial intervals.
- Table S5 (step04/final_model_genes.csv, final_model_parameters.json): frozen model coefficients, scaling, calibration and threshold.
- Table S6 (step04/predictions.csv, risk_coverage.csv, exploratory_scores.csv): prediction-level and retrospective selective evaluation outputs.
- Table S7 (step05/performance.csv, predictions.csv): post hoc representation and literature-inspired rank contrasts.
- Table S8 (step05/within_stratum_auc.csv, within_stratum_summary.csv, feature_shift.csv): within-stratum comparison and exploratory distance diagnostic.
- Table S9 (step06/analysis_summary.csv, stratum_counts.csv, designs.json): gene-association design and summaries.
- Table S10 (step06/predict_*.csv, predict_stratum_effects.csv.gz, candidate_genes_all.csv): gene-level estimates and sensitivity analyses.
- Table S11 (step06/normalization_sensitivity.csv, median_ratio_size_factors.csv, sensitivity_concordance.csv): normalization sensitivity.
- Table S12 (step06/rank_*.csv): cross-cohort rank association estimates and concordance.
- Table S13 (step07/pathway_universe.csv, pathway_summary.csv, pathway_sample_scores.csv): functional association outputs.
- Table S14 (step07/pathway_cross_cohort.csv, pathway_concordance.csv): pathway concordance.
- Table S15 (step07/hallmark_preranked_gsea.csv, competitive_rank_enrichment.csv): custom exploratory enrichment.
- Table S16 (step08/paired_bootstrap.csv): paired bootstrap comparisons of fixed predictions.
- Table S17 (step08/gene_stability.csv, selection_overlap.csv): resampling stability.
- Table S18 (step08/additional_model_performance.csv, additional_predictions.csv, hallmark_model_sets.csv): pathway and covariate classifiers.
- Table S19 (step08/domain_summary.csv, domain_predictions.csv): split-calibrated gate.
- Table S20 (step08/decision_curve.csv): hypothetical net benefit by threshold.
- Table S21 (step08/candidate_nb2.csv): targeted negative-binomial sensitivity analysis, not independent biomarker confirmation.

Each step also includes its original README where available. See the separate reproducibility package for source code and execution instructions. Recheck source data terms and author/institutional approvals before public redistribution of any sample-level derivative files.
