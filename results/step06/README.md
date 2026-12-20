# RespiraDx STEP 06: exploratory gene-level associations

Run from the directory containing both scripts:
```
python 07_differential_expression.py /path/to/RespiraDx_STEP06.zip /path/to/results
python 08_normalization_sensitivity.py /path/to/RespiraDx_STEP06.zip /path/to/results
```
Python 3.11+ recommended. Dependencies: numpy, pandas, scipy, matplotlib (exact versions in provenance.json).

## Design
All analyses are post hoc. Main contrast: bacterial–viral coinfection vs viral infection in PREDICT-19. Only country–accession strata with both labels enter the primary association model (376 subjects, 55 positive). The gene universe is the 17,593 shared protein-coding genes; abundance filter CPM >=1 in >=10% of primary subjects leaves 12,185 genes. CPM denominator is total gene count across the original matrix. Outcome is log2(CPM+0.5). OLS with country–accession fixed effects and HC3 standard errors; two-sided t reference and BH adjustment within each analysis. Sensitivity analyses use the same tested gene universe, with demographics (complete case), low-mapping exclusion and unadjusted models. Per-stratum estimates are descriptive, particularly with small strata. Median-ratio sensitivity uses the shared genes expressed (>0) in all 376 subjects to derive factors, then log2(count/size_factor+0.5). This is not a DESeq2 negative-binomial analysis. Coefficients are differences of transformed expression, not absolute per-cell transcription changes.

Cross-cohort concordance uses sample-wise fractional ranks across the 17,593 shared genes followed by the same abundance filter. GSE60244 age and sex adjusted; pediatric definite bacterial vs definite viral unadjusted (31 vs 6); these endpoints are not equivalent. Concordance is descriptive, not a significance test, and genes are correlated. No external cohort was used to fit the main association model, but the analysis was designed after observing previous external classifier results. BH q-values are exploratory, not proof of clinical biomarkers. Residual clinical, cell composition, pathogen and processing confounding remains. Count-based models and functional enrichment are not included. The runtime startup warning, if present, concerns an unrelated spreadsheet initialization; the analysis process completed with exit code 0.

## Outputs
Full gene tables with effects, HC3 SE, nominal p, BH q and 95% nominal intervals; summary and sensitivity comparisons; per-stratum estimates; rank concordance; five 300 DPI figures; input SHA-256 and software versions.
