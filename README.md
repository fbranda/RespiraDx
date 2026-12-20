# RespiraDx

Dissociation Between Biological Reproducibility and Diagnostic Transportability of Host Transcriptomic Signatures for Bacterial Coinfection in Respiratory Infections.

Research-only computational evaluation framework; not a clinical diagnostic tool. The original model's external validation failed. All alternative representation, association, functional and domain-gate analyses were post hoc. See the manuscript and step READMEs for limitations.

## Setup
Python 3.13.5 was used for the main analysis. Install dependencies in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The `results/step03`–`results/step08` directories contain original analytical outputs (including CSV files, model settings and provenance). `figures/` contains the original result plots plus a new cohort-flow diagram. The data matrices and MSigDB GMT collections are not redistributed. The source studies are available from NCBI GEO (GSE217948, GSE282464, GSE60244 and GSE261482); GENCODE release 44 and GPL10558 annotation were used. MSigDB 2025.1.Hs Hallmark, Reactome and GO BP collections should be obtained separately from their official source. Confirm applicable data use terms before redistribution. This archive is prepared for potential publication by the investigator; no remote GitHub repository or license has been created or asserted.

## Reproduction using existing analysis input archives

Place the original `RespiraDx_STEP03.zip`, `RespiraDx_STEP06.zip` and `RespiraDx_STEP07.zip` from the investigator's workflow in the repository root. The first contains rank matrices and metadata; the second contains original expression matrices; the third contains GMT collections. Run from the repository root:

```sh
mkdir -p work
# The STEP08 script expects the original directory names at the input root.
python scripts/04_model.py RespiraDx_STEP03.zip --out RespiraDx_STEP04
python scripts/05_figures.py RespiraDx_STEP04
cp scripts/04_model.py RespiraDx_STEP04/
python scripts/06_robustness.py RespiraDx_STEP03.zip RespiraDx_STEP04 RespiraDx_STEP05
python scripts/07_differential_expression.py RespiraDx_STEP06.zip RespiraDx_STEP06_results
python scripts/08_normalization_sensitivity.py RespiraDx_STEP06.zip RespiraDx_STEP06_results
(cd RespiraDx_STEP06_results && zip -q -r ../RespiraDx_STEP06_results.zip .)
python scripts/09_functional_enrichment.py RespiraDx_STEP07.zip RespiraDx_STEP03.zip RespiraDx_STEP06_results.zip RespiraDx_STEP07_results --permutations 3000
python scripts/10_final_validation.py --root . --out RespiraDx_STEP08_results
python scripts/11_candidate_count_sensitivity.py --root . --out RespiraDx_STEP08_results
python scripts/12_summary_figures.py RespiraDx_STEP08_results
```

`04_model.py` and `06_robustness.py` have been preserved as executed. `05_figures.py` also creates the exact threshold intervals. The commands here reflect the original scripts; this packaged sequence has not been rerun from scratch during manuscript assembly. Original outputs were used in the paper.

## Rebuilding the inputs

The original data-curation scripts are `02_build_manifest.py` and `03_build_expression.py`. Obtain the raw files in `data/raw`, including both extracted HTSeq count archives (`GSE217948_counts/`, `GSE282464_counts/`), the PREDICT-19 clinical and quality Excel supplements, the four GEO series matrices, pediatric raw count CSV, GPL10558 annotation and `gencode.v44.annotation.gtf.gz`.

Run `python scripts/02_build_manifest.py --root .` and `python scripts/03_build_expression.py --root .`. Then package the rank matrices, metadata, `common_genes.csv` and audit outputs with the original STEP03 ZIP naming convention; package the count and microarray matrices, metadata and `common_genes.csv` for STEP06. The precise required files are documented by the script input readers and `results/step03` audit. Keep the original inputs and their checksums with the study record.

The manuscript source in `manuscript/template.tex` compiles in free-format mode without the MDPI class. Use the separate Overleaf submission archive for the publisher-class version. Authorship, declarations, code release and all results require investigator verification before submission.
