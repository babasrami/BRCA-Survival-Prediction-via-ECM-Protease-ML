# Breast Cancer ECM Protease Survival Analysis Pipeline

A reproducible survival-analysis repository for the TCGA BRCA ECM protease workflow described in the manuscript.

## Overview

This project performs:

- univariate Cox screening of ECM protease expression features
- subtype-stratified Cox regression
- multi-model survival comparison across CoxPH, CoxNet, Random Survival Forest, and Gradient Boosting Survival Analysis
- five-fold cross-validation of the final Random Survival Forest
- RSF-based risk stratification
- manuscript-ready figures, tables, and serialized model artifacts

## Repository structure

```text
breast-cancer-ecm-survival-repo/
├── data/
│   └── .gitkeep
├── src/
│   └── breast_cancer_ecm_survival/
│       ├── __init__.py
│       └── pipeline.py
├── tests/
│   └── test_pipeline_utils.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
├── pyproject.toml
├── README.md
├── requirements.txt
├── requirements-dev.txt
└── run_pipeline.py
```

## Expected input

Place your cohort file as `Data.xlsx` in the repository root, or pass a custom path with `--data`.

The script automatically tries to detect these columns using common naming conventions:

- survival status: `vital_status`, `event`, `os_status`, or `status`
- survival time: `os_days`, `time`, `days_to_death`, or `days`
- subtype: `pam50`, `molecular_subtype`, or `subtype`
- age: `age`
- stage: `stage`
- protease expression: columns containing `MMP` or `ADAM`, preferably with `_pTPM`

## Installation

### Option 1: pip

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Option 2: direct editable install

```bash
pip install -e .
```

## Usage

Run with defaults:

```bash
python run_pipeline.py
```

Run with an explicit dataset path:

```bash
python run_pipeline.py --data path/to/Data.xlsx
```

Run with custom output directories:

```bash
python run_pipeline.py \
  --data Data.xlsx \
  --base-dir results_survival_pipeline \
  --output-dir Results
```

## Outputs

Two output trees are created:

- `results_survival_pipeline/` for intermediate figures, models, logs, and tables
- `Results/` for manuscript-facing copies of tables, figures, and the final RSF model artifact

Examples of generated files include:

- `univariate_cox_ranking.csv`
- `subtype_specific_cox.csv`
- `model_comparison.csv`
- `rsf_cv_folds.csv`
- `rsf_feature_importance.csv`
- `analysis_dataset_with_risk.csv`
- `pipeline_summary.json`
- `final_integrative_rsf.joblib`

## Notes for GitHub

- `Data.xlsx` is intentionally excluded from version control.
- Generated results directories are ignored by default.
- Add a license file before publishing if you want others to reuse the code openly.

## Suggested first commit

```bash
git init
git add .
git commit -m "Initial commit: ECM protease survival analysis pipeline"
```

## Citation

If you use this repository in your manuscript or thesis, cite the corresponding paper and acknowledge the Matrix Pathobiochemistry Research Group, Department of Chemistry, University of Patras.


## Development

Run the lightweight tests locally:

```bash
pip install -r requirements-dev.txt
pip install -e .
pytest -q
```
