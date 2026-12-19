# Reproducible attrition baseline

This optional baseline adds a transparent, dataset-agnostic evaluation path. It does **not** replace the original dissertation pipeline or claim to reproduce the historical metrics in the repository README.

## Setup

Use a dedicated environment so the existing dashboard dependencies are not changed:

```bash
python -m venv .venv-attrition
source .venv-attrition/bin/activate  # Windows: .venv-attrition\\Scripts\\activate
python -m pip install -r requirements-attrition-repro.txt
```

## Run the public synthetic example

```bash
python reproducibility/attrition_baseline.py reproducibility/example_attrition.csv --target Attrition --output example_metrics.json
pytest -q tests/test_reproducible_baseline.py
```

The CSV is a tiny synthetic software fixture, not an empirical HR dataset and not suitable for drawing scientific conclusions.

## Run on a locally held dataset

```bash
python reproducibility/attrition_baseline.py /path/to/private_hr_data.csv --target Attrition --drop-columns EmployeeNumber,EmployeeId --random-state 42 --output local_metrics.json
```

Do not commit private employee-level records or generated reports containing personal data. Inspect feature columns for identifiers, post-outcome variables, proxies and other domain-known leakage before running. The CLI cannot infer every form of semantic leakage.

## Evaluation protocol

- Split rows before fitting preprocessing.
- Fit median numeric imputation and most-frequent categorical imputation on training rows only.
- Fit one-hot encoding on training rows; unseen test categories are ignored.
- Fit a class-weighted Random Forest; no resampling is performed.
- Report accuracy, balanced accuracy, macro-F1 and binary ROC-AUC where defined.
- Fix the random seed and record split sizes, feature names and exclusions in the JSON report.

This is a single holdout baseline. For research claims, add repeated or nested cross-validation, calibration, confidence intervals, subgroup analysis, external validation and a pre-registered leakage review. SHAP explanations should be generated only after validating the final model and should not be interpreted as causal effects.

## Research provenance

The project README describes an explainable employee-attrition framework using IBM HR Analytics, Kaggle HR and Employee Churn datasets, with Random Forest and SHAP. The current script is an independent reproducibility utility based on that project scope; it does not assert that the reported historical metrics have been reproduced.

Project: https://github.com/minhajul-abedin-ai/HR-Employee-Attrition
