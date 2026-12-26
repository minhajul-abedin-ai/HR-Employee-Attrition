# Reproducible attrition baseline, permutation importance and TreeSHAP

This optional baseline is a software reproducibility utility. It does **not** replace the dissertation pipeline or reproduce historical metrics in the repository README.

## Base setup and synthetic smoke example

```bash
python -m venv .venv-attrition
source .venv-attrition/bin/activate  # Windows: .venv-attrition\\Scripts\\activate
python -m pip install -r requirements-attrition-repro.txt
python reproducibility/attrition_baseline.py reproducibility/example_attrition.csv --target Attrition --output example_metrics.json
pytest -q tests/test_reproducible_baseline.py
```

The checked-in CSV is synthetic software-test data, not an empirical HR dataset.

## Optional TreeSHAP

Install the isolated optional manifest:

```bash
python -m pip install -r requirements-attrition-shap.txt
python reproducibility/attrition_baseline.py reproducibility/example_attrition.csv --target Attrition --shap --shap-background-size 100 --shap-max-examples 10 --output example_shap_metrics.json
```

TreeSHAP is computed for the fitted Random Forest after transforming training and held-out rows with the training-fitted preprocessing pipeline. The interventional background is sampled deterministically from training rows only. The implementation currently supports binary classification and explains the second class in the classifier's sorted class order. It exports global mean absolute SHAP values and a bounded number of local contribution lists. Local exports contain feature names and contributions, not raw employee values or identifiers.

The optional CI workflow installs the SHAP manifest and runs the synthetic smoke example. That validates software compatibility only; it does not reproduce dissertation findings.

## Run on a locally held dataset

```bash
python reproducibility/attrition_baseline.py /path/to/private_hr_data.csv --target Attrition --drop-columns EmployeeNumber,EmployeeId --random-state 42 --permutation-repeats 10 --shap --output local_metrics.json
```

Keep private employee-level data and generated reports local. Review identifiers, post-outcome fields, proxies and domain-known leakage before fitting. The CLI cannot detect every semantic leakage risk.

## Evaluation protocol and interpretation

- Split before fitting numeric/categorical imputers, one-hot encoders and the classifier.
- Use a class-weighted Random Forest without resampling.
- Report accuracy, balanced accuracy, macro-F1 and binary ROC-AUC.
- Compute permutation importance on the held-out test partition using balanced accuracy.
- Compute TreeSHAP with a deterministic training-only background sample.
- Record the fixed random seed, split sizes, feature exclusions and explanation settings.

Permutation importance measures predictive sensitivity, not causality. SHAP describes the fitted model relative to its selected background distribution; it does not establish causal effects or employee intent. Correlated features and background selection can change attribution. A single holdout is not external validation.

Do not use model outputs as automatic employment decisions. Any real HR use requires lawful governance, privacy review, subgroup/fairness assessment and meaningful human oversight.

## Research provenance

The repository README describes an explainable employee-attrition framework using IBM HR Analytics, Kaggle HR and Employee Churn datasets, Random Forest and SHAP. This optional implementation is an independently documented baseline utility, not a reproduction of historical reported metrics.

Project: https://github.com/minhajul-abedin-ai/HR-Employee-Attrition
