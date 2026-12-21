"""Leakage-aware employee attrition baseline with holdout permutation explanations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def run_experiment(
    frame: pd.DataFrame,
    target: str,
    drop_columns: list[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    permutation_repeats: int = 5,
) -> dict[str, Any]:
    """Fit preprocessing on training data and explain held-out predictions.

    Permutation importance is computed on raw held-out columns through the
    complete fitted pipeline. It is a predictive sensitivity measure, not a
    causal effect or a substitute for SHAP.
    """
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} is not present")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be at least 1")
    if frame.empty or frame[target].isna().any():
        raise ValueError("Dataset must be non-empty and target values cannot be missing")

    excluded = set(drop_columns or [])
    excluded.discard(target)
    unknown = excluded.difference(frame.columns)
    if unknown:
        raise ValueError(f"Unknown drop columns: {sorted(unknown)}")

    X = frame.drop(columns=[target, *sorted(excluded)])
    y = frame[target]
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required")
    if y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes")

    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    numeric = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in X_train.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))

    model = Pipeline([
        ("preprocess", ColumnTransformer(transformers=transformers)),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=random_state, class_weight="balanced"
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result: dict[str, Any] = {
        "protocol": "single stratified holdout; preprocessing fitted on training partition only",
        "target": target,
        "random_state": random_state,
        "test_size": test_size,
        "n_rows": int(len(frame)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": list(X.columns),
        "excluded_columns": sorted(excluded),
        "classes": [str(value) for value in model.named_steps["classifier"].classes_],
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        },
        "notes": [
            "This is a baseline, not a reproduction of previously reported project metrics.",
            "No resampling is applied.",
            "Remove identifiers, post-outcome fields, and other domain-known leakage columns explicitly.",
            "A single holdout estimate is not a substitute for repeated or external validation.",
        ],
    }
    if y.nunique() == 2:
        probabilities = model.predict_proba(X_test)[:, 1]
        result["metrics"]["roc_auc"] = float(roc_auc_score(y_test, probabilities))

    importance = permutation_importance(
        model, X_test, y_test, scoring="balanced_accuracy",
        n_repeats=permutation_repeats, random_state=random_state, n_jobs=1,
    )
    ranked = sorted(
        [
            {
                "feature": str(feature),
                "mean_balanced_accuracy_decrease": float(mean),
                "std_balanced_accuracy_decrease": float(std),
            }
            for feature, mean, std in zip(X.columns, importance.importances_mean, importance.importances_std)
        ],
        key=lambda item: item["mean_balanced_accuracy_decrease"],
        reverse=True,
    )
    result["explainability"] = {
        "method": "permutation importance",
        "evaluation_partition": "held-out test set",
        "scoring": "balanced_accuracy",
        "repeats": permutation_repeats,
        "features": ranked,
        "interpretation": "Predictive sensitivity only; not causal and not equivalent to SHAP.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Input CSV (keep private data local)")
    parser.add_argument("--target", required=True, help="Binary or multiclass outcome column")
    parser.add_argument("--drop-columns", default="", help="Comma-separated identifier/leakage columns to exclude")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("attrition_metrics.json"))
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    result = run_experiment(
        frame, args.target,
        [item.strip() for item in args.drop_columns.split(",") if item.strip()],
        args.test_size, args.random_state, args.permutation_repeats,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
