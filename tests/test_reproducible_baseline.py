import pandas as pd
import pytest

from reproducibility.attrition_baseline import run_experiment


def sample_frame():
    return pd.DataFrame({
        "age": [25, 26, 40, 42, 31, 50, 29, 45, 33, 48, 27, 51],
        "department": ["A", "A", "B", "B", "A", "B"] * 2,
        "employee_id": list(range(12)),
        "attrition": ["yes", "yes", "no", "no", "yes", "no"] * 2,
    })


def test_split_is_deterministic_and_reports_excluded_identifiers():
    frame = sample_frame()
    first = run_experiment(frame, "attrition", ["employee_id"], random_state=7)
    second = run_experiment(frame, "attrition", ["employee_id"], random_state=7)
    assert first == second
    assert "employee_id" not in first["features"]
    assert first["n_train"] + first["n_test"] == len(frame)
    assert set(first["metrics"]) >= {"accuracy", "balanced_accuracy", "macro_f1", "roc_auc"}


def test_preprocessing_pipeline_handles_missing_and_unseen_categories():
    frame = sample_frame()
    frame.loc[0, "age"] = None
    frame.loc[0, "department"] = None
    result = run_experiment(frame, "attrition", ["employee_id"])
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0


def test_invalid_target_split_and_explanation_settings_are_rejected():
    frame = sample_frame()
    with pytest.raises(ValueError, match="not present"):
        run_experiment(frame, "missing")
    with pytest.raises(ValueError, match="test_size"):
        run_experiment(frame, "attrition", test_size=0.8)
    with pytest.raises(ValueError, match="permutation_repeats"):
        run_experiment(frame, "attrition", permutation_repeats=0)


def test_permutation_explanations_cover_raw_features_and_are_reproducible():
    frame = sample_frame()
    first = run_experiment(frame, "attrition", ["employee_id"], random_state=11, permutation_repeats=3)
    second = run_experiment(frame, "attrition", ["employee_id"], random_state=11, permutation_repeats=3)
    explanation = first["explainability"]
    assert explanation == second["explainability"]
    assert explanation["method"] == "permutation importance"
    assert explanation["evaluation_partition"] == "held-out test set"
    assert {item["feature"] for item in explanation["features"]} == {"age", "department"}
    assert all("mean_balanced_accuracy_decrease" in item for item in explanation["features"])
