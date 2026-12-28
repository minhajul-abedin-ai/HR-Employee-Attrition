import pytest

from reproducibility.shap_validation import validate_sample_limits


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "4", None])
def test_sample_limits_reject_non_positive_or_non_integer_values(value):
    with pytest.raises(ValueError):
        validate_sample_limits(value, 5)
    with pytest.raises(ValueError):
        validate_sample_limits(5, value)


@pytest.mark.parametrize("background_size,max_examples", [(1, 1), (100, 10)])
def test_sample_limits_accept_positive_integers(background_size, max_examples):
    assert validate_sample_limits(background_size, max_examples) is None
