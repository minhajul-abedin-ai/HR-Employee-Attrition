"""Strict validation for optional TreeSHAP sampling limits."""

def validate_sample_limits(background_size: int, max_examples: int) -> None:
    """Require positive integer limits; booleans are intentionally rejected."""
    for name, value in (
        ("background_size", background_size),
        ("max_examples", max_examples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
