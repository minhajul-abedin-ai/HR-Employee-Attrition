# TreeSHAP sampling-limit validation

The optional binary-class TreeSHAP path requires both `--shap-background-size`
and `--shap-max-examples` to be positive Python integers. Booleans, floats,
strings, null values, zero and negative integers are rejected with a
`ValueError` before sampling or slicing.

This prevents Python's bool-as-int behavior and avoids leaking lower-level
pandas sampling or slicing exceptions for malformed configuration.

Run the focused tests from the repository root:

```bash
python -m pytest -q tests/test_shap_validation.py
```

This is input-validation coverage only. It does not evaluate SHAP accuracy,
causality, fairness, or historical dissertation results.
