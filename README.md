# 3x3_matrix_inversion_kit

Computes the inverse of a 3x3 matrix using the adjugate and determinant, raising a clear error for singular and near-singular inputs.

```python
from lib_3x3_matrix_inversion_kit import invert_3x3

m = (
    (1.0, 2.0, 3.0),
    (0.0, 1.0, 4.0),
    (5.0, 6.0, 0.0),
)
inv = invert_3x3(m)
print(inv)
# ((-24.0, 18.0, 5.0), (20.0, -15.0, -4.0), (-5.0, 4.0, 1.0))
```

## Why this exists

Inverting a 3x3 matrix is small enough to write inline, but the edge cases are where inline versions go wrong: a determinant that is exactly zero, or so small that the inverse is numerically meaningless. This library makes those cases explicit by raising `SingularMatrixError` and `NearSingularMatrixError` instead of returning infinities or silently producing garbage.

The trade-off is that the near-singular threshold is an absolute value (`1e-12`) rather than relative to the matrix norm. A relative threshold would change behaviour when the same matrix is scaled, which is surprising for a small library. Callers who work with very large or very small matrices should scale their input first, or catch `NearSingularMatrixError` and decide for themselves.

## API

The package exports:

- `invert_3x3(matrix)` — returns the inverse as a 3x3 tuple of tuples of floats. Raises `ValueError` for non-3x3 input, `SingularMatrixError` when the determinant is exactly zero, and `NearSingularMatrixError` when it is non-zero but smaller than `1e-12` in absolute value.
- `Matrix3` — a type alias for the 3x3 tuple-of-tuples shape returned by `invert_3x3`.
- `SingularMatrixError` — subclass of `ValueError`.
- `NearSingularMatrixError` — subclass of `ValueError`.

The module `lib_3x3_matrix_inversion_kit.core` also exposes `determinant_3x3(matrix)` and `multiply_3x3(a, b)` for callers who want to check their results.

## The awkward edge

A matrix whose determinant is small but non-zero is still invertible in exact arithmetic. This library refuses to invert it by default because the floating-point result is dominated by cancellation error. If you know your matrix is fine at that scale, catch `NearSingularMatrixError` and re-scale your input so the determinant is comfortably above the threshold.
