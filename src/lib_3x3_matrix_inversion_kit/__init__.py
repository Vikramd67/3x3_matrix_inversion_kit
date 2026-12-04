"""Public API for the 3x3 matrix inversion kit."""

from .core import (
    invert_3x3,
    multiply_3x3,
    Matrix3,
    SingularMatrixError,
    NearSingularMatrixError,
)

__all__ = [
    "invert_3x3",
    "multiply_3x3",
    "Matrix3",
    "SingularMatrixError",
    "NearSingularMatrixError",
]
