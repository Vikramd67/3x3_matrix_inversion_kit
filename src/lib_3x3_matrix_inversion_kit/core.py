"""Core routines for inverting a 3x3 matrix via the adjugate and determinant.

The determinant is the natural scale factor for the inverse, so it doubles as a
cheap singularity check. We reject matrices whose determinant is exactly zero
and warn on matrices whose determinant is small enough that the inverse is
numerically unreliable. The threshold is deliberately a plain absolute value
rather than a relative one: the caller controls the scale of the matrix, and a
relative threshold would silently change behaviour when the same matrix is
scaled, which is a surprising thing for a small library to do.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

Matrix3 = Tuple[Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float]]

# Absolute determinant below which we consider the matrix near-singular.
# 1e-12 is around the point where double-precision cancellation starts to
# dominate the adjugate terms for matrices of unit scale.
NEAR_SINGULAR_THRESHOLD = 1e-12


class SingularMatrixError(ValueError):
    """Raised when the determinant is exactly zero."""


class NearSingularMatrixError(ValueError):
    """Raised when the determinant is non-zero but below the threshold.

    Subclasses ValueError so callers that only care about "bad input" can catch
    the base class, while callers that want to distinguish the two cases can.
    """


def _as_matrix3(matrix: Sequence[Sequence[float]]) -> Matrix3:
    """Validate shape and convert to a tuple-of-tuples of floats.

    Accepting any 3x3 sequence keeps the API friendly for lists and numpy-free
    callers, but normalising early means the arithmetic below never has to
    branch on the container type.
    """
    if len(matrix) != 3:
        raise ValueError("matrix must have exactly 3 rows")
    rows = []
    for row in matrix:
        if len(row) != 3:
            raise ValueError("each row must have exactly 3 entries")
        rows.append((float(row[0]), float(row[1]), float(row[2])))
    return (rows[0], rows[1], rows[2])


def determinant_3x3(matrix: Sequence[Sequence[float]]) -> float:
    """Return the determinant of a 3x3 matrix.

    Uses the cofactor expansion along the first row. The expression is written
    out rather than looped because the fixed-size case is both faster and
    easier to verify by eye.
    """
    m = _as_matrix3(matrix)
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def invert_3x3(matrix: Sequence[Sequence[float]]) -> Matrix3:
    """Compute the inverse of a 3x3 matrix using the adjugate and determinant.

    Parameters
    ----------
    matrix:
        Any 3x3 sequence of sequences of numbers. Values are converted to float.

    Returns
    -------
    A 3x3 tuple-of-tuples of floats representing the inverse.

    Raises
    ------
    ValueError
        If the input is not 3x3.
    SingularMatrixError
        If the determinant is exactly zero.
    NearSingularMatrixError
        If the determinant is non-zero but smaller in absolute value than
        ``NEAR_SINGULAR_THRESHOLD``. The inverse is still returned if this
        exception is caught and ignored, but it is likely to be inaccurate.
    """
    m = _as_matrix3(matrix)
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]

    # Cofactors of the first row, reused for the determinant and adjugate.
    A = e * i - f * h
    B = d * i - f * g
    C = d * h - e * g

    det = a * A - b * B + c * C

    if det == 0.0:
        raise SingularMatrixError("matrix is singular (determinant is exactly zero)")
    if abs(det) < NEAR_SINGULAR_THRESHOLD:
        raise NearSingularMatrixError(
            f"matrix is near-singular (|determinant| = {abs(det):.3e} < "
            f"{NEAR_SINGULAR_THRESHOLD:.0e})"
        )

    inv_det = 1.0 / det

    # Adjugate is the transpose of the cofactor matrix. Written out explicitly
    # so the sign pattern is visible and easy to check.
    adj00 = A
    adj01 = -(b * i - c * h)
    adj02 = b * f - c * e
    adj10 = -B
    adj11 = a * i - c * g
    adj12 = -(a * f - c * d)
    adj20 = C
    adj21 = -(a * h - b * g)
    adj22 = a * e - b * d

    return (
        (adj00 * inv_det, adj01 * inv_det, adj02 * inv_det),
        (adj10 * inv_det, adj11 * inv_det, adj12 * inv_det),
        (adj20 * inv_det, adj21 * inv_det, adj22 * inv_det),
    )


def multiply_3x3(a: Matrix3, b: Matrix3) -> Matrix3:
    """Multiply two 3x3 matrices.

    Provided mainly so callers can verify an inverse without writing their own
    multiplication. Kept here rather than in a separate module because it is
    only useful in the context of this library.
    """
    result = []
    for row in range(3):
        out_row = []
        for col in range(3):
            total = 0.0
            for k in range(3):
                total += a[row][k] * b[k][col]
            out_row.append(total)
        result.append(tuple(out_row))
    return (result[0], result[1], result[2])
