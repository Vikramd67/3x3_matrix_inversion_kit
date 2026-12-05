"""Tests for the 3x3 matrix inversion kit.

Covers the happy path, the singular case, the near-singular case, and shape
validation. Floating-point comparisons use an absolute tolerance because all
test matrices are chosen to have well-conditioned inverses.
"""

import math
import unittest

from lib_3x3_matrix_inversion_kit import (
    invert_3x3,
    multiply_3x3,
    SingularMatrixError,
    NearSingularMatrixError,
)


IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def assert_matrix_close(test: unittest.TestCase, got, want, tol=1e-9):
    test.assertEqual(len(got), 3)
    for r in range(3):
        test.assertEqual(len(got[r]), 3)
        for c in range(3):
            test.assertLess(
                abs(got[r][c] - want[r][c]),
                tol,
                msg=f"mismatch at ({r},{c}): got {got[r][c]!r}, want {want[r][c]!r}",
            )


class TestInvert3x3(unittest.TestCase):
    def test_identity_inverse_is_identity(self):
        self.assertEqual(invert_3x3(IDENTITY), IDENTITY)

    def test_inverse_of_a_known_matrix(self):
        # A simple invertible matrix with a determinant of 1.
        m = (
            (1.0, 2.0, 3.0),
            (0.0, 1.0, 4.0),
            (5.0, 6.0, 0.0),
        )
        expected = (
            (-24.0, 18.0, 5.0),
            (20.0, -15.0, -4.0),
            (-5.0, 4.0, 1.0),
        )
        assert_matrix_close(self, invert_3x3(m), expected)

    def test_inverse_times_original_is_identity(self):
        m = (
            (2.0, 1.0, 0.0),
            (1.0, 3.0, 1.0),
            (0.0, 1.0, 4.0),
        )
        inv = invert_3x3(m)
        product = multiply_3x3(m, inv)
        assert_matrix_close(self, product, IDENTITY)

    def test_accepts_lists_of_ints(self):
        m = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
        expected = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))
        assert_matrix_close(self, invert_3x3(m), expected)

    def test_singular_matrix_raises(self):
        # Second row is twice the first, so the determinant is exactly zero.
        m = (
            (1.0, 2.0, 3.0),
            (2.0, 4.0, 6.0),
            (7.0, 8.0, 9.0),
        )
        with self.assertRaises(SingularMatrixError):
            invert_3x3(m)

    def test_zero_matrix_raises(self):
        m = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with self.assertRaises(SingularMatrixError):
            invert_3x3(m)

    def test_near_singular_matrix_raises(self):
        # Determinant is 1e-18, far below the near-singular threshold.
        m = (
            (1e-9, 0.0, 0.0),
            (0.0, 1e-9, 0.0),
            (0.0, 0.0, 1e-9),
        )
        with self.assertRaises(NearSingularMatrixError):
            invert_3x3(m)

    def test_near_singular_is_a_value_error(self):
        m = (
            (1e-9, 0.0, 0.0),
            (0.0, 1e-9, 0.0),
            (0.0, 0.0, 1e-9),
        )
        with self.assertRaises(ValueError):
            invert_3x3(m)

    def test_wrong_number_of_rows_raises(self):
        with self.assertRaises(ValueError):
            invert_3x3(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))

    def test_wrong_number_of_columns_raises(self):
        with self.assertRaises(ValueError):
            invert_3x3(((1.0, 2.0), (4.0, 5.0), (7.0, 8.0)))

    def test_returns_tuple_of_tuples_of_floats(self):
        result = invert_3x3(IDENTITY)
        self.assertIsInstance(result, tuple)
        for row in result:
            self.assertIsInstance(row, tuple)
            for value in row:
                self.assertIsInstance(value, float)


class TestMultiply3x3(unittest.TestCase):
    def test_multiply_by_identity(self):
        m = ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0))
        self.assertEqual(multiply_3x3(m, IDENTITY), m)

    def test_multiply_is_not_commutative_in_general(self):
        a = ((1.0, 2.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        b = ((1.0, 0.0, 0.0), (3.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self.assertNotEqual(multiply_3x3(a, b), multiply_3x3(b, a))


class TestDeterminant(unittest.TestCase):
    def test_determinant_of_identity_is_one(self):
        from lib_3x3_matrix_inversion_kit.core import determinant_3x3
        self.assertAlmostEqual(determinant_3x3(IDENTITY), 1.0)

    def test_determinant_of_singular_matrix_is_zero(self):
        from lib_3x3_matrix_inversion_kit.core import determinant_3x3
        m = ((1.0, 2.0, 3.0), (2.0, 4.0, 6.0), (7.0, 8.0, 9.0))
        self.assertEqual(determinant_3x3(m), 0.0)

    def test_determinant_of_scaled_identity(self):
        from lib_3x3_matrix_inversion_kit.core import determinant_3x3
        m = ((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.0))
        self.assertAlmostEqual(determinant_3x3(m), 24.0)


if __name__ == "__main__":
    unittest.main()
