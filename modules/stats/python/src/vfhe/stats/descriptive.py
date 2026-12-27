# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Descriptive statistics of integer samples, computed exactly.

Every function takes a non-empty sequence of Python integers of any size, and
raises ``ValueError`` when the sequence is empty. The results are exact
integers or fractions, except for `log2_root_mean_square`, which returns a
float.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def _nonempty(values: Sequence[int]) -> None:
    if len(values) == 0:
        raise ValueError("no values")


def mean(values: Sequence[int]) -> Fraction:
    """Return the arithmetic mean of ``values``."""
    _nonempty(values)
    return Fraction(sum(values), len(values))


def mean_square(values: Sequence[int]) -> Fraction:
    """Return the mean of the squares of ``values``.

    For example, ``mean_square([1, -2, 2])`` is 3. When the values are
    differences from a reference, this is the mean squared error.
    """
    _nonempty(values)
    return Fraction(sum(v * v for v in values), len(values))


def variance(values: Sequence[int], unbiased: bool = False) -> Fraction:
    """Return the variance of ``values`` around their mean.

    This is the sum of the squared deviations from the mean, divided by
    ``len(values)``. With ``unbiased`` the divisor is ``len(values) - 1``,
    which gives the unbiased estimate of the variance of the distribution the
    values were sampled from. At least two values are then needed, and
    ``ValueError`` is raised for fewer.

    For example, ``variance([1, 2, 3])`` is 2/3, and
    ``variance([1, 2, 3], unbiased=True)`` is 1.
    """
    _nonempty(values)
    n, total = len(values), sum(values)
    # n * sum(v^2) - (sum v)^2 is n times the sum of the squared deviations.
    scaled = n * sum(v * v for v in values) - total * total
    if not unbiased:
        return Fraction(scaled, n * n)
    if n < 2:
        raise ValueError("the unbiased variance needs two values")
    return Fraction(scaled, n * (n - 1))


def infinity_norm(values: Sequence[int]) -> int:
    """Return the largest absolute value in ``values``."""
    _nonempty(values)
    return max(abs(v) for v in values)


def log2_root_mean_square(values: Sequence[int]) -> float:
    """Return the base-2 logarithm of the square root of `mean_square`.

    This is the typical size of the values, in bits. For example,
    ``log2_root_mean_square([4, -4])`` is 2.0. The result is minus infinity
    when every value is 0.
    """
    square = mean_square(values)
    if square == 0:
        return -math.inf
    # The mean square may not fit a float, so take the logarithms of its
    # numerator and denominator, which are integers of any size.
    return 0.5 * (math.log2(square.numerator) - math.log2(square.denominator))
