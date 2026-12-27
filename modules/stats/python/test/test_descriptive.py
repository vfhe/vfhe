# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Descriptive statistics: exact, on integers of any size."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from vfhe.stats import (
    infinity_norm,
    log2_root_mean_square,
    mean,
    mean_square,
    variance,
)


def test_small_sample_by_hand():
    values = [2, 4, 4, 4, 5, 5, 7, 9]
    assert mean(values) == 5
    assert mean_square(values) == Fraction(232, 8)
    assert variance(values) == 4
    assert variance(values, unbiased=True) == Fraction(32, 7)
    assert infinity_norm([3, -8, 5]) == 8
    assert log2_root_mean_square([4, -4, 4, -4]) == 2.0


def test_results_are_exact_rationals():
    values = [1, 2]
    assert mean(values) == Fraction(3, 2)
    assert variance(values) == Fraction(1, 4)
    assert variance(values, unbiased=True) == Fraction(1, 2)


def test_integers_beyond_a_machine_word():
    big = 1 << 200
    values = [big, -big, big + 3, -big - 3]
    assert mean(values) == 0
    assert infinity_norm(values) == big + 3
    assert mean_square(values) == Fraction(2 * big**2 + 2 * (big + 3) ** 2, 4)
    assert math.isclose(log2_root_mean_square(values), 200, abs_tol=1e-9)
    # Above the largest float: the logarithm is taken on the integers.
    assert math.isclose(log2_root_mean_square([1 << 2000]), 2000, abs_tol=1e-9)


def test_zero_and_empty_samples():
    assert log2_root_mean_square([0, 0]) == -math.inf
    for function in (mean, mean_square, variance, infinity_norm, log2_root_mean_square):
        with pytest.raises(ValueError, match="no values"):
            function([])
    with pytest.raises(ValueError, match="two values"):
        variance([5], unbiased=True)
