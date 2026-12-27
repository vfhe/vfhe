# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Pearson's chi-square test: the statistic, its p-value against known
values, and what it does to samples of the right and of a wrong law."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import pytest
from vfhe.crypto import seeded
from vfhe.stats import CenteredBinomial, chi_square_test
from vfhe.stats.goodness_of_fit import _regularized_upper_gamma

SEED = b"a seed for the goodness-of-fit tests"


def test_statistic_and_degrees_by_hand():
    # A die thrown 60 times: sum (o - 10)^2 / 10.
    counts = {1: 5, 2: 8, 3: 9, 4: 8, 5: 10, 6: 20}
    result = chi_square_test(counts, {face: Fraction(1, 6) for face in range(1, 7)})
    assert math.isclose(result.statistic, 13.4)
    assert result.degrees_of_freedom == 5
    # The chi-square table: 13.4 at 5 degrees is just under the 2% point 13.388.
    assert math.isclose(result.p_value, 0.01991, rel_tol=1e-3)


@pytest.mark.parametrize(
    "degrees, statistic, p_value",
    [
        # Two degrees of freedom: exp(-x / 2).
        (2, 1.0, math.exp(-0.5)),
        (2, 50.0, math.exp(-25.0)),
        # One: erfc(sqrt(x / 2)).
        (1, 3.841458820694124, 0.05),
        (1, 100.0, math.erfc(math.sqrt(50.0))),
        # Four: exp(-x / 2) (1 + x / 2).
        (4, 9.0, math.exp(-4.5) * 5.5),
        (4, 0.5, math.exp(-0.25) * 1.25),
        # Many, at the median (x close to the degrees less 2/3).
        (1000, 999.3334, 0.5),
    ],
)
def test_p_value_against_closed_forms(degrees, statistic, p_value):
    got = _regularized_upper_gamma(degrees / 2, statistic / 2)
    assert math.isclose(got, p_value, rel_tol=1e-4)


def test_samples_of_the_law_pass_and_of_another_fail():
    law = CenteredBinomial(8)
    counts = Counter(law.sample(1 << 16, SEED))
    assert chi_square_test(counts, law.probabilities()).p_value > 1e-9
    # A neighbouring law: variance 4.5 against 4.
    assert chi_square_test(counts, CenteredBinomial(9).probabilities()).p_value < 1e-30
    # One of 16 classes a fifth more likely than the others (61 values of
    # 826 against 51), over 2^16 draws.
    values = seeded.below_many(1 << 16, 15 * 51 + 61, b"test", SEED)
    biased = Counter(min(v // 51, 15) for v in values)
    uniform = {c: Fraction(1, 16) for c in range(16)}
    assert chi_square_test(biased, uniform).p_value < 1e-9
    fair = Counter(v % 16 for v in seeded.below_many(1 << 16, 1 << 20, b"test", SEED))
    assert chi_square_test(fair, uniform).p_value > 1e-9


def test_rare_classes_are_merged():
    # eta = 32 over 4096 draws: the far values are expected less than once.
    law = CenteredBinomial(32)
    counts = Counter(law.sample(4096, SEED))
    result = chi_square_test(counts, law.probabilities())
    assert result.degrees_of_freedom < 2 * law.bound
    assert result.p_value > 1e-9
    stricter = chi_square_test(counts, law.probabilities(), minimum_expected=50)
    assert stricter.degrees_of_freedom < result.degrees_of_freedom


def test_values_outside_the_distribution():
    uniform = {c: Fraction(1, 4) for c in range(4)}
    # A value the law never gives, seen often: no fit.
    counts = {0: 250, 1: 250, 2: 250, 3: 150, 9: 100}
    result = chi_square_test(counts, uniform)
    assert result.p_value == 0.0 and result.statistic == math.inf
    # Probabilities that leave a remainder: the other values share it.
    partial = {0: Fraction(1, 4), 1: Fraction(1, 4)}
    result = chi_square_test({0: 250, 1: 250, 2: 250, 3: 250}, partial)
    assert result.degrees_of_freedom == 2 and result.statistic == 0.0


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="no samples"):
        chi_square_test({}, {0: 0.5, 1: 0.5})
    with pytest.raises(ValueError, match="two classes"):
        chi_square_test({0: 3}, {0: 0.5, 1: 0.5})
