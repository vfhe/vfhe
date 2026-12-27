# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Goodness of fit: test whether samples follow a given distribution.

`chi_square_test` is Pearson's chi-square test. It returns a p-value: the
probability that samples of the given distribution fit it this badly or worse.

To test a sampler, choose a threshold ``t`` and fail when the p-value is below
it. A correct sampler then fails once in ``1 / t`` runs. This rate does not
depend on the number of samples or on the number of classes.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from fractions import Fraction


@dataclasses.dataclass(frozen=True)
class ChiSquareResult:
    """The outcome of `chi_square_test`.

    - ``statistic``: the sum of ``(observed - expected)^2 / expected`` over
      the classes, where ``observed`` and ``expected`` are the actual and the
      expected number of samples in the class.
    - ``degrees_of_freedom``: the number of classes minus one.
    - ``p_value``: the probability that a chi-square variable with that many
      degrees of freedom is at least ``statistic``.
    """

    statistic: float
    degrees_of_freedom: int
    p_value: float


def _regularized_upper_gamma(a: float, x: float) -> float:
    """Compute the regularized upper incomplete gamma function ``Q(a, x)``.

    ``Q(a, x)`` is ``Gamma(a, x) / Gamma(a)``, for ``a > 0`` and ``x >= 0``.
    For example, ``Q(1, x)`` is ``exp(-x)``.

    Below ``x = a + 1`` it is one minus the series of the lower incomplete
    gamma function. From there on it is the continued fraction of the upper
    one, evaluated by Lentz's method [NR, sec. 6.2].

    [NR] Press, Teukolsky, Vetterling, Flannery. Numerical Recipes, 3rd
    edition. Cambridge University Press, 2007.
    """
    if x <= 0:
        return 1.0
    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        while abs(term) > abs(total) * 1e-16:
            n += 1
            term *= x / n
            total += term
        return max(0.0, 1.0 - total * math.exp(log_prefactor))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return h * math.exp(log_prefactor)


def chi_square_test(
    counts: Mapping[int, int],
    probabilities: Mapping[int, Fraction | float],
    minimum_expected: float = 5.0,
) -> ChiSquareResult:
    """Test observed ``counts`` against ``probabilities`` with Pearson's
    chi-square test.

    Returns a `ChiSquareResult`. A small ``p_value`` means that samples
    of the distribution would rarely fit it this badly. For example, the counts
    ``{0: 48, 1: 52}`` against the probabilities ``{0: 0.5, 1: 0.5}`` give the
    statistic 0.16 and a p-value of about 0.689.

    Each value of ``probabilities`` is one class. The values absent from it
    form one more class together, the rest class, which has the remaining
    probability. A class expected fewer than ``minimum_expected`` times is
    merged into the rest class, because the statistic follows the chi-square
    distribution only when every class is expected a few times [Coc54].

    The rest class can itself be expected fewer than ``minimum_expected``
    times. It is then left out of the statistic. If it still holds far more
    samples than expected, the result has an infinite statistic and a p-value
    of 0.

    Raises ``ValueError`` when ``counts`` holds no samples, or when fewer than
    two classes are left to compare.

    :param counts: ``counts[v]`` is how many samples took the value ``v``.
    :param probabilities: ``probabilities[v]`` is the probability of ``v``
        under the distribution.
    :param minimum_expected: the smallest expected number of samples for
        which a class is compared on its own.

    [Coc54] Cochran. Some Methods for Strengthening the Common Chi-Square
    Tests. Biometrics 10(4), 1954.
    """
    total = sum(counts.values())
    if total == 0:
        raise ValueError("no samples")
    rest_probability = 1.0 - math.fsum(float(p) for p in probabilities.values())
    rest_count = sum(c for v, c in counts.items() if v not in probabilities)
    statistic = 0.0
    classes = 0
    for value, probability in probabilities.items():
        expected = float(probability) * total
        observed = counts.get(value, 0)
        if expected < minimum_expected:
            rest_probability += float(probability)
            rest_count += observed
            continue
        statistic += (observed - expected) ** 2 / expected
        classes += 1
    rest_expected = rest_probability * total
    if rest_expected >= minimum_expected:
        statistic += (rest_count - rest_expected) ** 2 / rest_expected
        classes += 1
    elif rest_count > max(minimum_expected, 10 * rest_expected):
        # The class is expected too rarely for the chi-square distribution to
        # apply, yet it holds far more samples than expected: a clear failure.
        return ChiSquareResult(math.inf, max(classes - 1, 1), 0.0)
    if classes < 2:
        raise ValueError("fewer than two classes are expected often enough to test")
    degrees = classes - 1
    return ChiSquareResult(
        statistic, degrees, _regularized_upper_gamma(degrees / 2, statistic / 2)
    )
