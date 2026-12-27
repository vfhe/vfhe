# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The entropy-backed uniform sampler: exactly uniform below each prime."""

from collections import Counter
from fractions import Fraction

from vfhe.arith import Polynomial, Ring
from vfhe.stats import chi_square_test

N = 4096


def _residues(ring, draws):
    values = []
    for _ in range(draws):
        values.extend(Polynomial(ring).sample_uniform(ntt=False).get_coeff_matrix()[0])
    return values


def _uniform(counts, classes):
    """Whether ``counts`` fit the uniform law on ``range(classes)``: a
    chi-square test that a uniform sampler fails once in a billion runs."""
    law = {c: Fraction(1, classes) for c in range(classes)}
    return chi_square_test(counts, law).p_value > 1e-9


def test_low_bits_of_a_wide_prime_are_uniform():
    ring = Ring(N, prime_size=[60], split_degree=1)
    values = _residues(ring, 16)
    assert all(v < ring.primes[0] for v in values)
    # 2^16 values over 16 classes: a rounding pattern in the low bits fails this.
    assert _uniform(Counter(v & 15 for v in values), 16)


def test_a_prime_far_below_its_power_of_two_is_uniform():
    # 3 * 2^30 + 1 sits at 3/4 of 2^32: mapping 32 random bits onto it gives
    # some values two preimages and others one.
    q = 3 * 2**30 + 1
    ring = Ring(N, primes=[q], prime_size=[32], split_degree=1)
    values = _residues(ring, 32)
    assert all(v < q for v in values)
    assert _uniform(Counter(v % 3 for v in values), 3)
    assert _uniform(Counter(v * 4 // q for v in values), 4)
