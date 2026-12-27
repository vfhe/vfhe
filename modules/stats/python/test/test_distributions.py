# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The distributions of vfhe.stats: each law's numbers, and each sampler
against its law."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import pytest
from vfhe.crypto import entropy
from vfhe.stats import (
    CenteredBinomial,
    DiscreteGaussian,
    RoundedGaussian,
    UniformTernary,
    chi_square_test,
    mean,
    variance,
)

# A correct sampler fails a check below this once in a billion runs.
FALSE_FAILURE_RATE = 1e-9
DRAWS = 1 << 16
SEED = b"a seed for the distribution tests"

LAWS = [
    CenteredBinomial(1),
    CenteredBinomial(2),
    CenteredBinomial(3),
    CenteredBinomial(21),
    CenteredBinomial(32),
    UniformTernary(),
    DiscreteGaussian(0.8),
    DiscreteGaussian(3.2),
    DiscreteGaussian(19.2),
    RoundedGaussian(0.8),
    RoundedGaussian(3.2),
    RoundedGaussian(40.0),
]
SEEDED_LAWS = [law for law in LAWS if not isinstance(law, RoundedGaussian)]


@pytest.mark.parametrize("law", LAWS, ids=repr)
def test_probabilities_sum_to_one_with_the_stated_variance(law):
    probabilities = law.probabilities()
    assert math.isclose(sum(probabilities.values()), 1, abs_tol=1e-12)
    assert all(law.pmf(k) == p and law.pmf(-k) == p for k, p in probabilities.items())
    second_moment = sum(k * k * p for k, p in probabilities.items())
    # A narrow rounded Gaussian is off its nominal variance by about exp(-2 pi^2 sigma^2).
    narrow = isinstance(law, RoundedGaussian) and law.sigma < 1.4
    assert math.isclose(second_moment, law.variance, rel_tol=1e-4 if narrow else 1e-9)
    assert math.isclose(law.standard_deviation**2, law.variance, rel_tol=1e-12)
    if law.bound is not None:
        assert max(probabilities) == law.bound
        assert law.pmf(law.bound) > 0 and law.pmf(law.bound + 1) == 0


def test_centered_binomial_law_is_exact():
    assert CenteredBinomial(2).probabilities() == {
        -2: Fraction(1, 16),
        -1: Fraction(4, 16),
        0: Fraction(6, 16),
        1: Fraction(4, 16),
        2: Fraction(1, 16),
    }
    assert CenteredBinomial(21).variance == Fraction(21, 2)


@pytest.mark.parametrize("law", LAWS, ids=repr)
def test_entropy_samples_follow_the_law(law):
    samples = law.sample(DRAWS)
    assert len(samples) == DRAWS
    if law.bound is not None:
        assert max(abs(v) for v in samples) <= law.bound
    result = chi_square_test(Counter(samples), law.probabilities())
    assert result.p_value > FALSE_FAILURE_RATE
    # The mean within six standard errors of 0, the variance within 5%.
    assert abs(mean(samples)) < 6 * law.standard_deviation / math.sqrt(DRAWS)
    assert math.isclose(variance(samples), law.variance, rel_tol=0.05)


@pytest.mark.parametrize("law", SEEDED_LAWS, ids=repr)
def test_seeded_samples_follow_the_law_and_only_depend_on_the_seed(law):
    samples = law.sample(DRAWS, SEED)
    assert chi_square_test(Counter(samples), law.probabilities()).p_value > (
        FALSE_FAILURE_RATE
    )
    assert law.sample(DRAWS, SEED) == samples
    assert law.sample(1000, SEED) == samples[:1000]
    assert law.sample(1000, SEED + b"!") != samples[:1000]
    with entropy.deterministic(7):
        assert law.sample(1000, SEED) == samples[:1000]


def test_seeded_sequences_are_the_ones_first_defined():
    """A seeded draw is a definition: these are its first samples, on every
    engine and platform, for as long as the sampler keeps its context."""
    assert DiscreteGaussian(3.2).sample(16, b"vfhe") == [
        -4, 7, -3, 4, 0, -5, -5, -3, 6, 0, 3, 0, 1, 0, 7, -1
    ]  # fmt: skip
    assert CenteredBinomial(21).sample(16, b"vfhe") == [
        5, -5, 2, 1, 3, 3, -2, 0, 2, 0, -4, 3, -6, 2, 1, -4
    ]  # fmt: skip
    assert CenteredBinomial(2).sample(16, b"vfhe") == [
        0, 1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, -1, -1, -1, 0
    ]  # fmt: skip


def test_a_distribution_is_built_from_its_variance():
    assert CenteredBinomial(var=10.5) == CenteredBinomial(21)
    assert CenteredBinomial(var=Fraction(3, 2)) == CenteredBinomial(eta=3)
    assert DiscreteGaussian(var=10.24) == DiscreteGaussian(3.2)
    assert DiscreteGaussian(var=4).sigma == 2.0
    rounded = RoundedGaussian(var=10.24 + 1 / 12)
    assert math.isclose(rounded.sigma, 3.2) and math.isclose(
        rounded.variance, 10.24 + 1 / 12
    )
    for law, v in [(CenteredBinomial, 10.5), (DiscreteGaussian, 10.24)]:
        assert math.isclose(law(var=v).variance, v, rel_tol=1e-12)
    with pytest.raises(ValueError, match=r"variance 10\.3"):
        CenteredBinomial(var=10.3)
    with pytest.raises(ValueError, match="eta"):
        CenteredBinomial(var=20)
    with pytest.raises(ValueError, match="1/12"):
        RoundedGaussian(var=0.05)
    for law in (CenteredBinomial, DiscreteGaussian, RoundedGaussian):
        with pytest.raises(ValueError, match="one of the two"):
            law()
        with pytest.raises(ValueError, match="one of the two"):
            law(2, var=1)


def test_the_discrete_gaussian_table_is_the_ideal_law_at_127_bits():
    import decimal

    law = DiscreteGaussian(3.2)
    assert law.bound == 42  # the last value whose tail is 2^-127 or more
    with decimal.localcontext() as context:
        context.prec = 80
        weight = [
            (-decimal.Decimal(k * k) / (2 * decimal.Decimal(law.sigma) ** 2)).exp()
            for k in range(200)
        ]
        total = weight[0] + 2 * sum(weight[1:])
        distance = sum(
            abs(decimal.Decimal(p.numerator) / p.denominator - weight[abs(k)] / total)
            for k, p in (
                (k, Fraction(law.pmf(k))) for k in range(-law.bound, law.bound + 1)
            )
        )
        assert distance < decimal.Decimal(2) ** -120
    assert law.pmf(law.bound) > 0 and law.pmf(law.bound + 1) == 0
    assert sum(law.probabilities().values()) == 1


def test_native_forms():
    from vfhe.util.bindings import ffi, lib

    native = DiscreteGaussian(3.2).as_native()
    assert native.kind == lib.INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN
    assert (native.sigma, native.table_length) == (3.2, 42)
    assert (native.table[0] << 64) | native.table[
        1
    ] == 0x700AD4BF9B5E0DE7AACDFBE0807D2876
    native = CenteredBinomial(21).as_native()
    assert (native.kind, native.eta) == (lib.INTEGER_DISTRIBUTION_CENTERED_BINOMIAL, 21)
    native = RoundedGaussian(3.2).as_native()
    assert (native.kind, native.sigma) == (
        lib.INTEGER_DISTRIBUTION_ROUNDED_GAUSSIAN,
        3.2,
    )
    native = UniformTernary().as_native()
    assert native.kind == lib.INTEGER_DISTRIBUTION_UNIFORM_TERNARY
    out = ffi.new("int64_t[]", 4096)
    lib.integer_distribution_sample_from_entropy(out, 4096, native)
    assert set(out) == {-1, 0, 1}
    lib.integer_distribution_sample_from_seed(out, 4096, native, SEED, len(SEED))
    assert list(out) == UniformTernary().sample(4096, SEED)


def test_different_parameters_give_different_seeded_sequences():
    # Each eta reads its own number of bits a sample from one byte stream.
    assert CenteredBinomial(2).sample(64, SEED) != CenteredBinomial(3).sample(64, SEED)


def test_centered_binomial_from_bytes_is_the_definition():
    # eta = 2 on one byte: bits 0-1 minus bits 2-3, then bits 4-5 minus 6-7.
    law = CenteredBinomial(2)
    assert law.byte_count(2) == 1
    assert law.from_bytes(2, bytes([0b0111_1011])) == [2 - 1, 2 - 1]
    assert law.from_bytes(2, bytes([0b1100_0011])) == [2, -2]
    # eta = 3: six bits a sample, ML-KEM's layout across byte boundaries.
    law = CenteredBinomial(3)
    data = bytes([0b11_000_111, 0b0000_1111, 0xFF])
    bits = [(data[t // 8] >> (t % 8)) & 1 for t in range(24)]
    expected = [
        sum(bits[6 * i : 6 * i + 3]) - sum(bits[6 * i + 3 : 6 * i + 6])
        for i in range(4)
    ]
    assert law.byte_count(4) == 3
    assert law.from_bytes(4, data) == expected


def test_bad_arguments_are_refused():
    for eta in (0, 33, -1):
        with pytest.raises(ValueError, match="eta"):
            CenteredBinomial(eta)
    for law in (RoundedGaussian, DiscreteGaussian):
        with pytest.raises(ValueError, match="sigma"):
            law(0.0)
    with pytest.raises(ValueError, match="count"):
        CenteredBinomial(2).sample(-1)
    with pytest.raises(ValueError, match="bytes"):
        CenteredBinomial(2).from_bytes(9, b"\x00\x00")
    with pytest.raises(ValueError, match="seeded"):
        RoundedGaussian(3.2).sample(4, SEED)
    assert CenteredBinomial(2).sample(0) == []
    assert UniformTernary().sample(0, SEED) == []
