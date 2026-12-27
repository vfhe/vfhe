# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The rejection sampler of the discrete Gaussian: every candidate of a
block against exact arithmetic, the precision of its acceptance, and the
law and the sequences of the samples."""

from __future__ import annotations

import decimal
import math
from collections import Counter
from fractions import Fraction

import pytest
from vfhe.crypto import seeded
from vfhe.stats import DiscreteGaussian, chi_square_test
from vfhe.util.bindings import ffi, lib

BITS = 156  # of the sampler's fixed-point numbers
LIMB = (1 << 52) - 1
SEED = b"a seed for the rejection sampler tests"


def base_table(base: int) -> list[int]:
    """The sampler's table of base distribution ``base``: entry i is
    floor(2^156 Pr[z0 > i])."""
    limbs = ffi.new("uint64_t[3]")
    table = []
    for i in range(lib.discrete_gaussian_rejection_base_length(base)):
        lib.discrete_gaussian_rejection_base_entry(limbs, base, i)
        table.append(limbs[0] | limbs[1] << 52 | limbs[2] << 104)
    return table


def rejection_form(sigma: float) -> tuple[Fraction, int, int]:
    """sigma = sigma0 2^l with sqrt(2) < sigma0 <= 2 sqrt(2), exactly:
    sigma0, l, and the base (0 for sigma0 <= 2, of parameter 2; 1 above, of
    parameter 2 sqrt(2))."""
    mantissa, exponent = math.frexp(sigma)
    sigma0, scale = 2 * Fraction(mantissa), exponent - 1
    if sigma0 * sigma0 <= 2:
        sigma0, scale = 2 * sigma0, scale - 1
    return sigma0, scale, int(sigma0 > 2)


def block_of(candidates: list[tuple[int, bool, int, int]], scale: int) -> bytes:
    """The bytes of a block holding the given candidates: each is the
    156-bit number z0 is drawn with, whether z = z0 + 1, u, and the 156-bit
    number the acceptance probability is compared with."""
    u_words = (scale + 63) // 64
    words = [[0] * 8 for _ in range(6 + u_words)]
    for lane, (draw, positive, u, uniform) in enumerate(candidates):
        for i in range(3):
            words[i][lane] = (draw >> (52 * i)) & LIMB
            words[3 + u_words + i][lane] = (uniform >> (52 * i)) & LIMB
        words[0][lane] |= int(positive) << 52
        for w in range(u_words):
            words[3 + w][lane] = (u >> (64 * w)) & ((1 << 64) - 1)
    return b"".join(x.to_bytes(8, "little") for row in words for x in row)


def from_block(sigma: float, block: bytes) -> list[int]:
    """The samples the sampler accepts from one block."""
    parameters = DiscreteGaussian(sigma)._rejection_parameters()
    words = lib.discrete_gaussian_rejection_sample_words(parameters.scale_bits)
    assert len(block) == lib.discrete_gaussian_rejection_block_bytes(
        parameters.scale_bits
    )
    out = ffi.new("uint64_t[]", 8 * words)
    count = lib.discrete_gaussian_rejection_from_block(out, parameters, block)
    data = ffi.buffer(out)
    return [
        int.from_bytes(data[8 * words * i : 8 * words * (i + 1)], "little", signed=True)
        for i in range(count)
    ]


def acceptance(
    sigma0: Fraction, base: int, z0: int, positive: bool, u: int, scale: int
) -> decimal.Decimal:
    """exp(B z0^2 - (z - c)^2 / (2 sigma0^2)) for c = u / 2^scale and B the
    base's 1/8 or 1/16, to the precision of the decimal context."""
    z = z0 + 1 if positive else -z0
    c = Fraction(u, 2**scale)
    exponent = Fraction(z0 * z0, 16 if base else 8) - (z - c) ** 2 / (2 * sigma0**2)
    return (decimal.Decimal(exponent.numerator) / exponent.denominator).exp()


# Both base distributions, sigma0 near each end of its range, small and
# large scales.
SIGMAS = [
    33.0,  # 2.0625 * 2^4, base 1
    45.3,  # 1.4156 * 2^5, base 0: just above sqrt(2)
    64.0,  # 2 * 2^5, base 0
    2.0**50,
    1.0000001 * 2.0**50,  # just above 2: base 1
    1.41 * 2.0**101,  # 2.82 * 2^100, base 1: just below 2 sqrt(2)
    3.0 * 2.0**300,  # 1.5 * 2^301, base 0
]


def test_sigma_is_split_into_a_base_and_a_scale():
    assert [rejection_form(sigma)[1:] for sigma in SIGMAS] == [
        (4, 1),
        (5, 0),
        (5, 0),
        (49, 0),
        (49, 1),
        (100, 1),
        (301, 0),
    ]
    for sigma in SIGMAS:
        sigma0, scale, base = rejection_form(sigma)
        assert sigma0 * 2**scale == Fraction(sigma) and 2 < sigma0**2 <= 8
        parameters = DiscreteGaussian(sigma)._rejection_parameters()
        assert (parameters.scale_bits, parameters.base) == (scale, base)


@pytest.mark.parametrize("base", [0, 1])
def test_a_base_table_is_its_gaussian_at_156_bits(base):
    with decimal.localcontext() as context:
        context.prec = 80
        divisor = 16 if base else 8  # twice the square of the parameter
        weights = [(-decimal.Decimal(z * z) / divisor).exp() for z in range(120)]
        total, above, expected = sum(weights), sum(weights), []
        for weight in weights:
            above -= weight
            entry = int(
                (above / total * (1 << BITS)).to_integral_value(decimal.ROUND_FLOOR)
            )
            if entry <= 0:
                break
            expected.append(entry)
    assert base_table(base) == expected
    assert len(expected) == (41 if base else 29)


@pytest.mark.parametrize("sigma", SIGMAS)
def test_every_candidate_of_a_block_is_decided_as_exact_arithmetic_decides(sigma):
    """Random blocks: z0 is the number of table entries above the draw, the
    candidate z 2^l - u is accepted when the uniform number is below its
    probability, and the accepted ones come out in order."""
    sigma0, scale, base = rejection_form(sigma)
    table = base_table(base)
    block_bytes = lib.discrete_gaussian_rejection_block_bytes(scale)
    assert block_bytes == 64 * (6 + (scale + 63) // 64)
    data = seeded.bytes(40 * block_bytes, b"test blocks", SEED + repr(sigma).encode())
    accepted_any = rejected_any = False
    u_words = (scale + 63) // 64
    with decimal.localcontext() as context:
        context.prec = 60
        for b in range(40):
            block = data[b * block_bytes : (b + 1) * block_bytes]
            words = [
                int.from_bytes(block[8 * i : 8 * i + 8], "little")
                for i in range(block_bytes // 8)
            ]
            expected = []
            for lane in range(8):
                # Word t of a candidate is word 8 t + lane of the block.
                mine = words[lane::8]
                draw = sum((mine[i] & LIMB) << (52 * i) for i in range(3))
                positive = bool(mine[0] >> 52 & 1)
                u = sum(mine[3 + w] << (64 * w) for w in range(u_words)) % (1 << scale)
                uniform = sum(
                    (mine[3 + u_words + i] & LIMB) << (52 * i) for i in range(3)
                )
                z0 = sum(draw < entry for entry in table)
                probability = acceptance(sigma0, base, z0, positive, u, scale)
                if decimal.Decimal(uniform) / (1 << BITS) < probability:
                    z = z0 + 1 if positive else -z0
                    expected.append(z * 2**scale - u)
            got = from_block(sigma, block)
            assert got == expected
            accepted_any |= bool(expected)
            rejected_any |= len(expected) < 8
    assert accepted_any and rejected_any


def candidates_of_every_z0(sigma: float):
    """For every z0 of the base table, eight candidates (z0, sign, u) with
    their exact acceptance probability times 2^156, rounded down."""
    sigma0, scale, base = rejection_form(sigma)
    table = base_table(base)
    for z0 in range(len(table) + 1):
        # A draw just below entry z0 - 1 gives exactly z0.
        draw = table[z0 - 1] - 1 if z0 else (1 << BITS) - 1
        row = []
        for lane in range(8):
            positive = lane % 2 == 1
            u = (0x9E3779B97F4A7C15F39CC0605CEDC835 * (lane + 3 * z0 + 1)) % (
                1 << scale
            )
            exact = acceptance(sigma0, base, z0, positive, u, scale) * (1 << BITS)
            row.append(
                (draw, positive, u, int(exact.to_integral_value(decimal.ROUND_FLOOR)))
            )
        yield z0, scale, row


PRECISION_SIGMAS = [33.0, 45.3, 64.0, 1.41 * 2.0**101]


@pytest.mark.parametrize("sigma", PRECISION_SIGMAS)
def test_the_acceptance_probability_is_computed_to_140_bits(sigma):
    """For candidates of every likely z0, the uniform number at which the
    sampler starts to reject is within 2^16 of the exact probability times
    2^156."""
    slack = 1 << 16
    with decimal.localcontext() as context:
        context.prec = 80
        for z0, scale, row in candidates_of_every_z0(sigma):
            candidates, expected = [], []
            for lane, (draw, positive, u, threshold) in enumerate(row):
                if threshold < 4 * slack:
                    continue  # too unlikely a candidate for this test
                below = lane < 4
                uniform = (
                    threshold - slack
                    if below
                    else min(threshold + slack, (1 << BITS) - 1)
                )
                candidates.append((draw, positive, u, uniform))
                if below or threshold + slack >= 1 << BITS:
                    expected.append(((z0 + 1) if positive else -z0) * 2**scale - u)
            candidates += [(0, False, 0, (1 << BITS) - 1)] * (
                8 - len(candidates)
            )  # rejected
            assert from_block(sigma, block_of(candidates, scale)) == expected


@pytest.mark.parametrize("sigma", PRECISION_SIGMAS)
def test_the_acceptance_probability_is_never_far_above_the_exact_one(sigma):
    """For candidates of every z0, likely or not: a uniform number at the
    exact probability times 2^156, plus a part in 2^135 of it and 1, is
    rejected. So a candidate is never accepted with a probability above
    (1 + 2^-135) times the exact one, plus 2^-155."""
    with decimal.localcontext() as context:
        context.prec = 220  # the probabilities go down to 2^-600
        top = (1 << BITS) - 1
        for z0, scale, row in candidates_of_every_z0(sigma):
            candidates, certain = [], []
            for draw, positive, u, threshold in row:
                uniform = threshold + (threshold >> 135) + 1
                candidates.append((draw, positive, u, min(uniform, top)))
                if uniform > top:  # a probability of 1, up to the slack: accepted
                    certain.append(((z0 + 1) if positive else -z0) * 2**scale - u)
            assert from_block(sigma, block_of(candidates, scale)) == certain


def test_a_candidate_at_the_centre_is_always_accepted():
    # z0 = 0, z = 0, u = 0: the sample 0, of probability 1, whatever the uniform number.
    scale = rejection_form(2.0**50)[1]
    top = (1 << BITS) - 1
    block = block_of([(top, False, 0, top)] * 8, scale)
    assert from_block(2.0**50, block) == [0] * 8


@pytest.mark.parametrize("sigma", [52.5, 64.0, 75.0, 90.0])
def test_samples_follow_the_discrete_gaussian(sigma):
    law = DiscreteGaussian(sigma)
    for samples in (law.sample(1 << 18), law.sample(1 << 18, SEED)):
        assert chi_square_test(Counter(samples), law.probabilities()).p_value > 1e-9
        assert max(abs(v) for v in samples) <= law.bound


@pytest.mark.parametrize("sigma", [2.0**50, 1.37 * 2.0**100, 1.9 * 2.0**300])
def test_wide_samples_have_the_shape_and_the_low_bits_of_the_gaussian(sigma):
    law = DiscreteGaussian(sigma)
    samples = law.sample(1 << 16, SEED)
    assert max(abs(v) for v in samples) <= law.bound
    # 64 classes of equal Gaussian mass, and the low four bits uniform.
    classes = Counter(
        min(63, int(64 * 0.5 * math.erfc(-(v / sigma) / math.sqrt(2)))) for v in samples
    )
    assert (
        chi_square_test(classes, {c: Fraction(1, 64) for c in range(64)}).p_value > 1e-9
    )
    low = Counter(v & 15 for v in samples)
    assert chi_square_test(low, {c: Fraction(1, 16) for c in range(16)}).p_value > 1e-9
    second_moment = sum(v * v for v in samples) / len(samples)
    assert math.isclose(math.sqrt(second_moment), sigma, rel_tol=0.02)


def test_seeded_sequences_are_the_ones_first_defined():
    """A seeded draw is a definition: these are its first samples, on every
    engine and platform, for as long as the sampler keeps its context."""
    assert DiscreteGaussian(80.0).sample(8, b"vfhe") == [
        6,
        -13,
        48,
        -80,
        103,
        -36,
        83,
        -30,
    ]
    assert DiscreteGaussian(2.0**50).sample(4, b"vfhe") == [
        1358525060665043,
        6648756846022,
        -362100893791309,
        953955337871888,
    ]
    assert DiscreteGaussian(1.37 * 2.0**100).sample(2, b"vfhe") == [
        94002986463966473797700828614,
        -299776174346271138002451674189,
    ]


def test_a_longer_seeded_draw_extends_a_shorter_one():
    law = DiscreteGaussian(123.0)
    long = law.sample(3000, SEED)
    for count in (0, 1, 7, 8, 9, 15, 16, 17, 1000, 2999):
        assert law.sample(count, SEED) == long[:count]
    assert law.sample(64, SEED) != law.sample(64, SEED + b"!")


def test_the_sampler_is_chosen_by_sigma_and_keeps_the_class_interface():
    assert not DiscreteGaussian(52.0)._by_rejection
    by_rejection = DiscreteGaussian(52.000001)
    assert by_rejection._by_rejection
    assert by_rejection.variance == Fraction(52.000001) ** 2
    assert by_rejection.bound == 30 * 2**5  # 1.625 * 2^5: the first base
    assert DiscreteGaussian(2.0**50).bound == 30 * 2**49  # 2 * 2^49: the first
    assert DiscreteGaussian(80.0).bound == 42 * 2**5  # 2.5 * 2^5: the second
    assert by_rejection.pmf(by_rejection.bound + 1) == 0.0
    assert math.isclose(sum(by_rejection.probabilities().values()), 1, abs_tol=1e-12)
    with pytest.raises(ValueError, match="too many values"):
        DiscreteGaussian(2.0**50).probabilities()
    # One word a sample up to scale 57: a native form.
    native = DiscreteGaussian(2.0**50).as_native()
    assert native.kind == lib.INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN_BY_REJECTION
    assert (native.sigma, native.rejection.scale_bits) == (2.0**50, 49)
    out = ffi.new("int64_t[]", 16)
    lib.integer_distribution_sample_from_seed(out, 16, native, b"vfhe", 4)
    assert list(out) == DiscreteGaussian(2.0**50).sample(16, b"vfhe")
    with pytest.raises(ValueError, match="64 bits"):
        DiscreteGaussian(2.0**70).as_native()
    assert DiscreteGaussian(2.0**70).sample(0) == []
