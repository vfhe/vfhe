# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
import itertools
import random

import pytest
from vfhe.arith import (
    ExtensionField,
    ExtensionFieldElement,
    FieldElement,
    FieldVector,
    PseudoMersenneField,
)

#: A 61-bit prime for which x^d - 7 is irreducible for d = 2, 4 and 8.
PRIME = (1 << 61) - 31
SEED = b"test_seed_123"


def schoolbook_mul(a, b, prime, w, d):
    res = [0] * (2 * d - 1)
    for i in range(d):
        for j in range(d):
            res[i + j] = (res[i + j] + a[i] * b[j]) % prime
    for i in range(2 * d - 2, d - 1, -1):
        res[i - d] = (res[i - d] + res[i] * w) % prime
    return res[:d]


@pytest.mark.parametrize("d", [1, 2, 4, 8])
def test_field_arithmetic(d):
    w = 7
    field = ExtensionField(PRIME, d, w)
    rng = random.Random(42)  # noqa: S311 - test data, not a key

    # Random lists of coefficients
    a_coeffs = [rng.randint(0, PRIME - 1) for _ in range(d)]
    b_coeffs = [rng.randint(0, PRIME - 1) for _ in range(d)]

    a = ExtensionFieldElement(field, a_coeffs)
    b = ExtensionFieldElement(field, b_coeffs)

    # Test basic properties of zero and one
    assert a + field.zero == a
    assert a * field.one == a
    assert a * field.zero == field.zero

    # Test addition
    c_add = a + b
    expected_add = [(x + y) % PRIME for x, y in zip(a_coeffs, b_coeffs, strict=True)]
    assert [c_add.value[i] for i in range(d)] == expected_add

    # Test subtraction
    c_sub = a - b
    expected_sub = [(x - y) % PRIME for x, y in zip(a_coeffs, b_coeffs, strict=True)]
    assert [c_sub.value[i] for i in range(d)] == expected_sub

    # Test negation
    c_neg = -a
    expected_neg = [(-x) % PRIME for x in a_coeffs]
    assert [c_neg.value[i] for i in range(d)] == expected_neg
    assert a + c_neg == field.zero

    # Test multiplication against schoolbook oracle
    c_mul = a * b
    expected_mul = schoolbook_mul(a_coeffs, b_coeffs, PRIME, w, d)
    assert [c_mul.value[i] for i in range(d)] == expected_mul

    # Test exponentiation
    if d > 1:
        c_pow3 = a**3
        c_mul3 = a * a * a
        assert c_pow3 == c_mul3


@pytest.mark.parametrize("d", [2, 4, 8])
def test_field_inversion(d):
    w = 7
    field = ExtensionField(PRIME, d, w)
    rng = random.Random(1337)  # noqa: S311 - test data, not a key

    # Generate a random non-zero element
    while True:
        coeffs = [rng.randint(0, PRIME - 1) for _ in range(d)]
        if any(c != 0 for c in coeffs):
            break

    a = ExtensionFieldElement(field, coeffs)
    a_inv = a.inverse()

    prod = a * a_inv
    assert prod == field.one


def test_field_sampling_and_hashing():
    d = 4
    w = 7
    field = ExtensionField(PRIME, d, w)

    a = ExtensionFieldElement(field)
    a.sample_random(SEED)

    # Verify coefficients are within bounds
    for i in range(d):
        assert 0 <= a.value[i] < PRIME

    # Hash should be 32 bytes and consistent
    h1 = a.hash()
    h2 = a.hash()
    assert len(h1) == 32
    assert h1 == h2

    # Different seeds or elements should give different hashes
    b = ExtensionFieldElement(field)
    b.sample_random(SEED + b"extra")
    assert a != b
    assert a.hash() != b.hash()


def test_field_sampling_varies_within_one_element():
    """Coefficients of a single sampled element must be independent draws.

    A degree-d element has d degrees of freedom, so its coefficients must
    differ. Checking only that two seeds give different elements does not
    establish that, since a sampler can be seed-dependent and still emit one
    value repeated d times.
    """
    d = 8
    field = ExtensionField(PRIME, d, 7)
    a = ExtensionFieldElement(field)
    a.sample_random(SEED)
    coeffs = [a.value[i] for i in range(d)]
    assert len(set(coeffs)) == d
    assert all(0 <= c < PRIME for c in coeffs)

    # ...and sampling stays a pure function of the seed
    again = ExtensionFieldElement(field)
    again.sample_random(SEED)
    assert [again.value[i] for i in range(d)] == coeffs


@pytest.mark.parametrize("d", [1, 2, 4, 8])
def test_frobenius_is_the_map_the_exponentiation_defines(d):
    """x -> x^(p^k) as a coefficient map, against raising to the p-th power k
    times -- which is how the exponent stays inside what `__pow__` takes."""
    field = ExtensionField(PRIME, d, 7)
    a = ExtensionFieldElement(field)
    a.sample_random(SEED)
    for k in range(2 * d + 1):
        expected = a
        for _ in range(k % d):
            expected = expected**PRIME
        assert a.frobenius(k) == expected
        # ...and against the definition written out, whose exponent passes
        # 2**128 at k = 3 over this prime.
        assert a.frobenius(k) == a ** (PRIME ** (k % d))
    assert a.frobenius(0) == a
    assert a.frobenius(d) == a  # the group is cyclic of order d


def test_frobenius_is_a_field_automorphism():
    field = ExtensionField(PRIME, 4, 7)
    a, b = ExtensionFieldElement(field), ExtensionFieldElement(field)
    a.sample_random(SEED)
    b.sample_random(SEED + b"b")
    for k in (1, 2, 3):
        assert (a * b).frobenius(k) == a.frobenius(k) * b.frobenius(k)
        assert (a + b).frobenius(k) == a.frobenius(k) + b.frobenius(k)
    assert field.one.frobenius() == field.one
    # F_p is exactly what it fixes: a scalar is its own image.
    assert field(7).frobenius() == field(7)


@pytest.mark.parametrize("d", [1, 2, 4])
def test_pow_uses_every_bit_of_the_exponent(d):
    """The exponent is passed as the words it has, not squeezed into a fixed
    width. A truncated exponent yields a plausible field element, so only a
    reference computed a different way can tell."""
    field = ExtensionField(PRIME, d, 7)
    a = ExtensionFieldElement(field)
    a.sample_random(SEED)

    def by_squaring(exponent):
        result, base = field.one, a
        while exponent:
            if exponent & 1:
                result = result * base
            exponent >>= 1
            if exponent:
                base = base * base
        return result

    # Around the old 128-bit boundary, and far past it.
    for exponent in (0, 1, 127, 128, 129, 2**128 - 1, 2**128, 2**128 + 3, PRIME**3):
        assert a**exponent == by_squaring(exponent)
    # Fermat pins which field the result is in, which no algebraic identity does.
    assert a ** (PRIME**d) == a


def test_pow_inverts_for_a_negative_exponent():
    """As `PseudoMersenneElement.__pow__` does -- one API, one meaning. It
    used to reinterpret the sign as a huge positive exponent."""
    field = ExtensionField(PRIME, 4, 7)
    a = ExtensionFieldElement(field)
    a.sample_random(SEED)
    assert a**-1 == a.inverse()
    assert a**-3 == a.inverse() ** 3
    assert a**0 == field.one
    # A bool is an int to `isinstance`, so without the explicit rejection
    # `a ** True` would quietly mean `a ** 1`.
    with pytest.raises(TypeError, match="must be an int"):
        _ = a**True


def test_a_composite_modulus_is_rejected():
    """The field's arithmetic and its transforms assume a prime modulus: a
    root-of-unity search over a composite one never ends, so the
    constructor refuses it."""
    composite = 8388609 * (1 << 24) + 1  # 2^47 + 2^24 + 1, divisible by 5
    for modulus, degree, w in [(composite, 4, 13), (composite, 1, None), (91, 2, 3)]:
        with pytest.raises(ValueError, match="not prime"):
            ExtensionField(modulus, degree, w)
    ExtensionField(8388637 * (1 << 24) + 1, 4, 3)  # a prime of the same shape


def test_frobenius_rejects_a_negative_power():
    field = ExtensionField(PRIME, 4, 7)
    with pytest.raises(ValueError, match="negative"):
        field.one.frobenius(-1)


class TestFieldSurface:
    """What every `Field` offers regardless of implementation: int operands,
    the 2-adicity, and the one sampler API a protocol calls."""

    prime = (1 << 61) - 1

    def test_int_operands_coerce_on_either_side(self):
        field = ExtensionField(self.prime, 2, 3)
        a = ExtensionFieldElement(field, [5, 7])
        assert a + 3 == a + ExtensionFieldElement(field, 3)
        assert 3 + a == a + 3
        assert a - 3 == a - ExtensionFieldElement(field, 3)
        assert 3 - a == ExtensionFieldElement(field, 3) - a
        assert a * 4 == a * ExtensionFieldElement(field, 4)
        assert 4 * a == a * 4
        assert a - 1 == a + (self.prime - 1)
        assert a * 0 == field.zero

    def test_bool_and_other_types_are_not_operands(self):
        field = ExtensionField(self.prime, 2, 3)
        a = ExtensionFieldElement(field, [5, 7])
        for bad in (True, 1.5, "x"):
            with pytest.raises(TypeError):
                _ = a + bad  # pyright: ignore[reportOperatorIssue]
            with pytest.raises(TypeError):
                _ = a * bad  # pyright: ignore[reportOperatorIssue]

    def test_two_adicity(self):
        assert ExtensionField(self.prime, 1).two_adicity == 1  # 2^61 - 2 = 2 * odd
        k = ExtensionField(
            1073643521, 1
        ).two_adicity  # the 30-bit NTT prime, q == 1 mod 2^11
        assert k >= 11
        assert (1073643521 - 1) % (1 << k) == 0
        assert (1073643521 - 1) % (1 << (k + 1)) != 0

    def test_uniform_sampler_api(self):
        field = ExtensionField(self.prime, 2, 3)
        seeded = field.random_element(b"seed")
        assert seeded == field.random_element(b"seed")
        assert seeded != field.random_element(b"other")
        assert field.random_exceptional(seed=b"seed") == seeded
        fresh = [field.random_element() for _ in range(4)]
        assert len({tuple(e.value) for e in fresh}) == 4
        assert isinstance(field.random_exceptional(), FieldElement)


# The defining polynomial, and equality of fields.


def _has_no_factor(p: int, degree: int, w: int) -> bool:
    """Whether ``x^degree - w`` is irreducible over F_p, by dividing it by
    every monic polynomial of degree up to ``degree // 2``."""
    target = [-w % p] + [0] * (degree - 1) + [1]
    for d in range(1, degree // 2 + 1):
        for low in itertools.product(range(p), repeat=d):
            rest = list(target)
            for shift in range(degree - d, -1, -1):
                lead = rest[shift + d]
                for i, c in enumerate((*low, 1)):
                    rest[shift + i] = (rest[shift + i] - lead * c) % p
            if not any(rest):
                return False
    return True


@pytest.mark.parametrize(
    ("p", "degree"),
    [
        *[(p, 2) for p in (3, 7, 13)],
        *[(p, 3) for p in (7, 11, 13)],
        *[(p, 4) for p in (5, 7, 13)],
        (7, 6),
        (5, 8),
    ],
)
def test_only_an_irreducible_defining_polynomial_is_accepted(p, degree):
    """Every `w` modulo `p`, against trial division."""
    for w in range(p):
        if _has_no_factor(p, degree, w):
            assert ExtensionField(p, degree, w).w == w
        else:
            with pytest.raises(ValueError, match="not irreducible"):
                ExtensionField(p, degree, w)


def test_the_constant_is_taken_modulo_the_prime():
    assert ExtensionField(97, 2, 5 - 97) == ExtensionField(97, 2, 5)
    assert ExtensionField(97, 1, 4) == ExtensionField(97)


def test_equal_fields_are_equal_and_work_together():
    a, b = ExtensionField(97, 2, 5), ExtensionField(97, 2, 5)
    assert a == b and hash(a) == hash(b) and a.digest() == b.digest()
    x, y = FieldVector(a, [1, 2, 3]), FieldVector(b, [4, 5, 6])
    assert (x + y).to_list() == FieldVector(a, [5, 7, 9]).to_list()
    assert (x * y).sum() == a(32)
    for other in (
        ExtensionField(97, 2, 7),
        ExtensionField(97),
        ExtensionField(89, 2, 3),
    ):
        assert a != other
        with pytest.raises(ValueError, match="different field"):
            _ = x + FieldVector(other, [1, 2, 3])
    assert a != PseudoMersenneField.generate(156)
