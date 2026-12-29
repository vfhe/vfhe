# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The quadratic extension of a pseudo-Mersenne prime field, against
polynomials modulo ``x^2 - w`` over Python integers (`_mul`, `_add`)."""

import io
import random

import pytest
from vfhe.arith import (
    Field,
    FieldElement,
    FieldVector,
    PseudoMersenneExtensionElement,
    PseudoMersenneField,
)
from vfhe.arith.codec import FieldCodec
from vfhe.crypto import hash_bytes

SEED = b"pseudo-mersenne-extension-tests!"


@pytest.fixture(params=[104, 100, 64, 156], ids="{}-bits".format)
def field(request):
    """2 limbs filled, 2 limbs shifted twice, and 3 limbs."""
    return PseudoMersenneField.generate(request.param, two_adicity=8, degree=2)


def _add(f, a, b, sign=1):
    return [(x + sign * y) % f.prime for x, y in zip(a, b, strict=True)]


def _mul(f, a, b):
    return [
        (a[0] * b[0] + f.w * a[1] * b[1]) % f.prime,
        (a[0] * b[1] + a[1] * b[0]) % f.prime,
    ]


def _ints(element) -> list[int]:
    return [int(a) for a in element.coefficients]


def _values(f) -> list[list[int]]:
    """Coefficient pairs at the edges, and random ones."""
    p = f.prime
    edges = [0, 1, 2, p - 1, p - 2, f.c, (1 << 52) - 1, 1 << 52]
    rng = random.Random(7)  # noqa: S311 - test data, not a key
    return [[a, b] for a in edges for b in edges] + [
        [rng.randrange(p), rng.randrange(p)] for _ in range(40)
    ]


# The field.


def test_the_parameters_of_the_field(field):
    p = field.prime
    assert (field.degree, field.d) == (2, 2)
    assert field.order == field.exceptional_set_size == p**2
    assert field.base == PseudoMersenneField(p)
    assert field.base.base is field.base and field.base.w == 0
    assert field.two_adicity == field.base.two_adicity
    # The default w is the least one that is not a square.
    assert pow(field.w, (p - 1) // 2, p) == p - 1
    assert all(pow(a, (p - 1) // 2, p) == 1 for a in range(1, field.w))


def test_a_square_w_and_another_degree_are_refused():
    p = PseudoMersenneField.generate(100, two_adicity=8).prime
    for w in (0, 1, 4, 9, p):
        with pytest.raises(ValueError, match="does not define a field"):
            PseudoMersenneField(p, 2, w)
    for degree in (0, 3, 4):
        with pytest.raises(ValueError, match=f"degree={degree} is not supported"):
            PseudoMersenneField(p, degree)


def test_fields_are_equal_when_their_parameters_are(field):
    p, w = field.prime, field.w
    same = PseudoMersenneField(p, 2, w)
    assert field == same and hash(field) == hash(same)
    assert field.digest() == same.digest()
    others = [field.base, PseudoMersenneField(p, 2, 4 * w)]
    for other in others:
        assert field != other and field.digest() != other.digest()
    assert PseudoMersenneField(p, 2, w - p) == field


def test_the_prime_field_is_what_it_was():
    base = PseudoMersenneField.generate(156, two_adicity=8)
    assert (base.degree, base.d, base.w) == (1, 1, 0)
    assert base == PseudoMersenneField(base.prime, 1, 5)
    assert len(FieldVector(base, 3)) == 3


# Elements.


def test_arithmetic_matches_polynomials(field):
    values = _values(field)
    for a, b in zip(values, values[1:] + values[:1], strict=True):
        x, y = FieldElement(field, a), FieldElement(field, b)
        assert _ints(x + y) == _add(field, a, b)
        assert _ints(x - y) == _add(field, a, b, -1)
        assert _ints(x * y) == _mul(field, a, b)
        assert _ints(-x) == _add(field, [0, 0], a, -1)
        assert _ints(x.square()) == _mul(field, a, a)


def test_x_squared_is_w(field):
    x = FieldElement(field, [0, 1])
    assert x * x == field(field.w)
    assert x * x != field(field.w + 1)


def test_ints_and_prime_field_elements_are_operands_on_either_side(field):
    a = [5, field.prime - 3]
    x, c = FieldElement(field, a), 11
    for operand in (c, field.base(c)):
        assert _ints(x + operand) == _ints(operand + x) == _add(field, a, [c, 0])
        assert _ints(x * operand) == _ints(operand * x) == _mul(field, a, [c, 0])
        assert _ints(x - operand) == _add(field, a, [c, 0], -1)
        assert _ints(operand - x) == _add(field, [c, 0], a, -1)
        assert (operand / x) * x == field(c)
        assert (x / operand) * operand == x


def test_operands_of_another_field_are_refused(field):
    x = field(3)
    other = PseudoMersenneField(field.prime, 2, 4 * field.w)
    elsewhere = PseudoMersenneField.generate(208)
    for operand in (other(3), elsewhere(3), True, "3", 1.5):
        with pytest.raises(TypeError):
            _ = x + operand
        with pytest.raises(TypeError):
            _ = operand * x
    with pytest.raises(ValueError, match="different field"):
        FieldElement(field, [elsewhere(3), 0])
    with pytest.raises(ValueError, match="3 coefficients"):
        FieldElement(field, [1, 2, 3])


def test_every_nonzero_element_has_an_inverse(field):
    for a in _values(field):
        x = FieldElement(field, a)
        if x:
            assert x * x.inverse() == field.one
            assert x**-1 == x.inverse()
        else:
            assert a == [0, 0]
            with pytest.raises(ZeroDivisionError):
                x.inverse()


def test_powers_and_the_frobenius_map(field):
    a = [3, 5]
    x, expected = FieldElement(field, a), [1, 0]
    for exponent in range(6):
        assert _ints(x**exponent) == expected
        expected = _mul(field, expected, a)
    assert x**field.prime == x.frobenius() == FieldElement(field, [3, -5])
    assert x.frobenius(2) == x.frobenius(0) == x
    assert x ** (field.order - 1) == field.one


def test_equality_hash_truth_and_int(field):
    x = FieldElement(field, [2, 0])
    assert x == field(2) == field.two and hash(x) == hash(field(2))
    assert x != field.base(2) and x != 2 and int(x) == 2
    assert not field.zero and FieldElement(field, [0, 1])
    with pytest.raises(ValueError, match="not an integer"):
        int(FieldElement(field, [2, 1]))


def test_bytes_and_digest(field):
    width = (field.bits + 7) // 8
    assert field.byte_length == 2 * width
    for a in _values(field):
        x = PseudoMersenneExtensionElement(field, a)
        encoded = b"".join(v.to_bytes(width, "big") for v in a)
        assert x.to_bytes() == encoded and field.from_bytes(encoded) == x
        assert x.hash() == x.digest() == hash_bytes(encoded)
    x, y = (
        PseudoMersenneExtensionElement(field, [1, 2]),
        PseudoMersenneExtensionElement(field, [3, 4]),
    )
    assert field.digest_elements([x, y]) == hash_bytes(x.to_bytes() + y.to_bytes())
    unreduced = field.prime.to_bytes(width, "big")
    for bad in (unreduced + bytes(width), bytes(width) + unreduced, encoded[:-1]):
        with pytest.raises(ValueError, match="encoding"):
            field.from_bytes(bad)
    with pytest.raises(ValueError, match="different field"):
        field.digest_elements([field.base(1)])


def test_samples_are_consecutive_draws_of_the_prime_field(field):
    draws = FieldVector(field.base, 8)
    draws.sample_random(SEED)
    for index in range(4):
        x = field.element_from_seed(SEED, index)
        assert list(x.coefficients) == [draws[2 * index], draws[2 * index + 1]]
    assert field.random_element(SEED) == field.element_from_seed(SEED, 0)
    assert field.random_exceptional(SEED) == field.random_element(SEED)
    fresh = {field.random_element() for _ in range(4)}
    assert len(fresh) == 4 and all(x.coefficients[1] for x in fresh)


def test_interpolation(field):
    # 7 + 3 t + x t^2 at t = 0, 1, 2, 3.
    x = FieldElement(field, [0, 1])
    values = [x * (t * t) + (7 + 3 * t) for t in range(4)]
    at = FieldElement(field, [9, 4])
    assert field.lagrange_interpolate(values, at) == x * at * at + at * 3 + 7


def test_the_root_of_unity_is_the_one_of_the_prime_field(field):
    root = field.root_of_unity(5)
    assert root == field(int(field.base.root_of_unity(5)))
    assert root**16 == -field.one


def test_what_the_extension_does_not_have(field):
    with pytest.raises(TypeError, match="no vector type"):
        FieldVector(field, 4)
    with pytest.raises(NotImplementedError):
        field.ntt_plan(4)


def test_the_field_goes_through_its_codec(field):
    other = PseudoMersenneField(field.prime, 2, 4 * field.w)
    for f in (field, field.base, other):
        stream = io.BytesIO()
        FieldCodec().encode(f, stream)
        stream.seek(0)
        assert FieldCodec().decode_strict(stream) == f
    wide = PseudoMersenneField(field.prime, 2, field.w * pow(3, 200, field.prime))
    if wide.w >> 64:
        with pytest.raises(ValueError, match="64 bits"):
            FieldCodec().encode(wide, io.BytesIO())


def test_the_fronts_build_it():
    field = Field(PseudoMersenneField.generate(100, two_adicity=8).prime, 2)
    assert field == PseudoMersenneField(field.prime, 2)
    assert type(FieldElement(field, [1, 2])) is PseudoMersenneExtensionElement
