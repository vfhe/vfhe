# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Vectors over the quadratic extension of a pseudo-Mersenne prime field,
against the same operation on lists of elements, and tables over it against
the definition of a multilinear polynomial.

The elements are tested on their own in `test_pseudo_mersenne_extension.py`.
"""

import itertools
import math
from array import array

import pytest
from vfhe.arith import (
    MLE,
    FieldElement,
    FieldVector,
    PseudoMersenneExtensionElement,
    PseudoMersenneExtensionVector,
    PseudoMersenneField,
)
from vfhe.arith.codec.field import element_size, vector_bytes, vector_from_bytes
from vfhe.crypto import Merkle, hash_bytes
from vfhe.util import parallel

LENGTHS = [1, 2, 7, 8, 9, 40]


@pytest.fixture(params=[(104, 8), (104, 46), (100, 8), (156, 8), (260, 8), (312, 8)])
def field(request):
    """Primes for every reduction of the product kernels: 104 bits with a small
    constant ``c`` takes the aligned one, with a 2-adicity of 46 the general
    one at a shift of 0, 100 bits a shift, and the rest more limbs."""
    bits, two_adicity = request.param
    return PseudoMersenneField.generate(bits, two_adicity=two_adicity, degree=2)


def _elements(field, n: int, seed: int) -> list:
    """`n` elements, among them those with every coefficient 0 or p - 1."""
    p = field.prime
    edges = [
        FieldElement(field, pair) for pair in itertools.product((0, p - 1), repeat=2)
    ]
    rest = [field.element_from_seed(bytes([seed]) * 32, i) for i in range(n)]
    return (rest[: n - 4] + edges if n >= 4 else rest)[:n]


def _vector(field, n: int, seed: int) -> PseudoMersenneExtensionVector:
    return PseudoMersenneExtensionVector(field, _elements(field, n, seed))


def _pair(field, a0: int, a1: int) -> PseudoMersenneExtensionElement:
    """The element ``a0 + a1 x``."""
    return PseudoMersenneExtensionElement(field, [a0, a1])


def _scalars(field) -> list:
    """One element of each kind an operation with a single element takes."""
    return [
        FieldElement(field, [5, field.prime - 2]),
        FieldElement(field, [0, 1]),
        field.base(field.prime - 9),
        11,
        0,
    ]


# Construction and access.


@pytest.mark.parametrize("n", [0, *LENGTHS])
def test_construction_and_access(field, n):
    elements = _elements(field, n, 1)
    v = FieldVector(field, elements)
    assert type(v) is PseudoMersenneExtensionVector and len(v) == n
    assert v.to_list() == list(v) == [v[i] for i in range(n)] == elements
    assert FieldVector(field, n).to_list() == [field.zero] * n
    copied = v.copy()
    if n:
        copied[-1] = 7
        assert copied[n - 1] == field(7) and v[-1] == elements[-1]
        assert copied != v
    mixed = PseudoMersenneExtensionVector(
        field, [3, field.base(4), FieldElement(field, [5, 6])]
    )
    assert [[int(a) for a in e.coefficients] for e in mixed] == [[3, 0], [4, 0], [5, 6]]


def test_components(field):
    v = _vector(field, 9, 1)
    for j, component in enumerate(v.components):
        assert component.field == field.base
        assert component.to_list() == [e.coefficients[j] for e in v]


# Arithmetic.


@pytest.mark.parametrize("n", LENGTHS)
def test_arithmetic_of_two_vectors(field, n):
    a, b, c = (_elements(field, n, seed) for seed in (1, 2, 3))
    b.reverse()  # so that the edge values do not meet only each other
    u, v, w = (FieldVector(field, x) for x in (a, b, c))
    assert (u + v).to_list() == [x + y for x, y in zip(a, b, strict=True)]
    assert (u - v).to_list() == [x - y for x, y in zip(a, b, strict=True)]
    assert (u * v).to_list() == [x * y for x, y in zip(a, b, strict=True)]
    assert (-u).to_list() == [-x for x in a]
    assert u.sum() == sum(a, start=field.zero)
    expected = [x + y * z for x, y, z in zip(a, b, c, strict=True)]
    assert u.fma(v, w).to_list() == expected
    assert (u**3).to_list() == [x * x * x for x in a]
    # The operands are as they were.
    assert (u.to_list(), v.to_list(), w.to_list()) == (a, b, c)


def test_arithmetic_with_one_element(field):
    a = _elements(field, 9, 1)
    u = FieldVector(field, a)
    for s in _scalars(field):
        assert (u + s).to_list() == (s + u).to_list() == [x + s for x in a]
        assert (u - s).to_list() == [x - s for x in a]
        assert (s - u).to_list() == u.rsub(s).to_list() == [s - x for x in a]
        assert (u * s).to_list() == (s * u).to_list() == [x * s for x in a]
        assert u.scale(s).to_list() == [x * s for x in a]
        assert u.fma(u, s).to_list() == [x + x * s for x in a]


def test_a_product_with_a_vector_over_the_prime_field(field):
    a = _elements(field, 9, 1)
    table = FieldVector(field.base, 9)
    table.sample_random(b"t" * 32)
    expected = [x * t for x, t in zip(a, table, strict=True)]
    assert FieldVector(field, a).mul(table).to_list() == expected


def test_the_result_may_overwrite_an_operand(field):
    a, b = _vector(field, 40, 1), _vector(field, 40, 2)
    s = FieldElement(field, [3, 4])
    for name in ("add", "sub", "mul"):
        expected = getattr(a, name)(b)
        for overwritten in (0, 1):
            operands = [a.copy(), b.copy()]
            out = operands[overwritten]
            assert getattr(operands[0], name)(operands[1], out=out) is out
            assert out == expected
        square, u = getattr(a, name)(a), a.copy()
        assert getattr(u, name)(u, out=u) == square
        with_element, u = getattr(a, name)(s), a.copy()
        assert getattr(u, name)(s, out=u) == with_element
    for index in range(3):
        operands = [a.copy(), b.copy(), _vector(field, 40, 3)]
        expected = operands[0].fma(operands[1], operands[2])
        first, second, third = operands
        assert first.fma(second, third, out=operands[index]) == expected


def test_products_at_the_bounds_of_the_reduction(field):
    """The largest columns two summed products give: every coefficient
    ``p - 1``, and with the largest ``w`` a kernel takes."""
    p = field.prime
    top = _pair(field, p - 1, p - 1)
    widest = next(
        w for w in range((1 << 52) - 1, 0, -1) if pow(w, (p - 1) // 2, p) == p - 1
    )
    for f in (field, PseudoMersenneField(p, 2, widest)):
        a, b = _pair(f, p - 1, p - 1), _pair(f, p - 2, p - 1)
        for x, y in ((a, a), (a, b), (b, b)):
            expected = [
                (p - int(x.coefficients[0])) * (p - int(y.coefficients[0])) + f.w,
                (p - int(x.coefficients[0])) + (p - int(y.coefficients[0])),
            ]
            assert [int(c) for c in (x * y).coefficients] == [e % p for e in expected]
            u, v = FieldVector(f, [x] * 9), FieldVector(f, [y] * 9)
            assert (u * v).to_list() == u.scale(y).to_list() == [x * y] * 9
    assert top * top == _pair(field, 1 + field.w, 2)


def test_products_on_several_threads(field):
    n = 3 << 13
    u, v = FieldVector(field, n), FieldVector(field, n)
    u.sample_random(b"u" * 32)
    v.sample_random(b"v" * 32)
    s = FieldElement(field, [3, field.prime - 4])
    results = []
    for threads in (1, 4):
        with parallel.local_num_threads(threads):
            results.append((u * v, u * s))
    assert results[0] == results[1]
    for i in (0, 1, n // 2, n - 1):
        assert results[0][0][i] == u[i] * v[i] and results[0][1][i] == u[i] * s


def test_inverse_and_frobenius(field):
    a = [x for x in _elements(field, 40, 1) if x]
    u = FieldVector(field, a)
    assert u.inverse().to_list() == [x.inverse() for x in a]
    for k in range(3):
        assert u.frobenius(k).to_list() == [x.frobenius(k) for x in a]
    u[5] = 0
    with pytest.raises(ValueError, match="invertible"):
        u.inverse()


# Movement.


def test_movement(field):
    a, b = _elements(field, 16, 1), _elements(field, 16, 2)
    u, v = FieldVector(field, a), FieldVector(field, b)
    for block in (1, 2, 8):
        even, odd = u.split_even_odd(block)
        assert even.to_list() == [a[i] for i in range(16) if not i // block % 2]
        assert odd.to_list() == [a[i] for i in range(16) if i // block % 2]
        written = FieldVector(field, 8), FieldVector(field, 8)
        u.split_even_odd(block, out=written)
        assert written == (even, odd)
    halves = FieldVector(field, 8), FieldVector(field, 8)
    assert u.split_even_odd(out=halves) == halves == u.split_even_odd()
    assert FieldVector.interleave(*halves) == u
    assert FieldVector.interleave(*halves, out=FieldVector(field, 16)) == u
    assert FieldVector.concat([u, v, u]).to_list() == a + b + a
    positions = [3, 0, 15, 3]
    gathered = [a[i] for i in positions]
    for indices in (positions, array("Q", positions), iter(positions)):
        assert u.query(indices).to_list() == gathered
    assert u.query([-1]).to_list() == [a[-1]]
    assert u.reindex([None, 0], 2).to_list() == [a[2], a[2], a[3], a[3]]
    target = FieldVector(field, 4)
    assert u.reindex([None, 0], 2, out=target) is target
    assert target.to_list() == [a[2], a[2], a[3], a[3]]


def test_a_view_shares_the_vector_s_memory(field):
    u = _vector(field, 24, 1)
    window = u.view(8, 8)
    assert window.to_list() == u.to_list()[8:16]
    window[0] = 5
    assert u[8] == field(5)
    window.add(1, out=window)
    assert u[8] == field(6)
    with pytest.raises(ValueError, match="multiple"):
        u.view(3, 8)


# Folds and round sums.


def test_folds(field):
    a, b = _elements(field, 16, 1), _elements(field, 16, 2)
    u, v = FieldVector(field, a), FieldVector(field, b)
    r = FieldElement(field, [7, 9])

    def fold(x, t):
        return [x[i] + (x[i + 1] - x[i]) * t for i in range(0, len(x), 2)]

    def dot(x, y):
        return sum((s * t for s, t in zip(x, y, strict=True)), start=field.zero)

    sums = tuple(dot(fold(a, t), fold(b, t)) for t in range(3))
    assert u.fold(r).to_list() == fold(a, r)
    assert u.fold(r, 8).to_list() == [
        x + (y - x) * r for x, y in zip(a[:8], a[8:], strict=True)
    ]
    assert u.fold_inner_products(v) == sums
    folded = [fold(a, r), fold(b, r)]
    after = tuple(dot(fold(folded[0], t), fold(folded[1], t)) for t in range(3))
    p, q, message = u.fold_and_inner_products(v, r)
    assert [p.to_list(), q.to_list()] == folded and message == after
    # f g^2 - f at four nodes, with weights.
    products = [[(1, (0, 1, 1)), (-1, (0,))]]
    weights = _elements(field, 8, 3)
    expected = tuple(
        sum(
            (
                w * (x * y * y - x)
                for w, x, y in zip(weights, fold(a, t), fold(b, t), strict=True)
            ),
            start=field.zero,
        )
        for t in range(4)
    )
    given = FieldVector(field, weights)
    assert FieldVector.fold_product_sums([u, v], products, 4, given) == [expected]
    tables, _ = FieldVector.fold_and_product_sums([u, v], r, products, 4)
    assert [t.to_list() for t in tables] == folded


def test_twisted_folds(field):
    a, b, t = (_vector(field, 8, seed) for seed in (1, 2, 3))
    t[4] = 1  # `_vector` ends in elements with zeros, which have no inverse
    r = FieldElement(field, [7, 9])
    lifted = FieldVector.lift_twisted(a, b, t)
    assert lifted[2] == a[1] + b[1] * t[1] and lifted[3] == a[1] - b[1] * t[1]
    untwist = (t * 2).inverse()
    assert lifted.fold_twisted(untwist, r) == a + b * r


def test_a_table_over_the_extension(field):
    """`eq`, evaluation, and the coefficient basis."""
    values = _elements(field, 8, 1)
    f = MLE(field=field, num_vars=3, evaluations=FieldVector(field, values))
    point = _elements(field, 3, 2)
    eq = MLE.eq(field, point, variables=f.variables)
    weights = []
    for index in range(8):
        weight = field.one
        for i, z in enumerate(point):
            weight = weight * (z if index >> i & 1 else field.one - z)
        weights.append(weight)
    assert eq.table.to_list() == weights
    value = sum((w * v for w, v in zip(weights, values, strict=True)), start=field.zero)
    assert f.evaluate(point, in_place=False).constant() == value
    coefficients = f.to_coefficients().table.to_list()
    monomials = [
        math.prod((z for i, z in enumerate(point) if index >> i & 1), start=field.one)
        for index in range(8)
    ]
    assert value == sum(
        (c * m for c, m in zip(coefficients, monomials, strict=True)), start=field.zero
    )


# Loading integers, sampling, and refusals.


def test_loading_integers(field):
    values = array("Q", [2**64 - 1, 5, 0, 300])
    u, reference = _vector(field, 9, 1), FieldVector(field.base, 9)
    u.set_uint64(values, start=2, shift=1, width=8)
    reference.set_uint64(values, start=2, shift=1, width=8)
    assert u.to_list()[2:6] == [field(int(x)) for x in reference.to_list()[2:6]]
    assert u.to_uint64() is None
    u, reference = _vector(field, 9, 1), FieldVector(field.base, 9)
    u.set_radix_decomposition(values, 4, 2, columns=2)
    reference.set_radix_decomposition(values, 4, 2, columns=2)
    assert u.to_list()[:8] == [field(int(x)) for x in reference.to_list()[:8]]
    assert u[8] == _vector(field, 9, 1)[8]
    u[8] = 1
    assert u.to_uint64() == array("Q", [*[int(x) for x in reference][:8], 1])


def test_samples_are_those_of_the_field(field):
    seed = b"s" * 32
    expected = [field.element_from_seed(seed, i) for i in range(12)]
    for start in (0, 3):
        u = FieldVector(field, 9)
        u.sample_random(seed, start)
        assert u.to_list() == expected[start : start + 9]
    u = FieldVector(field, 3)
    u.sample_random_at(seed, [11, 0, 11])
    assert u.to_list() == [expected[11], expected[0], expected[11]]
    for start, error in ((-1, ValueError), (True, TypeError)):
        with pytest.raises(error, match="start"):
            u.sample_random(seed, start)


# The transform.


def _values_in_order(field, coefficients: list, n: int) -> list:
    """The polynomial's values at ``psi^(2 brv(j) + 1)``, by Horner's rule."""
    psi, bits = field.root_of_unity(n.bit_length()), n.bit_length() - 1
    values = []
    for j in range(n):
        reversed_j = int(format(j, f"0{bits}b")[::-1], 2) if bits else 0
        z, value = psi ** (2 * reversed_j + 1), field.zero
        for c in reversed(coefficients):
            value = value * z + c
        values.append(value)
    return values


@pytest.mark.parametrize("n", [1, 2, 8, 64])
def test_the_transform_evaluates_the_polynomial(field, n):
    a, b = _elements(field, n, 1), _elements(field, n, 2)
    plan = field.ntt_plan(n)
    assert plan is field.ntt_plan(n) and plan.root_of_unity**n == -field.one
    u = FieldVector(field, a)
    transformed = plan.forward(u)
    assert transformed.to_list() == _values_in_order(field, a, n)
    assert u.to_list() == a and plan.inverse(transformed) == u
    assert plan.forward(u, in_place=True) is u and u == transformed
    # Two transforms in one vector.
    both = FieldVector(field, a + b)
    expected = _values_in_order(field, a, n) + _values_in_order(field, b, n)
    assert plan.forward(both, blocks=2).to_list() == expected
    assert plan.inverse(plan.forward(both, blocks=2), blocks=2) == both


def test_a_batch_of_padded_messages_and_its_layouts(field):
    a, b = _elements(field, 8, 1), _elements(field, 8, 2)
    interleaved = FieldVector(
        field, [x for pair in zip(a, b, strict=True) for x in pair]
    )
    plan = field.ntt_plan(16)
    expected = _values_in_order(field, a, 16) + _values_in_order(field, b, 16)
    assert plan.encode_blocks(interleaved, 2).to_list() == expected
    plan = field.ntt_plan(8)
    packed = plan.pack(interleaved, 2, layout="interleaved")
    assert packed.to_list() == a + b
    assert plan.unpack(packed, 2, layout="interleaved") == interleaved
    out = FieldVector(field, 16)
    assert plan.pack(interleaved, 2, out=out, layout="interleaved") is out
    assert out == packed


def test_what_the_transform_refuses(field):
    plan = field.ntt_plan(8)
    with pytest.raises(ValueError, match="2-adicity"):
        field.ntt_plan(1 << field.two_adicity)
    with pytest.raises(TypeError, match="ExtensionVector"):
        plan.forward(FieldVector(field.base, 8))
    other = PseudoMersenneField(field.prime, 2, 4 * field.w)
    with pytest.raises(ValueError, match="different field"):
        plan.forward(FieldVector(other, 8))
    with pytest.raises(ValueError, match="length"):
        plan.forward(FieldVector(field, 9))


# Digests and bytes, over the encodings of the elements.


@pytest.mark.parametrize("n", [0, *LENGTHS])
def test_bytes_and_the_digest_of_a_vector(field, n):
    u = _vector(field, n, 1)
    encoded = b"".join(e.to_bytes() for e in _elements(field, n, 1))
    assert u.to_bytes() == encoded == vector_bytes(u)
    assert len(encoded) == n * field.byte_length == n * element_size(field)
    for data in (encoded, bytearray(encoded), memoryview(encoded)):
        assert PseudoMersenneExtensionVector.from_bytes(field, data) == u
        assert vector_from_bytes(field, data) == u
    assert u.hash() == hash_bytes(encoded) == field.digest_elements(list(u))
    assert u.digest() != u.hash()


def test_a_malformed_encoding_is_refused(field):
    encoded = _vector(field, 3, 1).to_bytes()
    unreduced = field.prime.to_bytes(field.base.byte_length, "big")
    for bad in (
        encoded[:-1],
        encoded[: -field.base.byte_length],  # half an element is missing
        encoded[: -field.base.byte_length] + unreduced,
        unreduced + encoded[field.base.byte_length :],
    ):
        with pytest.raises(ValueError, match="encoding"):
            PseudoMersenneExtensionVector.from_bytes(field, bad)


def test_the_digests_of_windows_and_columns(field):
    """Against `hash_bytes` of the encodings, at strides on both sides of the
    padding unit, and for columns longer than one BLAKE3 chunk."""
    n = 200
    u = _vector(field, n, 1)
    encoded = [e.to_bytes() for e in u]
    for group, stride in [(1, 1), (2, 2), (3, 5), (8, 8), (64, 64), (1, n), (n, 1)]:
        windows = [
            hash_bytes(b"".join(encoded[k : k + group]))
            for k in range(0, n - group + 1, stride)
        ]
        assert u.hash_elements(group, stride) == b"".join(windows)
    for group, stride in [(1, 8), (4, 8), (2, 100), (3, 7), (8, 25), (25, 8), (n, 1)]:
        columns = [
            hash_bytes(b"".join(encoded[k + i * stride] for i in range(group)))
            for k in range(stride)
        ]
        assert u.hash_columns(group, stride) == b"".join(columns)
    assert u.hash_columns(4, 64) == u.hash_elements(n + 1, 1) == b""
    for method in (u.hash_elements, u.hash_columns):
        with pytest.raises(ValueError, match="positive"):
            method(0, 8)


def test_a_table_has_a_digest_and_a_tree(field):
    table = _vector(field, 32, 1)
    f = MLE(field=field, num_vars=5, evaluations=table)
    assert f.digest() != MLE(field=field, num_vars=5, evaluations=table + 1).digest()
    tree = Merkle.from_digests(table.hash_columns(4, 8))
    column = table.query([3, 11, 19, 27])
    assert Merkle.verify(
        tree.root, 3, 3, tree.open(3), column.hash(), hash=lambda digest: digest
    )


def test_operands_that_do_not_fit_are_refused(field):
    u = FieldVector(field, 8)
    other = PseudoMersenneField(field.prime, 2, 4 * field.w)
    strangers = [
        FieldVector(other, 8),
        FieldVector(PseudoMersenneField.generate(208), 8),
    ]
    for stranger in strangers:
        for name in ("add", "sub", "mul"):
            with pytest.raises(ValueError, match="different field"):
                getattr(u, name)(stranger)
        with pytest.raises(ValueError, match="different field"):
            u.add(u, out=stranger)
        with pytest.raises(ValueError, match="different field"):
            FieldVector.concat([u, stranger])
        assert u != stranger
    with pytest.raises(ValueError, match="different field"):
        _ = u + FieldVector(field.base, 8)
    with pytest.raises(ValueError, match="length"):
        _ = u * FieldVector(field, 7)
    with pytest.raises(ValueError, match="holds"):
        u.mul(u, out=FieldVector(field, 7))
    for value in (True, "1", other(1)):
        with pytest.raises((TypeError, ValueError)):
            _ = u * value
    with pytest.raises(TypeError, match="as a field element"):
        FieldVector(field.base, 8).scale(field.one)
