# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Field vectors over primes below 2^14, whose planes hold 16-bit words.

Every operation is checked against arithmetic on Python integers, written here
from the definition of ``F_p[x] / (x^d - w)``, and not against the library's own
elements. The lengths surround the kernels' word of 32 residues.
"""

from __future__ import annotations

import random
from array import array

import pytest
from vfhe.arith import MLE, ExtensionField, ExtensionFieldElement, FieldVector

#: (p, d, w) with x^d - w irreducible. The primes surround the powers of two at
#: which the kernels' constants change; the degrees are the ones compiled apart
#: (1, 2, 4, 8), others (3, 6), and one past the kernels' word arrays (32).
FIELDS = [
    (3, 1, 0),
    (257, 1, 0),
    (4093, 1, 0),
    (8209, 1, 0),
    (16381, 1, 0),
    (3, 2, 2),
    (8191, 2, 8190),
    (16381, 2, 2),
    (7681, 3, 17),
    (17, 4, 3),
    (4049, 4, 3),
    (12289, 4, 11),
    (7681, 6, 17),
    (257, 8, 3),
    (12289, 8, 11),
    (257, 32, 3),
]
LENGTHS = [1, 2, 31, 32, 33, 64, 100]


@pytest.fixture(params=FIELDS, ids=lambda f: f"p{f[0]}-d{f[1]}")
def field(request):
    p, d, w = request.param
    return ExtensionField(p, d, w)


class Model:
    """``F_p[x] / (x^d - w)`` on tuples of Python integers."""

    def __init__(self, field: ExtensionField) -> None:
        self.field, self.p, self.d, self.w = field, field.prime, field.d, field.w

    def mul(self, x, y):
        wide = [0] * (2 * self.d)
        for i, a in enumerate(x):
            for j, b in enumerate(y):
                wide[i + j] += a * b
        return tuple(
            (wide[k] + self.w * wide[k + self.d]) % self.p for k in range(self.d)
        )

    def add(self, x, y):
        return tuple((a + b) % self.p for a, b in zip(x, y, strict=True))

    def sub(self, x, y):
        return tuple((a - b) % self.p for a, b in zip(x, y, strict=True))

    def fold(self, u, v, r):
        return self.add(u, self.mul(r, self.sub(v, u)))

    def element(self, x) -> ExtensionFieldElement:
        return ExtensionFieldElement(self.field, list(x))

    def vector(self, rows) -> FieldVector:
        vector = FieldVector(self.field, len(rows))
        vector.set_coefficients(
            [array("Q", [row[j] for row in rows]) for j in range(self.d)]
        )
        return vector


def rows(vector: FieldVector) -> list[tuple]:
    return list(zip(*vector.coefficients(), strict=True))


@pytest.fixture
def model(field):
    return Model(field)


@pytest.fixture
def draw(model):
    """`draw(n)`: n elements, the first with every coefficient p - 1."""
    rng = random.Random(16)  # noqa: S311 - test data, not a key

    def elements(n):
        p, d = model.p, model.d
        return [
            tuple(p - 1 if i == 0 else rng.randrange(p) for _ in range(d))
            for i in range(n)
        ]

    return elements


def test_the_planes_hold_16_bit_words(field):
    assert field.word_bytes == 2
    vector = FieldVector(field, 33)
    assert vector._allocated_n == 64
    assert ExtensionField(16411).word_bytes == 8


@pytest.mark.parametrize("n", LENGTHS)
def test_elementwise(model, draw, n):
    x, y, z = draw(n), draw(n), draw(n)
    a, b, c = (model.vector(v) for v in (x, y, z))
    s = draw(2)[1]
    e = model.element(s)
    zero = (0,) * model.d
    assert rows(a + b) == [model.add(u, v) for u, v in zip(x, y, strict=True)]
    assert rows(a - b) == [model.sub(u, v) for u, v in zip(x, y, strict=True)]
    assert rows(-a) == [model.sub(zero, u) for u in x]
    assert rows(a + e) == [model.add(u, s) for u in x]
    assert rows(a - e) == [model.sub(u, s) for u in x]
    assert rows(e - a) == [model.sub(s, u) for u in x]
    products = [model.mul(u, v) for u, v in zip(x, y, strict=True)]
    assert rows(a * b) == products
    assert rows(a.scale(e)) == [model.mul(u, s) for u in x]
    assert rows(c.fma(a, b)) == [
        model.add(u, v) for u, v in zip(z, products, strict=True)
    ]
    assert rows(c.fma(a, e)) == [
        model.add(u, model.mul(v, s)) for u, v in zip(z, x, strict=True)
    ]
    # In place, over either operand.
    b.mul(a, out=b)
    assert rows(b) == products
    a.fma(a, a, out=a)
    assert rows(a) == [model.add(u, model.mul(u, u)) for u in x]
    total = zero
    for u in x:
        total = model.add(total, u)
    assert tuple(model.vector(x).sum().value) == total


@pytest.mark.parametrize("n", LENGTHS)
def test_products_with_a_table_over_the_prime_subfield(model, draw, n):
    if model.d == 1:
        pytest.skip("the field is its own prime subfield")
    x, y = draw(n), draw(n)
    a, b = model.vector(x), model.vector(y)
    scalars = [u[0] for u in draw(n)]
    table = FieldVector(ExtensionField(model.p), scalars)
    lifted = [(t,) + (0,) * (model.d - 1) for t in scalars]
    products = [model.mul(u, t) for u, t in zip(x, lifted, strict=True)]
    assert rows(a.mul(table)) == products
    assert rows(b.fma(a, table)) == [
        model.add(u, v) for u, v in zip(y, products, strict=True)
    ]


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("scalars", [(False, False), (True, False), (True, True)])
def test_fma_interleave(model, draw, n, scalars):
    x, y = draw(n), draw(n)
    factors, operands = [], []
    for scalar in scalars:
        values = draw(2)[1:] * n if scalar else draw(n)
        factors.append(values)
        operands.append(model.element(values[0]) if scalar else model.vector(values))
    got = FieldVector.fma_interleave(model.vector(x), model.vector(y), *operands)
    want = [
        model.add(x[i], model.mul(y[i], values[i]))
        for i in range(n)
        for values in factors
    ]
    assert rows(got) == want


@pytest.mark.parametrize(("n", "period"), [(1, 1), (33, 33), (128, 32), (96, 96)])
@pytest.mark.parametrize("subfield", [False, True])
def test_lift_and_fold_twisted(model, draw, n, period, subfield):
    x, y = draw(n), draw(n)
    twist = [t if any(t) else (1,) + (0,) * (model.d - 1) for t in draw(period)]
    if subfield:
        twist = [(t[0] or 1,) + (0,) * (model.d - 1) for t in twist]
        base = ExtensionField(model.p) if model.d > 1 else model.field
        table = FieldVector(base, [t[0] for t in twist])
    else:
        table = model.vector(twist)
    lifted = FieldVector.lift_twisted(model.vector(x), model.vector(y), table)
    want = []
    for i in range(n):
        product = model.mul(y[i], twist[i % period])
        want += [model.add(x[i], product), model.sub(x[i], product)]
    assert rows(lifted) == want
    # Folding with 1 / (2 t) recombines the two halves with r.
    if period == n:
        r = draw(2)[1]
        two = table.field.two
        untwist = table.scale(two).inverse()
        folded = lifted.fold_twisted(untwist, model.element(r))
        assert rows(folded) == [
            model.add(u, model.mul(r, v)) for u, v in zip(x, y, strict=True)
        ]


@pytest.mark.parametrize(("m", "count"), [(1, 5), (3, 4), (32, 2), (40, 3)])
def test_fold_twisted_blocks(model, draw, m, count):
    word, untwist, r = draw(2 * m * count), draw(m), draw(count)
    got = model.vector(word).fold_twisted_blocks(model.vector(untwist), model.vector(r))
    half = ((model.p + 1) // 2,) + (0,) * (model.d - 1)
    want = []
    for i in range(m * count):
        u, v = word[2 * i], word[2 * i + 1]
        mean = model.mul(model.add(u, v), half)
        scale = model.mul(untwist[i % m], r[i // m])
        want.append(model.add(mean, model.mul(model.sub(u, v), scale)))
    assert rows(got) == want


@pytest.mark.parametrize("n", [2, 32, 64, 66, 96, 256])
def test_folds_at_every_block(model, draw, n):
    x, r = draw(n), draw(2)[1]
    vector = model.vector(x)
    for block in (b for b in range(1, n // 2 + 1) if (n // 2) % b == 0):
        pairs = [i + i // block * block for i in range(n // 2)]
        lo, hi = vector.split_even_odd(block)
        assert rows(lo) == [x[i] for i in pairs]
        assert rows(hi) == [x[i + block] for i in pairs]
        assert rows(vector.fold(model.element(r), block)) == [
            model.fold(x[i], x[i + block], r) for i in pairs
        ]


SHAPES = [
    ([[(1, (0, 1))]], 3, 2),
    ([[(1, (0, 1, 2)), (-1, (2,))]], 4, 3),
    ([[(1, (0,))], [(-1, (1, 1)), (1, (0, 2))]], 3, 3),
]


@pytest.mark.parametrize("n", [4, 64, 68, 132])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("shape", range(len(SHAPES)))
def test_sums_of_products_of_folds(model, draw, n, weighted, shape):
    sums, nodes, count = SHAPES[shape]
    tables = [draw(n) for _ in range(count)]
    vectors = [model.vector(t) for t in tables]
    r = draw(2)[1]

    def expected(values, weights):
        out = []
        for products in sums:
            evals = []
            for t in range(nodes):
                node = (t % model.p,) + (0,) * (model.d - 1)
                total = (0,) * model.d
                for i in range(len(values[0]) // 2):
                    folds = [model.fold(v[2 * i], v[2 * i + 1], node) for v in values]
                    for sign, factors in products:
                        term = weights[i]
                        for j in factors:
                            term = model.mul(term, folds[j])
                        total = (model.add if sign > 0 else model.sub)(total, term)
                evals.append(total)
            out.append(evals)
        return out

    def plain(result):
        return [[tuple(e.value) for e in evals] for evals in result]

    one = (1,) + (0,) * (model.d - 1)
    weights = draw(n // 2) if weighted else [one] * (n // 2)
    got = FieldVector.fold_product_sums(
        vectors, sums, nodes, model.vector(weights) if weighted else None
    )
    assert plain(got) == expected(tables, weights)

    folded = [
        [model.fold(t[2 * i], t[2 * i + 1], r) for i in range(n // 2)] for t in tables
    ]
    weights = weights[: n // 4]
    outs, got = FieldVector.fold_and_product_sums(
        vectors,
        model.element(r),
        sums,
        nodes,
        model.vector(weights) if weighted else None,
    )
    assert [rows(v) for v in outs] == folded
    assert plain(got) == expected(folded, weights)


@pytest.mark.parametrize("p", [3329, 16381])
def test_long_sums_do_not_overflow_their_lanes(p):
    """Every coefficient at p - 1, for more pairs than a 32-bit lane takes."""
    field = ExtensionField(p)
    n = 1 << 13
    top = FieldVector(field, [p - 1] * n)
    values = top.fold_inner_products(top)
    assert [int(v) for v in values] == [(n // 2) % p] * 3


@pytest.mark.parametrize("n", [1, 40, 2048, 2500, 9000])
def test_inverse(model, n):
    if model.d > 8 and n > 2500:
        pytest.skip("the same path at a lower degree is enough")
    rng = random.Random(n)  # noqa: S311 - test data, not a key
    one = (1,) + (0,) * (model.d - 1)
    x = [
        (
            rng.randrange(1, model.p),
            *(rng.randrange(model.p) for _ in range(model.d - 1)),
        )
        for _ in range(n)
    ]
    inverse = model.vector(x).inverse()
    assert rows(model.vector(x) * inverse) == [one] * n
    assert all(
        model.mul(u, v) == one for u, v in zip(x[:50], rows(inverse), strict=False)
    )
    x[n // 2] = (0,) * model.d
    with pytest.raises(ValueError, match="not invertible"):
        model.vector(x).inverse()


def test_words_of_64_bits_are_reduced(model):
    rng = random.Random(64)  # noqa: S311 - test data, not a key
    n = 1100
    low = array("Q", [2**64 - 1 - (rng.getrandbits(20) << 12) for _ in range(n)])
    high = array("Q", [rng.getrandbits(64) for _ in range(n)])
    vector = FieldVector(model.field, n + 5)
    rest = (0,) * (model.d - 1)
    vector.set_uint64(low, start=5)
    assert rows(vector)[5:] == [(v % model.p, *rest) for v in low]
    vector.set_uint64(low, 3, shift=30, width=50, high=high)
    assert rows(vector)[3 : n + 3] == [
        (((v | h << 64) >> 30) % 2**50 % model.p, *rest)
        for v, h in zip(low, high, strict=True)
    ]
    vector.set_uint64(low, shift=7, width=1)
    assert rows(vector)[:n] == [((v >> 7) % 2, *rest) for v in low]
    vector.set_coefficients([low] * model.d, 2)
    assert rows(vector)[2 : n + 2] == [(v % model.p,) * model.d for v in low]


def test_moves_and_access(model, draw):
    x, y = draw(70), draw(70)
    a, b = model.vector(x), model.vector(y)
    assert [tuple(e.value) for e in a.to_list()] == x
    assert tuple(a[-1].value) == x[-1]
    a[3] = model.element(y[3])
    assert rows(a)[3] == y[3]
    a[3] = model.element(x[3])
    assert rows(FieldVector.concat([a, b])) == x + y
    pairs = [e for pair in zip(x, y, strict=True) for e in pair]
    assert rows(FieldVector.interleave(a, b)) == pairs
    assert rows(a.query([5, 0, 69, 5])) == [x[5], x[0], x[69], x[5]]
    assert rows(a.view(32, 38)) == x[32:]
    assert rows(a.view(32).view(32, 6)) == x[64:]
    assert a.copy() == a
    assert a != b
    # Bits of the index read out of order, one fixed and one new.
    assert rows(a.reindex([2, None, 0], offset=8)) == [
        x[8 + ((i & 1) << 2) + (i >> 2 & 1)] for i in range(8)
    ]
    big = draw(1024)
    order = [0, 1, 2, 3, 5, 4, 9, 8, 7, 6]
    assert rows(model.vector(big).reindex(order)) == [
        big[sum((i >> j & 1) << b for j, b in enumerate(order))] for i in range(1024)
    ]
    assert rows(a.frobenius(1)) == [tuple(e.frobenius(1).value) for e in a]


def test_views_start_and_end_anywhere(model, draw):
    """Nothing past a view's elements is read or written, whatever its length."""
    x, y = draw(100), draw(100)
    s = draw(2)[1]
    assert model.vector(x).padding_unit == 1
    for start, length in ((0, 16), (3, 1), (17, 50), (68, 32), (99, 1)):
        end = start + length
        a, b = model.vector(x), model.vector(y)
        window = a.view(start, length)
        assert rows(window) == x[start:end]
        window.mul(b.view(start, length), out=window)
        products = [model.mul(u, v) for u, v in zip(x, y, strict=True)]
        assert rows(a) == x[:start] + products[start:end] + x[end:]
        window.fma(b.view(0, length), model.element(s), out=window)
        assert rows(a)[:start] + rows(a)[end:] == x[:start] + x[end:]
        assert rows(window.copy()) == rows(a)[start:end]
        assert rows(window.frobenius(1)) == rows(a.frobenius(1))[start:end]


def test_digests_agree_between_elements_and_vectors(model):
    """An element is hashed in the words a vector holds, so a vector's digests are those of
    its elements, and a seed fills it with `element_from_seed`'s values."""
    vector = FieldVector(model.field, 40)
    vector.sample_random(b"seed", 3)
    elements = [model.field.element_from_seed(b"seed", 3 + i) for i in range(40)]
    assert vector.to_list() == elements
    digests = bytes(vector.hash_elements())
    assert digests == b"".join(e.digest() for e in elements)


@pytest.mark.parametrize(
    ("p", "d", "w", "n", "domain"),
    [
        (3329, 4, 3, 128, "base"),
        (12289, 2, 11, 2048, "base"),
        (12289, 2, 11, 4096, "extension"),
        (4049, 4, 3, 16, "extension"),
        (257, 8, 3, 256, "extension"),
    ],
)
@pytest.mark.parametrize("blocks", [1, 3, 40])
def test_transform(p, d, w, n, domain, blocks):
    if blocks == 40 and n > 256:
        pytest.skip("the shorter lengths cover the wide batches")
    field = ExtensionField(p, d, w)
    model = Model(field)
    plan = field.ntt_plan(n, domain=domain)
    rng = random.Random(n)  # noqa: S311 - test data, not a key
    x = [tuple(rng.randrange(p) for _ in range(d)) for _ in range(n * blocks)]
    source = model.vector(x)
    batch = plan.pack(source, blocks).copy()
    plan.forward(batch, blocks)
    values = rows(plan.unpack(batch, blocks))
    bits = n.bit_length() - 1
    psi = tuple(plan.root_of_unity.value)
    for block, position in ((0, 0), (blocks - 1, n - 1), (blocks // 2, n // 3)):
        exponent = 2 * int(f"{position:0{bits}b}"[::-1], 2) + 1
        point = (1,) + (0,) * (d - 1)
        for _ in range(exponent):
            point = model.mul(point, psi)
        total = (0,) * d
        for coefficient in reversed(x[block * n : (block + 1) * n]):
            total = model.add(model.mul(total, point), coefficient)
        assert values[block * n + position] == total
    plan.inverse(batch, blocks)
    assert rows(plan.unpack(batch, blocks)) == x


def test_a_multilinear_table_at_a_point(model, draw):
    x, point = draw(64), draw(6)
    table = MLE(field=model.field, num_vars=6, evaluations=model.vector(x))
    value = table.evaluate([model.element(z) for z in point]).constant()
    want = x
    for z in point:
        want = [model.fold(want[i], want[i + 1], z) for i in range(0, len(want), 2)]
    assert tuple(value.value) == want[0]
