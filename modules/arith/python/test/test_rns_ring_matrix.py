# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`RNSRing.linear_combinations` and `RNSRing.embed_subring`: a matrix of ring
elements times a vector of them, and the elements of a subring `Z_q[X^m]`."""

import pytest
from vfhe.arith import Polynomial, PolynomialMatrix, Ring, RNSRing, SubringMatrix, repr
from vfhe.util import parallel
from vfhe.util.bindings import ffi

# (N, split_degree, prime sizes): every word and kernel family.
SHAPES = [
    (64, 1, [50, 28]),
    (256, 2, [45, 60]),
    (1024, 4, [50, 28]),
    (64, 2, [12, 13]),
    (4096, 1, [28, 45, 59]),
]


@pytest.fixture(params=SHAPES, ids=lambda s: f"N{s[0]}-d{s[1]}-{s[2]}")
def ring(request):
    N, d, sizes = request.param
    return Ring(N, prime_size=sizes, split_degree=d)


@pytest.fixture
def threads():
    yield parallel.set_num_threads
    parallel.set_num_threads()


def test_matches_the_products_whatever_the_threads(ring, threads):
    elements = [ring.random_element() for _ in range(4)]
    elements[2].to_coeff()
    new = ring.random_element
    rows = [
        [new(), None, new(), new()],
        [None, None, None, None],
        [None, new(), None, None],
        [new(), new(), new(), new()],
        [new(), new(), None, new()],
    ]
    matrix = PolynomialMatrix(rows)
    zero = Polynomial(ring).from_array([0])
    expected = [
        sum(
            (a * x for a, x in zip(row, elements, strict=True) if a is not None),
            start=zero,
        )
        for row in rows
    ]
    before = [e.repr for e in elements]
    for n in (1, 3, 16):
        threads(n)
        outs = ring.linear_combinations(elements, matrix)
        assert outs == expected
        assert all(out.repr == repr.ntt for out in outs)
    assert [e.repr for e in elements] == before


def test_from_blocks_is_the_whole_matrix(ring):
    new = ring.random_element
    a, b = [[new(), None], [new(), new()]], [[new()], [None]]
    c, d = [[None, new()]], [[new()]]
    whole = PolynomialMatrix(
        [x + y for x, y in zip(a, b, strict=True)] + [[None, None, *d[0]]]
    )
    blocks = PolynomialMatrix.from_blocks(
        [
            [PolynomialMatrix(a), PolynomialMatrix(b)],
            [None, PolynomialMatrix(d)],
        ]
    )
    assert blocks.rows == whole.rows and blocks.ring == ring
    elements = [new() for _ in range(3)]
    assert ring.linear_combinations(elements, blocks) == ring.linear_combinations(
        elements, whole
    )
    with pytest.raises(ValueError, match="one height per row"):
        PolynomialMatrix.from_blocks([[PolynomialMatrix(a), PolynomialMatrix(c)]])
    with pytest.raises(ValueError, match="one height per row"):
        PolynomialMatrix.from_blocks([[PolynomialMatrix(a), None]])
    with pytest.raises(ValueError, match="of one length"):
        PolynomialMatrix.from_blocks([])


def test_refusals():
    ring = Ring(64, prime_size=[45, 45], split_degree=1)
    x = ring.random_element()
    other = Ring(128, prime_size=[45], split_degree=1).random_element()
    with pytest.raises(ValueError, match="one length"):
        PolynomialMatrix([[x], [x, x]])
    with pytest.raises(ValueError, match="one length"):
        PolynomialMatrix([])
    with pytest.raises(ValueError, match="one ring"):
        PolynomialMatrix([[x, other]])
    partial = ring.random_element()
    native = ffi.cast("RNS_Polynomial", partial.obj)
    native.rns_mask &= native.rns_mask - 1  # without one of its primes
    for matrix in (PolynomialMatrix, SubringMatrix):
        with pytest.raises(ValueError, match="every prime"):
            matrix([[x, partial]])
    with pytest.raises(ValueError, match="column per element"):
        ring.linear_combinations([x, x], PolynomialMatrix([[x]]))
    with pytest.raises(ValueError, match="over this ring"):
        ring.linear_combinations([x], PolynomialMatrix([[other]]))
    with pytest.raises(ValueError, match="over this ring"):
        ring.linear_combinations([other], PolynomialMatrix([[x]]))
    with pytest.raises(ValueError, match="at least one element"):
        SubringMatrix([[None]])


@pytest.mark.parametrize("n", [1, 8, 32, 256])
@pytest.mark.parametrize("sizes", [[14, 28], [45, 59]])
def test_embed_subring_substitutes_a_power_of_x(n, sizes):
    big = Ring(256, prime_size=sizes, split_degree=1)
    # The same primes, in the other order.
    small = RNSRing(n, primes=list(reversed(big.primes)), split_degree=1)
    f = small.random_element()
    coefficients = f.get_polynomial()
    spread = [0] * big.N
    spread[:: big.N // n] = coefficients
    f.to_NTT()
    image = big.embed_subring(f)
    assert image.repr == repr.ntt
    assert image == Polynomial(big).from_bigint_array(spread)


def test_embed_subring_refusals():
    ring = Ring(64, prime_size=[45], split_degree=1)
    with pytest.raises(ValueError, match="same primes"):
        ring.embed_subring(Ring(32, prime_size=[40], split_degree=1).random_element())
    with pytest.raises(ValueError, match="same primes"):
        Ring(32, primes=list(ring.primes), split_degree=1).embed_subring(
            ring.random_element()
        )
    split = Ring(64, prime_size=[45], split_degree=2)
    with pytest.raises(ValueError, match="split fully"):
        split.embed_subring(ring.random_element())
