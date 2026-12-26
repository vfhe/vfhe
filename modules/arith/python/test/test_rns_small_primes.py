# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Ring elements with a row over a prime below 2^14, held in 16-bit words, next
to rows of 32- and 64-bit words: every operation against its definition on
Python integers."""

from __future__ import annotations

import random

import pytest
from vfhe.arith import Polynomial, Ring, repr
from vfhe.arith.impl.rns.polynomial import _row_width
from vfhe.util.bindings import ffi

#: (N, split degree, prime sizes): 16-bit rows alone, beside the other words in
#: both orders, blocks shorter than a vector, and transforms of 32 to 1024 words.
SHAPES = [
    (16, 1, [12]),
    (16, 4, [13, 28]),
    (64, 2, [12, 13]),
    (64, 1, [50, 13, 29]),
    (1024, 1, [14, 60]),
    (1024, 4, [14, 28, 50]),
]


@pytest.fixture(params=SHAPES, ids=lambda s: f"N{s[0]}-d{s[1]}-{s[2]}")
def ring(request):
    n, d, sizes = request.param
    return Ring(n, prime_size=sizes, split_degree=d)


def _rng(seed=0):
    return random.Random(seed)  # noqa: S311 - test data, not a key


def _values(ring, seed):
    rng = _rng(seed)
    q = ring.q_l
    edges = [0, 1, q - 1, q // 2, q // 2 + 1]
    return edges + [rng.randrange(q) for _ in range(ring.N - len(edges))]


def _element(ring, values):
    return Polynomial(ring).from_bigint_array(values)


def _rows(ring, values):
    return [[v % p for v in values] for p in ring.primes]


def _negacyclic(a, b, n, q):
    # One product of integers: coefficients packed 2 log2(q) + log2(n) bits apart.
    bits = 2 * q.bit_length() + n.bit_length() + 1
    pack = lambda x: sum(v << (bits * i) for i, v in enumerate(x))  # noqa: E731
    c = pack(a) * pack(b)
    mask = (1 << bits) - 1
    c = [(c >> (bits * i)) & mask for i in range(2 * n)]
    return [(c[i] - c[i + n]) % q for i in range(n)]


def _centered(v, q):
    return v - q if v > q // 2 else v


def test_rows_below_2_14_hold_16_bit_words(ring):
    element = Polynomial(ring)  # owns the rows `p` points to
    p = ffi.cast("RNS_Polynomial", element.obj)
    for idx, prime in zip(ring.prime_indices, ring.primes, strict=True):
        width = 2 if prime < 1 << 14 else 4 if prime < 1 << 30 else 8
        assert _row_width(p.base, idx) == width
        assert (p.rows16[idx] != ffi.NULL) == (width == 2)
        assert (p.rows32[idx] != ffi.NULL) == (width == 4)
        assert (p.rows64[idx] != ffi.NULL) == (width == 8)
    assert any(prime < 1 << 14 for prime in ring.primes)


def test_loads(ring):
    values = _values(ring, 1)
    a = _element(ring, values)
    assert a.get_coeff_matrix() == _rows(ring, values)
    assert a.get_polynomial() == values
    signed = [_rng(2).randrange(-(2**63), 2**63) for _ in range(ring.N)]
    signed[:4] = [-(2**63), 2**63 - 1, -1, 1]
    assert Polynomial(ring).from_array(signed).get_coeff_matrix() == _rows(ring, signed)
    b = Polynomial(ring).from_coeff_matrix(_rows(ring, values))
    assert b == a
    for sample in (ring.random_element(ntt=False), ring.random_exceptional(ntt=False)):
        for row, p in zip(sample.get_coeff_matrix(), ring.primes, strict=True):
            assert max(row) < p


def test_ring_operations(ring):
    n, q = ring.N, ring.q_l
    x, y = _values(ring, 1), _values(ring, 2)[::-1]
    a, b = _element(ring, x), _element(ring, y)
    assert (a + b).get_polynomial() == [(u + v) % q for u, v in zip(x, y, strict=True)]
    assert (a - b).get_polynomial() == [(u - v) % q for u, v in zip(x, y, strict=True)]
    assert (-a).get_polynomial() == [-u % q for u in x]
    assert (a * b).get_polynomial() == _negacyclic(x, y, n, q)
    assert (a * a).get_polynomial() == _negacyclic(x, x, n, q)
    for s in (0, 1, -1, 12345678901, -(2**62)):
        assert (a * s).get_polynomial() == [u * s % q for u in x]
    square = a.copy()
    square *= a
    assert square == a * a
    back = a.copy()
    back.to_NTT()
    back.to_coeff()
    assert back.get_polynomial() == x


def test_automorphisms(ring):
    n, q = ring.N, ring.q_l
    x = _values(ring, 3)
    for gen in (3, 5, 2 * n - 1):
        expected = [0] * n
        for i, v in enumerate(x):
            j = i * gen % (2 * n)
            expected[j % n] = v if j < n else -v % q
        assert _element(ring, x).automorphism(gen).get_polynomial() == expected
        evaluated = _element(ring, x)
        evaluated.to_NTT()
        assert evaluated.automorphism(gen).get_polynomial() == expected


def test_inverse(ring):
    rng = _rng(4)
    while True:
        a = _element(ring, [rng.randrange(ring.q_l) for _ in range(ring.N)])
        try:
            product = a * a.fast_inverse()
        except (ValueError, ArithmeticError, RuntimeError):
            continue  # over a small prime a random element has a zero slot at times
        assert product.get_polynomial() == [1] + [0] * (ring.N - 1)
        return


def test_equality_and_digests(ring):
    x = _values(ring, 5)
    a, b = _element(ring, x), _element(ring, x)
    a.to_NTT()
    b.to_NTT()
    assert a == b
    assert a.digest() == b.digest()
    x[7] = (x[7] + 1) % ring.q_l
    c = _element(ring, x)
    c.to_NTT()
    assert a != c
    assert a.digest() != c.digest()


WORDS = [[14, 28, 50], [50, 14, 28], [28, 50, 14], [12, 13, 60]]


@pytest.mark.parametrize("sizes", WORDS, ids=str)
@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("keep", [1, 2])
def test_changes_of_modulus(sizes, split, keep):
    """Between rows of every pair of words: divisions with rounding down and to
    the nearest, and base conversions in both directions."""
    big = Ring(64, prime_size=sizes, split_degree=split)
    small = big.quotient_ring(ell=keep)
    q, r = big.q_l, small.q_l
    p = q // r
    x = _values(big, 6)
    floor = _element(big, x).floor_division(small).get_polynomial()
    assert floor == [v // p % r for v in x]
    nearest = _element(big, x).round_division(small).get_polynomial()
    # Each dropped prime rounds in turn, so the result is within one per prime.
    for got, v in zip(nearest, x, strict=True):
        error = _centered((got - v // p) % r, r)
        assert -(3 - keep) <= error <= 1 + (3 - keep)
    if keep == 2:
        assert nearest == [(v + p // 2) // p % r for v in x]
    approximate = _element(big, x).round_division_approximate(small).get_polynomial()
    for got, v in zip(approximate, x, strict=True):
        assert abs(_centered((got - v // p) % r, r)) <= 3

    y = _values(small, 7)
    lifted = _element(small, y).lift_to(big).get_polynomial()
    for got, v in zip(lifted, y, strict=True):
        assert (got - v) % r == 0
        assert (got - v) // r < keep + 1
    inside = [min(max(v, r // 8), r - r // 8) for v in y]
    exact = _element(small, inside).convert_base(ring=big, exact=True)
    assert exact.get_polynomial() == inside


@pytest.mark.parametrize("sizes", WORDS, ids=str)
@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("log_base", [1, 4, 7])
@pytest.mark.parametrize("centered", [False, True])
def test_radix_digits(sizes, split, log_base, centered):
    """The digits of one residue recompose to it, and are small in every row."""
    ring = Ring(64, prime_size=sizes, split_degree=split)
    x = _element(ring, _values(ring, 8))
    for row, prime in zip(x.get_coeff_matrix(), ring.primes, strict=True):
        levels = -(-prime.bit_length() // log_base)
        total = [0] * ring.N
        for level in range(levels):
            digit = x.decompose_digit(
                ring, [prime], log_base=log_base, level=level, centered=centered
            )
            words = digit.get_coeff_matrix()
            values = (
                [_centered(v, ring.primes[0]) for v in words[0]]
                if centered
                else words[0]
            )
            for other, p in zip(words, ring.primes, strict=True):
                assert other == [v % p for v in values]
            bound = 1 << (log_base - 1 if centered else log_base)
            assert all(abs(v) <= bound for v in values)
            total = [
                t + (v << (log_base * level))
                for t, v in zip(total, values, strict=True)
            ]
        assert [t % prime for t in total] == row


@pytest.mark.parametrize("sizes", WORDS, ids=str)
def test_residue_lifts(sizes):
    """A whole residue as a digit, plain and centered, into every other row."""
    ring = Ring(64, prime_size=sizes, split_degree=1)
    x = _element(ring, _values(ring, 9))
    for row, prime in zip(x.get_coeff_matrix(), ring.primes, strict=True):
        for centered in (False, True):
            values = [_centered(v, prime) for v in row] if centered else row
            digit = x.decompose_digit(ring, [prime], centered=centered)
            assert digit.get_coeff_matrix() == _rows(ring, values)


def test_seeded_elements(ring):
    for representation in (repr.coeff, repr.ntt):
        a = Polynomial(ring)
        lib = ring.lib
        lib.polynomial_RNS_expand_seeded(
            ffi.cast("RNS_Polynomial", a.obj), b"seed", 4, 1
        )
        a.repr = representation
        rows = a.get_coeff_matrix(representation)
        for row, p in zip(rows, ring.primes, strict=True):
            assert max(row) < p
            assert len(set(row)) > ring.N // 4
        if representation == repr.ntt:
            a.to_coeff()
        for idx in ring.prime_indices:
            assert lib.polynomial_RNS_matches_seeded(
                ffi.cast("RNS_Polynomial", a.obj),
                representation == repr.ntt,
                idx,
                b"seed",
                4,
                1,
            )
