# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Characterization tests for vfhe.arith over the cffi boundary.

Python big ints are the exact oracle: negacyclic schoolbook for the ring
product, CRT for reconstruction. Also covers domain conversion, automorphism,
slot inversion, the CKKS complex FFT roundtrip, and the multiprecision bridge.
"""

import cmath
import math
import random
from fractions import Fraction

import pytest
from vfhe.arith import (
    ComplexPolynomial,
    ComplexRing,
    Field,
    Multiprecision,
    Polynomial,
    Ring,
    RNSPolynomial,
    repr,
)
from vfhe.arith.number_theory import crt
from vfhe.util.bindings import ffi

N = 16
rng = random.Random(0xC0FFEE)  # noqa: S311 - test data, not a key


@pytest.fixture
def ring():
    return Ring(N, prime_size=[30, 30], split_degree=1)


def negacyclic_mul(a, b, q, n):
    out = [0] * n
    for i in range(n):
        for j in range(n):
            k = (i + j) % n
            s = (a[i] * b[j]) % q
            out[k] = (out[k] + (q - s if i + j >= n else s)) % q
    return out


def test_ring_and_roundtrip(ring):
    assert ring.ell == 2
    v = [i * 7 + 1 for i in range(N)]
    p = Polynomial(ring).from_array(v)
    assert p.get_polynomial() == [x % ring.q_l for x in v]


def test_multiply_matches_schoolbook(ring):
    a_c = [i + 1 for i in range(N)]
    b_c = [3 * i + 2 for i in range(N)]
    a = Polynomial(ring).from_array(a_c)
    b = Polynomial(ring).from_array(b_c)
    assert (a * b).get_polynomial() == negacyclic_mul(a_c, b_c, ring.q_l, N)


def test_add_sub_negate_scale(ring):
    a_c = [i * 7 + 1 for i in range(N)]
    b_c = [i * i + 3 for i in range(N)]
    a = Polynomial(ring).from_array(a_c)
    b = Polynomial(ring).from_array(b_c)
    assert (a + b).get_polynomial() == [
        (x + y) % ring.q_l for x, y in zip(a_c, b_c, strict=True)
    ]
    assert (a - b).get_polynomial() == [
        (x - y) % ring.q_l for x, y in zip(a_c, b_c, strict=True)
    ]
    assert (-a).get_polynomial() == [(-x) % ring.q_l for x in a_c]
    assert (a * 5).get_polynomial() == [(5 * x) % ring.q_l for x in a_c]
    assert (a + 9).get_polynomial() == [(a_c[0] + 9) % ring.q_l] + [
        x % ring.q_l for x in a_c[1:]
    ]


@pytest.mark.parametrize("sizes", [[30, 30], [50, 61]])
@pytest.mark.parametrize("ntt", [False, True])
@pytest.mark.parametrize(
    "k", [-1, -5, -(2**64) - 3, 2**64, 2**64 + 7, 3 * 2**130 + 1, -(2**200)]
)
def test_scale_by_any_integer(sizes, ntt, k):
    ring = Ring(N, prime_size=sizes, split_degree=1)
    a_c = [rng.randrange(ring.q_l) for _ in range(N)]
    a = Polynomial(ring).from_bigint_array(a_c)
    if not ntt:
        a.to_coeff()
    expected = [(k * x) % ring.q_l for x in a_c]
    assert (a * k).get_polynomial() == expected
    assert (k * a).get_polynomial() == expected
    a *= k
    assert a.get_polynomial() == expected


def test_scale_by_numpy_integers(ring):
    np = pytest.importorskip("numpy")
    a_c = [i * 7 + 1 for i in range(N)]
    a = Polynomial(ring).from_array(a_c)
    for k in (np.int64(-3), np.int32(4), np.uint64(2**64 - 1)):
        expected = [(int(k) * x) % ring.q_l for x in a_c]
        assert (a * k).get_polynomial() == expected
        b = a.copy()
        b *= k
        assert b.get_polynomial() == expected


@pytest.mark.parametrize("ntt", [False, True])
def test_a_ring_scalar_is_reused_across_products(ntt):
    ring = Ring(N, prime_size=[30, 50, 61], split_degree=1)
    scalar = ring.scalar([-1, 2**70 + 3, 5])
    for _ in range(3):
        a_c = [rng.randrange(ring.q_l) for _ in range(N)]
        a = Polynomial(ring).from_bigint_array(a_c)
        if not ntt:
            a.to_coeff()
        expected = [
            [(r * x) % p for x in row]
            for r, p, row in zip(
                scalar.residues, ring.primes, a.get_coeff_matrix(), strict=True
            )
        ]
        assert (a * scalar).get_coeff_matrix() == expected
        assert (scalar * a).get_coeff_matrix() == expected
        a *= scalar
        assert a.get_coeff_matrix() == expected
    assert ring.scalar(-3).residues == tuple((-3) % p for p in ring.primes)
    with pytest.raises(ValueError, match="expected 3 values"):
        ring.scalar([1, 2])


def test_a_ring_scalar_serves_its_quotients_only(ring):
    a = ring.random_element()
    quotient = ring.quotient_ring(ell=1)
    b = Polynomial(quotient).from_array(list(range(N)))
    k = ring.scalar(-7)
    assert (b * k).get_polynomial() == (b * -7).get_polynomial()
    with pytest.raises(ValueError, match="not over this ring"):
        _ = a * quotient.scalar(3)
    other = Ring(2 * N, prime_size=[30, 30], split_degree=1)
    with pytest.raises(ValueError, match="not over this ring"):
        _ = Polynomial(other).from_array([1] * (2 * N)) * k


def test_ntt_roundtrip(ring):
    v = [rng.randrange(ring.q_l) for _ in range(N)]
    p = Polynomial(ring).from_array(v)  # ends in NTT form
    p.to_coeff()
    p.to_NTT()
    p.to_coeff()
    assert p.get_polynomial() == [x % ring.q_l for x in v]


def test_automorphism_composition(ring):
    v = [rng.randrange(ring.q_l) for _ in range(N)]
    p = Polynomial(ring).from_array(v)
    # gen=3, gen^-1=11 (3*11=33==1 mod 2N=32) compose to identity
    s = p.automorphism(3).automorphism(11)
    assert s.get_polynomial() == p.get_polynomial()


def test_copy_and_eq(ring):
    a = ring.random_element()
    b = a.copy()
    assert a == b


def test_fast_inverse():
    r = Ring(N, prime_size=[30], split_degree=1)
    a = r.random_element()  # NTT form, uniform slots (nonzero w.h.p.)
    inv = a.fast_inverse()
    one = a * inv
    one.to_coeff()
    # a * a^-1 == 1 in every eval slot -> constant polynomial 1
    a.to_NTT()
    # in NTT/eval domain all slots are 1; check the product equals the all-ones poly
    prod_ntt = a * inv
    prod_ntt.to_coeff()
    # constant term 1, rest 0 (identity element)
    coeffs = prod_ntt.get_polynomial()
    assert coeffs[0] == 1 and all(c == 0 for c in coeffs[1:])


def test_fast_inverse_test_vectors():
    r = Ring(N, prime_size=[30], split_degree=1)
    q = r.primes[0]
    # Specific test vector of slots: [1, 2, 3, ..., N]
    slots = list(range(1, N + 1))
    a = Polynomial(r)
    a.from_coeff_matrix([slots], repr=repr.ntt)

    inv = a.fast_inverse()
    inv_slots = inv.get_coeff_matrix(repr=repr.ntt)[0]

    # Verify that inv_slots are the modular inverses of slots
    for x, y in zip(slots, inv_slots, strict=True):
        assert (x * y) % q == 1


def test_fast_inverse_zero_slot():
    r = Ring(N, prime_size=[30], split_degree=1)
    a = Polynomial(r)
    # Put a zero in one of the slots (e.g. index 5)
    slots = [i + 1 for i in range(N)]
    slots[5] = 0
    a.from_coeff_matrix([slots], repr=repr.ntt)

    with pytest.raises(ValueError, match="zero slot is not invertible"):
        a.fast_inverse()


def test_fast_inverse_multi_prime():
    r = Ring(N, prime_size=[30, 30, 30], split_degree=1)
    a = r.random_element()
    inv = a.fast_inverse()
    one = a * inv
    one.to_coeff()
    coeffs = one.get_polynomial()
    assert coeffs[0] == 1 and all(c == 0 for c in coeffs[1:])


def test_complex_fft_roundtrip():
    cN = 8
    cring = ComplexRing(cN)
    slots = [complex(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(cN)]
    cp = ComplexPolynomial(cring).from_array(slots)
    cp.IFFT()
    cp.FFT()
    out = list(cp)
    assert all(abs(out[i] - slots[i]) < 1e-6 for i in range(cN))


@pytest.mark.parametrize("n", [8, 64, 1024])
@pytest.mark.parametrize(
    "gen_of", [lambda _n: 3, lambda _n: 5, lambda n: 25 % (2 * n), lambda n: 2 * n - 1]
)
def test_ntt_domain_automorphism_matches_the_coefficient_one(n, gen_of):
    # Narrow and wide primes, and a ring that does not start at base index 0,
    # across the vectorized transform's minimum length.
    Rq = Ring(n, prime_size=[28, 50, 30, 45, 60], split_degree=1)
    mask = 0
    for idx in Rq.prime_indices[1:]:
        mask |= 1 << idx
    R = Rq.quotient_ring(mask=mask)
    gen = gen_of(n)
    a = R.random_element(ntt=False)
    expected = a.automorphism(gen)
    expected.to_NTT()

    a.to_NTT()
    idx = ffi.new("uint32_t[]", n)
    R.lib.polynomial_RNS_automorphism_index(idx, n, gen)
    out = Polynomial(R)
    R.lib.polynomial_RNS_permute(out.obj, a.obj, idx)
    out.repr = repr.ntt
    assert out.get_coeff_matrix(repr=repr.ntt) == expected.get_coeff_matrix(
        repr=repr.ntt
    )


@pytest.mark.parametrize("gen", [5, 2 * N - 1])
def test_automorphism_stays_in_the_ntt_domain(ring, gen):
    a = ring.random_element(ntt=False)
    in_coeff = a.automorphism(gen)
    assert in_coeff.repr == repr.coeff
    a.to_NTT()
    in_ntt = a.automorphism(gen)
    assert in_ntt.repr == repr.ntt and a.repr == repr.ntt
    assert in_ntt.get_coeff_matrix(repr=repr.coeff) == in_coeff.get_coeff_matrix(
        repr=repr.coeff
    )


def test_the_ntt_automorphism_index_is_built_once_per_degree_and_generator():
    # Every NTT-domain automorphism of one degree and generator reads the same
    # index array; reset_state empties the cache that holds it.
    from vfhe.arith import state
    from vfhe.arith.impl.rns.polynomial import _automorphism_index

    _automorphism_index.cache_clear()
    small = Ring(N, prime_size=[30], split_degree=1)
    wide = Ring(N, prime_size=[50, 60], split_degree=1)
    a, b = small.random_element(), wide.random_element()
    first = a.automorphism(5)
    assert a.automorphism(5) == first
    assert b.automorphism(5) == b.automorphism(5)
    info = _automorphism_index.cache_info()
    assert (info.misses, info.hits) == (1, 3)
    a.to_coeff()
    assert a.automorphism(5).get_coeff_matrix(
        repr=repr.coeff
    ) == first.get_coeff_matrix(repr=repr.coeff)
    assert _automorphism_index.cache_clear in state._RESETS


@pytest.mark.parametrize("split_degree", [1, 2, 4])
@pytest.mark.parametrize("n", [4, 16])
@pytest.mark.parametrize(
    "sizes", [[60], [28], [12], [28, 50, 30, 45, 60], [14, 28, 60], [60] * 12]
)
def test_centered_doubles_match_the_exact_crt(sizes, n, split_degree):
    # One prime takes a vectorized path from 8 coefficients on (narrow and
    # wide rows); more take Garner's. A split ring stores its coefficient rows
    # interleaved, and the output is still in coefficient order.
    Rq = Ring(n, prime_size=[40, *sizes], split_degree=split_degree)
    mask = 0
    for idx in Rq.prime_indices[1:]:
        mask |= 1 << idx
    R = Rq.quotient_ring(mask=mask)
    Q = math.prod(R.primes)
    half = (Q - 1) // 2
    values = [
        rng.randrange(Q),  # anywhere modulo Q
        rng.randrange(-(2**40), 2**40) % Q,  # small, of either sign
        half,  # the largest positive value
        half + 1,  # the most negative one
        0,
        Q - 1,
        *(rng.randrange(Q) for _ in range(10)),
    ][:n]
    p = Polynomial(R).from_bigint_array(values)
    p.to_coeff()
    out = ffi.new("double[]", R.N)
    R.lib.polynomial_RNSc_to_centered_doubles(out, p.obj, 0.5)
    for k, v in enumerate(values):
        centered = v - Q if v > half else v
        assert out[k] == pytest.approx(centered / 2, rel=1e-14, abs=0)


def test_a_ring_from_its_primes_alone():
    # One of the four documented ways to give the modulus, and the way to
    # build rings of two dimensions over the same primes.
    big = Ring(128, prime_size=[50, 45, 40], split_degree=1)
    small = Ring(64, primes=list(big.primes), split_degree=1)
    assert small.primes == big.primes
    assert small.prime_size == [50, 45, 40]
    assert small.base != big.base


def test_polynomials_of_two_degrees_are_never_equal():
    # Over the same primes, the zero of degree 64 and the zero of degree 128
    # agree on every coefficient the smaller one has.
    big = Ring(128, prime_size=[50, 45], split_degree=1)
    small = Ring(64, primes=list(big.primes), split_degree=1)
    assert Polynomial(small).from_array([0]) != Polynomial(big).from_array([0])
    assert Polynomial(big).from_array([0]) != Polynomial(small).from_array([0])


def test_short_arrays_are_padded_with_zeros():
    R = Ring(64, prime_size=[50, 50], split_degree=1)
    big = (1 << 90) + 7
    zeros = [0] * (R.N - 2)
    for _ in range(8):  # freed rows full of non-zero values to land on
        Polynomial(R).from_bigint_array([R.q_l - 1] * R.N)
        assert Polynomial(R).from_bigint_array([0, big]).get_polynomial() == [
            0,
            big,
            *zeros,
        ]
        assert Polynomial(R).from_array([0, 5]).get_polynomial() == [0, 5, *zeros]


@pytest.mark.parametrize("sizes", [[50], [60, 50], [60, 50, 40, 61]])
def test_get_polynomial_is_the_crt_of_the_rows(sizes):
    # Against number_theory.crt, coefficient by coefficient, including the
    # values at the edges of the signed range.
    R = Ring(64, prime_size=sizes, split_degree=1)
    q = R.q_l
    values = [rng.randrange(q) for _ in range(R.N - 6)]
    values += [0, 1, q // 2, q // 2 + 1, q - 1, q - 2]
    poly = Polynomial(R).from_bigint_array(values)
    rows = list(poly)
    expected = [crt([row[j] for row in rows], R.primes) for j in range(R.N)]
    assert expected == values
    assert poly.get_polynomial() == values
    signed = poly.get_polynomial(signed=True)
    assert signed == [v - q if 2 * v > q else v for v in values]
    assert all(-q < 2 * v <= q for v in signed)


def test_encode_rounding_is_round_half_to_even():
    # The native rounding (vectorized on avx512ifma) against Python's round.
    cring = ComplexRing(32)
    R = Ring(64, prime_size=[60, 60], split_degree=1)
    values = [rng.uniform(-(2**50), 2**50) for _ in range(40)]
    values += [k + 0.5 for k in range(-12, 12)]  # ties go to the even neighbour
    cp = ComplexPolynomial(cring)
    for i in range(32):
        cp.obj[i] = values[i]
        cp.obj[i + 32] = values[i + 32]
    native = cp.round_to_RNS_cpp(R)
    assert native.get_polynomial(signed=True) == [round(v) for v in values]


@pytest.mark.parametrize("n, split_degree", [(64, 1), (64, 2), (4, 1)])
def test_encode_rounding_is_exact_beyond_64_bits(n, split_degree):
    # Doubles of 2^63 and up are integers that no int64_t holds: they are
    # reduced exactly, in limbs, up to the largest double. One large value
    # sits alone in a vector of eight; the small values next to the large ones
    # still round to nearest even. n = 4 is shorter than a vector.
    cring = ComplexRing(n // 2)
    R = Ring(n, prime_size=[30, 60, 50], split_degree=split_degree)
    Q = math.prod(R.primes)
    large = [2.0**63, 2.0**124, math.nextafter(2.0**124, 0), 2.0**186, 1.5 * 2.0**1000]
    large += [math.nextafter(math.inf, 0)]  # the largest double: 17 limbs
    large += [rng.uniform(1, 2) * 2.0 ** rng.randrange(53, 1023) for _ in range(20)]
    if n == 4:
        values = [-large[-1], 2.5, -3.5, large[5]]
    else:
        values = [rng.uniform(-(2**40), 2**40) for _ in range(n)]
        values[0:6] = [k + 0.5 for k in range(-3, 3)]  # ties
        values[13] = -large[0]
        for i, v in zip(range(16, n, 2), large, strict=False):
            values[i] = rng.choice([-1, 1]) * v
    cp = ComplexPolynomial(cring)
    for i in range(n):
        cp.obj[i] = values[i]
    native = cp.round_to_RNS_cpp(R)
    assert native.get_polynomial() == [round(v) % Q for v in values]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_encode_refuses_a_non_finite_value(bad):
    cring = ComplexRing(32)
    R = Ring(64, prime_size=[60], split_degree=1)
    cp = ComplexPolynomial(cring)
    cp.obj[5] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        cp.round_to_RNS_cpp(R)
    with pytest.raises(ValueError, match="NaN or infinite"):
        cring.values_ifft_scale_round_to_RNS_batch([[1.0] * 32, [bad] * 32], R, 2.0**20)
    with pytest.raises(ValueError, match="NaN or infinite"):
        cring.values_ifft_scale_round_to_RNS_batch([[1.0] * 32], R, bad)


def _complex_fft_oracle(v, n, inverse):
    """The canonical embedding by its definition, in Python. Coefficient form
    holds c_k = a_k + i a_(k+n), a the 2n real coefficients; slot j is the
    evaluation at zeta^(5^j), zeta = exp(i pi / 2n)."""
    two_n = 2 * n
    zeta = [cmath.exp(1j * math.pi * t / two_n) for t in range(2 * two_n)]
    exponents = [pow(5, j, 2 * two_n) for j in range(n)]
    if inverse:
        # The other n evaluations are the conjugates, at zeta^(-5^j).
        a = [
            2
            / two_n
            * sum(
                s * zeta[(-e * k) % (2 * two_n)]
                for s, e in zip(v, exponents, strict=True)
            ).real
            for k in range(two_n)
        ]
        return [complex(a[k], a[k + n]) for k in range(n)]
    a = [c.real for c in v] + [c.imag for c in v]
    return [
        sum(a[k] * zeta[(e * k) % (2 * two_n)] for k in range(two_n)) for e in exponents
    ]


@pytest.mark.parametrize("cN", [1, 2, 4, 8, 16, 32])
def test_complex_fft_matches_oracle(cN):
    # Below 16 values the scalar FFT runs, so this range crosses the cutover
    # to the vector one.
    cring = ComplexRing(cN)
    slots = [complex(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(cN)]
    cp = ComplexPolynomial(cring).from_array(slots)
    cp.IFFT()
    coeffs = list(cp)
    expected = _complex_fft_oracle(slots, cN, inverse=True)
    assert all(abs(coeffs[i] - expected[i]) < 1e-9 for i in range(cN))
    cp *= 3.0
    cp.FFT()
    out = list(cp)
    expected = _complex_fft_oracle([3.0 * c for c in coeffs], cN, inverse=False)
    assert all(abs(out[i] - expected[i]) < 1e-9 for i in range(cN))
    assert all(abs(out[i] - 3.0 * slots[i]) < 1e-9 for i in range(cN))


def test_complex_polynomial_accepts_any_number():
    # Number types beyond the builtins: a subclass of complex (as array
    # libraries' complex scalars are) and a Real that is not a float.
    class Sub(complex):
        pass

    cring = ComplexRing(8)
    cp = ComplexPolynomial(cring).from_array([Fraction(1, 2), Sub(1, 2), 3, -2.5])
    cp[4] = Sub(0, -1)
    cp *= Fraction(2)
    assert list(cp)[:5] == [1, complex(2, 4), 6, -5, complex(0, -2)]
    with pytest.raises(NotImplementedError):
        cp[0] = "1"  # type: ignore[assignment]
    with pytest.raises(NotImplementedError):
        cp.from_array(["1"])  # type: ignore[list-item]


def test_ring_handles_stay_interned_past_hundreds_of_rings():
    # Native structures compare rings by handle, so one ring must keep one
    # handle however many distinct rings the process has used.
    Rq = Ring(16, prime_size=[30] * 9, split_degree=1)
    rings = []
    for subset in range(1, 1 << Rq.ell):
        mask = 0
        for i, idx in enumerate(Rq.prime_indices):
            if subset >> i & 1:
                mask |= 1 << idx
        rings.append(Rq.quotient_ring(mask=mask))
    handles = [r.arith_ring for r in rings]
    assert len({int(ffi.cast("uintptr_t", h)) for h in handles}) == len(rings)
    assert all(r.arith_ring == h for r, h in zip(rings, handles, strict=True))


def test_multiprecision_scalar_ops():
    mp = Multiprecision()
    a = rng.randrange(2**200)
    b = rng.randrange(2**180)
    a_mp = mp.load(a)
    b_mp = mp.load(b)
    mp.lib.mp_sub(a_mp, a_mp, b_mp)
    assert mp.scalar_digits(a_mp) == mp.scalar_digits(mp.load(a - b))

    a = rng.randrange(2**180)
    scale = rng.randrange(2**51)
    a_mp = mp.load(a)
    out_mp = mp.load(rng.randrange(2**250))
    mp.lib.mp_scale(out_mp, a_mp, mp.load_small(scale))
    assert mp.scalar_digits(out_mp) == mp.scalar_digits(mp.load(scale * a))


def test_multiprecision_from_rns():
    r = Ring(2**12, 200, split_degree=1)
    a = r.random_element()
    mp = Multiprecision()
    crt = mp.compute_crt_consts(r.primes)
    a_mp = mp.from_polynomial(a, crt)
    assert mp.poly_to_list(a_mp) == a.get_polynomial()


# The RNS base is shared by every ring of the same (N, split_degree) and grows
# as rings are built, so a ring's primes sit at arbitrary base indices and the
# rows between them belong to other rings. Reconstruction has to follow the
# polynomial's own mask; walking the base instead read rows it does not own.
@pytest.mark.parametrize(
    "sizes",
    [
        [30, 30],  # narrow rows, and primes far below a 52-bit digit
        [20, 50, 20, 50],  # narrow and wide rows in one ring
        [14, 30, 50],  # rows of each of the three words
        [49] * 9,  # more primes than a 52-bit CRT quotient would allow
    ],
)
def test_multiprecision_from_rns_off_the_start_of_the_base(sizes):
    N_mp = 2**10
    Ring(N_mp, prime_size=[31, 31], split_degree=1)  # claims the first indices
    r = Ring(N_mp, prime_size=sizes, split_degree=1)
    mp = Multiprecision()
    a = r.random_element()
    a_mp = mp.from_polynomial(a, mp.compute_crt_consts(r.primes))
    assert mp.poly_to_list(a_mp) == a.get_polynomial()


def test_multiprecision_from_rns_over_a_non_contiguous_quotient():
    r = Ring(2**10, prime_size=[35, 40, 45, 50], split_degree=1)
    sub = r.quotient_ring(mask=(1 << r.prime_indices[0]) | (1 << r.prime_indices[3]))
    mp = Multiprecision()
    a = sub.random_element()
    a_mp = mp.from_polynomial(a, mp.compute_crt_consts(sub.primes))
    assert mp.poly_to_list(a_mp) == a.get_polynomial()


def test_compute_crt_consts_rejects_primes_wider_than_a_digit():
    r = Ring(2**10, prime_size=[60, 60], split_degree=1)
    with pytest.raises(ValueError, match="52 bits"):
        Multiprecision().compute_crt_consts(r.primes)


def _round_scaled(c, q, k):
    """``round(2**k * c / q)`` mod 2**k on the centered representative, in
    exact integer arithmetic -- the oracle for the native rescale."""
    c = c - q if c > q // 2 else c
    num = c << k
    t = (2 * num + q) // (2 * q) if num >= 0 else -((-2 * num + q) // (2 * q))
    return t % (1 << k)


@pytest.mark.parametrize(
    "sizes", [[40], [30, 30], [32, 32, 32], [20, 50, 20, 50], [14, 30, 50]]
)
@pytest.mark.parametrize("k", [1, 8, 32, 52, 63, 64])
def test_rescale_to_power_of_two(sizes, k):
    Ring(2**9, prime_size=[31, 31], split_degree=1)  # not the first of its base
    r = Ring(2**9, prime_size=sizes, split_degree=1)
    q = math.prod(r.primes)
    # The halves are where the rounding and the centering both turn over.
    values = [0, 1, q - 1, q // 2, q // 2 + 1] + [
        rng.randrange(q) for _ in range(2**9 - 5)
    ]
    poly = Polynomial(r).from_bigint_array(values)

    got = list(poly.rescale_to_power_of_two(k))
    assert got == [_round_scaled(c, q, k) for c in values]
    # The rescale reads; it must not have changed the polynomial's value.
    assert poly.get_polynomial() == values


@pytest.mark.parametrize(
    ("n", "sizes", "split_degree"),
    [(2**9, [40, 40], 4), (2**4, [40], 4), (2**3, [45, 45], 8), (2**9, [30, 30], 2)],
)
def test_rescale_to_power_of_two_is_in_natural_order(n, sizes, split_degree):
    r = Ring(n, prime_size=sizes, split_degree=split_degree)
    q = math.prod(r.primes)
    values = [rng.randrange(q) for _ in range(n)]
    poly = Polynomial(r).from_bigint_array(values)
    got = list(poly.rescale_to_power_of_two(32))
    assert got == [_round_scaled(c, q, 32) for c in values]


@pytest.mark.parametrize("k", [8, 64])
def test_rescale_to_power_of_two_at_the_exact_half(k):
    # The rescale rounds on `2**k * c mod q >= (q+1)/2`, and the tie is the one
    # case an oracle over random coefficients will not reach: it needs the
    # comparison to run out of digits with every one of them equal.
    r = Ring(2**9, prime_size=[30, 30, 30], split_degree=1)
    q = math.prod(r.primes)
    tie = (q + 1) // 2 * pow(pow(2, k, q), -1, q) % q
    assert (tie << k) % q == (q + 1) // 2  # the tie really is one
    values = [tie, (tie + 1) % q, (tie - 1) % q] + [0] * (2**9 - 3)
    got = list(Polynomial(r).from_bigint_array(values).rescale_to_power_of_two(k))
    assert got == [_round_scaled(c, q, k) for c in values]


@pytest.mark.parametrize("sizes", [[40], [40, 40], [20, 50, 14]])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_rescale_to_power_of_two_on_a_ring_shorter_than_eight(n, sizes):
    r = Ring(n, prime_size=sizes, split_degree=1)
    q = math.prod(r.primes)
    values = [q - 1, q // 2, q // 2 + 1, rng.randrange(q)][:n]
    got = list(Polynomial(r).from_bigint_array(values).rescale_to_power_of_two(32))
    assert got == [_round_scaled(c, q, 32) for c in values]


def test_rescale_to_power_of_two_rejects_a_width_over_a_word():
    r = Ring(2**9, prime_size=[30, 30], split_degree=1)
    with pytest.raises(ValueError, match="between 1 and 64"):
        r.random_element().rescale_to_power_of_two(65)


def test_quotient_ring_rejects_mask_bits_outside_its_primes():
    big = Ring(2**10, prime_size=[17, 17, 17, 17, 22], split_degree=1)
    small = Ring(2**10, prime_size=[32, 32], split_degree=1)
    with pytest.raises(ValueError, match="not among the given primes"):
        big.quotient_ring(mask=big.mask | small.mask)

    # `union` is the way to name both rings' primes at once.
    both = big.union(small)
    assert both.mask == big.mask | small.mask
    assert both.quotient_ring(mask=small.mask).primes == small.primes


@pytest.mark.parametrize("split_degree", [2, 4, 8])
def test_fast_inverse_generic(split_degree):
    r = Ring(128, prime_size=[30], split_degree=split_degree)
    a = r.random_element()
    inv = a.fast_inverse()
    one = a * inv
    one.to_coeff()
    coeffs = one.get_polynomial()
    assert coeffs[0] == 1 and all(c == 0 for c in coeffs[1:])


# (N, split_degree, prime sizes): narrow (28-bit) and wide rows, several
# primes, and rings with enough slots for the vectorized inversion.
INVERSE_SHAPES = [
    (16, 4, [28, 30]),
    (64, 2, [28, 50]),
    (256, 4, [28, 40, 60]),
    (512, 16, [61, 28]),
    (256, 4, [14, 28, 40]),
    (8192, 4, [28, 60]),
]


@pytest.mark.parametrize(
    "shape", INVERSE_SHAPES, ids=lambda s: f"N{s[0]}-d{s[1]}-{s[2]}"
)
def test_fast_inverse_generic_shapes(shape):
    N_, d, sizes = shape
    ring = Ring(N_, prime_size=sizes, split_degree=d)
    lowest = ring.mask & -ring.mask
    # The ring itself, and a ring over the same base without its first prime.
    for r in (ring, ring.quotient_ring(mask=ring.mask & ~lowest)):
        a = Polynomial(r).from_array([rng.randrange(1 << 27) for _ in range(N_)])
        a.to_NTT()
        inv = a.fast_inverse()
        one = a * inv
        one.to_coeff()
        coeffs = one.get_polynomial()
        assert coeffs[0] == 1 and all(c == 0 for c in coeffs[1:])

        # Slot s is entries s * d .. s * d + d - 1 of a row of the NTT matrix;
        # make the last slot of the last prime zero.
        m = [list(row) for row in a.get_coeff_matrix(repr=repr.ntt)]
        m[-1][N_ - d :] = [0] * d
        z = Polynomial(r).from_coeff_matrix(m, repr=repr.ntt)
        with pytest.raises(ValueError, match="zero slot is not invertible"):
            z.fast_inverse()


# --------------------------------------------------------------------------
# Short transforms and short element-wise lengths
#
# The vectorized kernels need two AVX512 lane groups per NTT butterfly stage
# and one per element-wise step, so below those the transforms used to skip
# every stage (forward) or walk off the buffer (inverse), and the element-wise
# kernels computed nothing at all. Both now fall back to the size-generic
# scalar path, so the results must match the big-int oracle at every length --
# and, since only one engine is loaded per process, the oracle is what pins
# this down rather than a cross-engine comparison.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "split_degree"),
    [(4, 1), (8, 1), (16, 1), (16, 4), (32, 4), (64, 16), (64, 4)],
)
def test_short_transform_matches_oracle(n, split_degree):
    r = Ring(n, prime_size=[30], split_degree=split_degree)
    q = r.primes[0]
    a_c = [rng.randrange(q) for _ in range(n)]
    b_c = [rng.randrange(q) for _ in range(n)]
    a = Polynomial(r).from_array(a_c)
    b = Polynomial(r).from_array(b_c)
    assert (a * b).get_polynomial() == negacyclic_mul(a_c, b_c, q, n)
    # forward then inverse is the identity (the inverse used to segfault here)
    round_trip = a.copy()
    round_trip.to_coeff()
    round_trip.to_NTT()
    assert round_trip.get_polynomial() == a_c


@pytest.mark.parametrize(("n", "split_degree"), [(16, 4), (64, 16), (8, 1)])
def test_short_elementwise_matches_oracle(n, split_degree):
    """Element-wise ops on a ring whose per-block length is under one vector."""
    r = Ring(n, prime_size=[30], split_degree=split_degree)
    q = r.primes[0]
    coeffs = [rng.randrange(q) for _ in range(n)]
    for as_ntt in (True, False):
        a = Polynomial(r).from_array(coeffs)
        if not as_ntt:
            a.to_coeff()
        # adding a constant touches only the first N/split_degree slots, which
        # is where a dropped vector tail used to make it a silent no-op
        assert (a + 5).get_polynomial() == [(coeffs[0] + 5) % q, *coeffs[1:]]
        assert (a * 3).get_polynomial() == [(c * 3) % q for c in coeffs]
        assert (-a).get_polynomial() == [(q - c) % q for c in coeffs]
        assert (a + a).get_polynomial() == [(2 * c) % q for c in coeffs]
        assert (a - a) == 0


# --------------------------------------------------------------------------
# Representation hygiene
# --------------------------------------------------------------------------


def test_reading_a_polynomial_preserves_its_representation(ring):
    """Readers convert a copy, never the object being read.

    A reader that converted in place left a table in mixed representations,
    and the next C kernel over it folded the wrong data and returned silent
    garbage with no error anywhere.
    """
    for target in (repr.ntt, repr.coeff):
        a = ring.random_element()
        a.to_repr(target)
        expected = a.get_polynomial()

        a.get_polynomial()
        list(a)
        a.get_coeff_matrix()
        a.get_coeff_matrix(repr=repr.ntt)
        a.get_hash()
        # the comparisons matter for their side effect, not their value
        _ = a == 0
        _ = a == [0, 0]
        _ = a == ring.random_element()

        assert a.repr == target
        # and the value is untouched, not just the flag
        assert a.get_polynomial() == expected


def test_to_repr_rejects_a_non_representation(ring):
    a = ring.random_element()
    with pytest.raises(ValueError, match="not a data representation"):
        a.to_repr(repr.empty)


# --------------------------------------------------------------------------
# Integer operands
# --------------------------------------------------------------------------


def test_scaling_by_zero_gives_a_polynomial(ring):
    a = ring.random_element()
    scaled = a * 0
    assert isinstance(scaled, Polynomial)
    assert scaled.ring is ring and scaled == 0
    in_place = ring.random_element()
    in_place *= 0
    assert isinstance(in_place, Polynomial) and in_place == 0


class _Reflecting:
    """An operand no arith type knows, which answers every reflected call."""

    __hash__ = None  # type: ignore[assignment]

    def __radd__(self, other):
        return "radd"

    def __rsub__(self, other):
        return "rsub"

    def __rmul__(self, other):
        return "rmul"

    def __eq__(self, other):
        return "eq"

    def __ne__(self, other):
        return "ne"


def test_operators_defer_to_an_operand_they_do_not_know(ring):
    """An element returns NotImplemented to an operand of a type it does
    not know, so that the operand's reflected method runs; when the operand
    has none, the operation is a TypeError and the comparison is False."""
    elements = [
        ring.random_element(),
        Field(2**255 - 19)(3),
        Field((1 << 61) - 1)(3),
    ]
    reflecting = _Reflecting()
    for element in elements:
        assert element + reflecting == "radd"
        assert element - reflecting == "rsub"
        assert element * reflecting == "rmul"
        assert (element == reflecting) == "eq"
        assert (element != reflecting) == "ne"
        for unknown in (object(), "text", None):
            with pytest.raises(TypeError):
                _ = element + unknown
            with pytest.raises(TypeError):
                _ = element - unknown
            with pytest.raises(TypeError):
                _ = element * unknown
            assert (element == unknown) is False
            assert (element != unknown) is True


def test_integer_operands_are_symmetric(ring):
    """+, -, += and -= all take any int, not just 0."""
    coeffs = [rng.randrange(1 << 20) for _ in range(N)]
    for target in (repr.ntt, repr.coeff):

        def fresh(target=target):
            p = Polynomial(ring).from_array(coeffs)
            p.to_repr(target)
            return p

        assert fresh().__add__(7).get_polynomial()[0] == coeffs[0] + 7
        assert fresh().__sub__(7).get_polynomial()[0] == coeffs[0] - 7
        assert (7 + fresh()).get_polynomial()[0] == coeffs[0] + 7
        assert (7 - fresh()).get_polynomial(signed=True)[0] == 7 - coeffs[0]
        assert fresh().__add__(-7).get_polynomial()[0] == coeffs[0] - 7

        acc = fresh()
        acc += 7
        assert acc.get_polynomial()[0] == coeffs[0] + 7
        acc -= 7
        assert acc.get_polynomial()[:2] == coeffs[:2]

        # the int operand leaves the representation alone
        assert (fresh() + 7).repr == target
        # and the other coefficients with it
        assert fresh().__sub__(7).get_polynomial()[1:] == coeffs[1:]

    with pytest.raises(ValueError, match="int64"):
        _ = Polynomial(ring).from_array(coeffs) + 2**63


# --------------------------------------------------------------------------
# The shared RNS base
# --------------------------------------------------------------------------


def test_rns_rows_is_stable_when_the_incntt_grows():
    """A ring's row count must not follow the shared RNS base's prime count.

    The RNS base of an (N, split_degree) pair is process-global and grows in
    place when a ring introduces a new prime, so `_base_l()` increases under
    rings built earlier. Anything an allocation was sized with has to come
    from the ring's own mask instead: re-reading the live count and freeing
    with it walks off the end of the array.
    """
    # Own the (N, split_degree) key so the growth below is ours to observe.
    first = Ring(64, prime_size=[30], split_degree=1)
    rows = first.rns_rows
    assert rows == first._base_l() == 1

    second = Ring(64, prime_size=[30, 31], split_degree=1)
    assert first._base_l() == 2  # the shared count grew under `first`
    assert first.rns_rows == rows  # the ring's own row count did not
    assert second.rns_rows == 2

    # and `first` still allocates and computes correctly afterwards
    a = first.random_element()
    assert (a - a) == 0
    assert len(first.scalar_array(3)) == rows


def test_ring_follows_a_replaced_registry(monkeypatch):
    """A `Ring` must resolve the RNS base registry at use, not at import.

    The registry is replaceable -- `reset_state` empties it between tests, and
    anything that swaps the instance leaves a name bound at import time
    pointing at the retired one, still handing out bases nobody else uses.
    """
    from vfhe.arith.impl.rns import rns_base

    retired = rns_base.registry()
    monkeypatch.setattr(rns_base, "rns_base_registry", rns_base.RNS_Base_Registry())
    fresh = rns_base.registry()
    assert fresh is not retired

    key = (32, 1)
    assert key not in retired.bases  # nothing has claimed it yet
    ring = Ring(32, prime_size=[30], split_degree=1)

    # the ring registered with the current registry, not the retired one
    assert key in fresh.bases
    assert key not in retired.bases
    assert ring.base == fresh.bases[key]
    # and it is a working ring, not just a bookkeeping entry
    a = ring.random_element()
    assert (a - a) == 0


def test_a_fully_split_ring_prefers_a_full_size_even_multiplier():
    from vfhe.arith.impl.rns.polynomial import RNSRing

    # Of 17 bits, 65537 = 2 * 2^15 + 1 is the only prime 1 mod 2^15. Fully
    # split, it serves; split in degree-2 factors, a must be odd, so there is no
    # prime.
    assert RNSRing.gen_prime(1 << 15, 17, split_degree=1) == 65537
    with pytest.raises(ValueError, match="no prime"):
        RNSRing.gen_prime(1 << 15, 17, split_degree=2)
    # Below 2^17 the only odd-multiplier prime 1 mod 2^13 is 40961, of 16 bits;
    # fully split, the full-size 114689 = 14 * 2^13 + 1 comes first.
    assert RNSRing.gen_prime(1 << 13, 17, split_degree=1) == 114689
    assert RNSRing.gen_prime(1 << 13, 17, split_degree=2) == 40961
    # A ring that has a full-size odd-multiplier prime keeps it.
    first = RNSRing.gen_prime(1 << 14, 30, split_degree=1)
    assert first == RNSRing.gen_prime(1 << 14, 30, split_degree=2)
    assert first % (1 << 15) == 1 << 14 | 1 and first < 1 << 30

    ring = Ring(1 << 14, prime_size=[17], split_degree=1)
    assert ring.primes == [65537]
    # The transform is sound: a product by 1 + 5 X^3 is a shift and a scale.
    N, q = ring.N, 65537
    a = [random.randrange(q) for _ in range(N)]  # noqa: S311 - test data
    b = [1, 0, 0, 5] + [0] * (N - 4)
    product = (
        Polynomial(ring).from_array(a) * Polynomial(ring).from_array(b)
    ).get_polynomial()
    shifted = [-a[N - 3 + i] for i in range(3)] + a[: N - 3]
    assert product == [(x + 5 * y) % q for x, y in zip(a, shifted, strict=True)]


def test_a_partially_split_ring_refuses_an_even_multiplier_prime():
    # 40961 = 20 * 2^11 + 1: fine fully split at N = 2^11, but split in degree
    # 2 the factors X^2 - zeta are not irreducible, since a = 20 is even.
    from vfhe.arith.impl.rns.polynomial import RNSRing

    N = 1 << 11
    assert Ring(N, primes=[40961], split_degree=1).primes == [40961]
    with pytest.raises(ValueError, match="a odd"):
        Ring(N, primes=[40961], split_degree=2)
    odd = RNSRing.gen_prime(N, 30, split_degree=2)
    assert Ring(N, primes=[odd], split_degree=2).primes == [odd]
    with pytest.raises(ValueError, match="a odd"):
        Ring(N, primes=[odd, 40961], split_degree=2)


@pytest.mark.parametrize("split_degree", [1, 2, 4])
def test_primes_near_a_size_alternate_around_it(split_degree):
    """`gen_primes_near` takes the nearest primes of the ring's form on either
    side of ``2^bits`` in turn, skipping none and none excluded, with an odd
    multiplier when the ring is split; a ring takes them as they are."""
    from vfhe.arith.impl.rns.polynomial import RNSRing
    from vfhe.arith.number_theory import is_prime

    n, bits = 1 << 10, 40
    order = 2 * n // split_degree
    excluded = RNSRing.gen_primes_near(order, bits, 1, split_degree=split_degree)
    primes = RNSRing.gen_primes_near(
        order, bits, 6, excluded, split_degree=split_degree
    )
    above, below = primes[0::2], primes[1::2]
    assert excluded[0] not in primes and excluded[0] > 1 << bits
    assert all(p > 1 << bits for p in above) and above == sorted(above)
    assert all(p < 1 << bits for p in below) and below == sorted(below, reverse=True)

    def allowed(p):
        a, rest = divmod(p - 1, order)
        return rest == 0 and (split_degree == 1 or a % 2 == 1)

    assert all(allowed(p) for p in primes)
    # Nothing of the ring's form between the extremes was skipped.
    skipped = [
        p
        for p in range(min(below) + order, max(above), order)
        if allowed(p) and is_prime(p) and p not in primes + excluded
    ]
    assert skipped == []
    ring = Ring(n, primes=primes, split_degree=split_degree)
    assert ring.primes == primes


@pytest.mark.parametrize(
    ("n", "split_degree", "size", "prime"),
    [(256, 1, 13, 7681), (1 << 15, 1, 17, 65537), (1 << 11, 1, 14, 12289)],
)
def test_the_only_prime_of_a_size_is_found(n, split_degree, size, prime):
    """Also when its multiplier is the largest one of the size."""
    ring = Ring(n, prime_size=[size], split_degree=split_degree)
    assert ring.primes == [prime]
    p = ring.random_element()
    assert (p * p).get_polynomial()[0] < prime
    with pytest.raises(ValueError, match="is left"):
        Ring(n, prime_size=[size] * 2, split_degree=split_degree)


def test_default_primes_do_not_change():
    """The primes a ring draws by default are pinned, so that they change only
    on purpose."""
    assert Ring(256, prime_size=[45, 45, 45, 50], split_degree=1).primes == [
        35184372088321,
        35184372080129,
        35184372067841,
        1125899906822657,
    ]
    assert Ring(256, prime_size=[60, 40, 40, 40, 60], split_degree=2).primes == [
        1152921504606823681,
        1099511619841,
        1099511607041,
        1099511600897,
        1152921504606811393,
    ]
    ring = Ring(1 << 13, 300)
    assert (ring.split_degree, ring.primes) == (
        4,
        [
            562949953392641,
            562949953318913,
            562949953253377,
            562949953105921,
            562949953097729,
            562949953032193,
            562949952925697,
        ],
    )


def _cross_base_rings(n, plaintext_bits, other_bits, aux_bits):
    """A source and a destination ring sharing only their first prime.

    Neither contains the other, so converting between them is what
    `base_extend` cannot express -- the shape a scaled ciphertext product
    lands in, divided by the very primes the destination keeps.
    """
    from vfhe.arith.impl.rns.polynomial import RNSRing

    dst = Ring(n, prime_size=[plaintext_bits, *other_bits], split_degree=1)
    aux = []
    for bits in aux_bits:
        aux.append(
            RNSRing.gen_prime(
                2 * n, bits, exclude_list=dst.primes + aux, split_degree=1
            )
        )
    src = Ring(n, primes=aux, prime_size=aux_bits, split_degree=1).union(
        dst.quotient_ring(ell=1)
    )
    return src, dst


def test_convert_base_exact_removes_the_overflow():
    """`exact=True` writes the value; the default writes it plus a multiple of M.

    Both are congruent to the value modulo ``M``. Where the destination is a
    superset that is enough, since reducing back recovers it; here the two
    rings share one prime, so the term lands in the answer at full size.
    """
    src, dst = _cross_base_rings(N, 17, [30, 30], [30, 30, 30])
    M, q, half = src.q_l, dst.q_l, src.q_l // 2
    assert not dst.is_quotient_ring(src)  # a genuine cross-base move

    # An eighth of the modulus either side of zero, then shifted to the middle
    # of [0, M): the preparation the exact conversion asks of a caller.
    values = [rng.randrange(-(M // 8), M // 8) for _ in range(N)]
    source = Polynomial(src).from_bigint_array([(v + half) % M for v in values])
    source.to_coeff()
    expected = [(v + half) % q for v in values]

    assert source.copy().convert_base(dst, exact=True).get_polynomial() == expected

    fast = source.copy().convert_base(dst).get_polynomial()
    assert fast != expected
    # and what it is off by is one of the first `ell` multiples of M
    reachable = {u * M % q for u in range(src.ell)}
    assert {(f - e) % q for f, e in zip(fast, expected, strict=True)} <= reachable


@pytest.mark.parametrize("n_source", [6, 10, 18])
def test_convert_base_exact_over_every_lookup_width(n_source):
    """Exact for a source base of any width.

    The overflow table is one entry per input prime plus one, and the kernel
    picks it out of registers while it fits in one vector, then two, and falls
    back to a gather beyond that. These three widths cross both boundaries.
    """
    src, dst = _cross_base_rings(N, 17, [30, 30], [30] * n_source)
    M, q, half = src.q_l, dst.q_l, src.q_l // 2
    values = [rng.randrange(-(M // 8), M // 8) for _ in range(N)]
    source = Polynomial(src).from_bigint_array([(v + half) % M for v in values])
    source.to_coeff()
    assert source.convert_base(dst, exact=True).get_polynomial() == [
        (v + half) % q for v in values
    ]


def test_convert_base_default_matches_base_extend():
    """The default path is untouched: same result as `base_extend`."""
    ring = Ring(N, prime_size=[30, 30], split_degree=1)
    wider = Ring(N, prime_size=[30, 30, 30], split_degree=1)
    a = ring.random_element()
    a.to_coeff()
    assert (
        a.copy().convert_base(wider).get_polynomial()
        == a.copy().base_extend(wider).get_polynomial()
    )


def test_convert_base_exact_where_base_extend_also_applies():
    """Extending into a superset, only `exact=True` gives the integer itself.

    `base_extend` lands a multiple of the source modulus away, which is why
    reducing back into the source ring recovers the value either way.
    """
    ring = Ring(N, prime_size=[30, 30], split_degree=1)
    wider = Ring(N, prime_size=[30, 30, 30], split_degree=1)
    a = ring.random_element()
    a.to_coeff()
    value = a.get_polynomial()

    assert a.copy().convert_base(wider, exact=True).get_polynomial() == value

    extended = a.copy().base_extend(wider)
    lifted = extended.get_polynomial()
    # congruent modulo the source modulus, but not the value itself
    assert all((v - x) % ring.q_l == 0 for v, x in zip(lifted, value, strict=True))
    assert lifted != value
    assert extended.copy().mod_reduce(ring).get_polynomial() == value


def _lift_residue(poly, idx, centered):
    lib = poly.ring.lib
    lift = (
        lib.polynomial_RNSc_mod_reduce_lifted_centered
        if centered
        else lib.polynomial_RNSc_mod_reduce_lifted
    )
    out = Polynomial(poly.ring, repr.coeff)
    lift(out.obj, poly.obj, idx)
    return out


def test_centered_lift_is_the_rns_gadget_digit():
    """Residue ``j`` as one integer in ``(-p_j/2, p_j/2]``, in every prime.

    That integer is the residue mod ``p_j``, so the digits recombine through
    the CRT idempotents to the value mod ``Q``. Two narrow primes and two wide
    ones put every pair of row widths on the lift's path, and the first
    coefficients of each row sit where the centered representative turns
    negative.
    """
    ring = Ring(N, prime_size=[42, 25, 52, 28], split_degree=1)
    x = ring.random_element(ntt=False)
    rows = x.get_coeff_matrix()
    for row, p in zip(rows, ring.primes, strict=True):
        row[:4] = [0, (p - 1) // 2, (p + 1) // 2, p - 1]
    x.from_coeff_matrix(rows)

    Q = ring.q_l
    recombined = [0] * N
    for idx, p, row in zip(ring.prime_indices, ring.primes, rows, strict=True):
        digit = _lift_residue(x, idx, centered=True).get_polynomial(signed=True)
        assert digit == [r - p if r > p // 2 else r for r in row]
        assert digit[:4] == [0, (p - 1) // 2, -(p - 1) // 2, -1]
        idempotent = Q // p * pow(Q // p, -1, p)
        recombined = [
            s + d * idempotent for s, d in zip(recombined, digit, strict=True)
        ]

        assert _lift_residue(x, idx, centered=False).get_polynomial() == row
    assert [s % Q for s in recombined] == x.get_polynomial()


# --- rows in natural order: get/from_coeff_matrix and to/from_uint64 ---------

#: (N, prime sizes, split degree): a plain ring, split degrees below and above
#: sqrt(N) (the two ways the transpose is sliced) and equal to N, each with a
#: narrow prime (stored 32-bit), a prime stored 64-bit but below 2^32, and wide
#: ones.
ROW_SHAPES = [
    (16, [28, 50], 1),
    (64, [28, 31, 61], 4),
    (64, [14, 28, 50], 4),
    (256, [29, 32, 40], 16),
    (16, [50, 28], 16),
    (1024, [30, 60], 2),
]


def _native_rows(poly, representation):
    """The rows read one residue at a time from the native layout, where
    coefficient ``j`` sits at ``(j % d) * (N / d) + j // d``."""
    from vfhe.arith.impl.rns.polynomial import _row

    view = poly._viewed_as(representation)
    p = ffi.cast("RNS_Polynomial", view.obj)
    n, d = poly.ring.N, poly.ring.split_degree
    rows = [_row(p, idx) for idx in poly.ring.prime_indices]
    return [[int(row[(j % d) * (n // d) + j // d]) for j in range(n)] for row in rows]


@pytest.mark.parametrize(("n", "sizes", "d"), ROW_SHAPES)
@pytest.mark.parametrize("representation", [repr.coeff, repr.ntt])
def test_rows_read_in_natural_order(n, sizes, d, representation):
    ring = Ring(n, prime_size=sizes, split_degree=d)
    a = ring.random_element(ntt=representation == repr.ntt)
    expected = _native_rows(a, representation)
    held = a.repr
    assert a.get_coeff_matrix(repr=representation) == expected
    words = a.to_uint64(repr=representation)
    assert words.typecode == "Q"
    assert words.tolist() == [v for row in expected for v in row]
    other = repr.coeff if representation == repr.ntt else repr.ntt
    assert a.to_uint64(repr=other).tolist() == [
        v for row in _native_rows(a, other) for v in row
    ]
    assert a.repr == held  # reading never converts the object read


@pytest.mark.parametrize(("n", "sizes", "d"), ROW_SHAPES)
@pytest.mark.parametrize("representation", [repr.coeff, repr.ntt])
def test_rows_written_in_natural_order(n, sizes, d, representation):
    ring = Ring(n, prime_size=sizes, split_degree=d)
    a = ring.random_element(ntt=True)
    matrix = a.get_coeff_matrix(repr=representation)
    words = a.to_uint64(repr=representation)
    for back in (
        Polynomial(ring).from_coeff_matrix(matrix, repr=representation),
        Polynomial(ring).from_uint64(words, repr=representation),
    ):
        assert back.repr == representation
        assert back == a
        assert _native_rows(back, representation) == matrix


@pytest.mark.parametrize(("n", "sizes", "d"), ROW_SHAPES)
def test_ntt_rows_are_the_residues_modulo_the_slot_factors(n, sizes, d):
    """Slot ``s`` of an NTT row is the residue modulo ``X^d - w_s``, with
    ``w_s = w_0^(2 brv(s) + 1)`` the root `get_rou_matrix` lists."""
    ring = Ring(n, prime_size=sizes, split_degree=d)
    a = ring.random_element(ntt=False)
    k, bits = n // d, (n // d).bit_length() - 1
    coeffs = a.get_coeff_matrix(repr=repr.coeff)
    slots = a.get_coeff_matrix(repr=repr.ntt)
    for i, p in enumerate(ring.primes):
        roots = ring.get_rou_matrix()[i]
        for s in range(k):
            brv = int(format(s, f"0{bits}b")[::-1], 2) if bits else 0
            w = roots[s]
            assert w == pow(roots[0], 2 * brv + 1, p)
            residue = [
                sum(coeffs[i][u + d * t] * pow(w, t, p) for t in range(k)) % p
                for u in range(d)
            ]
            assert slots[i][s * d : (s + 1) * d] == residue


def test_from_uint64_takes_a_numpy_matrix():
    np = pytest.importorskip("numpy")
    ring = Ring(64, prime_size=[28, 50], split_degree=4)
    a = ring.random_element(ntt=False)
    matrix = np.frombuffer(a.to_uint64(), dtype=np.uint64).reshape(ring.ell, ring.N)
    assert matrix.tolist() == a.get_coeff_matrix()
    assert Polynomial(ring).from_uint64(matrix.copy()) == a
    with pytest.raises(TypeError, match="C-contiguous"):
        Polynomial(ring).from_uint64(np.asfortranarray(matrix))


def test_from_uint64_refuses_a_value_above_its_prime():
    from array import array

    ring = Ring(32, prime_size=[28, 50], split_degree=2)
    a = ring.random_element(ntt=False)
    words = a.to_uint64()
    words[ring.N + 5] = ring.primes[1]
    b = ring.random_element(ntt=False)
    before = b.get_coeff_matrix()
    with pytest.raises(ValueError, match="row 1"):
        b.from_uint64(words)
    assert b.get_coeff_matrix() == before
    with pytest.raises(ValueError, match="values for"):
        b.from_uint64(words[:-1])
    with pytest.raises(TypeError, match="64-bit"):
        b.from_uint64(array("I", [0] * (2 * ring.N)))


def _reversed_ring(n, sizes, d):
    """A ring whose primes are those of another, in the opposite order: of
    the two, at least one lists its primes out of the shared base's order."""
    ring = Ring(n, prime_size=sizes, split_degree=d)
    return Ring(n, primes=list(reversed(ring.primes)), split_degree=d)


@pytest.mark.parametrize(
    ("n", "sizes", "d"), [(64, [28, 31, 50], 1), (64, [28, 31, 50], 4)]
)
@pytest.mark.parametrize("representation", [repr.coeff, repr.ntt])
def test_uint64_rows_follow_the_ring_prime_order(n, sizes, d, representation):
    for ring in (
        Ring(n, prime_size=sizes, split_degree=d),
        _reversed_ring(n, sizes, d),
    ):
        a = ring.random_element(ntt=True)
        words = a.to_uint64(repr=representation)
        rows = [list(words[i * n : (i + 1) * n]) for i in range(ring.ell)]
        assert rows == a.get_coeff_matrix(repr=representation)
        assert Polynomial(ring).from_uint64(words, repr=representation) == a


@pytest.mark.parametrize("d", [1, 4])
def test_the_digest_takes_the_rows_in_ascending_prime_value(d):
    """The digest of an element is one hash over its NTT rows in ascending
    prime value, whatever the base indices of the primes: for a ring that
    registers its larger prime first, it equals the hash of the row of the
    smaller prime followed by the row of the larger, each held by a ring of
    that prime alone."""
    ring = Ring(64, prime_size=[47, 23], split_degree=d)
    by_value = sorted(zip(ring.primes, ring.prime_indices, strict=True))
    assert [index for _, index in by_value] != sorted(ring.prime_indices)
    a = ring.random_element(ntt=True)
    rows = dict(zip(ring.primes, a.get_coeff_matrix(repr=repr.ntt), strict=True))
    parts = []
    for prime, _ in by_value:
        single = Ring(64, primes=[prime], split_degree=d)
        parts.append(Polynomial(single).from_coeff_matrix([rows[prime]], repr=repr.ntt))
    assert a.digest() == RNSPolynomial.digest_sequence(parts)
    assert RNSPolynomial.digest_sequence([a, a]) == RNSPolynomial.digest_sequence(
        parts + parts
    )


def test_from_uint64_names_the_prime_of_the_ring_position():
    ring = _reversed_ring(32, [28, 50], 2)
    words = ring.random_element(ntt=False).to_uint64()
    words[ring.N + 5] = ring.primes[1]
    with pytest.raises(ValueError, match=f"row 1 .* {ring.primes[1]}"):
        Polynomial(ring).from_uint64(words)


@pytest.mark.parametrize("sizes", [[50], [30]])
@pytest.mark.parametrize("split_degree", [1, 4])
def test_from_coeff_matrix_needs_whole_rows(sizes, split_degree):
    ring = Ring(16, prime_size=sizes, split_degree=split_degree)
    with pytest.raises(IndexError):
        Polynomial(ring).from_coeff_matrix([[1, 2, 3]])


@pytest.mark.parametrize("ntt", [True, False])
@pytest.mark.parametrize("split_degree", [1, 4])
def test_random_element_from_draws_every_coefficient_from_the_distribution(
    ntt, split_degree
):
    """For each kind of distribution: the element comes back in the domain
    asked for, its coefficients are within the distribution's bound, and
    over 16 elements they pass a chi-square test against the distribution's
    probabilities."""
    from collections import Counter

    from vfhe.arith import repr as representation
    from vfhe.stats import (
        CenteredBinomial,
        DiscreteGaussian,
        RoundedGaussian,
        UniformTernary,
        chi_square_test,
    )

    r = Ring(2**8, prime_size=[40, 40], split_degree=split_degree)
    for law in (
        UniformTernary(),
        CenteredBinomial(2),
        DiscreteGaussian(3.2),
        RoundedGaussian(3.2),
    ):
        values = []
        for _ in range(16):
            element = r.random_element_from(law, ntt=ntt)
            assert element.repr == (representation.ntt if ntt else representation.coeff)
            values += element.get_polynomial(signed=True)
        if law.bound is not None:
            assert max(abs(v) for v in values) <= law.bound
        assert chi_square_test(Counter(values), law.probabilities()).p_value > 1e-9
    again = Polynomial(r)
    assert again.sample(UniformTernary()) is again


@pytest.mark.parametrize("split_degree", [1, 4])
def test_random_element_from_a_seed_or_a_wide_distribution(split_degree):
    """With a seed the coefficients are the distribution's seeded samples,
    in order. A distribution whose samples pass 64 bits gives the element
    too, through its own draw."""
    import math

    from vfhe.stats import CenteredBinomial, DiscreteGaussian, RoundedGaussian

    r = Ring(2**8, prime_size=[45, 45, 45], split_degree=split_degree)
    seed = b"a seed for a ring element"
    for law in (
        CenteredBinomial(21),
        DiscreteGaussian(3.2),
        DiscreteGaussian(2.0**40),
        DiscreteGaussian(1.37 * 2.0**80),
    ):
        for ntt in (True, False):
            element = r.random_element_from(law, ntt=ntt, seed=seed)
            element.to_coeff()
            assert element.get_polynomial(signed=True) == law.sample(r.N, seed)
        assert r.random_element_from(law, seed=seed) == r.random_element_from(
            law, seed=seed
        )
        assert r.random_element_from(law, seed=seed) != r.random_element_from(
            law, seed=b"other"
        )
        fresh = r.random_element_from(law, ntt=False).get_polynomial(signed=True)
        assert max(abs(v) for v in fresh) <= law.bound
        width = math.sqrt(sum(v * v for v in fresh) / len(fresh))
        assert 0.75 * law.standard_deviation < width < 1.25 * law.standard_deviation
    with pytest.raises(ValueError, match="seeded"):
        r.random_element_from(RoundedGaussian(3.2), seed=seed)


@pytest.mark.parametrize("n", [8, 256])
@pytest.mark.parametrize("sizes", [[50, 50, 50], [30, 50], [13, 30]])
def test_from_array_takes_integers_of_any_size(n, sizes):
    """Around the limits of a signed 64-bit word and far beyond them, in the
    first or the last coefficient, in an array shorter than the degree or not."""
    ring = Ring(n, prime_size=sizes, split_degree=1)
    edge = 1 << 63
    values = [edge - 1, -edge, edge, -edge - 1, (1 << 64) - 1, 1 << 64, 3 << 90]
    values += [-v for v in values]
    for v in values:
        for array in ([v], [1, 2, v], [-1] * (n - 1) + [v]):
            p = Polynomial(ring).from_array(array)
            assert p == Polynomial(ring).from_bigint_array(array)
            padded = array + [0] * (n - len(array))
            assert p.get_polynomial() == [x % ring.q_l for x in padded]
