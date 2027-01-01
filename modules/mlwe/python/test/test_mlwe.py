# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Characterization tests for vfhe.mlwe over the cffi boundary.

Encrypt/decrypt roundtrips, homomorphic add/sub/mul-by-poly, BV and GHS
key-switching, automorphism, ciphertext multiplication (relinearization), the
MGSW external product, and the LWE surface. Noise is stripped with
round_division back to the plaintext ring, so equality is exact.
"""

import functools
import math
import operator
import random
from collections import Counter
from typing import cast

import pytest
from vfhe.arith import (
    Polynomial,
    Ring,
    RNSRing,
    SubringMatrix,
    repr,
    set_generic_only,
)
from vfhe.arith.number_theory import crt
from vfhe.crypto import entropy
from vfhe.mlwe import (
    CMUX,
    LWE,
    MGSW,
    MLWE,
    CMUX_batch,
    GadgetParams,
    IntegerMatrix,
    LWE_Key,
    MGSW_Scheme,
    MLWE_Key,
    MLWE_PublicKey,
    MLWE_Scheme,
    MLWE_Set,
    PlaintextMatrix,
)
from vfhe.mlwe.codec import seed_still_holds
from vfhe.stats import (
    CenteredBinomial,
    DiscreteGaussian,
    RoundedGaussian,
    chi_square_test,
    mean_square,
)
from vfhe.util import parallel
from vfhe.util.bindings import ffi, lib

N = 256


def _ternary(n):
    """`n` coefficients drawn uniformly from {-1, 0, 1}."""
    return [entropy.below(3) - 1 for _ in range(n)]


@pytest.fixture
def bv():
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=1)
    return Rq, Rp, scheme


@pytest.fixture
def ghs():
    Rq = Ring(N, prime_size=[45, 45, 45, 50], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=1)
    return Rq, Rp, scheme


def enc(scheme, Rp, m, key):
    delta = scheme.rings[0].modulus_ratio(Rp, return_pointer=True)
    return scheme.sample(m.scaled_lift(scheme.rings[0], delta=delta), key)


def _mul_error(Rq, Rp, scheme, m_out, m1, m2):
    """Max coefficient error of a decrypted product against m1*m2.

    The product of two delta-scaled plaintexts carries an extra factor of the
    (non-special) primes above the plaintext ring, so scale the expectation by
    that P before comparing.
    """
    ell_non_special = Rq.ell - scheme.special_primes
    P = math.prod(Rq.primes[Rp.ell : ell_non_special])
    P_poly = Polynomial(Rp).from_bigint_array([P] + [0] * (Rp.N - 1))
    diff = (m_out - m1 * m2 * P_poly).get_polynomial(signed=True)
    return max(abs(c) for c in diff)


@pytest.mark.parametrize("special_primes", [0, 1, 2, 3])
def test_level_chain_reaches_one_prime(special_primes):
    ring = Ring(64, prime_size=[30] * 4, split_degree=1)
    scheme = MLWE_Scheme(ring, special_primes=special_primes)
    assert [r.ell for r in scheme.rings] == list(range(4 - special_primes, 0, -1))
    assert scheme.special_primes == special_primes


def test_level_chain_of_one_prime():
    scheme = MLWE_Scheme(Ring(64, prime_size=[30], split_degree=1))
    assert [r.ell for r in scheme.rings] == [1]


@pytest.mark.parametrize("special_primes, max_lvl", [(4, None), (1, 4), (1, 0)])
def test_level_chain_is_checked(special_primes, max_lvl):
    ring = Ring(64, prime_size=[30] * 4, split_degree=1)
    with pytest.raises(ValueError):
        MLWE_Scheme(ring, special_primes=special_primes, max_lvl=max_lvl)


def test_encrypt_decrypt_add_sub_mul(bv):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    m1 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    c1 = enc(scheme, Rp, m1, key)

    assert scheme.linear_decrypt(c0, key).round_division(Rp) == m0
    assert scheme.linear_decrypt(c1, key).round_division(Rp) == m1
    assert scheme.linear_decrypt(c0 + c1, key).round_division(Rp) == m0 + m1
    assert scheme.linear_decrypt(c0 - c1, key).round_division(Rp) == m0 - m1

    z = Rp.random_element()
    assert scheme.linear_decrypt(c0 * z, key).round_division(Rp) == m0 * z


@pytest.mark.parametrize("module_rank", [1, 2])
@pytest.mark.parametrize("ntt", [False, True])
def test_add_sub_polynomial_out_of_place(module_rank, ntt):
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=module_rank)
    key = scheme.key_gen(NOISE)
    m0 = Rp.random_element()
    m1 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    delta = scheme.rings[0].modulus_ratio(Rp, return_pointer=True)
    p1 = m1.scaled_lift(scheme.rings[0], delta=delta)
    if ntt:
        c0.to_NTT()
        p1.to_NTT()
    else:
        c0.to_coeff()
        p1.to_coeff()

    total = c0 + p1
    difference = c0 - p1
    assert scheme.linear_decrypt(total, key).round_division(Rp) == m0 + m1
    assert scheme.linear_decrypt(difference, key).round_division(Rp) == m0 - m1
    assert scheme.linear_decrypt(c0, key).round_division(Rp) == m0


def test_bv_keyswitch(bv):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    ksk = scheme.gen_ksk(key2, key)
    c_out = scheme.keyswitch(c0, ksk)
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


def test_ghs_keyswitch(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    ksk = scheme.gen_ksk(key2, key)
    c_out = scheme.keyswitch(c0, ksk)
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


def test_ghs_automorphism(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    auto5 = scheme.gen_ksk_automorphism(key, key, 5)
    c_out = scheme.automorphism(c0, 5, auto5)
    assert scheme.linear_decrypt(c_out, key).round_division(Rp) == m0.automorphism(5)


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
def test_mlwe_multiplication(scheme_fixture, request):
    Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])

    m1 = Polynomial(Rp).from_array(_ternary(N))
    m2 = Polynomial(Rp).from_array(_ternary(N))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    m_out = scheme.linear_decrypt(c1 * c2, key).round_division(Rp)

    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
def test_mlwe_multiplication_deferred_relinearization(scheme_fixture, request):
    Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])

    m1 = Polynomial(Rp).from_array(_ternary(N))
    m2 = Polynomial(Rp).from_array(_ternary(N))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    # Multiply without a key: the product is a larger, not-yet-relinearized ct.
    c_ext = scheme.multiply(c1, c2, None)
    assert c_ext.is_extended
    assert c_ext.r == scheme.extended_rank

    c_relin = scheme.relinearize(c_ext, rlk)
    assert c_relin.r == scheme.r

    m_out = scheme.linear_decrypt(c_relin, key).round_division(Rp)

    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


def test_mgsw_external_product_identity(bv):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    mgsw_scheme = MGSW_Scheme(scheme)

    m1 = Rp.random_element()
    ct1 = enc(scheme, Rp, m1, key)

    ct_id = mgsw_scheme.encrypt(Polynomial(Rp).from_array([1] + [0] * (N - 1)), key)
    res = ct_id.external_product(ct1)
    assert scheme.linear_decrypt(res, key).round_division(Rp) == m1


@pytest.mark.parametrize("bit", [0, 1])
def test_mgsw_cmux(bv, bit):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    selector = MGSW_Scheme(scheme).encrypt(
        Polynomial(Rp).from_array([bit] + [0] * (N - 1)), key
    )
    m = [Rp.random_element() for _ in range(2)]
    out = CMUX(enc(scheme, Rp, m[0], key), enc(scheme, Rp, m[1], key), selector)
    assert scheme.linear_decrypt(out, key).round_division(Rp) == m[bit]


@pytest.mark.parametrize("bit", [0, 1])
@pytest.mark.parametrize("setup", ["bv", "ghs"])
def test_cmux_batch_is_the_cmux_of_each_pair(request, setup, bit):
    _Rq, Rp, scheme = request.getfixturevalue(setup)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    (selector,) = MGSW_Scheme(scheme).encrypt_constants([bit], key)
    m = [[Rp.random_element() for _ in range(5)] for _ in range(2)]
    c0 = [enc(scheme, Rp, x, key) for x in m[0]]
    c1 = [enc(scheme, Rp, x, key) for x in m[1]]
    expected = [CMUX(a, b, selector) for a, b in zip(c0, c1, strict=True)]
    for n_threads in (1, 3, 0):
        out = CMUX_batch(c0, c1, selector, n_threads)
        assert all(_same_sample(x, y) for x, y in zip(out, expected, strict=True))
    for x, want in zip(out, m[bit], strict=True):
        assert scheme.linear_decrypt(x, key).round_division(Rp) == want
    assert CMUX_batch([], [], selector) == []


def test_cmux_batch_refuses_mismatched_inputs(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    (one,) = MGSW_Scheme(scheme).encrypt_constants([1], key)
    c = enc(scheme, Rp, Rp.random_element(), key)
    low = c.copy().round_division(lvl=1)
    with pytest.raises(ValueError, match="same length"):
        CMUX_batch([c, c], [c], one)
    with pytest.raises(ValueError, match="one level"):
        CMUX_batch([c], [low], one)
    with pytest.raises(ValueError, match="level 1"):
        CMUX_batch([low], [low], one)


# --- the RNS gadget's digit -------------------------------------------------
#
# `balanced`, on by default, takes residue j centered, in (-p_j/2, p_j/2];
# off, it takes it as stored, in [0, p_j). Both are x mod p_j, so the keys are
# the same either way. Without special primes a key switch adds exactly
# -sum_j d_j * e_j to the linear decryption, and an external product by an
# encryption of 1 adds sum_j d_j * e_j over all r + 1 components, so the added
# noise has variance components * N * sigma^2 * sum_j E[d_j^2]: (p_j^2 - 1) / 12
# for a centered digit, about p_j^2 / 3 for the other, one bit more standard
# deviation.
SIGMA = 3.2
NOISE = DiscreteGaussian(SIGMA)
ONE = [1] + [0] * (N - 1)


def test_balanced_is_the_default(bv):
    Rq, _Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    assert scheme.balanced
    assert cast("MLWE_Set", scheme.gen_ksk(key, key, lvl=0)).balanced
    assert cast("MLWE_Set", scheme.gen_rlk(key, key, lvl=0)).balanced
    assert MGSW_Scheme(scheme).balanced

    plain = MLWE_Scheme(Rq, balanced=False)
    key = plain.key_gen_sparse(N // 8, NOISE)
    assert not cast("MLWE_Set", plain.gen_ksk(key, key, lvl=0)).balanced
    assert not cast("MLWE_Set", plain.gen_rlk(key, key, lvl=0)).balanced
    assert not MGSW_Scheme(plain).balanced
    assert MGSW_Scheme(plain, balanced=True).balanced


def _radix_digits(r, p, log_base, balanced):
    """The base-``2^log_base`` digits of the residue ``r`` mod ``p``, lowest
    first: of ``r`` itself, or balanced ones of its centered value, each
    taken with a carry into the next, the top one taking what is left."""
    count = -(-p.bit_length() // log_base)
    if not balanced or log_base == 1:
        return [(r >> (log_base * k)) % (1 << log_base) for k in range(count)]
    base, x, digits = 1 << log_base, r - p if r > p // 2 else r, []
    for _ in range(count - 1):
        digit = (x + base // 2) % base - base // 2
        digits.append(digit)
        x = (x - digit) // base
    return [*digits, x]


def _group_digit(group, balanced):
    """The fast base conversion out of the product of ``group``'s primes, one
    value per coefficient: ``sum_k [x_k (Q/p_k)^-1]_{p_k} * Q/p_k``, each
    bracket centered if ``balanced``."""
    modulus = math.prod(p for p, _ in group)
    terms = []
    for p, row in group:
        rest = modulus // p
        scaled = [r * pow(rest, -1, p) % p for r in row]
        if balanced:
            scaled = [v - p if v > p // 2 else v for v in scaled]
        terms.append([v * rest for v in scaled])
    return [sum(column) for column in zip(*terms, strict=True)]


def _digits(poly, ring, balanced, log_base=None, per_digit=1):
    """The gadget's digits of ``poly``, in the order it takes them, in ``ring``."""
    poly.to_coeff()
    residues = sorted(
        zip(
            poly.ring.prime_indices,
            poly.ring.primes,
            poly.get_coeff_matrix(),
            strict=True,
        )
    )
    if per_digit > 1:
        return [
            Polynomial(ring).from_bigint_array(
                _group_digit(
                    [(p, row) for _, p, row in residues[start : start + per_digit]],
                    balanced,
                )
            )
            for start in range(0, len(residues), per_digit)
        ]
    if log_base:
        return [
            Polynomial(ring).from_bigint_array(list(column))
            for _, p, row in residues
            for column in zip(
                *(_radix_digits(r, p, log_base, balanced) for r in row), strict=True
            )
        ]
    return [
        Polynomial(ring).from_bigint_array(
            [r - p if balanced and r > p // 2 else r for r in row]
        )
        for _, p, row in residues
    ]


def _gadget_product(keys, polys, balanced, params):
    """``sum_i sum_j d_j(polys[i]) * keys[i][j]``, as its ``a`` and ``b``."""
    products = [
        (d * k.get_a_poly(0), d * k.get_b_poly())
        for row, poly in zip(keys, polys, strict=True)
        for d, k in zip(
            _digits(
                poly, row[0].ring, balanced, params.log_base, params.primes_per_digit
            ),
            row,
            strict=True,
        )
    ]
    return [
        functools.reduce(operator.add, terms) for terms in zip(*products, strict=True)
    ]


def _coeffs(poly):
    poly.to_coeff()
    return poly.get_polynomial()


@pytest.mark.parametrize(
    "params",
    [
        GadgetParams(),
        GadgetParams(1),
        GadgetParams(4),
        GadgetParams(13),
        GadgetParams(primes_per_digit=2),
        GadgetParams(primes_per_digit=3),
    ],
    ids=["rns", "radix1", "radix4", "radix13", "groups2", "groups3"],
)
@pytest.mark.parametrize("balanced", [False, True])
def test_gadget_products_take_the_chosen_digit(balanced, params):
    """A key switch and a CMUX, recomputed from their digits.

    Without special primes nothing is rounded, so both are exactly the gadget
    products of their digits -- with ``balanced=False``, of the ``[0, p_j)``
    residues (or their unsigned radix digits) the gadget took before it had
    the option. Grouped digits are fast base conversions, which are exact
    only up to a multiple of their group's modulus that the gadget element
    removes: the product checks that the conversion is the centered (or
    uncentered) one, not just some lift.
    """
    _Rq, Rp, scheme = _rank_scheme(N, 1, 0, balanced=balanced)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key_out = scheme.key_gen_sparse(N // 8, NOISE)

    ksk = cast("MLWE_Set", scheme.gen_ksk(key_out, key, lvl=0, gadget_params=params))
    c = enc(scheme, Rp, Rp.random_element(), key)
    a, b = _gadget_product([ksk.mlwe[0]], [c.get_a_poly(0)], balanced, params)
    out = scheme.keyswitch(c, ksk)
    assert _coeffs(out.get_a_poly(0)) == _coeffs(-a)
    assert _coeffs(out.get_b_poly()) == _coeffs(c.get_b_poly() - b)

    mgsw_scheme = MGSW_Scheme(scheme, gadget_params=params)
    selector = mgsw_scheme.encrypt(Polynomial(Rp).from_array(ONE), key)
    c0, c1 = (enc(scheme, Rp, Rp.random_element(), key) for _ in range(2))
    diff = c1 - c0
    ell = selector.gadget_size
    a, b = _gadget_product(
        [selector.obj[:ell], selector.obj[ell:]],
        [diff.get_a_poly(0), diff.get_b_poly()],
        balanced,
        params,
    )
    out = CMUX(c0, c1, selector)
    assert _coeffs(out.get_a_poly(0)) == _coeffs(c0.get_a_poly(0) + a)
    assert _coeffs(out.get_b_poly()) == _coeffs(c0.get_b_poly() + b)


@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("special_primes", [0, 1])
def test_gadget_products_decrypt_with_either_digit(balanced, special_primes):
    Rq, Rp, scheme = _rank_scheme(N, 1, special_primes, balanced=balanced)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    m = [Rp.random_element() for _ in range(2)]
    c = [enc(scheme, Rp, m_i, key) for m_i in m]

    out = scheme.keyswitch(c[0], scheme.gen_ksk(key2, key, lvl=0))
    assert scheme.linear_decrypt(out, key2).round_division(Rp) == m[0]

    out = scheme.automorphism(c[0], 5, scheme.gen_ksk_automorphism(key, key, 5, lvl=0))
    assert scheme.linear_decrypt(out, key).round_division(Rp) == m[0].automorphism(5)

    scheme.rlk = scheme.gen_rlk(key, key)
    t = [Polynomial(Rp).from_array(_ternary(N)) for _ in range(2)]
    m_out = scheme.linear_decrypt(
        enc(scheme, Rp, t[0], key) * enc(scheme, Rp, t[1], key), key
    ).round_division(Rp)
    assert _mul_error(Rq, Rp, scheme, m_out, t[0], t[1]) < 1000

    mgsw_scheme = MGSW_Scheme(scheme)
    one = mgsw_scheme.encrypt(Polynomial(Rp).from_array(ONE), key)
    assert (
        scheme.linear_decrypt(one.external_product(c[0]), key).round_division(Rp)
        == m[0]
    )
    for bit in (0, 1):
        selector = mgsw_scheme.encrypt(
            Polynomial(Rp).from_array([bit] + [0] * (N - 1)), key
        )
        out = CMUX(c[0], c[1], selector)
        assert scheme.linear_decrypt(out, key).round_division(Rp) == m[bit]


# The [0, p_j) digit's mean, p_j/2, adds a term the key's errors fix, which
# moves one key's measurement by about 0.4 bits; this many keys average it out.
KEY_SETS = 32


def _added_noise(scheme, Rp, operations):
    """log2 of the std of what each operation adds to the linear decryption.

    ``operations(key)`` gives the key the outputs decrypt under and the
    operations to measure, all on the same ciphertexts.
    """
    diffs = []
    for _ in range(KEY_SETS):
        key = scheme.key_gen_sparse(N // 8, NOISE)
        key_out, ops = operations(key)
        c = enc(scheme, Rp, Rp.random_element(), key)
        before = scheme.linear_decrypt(c, key)
        before.to_coeff()
        diffs = diffs or [[] for _ in ops]
        for diff, op in zip(diffs, ops, strict=True):
            after = scheme.linear_decrypt(op(c), key_out)
            after.to_coeff()
            diff += (after - before).get_polynomial(signed=True)
    return [0.5 * math.log2(sum(d * d for d in diff) / len(diff)) for diff in diffs]


def _assert_balanced_saves_a_bit(measured, primes, components):
    balanced, plain = measured
    variance = components * N * SIGMA**2 * sum((p * p - 1) / 12 for p in primes)
    assert abs(balanced - 0.5 * math.log2(variance)) < 0.25
    assert abs(plain - balanced - 1) < 0.4


def test_keyswitch_noise_of_either_digit(bv):
    _Rq, Rp, scheme = bv

    def operations(key):
        key_out = scheme.key_gen_sparse(N // 8, NOISE)
        ksk = scheme.gen_ksk(key_out, key, lvl=0)
        plain = MLWE_Set(ksk.mlwe, balanced=False)
        return key_out, [
            functools.partial(scheme.keyswitch, ksk=k) for k in (ksk, plain)
        ]

    measured = _added_noise(scheme, Rp, operations)
    _assert_balanced_saves_a_bit(measured, scheme.ring.primes, scheme.r)


def test_keyswitch_noise_of_either_radix_digit(bv):
    """The radix gadget's balanced digits, ``(2^(2w) + 2) / 12`` of second
    moment against about ``2^(2w) / 3`` for the unsigned ones."""
    _Rq, Rp, scheme = bv
    params = GadgetParams(9)

    def operations(key):
        key_out = scheme.key_gen_sparse(N // 8, NOISE)
        ksk = scheme.gen_ksk(key_out, key, lvl=0, gadget_params=params)
        plain = MLWE_Set(ksk.mlwe, gadget_params=params, balanced=False)
        return key_out, [
            functools.partial(scheme.keyswitch, ksk=k) for k in (ksk, plain)
        ]

    balanced, plain = _added_noise(scheme, Rp, operations)
    spans = [
        min(9, p.bit_length() - 9 * k)
        for p in scheme.ring.primes
        for k in range(-(-p.bit_length() // 9))
    ]
    variance = N * SIGMA**2 * sum((2 ** (2 * b) + 2) / 12 for b in spans)
    assert abs(balanced - 0.5 * math.log2(variance)) < 0.25
    assert abs(plain - balanced - 1) < 0.4


def test_external_product_noise_of_either_digit(bv):
    _Rq, Rp, scheme = bv

    def operations(key):
        one = MGSW_Scheme(scheme).encrypt(Polynomial(Rp).from_array(ONE), key)
        plain = MGSW(MGSW_Scheme(scheme, balanced=False), obj=one.obj)
        return key, [one.external_product, plain.external_product]

    measured = _added_noise(scheme, Rp, operations)
    _assert_balanced_saves_a_bit(measured, scheme.ring.primes, scheme.r + 1)


# Module ranks above 1, paired with a ring dimension that keeps the lattice
# dimension N*r (and the runtime) in line with the rank-1 tests above.
RANK_DIMS = [(2, 128), (4, 64)]


def _rank_scheme(N_r, r, special_primes, balanced=True):
    """Rank-``r`` scheme over a ring of dimension ``N_r``, plus its plaintext ring.

    Mirrors the ``bv``/``ghs`` fixtures: one extra top prime is added as the
    special (key-switching) prime when ``special_primes`` is set.
    """
    prime_size = [45, 45, 45] + ([50] if special_primes else [])
    Rq = Ring(N_r, prime_size=prime_size, split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(
        Rq, special_primes=special_primes, module_rank=r, balanced=balanced
    )
    return Rq, Rp, scheme


@pytest.mark.parametrize("r, N_r", [(1, N), *RANK_DIMS])
def test_key_gen_draws_a_uniform_ternary_key(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, 1)
    key = scheme.key_gen(NOISE)
    assert len(key.key) == r and all(len(poly) == N_r for poly in key.key)
    coeffs = [c for poly in key.key for c in poly]
    assert set(coeffs) <= {-1, 0, 1}
    # N * r = 256 coefficients: each value 85 +- 7.5 (one standard deviation).
    assert all(abs(coeffs.count(v) - len(coeffs) / 3) < 40 for v in (-1, 0, 1))
    m = Rp.random_element()
    assert scheme.linear_decrypt(enc(scheme, Rp, m, key), key).round_division(Rp) == m
    assert key.key != scheme.key_gen(NOISE).key
    with pytest.raises(TypeError, match="secret distribution"):
        scheme.key_gen(NOISE, "binary")  # pyright: ignore[reportArgumentType]
    # A distribution is always named: a bare width is refused.
    with pytest.raises(TypeError, match="DiscreteGaussian"):
        scheme.key_gen(3.2)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="DiscreteGaussian"):
        scheme.key_gen_sparse(N_r // 8, 3.2)


@pytest.mark.parametrize("r, N_r", [(1, N), *RANK_DIMS])
def test_key_gen_draws_a_key_from_a_distribution(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, 1)
    law = CenteredBinomial(3)
    key = scheme.key_gen(NOISE, law)
    assert len(key.key) == r and all(len(poly) == N_r for poly in key.key)
    coeffs = [c for poly in key.key for c in poly]
    assert max(abs(c) for c in coeffs) <= law.bound
    assert chi_square_test(Counter(coeffs), law.probabilities()).p_value > 1e-9
    m = Rp.random_element()
    assert scheme.linear_decrypt(enc(scheme, Rp, m, key), key).round_division(Rp) == m
    assert key.key != scheme.key_gen(NOISE, law).key


def _rank_key(scheme, N_r, r):
    # Keep the key density proportional to the lattice dimension N*r.
    return scheme.key_gen_sparse(N_r * r // 8, NOISE)


@pytest.mark.parametrize("r, N_r", [(1, 256), *RANK_DIMS])
def test_tensor_product_slot_layout(r, N_r):
    # The tensor product's documented contract: with the extended key made of
    # the quadratic terms -(s_i*s_j) (i <= j, lexicographic) followed by the
    # linear terms s_i, the linear decryption under it equals the product of the
    # two inputs' linear decryptions exactly (same ring, no rounding anywhere).
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=0)
    key = _rank_key(scheme, N_r, r)
    c1 = enc(scheme, Rp, Rp.random_element(), key)
    c2 = enc(scheme, Rp, Rp.random_element(), key)

    slots = scheme.tensor_product(c1, c2)
    assert len(slots) == scheme.extended_rank + 1

    ext_key = scheme.quadratic_key_polys(key) + key.poly
    assert len(ext_key) == scheme.extended_rank

    ext_decryption = slots[-1]
    for slot, t in zip(slots[:-1], ext_key, strict=False):
        ext_decryption = ext_decryption - slot * t

    expected = scheme.linear_decrypt(c1, key) * scheme.linear_decrypt(c2, key)
    ext_decryption.to_coeff()
    expected.to_coeff()
    assert ext_decryption == expected


def _extended_case(r, N_r):
    """A rank-``r`` scheme with its key and relinearization key, two samples
    and their extended product."""
    Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    rlk = scheme.gen_rlk(key, key)
    m1 = Polynomial(Rp).from_array(_ternary(N_r))
    m2 = Polynomial(Rp).from_array(_ternary(N_r))
    c1, c2 = enc(scheme, Rp, m1, key), enc(scheme, Rp, m2, key)
    return Rq, Rp, scheme, key, rlk, (m1, m2, c1, c2)


@pytest.mark.parametrize("r, N_r", [(1, 256), *RANK_DIMS])
def test_extended_product_decrypts(r, N_r):
    """``linear_decrypt`` of an unrelinearized product is exactly the product of
    its factors' linear decryptions, over its ring or a quotient of it, and
    agrees with the relinearized product up to its noise."""
    Rq, Rp, scheme, key, rlk, (m1, m2, c1, c2) = _extended_case(r, N_r)
    ext = scheme.multiply(c1, c2, None)
    assert ext.r == scheme.extended_rank

    expected = scheme.linear_decrypt(c1, key) * scheme.linear_decrypt(c2, key)
    assert scheme.linear_decrypt(ext, key) == expected
    lower = scheme.rings[1]
    got = scheme.linear_decrypt(ext, key, ring=lower)
    assert got.ring == lower
    assert got == scheme.linear_decrypt(c1, key, ring=lower) * scheme.linear_decrypt(
        c2, key, ring=lower
    )

    m_ext = scheme.linear_decrypt(ext, key).round_division(Rp)
    m_relin = scheme.linear_decrypt(scheme.relinearize(ext, rlk), key).round_division(
        Rp
    )
    assert _mul_error(Rq, Rp, scheme, m_ext, m1, m2) < 1000
    assert _mul_error(Rq, Rp, scheme, m_relin, m1, m2) < 1000
    # The extended key is built once per key.
    assert key.extended_key_obj() == key.extended_key_obj()


@pytest.mark.parametrize("r, N_r", [(1, 256), *RANK_DIMS])
def test_operations_on_extended_products(r, N_r):
    """Plaintext linear combinations of extended products, the in-place sum of
    two, and the in-place sum with a plaintext are linear in the extended
    decryption, exactly, and relinearize to the expected product."""
    Rq, Rp, scheme, key, rlk, (m1, m2, c1, c2) = _extended_case(r, N_r)
    ext_a = scheme.multiply(c1.copy(), c2.copy(), None)
    ext_b = scheme.multiply(c2.copy(), c2.copy(), None)
    dec_a = scheme.linear_decrypt(ext_a, key)
    dec_b = scheme.linear_decrypt(ext_b, key)
    ring = scheme.rings[0]

    small = [Polynomial(ring).from_array(_ternary(N_r)) for _ in range(3)]
    rows = [[small[0], small[1]], [None, small[2]]]
    outs = scheme.linear_combinations([ext_a, ext_b], rows)
    assert all(out.r == scheme.extended_rank and out.is_extended for out in outs)
    assert scheme.linear_decrypt(outs[0], key) == small[0] * dec_a + small[1] * dec_b
    assert scheme.linear_decrypt(outs[1], key) == small[2] * dec_b

    total = ext_a.copy()
    total += ext_b
    assert total.r == scheme.extended_rank
    assert scheme.linear_decrypt(total, key) == dec_a + dec_b
    m_total = scheme.linear_decrypt(scheme.relinearize(total, rlk), key).round_division(
        Rp
    )
    # As in _mul_error: a product of two scaled plaintexts carries the primes
    # above the plaintext ring once more.
    P = math.prod(Rq.primes[Rp.ell : Rq.ell - scheme.special_primes])
    P_poly = Polynomial(Rp).from_bigint_array([P] + [0] * (Rp.N - 1))
    diff = (m_total - (m1 * m2 + m2 * m2) * P_poly).get_polynomial(signed=True)
    assert max(abs(c) for c in diff) < 2000

    pt = Polynomial(ring).from_array(_ternary(N_r))
    shifted = ext_a.copy()
    shifted += pt
    assert scheme.linear_decrypt(shifted, key) == dec_a + pt
    shifted.to_coeff()
    shifted += pt
    assert scheme.linear_decrypt(shifted, key) == dec_a + pt + pt


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_encrypt_decrypt_add_sub_mul_module_rank(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=0)
    key = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    m1 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    c1 = enc(scheme, Rp, m1, key)
    assert c0.r == r

    assert scheme.linear_decrypt(c0, key).round_division(Rp) == m0
    assert scheme.linear_decrypt(c0 + c1, key).round_division(Rp) == m0 + m1
    assert scheme.linear_decrypt(c0 - c1, key).round_division(Rp) == m0 - m1

    z = Rp.random_element()
    assert scheme.linear_decrypt(c0 * z, key).round_division(Rp) == m0 * z


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
@pytest.mark.parametrize("special_primes", [0, 1])
def test_keyswitch_module_rank(r, N_r, special_primes):
    # The hybrid key-switch consumes one gadget key per key component, so the
    # ksk grows with the rank.
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes)
    key = _rank_key(scheme, N_r, r)
    key2 = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    ksk = scheme.gen_ksk(key2, key)
    c_out = scheme.keyswitch(c0, ksk)
    assert c_out.r == r
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_ghs_automorphism_module_rank(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    auto5 = scheme.gen_ksk_automorphism(key, key, 5)
    c_out = scheme.automorphism(c0, 5, auto5)
    assert scheme.linear_decrypt(c_out, key).round_division(Rp) == m0.automorphism(5)


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
@pytest.mark.parametrize("special_primes", [0, 1])
def test_multiplication_module_rank(r, N_r, special_primes):
    # The product is the symmetric tensor of the two ciphertexts, so the rlk
    # carries one key per quadratic pair -(s_i*s_j), i <= j.
    Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes)
    key = _rank_key(scheme, N_r, r)
    scheme.rlk = scheme.gen_rlk(key, key)

    m1 = Polynomial(Rp).from_array(_ternary(N_r))
    m2 = Polynomial(Rp).from_array(_ternary(N_r))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    m_out = scheme.linear_decrypt(c1 * c2, key).round_division(Rp)

    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_multiplication_deferred_relinearization_module_rank(r, N_r):
    # The extended product carries the r*(r+1)/2 quadratic components plus the r
    # linear ones, i.e. rank r*(r+3)/2 (2r only at rank 1).
    Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    rlk = scheme.gen_rlk(key, key)

    m1 = Polynomial(Rp).from_array(_ternary(N_r))
    m2 = Polynomial(Rp).from_array(_ternary(N_r))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    c_ext = scheme.multiply(c1, c2, None)
    assert c_ext.is_extended
    assert c_ext.r == r * (r + 3) // 2 == scheme.extended_rank

    c_relin = scheme.relinearize(c_ext, rlk)
    assert c_relin.r == r

    m_out = scheme.linear_decrypt(c_relin, key).round_division(Rp)
    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


def test_lwe_alloc_and_linear_decrypt():
    ring = Ring(N, prime_size=[20], split_degree=1)
    key = LWE_Key(ring, secret_distribution=NOISE, error_distribution=NOISE)
    sample = LWE(ring=ring, m=[12345], key=key)
    decryption = sample.linear_decrypt(key)
    assert isinstance(decryption, list) and len(decryption) == ring.ell
    # a-vector is length n over each RNS limb; b matches
    assert len(sample.get_a()[0]) == ring.N
    assert len(sample.get_b()) == ring.ell


@pytest.mark.parametrize("n", [776, 778, 783])
def test_lwe_dimension_need_not_fill_a_vector(n):
    """The inner product <a, s> covers every coefficient, at any dimension.

    The element-wise kernels work on whole vector groups and leave the rest
    to a scalar body; a dimension that is not a multiple of the group is
    where a missing tail shows, as a linear decryption off by the last few
    terms.
    """
    ring = Ring(N, prime_size=[30, 45], split_degree=1)
    rng = random.Random(n)  # noqa: S311 - test data, not a key
    s = [rng.randint(0, 1) for _ in range(n)]
    key = LWE_Key(ring, key=s, n=n, error_distribution=NOISE)
    q = ring.q_l
    m = q // 3
    sample = LWE(ring=ring, m=[m % p for p in ring.primes], key=key)
    # The linear decryption is m plus the noise, which the distribution bounds.
    decrypted = sample.linear_decrypt(key, recompose=True)
    assert isinstance(decrypted, int)
    assert abs((decrypted - m + q // 2) % q - q // 2) <= NOISE.bound
    b = crt(sample.get_b(), ring.primes)
    a = sample.get_a()
    linear = b - sum(crt([limb[i] for limb in a], ring.primes) * s[i] for i in range(n))
    assert linear % q == decrypted


def test_lwe_key_encrypts_with_its_noise_parameter_only():
    """A key given as coefficients takes an error distribution, or refuses to encrypt.

    One extracted from an MLWE key takes the MLWE key's.
    """
    ring = Ring(N, prime_size=[30, 45], split_degree=1)
    s = [i % 2 for i in range(N)]
    m = [p // 4 for p in ring.primes]

    bare = LWE_Key(ring, key=s)
    assert bare.error_distribution is None
    assert ffi.cast("LWE_Key", bare.obj).error.kind == lib.INTEGER_DISTRIBUTION_NONE
    with pytest.raises(ValueError, match="error distribution"):
        LWE(ring=ring, m=m, key=bare)

    noisy = LWE_Key(ring, key=s, error_distribution=NOISE)
    assert noisy.error_distribution == NOISE
    native = ffi.cast("LWE_Key", noisy.obj).error
    assert (native.kind, native.sigma) == (
        lib.INTEGER_DISTRIBUTION_DISCRETE_GAUSSIAN,
        3.2,
    )
    assert native.table_length == NOISE.bound
    with pytest.raises(TypeError, match="DiscreteGaussian"):
        LWE_Key(ring, key=s, error_distribution=3.2)  # pyright: ignore[reportArgumentType]
    sample = LWE(ring=ring, m=m, key=noisy)
    # the bare key decrypts what the noisy one encrypted
    decryptions = sample.linear_decrypt(bare)
    assert isinstance(decryptions, list)
    for d, m_j, p in zip(decryptions, m, ring.primes, strict=True):
        err = (d - m_j) % p
        assert min(err, p - err) < 64

    scheme = MLWE_Scheme(ring, special_primes=0, module_rank=2)
    extracted = scheme.key_gen_sparse(
        16, DiscreteGaussian(2.5), ternary=False
    ).extract_lwe_key()
    assert extracted.error_distribution == DiscreteGaussian(2.5)
    assert ffi.cast("LWE_Key", extracted.obj).error.sigma == 2.5


def test_a_generated_lwe_key_needs_no_error_distribution():
    """A key generated without an error distribution has its coefficients
    all the same, decrypts, and refuses to encrypt; with nothing given the
    key is zero."""
    ring = Ring(N, prime_size=[45], split_degree=1)
    drawn = LWE_Key(ring, secret_distribution=CenteredBinomial(2))
    assert drawn.error_distribution is None
    assert any(drawn.get_s()) and all(abs(c) <= 2 for c in drawn.get_s())
    sparse = LWE_Key(ring, sparse_h=16)
    assert sorted(abs(c) for c in sparse.get_s()) == [0] * (N - 16) + [1] * 16
    for key in (drawn, sparse):
        with pytest.raises(ValueError, match="error distribution"):
            LWE(ring=ring, m=[1], key=key)
    assert LWE_Key(ring).get_s() == [0] * N
    noisy = LWE_Key(ring, error_distribution=NOISE)
    assert noisy.get_s() == [0] * N and noisy.error_distribution == NOISE


def test_lwe_mask_is_uniform():
    # 3 * 2^30 + 1 sits at 3/4 of 2^32: mapping 32 random bits onto it gives
    # some values two preimages and others one.
    q = 3 * 2**30 + 1
    ring = Ring(4096, primes=[q], prime_size=[32], split_degree=1)
    key = LWE_Key(ring, secret_distribution=NOISE, error_distribution=NOISE)
    values = [v for _ in range(32) for v in LWE(ring=ring, m=[0], key=key).get_a()[0]]
    assert all(v < q for v in values)
    counts = Counter(v * 4 // q for v in values)
    expected = len(values) / 4
    assert len(counts) == 4
    assert all(abs(c - expected) < 0.02 * expected for c in counts.values())


def test_lwe_limbs_follow_the_ring_over_a_populated_base():
    # A ring built after another one holds primes the base registered first,
    # so its prime indices do not ascend and do not start at 0. Every limb has
    # to be reduced by its own prime, and a key rebuilt from its coefficients
    # has to decrypt what the generated one encrypted.
    Ring(N, prime_size=[45, 45], split_degree=1)
    ring = Ring(N, prime_size=[21, 45, 45], split_degree=1)
    assert ring.prime_indices != sorted(ring.prime_indices)

    key = LWE_Key(ring, secret_distribution=NOISE, error_distribution=NOISE)
    rebuilt = LWE_Key(ring, key=key.get_s())
    m = [p // 4 for p in ring.primes]
    sample = LWE(ring=ring, m=m, key=key)

    for limb, p in zip(sample.get_a(), ring.primes, strict=True):
        assert max(limb) < p
    for b, p in zip(sample.get_b(), ring.primes, strict=True):
        assert b < p
    decryptions = sample.linear_decrypt(rebuilt)
    assert isinstance(decryptions, list)
    for decryption, m_j, p in zip(decryptions, m, ring.primes, strict=True):
        err = (decryption - m_j) % p
        assert min(err, p - err) < 64


# --- radix gadget ----------------------------------------------------------
#
# The key-switch keys the radix gadget needs -- one per prime and per
# base-2^w digit of it -- and what that buys: every product the decomposition
# accumulates stays below 2^w instead of below the prime.
RADIX_LOG_BASE = 10


def _radix_keys(ring, log_base: int) -> int:
    """How many gadget keys per component the radix gadget takes over `ring`."""
    return sum(-(-p.bit_length() // log_base) for p in ring.primes[: ring.ell])


def _keys_per_component(ksk, lvl: int) -> int:
    """The gadget keys a leveled key-switch key holds for one component."""
    component = cast("list[MLWE_Set]", ksk)[lvl].mlwe[0]
    assert component is not None
    return len(component)


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
def test_keyswitch_radix_gadget(scheme_fixture, request):
    # The gadget is chosen when the key is generated and travels with it, so
    # the key switch itself is the same call either way.
    _Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)

    ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(RADIX_LOG_BASE))
    assert _keys_per_component(ksk, c0.lvl) == _radix_keys(
        scheme.special_rings[c0.lvl], RADIX_LOG_BASE
    )

    c_out = scheme.keyswitch(c0, ksk)
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


def test_keyswitch_radix_beats_the_rns_gadget():
    # Two primes, no special ones, and a plaintext ring one prime below the
    # ciphertext's, so the noise budget is a single prime. Decomposing into
    # residues puts a whole prime into the noise, which that budget cannot
    # absorb; the radix gadget keeps every product below 2^w.
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=1)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()

    radix = scheme.keyswitch(
        enc(scheme, Rp, m0, key),
        scheme.gen_ksk(key2, key, gadget_params=GadgetParams(RADIX_LOG_BASE)),
    )
    assert scheme.linear_decrypt(radix, key2).round_division(Rp) == m0

    rns = scheme.keyswitch(enc(scheme, Rp, m0, key), scheme.gen_ksk(key2, key))
    assert scheme.linear_decrypt(rns, key2).round_division(Rp) != m0


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
@pytest.mark.parametrize("special_primes", [0, 1])
def test_keyswitch_radix_module_rank(r, N_r, special_primes):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes)
    key = _rank_key(scheme, N_r, r)
    key2 = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)

    ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(RADIX_LOG_BASE))
    c_out = scheme.keyswitch(c0, ksk)
    assert c_out.r == r
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
def test_mlwe_multiplication_radix_rlk(scheme_fixture, request):
    # Relinearization reads the same gadget, around the key's NULL slots.
    Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(
        key, [-(s_0 * s_0)], gadget_params=GadgetParams(RADIX_LOG_BASE)
    )

    m1 = Polynomial(Rp).from_array(_ternary(N))
    m2 = Polynomial(Rp).from_array(_ternary(N))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    m_out = scheme.linear_decrypt(c1 * c2, key).round_division(Rp)
    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


def test_mgsw_external_product_radix(bv):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    mgsw_scheme = MGSW_Scheme(scheme, gadget_params=GadgetParams(RADIX_LOG_BASE))

    m1 = Rp.random_element()
    ct1 = enc(scheme, Rp, m1, key)

    ct_id = mgsw_scheme.encrypt(Polynomial(Rp).from_array([1] + [0] * (N - 1)), key)
    assert ct_id.gadget_size == _radix_keys(mgsw_scheme.ring, RADIX_LOG_BASE)

    res = ct_id.external_product(ct1)
    assert scheme.linear_decrypt(res, key).round_division(Rp) == m1


@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
def test_mgsw_products_at_a_level(ghs, radix):
    # A key encrypted for a level multiplies that level's samples, and what
    # it produces stays at that level.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    one, zero = MGSW_Scheme(
        scheme, gadget_params=GadgetParams(radix)
    ).encrypt_constants([1, 0], key, lvl=1)
    m = [Rp.random_element() for _ in range(2)]
    c = [enc(scheme, Rp, x, key).round_division(lvl=1) for x in m]

    for out, expected in (
        (one.external_product(c[0]), m[0]),
        (CMUX(c[0], c[1], one), m[1]),
        (CMUX(c[0], c[1], zero), m[0]),
    ):
        assert out.lvl == 1
        assert out.ring == scheme.rings[1]
        assert scheme.linear_decrypt(out, key).round_division(Rp) == expected


def _subring(Rq, *positions):
    """The quotient of ``Rq`` keeping the primes at the given positions."""
    mask = 0
    for i in positions:
        mask |= 1 << Rq.prime_indices[i]
    return Rq.quotient_ring(mask=mask)


def _enc_at(scheme, lvl, Rp, m, key):
    ring = scheme.rings[lvl]
    delta = ring.modulus_ratio(Rp, return_pointer=True)
    return scheme.sample(m.scaled_lift(ring, delta=delta), key, lvl=lvl)


@pytest.mark.parametrize("special", [0, 1, 2])
@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
def test_mgsw_products_wherever_the_special_prime_sits(special, radix):
    # The gadget covers the level's primes, wherever the special prime sits
    # among them in the base.
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    level = [i for i in range(3) if i != special]
    scheme = MLWE_Scheme([_subring(Rq, *level)], special_rings=[Rq], special_primes=1)
    Rp = _subring(Rq, level[0])
    key = scheme.key_gen_sparse(N // 8, NOISE)
    one, zero = MGSW_Scheme(
        scheme, gadget_params=GadgetParams(radix)
    ).encrypt_constants([1, 0], key)
    m = [Rp.random_element() for _ in range(2)]
    c = [_enc_at(scheme, 0, Rp, x, key) for x in m]

    for out, expected in (
        (one.external_product(c[0]), m[0]),
        (CMUX(c[0], c[1], one), m[1]),
        (CMUX(c[0], c[1], zero), m[0]),
    ):
        assert scheme.linear_decrypt(out, key).round_division(Rp) == expected


@pytest.mark.parametrize("levels", [((0, 1), (2, 3)), ((2, 3), (0, 1))])
def test_samples_at_a_level_sharing_no_prime_with_level_0(levels):
    Rq = Ring(N, prime_size=[45] * 5, split_degree=1)
    scheme = MLWE_Scheme(
        [_subring(Rq, *lv) for lv in levels],
        special_rings=[_subring(Rq, *lv, 4) for lv in levels],
        special_primes=1,
    )
    key = scheme.key_gen(NOISE)
    other = scheme.key_gen(NOISE)
    for lvl, lv in enumerate(levels):
        Rp = _subring(Rq, lv[0])
        m = Rp.random_element()
        c = _enc_at(scheme, lvl, Rp, m, key)
        assert scheme.linear_decrypt(c, key).round_division(Rp) == m
        switched = scheme.keyswitch(
            _enc_at(scheme, lvl, Rp, m, other), scheme.gen_ksk(key, other, lvl=lvl)
        )
        assert scheme.linear_decrypt(switched, key).round_division(Rp) == m


def _linear_decryption(scheme, c, key):
    decryption = scheme.linear_decrypt(c, key)
    decryption.to_coeff()
    return decryption


def _bits(before, after) -> float:
    """log2 of the largest coefficient of ``after - before``."""
    return math.log2(
        max(1, *(abs(x) for x in (after - before).get_polynomial(signed=True)))
    )


@pytest.mark.parametrize("balanced", [False, True])
def test_grouped_digits_at_every_level(balanced):
    """Every gadget product over two primes per digit, at every level, with a
    special modulus a little larger than a group: what each adds stays at the
    rounding floor, as with a digit per prime, at half the keys (the last
    group of an odd level has one prime)."""
    Rq = Ring(N, prime_size=[45] * 4 + [50] * 2, split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=2, balanced=balanced)
    params = GadgetParams(primes_per_digit=2)
    key, key_out = (scheme.key_gen_sparse(N // 8, NOISE) for _ in range(2))
    ksk = scheme.gen_ksk(key_out, key, gadget_params=params)
    aut = scheme.gen_ksk_automorphism(key, key, 5, gadget_params=params)
    mgsw_scheme = MGSW_Scheme(scheme, gadget_params=params)
    scheme.rlk = scheme.gen_rlk(key, key, gadget_params=params)

    for lvl, ring in enumerate(scheme.rings):
        assert _keys_per_component(ksk, lvl) == -(-ring.ell // 2) + 1
        c = scheme.sample(ring.random_element(), key, lvl=lvl)
        before = _linear_decryption(scheme, c, key)
        rotated = before.automorphism(5)
        one, zero = mgsw_scheme.encrypt_constants([1, 0], key, lvl=lvl)
        assert one.gadget_size == -(-ring.ell // 2)
        other = scheme.sample(ring.random_element(), key, lvl=lvl)
        product = before * _linear_decryption(scheme, other, key)
        product.to_coeff()
        for out, out_key, expected in (
            (c * other, key, product),
            (scheme.keyswitch(c, ksk), key_out, before),
            (scheme.automorphism(c, 5, aut), key, rotated),
            (scheme.automorphisms(c, [5], [aut])[0], key, rotated),
            (one.external_product(c), key, before),
            (CMUX(other, c, one), key, before),
            (CMUX(c, other, zero), key, before),
        ):
            assert out.lvl == lvl
            assert _bits(expected, _linear_decryption(scheme, out, out_key)) < 8


def test_grouped_digits_need_a_large_enough_special_modulus():
    """Three 45-bit primes per digit against 100 bits of special modulus: a
    digit of about the group's 135 bits leaves about 2^35 times the keys'
    error after the division by P, and nothing stops it."""
    Rq = Ring(N, prime_size=[45] * 3 + [50] * 2, split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=2)
    key, key_out = (scheme.key_gen_sparse(N // 8, NOISE) for _ in range(2))
    c = scheme.sample(scheme.rings[0].random_element(), key)
    before = _linear_decryption(scheme, c, key)
    noise = [
        _bits(
            before,
            _linear_decryption(
                scheme,
                scheme.keyswitch(
                    c,
                    scheme.gen_ksk(
                        key_out,
                        key,
                        lvl=0,
                        gadget_params=GadgetParams(primes_per_digit=a),
                    ),
                ),
                key_out,
            ),
        )
        for a in (1, 3)
    ]
    assert noise[0] < 8
    assert noise[1] - noise[0] > 30


@pytest.mark.parametrize(
    "kwargs",
    [{"primes_per_digit": 0}, {"log_base": 4, "primes_per_digit": 2}],
)
def test_grouped_digits_are_checked(kwargs):
    with pytest.raises(ValueError):
        GadgetParams(**kwargs)


def _monomial_poly(ring, exponent, minus_one=False):
    """``X^exponent`` (minus 1) over ``ring``, from the definition."""
    n, e = ring.N, exponent % (2 * ring.N)
    coeffs = [0] * n
    coeffs[e % n] = 1 if e < n else -1
    if minus_one:
        coeffs[0] -= 1
    return Polynomial(ring).from_bigint_array(coeffs)


@pytest.mark.parametrize("minus_one", [False, True])
@pytest.mark.parametrize("ntt", [False, True])
def test_multiply_by_monomial(ghs, ntt, minus_one):
    """Every component times the monomial, for exponents in and outside
    [0, 2N), at a level and over the special ring; the result
    keeps the input's ring, level and representation."""
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    samples = [
        scheme.sample(scheme.rings[0].random_element(), key),
        scheme.sample(scheme.rings[1].random_element(), key, lvl=1),
        MLWE.from_components(
            scheme,
            [scheme.special_rings[0].random_element()],
            scheme.special_rings[0].random_element(),
        ),
    ]
    for c in samples:
        c.to_NTT() if ntt else c.to_coeff()
        for exponent in (0, 1, N - 1, N, 2 * N - 1, 2 * N + 3, -5):
            out = c.multiply_by_monomial(exponent, minus_one=minus_one)
            assert (out.ring, out.lvl, out.repr) == (c.ring, c.lvl, c.repr)
            monomial = _monomial_poly(c.ring, exponent, minus_one)
            for got, x in (
                (out.get_a_poly(0), c.get_a_poly(0)),
                (out.get_b_poly(), c.get_b_poly()),
            ):
                assert _coeffs(got) == _coeffs(x * monomial)


@pytest.mark.parametrize("minus_one", [False, True])
def test_mgsw_multiply_by_monomial(ghs, minus_one):
    """An MGSW of 1 times X^e is an MGSW of X^e (or X^e - 1): its external
    product multiplies by that, from rows in either representation, and the
    two give the same rows."""
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    (one,) = MGSW_Scheme(scheme).encrypt_constants([1], key)
    m = Rp.random_element()
    c = enc(scheme, Rp, m, key)
    for exponent in (3, N + 7, -1):
        from_ntt = one.multiply_by_monomial(exponent, minus_one)
        coeff_rows = MGSW(one.scheme, obj=[row.copy() for row in one.obj])
        coeff_rows.to_coeff()
        from_coeff = coeff_rows.multiply_by_monomial(exponent, minus_one)
        from_coeff.to_NTT()
        for a, b in zip(from_ntt.obj, from_coeff.obj, strict=True):
            assert _coeffs(a.get_b_poly()) == _coeffs(b.get_b_poly())
        out = from_ntt.external_product(c)
        expected = m * _monomial_poly(Rp, exponent, minus_one)
        assert scheme.linear_decrypt(out, key).round_division(Rp) == expected


def test_mgsw_products_refuse_another_level(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    (one,) = MGSW_Scheme(scheme).encrypt_constants([1], key)
    c = enc(scheme, Rp, Rp.random_element(), key).round_division(lvl=1)
    with pytest.raises(ValueError, match="level 1"):
        one.external_product(c)
    with pytest.raises(ValueError, match="level 1"):
        CMUX(c, c, one)


@pytest.mark.parametrize("count", [N // 16, N])
def test_trace_pack(ghs, count):
    # Sample k carries k + 1 in its constant coefficient and noise-sized junk
    # elsewhere; packing keeps the constants, at k * N / count and at their
    # scale, with the noise of log2(count) key switches.
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    log_n = N.bit_length() - 1
    ksk = scheme.gen_ksk_trace(
        key, key, gens=[(1 << j) + 1 for j in range(1, log_n + 1)], lvl=0
    )
    delta = 1 << 60
    vec = [
        scheme.sample(
            Polynomial(scheme.rings[0]).from_bigint_array(
                [(k + 1) * delta] + [entropy.below(1 << 40) for _ in range(N - 1)]
            ),
            key,
        )
        for k in range(count)
    ]
    d = scheme.linear_decrypt(scheme.trace_pack(vec, ksk), key).get_polynomial(
        signed=True
    )
    stride = N // count
    for k in range(count):
        assert round(d[k * stride] / delta) == k + 1
    # Each of the log2(count) levels halves before it switches, so the noise
    # stays a few bits of key switching rather than doubling level by level.
    noise = max(abs(d[k * stride] - (k + 1) * delta) for k in range(count))
    assert noise.bit_length() <= (6 if count < N else 8)


def test_trace_pack_does_not_depend_on_the_thread_count(ghs):
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    log_n = N.bit_length() - 1
    ksk = scheme.gen_ksk_trace(
        key, key, gens=[(1 << j) + 1 for j in range(1, log_n + 1)], lvl=0
    )
    vec = [
        scheme.sample(Polynomial(scheme.rings[0]).from_array([k + 1]), key)
        for k in range(N // 4)
    ]
    packed = [
        scheme.trace_pack([c.copy() for c in vec], ksk, n_threads)
        for n_threads in (1, 3, 0)
    ]
    assert _same_sample(packed[0], packed[1])
    assert _same_sample(packed[0], packed[2])


@pytest.mark.parametrize("n", [1, 4, N // 2])
def test_normalized_trace(ghs, n):
    # A message in every coefficient keeps those at the multiples of N / n,
    # at their scale, and loses the rest, with the noise of log2(N / n) key
    # switches.
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    log_n = N.bit_length() - 1
    ksk = scheme.gen_ksk_trace(
        key, key, gens=[(1 << j) + 1 for j in range(1, log_n + 1)], lvl=0
    )
    delta = 1 << 60
    rng = random.Random(n)  # noqa: S311 - test data, not a key
    msg = [rng.randrange(-1000, 1000) for _ in range(N)]
    c = scheme.sample(
        Polynomial(scheme.rings[0]).from_bigint_array([m * delta for m in msg]), key
    )
    d = scheme.linear_decrypt(scheme.normalized_trace(c, ksk, n), key).get_polynomial(
        signed=True
    )
    step = N // n
    expected = [msg[j] if j % step == 0 else 0 for j in range(N)]
    assert [round(x / delta) for x in d] == expected
    # Each level halves before it switches, so the noise stays a few bits of
    # key switching rather than doubling level by level.
    noise = max(abs(x - e * delta) for x, e in zip(d, expected, strict=True))
    assert noise.bit_length() <= 6


def test_normalized_trace_needs_a_power_of_two(ghs):
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    c = scheme.sample(Polynomial(scheme.rings[0]).from_array([1]), key)
    with pytest.raises(ValueError, match="power of two"):
        scheme.normalized_trace(c, [], 3)


def test_trace_pack_needs_a_power_of_two(ghs):
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    c = scheme.sample(Polynomial(scheme.rings[0]).from_array([1]), key)
    with pytest.raises(ValueError, match="power of two"):
        scheme.trace_pack([c, c, c], [])


# --- LWE extraction and the packing key switch -------------------------------


def _mod_switch(v, q, p):
    return round((v * p) / q) % p


def _schemes_on_shared_primes(*shapes, prime_size=(50, 50, 50), special_primes=1):
    """One scheme per ``(dimension, rank)`` in ``shapes``, all on the same
    primes: drawn for the largest dimension (an NTT prime for twice it serves
    every smaller one) and given to the others, whose rings have bases of
    their own."""
    big = max(d for d, _ in shapes)
    rings = {big: Ring(big, prime_size=list(prime_size), split_degree=1)}
    schemes = []
    for d, r in shapes:
        if d not in rings:
            rings[d] = Ring(d, primes=list(rings[big].primes), split_degree=1)
        schemes.append(
            MLWE_Scheme(rings[d], special_primes=special_primes, module_rank=r)
        )
    return schemes


@pytest.mark.parametrize("split_degree", [1, 2, 4])
@pytest.mark.parametrize("prime_size", [(50, 50, 50), (50, 14, 28, 50)], ids=str)
def test_lwe_extraction(split_degree, prime_size):
    N = 256
    Rq = Ring(N, prime_size=list(prime_size), split_degree=split_degree)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=1)
    key = scheme.key_gen_sparse(64, NOISE, ternary=True)
    lwe_key = key.extract_lwe_key()

    msg_coeffs = [((i + 1) * 123) % Rp.primes[0] for i in range(N)]
    msg = Polynomial(Rp).from_array(msg_coeffs)
    delta = Rq.modulus_ratio(Rp, return_pointer=True)
    rlwe_sample = scheme.sample(msg.scaled_lift(Rq, delta=delta), key)

    for idx in [0, 1, N // 2, N - 1]:
        lwe_sample = scheme.extract_lwe(rlwe_sample, idx)
        decryption = lwe_sample.linear_decrypt(lwe_key, recompose=True)
        res = _mod_switch(decryption, Rq.q_l, Rp.primes[0])
        diff = (res - msg_coeffs[idx]) % Rp.primes[0]
        diff = min(diff, Rp.primes[0] - diff)
        assert diff < 1000


def test_lwe_extraction_over_a_populated_base():
    N = 256
    _, _, scheme = _scheme_over_a_populated_base()
    Rq = scheme.rings[0]
    Rp = Rq.quotient_ring(ell=1)
    key = scheme.key_gen_sparse(64, NOISE, ternary=True)
    lwe_key = key.extract_lwe_key()

    msg_coeffs = [((i + 1) * 123) % Rp.primes[0] for i in range(N)]
    msg = Polynomial(Rp).from_array(msg_coeffs)
    delta = Rq.modulus_ratio(Rp, return_pointer=True)
    rlwe_sample = scheme.sample(msg.scaled_lift(Rq, delta=delta), key)

    for idx in [0, 1, N // 2, N - 1]:
        lwe_sample = scheme.extract_lwe(rlwe_sample, idx)
        decryption = lwe_sample.linear_decrypt(lwe_key, recompose=True)
        res = _mod_switch(decryption, Rq.q_l, Rp.primes[0])
        diff = (res - msg_coeffs[idx]) % Rp.primes[0]
        assert min(diff, Rp.primes[0] - diff) < 1000


def _check_packing(out_scheme, output_key, count, gadget_params=None):
    Rq = out_scheme.rings[0]
    lwe_key = LWE_Key(
        ring=Rq, secret_distribution=NOISE, error_distribution=NOISE, n=Rq.N
    )
    packing_key = out_scheme.gen_packing_ksk(
        output_key, lwe_key, gadget_params=gadget_params
    )
    extracted = []
    for i in range(count):
        m_i = _mod_switch((i * 137), 2000, Rq.q_l)
        extracted.append(LWE(ring=Rq, m=[m_i % q for q in Rq.primes], key=lwe_key))

    out_repacked = out_scheme.packing_keyswitch(extracted, packing_key)
    out_coeffs = out_scheme.linear_decrypt(out_repacked, output_key).get_polynomial()
    for j in range(Rq.N):
        expected = (j * 137) % 2000 if j < count else 0
        m_j = _mod_switch(out_coeffs[j], Rq.q_l, 2000)
        diff = (m_j - expected) % 2000
        assert min(diff, 2000 - diff) <= 5


@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("keygen_threads", [1, 4])
@pytest.mark.parametrize("split_degree", [1, 2, 4])
@pytest.mark.parametrize("prime_size", [(50, 50, 50), (50, 14, 28, 50)], ids=str)
def test_packing_ksk(balanced, keygen_threads, split_degree, prime_size):
    Rq = Ring(256, prime_size=list(prime_size), split_degree=split_degree)
    out_scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=4, balanced=balanced)
    output_key = out_scheme.key_gen_sparse(64, NOISE, ternary=True)
    parallel.set_num_threads(keygen_threads)
    try:
        _check_packing(out_scheme, output_key, 256)
    finally:
        parallel.set_num_threads()


def test_packing_ksk_radix():
    Rq = Ring(256, prime_size=[50, 50], split_degree=1)
    out_scheme = MLWE_Scheme(Rq, special_primes=0, max_lvl=1)
    output_key = out_scheme.key_gen_sparse(64, NOISE)
    _check_packing(out_scheme, output_key, 256, gadget_params=GadgetParams(10))


def test_packing_ksk_over_a_populated_base():
    _, _, out_scheme = _scheme_over_a_populated_base(module_rank=4)
    output_key = out_scheme.key_gen_sparse(64, NOISE, ternary=True)
    _check_packing(out_scheme, output_key, 256)


@pytest.mark.parametrize("n", [16, 128])
def test_packing_samples_of_another_dimension(n):
    # Samples extracted from R_N packed into R_n: the two rings have their own
    # bases, so the primes are matched by value.
    N = 64
    io, rotation = _schemes_on_shared_primes((n, 1), (N, 2))
    output_key = io.key_gen_sparse(16 * io.r, NOISE)
    rotation_key = rotation.key_gen_sparse(16 * rotation.r, NOISE)
    ring = rotation.rings[0]
    assert ring.base != io.rings[0].base
    delta = 1 << 70
    count = min(n, 40)
    extracted = [
        rotation.extract_lwe(
            rotation.sample(
                Polynomial(ring).from_bigint_array([(k + 1) * delta]), rotation_key
            ),
            0,
        )
        for k in range(count)
    ]
    packing_key = io.gen_packing_ksk(output_key, rotation_key.extract_lwe_key())
    out = io.packing_keyswitch(extracted, packing_key)
    d = io.linear_decrypt(out, output_key).get_polynomial(signed=True)
    assert [round(x / delta) for x in d] == [k + 1 for k in range(count)] + [0] * (
        n - count
    )


# --- Ring switching -----------------------------------------------------------
#
# Between R_N and R_n, N = k n, through the subring Z[X^k]: down keeps the
# coefficients k m of the message, up embeds it with Y = X^k. The subring maps
# only move coefficients, so the noise left is the key switch's.

RING_SWITCH_DELTA = 1 << 70


def _ring_switch_case(src, dst, lvl=0, **key_options):
    """Encrypts a message in every coefficient under a key of ``src`` at
    ``lvl``, switches it to ``dst`` and returns (message, decryption in
    units of the scale, noise bits)."""
    key_src = src.key_gen_sparse(16 * src.r, NOISE)
    key_dst = dst.key_gen_sparse(16 * dst.r, NOISE)
    out_lvl = dst.level_with_primes(src.rings[lvl])
    ksk = dst.gen_ring_switch_key(key_dst, key_src, out_lvl, **key_options)
    rng = random.Random(0xC0FFEE)  # noqa: S311 - test data, not a key
    msg = [rng.randrange(-1000, 1000) for _ in range(src.N)]
    poly = Polynomial(src.rings[lvl]).from_bigint_array(
        [m * RING_SWITCH_DELTA for m in msg]
    )
    out = dst.ring_switch(src.sample(poly, key_src, lvl=lvl), ksk)
    assert out.lvl == out_lvl
    assert out.ring.N == dst.N
    d = dst.linear_decrypt(out, key_dst).get_polynomial(signed=True)
    got = [round(x / RING_SWITCH_DELTA) for x in d]
    noise = max(abs(x - g * RING_SWITCH_DELTA) for x, g in zip(d, got, strict=True))
    return msg, got, noise.bit_length()


def _switched(msg, n):
    """What a switch of ``msg`` to dimension ``n`` decrypts to."""
    N = len(msg)
    if n <= N:
        return msg[:: N // n]
    k = n // N
    return [msg[m // k] if m % k == 0 else 0 for m in range(n)]


@pytest.mark.parametrize(
    ("N_from", "n_to"), [(256, 64), (256, 128), (64, 256), (128, 128)]
)
@pytest.mark.parametrize(("rank_from", "rank_to"), [(1, 1), (2, 1), (1, 3)])
@pytest.mark.parametrize("prime_size", [(50, 50, 50), (50, 14, 28, 50, 50)], ids=str)
def test_ring_switch(N_from, n_to, rank_from, rank_to, prime_size):
    src, dst = _schemes_on_shared_primes(
        (N_from, rank_from), (n_to, rank_to), prime_size=prime_size
    )
    msg, got, noise = _ring_switch_case(src, dst)
    assert got == _switched(msg, n_to)
    assert noise < 16


@pytest.mark.parametrize("direction", ["down", "up"])
def test_ring_switch_at_a_level(direction):
    dims = [(256, 1), (64, 2)] if direction == "down" else [(64, 2), (256, 1)]
    src, dst = _schemes_on_shared_primes(*dims, prime_size=(50, 50, 50, 50))
    msg, got, _ = _ring_switch_case(src, dst, lvl=1)
    assert got == _switched(msg, dst.N)


@pytest.mark.parametrize("hybrid", [True, False])
def test_ring_switch_radix(hybrid):
    src, dst = _schemes_on_shared_primes((256, 1), (64, 1))
    msg, got, noise = _ring_switch_case(
        src, dst, gadget_params=GadgetParams(RADIX_LOG_BASE), hybrid=hybrid
    )
    assert got == _switched(msg, 64)
    if not hybrid:
        # Without the special prime the digits' products stay: a BV switch.
        assert noise > 16


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("prime_size", [(50, 50, 50), (50, 14, 28, 50, 50)], ids=str)
def test_ring_switch_up_interleaves_several_samples(count, prime_size):
    # Up by k = 4: sample i lands at coefficients i + 4 m, the rest are zero.
    src, dst = _schemes_on_shared_primes((64, 2), (256, 1), prime_size=prime_size)
    key_src = src.key_gen_sparse(32, NOISE)
    key_dst = dst.key_gen_sparse(16, NOISE)
    ksk = dst.gen_ring_switch_key(key_dst, key_src, 0)
    rng = random.Random(count)  # noqa: S311 - test data, not a key
    msgs = [[rng.randrange(-1000, 1000) for _ in range(64)] for _ in range(count)]
    samples = [
        src.sample(
            Polynomial(src.rings[0]).from_bigint_array(
                [m * RING_SWITCH_DELTA for m in msg]
            ),
            key_src,
        )
        for msg in msgs
    ]
    out = dst.ring_switch(samples, ksk)
    d = dst.linear_decrypt(out, key_dst).get_polynomial(signed=True)
    expected = [msgs[c % 4][c // 4] if c % 4 < count else 0 for c in range(256)]
    assert [round(x / RING_SWITCH_DELTA) for x in d] == expected


def test_ring_switch_takes_several_samples_only_going_up():
    src, dst = _schemes_on_shared_primes((256, 1), (64, 1))
    key_src = src.key_gen_sparse(16, NOISE)
    key_dst = dst.key_gen_sparse(16, NOISE)
    ksk = dst.gen_ring_switch_key(key_dst, key_src, 0)
    c = src.sample(Polynomial(src.rings[0]).from_array([1]), key_src)
    with pytest.raises(ValueError, match="at most n / N samples"):
        dst.ring_switch([c, c], ksk)
    up_src, up_dst = _schemes_on_shared_primes((64, 1), (128, 1))
    up_key_src = up_src.key_gen_sparse(16, NOISE)
    up_ksk = up_dst.gen_ring_switch_key(up_dst.key_gen_sparse(16, NOISE), up_key_src, 0)
    c = up_src.sample(Polynomial(up_src.rings[0]).from_array([1]), up_key_src)
    with pytest.raises(ValueError, match="at most n / N samples"):
        up_dst.ring_switch([c, c, c], up_ksk)


def test_ring_switch_checks_its_key():
    src, dst = _schemes_on_shared_primes((256, 1), (64, 1), prime_size=(50, 50, 50, 50))
    wide, _ = _schemes_on_shared_primes((256, 2), (64, 1))
    key_src = src.key_gen_sparse(16, NOISE)
    key_dst = dst.key_gen_sparse(16, NOISE)
    c = src.sample(Polynomial(src.rings[0]).from_array([1]), key_src)
    with pytest.raises(ValueError, match="ring-switch key"):
        # A key for another level.
        dst.ring_switch(c, dst.gen_ring_switch_key(key_dst, key_src, 1))
    with pytest.raises(ValueError, match="ring-switch key"):
        # A key for a source of another rank.
        key_wide = wide.key_gen_sparse(16, NOISE)
        dst.ring_switch(c, dst.gen_ring_switch_key(key_dst, key_wide, 0))


# --- MGSW x MGSW, automorphisms, trivial MGSW ---------------------------------
#
# Without special primes an MGSW's rows live in the ring it multiplies, so
# every operation takes keys of level 0 (with the radix gadget, which is what
# keeps BV noise down). With special primes the rows live over the key ring,
# which is a level only of a scheme with one more special prime: the second
# scheme of `_two_schemes`, holding the same secret.


def _monomial(ring, e):
    return Polynomial(ring).from_array([0] * e + [1] + [0] * (ring.N - e - 1))


def _bv_mgsw(module_rank=1):
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=module_rank)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    mgsw = MGSW_Scheme(scheme, gadget_params=GadgetParams(RADIX_LOG_BASE))
    keys = {
        "aut": lambda g: scheme.gen_ksk_automorphism(
            key, key, g, lvl=0, gadget_params=GadgetParams(RADIX_LOG_BASE)
        ),
        "rlk": lambda: scheme.gen_rlk(
            key, key, lvl=0, gadget_params=GadgetParams(RADIX_LOG_BASE)
        ),
    }
    return Rp, scheme, key, mgsw, mgsw, key, keys


def _two_schemes(module_rank=1):
    base = Ring(N, prime_size=[45, 45, 45, 50, 50], split_degree=1)
    scheme = MLWE_Scheme(
        base.quotient_ring(ell=4), special_primes=1, module_rank=module_rank
    )
    rows = MLWE_Scheme(base, special_primes=1, module_rank=module_rank)
    assert rows.rings[0].mask == scheme.special_rings[0].mask
    Rp = scheme.rings[0].quotient_ring(ell=1)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    rows_key = MLWE_Key(key.key, key.error_distribution, rows)
    keys = {
        "aut": lambda g: rows.gen_ksk_automorphism(rows_key, rows_key, g, lvl=0),
        "rlk": lambda: rows.gen_rlk(rows_key, rows_key, lvl=0),
    }
    return Rp, scheme, key, MGSW_Scheme(scheme), MGSW_Scheme(rows), rows_key, keys


CASES = {"bv_radix": _bv_mgsw, "special_primes": _two_schemes}


def _check_product(scheme, Rp, key, mgsw, factor):
    m = Rp.random_element()
    out = mgsw.external_product(enc(scheme, Rp, m, key))
    assert scheme.linear_decrypt(out, key).round_division(Rp) == m * factor


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("module_rank", [1, 2])
def test_mgsw_trivial(case, module_rank):
    Rp, scheme, key, mgsw, _, _, _ = CASES[case](module_rank)
    _check_product(scheme, Rp, key, mgsw.trivial(_monomial(Rp, 5)), _monomial(Rp, 5))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("module_rank", [1, 2])
def test_mgsw_internal_product(case, module_rank):
    Rp, scheme, key, mgsw, rows_mgsw, rows_key, _ = CASES[case](module_rank)
    a = rows_mgsw.encrypt(_monomial(Rp, 2), rows_key)
    b = mgsw.encrypt(_monomial(Rp, 3), key)
    product = a.internal_product(b)
    assert len(product.obj) == len(b.obj)
    assert all(x.ring == y.ring for x, y in zip(product.obj, b.obj, strict=True))
    _check_product(scheme, Rp, key, product, _monomial(Rp, 5))
    # From a trivial key, as a chain of monomial keys starts: X^2 * X^(N-1)
    # wraps to -X.
    chain = a.internal_product(mgsw.trivial(_monomial(Rp, N - 1)))
    _check_product(scheme, Rp, key, chain, -_monomial(Rp, 1))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("module_rank", [1, 2])
@pytest.mark.parametrize("g", [5, 2 * N - 1])
def test_mgsw_automorphism(case, module_rank, g):
    Rp, scheme, key, mgsw, _, _, keys = CASES[case](module_rank)
    m = Rp.random_element()
    c = mgsw.encrypt(m, key)
    out = mgsw.automorphism(c, g, keys["aut"](g), keys["rlk"]())
    _check_product(scheme, Rp, key, out, m.automorphism(g))


def test_mgsw_internal_product_refuses_rows_it_cannot_consume():
    _Rp, _scheme, key, mgsw, _, _, _ = _two_schemes()
    b = mgsw.encrypt(_monomial(_Rp, 1), key)
    with pytest.raises(ValueError, match="cannot multiply the other's rows"):
        b.internal_product(b)


@pytest.mark.parametrize("module_rank", [1, 2])
def test_mlwe_from_components(ghs, module_rank):
    # Rebuilt from temporaries in either domain, a sample decrypts as the
    # original; its components come back as they went in.
    _Rq, Rp, scheme = ghs
    scheme = MLWE_Scheme(scheme.rings[0], special_primes=0, module_rank=module_rank)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m = Rp.random_element()
    c = enc(scheme, Rp, m, key)
    c.to_coeff()
    a = [c.get_a_poly(j) for j in range(module_rank)]
    a[0].to_NTT()
    rebuilt = MLWE.from_components(scheme, a, c.get_b_poly())
    assert rebuilt.lvl == 0 and rebuilt.r == module_rank
    assert scheme.linear_decrypt(rebuilt, key).round_division(Rp) == m
    rebuilt.to_coeff()
    for j in range(module_rank):
        assert (
            rebuilt.get_a_poly(j).get_coeff_matrix()
            == c.get_a_poly(j).get_coeff_matrix()
        )
    with pytest.raises(ValueError, match="body's ring"):
        MLWE.from_components(scheme, [Polynomial(Rp).from_array([1])], c.get_b_poly())


def test_keyswitch_radix_single_component():
    # One prime left in the ciphertext ring: each residue is the value itself,
    # so the gadget degenerates to the plain powers of 2^w. The level has no
    # room left to round noise away, so the key switch is measured directly --
    # the linear decryption under the new key against the one it consumed.
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, max_lvl=2)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)

    c1 = enc(scheme, Rp, Rp.random_element(), key).round_division(lvl=1)
    assert c1.ell == 1

    ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(RADIX_LOG_BASE))
    assert _keys_per_component(ksk, c1.lvl) == _radix_keys(
        scheme.special_rings[c1.lvl], RADIX_LOG_BASE
    )

    before = scheme.linear_decrypt(c1, key)
    after = scheme.linear_decrypt(scheme.keyswitch(c1, ksk), key2)
    before.to_coeff()
    after.to_coeff()
    err = (after - before).get_polynomial(signed=True)
    assert max(abs(c) for c in err) < 1 << 25


def test_keyswitch_radix_at_a_level(ghs):
    # Above level 0 the key's ring keeps the special prime while the
    # ciphertext's has dropped a base one, so the gadget the key switch
    # consumes is a prefix of the one the key carries -- one whose digit
    # counts have to line up prime by prime.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()

    c1 = enc(scheme, Rp, m0, key).round_division(lvl=1)
    assert c1.lvl == 1

    ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(RADIX_LOG_BASE))
    assert _keys_per_component(ksk, c1.lvl) == _radix_keys(
        scheme.special_rings[c1.lvl], RADIX_LOG_BASE
    )
    c_out = scheme.keyswitch(c1, ksk)
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


@pytest.mark.parametrize("lvl", [0, 1])
@pytest.mark.parametrize("radix", [4, RADIX_LOG_BASE])
def test_keyswitch_without_the_special_primes(ghs, lvl, radix):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c = enc(scheme, Rp, m0, key)
    if lvl:
        c.round_division(lvl=lvl)
    ksk = scheme.gen_ksk(
        key2, key, lvl=lvl, gadget_params=GadgetParams(radix), hybrid=False
    )
    # The key never reaches the special prime.
    assert all(x.ring == scheme.rings[lvl] for x in ksk.mlwe[0])
    c_out = scheme.keyswitch(c, ksk)
    assert c_out.ring == c.ring
    assert scheme.linear_decrypt(c_out, key2).round_division(Rp) == m0


def test_keyswitch_without_the_special_primes_at_one_prime(ghs):
    # At the last level the plaintext ring is the whole ring, so check the
    # noise the key switch adds instead of a decryption.
    _Rq, _Rp, scheme = ghs
    lvl = len(scheme.rings) - 1
    ring = scheme.rings[lvl]
    assert ring.ell == 1
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    c = scheme.sample(ring.random_element(), key.at_ring(ring), lvl=lvl)
    ksk = scheme.gen_ksk(
        key2, key, lvl=lvl, gadget_params=GadgetParams(4), hybrid=False
    )
    diff = scheme.linear_decrypt(scheme.keyswitch(c, ksk), key2) - (
        scheme.linear_decrypt(c, key)
    )
    assert max(abs(x) for x in diff.get_polynomial(signed=True)) < 2**20


# --- the approximate gadget decomposition (fewer digits) ---------------------
#
# Over one prime the radix gadget may keep only its top digits: the residue
# is rounded to a multiple of 2^(w d), d the digits left out, which adds at
# most 2^(w d - 1) per coefficient times the key switched from (N/8
# coefficients in {-1, 0, 1}).


def _every_digit(prime, w):
    return -(-prime.bit_length() // w)


def _one_prime_switch_error(scheme, key, key2, lvl, switch):
    ring = scheme.rings[lvl]
    c = scheme.sample(ring.random_element(), key.at_ring(ring), lvl=lvl)
    diff = scheme.linear_decrypt(switch(c), key2) - scheme.linear_decrypt(c, key)
    return max(abs(x) for x in diff.get_polynomial(signed=True))


@pytest.mark.parametrize("hybrid", [False, True])
def test_keyswitch_with_fewer_digits(ghs, hybrid):
    _Rq, _Rp, scheme = ghs
    lvl = len(scheme.rings) - 1
    assert scheme.rings[lvl].ell == 1
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    w = 4
    every = _every_digit(scheme.rings[lvl].primes[0], w)
    key_ring = (scheme.special_rings if hybrid else scheme.rings)[lvl]
    errors = []
    for dropped in (0, 3, 6):
        digits = every - dropped
        ksk = scheme.gen_ksk(
            key2,
            key,
            lvl=lvl,
            gadget_params=GadgetParams(w, digits),
            hybrid=hybrid,
        )
        assert ksk.gadget_params.digits == digits
        # Every prime of the key's ring keeps that many, at most what it has.
        assert len(ksk.mlwe[0]) == sum(
            min(digits, _every_digit(p, w)) for p in key_ring.primes
        )
        errors.append(
            _one_prime_switch_error(
                scheme, key, key2, lvl, lambda c, k=ksk: scheme.keyswitch(c, k)
            )
        )
        rounding = (N // 8) * (1 << (w * dropped - 1)) if dropped else 0
        assert errors[-1] < rounding + 2**20
    # The error is the dropped part's: it grows with it.
    assert errors[2] > 1 << (w * 6 - 2)


def test_fewer_digits_are_rounded(ghs):
    # Switching away from the key 1, the error is the dropped part itself,
    # coefficient by coefficient: at most half a step when rounded, where
    # truncating would reach a whole one.
    _Rq, _Rp, scheme = ghs
    lvl = len(scheme.rings) - 1
    one = MLWE_Key([[1] + [0] * (N - 1)], NOISE, scheme)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    w, dropped = 4, 6
    digits = _every_digit(scheme.rings[lvl].primes[0], w) - dropped
    ksk = scheme.gen_ksk(
        key2,
        one,
        lvl=lvl,
        gadget_params=GadgetParams(w, digits),
        hybrid=False,
    )
    error = _one_prime_switch_error(
        scheme, one, key2, lvl, lambda c: scheme.keyswitch(c, ksk)
    )
    assert error < (1 << (w * dropped - 1)) + 2**14
    assert error > 1 << (w * dropped - 2)


def test_automorphism_with_fewer_digits(ghs):
    _Rq, _Rp, scheme = ghs
    lvl = len(scheme.rings) - 1
    key = scheme.key_gen_sparse(N // 8, NOISE)
    g = 5
    digits = _every_digit(scheme.rings[lvl].primes[0], 4) - 3
    ksk = scheme.gen_ksk_automorphism(
        key,
        key,
        g,
        lvl=lvl,
        gadget_params=GadgetParams(4, digits),
    )
    ring = scheme.rings[lvl]
    c = scheme.sample(ring.random_element(), key.at_ring(ring), lvl=lvl)
    out = scheme.automorphism(c, g, ksk)
    diff = scheme.linear_decrypt(out, key) - scheme.linear_decrypt(c, key).automorphism(
        g
    )
    assert (
        max(abs(x) for x in diff.get_polynomial(signed=True)) < (N // 8) * 2**11 + 2**20
    )


def test_mgsw_with_fewer_digits():
    # A scheme whose level 0 is one prime: 5 radix-2^10 digits, 3 kept.
    scheme = MLWE_Scheme(Ring(N, prime_size=[50, 50], split_degree=1), special_primes=1)
    assert scheme.rings[0].ell == 1
    key = scheme.key_gen_sparse(N // 8, NOISE)
    mgsw = MGSW_Scheme(
        scheme,
        gadget_params=GadgetParams(10, 3),
    )
    assert mgsw.gadget_size(0) == 3
    three = Polynomial(scheme.rings[0]).from_array([0, 0, 0, 1])
    (one,) = mgsw.encrypt_constants([1], key)
    x3 = mgsw.encrypt(three, key)
    assert x3.gadget_size == 3
    ring = scheme.rings[0]
    c = scheme.sample(ring.random_element(), key)
    decryption = scheme.linear_decrypt(c, key)
    bound = (N // 8) * 2**19 * 4 + 2**20
    for selector, expected in ((one, decryption), (x3, decryption * three)):
        diff = scheme.linear_decrypt(selector.external_product(c), key) - expected
        assert max(abs(x) for x in diff.get_polynomial(signed=True)) < bound


def test_digits_are_checked(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    last = len(scheme.rings) - 1
    with pytest.raises(ValueError, match="one prime"):
        scheme.gen_ksk(
            key,
            key,
            lvl=0,
            gadget_params=GadgetParams(4, 1),
        )
    with pytest.raises(ValueError, match="log_base must be at least 1"):
        GadgetParams(0)
    assert GadgetParams(4, 8) == GadgetParams(log_base=4, digits=8)
    with pytest.raises(ValueError, match="radix gadget"):
        scheme.gen_ksk(key, key, lvl=last, gadget_params=GadgetParams(digits=1))
    with pytest.raises(ValueError, match="at least one"):
        scheme.gen_ksk(
            key,
            key,
            lvl=last,
            gadget_params=GadgetParams(25, 0),
        )
    # As many digits as every prime has is the exact decomposition, at any
    # level.
    exact = scheme.gen_ksk(key, key, lvl=0, gadget_params=GadgetParams(10))
    every = scheme.gen_ksk(
        key,
        key,
        lvl=0,
        gadget_params=GadgetParams(10, 6),
    )
    assert len(every.mlwe[0]) == len(exact.mlwe[0])
    m = Rp.random_element()
    c = enc(scheme, Rp, m, key)
    assert (
        scheme.linear_decrypt(scheme.keyswitch(c, every), key).round_division(Rp) == m
    )


def test_round_division_moves_the_native_ring(ghs):
    # Native code that allocates, rescales or key-switches from a sample takes
    # the ring from the sample itself, so it must name the ring the components
    # were divided into.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c = enc(scheme, Rp, m0, key).round_division(lvl=1)
    assert ffi.cast("MLWE", c.obj).ring == scheme.rings[1].arith_ring
    assert scheme.linear_decrypt(c, key).round_division(Rp) == m0


def test_derived_samples_keep_the_shape(ghs):
    # copy / add / sub allocate their result like their input: a sample over a
    # special ring keeps its special prime, and an unrelinearized product its
    # extended rank, instead of falling back to the level's defaults.
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    c = scheme.sample(scheme.rings[0].random_element(), key)
    special = type(c)(scheme, lvl=-1, ring=scheme.special_rings[0])
    product = scheme.multiply(c, c, None)
    for x in (special, product):
        for out in (x.copy(), x + x, x - x):
            assert out.ring == x.ring
            assert out.r == x.r
            assert out.is_extended == x.is_extended
    copied = product.copy()
    for i in range(product.r):
        assert copied.get_a_poly(i) == product.get_a_poly(i)
    assert copied.get_b_poly() == product.get_b_poly()


def _log2_noise(scheme, out, c, gen, key):
    """Bits of what the automorphism's key switch added to the linear decryption."""
    expected = scheme.linear_decrypt(c, key).automorphism(gen)
    diff = scheme.linear_decrypt(out, key) - expected
    return max(abs(x) for x in diff.get_polynomial(signed=True)).bit_length()


def _check_hoisted(scheme, Rp, key, m0, c, radix):
    gens = [1, 5, 25, 2 * scheme.N - 1]
    ksks = [
        scheme.gen_ksk_automorphism(key, key, g, gadget_params=GadgetParams(radix))
        for g in gens
    ]
    hoisted = scheme.automorphisms(c, gens, ksks)
    for gen, ksk, out in zip(gens, ksks, hoisted, strict=True):
        assert out.lvl == c.lvl and out.ring == c.ring
        alone = scheme.automorphism(c, gen, ksk)
        assert _log2_noise(scheme, out, c, gen, key) <= (
            _log2_noise(scheme, alone, c, gen, key) + 2
        )
        # The RNS gadget without a special prime leaves about 2^52 of noise,
        # which a level's smaller modulus no longer absorbs, hoisted or not.
        expected = m0.automorphism(gen)
        if scheme.linear_decrypt(alone, key).round_division(Rp) == expected:
            assert scheme.linear_decrypt(out, key).round_division(Rp) == expected


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
@pytest.mark.parametrize("lvl", [0, 1])
def test_hoisted_automorphisms_match_the_unhoisted_ones(
    scheme_fixture, radix, lvl, request
):
    _Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    c = enc(scheme, Rp, m0, key)
    if lvl:
        c.round_division(lvl=lvl)
    _check_hoisted(scheme, Rp, key, m0, c, radix)


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
def test_hoisted_automorphisms_module_rank(r, N_r, radix):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    _check_hoisted(scheme, Rp, key, m0, enc(scheme, Rp, m0, key), radix)


@pytest.mark.parametrize("split_degree", [2, 4])
def test_hoisted_automorphisms_on_a_ring_that_is_not_fully_split(split_degree):
    # There the transform's points are not single evaluations, so the digits
    # are kept canonical and permuted before each product.
    Rq = Ring(N, prime_size=[45, 45, 45, 50], split_degree=split_degree)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=1)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m0 = Rp.random_element()
    _check_hoisted(scheme, Rp, key, m0, enc(scheme, Rp, m0, key), None)


def test_hoisted_automorphisms_refuse_a_key_of_another_gadget(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    c = enc(scheme, Rp, Rp.random_element(), key)
    ksks = [
        scheme.gen_ksk_automorphism(key, key, 5),
        scheme.gen_ksk_automorphism(
            key, key, 25, gadget_params=GadgetParams(RADIX_LOG_BASE)
        ),
    ]
    with pytest.raises(ValueError, match="gadget"):
        scheme.automorphisms(c, [5, 25], ksks)
    with pytest.raises(ValueError, match="generator"):
        scheme.automorphisms(c, [4], ksks[:1])


@pytest.fixture
def threads():
    """Lets the test's parallel calls use up to 8 threads (vfhe defaults to 1)."""
    parallel.set_num_threads(8)
    yield
    parallel.set_num_threads()


@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_automorphism_batch(ghs, n_threads):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ms = [Rp.random_element() for _ in range(4)]
    cts = [enc(scheme, Rp, m, key) for m in ms]
    gens = [5, 1, 25, 2 * N - 1]
    ksks = [None if g == 1 else scheme.gen_ksk_automorphism(key, key, g) for g in gens]
    # NTT-domain inputs are accepted and not modified.
    cts[0].to_NTT()
    cts[1].to_NTT()
    outs = scheme.automorphism_batch(cts, gens, ksks, n_threads)
    assert [c.repr for c in cts] == [repr.ntt, repr.ntt, repr.coeff, repr.coeff]
    for m, g, out in zip(ms, gens, outs, strict=True):
        assert out.repr == repr.coeff
        assert scheme.linear_decrypt(out, key).round_division(Rp) == m.automorphism(g)
    with pytest.raises(ValueError, match="no key"):
        scheme.automorphism_batch(cts[:1], [5], [None])


def _same_sample(c1, c2):
    a, b = c1.copy(), c2.copy()
    a.to_coeff()
    b.to_coeff()
    return (
        a.r == b.r
        and all(a.get_a_poly(i) == b.get_a_poly(i) for i in range(a.r))
        and a.get_b_poly() == b.get_b_poly()
    )


def _check_automorphism_sum(scheme, Rp, key, gens, radix, n_threads):
    ms = [Rp.random_element() for _ in gens]
    cts = [enc(scheme, Rp, m, key) for m in ms]
    for c in cts[::2]:
        c.to_NTT()
    domains = [c.repr for c in cts]
    ksks = [
        None
        if g == 1
        else scheme.gen_ksk_automorphism(key, key, g, gadget_params=GadgetParams(radix))
        for g in gens
    ]
    out = scheme.automorphism_sum(cts, gens, ksks, n_threads)
    assert [c.repr for c in cts] == domains
    assert out.repr == repr.coeff and out.lvl == cts[0].lvl and out.ring == cts[0].ring
    expected = sum(
        (m.automorphism(g) for m, g in zip(ms, gens, strict=True)),
        start=Polynomial(Rp).from_array([0] * Rp.N),
    )
    assert scheme.linear_decrypt(out, key).round_division(Rp) == expected
    return cts, ksks, out


@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
@pytest.mark.usefixtures("threads")
def test_automorphism_sum(ghs, radix):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [5, 1, 25, 2 * N - 1, 125, 1, 3]
    cts, ksks, out = _check_automorphism_sum(scheme, Rp, key, gens, radix, 1)
    # The key products are summed exactly before the single division, so the
    # result does not depend on how the terms are split between threads.
    for n_threads in (2, 3, 0):
        assert _same_sample(scheme.automorphism_sum(cts, gens, ksks, n_threads), out)


def test_automorphism_sum_mixes_digit_choices(ghs):
    # Each term uses its own key's digit choice, so keys with and without
    # centered digits can share one sum.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [5, 25, 125, 2 * N - 1]
    ms = [Rp.random_element() for _ in gens]
    cts = [enc(scheme, Rp, m, key) for m in ms]
    ksks = []
    for i, g in enumerate(gens):
        scheme.balanced = i % 2 == 0
        ksks.append(scheme.gen_ksk_automorphism(key, key, g))
    out = scheme.automorphism_sum(cts, gens, ksks)
    expected = sum(
        (m.automorphism(g) for m, g in zip(ms, gens, strict=True)),
        start=Polynomial(Rp).from_array([0] * Rp.N),
    )
    assert scheme.linear_decrypt(out, key).round_division(Rp) == expected


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
@pytest.mark.usefixtures("threads")
def test_automorphism_sum_module_rank(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    _check_automorphism_sum(scheme, Rp, key, [5, 1, 25], None, 0)


def test_automorphism_sum_without_a_key_switch_is_the_plain_sum(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    out = scheme.automorphism_sum(cts, [1, 1, 1], [None, None, None])
    assert _same_sample(out, cts[0] + cts[1] + cts[2])


def test_automorphism_sum_refusals(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(2)]
    ksk5 = scheme.gen_ksk_automorphism(key, key, 5)
    ksk25 = scheme.gen_ksk_automorphism(key, key, 25)
    with pytest.raises(ValueError, match="no key"):
        scheme.automorphism_sum(cts, [5, 25], [ksk5, None])
    # A key for another level is over another ring.
    with pytest.raises(ValueError, match="ring"):
        scheme.automorphism_sum(cts, [5, 25], [ksk5[0], ksk25[1]])
    lower = cts[1].copy().round_division(lvl=1)
    with pytest.raises(ValueError, match="share"):
        scheme.automorphism_sum([cts[0], lower], [5, 25], [ksk5, ksk25])


@pytest.mark.usefixtures("threads")
def test_automorphism_sum_batch(ghs):
    # Sums of different lengths, one without a key switch: each is the single
    # sum, however the terms and sums are split between threads.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [[5, 1, 25, 2 * N - 1, 125], [1], [25], [1, 3]]
    cts = [[enc(scheme, Rp, Rp.random_element(), key) for _ in row] for row in gens]
    cts[0][1].to_NTT()
    keys = {
        g: scheme.gen_ksk_automorphism(key, key, g)
        for g in {g for row in gens for g in row if g != 1}
    }
    ksks = [[keys.get(g) for g in row] for row in gens]
    expected = [
        scheme.automorphism_sum(c, g, k, 1)
        for c, g, k in zip(cts, gens, ksks, strict=True)
    ]
    for n_threads in (1, 2, 3, 0):
        outs = scheme.automorphism_sum_batch(cts, gens, ksks, n_threads)
        assert all(map(_same_sample, outs, expected))
    assert cts[0][1].repr == repr.ntt
    assert scheme.automorphism_sum_batch([], [], []) == []
    with pytest.raises(ValueError, match="at least one term"):
        scheme.automorphism_sum_batch([cts[0], []], [gens[0], []], [ksks[0], []])
    with pytest.raises(ValueError, match="one generator and one key"):
        scheme.automorphism_sum_batch(cts, gens[:3], ksks)


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
@pytest.mark.usefixtures("threads")
def test_hoisted_automorphism_batch(scheme_fixture, request):
    # The same samples as hoisting the ciphertexts one at a time, in the NTT
    # domain; a ciphertext may have no automorphism.
    _Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [[5, 25, 2 * N - 1], [], [25], [1, 5]]
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in gens]
    keys = {g: scheme.gen_ksk_automorphism(key, key, g) for g in (1, 5, 25, 2 * N - 1)}
    ksks = [[keys[g] for g in row] for row in gens]
    expected = [
        scheme.automorphisms(c, g, k) for c, g, k in zip(cts, gens, ksks, strict=True)
    ]
    cts[0].to_NTT()
    domains = [c.repr for c in cts]
    for n_threads in (1, 3, 0):
        outs = scheme.hoisted_automorphism_batch(cts, gens, ksks, n_threads)
        assert [len(row) for row in outs] == [3, 0, 1, 2]
        for row, reference in zip(outs, expected, strict=True):
            assert all(out.repr == repr.ntt for out in row)
            assert all(map(_same_sample, row, reference))
    assert [c.repr for c in cts] == domains
    radix = scheme.gen_ksk_automorphism(
        key, key, 25, gadget_params=GadgetParams(RADIX_LOG_BASE)
    )
    with pytest.raises(ValueError, match="gadget"):
        scheme.hoisted_automorphism_batch(cts[:1], [[5, 25]], [[keys[5], radix]])
    with pytest.raises(ValueError, match="one key per generator"):
        scheme.hoisted_automorphism_batch(cts[:1], [[5, 25]], [[keys[5]]])


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.usefixtures("threads")
def test_block_linear_combinations_match_the_whole_matrix(rank):
    ring = Ring(N, prime_size=[28, 45, 55], split_degree=1)
    scheme = MLWE_Scheme(ring, special_primes=0, module_rank=rank)
    key = MLWE_Key([_ternary(N) for _ in range(rank)], NOISE, scheme)
    small = RNSRing(N // 16, primes=list(ring.primes), split_degree=1)
    cts = [scheme.sample(ring.random_element(), key) for _ in range(5)]

    def block(rows, columns):
        entries = [
            [
                None if r == 0 < c == columns - 1 else small.random_element()
                for c in range(columns)
            ]
            for r in range(rows)
        ]
        return SubringMatrix(entries)

    blocks = [[block(4, 3), None, block(4, 1)], [None, block(1, 1), block(1, 1)]]
    whole = PlaintextMatrix(
        [
            [
                p if p is None else ring.embed_subring(p)
                for b, width in zip(row, (3, 1, 1), strict=True)
                for p in ([None] * width if b is None else b.rows[r])
            ]
            for row, height in zip(blocks, (4, 1), strict=True)
            for r in range(height)
        ]
    )
    expected = scheme.linear_combinations(cts, whole, 1)
    for n_threads in (1, 3, 0):
        outs = scheme.block_linear_combinations(cts, blocks, n_threads)
        assert all(map(_same_sample, outs, expected))
    set_generic_only(True)
    try:
        outs = scheme.block_linear_combinations(cts, blocks)
    finally:
        set_generic_only(False)
    assert all(map(_same_sample, outs, expected))
    with pytest.raises(ValueError, match="one ciphertext per column"):
        scheme.block_linear_combinations(cts[:4], blocks)
    with pytest.raises(ValueError, match="one height per row"):
        scheme.block_linear_combinations(cts, [*blocks, [None, None, None]])
    with pytest.raises(ValueError, match="one height per row"):
        scheme.block_linear_combinations(cts, [[block(4, 3), block(3, 2)]])
    too_close = RNSRing(N // 4, primes=list(ring.primes), split_degree=1)
    with pytest.raises(ValueError, match="dimension at most"):
        scheme.block_linear_combinations(
            cts[:1], [[SubringMatrix([[too_close.random_element()]])]]
        )


def _check_automorphism_mux(scheme, Rp, key, gens, bits, radix=None, lvl=0):
    m0 = Rp.random_element()
    c = enc(scheme, Rp, m0, key)
    if lvl:
        c.round_division(lvl=lvl)
    ksks = scheme.gen_automorphism_mux_keys(
        key, list(zip(gens, bits, strict=True)), lvl, GadgetParams(radix)
    )
    out = scheme.automorphism_mux(c, gens, ksks)
    assert out.repr == repr.coeff and out.lvl == c.lvl and out.ring == c.ring
    expected = sum(
        (m0.automorphism(g) for g, b in zip(gens, bits, strict=True) if b),
        start=Polynomial(Rp).from_array([0] * Rp.N),
    )
    assert scheme.linear_decrypt(out, key).round_division(Rp) == expected
    return c, ksks, out


@pytest.mark.parametrize("radix", [None, RADIX_LOG_BASE])
@pytest.mark.parametrize(
    "bits", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [1, 0, 1, 0]]
)
def test_automorphism_mux(ghs, radix, bits):
    # The sum of the automorphisms whose bits are set: one, none, or several.
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    _check_automorphism_mux(scheme, Rp, key, [5, 1, 25, 2 * N - 1], bits, radix)


def test_automorphism_mux_costs_an_automorphism_in_noise(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [25, 5, 1, 125]
    c, _ksks, out = _check_automorphism_mux(scheme, Rp, key, gens, [0, 1, 0, 0])
    alone = scheme.automorphism(c, 5, scheme.gen_ksk_automorphism(key, key, 5))
    assert (
        _log2_noise(scheme, out, c, 5, key) <= _log2_noise(scheme, alone, c, 5, key) + 2
    )


def test_automorphism_mux_at_a_level(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    _check_automorphism_mux(scheme, Rp, key, [1, 5, 25], [0, 0, 1], lvl=1)


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_automorphism_mux_module_rank(r, N_r):
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    _check_automorphism_mux(scheme, Rp, key, [5, 1, 25], [0, 0, 1])


@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_automorphism_mux_batch(ghs, n_threads):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    gens = [1, 5, 25]
    choices = [0, 2, 1, 2]
    ms = [Rp.random_element() for _ in choices]
    cts = [enc(scheme, Rp, m, key) for m in ms]
    flat = scheme.gen_automorphism_mux_keys(
        key, [(g, int(d == x)) for x in choices for d, g in enumerate(gens)], 0
    )
    ksks = [flat[i * 3 : i * 3 + 3] for i in range(len(choices))]
    # NTT-domain inputs are accepted and not modified.
    cts[0].to_NTT()
    outs = scheme.automorphism_mux_batch(cts, gens, ksks, n_threads)
    assert cts[0].repr == repr.ntt
    for m, x, out in zip(ms, choices, outs, strict=True):
        assert out.repr == repr.coeff
        expected = m.automorphism(gens[x])
        assert scheme.linear_decrypt(out, key).round_division(Rp) == expected
    # Each item runs on one worker, so the batch matches single calls, in
    # place or not.
    for c, keys, out in zip(cts, ksks, outs, strict=True):
        assert _same_sample(scheme.automorphism_mux(c, gens, keys), out)
    scheme.automorphism_mux_batch(cts, gens, ksks, n_threads, in_place=True)
    for c, out in zip(cts, outs, strict=True):
        assert _same_sample(c, out)


def test_automorphism_mux_keys_are_drawn_alike(ghs):
    # Keys with bit 0 are fresh, distinct samples, like the others.
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ksks = scheme.gen_automorphism_mux_keys(key, [(5, 0), (5, 1), (5, 0)], 0)
    samples = [x for k in ksks for component in k.mlwe for x in component]
    assert len({x.seed for x in samples}) == len(samples)
    digests = [_ksk_digests(k) for k in ksks]
    assert digests[0] != digests[1] != digests[2] != digests[0]
    with pytest.raises(ValueError, match="bit"):
        scheme.gen_automorphism_mux_keys(key, [(5, 2)], 0)


def test_automorphism_mux_refusals(ghs):
    _Rq, Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    c = enc(scheme, Rp, Rp.random_element(), key)
    (k0,) = scheme.gen_automorphism_mux_keys(key, [(5, 1)], 0)
    (k1,) = scheme.gen_automorphism_mux_keys(key, [(5, 1)], 1)
    (radix,) = scheme.gen_automorphism_mux_keys(
        key, [(25, 0)], 0, GadgetParams(RADIX_LOG_BASE)
    )
    with pytest.raises(ValueError, match="level"):
        scheme.automorphism_mux(c, [5], [k1])
    with pytest.raises(ValueError, match="gadget"):
        scheme.automorphism_mux(c, [5, 25], [k0, radix])
    # An automorphism key passes the body through: not a multiplexer key.
    with pytest.raises(ValueError, match="multiplexer"):
        scheme.automorphism_mux(c, [5], [scheme.gen_ksk_automorphism(key, key, 5, 0)])
    with pytest.raises(ValueError, match="generator"):
        scheme.automorphism_mux(c, [4], [k0])
    with pytest.raises(ValueError, match="one key per generator"):
        scheme.automorphism_mux(c, [5, 25], [k0])


@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_linear_combinations(bv, n_threads):
    # Plaintext coefficients scale the linear decryption exactly, so the
    # combination of the decryptions is the decryption of the combination.
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ring = scheme.rings[0]
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    small = [Polynomial(ring).from_array(_ternary(N)) for _ in range(5)]
    rows = [[small[0], None, small[1]], [small[2], small[3], small[4]]]
    outs = scheme.linear_combinations(cts, rows, n_threads)
    decryptions = [scheme.linear_decrypt(c, key) for c in cts]
    for row, out in zip(rows, outs, strict=True):
        expected = sum(
            (p * d for p, d in zip(row, decryptions, strict=True) if p is not None),
            start=Polynomial(ring).from_array([0] * N),
        )
        assert scheme.linear_decrypt(out, key) == expected


@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_linear_combinations_with_a_prepared_matrix(bv, n_threads):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ring = scheme.rings[0]
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    small = [Polynomial(ring).from_array(_ternary(N)) for _ in range(4)]
    rows = [[small[0], None, small[1]], [None, small[2], small[3]]]
    matrix = PlaintextMatrix(rows)
    assert all(p.repr == repr.ntt for p in small)
    expected = scheme.linear_combinations(cts, rows, n_threads)
    for _ in range(2):
        outs = scheme.linear_combinations(cts, matrix, n_threads)
        for out, exp in zip(outs, expected, strict=True):
            assert _same_sample(out, exp)
    with pytest.raises(ValueError, match="one coefficient per ciphertext"):
        scheme.linear_combinations(cts[:2], matrix)
    with pytest.raises(ValueError, match="one length"):
        PlaintextMatrix([[small[0]], [small[1], small[2]]])
    other = Polynomial(scheme.rings[1]).from_array(_ternary(N))
    with pytest.raises(ValueError, match="one ring"):
        PlaintextMatrix([[small[0], other]])


#: Rows of integer weights: negative, zero, the int64 extremes, a row whose
#: first term subtracts, and a row with no terms.
INTEGER_ROWS = [
    [3, -5, 0],
    [-1, 2, 7],
    [0, 0, 0],
    [2**63 - 1, -(2**63), 1],
    [0, -4, -4],
]


@pytest.mark.parametrize("domain", ["coeff", "ntt", "mixed"])
@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_integer_linear_combinations(bv, domain, n_threads):
    # Integer weights scale the linear decryption exactly, in either domain.
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ring = scheme.rings[0]
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    for k, c in enumerate(cts):
        if domain == "coeff" or (domain == "mixed" and k == 1):
            c.to_coeff()
        else:
            c.to_NTT()
    decryptions = [scheme.linear_decrypt(c.copy(), key) for c in cts]
    outs = scheme.linear_combinations(cts, IntegerMatrix(INTEGER_ROWS), n_threads)
    expected_repr = repr.coeff if domain == "coeff" else repr.ntt
    assert all(c.repr == expected_repr for c in cts)
    for row, out in zip(INTEGER_ROWS, outs, strict=True):
        assert out.repr == expected_repr
        expected = sum(
            (d * w for w, d in zip(row, decryptions, strict=True)),
            start=Polynomial(ring).from_array([0] * N),
        )
        assert scheme.linear_decrypt(out, key) == expected


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("domain", ["coeff", "ntt"])
def test_integer_linear_combinations_kernel_matches_the_generic_path(rank, domain):
    # One matrix kernel per component, or one pass per nonzero weight on the
    # generic path: the same words, over a ring with split rows of every word.
    Rq = Ring(N, prime_size=[45, 14, 29, 50], split_degree=2)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=rank)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    for c in cts:
        if domain == "coeff":
            c.to_coeff()
        else:
            c.to_NTT()
    matrix = IntegerMatrix(INTEGER_ROWS)
    fast = scheme.linear_combinations(cts, matrix)
    set_generic_only(True)
    try:
        generic = scheme.linear_combinations(cts, matrix)
    finally:
        set_generic_only(False)
    for a, b in zip(fast, generic, strict=True):
        assert a.repr == b.repr == cts[0].repr
        assert _same_sample(a, b)


def test_integer_matrix_from_a_buffer(bv):
    np = pytest.importorskip("numpy")
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    weights = np.array(INTEGER_ROWS, dtype=np.int64)
    from_buffer = scheme.linear_combinations(cts, IntegerMatrix(weights))
    from_rows = scheme.linear_combinations(cts, IntegerMatrix(INTEGER_ROWS))
    for a, b in zip(from_buffer, from_rows, strict=True):
        assert _same_sample(a, b)
    with pytest.raises(TypeError, match="C-contiguous"):
        IntegerMatrix(weights[:, ::2])
    with pytest.raises(TypeError, match="int64"):
        IntegerMatrix(weights.astype(np.int32))


def test_integer_matrix_refusals(bv):
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    with pytest.raises(ValueError, match="one length"):
        IntegerMatrix([[1, 2], [3]])
    with pytest.raises(ValueError, match="signed 64-bit"):
        IntegerMatrix([[2**63]])
    with pytest.raises(ValueError, match="at least one row"):
        IntegerMatrix([])
    with pytest.raises(ValueError, match="one weight per ciphertext"):
        scheme.linear_combinations(cts[:2], IntegerMatrix([[1, 2, 3]]))


@pytest.mark.parametrize("scheme_fixture", ["bv", "ghs"])
@pytest.mark.parametrize("n_threads", [1, 0])
@pytest.mark.usefixtures("threads")
def test_multiply_batch_divided_to_a_level(scheme_fixture, n_threads, request):
    # The fused call matches the two batch calls bit for bit: it only skips a
    # forward and inverse transform that cancel.
    _Rq, Rp, scheme = request.getfixturevalue(scheme_fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])
    cts = [
        enc(scheme, Rp, Polynomial(Rp).from_array(_ternary(N)), key) for _ in range(4)
    ]
    cts[1].to_NTT()
    # cts[0] appears twice, cts[2] and cts[3] once, in either domain.
    lhs, rhs = [cts[0], cts[0], cts[2]], [cts[1], cts[0], cts[3]]
    fused = scheme.multiply_batch(lhs, rhs, rlk, n_threads, lvl=1)
    assert all(c.repr == repr.ntt for c in cts)
    separate = scheme.round_division_batch(scheme.multiply_batch(lhs, rhs, rlk), 1)
    for f, s_ in zip(fused, separate, strict=True):
        assert f.lvl == 1 and f.ring == scheme.rings[1] and f.repr == repr.coeff
        assert ffi.cast("MLWE", f.obj).ring == scheme.rings[1].arith_ring
        assert _same_sample(f, s_)
    with pytest.raises(ValueError, match="key"):
        scheme.multiply_batch(lhs, rhs, None, lvl=1)


def test_gen_ksk_rejects_a_radix_larger_than_the_primes(bv):
    _Rq, _Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    with pytest.raises(ValueError, match="smallest prime"):
        scheme.gen_ksk(key, key, gadget_params=GadgetParams(64))


def test_special_primes_of_a_ring_that_is_not_the_first_of_its_base():
    # Prime indices are global to the (N, split_degree) base, so a ring built
    # after another one starts above index 0. The derived level chain has to
    # take its special primes from the full ring's mask; taking them from a
    # prime count gave the scheme a special ring equal to its level 0, which
    # silently downgrades every GHS key switch to BV.
    Ring(N, prime_size=[45, 45, 45, 50], split_degree=1)
    Rq = Ring(N, prime_size=[32, 32, 32, 32], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=2)

    assert scheme.special_primes == 1
    assert scheme.special_rings[0].mask == Rq.mask
    assert scheme.special_rings[0].ell == scheme.rings[0].ell + 1


def _scheme_over_a_populated_base(module_rank=1):
    """A GHS scheme whose ring is not the first built over its base.

    Its working primes' base indices do not ascend -- the first is new, the
    others were registered by an earlier ring -- and its special prime's index
    is below theirs. The gadget has to be laid out in the order the key switch
    walks the ciphertext's primes, which is neither ``ring.primes`` order nor
    base-index order over the whole key ring.
    """
    Ring(N, prime_size=[43, 43, 53], split_degree=1)
    Rq = Ring(N, prime_size=[37, 43, 43, 53], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=module_rank)
    work = scheme.rings[0].prime_indices
    special = set(scheme.special_rings[0].prime_indices) - set(work)
    assert work != sorted(work)
    assert min(special) < max(work)
    return Rq, Rq.quotient_ring(ell=1), scheme


@pytest.mark.parametrize("radix_log_base", [None, RADIX_LOG_BASE])
def test_keyswitch_over_a_populated_base(radix_log_base):
    _Rq, Rp, scheme = _scheme_over_a_populated_base()
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key2 = scheme.key_gen_sparse(N // 8, NOISE)
    ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(radix_log_base))

    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)
    for c in (c0, c0.round_division(lvl=1)):
        out = scheme.keyswitch(c, ksk)
        assert scheme.linear_decrypt(out, key2).round_division(Rp) == m0


@pytest.mark.parametrize("radix_log_base", [None, RADIX_LOG_BASE])
def test_multiplication_over_a_populated_base(radix_log_base):
    Rq, Rp, scheme = _scheme_over_a_populated_base()
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(
        key, [-(s_0 * s_0)], gadget_params=GadgetParams(radix_log_base)
    )

    m1 = Polynomial(Rp).from_array(_ternary(N))
    m2 = Polynomial(Rp).from_array(_ternary(N))
    c1 = enc(scheme, Rp, m1, key)
    c2 = enc(scheme, Rp, m2, key)

    m_out = scheme.linear_decrypt(c1 * c2, key).round_division(Rp)
    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


@pytest.mark.parametrize("radix_log_base", [None, RADIX_LOG_BASE])
def test_mgsw_external_product_over_a_populated_base(radix_log_base):
    _Rq, Rp, scheme = _scheme_over_a_populated_base()
    key = scheme.key_gen_sparse(N // 8, NOISE)
    mgsw_scheme = MGSW_Scheme(scheme, gadget_params=GadgetParams(radix_log_base))

    m1 = Rp.random_element()
    ct1 = enc(scheme, Rp, m1, key)

    ct_id = mgsw_scheme.encrypt(Polynomial(Rp).from_array([1] + [0] * (N - 1)), key)
    res = ct_id.external_product(ct1)
    assert scheme.linear_decrypt(res, key).round_division(Rp) == m1


# --- Key generation on several threads ---------------------------------------
#
# Every key is sampled through MLWE_Scheme.sample_scaled, which draws each
# sample from seeds of its own: the thread count changes who draws a sample,
# never what it holds.


def _digests(samples):
    """Every component of every sample by digest, so that two keys compare
    equal exactly when they hold the same samples."""
    return [
        [c.get_a_poly(j).get_hash() for j in range(c.r)] + [c.get_b_poly().get_hash()]
        for c in samples
    ]


def _ksk_digests(ksk):
    return _digests([c for component in ksk.mlwe if component for c in component])


def _every_key(scheme, n_threads):
    """One key of every kind, pinned, drawn on up to ``n_threads`` threads."""
    mgsw_scheme = MGSW_Scheme(scheme)
    one = Polynomial(scheme.rings[0]).from_array([1])
    with entropy.deterministic(0x7EAD5):
        key = scheme.key_gen_sparse(scheme.N * scheme.r // 8, NOISE)
        key2 = scheme.key_gen_sparse(scheme.N * scheme.r // 8, NOISE)
        ksk = scheme.gen_ksk(key2, key, lvl=0, n_threads=n_threads)
        rlk = scheme.gen_rlk(key, key, lvl=0, n_threads=n_threads)
        auts = scheme.gen_ksk_automorphism_set(
            key, key, [3, 5, 9], lvl=0, n_threads=n_threads
        )
        mgsw = mgsw_scheme.encrypt(one, key, n_threads=n_threads)
        constants = mgsw_scheme.encrypt_constants([1, -1, 0], key, n_threads=n_threads)
    return [
        _ksk_digests(ksk),
        _ksk_digests(rlk),
        *[_ksk_digests(aut) for aut in auts],
        _digests(mgsw.obj),
        *[_digests(c.obj) for c in constants],
    ]


@pytest.mark.parametrize("r, N_r", [(1, 256), (4, 64)])
@pytest.mark.usefixtures("threads")
def test_keygen_does_not_depend_on_the_thread_count(r, N_r):
    """Pinned, every key generator gives the same key on 1, 3 and 8 threads."""
    _Rq, _Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    keys = [_every_key(scheme, n_threads) for n_threads in (1, 3, 0)]
    assert keys[0] == keys[1] == keys[2]


@pytest.mark.parametrize("lvl", [0, 1])
@pytest.mark.usefixtures("threads")
def test_keygen_without_the_special_primes_does_not_depend_on_the_thread_count(
    ghs, lvl
):
    """Pinned, a ``hybrid=False`` key is the same on 1, 3 and 8 threads, and
    stays in the level's own ring on each."""
    _Rq, _Rp, scheme = ghs

    def bv_key(n_threads):
        with entropy.deterministic(0x7EAD5):
            key = scheme.key_gen_sparse(N // 8, NOISE)
            key2 = scheme.key_gen_sparse(N // 8, NOISE)
            ksk = scheme.gen_ksk(
                key2,
                key,
                lvl=lvl,
                gadget_params=GadgetParams(4),
                n_threads=n_threads,
                hybrid=False,
            )
        assert all(c.ring == scheme.rings[lvl] for c in ksk.mlwe[0])
        return _ksk_digests(ksk)

    keys = [bv_key(n_threads) for n_threads in (1, 3, 0)]
    assert keys[0] == keys[1] == keys[2]


@pytest.mark.parametrize("lvl", [None, 1, 2])
@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize(("n", "split_degree"), [(256, 1), (256, 4), (4096, 1)])
def test_multiply_plain_batch_matches_single_products(n, split_degree, r, lvl):
    """Products by plaintexts, divided or not, are the products one at a time,
    bit for bit, on 1, 3 and 32 threads, with inputs in both domains, repeated
    inputs, and a plaintext over a quotient ring."""
    Rq = Ring(n, prime_size=[45] * 4 + [50], split_degree=split_degree)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=r)
    ring = scheme.rings[0]
    key = scheme.key_gen(NOISE)
    Rp = Rq.quotient_ring(ell=1)
    a, b, c = (enc(scheme, Rp, Rp.random_element(), key) for _ in range(3))
    p, q = ring.random_element(), ring.random_element()
    small = scheme.rings[1].random_element()
    b.to_NTT()
    c.to_coeff()
    q.to_coeff()

    def inputs():
        a_, b_, c_ = (x.copy() for x in (a, b, c))
        p_, q_ = (x.copy() for x in (p, q))
        return [a_, b_, a_, c_, b_], [p_, q_, q_, small.copy(), p_]

    expected = []
    cts, plaintexts = inputs()
    for x, y in zip(cts, plaintexts, strict=True):
        product = x * y
        if lvl is not None:
            product.round_division(lvl=lvl)
        expected.append(product)
    for n_threads in (1, 3, 32):
        cts, plaintexts = inputs()
        got = scheme.multiply_plain_batch(cts, plaintexts, n_threads, lvl=lvl)
        for x, y in zip(got, expected, strict=True):
            assert (x.lvl, x.ring, x.repr) == (y.lvl, y.ring, y.repr)
        assert _digests(got) == _digests(expected)
        # The inputs hold the same values, now in the NTT domain.
        again = inputs()
        for x, y in zip(cts, again[0], strict=True):
            y.to_NTT()
            assert x.repr == repr.ntt
            assert _digests([x]) == _digests([y])
        assert plaintexts[:3] == again[1][:3]
    # A batch of one, on more threads than it has rows.
    cts, plaintexts = inputs()
    one = scheme.multiply_plain_batch(cts[1:2], plaintexts[1:2], 32, lvl=lvl)
    assert _digests(one) == _digests(expected[1:2])


def test_multiply_plain_batch_refusals():
    Rq = Ring(N, prime_size=[45] * 3 + [50], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=1)
    key = scheme.key_gen(NOISE)
    top, low = scheme.rings[0], scheme.rings[1]
    Rp = Rq.quotient_ring(ell=1)
    c = enc(scheme, Rp, Rp.random_element(), key)
    dropped = c.copy().mod_reduce(lvl=1)
    p = top.random_element()
    assert scheme.multiply_plain_batch([], []) == []
    with pytest.raises(ValueError, match="as many"):
        scheme.multiply_plain_batch([c], [p, p])
    with pytest.raises(ValueError, match="share one ring"):
        scheme.multiply_plain_batch([c, dropped], [p, p])
    with pytest.raises(ValueError, match="plaintext's ring"):
        scheme.multiply_plain_batch([dropped], [p])
    with pytest.raises(ValueError, match="level's ring"):
        scheme.multiply_plain_batch([dropped], [low.random_element()], lvl=0)


@pytest.mark.parametrize("radix", [None, 9])
@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.usefixtures("threads")
def test_single_operations_do_not_depend_on_the_thread_count(radix, r):
    """A key switch, an automorphism, a product, a division and hoisted
    automorphisms split over the primes give the same samples on 1, 3 and 8
    threads. N = 4096 is large enough for them to run in parallel."""
    n = 4096
    Rq = Ring(n, prime_size=[45] * 5 + [50], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=r)
    with entropy.deterministic(0x1A7E):
        key = scheme.key_gen_sparse(n * r // 8, NOISE)
        key2 = scheme.key_gen_sparse(n * r // 8, NOISE)
        ksk = scheme.gen_ksk(key2, key, gadget_params=GadgetParams(radix))
        auts = [
            scheme.gen_ksk_automorphism(key, key, g, gadget_params=GadgetParams(radix))
            for g in (5, 25)
        ]
        rlk = scheme.gen_rlk(key, key, gadget_params=GadgetParams(radix))
        c = enc(scheme, Rp, Rp.random_element(), key)

    def run(n_threads):
        out = [scheme.keyswitch(c.copy(), ksk, n_threads)]
        out.append(scheme.automorphism(c.copy(), 5, auts[0], n_threads))
        prod = scheme.multiply(c.copy(), c.copy(), rlk, n_threads)
        out.append(prod.copy())
        out.append(prod.round_division(lvl=1, n_threads=n_threads))
        with parallel.local_num_threads(n_threads):
            out += scheme.automorphisms(c.copy(), [5, 25], auts)
        for x in out:
            x.to_coeff()
        return _digests(out)

    runs = [run(n_threads) for n_threads in (1, 3, 0)]
    assert runs[0] == runs[1] == runs[2]
    m_out = scheme.linear_decrypt(scheme.keyswitch(c.copy(), ksk, 3), key2)
    assert m_out.round_division(Rp) == scheme.linear_decrypt(
        c.copy(), key
    ).round_division(Rp)


@pytest.mark.parametrize(
    "gadget", [GadgetParams(), GadgetParams(9), GadgetParams(primes_per_digit=2)]
)
@pytest.mark.parametrize("r", [1, 2])
def test_batches_do_not_depend_on_the_thread_count(gadget, r):
    """Batches of products (divided and not) and of automorphisms under
    different keys, inputs in both domains, give the same samples on 1, 3
    and 32 threads -- per sample, by rows, and with the digits split into
    groups -- and the same as one operation at a time."""
    n = 4096
    Rq = Ring(n, prime_size=[45] * 5 + [50, 50], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=2, module_rank=r)
    gens = [5, 25, 125]
    with entropy.deterministic(0xBA7C):
        key = scheme.key_gen_sparse(n * r // 8, NOISE)
        auts = [
            scheme.gen_ksk_automorphism(key, key, g, gadget_params=gadget) for g in gens
        ]
        rlk = scheme.gen_rlk(key, key, gadget_params=gadget)
        cs = [enc(scheme, Rp, Rp.random_element(), key) for _ in gens]
    cs[1].to_NTT()

    def run(n_threads):
        out = scheme.multiply_batch(
            [c.copy() for c in cs], [c.copy() for c in cs[::-1]], rlk, n_threads, lvl=1
        )
        out += scheme.multiply_batch(
            [cs[0].copy(), cs[1].copy()], [cs[2].copy(), cs[0].copy()], rlk, n_threads
        )
        out += scheme.automorphism_batch([c.copy() for c in cs], gens, auts, n_threads)
        for x in out:
            x.to_coeff()
        return _digests(out)

    parallel.set_num_threads(32)
    try:
        runs = [run(n_threads) for n_threads in (1, 3, 0)]
        single = [
            scheme.multiply(cs[0].copy(), cs[2].copy(), rlk).round_division(lvl=1),
            scheme.automorphism(cs[1].copy(), gens[1], auts[1]),
        ]
    finally:
        parallel.set_num_threads()
    assert runs[0] == runs[1] == runs[2]
    for x in single:
        x.to_coeff()
    assert _digests(single) == [runs[0][0], runs[0][6]]


@pytest.mark.parametrize("gadget", [GadgetParams(), GadgetParams(9)])
@pytest.mark.parametrize("r", [1, 2])
def test_relinearize_batch_is_relinearize(gadget, r):
    """A batch of extended products, inputs in both domains, relinearizes to
    the samples :meth:`relinearize` gives one at a time, on 1, 3 and 32
    threads -- per sample and by rows."""
    n = 4096
    Rq = Ring(n, prime_size=[45] * 5 + [50, 50], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=2, module_rank=r)
    with entropy.deterministic(0x2E11):
        key = scheme.key_gen_sparse(n * r // 8, NOISE)
        rlk = scheme.gen_rlk(key, key, gadget_params=gadget)
        cs = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    exts = [scheme.multiply(cs[i], cs[(i + 1) % 3], None) for i in range(3)]

    def inputs():
        copies = [x.copy() for x in exts]
        copies[1].to_coeff()
        return copies

    single = [scheme.relinearize(x, rlk) for x in inputs()]
    parallel.set_num_threads(32)
    try:
        runs = [
            scheme.relinearize_batch(inputs(), rlk, n_threads)
            for n_threads in (1, 3, 0)
        ]
    finally:
        parallel.set_num_threads()
    for out in runs[0]:
        assert out.r == r and not out.is_extended and out.repr == repr.coeff
    assert all(_digests(run) == _digests(single) for run in runs)


@pytest.mark.parametrize("lvl", [0, 1])
@pytest.mark.parametrize(
    "gadget", [GadgetParams(), GadgetParams(9), GadgetParams(primes_per_digit=2)]
)
@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.usefixtures("threads")
def test_keyswitch_batch_is_keyswitch(gadget, r, lvl):
    """A batch of key switches, inputs in both domains and one of them
    repeated, gives the samples :meth:`keyswitch` gives one at a time, on 1, 3
    and 32 threads -- per sample and by rows."""
    n = 4096
    Rq = Ring(n, prime_size=[45] * 4 + [50, 50], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=2, module_rank=r)
    key, other = (scheme.key_gen_sparse(n * r // 8, NOISE) for _ in range(2))
    ksk = scheme.gen_ksk(other, key, gadget_params=gadget)
    ms = [Rp.random_element() for _ in range(2)]
    a, b = (enc(scheme, Rp, m, key).mod_reduce(lvl=lvl) for m in ms)
    b.to_coeff()

    def inputs():
        x, y = a.copy(), b.copy()
        return [x, y, x]

    single = [scheme.keyswitch(x, ksk) for x in inputs()]
    for n_threads in (1, 3, 32):
        cts = inputs()
        batch = scheme.keyswitch_batch(cts, ksk, n_threads)
        assert _digests(batch) == _digests(single)
        assert all(x.repr == repr.coeff for x in (*cts, *batch))
        assert all((x.lvl, x.ring) == (lvl, scheme.rings[lvl]) for x in batch)
    if lvl == 0:
        for out, m in zip(batch, ms, strict=False):
            assert scheme.linear_decrypt(out, other).round_division(Rp) == m


@pytest.mark.parametrize("fixture", ["bv", "ghs"])
def test_keyswitch_batch_on_small_rings(fixture, request):
    """Below the ring size that splits work by rows, and with a key switch
    without special primes; and the refusals."""
    _Rq, Rp, scheme = request.getfixturevalue(fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ksk = scheme.gen_ksk(key, key)
    cs = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(3)]
    single = [scheme.keyswitch(x.copy(), ksk) for x in cs]
    assert _digests(scheme.keyswitch_batch(cs, ksk)) == _digests(single)
    assert scheme.keyswitch_batch([], ksk) == []
    with pytest.raises(ValueError, match="share one ring"):
        scheme.keyswitch_batch([cs[0], cs[1].copy().mod_reduce(lvl=1)], ksk)
    with pytest.raises(ValueError, match="one component per"):
        scheme.keyswitch_batch([scheme.multiply(cs[0], cs[1])], ksk)


@pytest.mark.parametrize("fixture", ["bv", "ghs"])
def test_relinearize_batch_on_small_rings(fixture, request):
    """Below the ring size that splits work by rows, and with a key switch
    without special primes, the batch is still :meth:`relinearize`, and it
    refuses what it cannot do."""
    _Rq, Rp, scheme = request.getfixturevalue(fixture)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    rlk = scheme.gen_rlk(key, key)
    cs = [enc(scheme, Rp, Rp.random_element(), key) for _ in range(2)]
    exts = [scheme.multiply(cs[0], cs[1], None), scheme.multiply(cs[1], cs[1], None)]
    single = [scheme.relinearize(x.copy(), rlk) for x in exts]
    batch = scheme.relinearize_batch([x.copy() for x in exts], rlk)
    assert _digests(batch) == _digests(single)
    assert scheme.relinearize_batch([], rlk) == []
    with pytest.raises(ValueError, match="distinct"):
        scheme.relinearize_batch([exts[0], exts[0]], rlk)
    with pytest.raises(ValueError, match="one component per"):
        scheme.relinearize_batch(cs, rlk)


@pytest.mark.parametrize("seeded", [False, True])
def test_sample_needs_every_prime_of_the_sample_in_the_message(seeded):
    """A message over more primes than the sample is encrypted; one over fewer,
    or over another degree, is refused."""
    Rq = Ring(N, prime_size=[45] * 3 + [50], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=1)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    value = [10**6, -(10**6)]
    for message_ring, lvl in ((Rq, 0), (scheme.rings[0], 0), (scheme.rings[0], 1)):
        c = scheme.sample(
            Polynomial(message_ring).from_array(value), key, lvl=lvl, seeded=seeded
        )
        assert c.get_b_poly().ring == scheme.rings[lvl]
        got = scheme.linear_decrypt(c, key).get_polynomial(signed=True)
        assert all(abs(g - v) < 1000 for g, v in zip(got, value, strict=False))
    other_degree = Ring(2 * N, prime_size=[45] * 3 + [50], split_degree=1)
    for message_ring in (scheme.rings[1], Rq.quotient_ring(ell=1), other_degree):
        message = Polynomial(message_ring).from_array(value)
        with pytest.raises(ValueError, match="every prime of the sample's"):
            scheme.sample(message, key, seeded=seeded)


@pytest.mark.parametrize("r, N_r", [(1, 256), *RANK_DIMS])
@pytest.mark.usefixtures("threads")
def test_sample_batch(r, N_r):
    """Each sample of a batch decrypts to its message at its level, has a mask
    seed of its own, and the batch does not depend on the thread count."""
    _Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    for lvl in (0, 1):
        ring = scheme.rings[lvl]
        delta = ring.modulus_ratio(Rp, return_pointer=True)
        ms = [Rp.random_element() for _ in range(5)]
        lifted = [m.scaled_lift(ring, delta=delta) for m in ms]
        cs = scheme.sample_batch(lifted, key, lvl)
        assert len({c.seed for c in cs}) == len(cs)
        for c, m in zip(cs, ms, strict=True):
            assert type(c) is MLWE and c.lvl == lvl and c.ring == ring and c.r == r
            assert c.repr == repr.ntt
            assert scheme.linear_decrypt(c, key).round_division(Rp) == m

    lifted = [m.scaled_lift(scheme.rings[0], delta=delta) for m in ms]

    def run(n_threads):
        with entropy.deterministic(0x5A3B):
            return _digests(scheme.sample_batch(lifted, key, 0, n_threads))

    assert run(1) == run(3) == run(0)
    assert scheme.sample_batch([], key) == []
    with pytest.raises(ValueError, match="key's ring"):
        scheme.sample_batch(lifted, key, 1)


def test_sample_batch_noise_matches_sample(ghs):
    """The noise of a batch sample has the spread of :meth:`sample`'s."""
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    zero = Polynomial(scheme.rings[0]).from_array([0] * N)

    def deviation(samples):
        noise = []
        for c in samples:
            phase = scheme.linear_decrypt(c, key)
            phase.to_coeff()
            noise += phase.get_polynomial(signed=True)
        return math.sqrt(sum(e * e for e in noise) / len(noise))

    batch = deviation(scheme.sample_batch([zero] * 16, key))
    single = deviation([scheme.sample(zero.copy(), key) for _ in range(16)])
    # 4096 draws each of sigma 3.2: both within a few percent of it.
    assert abs(batch - 3.2) < 0.3 and abs(single - 3.2) < 0.3


@pytest.mark.parametrize("r, N_r", [(1, 256), *RANK_DIMS])
@pytest.mark.usefixtures("threads")
def test_keys_drawn_on_several_threads_switch_keys(r, N_r):
    """Keys drawn on 8 threads key-switch, automorph and relinearize."""
    Rq, Rp, scheme = _rank_scheme(N_r, r, special_primes=1)
    key = _rank_key(scheme, N_r, r)
    key2 = _rank_key(scheme, N_r, r)
    m0 = Rp.random_element()
    c0 = enc(scheme, Rp, m0, key)

    ksk = scheme.gen_ksk(key2, key)
    assert (
        scheme.linear_decrypt(scheme.keyswitch(c0, ksk), key2).round_division(Rp) == m0
    )

    gens = [3, 5]
    for g, aut in zip(
        gens, scheme.gen_ksk_automorphism_set(key, key, gens), strict=True
    ):
        c_out = scheme.automorphism(c0, g, aut)
        assert scheme.linear_decrypt(c_out, key).round_division(Rp) == m0.automorphism(
            g
        )

    scheme.rlk = scheme.gen_rlk(key, key)
    m1 = Polynomial(Rp).from_array(_ternary(N_r))
    m2 = Polynomial(Rp).from_array(_ternary(N_r))
    c1, c2 = enc(scheme, Rp, m1, key), enc(scheme, Rp, m2, key)
    m_out = scheme.linear_decrypt(c1 * c2, key).round_division(Rp)
    assert _mul_error(Rq, Rp, scheme, m_out, m1, m2) < 1000


@pytest.mark.usefixtures("threads")
def test_mgsw_constants_scale_by_their_values(bv):
    """`encrypt_constants([v])` encrypts the constant polynomial v: its external
    product multiplies a ciphertext's message by v."""
    _Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m1 = Rp.random_element()
    ct1 = enc(scheme, Rp, m1, key)
    values = [1, 0, -1, 2]
    constants = MGSW_Scheme(scheme).encrypt_constants(values, key)
    for v, mgsw in zip(values, constants, strict=True):
        res = mgsw.external_product(ct1)
        expected = m1 * Polynomial(Rp).from_array([v])
        assert scheme.linear_decrypt(res, key).round_division(Rp) == expected


@pytest.mark.usefixtures("threads")
def test_key_samples_keep_the_seeds_of_their_masks(ghs):
    """Key samples carry their mask seeds, as `sample`'s do, so a key is
    written as seeds and bodies."""
    _Rq, _Rp, scheme = ghs
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ksk = scheme.gen_ksk(key, key, lvl=0)
    samples = [c for component in ksk.mlwe for c in component]
    seeds = [seed_still_holds(c) for c in samples]
    assert all(seed is not None for seed in seeds)
    assert len(set(seeds)) == len(seeds)


def test_sample_scaled_rejects_what_it_cannot_encrypt(bv):
    Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    one = Polynomial(Rq).from_array([1])
    with pytest.raises(ValueError, match="key's ring"):
        scheme.sample_scaled([Polynomial(Rp).from_array([1])], [[1, 1, 1]], key)
    with pytest.raises(ValueError, match="values per scalar"):
        scheme.sample_scaled([one], [[1, 1]], key)
    rank_two = MLWE_Scheme(Rq, special_primes=0, module_rank=2)
    with pytest.raises(ValueError, match="rank"):
        scheme.sample_scaled([one], [[1, 1, 1]], rank_two.key_gen_sparse(N // 8, NOISE))
    assert scheme.sample_scaled([one], [], key) == []


def test_sample_scaled_leaves_the_messages_alone(bv):
    """A message in coefficient form is encrypted as it is, not converted in
    place under a caller that may share it."""
    Rq, Rp, scheme = bv
    key = scheme.key_gen_sparse(N // 8, NOISE)
    m = Polynomial(Rq).from_array([1])
    m.to_coeff()
    delta = Rq.modulus_ratio(Rp)
    (c,) = scheme.sample_scaled([m], [[delta % p for p in Rq.primes]], key)
    assert m.repr == repr.coeff
    assert scheme.linear_decrypt(c, key).round_division(Rp) == Polynomial(
        Rp
    ).from_array([1])


def test_an_adopted_sample_must_match_its_ring_and_rank(bv):
    Rq, Rp, scheme = bv
    sample = MLWE(scheme)
    with pytest.raises(ValueError, match="does not live over"):
        MLWE(scheme, ring=Rp, obj=sample.obj)
    with pytest.raises(ValueError, match="does not live over"):
        MLWE(scheme, ring=Rq, rank=2, obj=sample.obj)


def test_linear_decrypt_refuses_a_sample_of_another_rank():
    # The key has one component per mask component; a wider sample would read
    # past it. Rank 2 is a rank-1 scheme's extended rank, so take 3.
    ring = Ring(256, prime_size=[45, 45], split_degree=1)
    scheme = MLWE_Scheme(ring, module_rank=1)
    key = scheme.key_gen_sparse(32, NOISE)
    c = scheme.sample(ring.random_element(), key)
    assert scheme.extended_rank == 2
    wide = MLWE.from_components(scheme, [c.get_a_poly(0)] * 3, c.get_b_poly(), lvl=0)
    with pytest.raises(ValueError, match="rank"):
        scheme.linear_decrypt(wide, key)


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("lvl", [0, 1])
def test_public_key_encryption_decrypts_under_the_secret_key(rank, lvl):
    """The public key's rows decrypt to zero under the secret key. A message
    encrypted with the public key decrypts to itself, and the sum of two
    such encryptions to the sum of the messages. Two encryptions of one
    message differ in mask and body."""
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, module_rank=rank)
    key = scheme.key_gen(NOISE)
    public_key = scheme.gen_public_key(key, lvl=lvl)
    assert isinstance(public_key, MLWE_PublicKey)
    assert len(public_key.rows) == rank
    assert (public_key.error_distribution, public_key.lvl) == (NOISE, lvl)
    ring = scheme.rings[lvl]
    zero = Polynomial(Rp).from_array([0])
    for row in public_key.rows:
        assert row.ring == ring
        assert row.r == rank
        assert scheme.linear_decrypt(row, key).round_division(Rp) == zero

    m0, m1 = Rp.random_element(), Rp.random_element()
    delta = ring.modulus_ratio(Rp, return_pointer=True)
    c0 = scheme.sample_under_public_key(m0.scaled_lift(ring, delta=delta), public_key)
    c1 = scheme.sample_under_public_key(m1.scaled_lift(ring, delta=delta), public_key)
    assert type(c0) is scheme.ciphertext_type
    assert (c0.ring, c0.r, c0.seed) == (ring, rank, None)
    assert scheme.linear_decrypt(c0, key).round_division(Rp) == m0
    assert scheme.linear_decrypt(c0 + c1, key).round_division(Rp) == m0 + m1
    again = scheme.sample_under_public_key(
        m0.scaled_lift(ring, delta=delta), public_key
    )
    assert again.get_b_poly() != c0.get_b_poly()
    assert again.get_a_poly(0) != c0.get_a_poly(0)


@pytest.mark.parametrize("rank", [1, 2])
def test_public_key_encryption_noise_has_the_expected_width(rank):
    """An encryption of zero decrypts to its noise, `<u, e> - <e_1, s> + e_2`.
    With ternary `u` and `s` and noise of width sigma, each coefficient has
    variance `sigma^2 (4 N r / 3 + 1)`. Over 8 encryptions the measured
    root mean square is within 10% of that, and no coefficient is beyond
    8 standard deviations."""
    sigma = 3.2
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    scheme = MLWE_Scheme(Rq, module_rank=rank)
    key = scheme.key_gen(DiscreteGaussian(sigma))
    public_key = scheme.gen_public_key(key)
    zero = Polynomial(Rq).from_array([0])
    noise = []
    for _ in range(8):
        c = scheme.sample_under_public_key(zero, public_key)
        noise += scheme.linear_decrypt(c, key).get_polynomial(signed=True)
    expected = sigma * math.sqrt(4 * N * rank / 3 + 1)
    measured = math.sqrt(sum(x * x for x in noise) / len(noise))
    assert 0.9 * expected < measured < 1.1 * expected
    assert max(abs(x) for x in noise) < 8 * expected


ERROR_DISTRIBUTIONS = [
    DiscreteGaussian(3.2),
    DiscreteGaussian(var=2.0),
    CenteredBinomial(21),
    CenteredBinomial(var=1),
    RoundedGaussian(3.2),
]


@pytest.mark.parametrize("law", ERROR_DISTRIBUTIONS, ids=str)
def test_encryption_noise_follows_the_key_error_distribution(law):
    """What a key's encryptions decrypt to, less the message, is distributed
    as its error distribution: one sample at a time, and in the batches key
    generation draws from seeds."""
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=2)
    key = scheme.key_gen(law)
    assert key.error_distribution == law
    zero = Polynomial(Rq).from_array([0])
    one_by_one, batched = [], []
    for _ in range(16):
        sample = scheme.sample(zero, key)
        one_by_one += scheme.linear_decrypt(sample, key).get_polynomial(signed=True)
        row = scheme.gen_public_key(key).rows[0]  # a sample of zero from a batch
        batched += scheme.linear_decrypt(row, key).get_polynomial(signed=True)
    for noise in (one_by_one, batched):
        assert chi_square_test(Counter(noise), law.probabilities()).p_value > 1e-9
    if law.bound is not None:
        assert max(abs(e) for e in one_by_one + batched) <= law.bound


def test_a_seeded_entropy_stream_makes_keys_and_encryptions_reproducible():
    """With the library's entropy stream seeded, key generation, key-switch
    keys, secret-key and public-key encryption give the same objects on
    every run; without a seed they do not."""
    Rq = Ring(N, prime_size=[45, 45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, special_primes=1, module_rank=2)
    message = Polynomial(Rp).from_array(list(range(N)))

    def run():
        key = scheme.key_gen(DiscreteGaussian(3.2), CenteredBinomial(2))
        sample = enc(scheme, Rp, message, key)
        public = scheme.gen_public_key(key)
        delta = scheme.rings[0].modulus_ratio(Rp, return_pointer=True)
        under_public = scheme.sample_under_public_key(
            message.scaled_lift(scheme.rings[0], delta=delta), public
        )
        ksk = scheme.gen_ksk(scheme.key_gen(NOISE), key, lvl=0)
        switching = cast("MLWE_Set", ksk).mlwe[0]
        assert switching is not None
        parts = [sample, under_public, public.rows[0], switching[0]]
        return key.key, [(c.get_a_poly(0), c.get_b_poly()) for c in parts]

    with entropy.deterministic(b"a seed for a whole run"):
        first = run()
    with entropy.deterministic(b"a seed for a whole run"):
        assert run() == first
    with entropy.deterministic(b"another seed"):
        assert run() != first
    assert run() != first


@pytest.mark.parametrize("sigma", [2.0**15, 1.3 * 2.0**30])
def test_encryption_noise_of_a_wide_discrete_gaussian(sigma):
    """A width past the table sampler's: the noise is drawn by rejection, one
    sample at a time and in key generation's batches, with the right width
    and within the distribution's bound."""
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    scheme = MLWE_Scheme(Rq, special_primes=0, module_rank=2)
    law = DiscreteGaussian(sigma)
    key = scheme.key_gen(law)
    zero = Polynomial(Rq).from_array([0])
    one_by_one, batched = [], []
    for _ in range(16):
        sample = scheme.sample(zero, key)
        one_by_one += scheme.linear_decrypt(sample, key).get_polynomial(signed=True)
        row = scheme.gen_public_key(key).rows[0]
        batched += scheme.linear_decrypt(row, key).get_polynomial(signed=True)
    for noise in (one_by_one, batched):
        assert max(abs(e) for e in noise) <= law.bound
        width = math.sqrt(float(mean_square(noise)))
        assert 0.95 * sigma < width < 1.05 * sigma
        # 64 classes of equal Gaussian mass.
        classes = Counter(
            min(63, int(64 * 0.5 * math.erfc(-(e / sigma) / math.sqrt(2))))
            for e in noise
        )
        uniform = dict.fromkeys(range(64), 1 / 64)
        assert chi_square_test(classes, uniform).p_value > 1e-9
    with pytest.raises(ValueError, match="64 bits"):
        scheme.key_gen(DiscreteGaussian(2.0**70))


@pytest.mark.parametrize("law", [CenteredBinomial(2), DiscreteGaussian(3.2)], ids=str)
def test_public_key_encryption_draws_from_the_key_error_distribution(law):
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, module_rank=2)
    key = scheme.key_gen(law, law)
    public_key = scheme.gen_public_key(key)
    assert public_key.error_distribution == law
    m = Rp.random_element()
    delta = Rq.modulus_ratio(Rp, return_pointer=True)
    c = scheme.sample_under_public_key(m.scaled_lift(Rq, delta=delta), public_key)
    assert scheme.linear_decrypt(c, key).round_division(Rp) == m
    # <u, e> - <e_1, s> + e_2 with ternary u: variance v (2 N r / 3 + N r v + 1)
    # for a secret and noise of variance v.
    zero = Polynomial(Rq).from_array([0])
    noise = []
    for _ in range(8):
        c = scheme.sample_under_public_key(zero, public_key)
        noise += scheme.linear_decrypt(c, key).get_polynomial(signed=True)
    v = float(law.variance)
    expected = math.sqrt(v * (2 * N * 2 / 3 + N * 2 * v + 1))
    assert 0.9 * expected < math.sqrt(float(mean_square(noise))) < 1.1 * expected


def test_public_key_encryption_with_chosen_distributions():
    """The weights and the noise of an encryption come from the distributions
    given. Each is measured on its own, by making the other term's factor in
    `<u, e> - <e_1, s> + e_2` known: a public key whose rows are `(0, 1)` and
    `(0, 0)` gives an encryption of zero with body `u_1 + e_2` and mask `e_1`."""
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    Rp = Rq.quotient_ring(ell=1)
    scheme = MLWE_Scheme(Rq, module_rank=2)
    key = scheme.key_gen(NOISE, CenteredBinomial(3))
    public_key = scheme.gen_public_key(key)
    weight_law, error_law = CenteredBinomial(3), CenteredBinomial(2)

    def encrypt(message, public_key, **distributions):
        return scheme.sample_under_public_key(message, public_key, **distributions)

    m = Rp.random_element()
    delta = Rq.modulus_ratio(Rp, return_pointer=True)
    c = encrypt(
        m.scaled_lift(Rq, delta=delta),
        public_key,
        weight_distribution=weight_law,
        error_distribution=error_law,
    )
    assert scheme.linear_decrypt(c, key).round_division(Rp) == m

    zero, one = (Polynomial(Rq).from_array([value]) for value in (0, 1))
    rows = [
        MLWE.from_components(scheme, [zero, zero], body, lvl=0) for body in (one, zero)
    ]
    for row in rows:
        row.to_NTT()
    known = MLWE_PublicKey(rows, NOISE, 0)
    masks, sums = [], []
    for _ in range(16):
        c = encrypt(
            zero, known, weight_distribution=weight_law, error_distribution=error_law
        )
        for i in range(2):
            masks += c.get_a_poly(i).get_polynomial(signed=True)
        sums += c.get_b_poly().get_polynomial(signed=True)
    assert chi_square_test(Counter(masks), error_law.probabilities()).p_value > 1e-9
    # A sum of centered binomials is one, of the sum of the parameters.
    law = CenteredBinomial(weight_law.eta + error_law.eta)
    assert chi_square_test(Counter(sums), law.probabilities()).p_value > 1e-9

    for name in ("weight_distribution", "error_distribution"):
        with pytest.raises(TypeError, match="stats distribution"):
            encrypt(zero, public_key, **{name: 3.2})


@pytest.mark.parametrize("law", [CenteredBinomial(3), DiscreteGaussian(3.2)], ids=str)
def test_lwe_noise_follows_the_key_error_distribution(law):
    ring = Ring(N, prime_size=[45], split_degree=1)
    key = LWE_Key(ring, secret_distribution=CenteredBinomial(1), error_distribution=law)
    assert set(key.get_s()) <= {-1, 0, 1}
    q, m = ring.primes[0], ring.primes[0] // 4
    noise = []
    for _ in range(2000):
        decrypted = LWE(ring=ring, m=[m], key=key).linear_decrypt(key)
        assert isinstance(decrypted, list) and len(decrypted) == 1
        noise.append((decrypted[0] - m + q // 2) % q - q // 2)
    assert max(abs(e) for e in noise) <= law.bound
    assert chi_square_test(Counter(noise), law.probabilities()).p_value > 1e-9


def test_public_key_encryption_rejects_a_message_or_key_of_another_shape():
    """A message over another level's ring, and a public key of another
    rank than the scheme's, are refused."""
    Rq = Ring(N, prime_size=[45, 45], split_degree=1)
    scheme = MLWE_Scheme(Rq, module_rank=2)
    public_key = scheme.gen_public_key(scheme.key_gen(NOISE))
    with pytest.raises(ValueError, match="public key's ring"):
        scheme.sample_under_public_key(scheme.rings[1].random_element(), public_key)
    other = MLWE_Scheme(Rq, module_rank=1)
    with pytest.raises(ValueError, match="rank"):
        other.sample_under_public_key(Rq.random_element(), public_key)
