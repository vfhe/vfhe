# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Characterization tests for the vfhe.fhe CKKS scheme over cffi.

Encode/decode, encrypt/decrypt, slot rotation, and ciphertext multiplication
(ciphertext*ciphertext with relinearization+rescale, and ciphertext*plaintext).
"""

import cmath
import math

import pytest
from vfhe.arith import Polynomial, Ring
from vfhe.arith.residue_selection import search_log_residues_minq0
from vfhe.crypto import entropy
from vfhe.fhe import CKKS_Ciphertext, CKKS_Scheme
from vfhe.mlwe import IntegerMatrix, MLWE_Key
from vfhe.stats import DiscreteGaussian
from vfhe.util import parallel
from vfhe.util.bindings import ffi

NOISE = DiscreteGaussian(3.2)

N = 256

# Module ranks above 1, paired with a ring dimension that keeps the lattice
# dimension N*r (and the runtime) in line with the rank-1 tests above.
RANK_DIMS = [(2, 128), (4, 64)]


def _subring(Rq, *indices):
    """Quotient ring of ``Rq`` keeping the primes at the given positions."""
    mask = 0
    for i in indices:
        mask |= 1 << Rq.prime_indices[i]
    return Rq.quotient_ring(mask=mask)


def rand_values(n):
    draw = [-2, -1, 0, 1, 2]
    return [complex(draw[entropy.below(5)], draw[entropy.below(5)]) for _ in range(n)]


@pytest.mark.parametrize("split_degree", [1, 2, 4])
def test_encode_decode(split_degree):
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=split_degree),
        scaling_factor=2**25,
        special_primes=1,
    )
    values = rand_values(N // 2)
    dec = scheme.decode(scheme.encode(values))
    assert all(abs(v - dv) < 1e-3 for v, dv in zip(values, dec, strict=False))


def test_integer_linear_combinations_keep_the_scaling_factor():
    scheme = CKKS_Scheme(Ring(N, 300, split_degree=1), scaling_factor=2**25)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    vectors = [rand_values(N // 2) for _ in range(3)]
    cts = [scheme.encrypt(scheme.encode(v), key) for v in vectors]
    rows = [[3, -2, 0], [0, 1, -1]]
    outs = scheme.linear_combinations(cts, IntegerMatrix(rows))
    for row, out in zip(rows, outs, strict=True):
        assert out.delta == cts[0].delta
        expected = [
            sum(w * v[k] for w, v in zip(row, vectors, strict=True))
            for k in range(N // 2)
        ]
        decoded = scheme.decode(scheme.decrypt(out, key))
        assert all(abs(e - d) < 0.05 for e, d in zip(expected, decoded, strict=True))
    with pytest.raises(ValueError, match="no scale"):
        scheme.linear_combinations(cts, IntegerMatrix(rows), scale=2.0)


@pytest.mark.parametrize("n", [1, 4, 32, N // 2])
def test_sparse_encoding(n):
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(n)
    pt = scheme.encode(values)
    # Repeated slots are a polynomial in X^(N/2n): every other coefficient is 0.
    step = N // (2 * n)
    coeffs = pt.get_polynomial(signed=True)
    assert all(c == 0 for k, c in enumerate(coeffs) if k % step)
    assert all(
        abs(v - d) < 1e-3
        for v, d in zip(values, scheme.decode(pt, slots=n), strict=True)
    )
    full = scheme.decode(pt)
    assert all(abs(full[i] - values[i % n]) < 1e-3 for i in range(N // 2))
    dec = scheme.decode(scheme.decrypt(scheme.encrypt(pt, key), key), slots=n)
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=True))
    with pytest.raises(ValueError, match="dividing"):
        scheme.encode(rand_values(3))
    with pytest.raises(ValueError, match="slots must divide"):
        scheme.decode(pt, slots=3)


def test_encode_batch_matches_encode():
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    ring = scheme.rings[1]
    batch = [rand_values(n) for n in (1, 4, N // 2, 32, N // 2)]
    parallel.set_num_threads(8)
    try:
        polys = scheme.encode_batch(batch, ring=ring, scale=2**20, n_threads=3)
    finally:
        parallel.set_num_threads()
    for values, poly in zip(batch, polys, strict=True):
        expected = scheme.encode(values, ring=ring, scale=2**20)
        assert poly.get_polynomial(signed=True) == expected.get_polynomial(signed=True)
    assert scheme.encode_batch([]) == []
    with pytest.raises(ValueError, match="dividing"):
        scheme.encode_batch([rand_values(4), rand_values(3)])
    with pytest.raises(NotImplementedError, match="str"):
        scheme.encode(["1"] * 4)  # pyright: ignore[reportArgumentType]


def test_encode_reads_complex_buffers():
    np = pytest.importorskip("numpy")
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    values = rand_values(N // 2)
    expected = scheme.encode(values).get_polynomial(signed=True)
    for buffer in (
        np.array(values),  # read in place
        np.repeat(np.array(values), 2)[::2],  # not contiguous: converted
    ):
        assert scheme.encode(buffer).get_polynomial(signed=True) == expected
    reals = [v.real for v in values]
    assert scheme.encode(np.array(reals)).get_polynomial(signed=True) == scheme.encode(
        reals
    ).get_polynomial(signed=True)


@pytest.mark.parametrize("split_degree", [1, 2, 4])
def test_encrypt_decrypt(split_degree):
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=split_degree),
        scaling_factor=2**25,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)
    poly = scheme.encode(values)
    ct = scheme.encrypt(poly, key)
    dec = scheme.decode(scheme.decrypt(ct, key))
    assert all(abs(v - dv) < 0.05 for v, dv in zip(values, dec, strict=False))


@pytest.mark.parametrize("k", [1, 3, 7])
def test_rotation(k):
    # Rotation is an automorphism followed by a GHS hybrid key-switch, so it
    # needs special primes (special_primes=1) to keep the noise decodable.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)
    ct = scheme.encrypt(scheme.encode(values), key)
    ksk = scheme.gen_rotation_key(key, k)
    dec_rot = scheme.decode(scheme.decrypt(scheme.rotate(ct, k, ksk), key))
    M = N // 2
    assert all(abs(dec_rot[i] - values[(i + k) % M]) < 0.05 for i in range(M))


def test_hoisted_rotations():
    # Several rotations of one ciphertext share its decomposition; CKKS
    # decode does not strip noise, so this also bounds what hoisting adds.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)
    ct = scheme.encrypt(scheme.encode(values), key)
    ks = [1, 3, 7, N // 2 - 1]
    gens = [pow(5, k, 2 * N) for k in ks]
    ksks = [scheme.gen_rotation_key(key, k) for k in ks]
    M = N // 2
    for k, out in zip(ks, scheme.automorphisms(ct, gens, ksks), strict=True):
        assert isinstance(out, CKKS_Ciphertext) and out.delta == ct.delta
        dec = scheme.decode(scheme.decrypt(out, key))
        assert all(abs(dec[i] - values[(i + k) % M]) < 0.05 for i in range(M))


def test_keyswitch_ghs():
    # Direct GHS key switching: re-encrypt a ciphertext under a fresh key. Unlike
    # the MLWE-level test, CKKS decode does not strip noise, so this only works
    # with the special-prime (GHS) hybrid key-switch.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    key_in = scheme.key_gen_sparse(N // 8, NOISE)
    key_out = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)
    ct = scheme.encrypt(scheme.encode(values), key_in)

    ksk = scheme.gen_ksk(key_out, key_in)
    ct_switched = scheme.keyswitch(ct, ksk)

    dec = scheme.decode(scheme.decrypt(ct_switched, key_out))
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=False))


@pytest.mark.parametrize("special_primes", [0, 1])
def test_ciphertext_multiplication(special_primes):
    # Relinearization is a GHS hybrid key-switch. BV (special_primes=0) also
    # works here because the CKKS product is immediately rescaled, which divides
    # out the relinearization noise.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1),
        scaling_factor=2**49,
        special_primes=special_primes,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])

    v1 = [complex(0.5, 0.5) if i == 0 else 0 for i in range(N // 2)]
    v2 = [complex(0.4, -0.4) if i == 0 else 0 for i in range(N // 2)]
    c1 = scheme.encrypt(scheme.encode(v1), key)
    c2 = scheme.encrypt(scheme.encode(v2), key)

    c_mul = c1 * c2
    dec = scheme.decode(scheme.decrypt(c_mul, key), scaling_factor=c_mul.delta)
    expected = [a * b for a, b in zip(v1, v2, strict=False)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=False))


def test_ciphertext_plaintext_multiplication():
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**49, special_primes=0
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)

    v1 = [complex(0.5, 0.5) if i == 0 else 0 for i in range(N // 2)]
    v2 = [complex(0.4, -0.4) if i == 0 else 0 for i in range(N // 2)]
    poly2 = scheme.encode(v2)
    c1 = scheme.encrypt(scheme.encode(v1), key)

    c_mul = c1 * poly2
    dec = scheme.decode(scheme.decrypt(c_mul, key), scaling_factor=c_mul.delta)
    expected = [a * b for a, b in zip(v1, v2, strict=False)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=False))


def test_encode_at_a_ring_and_scale():
    # Plaintexts for a ciphertext further down the chain are encoded in that
    # ciphertext's ring, at whatever scale the computation calls for.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**40, special_primes=0
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    v, w = rand_values(N // 2), rand_values(N // 2)
    ring = scheme.rings[1]
    pt = scheme.encode(w, ring=ring, scale=2**30)
    assert pt.ring == ring and pt.rns_mask == ring.mask
    assert all(
        abs(a - b) < 1e-6
        for a, b in zip(w, scheme.decode(pt, scaling_factor=2**30), strict=True)
    )
    ct = scheme.sample(scheme.encode(v, ring=ring), key, lvl=1)
    assert isinstance(ct, CKKS_Ciphertext)
    prod = scheme.multiply_plain(ct, pt, scale=2**30)
    assert prod.lvl == 1 and prod.delta == 2**40 * 2**30
    dec = scheme.decode(scheme.decrypt(prod, key), scaling_factor=prod.delta)
    assert all(abs(a * b - d) < 0.05 for a, b, d in zip(v, w, dec, strict=True))


def test_plaintext_products_summed_before_one_rescale():
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**49, special_primes=0
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    v, w, u = (rand_values(N // 2) for _ in range(3))
    ct = scheme.encrypt(scheme.encode(v), key)

    # An unscaled plaintext leaves the ciphertext's scale where it was.
    one = scheme.multiply_plain(ct, scheme.encode([1] * (N // 2), scale=1), scale=1)
    assert one.delta == ct.delta and one.lvl == ct.lvl
    dec = scheme.decode(scheme.decrypt(one, key), scaling_factor=one.delta)
    assert all(abs(a - d) < 0.05 for a, d in zip(v, dec, strict=True))

    acc = scheme.multiply_plain(ct, scheme.encode(w))
    acc += scheme.multiply_plain(ct, scheme.encode(u))
    acc = scheme.rescale(acc)
    assert acc.lvl == 1
    dec = scheme.decode(scheme.decrypt(acc, key), scaling_factor=acc.delta)
    expected = [a * (b + c) for a, b, c in zip(v, w, u, strict=True)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=True))


def test_rational_rescale_shared_primes():
    # Level 0 = primes {0,1,2}, level 1 = primes {0,1,3}: level 1 is NOT a
    # quotient of level 0 (they diverge in the third prime), so a plain rescale
    # cannot bridge them. rational_rescale lifts to the union ring {0,1,2,3} and
    # rounds away the level-0-only prime. The scheme is built from an explicit
    # per-level ring chain (index 4 is the special prime).
    Rq = Ring(N, split_degree=1, prime_size=[50, 50, 50, 30, 50])
    rings = [_subring(Rq, 0, 1, 2), _subring(Rq, 0, 1, 3)]
    special_rings = [_subring(Rq, 0, 1, 2, 4), _subring(Rq, 0, 1, 3, 4)]
    scheme = CKKS_Scheme(
        rings,
        scaling_factor=2**50,
        special_primes=1,
        special_rings=special_rings,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)

    ct = scheme.encrypt(scheme.encode(values), key)
    assert ct.lvl == 0

    rescaled = scheme.rational_rescale(ct)
    assert rescaled.lvl == 1

    dec = scheme.decode(scheme.decrypt(rescaled, key), scaling_factor=rescaled.delta)
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=False))


def test_rational_rescale_disjoint_primes():
    # Level 0 = primes {2,3}, level 1 = primes {0,1}: the two levels share no
    # primes, so the union ring holds all four and rational_rescale divides out
    # both level-0 primes at once (index 4 is the special prime).
    Rq = Ring(N, split_degree=1, prime_size=[40, 40, 51, 58, 50])
    rings = [_subring(Rq, 2, 3), _subring(Rq, 0, 1), _subring(Rq, 2)]
    special_rings = [_subring(Rq, 2, 3, 4), _subring(Rq, 0, 1, 4), _subring(Rq, 2, 4)]
    scheme = CKKS_Scheme(
        rings,
        scaling_factor=2**50,
        special_primes=1,
        special_rings=special_rings,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)

    ct = scheme.encrypt(scheme.encode(values), key)
    assert ct.lvl == 0

    rescaled = scheme.rational_rescale(ct)
    assert rescaled.lvl == 1

    dec = scheme.decode(scheme.decrypt(rescaled, key), scaling_factor=rescaled.delta)
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=False))


def _rescale_chain(chain):
    """A scheme without special primes over the two-level chain ``chain``."""
    if chain == "nested_one_prime":
        rings = Ring(N, split_degree=1, prime_size=[50, 45, 45])
    elif chain == "nested_non_last_primes":
        Rq = Ring(N, split_degree=1, prime_size=[45, 46, 47, 48])
        rings = [_subring(Rq, 0, 1, 2, 3), _subring(Rq, 1, 3)]
    elif chain == "shared_primes":
        Rq = Ring(N, split_degree=1, prime_size=[50, 50, 45, 42])
        rings = [_subring(Rq, 0, 1, 2), _subring(Rq, 0, 1, 3)]
    else:
        Rq = Ring(N, split_degree=1, prime_size=[48, 48, 44])
        rings = [_subring(Rq, 0, 1), _subring(Rq, 2)]
    return CKKS_Scheme(rings, scaling_factor=2**40, special_primes=0)


def _rounded_rescale(coeffs, ring, next_ring):
    """``round(P_l * c / q_drop)`` of each coefficient, centered mod ``q_{l+1}``."""
    gained = math.prod(p for p in next_ring.primes if p not in ring.primes)
    dropped = math.prod(p for p in ring.primes if p not in next_ring.primes)
    q_next = math.prod(next_ring.primes)
    out = []
    for c in coeffs:
        x = gained * c
        r = x % dropped
        if r > dropped // 2:
            r -= dropped
        assert 2 * abs(r) <= dropped - 1
        v = ((x - r) // dropped) % q_next
        out.append(v - q_next if v > q_next // 2 else v)
    return out


def _components(ct):
    return [
        ct.get_a_poly(0).get_polynomial(signed=True),
        ct.get_b_poly().get_polynomial(signed=True),
    ]


@pytest.mark.parametrize(
    ("chain", "nested"),
    [
        ("nested_one_prime", True),
        ("nested_non_last_primes", True),
        ("shared_primes", False),
        ("disjoint_primes", False),
    ],
)
def test_rescale_rounds_each_component_to_the_nearest_integer(chain, nested):
    scheme = _rescale_chain(chain)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ct = scheme.encrypt(scheme.encode(rand_values(N // 2)), key)
    ring, next_ring = ct.ring, scheme.rings[1]
    assert next_ring.is_quotient_ring(ring) == nested
    expected = [_rounded_rescale(c, ring, next_ring) for c in _components(ct)]
    rescaled = scheme.rescale(ct)
    assert rescaled.lvl == 1 and rescaled.ring.primes == next_ring.primes
    assert _components(rescaled) == expected


def test_rational_rescale_batch_rounds_each_component_to_the_nearest_integer():
    scheme = _rescale_chain("disjoint_primes")
    key = scheme.key_gen_sparse(N // 8, NOISE)
    cts = [scheme.encrypt(scheme.encode(rand_values(N // 2)), key) for _ in range(2)]
    ring, next_ring = cts[0].ring, scheme.rings[1]
    expected = [
        [_rounded_rescale(c, ring, next_ring) for c in _components(ct)] for ct in cts
    ]
    rescaled = scheme.rational_rescale_batch(cts)
    assert [_components(ct) for ct in rescaled] == expected


def test_rational_rescale_from_residue_selection():
    # Derive the RNS prime chain from a target scaling-factor chain, then rescale
    # once through the selected residues (no special prime here, so no
    # special_rings are needed).
    log_scaling_factor_chain = [29, 29, 29]
    log_top_residues, residue_indices_chain = search_log_residues_minq0(
        log_scaling_factor_chain=log_scaling_factor_chain,
        logr_min=40,
        logr_max=64,
        max_modulus=200,
    )
    Rq = Ring(N, split_degree=1, prime_size=log_top_residues)
    rings = [_subring(Rq, *indices) for indices in residue_indices_chain]
    scheme = CKKS_Scheme(
        rings,
        scaling_factor=2 ** (log_scaling_factor_chain[0] + log_scaling_factor_chain[1]),
        special_primes=0,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = rand_values(N // 2)

    ct = scheme.encrypt(scheme.encode(values), key)
    assert ct.lvl == 0

    rescaled = scheme.rational_rescale(ct)
    assert rescaled.lvl == 1

    dec = scheme.decode(scheme.decrypt(rescaled, key), scaling_factor=rescaled.delta)
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=False))


def test_multiplication_with_rational_rescale():
    # Mix multiplication and rational rescaling: a non-nested level chain (from
    # residue selection) makes every ciphertext product's rescale a *rational*
    # rescale (see CKKS_Scheme.rescale routing). We evaluate (v0*v1)*(v2*v3) --
    # multiplication depth 2, consuming two levels. Relinearization uses a
    # special prime (GHS); at this scale (2**29) the BV variant's relin noise
    # would swamp the signal.
    log_top_residues, residue_indices_chain = search_log_residues_minq0(
        log_scaling_factor_chain=[29, 29, 29],
        logr_min=40,
        logr_max=64,
        max_modulus=200,
    )
    # Append one special prime (last index) for the GHS hybrid key-switch.
    Rq = Ring(N, split_degree=1, prime_size=[*log_top_residues, 50])
    special_index = len(log_top_residues)
    rings = [_subring(Rq, *indices) for indices in residue_indices_chain]
    special_rings = [
        _subring(Rq, *indices, special_index) for indices in residue_indices_chain
    ]
    scheme = CKKS_Scheme(
        rings,
        scaling_factor=2**29,
        special_primes=1,
        special_rings=special_rings,
    )
    # Consecutive levels are non-nested, so each rescale is a rational rescale.
    assert not rings[1].is_quotient_ring(rings[0])
    assert not rings[2].is_quotient_ring(rings[1])

    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])

    v = [rand_values(N // 2) for _ in range(4)]
    c = [scheme.encrypt(scheme.encode(vi), key) for vi in v]

    prod01 = c[0] * c[1]  # level 0 -> 1, rational rescale
    prod23 = c[2] * c[3]  # level 0 -> 1, rational rescale
    assert prod01.lvl == 1 and prod23.lvl == 1

    result = prod01 * prod23  # level 1 -> 2, rational rescale
    assert result.lvl == 2

    dec = scheme.decode(scheme.decrypt(result, key), scaling_factor=result.delta)
    expected = [a * b * cc * d for a, b, cc, d in zip(*v, strict=False)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=False))


def test_operations_preserve_ciphertext_type():
    # Operations CKKS does not override (automorphism/rotation, key-switching,
    # copy, add, sub) must hand back a CKKS_Ciphertext carrying the *actual*
    # scaling factor of their input, not a plain MLWE and not a ciphertext reset
    # to scheme.scaling_factor. They allocate through MLWE.new_like, which keeps
    # the concrete class and copies subclass metadata (delta) over.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**25, special_primes=1
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    key_out = scheme.key_gen_sparse(N // 8, NOISE)
    poly = scheme.encode(rand_values(N // 2))
    ct = scheme.encrypt(poly, key)
    # Sentinel: a ciphertext that has been rescaled no longer sits at the
    # scheme's scaling factor, so derived ciphertexts must inherit this value.
    ct.delta = 12345.0

    derived = {
        "copy": ct.copy(),
        "add": ct + ct,
        "sub": ct - ct,
        "automorphism": scheme.automorphism(
            ct, 5, scheme.gen_ksk_automorphism(key, key, 5)
        ),
        "rotate": scheme.rotate(ct, 1, scheme.gen_rotation_key(key, 1)),
        "keyswitch": scheme.keyswitch(ct, scheme.gen_ksk(key_out, key)),
    }
    for name, out in derived.items():
        assert isinstance(out, CKKS_Ciphertext), f"{name} returned {type(out).__name__}"
        assert out.delta == ct.delta, f"{name} lost delta"

    # A freshly sampled ciphertext has no source to inherit from: it takes the
    # scheme's scaling factor, but is still a CKKS_Ciphertext.
    fresh = scheme.sample(poly, key)
    assert isinstance(fresh, CKKS_Ciphertext)
    assert fresh.delta == scheme.scaling_factor


def _rank_scheme(N_r, r, scaling_factor):
    """CKKS scheme of module rank ``r`` over a ring of dimension ``N_r``."""
    return CKKS_Scheme(
        Ring(N_r, 300, split_degree=1),
        scaling_factor=scaling_factor,
        module_rank=r,
        special_primes=1,
    )


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_encrypt_decrypt_module_rank(r, N_r):
    scheme = _rank_scheme(N_r, r, 2**25)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    values = rand_values(N_r // 2)
    ct = scheme.encrypt(scheme.encode(values), key)
    assert ct.r == r
    dec = scheme.decode(scheme.decrypt(ct, key))
    assert all(abs(v - d) < 0.05 for v, d in zip(values, dec, strict=False))


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_rotation_module_rank(r, N_r):
    # The automorphism permutes all r "a" components plus b, then key-switches
    # with an r-component rotation key.
    k = 1
    scheme = _rank_scheme(N_r, r, 2**25)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    values = rand_values(N_r // 2)
    ct = scheme.encrypt(scheme.encode(values), key)
    ksk = scheme.gen_rotation_key(key, k)
    dec_rot = scheme.decode(scheme.decrypt(scheme.rotate(ct, k, ksk), key))
    M = N_r // 2
    assert all(abs(dec_rot[i] - values[(i + k) % M]) < 0.05 for i in range(M))


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_ciphertext_plaintext_multiplication_module_rank(r, N_r):
    scheme = _rank_scheme(N_r, r, 2**49)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    v1 = [complex(0.5, 0.5) if i == 0 else 0 for i in range(N_r // 2)]
    v2 = [complex(0.4, -0.4) if i == 0 else 0 for i in range(N_r // 2)]
    c1 = scheme.encrypt(scheme.encode(v1), key)

    c_mul = c1 * scheme.encode(v2)
    dec = scheme.decode(scheme.decrypt(c_mul, key), scaling_factor=c_mul.delta)
    expected = [a * b for a, b in zip(v1, v2, strict=False)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=False))


@pytest.mark.parametrize("r, N_r", RANK_DIMS)
def test_ciphertext_multiplication_module_rank(r, N_r):
    scheme = _rank_scheme(N_r, r, 2**49)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    # One relinearization key per quadratic pair -(s_i*s_j), i <= j.
    scheme.rlk = scheme.gen_rlk(key, key)

    v1 = [complex(0.5, 0.5) if i == 0 else 0 for i in range(N_r // 2)]
    v2 = [complex(0.4, -0.4) if i == 0 else 0 for i in range(N_r // 2)]
    c1 = scheme.encrypt(scheme.encode(v1), key)
    c2 = scheme.encrypt(scheme.encode(v2), key)

    c_mul = c1 * c2
    dec = scheme.decode(scheme.decrypt(c_mul, key), scaling_factor=c_mul.delta)
    expected = [a * b for a, b in zip(v1, v2, strict=False)]
    assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=False))


@pytest.fixture
def threads():
    """Lets the test's parallel calls use up to 8 threads (vfhe defaults to 1)."""
    parallel.set_num_threads(8)
    yield
    parallel.set_num_threads()


def _product_scheme(n_levels, n=N):
    scheme = CKKS_Scheme(
        Ring(n, prime_size=[60] + [40] * n_levels + [60], split_degree=1),
        scaling_factor=2**40,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(n // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])
    return scheme, key


def _unit_values(n):
    # On the unit circle, so a product of many stays the same size.
    return [
        cmath.exp(2j * cmath.pi * entropy.below(1 << 20) / (1 << 20)) for _ in range(n)
    ]


def _check_product(scheme, key, n_factors, n_threads=0):
    values = [_unit_values(scheme.N // 2) for _ in range(n_factors)]
    cts = [scheme.encrypt(scheme.encode(v), key) for v in values]
    out = scheme.product(cts, n_threads)
    assert out.lvl == (n_factors - 1).bit_length()
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    expected = [math.prod(v[i] for v in values) for i in range(scheme.N // 2)]
    assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))


@pytest.mark.parametrize("n_factors", [1, 2, 3, 4, 5, 6, 7, 8])
def test_product_of_ciphertexts(n_factors):
    scheme, key = _product_scheme(3)
    _check_product(scheme, key, n_factors)


@pytest.mark.usefixtures("threads")
def test_product_on_several_threads():
    scheme, key = _product_scheme(3, n=256)
    for n_threads in (2, 8, 0):
        _check_product(scheme, key, 8, n_threads)


def test_product_refusals():
    scheme, key = _product_scheme(2)
    ct = scheme.encrypt(scheme.encode(_unit_values(N // 2)), key)
    with pytest.raises(ValueError, match="levels"):
        scheme.product([ct] * 8)
    scheme.rlk = None
    with pytest.raises(ValueError, match="rlk"):
        scheme.product([ct, ct])


@pytest.mark.parametrize("fused", [False, True])
def test_multiply_plain_batch(fused):
    scheme, key = _product_scheme(1)
    xs, ws = ([_unit_values(N // 2) for _ in range(3)] for _ in range(2))
    cts = [scheme.encrypt(scheme.encode(x), key) for x in xs]
    scale = 2.0**30
    plaintexts = scheme.encode_batch(ws, scale=scale)
    if fused:
        outs = scheme.multiply_plain_batch(cts, plaintexts, lvl=1, scale=scale)
    else:
        outs = scheme.rescale_batch(
            scheme.multiply_plain_batch(cts, plaintexts, scale=scale)
        )
    for out, c, p, x, w in zip(outs, cts, plaintexts, xs, ws, strict=True):
        single = scheme.rescale(scheme.multiply_plain(c, p, scale=scale))
        assert (out.lvl, out.delta) == (single.lvl, single.delta)
        dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
        expected = [a * b for a, b in zip(x, w, strict=True)]
        assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))


@pytest.mark.parametrize("fused", [False, True])
def test_multiply_batch_with_a_shared_operand(fused):
    scheme, key = _product_scheme(1)
    x, y = (_unit_values(N // 2) for _ in range(2))
    cx, cy = (scheme.encrypt(scheme.encode(v), key) for v in (x, y))
    if fused:
        outs = scheme.multiply_batch([cx, cx], [cx, cy], scheme.rlk, lvl=1)
    else:
        outs = scheme.rescale_batch(
            scheme.multiply_batch([cx, cx], [cx, cy], scheme.rlk)
        )
    dropped = scheme.rings[0].primes[-1]
    for out, expected in zip(
        outs,
        ([a * a for a in x], [a * b for a, b in zip(x, y, strict=True)]),
        strict=True,
    ):
        assert out.lvl == 1
        assert out.delta == cx.delta * cx.delta / dropped
        dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
        assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))


def test_product_over_a_rational_rescale_chain():
    log_top_residues, residue_indices_chain = search_log_residues_minq0(
        log_scaling_factor_chain=[29, 29, 29],
        logr_min=40,
        logr_max=64,
        max_modulus=200,
    )
    Rq = Ring(N, split_degree=1, prime_size=[*log_top_residues, 50])
    special_index = len(log_top_residues)
    rings = [_subring(Rq, *indices) for indices in residue_indices_chain]
    special_rings = [
        _subring(Rq, *indices, special_index) for indices in residue_indices_chain
    ]
    scheme = CKKS_Scheme(
        rings, scaling_factor=2**29, special_primes=1, special_rings=special_rings
    )
    assert not rings[1].is_quotient_ring(rings[0])
    key = scheme.key_gen_sparse(N // 8, NOISE)
    s_0 = key.poly[0]
    scheme.rlk = scheme.gen_rlk(key, [-(s_0 * s_0)])
    _check_product(scheme, key, 4)
    # An odd factor would have to drop a level, and these levels do not nest.
    ct = scheme.encrypt(scheme.encode(_unit_values(N // 2)), key)
    with pytest.raises(ValueError, match="nested"):
        scheme.product([ct, ct, ct])


def test_multiply_carries_the_product_of_the_scales():
    scheme, key = _product_scheme(1)
    x, y = (_unit_values(N // 2) for _ in range(2))
    # Unequal scales, so a delta taken from one operand would show.
    cx = scheme.encrypt(scheme.encode(x), key)
    cy = scheme.encrypt(scheme.encode(y, scale=2**39), key)
    cy.delta = 2.0**39
    out = scheme.multiply(cx, cy, scheme.rlk)
    assert out.delta == 2.0**79
    out = scheme.rescale(out)
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    expected = [a * b for a, b in zip(x, y, strict=True)]
    assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))


@pytest.mark.parametrize("ntt", [False, True])
def test_mod_reduce_drops_a_level_and_keeps_the_value(ntt):
    scheme, key = _product_scheme(2)
    x, y = (_unit_values(N // 2) for _ in range(2))
    cx = scheme.encrypt(scheme.encode(x), key)
    if ntt:
        cx.to_NTT()
    else:
        cx.to_coeff()
    assert cx.mod_reduce(lvl=1) is cx
    assert cx.lvl == 1 and cx.ring == scheme.rings[1] and cx.delta == 2.0**40
    assert ffi.cast("MLWE", cx.obj).ring == scheme.rings[1].arith_ring
    dec = scheme.decode(scheme.decrypt(cx, key), scaling_factor=cx.delta)
    assert all(abs(a - d) < 1e-3 for a, d in zip(x, dec, strict=True))
    # and it multiplies with a ciphertext that reached level 1 by a rescale
    ones = scheme.encrypt(scheme.encode([1] * (N // 2)), key)
    cy = scheme.encrypt(scheme.encode(y), key) * ones
    assert cy.lvl == 1
    out = cx * cy
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    expected = [a * b for a, b in zip(x, y, strict=True)]
    assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))
    with pytest.raises(ValueError, match="quotient"):
        cx.mod_reduce(lvl=0)


def test_decrypt_drops_to_the_lowest_level_that_holds_the_message():
    scheme, key = _product_scheme(3)
    x, y = (_unit_values(N // 2) for _ in range(2))
    cx, cy = (scheme.encrypt(scheme.encode(v), key) for v in (x, y))

    # At the scheme's scale the last level holds the message.
    pt = scheme.decrypt(cx, key)
    assert pt.ring == scheme.rings[-1]
    dec = scheme.decode(pt, cx.delta)
    assert all(abs(a - d) < 1e-3 for a, d in zip(x, dec, strict=True))
    full = scheme.decrypt(cx, key, drop=False)
    assert full.ring == cx.ring

    # An unrescaled product sits at delta^2: it needs more primes, and gets them.
    product = scheme.multiply(cx, cy, scheme.rlk)
    pt = scheme.decrypt(product, key)
    assert pt.ring != scheme.rings[-1] and pt.ring.is_quotient_ring(product.ring)
    dec = scheme.decode(pt, product.delta)
    expected = [a * b for a, b in zip(x, y, strict=True)]
    assert all(abs(e - d) < 1e-3 for e, d in zip(expected, dec, strict=True))

    # A larger bound on the message keeps more primes.
    assert scheme.decrypt(cx, key, message_bound=2.0**60).ring.ell > 1

    # The key over the target ring is built once and kept.
    assert key.at_ring(scheme.rings[-1]) is key.at_ring(scheme.rings[-1])
    with pytest.raises(ValueError, match="quotient"):
        scheme.linear_decrypt(scheme.rescale(cx * cy), key, ring=scheme.rings[0])


def test_decrypt_ignores_a_level_with_no_room_above_the_scale():
    # The chain reaches one 49-bit prime, about the scale: no message fits
    # there, so the default bound comes from the two-prime level.
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=1), scaling_factor=2**49, special_primes=0
    )
    assert scheme.rings[-1].ell == 1
    key = scheme.key_gen_sparse(N // 8, NOISE)
    v = rand_values(N // 2)
    ct = scheme.encrypt(scheme.encode(v), key)
    pt = scheme.decrypt(ct, key)
    assert pt.ring.ell == 2
    dec = scheme.decode(pt, scaling_factor=ct.delta)
    assert all(abs(a - d) < 0.05 for a, d in zip(v, dec, strict=True))


def test_multiply_by_monomial_keeps_the_ciphertext():
    """A CKKS ciphertext times X^e is still one, at its level and scale, and
    its linear decryption is exactly the input's times the monomial."""
    scheme = CKKS_Scheme(
        Ring(N, prime_size=[45, 45, 50], split_degree=1),
        scaling_factor=2**30,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ct = scheme.encrypt(scheme.encode(rand_values(N // 2)), key)
    out = ct.multiply_by_monomial(N // 2)
    assert isinstance(out, CKKS_Ciphertext)
    assert (out.lvl, out.delta) == (ct.lvl, ct.delta)
    monomial = Polynomial(ct.ring).from_bigint_array(
        [0] * (N // 2) + [1] + [0] * (N // 2 - 1)
    )
    expected = scheme.decrypt(ct, key, drop=False) * monomial
    got = scheme.decrypt(out, key, drop=False)
    expected.to_coeff()
    got.to_coeff()
    assert not any((got - expected).get_polynomial(signed=True))


def _digests(cts):
    """Every component of every ciphertext by digest."""
    return [
        [c.get_a_poly(j).get_hash() for j in range(c.r)] + [c.get_b_poly().get_hash()]
        for c in cts
    ]


@pytest.mark.parametrize("split_degree", [1, 2])
@pytest.mark.usefixtures("threads")
def test_encrypt_batch(split_degree):
    """Each ciphertext of a batch decrypts to its values at the scheme's scale,
    has a mask of its own, and the batch does not depend on the thread
    count."""
    scheme = CKKS_Scheme(
        Ring(N, 300, split_degree=split_degree),
        scaling_factor=2**25,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = [rand_values(N // 2) for _ in range(5)]
    polys = scheme.encode_batch(values)
    cts = scheme.encrypt_batch(polys, key)
    assert len({c.seed for c in cts}) == len(cts)
    for ct, v in zip(cts, values, strict=True):
        assert isinstance(ct, CKKS_Ciphertext)
        assert (ct.lvl, ct.delta) == (0, scheme.scaling_factor)
        dec = scheme.decode(scheme.decrypt(ct, key))
        assert all(abs(a - d) < 0.05 for a, d in zip(v, dec, strict=True))

    def run(n_threads):
        with entropy.deterministic(0xE5C):
            return _digests(scheme.encrypt_batch(polys, key, n_threads))

    assert run(1) == run(3) == run(0)
    assert scheme.encrypt_batch([], key) == []


def _shared_primes_chain():
    Rq = Ring(N, split_degree=1, prime_size=[50, 50, 50, 30, 50])
    rings = [_subring(Rq, 0, 1, 2), _subring(Rq, 0, 1, 3)]
    special_rings = [_subring(Rq, 0, 1, 2, 4), _subring(Rq, 0, 1, 3, 4)]
    return CKKS_Scheme(
        rings, scaling_factor=2**50, special_primes=1, special_rings=special_rings
    )


def _disjoint_primes_chain():
    Rq = Ring(N, split_degree=1, prime_size=[40, 40, 51, 58, 50])
    rings = [_subring(Rq, 2, 3), _subring(Rq, 0, 1), _subring(Rq, 2)]
    special_rings = [_subring(Rq, 2, 3, 4), _subring(Rq, 0, 1, 4), _subring(Rq, 2, 4)]
    return CKKS_Scheme(
        rings, scaling_factor=2**50, special_primes=1, special_rings=special_rings
    )


def _rational_rescale_by_component(scheme, ct, lvl=None):
    """The rational rescale computed one polynomial at a time: each component
    lifted to the union of the two levels' rings, scaled, and round-divided to
    level ``lvl`` of ``scheme``, the next level by default."""
    end_ring = scheme.rings[ct.lvl + 1 if lvl is None else lvl]
    union_ring = ct.ring.union(end_ring)
    parts = [ct.get_a_poly(i) for i in range(ct.r)] + [ct.get_b_poly()]
    divided = [p.scaled_lift(union_ring) for p in parts]
    if union_ring != end_ring:
        divided = [p.round_division(end_ring) for p in divided]
    for p in divided:
        p.to_coeff()
    return [p.get_hash() for p in divided]


@pytest.mark.parametrize("chain", [_shared_primes_chain, _disjoint_primes_chain])
@pytest.mark.usefixtures("threads")
def test_rational_rescale_batch_is_rational_rescale(chain):
    """A batch of rational rescales, inputs in both domains, gives the
    ciphertexts one rescale at a time gives, which are those of the rescale
    computed polynomial by polynomial, on any thread count."""
    scheme = chain()
    key = scheme.key_gen_sparse(N // 8, NOISE)
    values = [rand_values(N // 2) for _ in range(3)]
    cts = [scheme.encrypt(scheme.encode(v), key) for v in values]
    cts[1].to_NTT()
    expected = [_rational_rescale_by_component(scheme, c) for c in cts]

    singles = [scheme.rational_rescale(c.copy()) for c in cts]
    assert _digests(singles) == expected
    for n_threads in (1, 3, 0):
        batch = scheme.rational_rescale_batch([c.copy() for c in cts], n_threads)
        assert _digests(batch) == expected
        for out, ct in zip(batch, cts, strict=True):
            assert isinstance(out, CKKS_Ciphertext)
            assert out.lvl == 1 and out.ring == scheme.rings[1]
            assert out.delta == singles[0].delta != ct.delta
    for out, v in zip(singles, values, strict=True):
        dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
        assert all(abs(a - d) < 0.05 for a, d in zip(v, dec, strict=True))
    assert _digests(scheme.rescale_batch([c.copy() for c in cts])) == expected
    twice = cts[1].copy()
    assert _digests(scheme.rational_rescale_batch([twice, twice])) == 2 * expected[1:2]
    with pytest.raises(ValueError, match="share a level"):
        scheme.rational_rescale_batch([cts[0], singles[0]])


def _two_schemes(shared_primes, split_degree=1):
    """Two schemes over one degree with chains of their own, and one secret as a
    key of each."""
    Rq = Ring(N, split_degree=split_degree, prime_size=[40, 30, 30, 50])
    other_ring = Ring(N, split_degree=split_degree, prime_size=[48, 37, 37, 51])
    if shared_primes:
        other_ring = Ring(
            N,
            primes=[Rq.primes[0], *other_ring.primes[1:]],
            prime_size=[40, 37, 37, 51],
            split_degree=split_degree,
        )
    schemes = [
        CKKS_Scheme(ring, scaling_factor=scale, special_primes=1)
        for ring, scale in ((Rq, 2.0**30), (other_ring, 2.0**37))
    ]
    key = schemes[0].key_gen_sparse(N // 8, NOISE)
    return schemes, [key, MLWE_Key(key.key, NOISE, schemes[1])]


@pytest.mark.parametrize("split_degree", [1, 2])
@pytest.mark.parametrize("shared_primes", [False, True])
def test_rational_rescale_to_a_level_of_another_scheme(shared_primes, split_degree):
    """To every level of a scheme with other primes, below and above the
    ciphertext's modulus, and back."""
    (first, second), (key, other_key) = _two_schemes(shared_primes, split_degree)
    common = set(first.ring.primes) & set(second.ring.primes)
    assert len(common) == shared_primes
    v = rand_values(N // 2)
    ct = first.encrypt(first.encode(v), key)
    for lvl in range(len(second.rings)):
        expected = _rational_rescale_by_component(second, ct, lvl)
        for form in ("to_coeff", "to_NTT"):
            getattr(ct, form)()
            moved = second.rational_rescale(ct, lvl=lvl)
            assert _digests([moved]) == [expected]
        assert moved.scheme is second and ct.scheme is first
        assert (moved.lvl, moved.ring) == (lvl, second.rings[lvl])
        ratio = math.prod(moved.ring.primes) / math.prod(ct.ring.primes)
        assert moved.delta == pytest.approx(ct.delta * ratio, rel=1e-12)
    # Level 0 of `second` is the larger: there, back, and a product there.
    up = second.rational_rescale(ct, lvl=0)
    back = first.rational_rescale(up, lvl=0)
    assert back.delta == pytest.approx(ct.delta, rel=1e-12)
    square = second.multiply(up, up, second.gen_rlk(other_key, other_key))
    for scheme, c, k, values in (
        (second, up, other_key, v),
        (first, back, key, v),
        (second, square, other_key, [x * x for x in v]),
    ):
        dec = scheme.decode(scheme.decrypt(c, k), scaling_factor=c.delta)
        assert all(abs(x - d) < 1e-3 for x, d in zip(values, dec, strict=True))


def test_rational_rescale_to_a_level_of_the_same_scheme():
    scheme = CKKS_Scheme(
        Ring(N, split_degree=1, prime_size=[50, 40, 40, 40, 50]),
        scaling_factor=2.0**40,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    ct = scheme.encrypt(scheme.encode(rand_values(N // 2)), key)
    ct.mod_reduce(lvl=1)
    assert _digests([scheme.rational_rescale(ct, lvl=2)]) == _digests(
        [scheme.rational_rescale(ct)]
    )
    assert _digests([scheme.rational_rescale(ct, lvl=1)]) == _digests([ct])
    for lvl in (0, 3):
        cts = [ct.copy(), ct.copy()]
        moved = scheme.rational_rescale_batch(cts, lvl=lvl)
        expected = _rational_rescale_by_component(scheme, ct, lvl)
        assert _digests(moved) == [expected] * 2
        assert [c.lvl for c in moved] == [lvl] * 2


def test_rational_rescale_between_moduli_beyond_a_float():
    """The scale of a move between two moduli of 1100 bits with no common prime."""
    Rq = Ring(N, split_degree=1, prime_size=[50] * 44)
    rings = [_subring(Rq, *range(22)), _subring(Rq, *range(22, 44))]
    scheme = CKKS_Scheme(rings, scaling_factor=2.0**45, special_primes=0)
    key = scheme.key_gen_sparse(N // 8, NOISE)
    v = rand_values(N // 2)
    moved = scheme.rational_rescale(scheme.encrypt(scheme.encode(v), key), lvl=1)
    dec = scheme.decode(scheme.decrypt(moved, key), scaling_factor=moved.delta)
    assert all(abs(x - d) < 1e-3 for x, d in zip(v, dec, strict=True))


def test_rational_rescale_level_refusals():
    (first, second), (key, _) = _two_schemes(False)
    ct = first.encrypt(first.encode(rand_values(N // 2)), key)
    with pytest.raises(ValueError, match="needs a level"):
        second.rational_rescale(ct)
    for lvl in (-1, len(second.rings)):
        with pytest.raises(ValueError, match="no level"):
            second.rational_rescale(ct, lvl=lvl)
    wide = CKKS_Scheme(second.ring, module_rank=2)
    with pytest.raises(ValueError, match="module rank"):
        wide.rational_rescale(ct, lvl=0)
    larger = CKKS_Scheme(Ring(2 * N, split_degree=1, prime_size=[40, 40]))
    with pytest.raises(ValueError, match="share N"):
        larger.rational_rescale(ct, lvl=0)


@pytest.mark.parametrize("split_degree", [1, 2])
@pytest.mark.parametrize("levels", [((0, 1, 2), (0, 1, 3)), ((2, 3), (0, 1))])
def test_rational_rescale_batch_by_rows(levels, split_degree):
    """Two ciphertexts on 32 threads at a dimension where the rows of a batch
    are separate tasks give the rescale computed polynomial by polynomial."""
    n = 4096
    Rq = Ring(n, split_degree=split_degree, prime_size=[50, 50, 45, 45])
    scheme = CKKS_Scheme(
        [_subring(Rq, *level) for level in levels],
        scaling_factor=2**40,
        special_primes=0,
    )
    key = scheme.key_gen_sparse(64, NOISE)
    message = scheme.encode([0.5])
    cts = [scheme.encrypt(message, key) for _ in range(2)]
    cts[1].to_NTT()
    expected = [_rational_rescale_by_component(scheme, c) for c in cts]
    for n_threads in (1, 32):
        batch = scheme.rational_rescale_batch([c.copy() for c in cts], n_threads)
        assert _digests(batch) == expected


@pytest.mark.parametrize("chain", [_shared_primes_chain, _disjoint_primes_chain])
def test_rational_rescale_keeps_every_component_of_an_extended_product(chain):
    scheme = chain()
    key = scheme.key_gen_sparse(N // 8, NOISE)
    x, y = (scheme.encrypt(scheme.encode(rand_values(N // 2)), key) for _ in range(2))
    product = scheme.multiply(x, y)
    expected = _rational_rescale_by_component(scheme, product)
    rescaled = scheme.rational_rescale(product)
    assert rescaled.is_extended
    assert rescaled.r == product.r == scheme.extended_rank
    assert _digests([rescaled]) == [expected]


@pytest.mark.parametrize("r, N_r", [(1, N), *RANK_DIMS])
def test_relinearize_batch_keeps_the_scale(r, N_r):
    """Relinearized as a batch, unrelinearized products are what
    :meth:`relinearize` makes of them, and keep their scale."""
    scheme = _rank_scheme(N_r, r, 2**40)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    scheme.rlk = scheme.gen_rlk(key, key)
    x, y = rand_values(N_r // 2), rand_values(N_r // 2)
    cx, cy = (scheme.encrypt(scheme.encode(v), key) for v in (x, y))
    exts = [scheme.multiply(cx, cy), scheme.multiply(cx, cx)]
    assert all(e.r == scheme.extended_rank for e in exts)
    singles = [scheme.relinearize(e.copy(), scheme.rlk) for e in exts]
    outs = scheme.relinearize_batch(exts, scheme.rlk)
    assert _digests(outs) == _digests(singles)
    for out, expected in zip(
        outs,
        ([a * b for a, b in zip(x, y, strict=True)], [a * a for a in x]),
        strict=True,
    ):
        assert isinstance(out, CKKS_Ciphertext) and out.delta == 2.0**80
        out = scheme.rescale(out)
        dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
        assert all(abs(e - d) < 0.05 for e, d in zip(expected, dec, strict=True))


@pytest.mark.parametrize("r, N_r", [(1, N), *RANK_DIMS])
def test_decrypt_an_unrelinearized_product(r, N_r):
    """An unrelinearized product decrypts and decodes to the product of the
    values, as its relinearization does, before and after more operations on
    it: a sum with another product and with a plaintext."""
    scheme = _rank_scheme(N_r, r, 2**25)
    key = scheme.key_gen_sparse(N_r * r // 8, NOISE)
    scheme.rlk = scheme.gen_rlk(key, key)
    x, y, z = (rand_values(N_r // 2) for _ in range(3))
    cx, cy = (scheme.encrypt(scheme.encode(v), key) for v in (x, y))
    ext = scheme.multiply(cx, cy)
    assert ext.r == scheme.extended_rank and ext.delta == 2.0**50

    def decoded(ct):
        return scheme.decode(scheme.decrypt(ct, key), scaling_factor=ct.delta)

    xy = [a * b for a, b in zip(x, y, strict=True)]
    for got in (decoded(ext), decoded(scheme.relinearize(ext.copy(), scheme.rlk))):
        assert all(abs(e - d) < 0.05 for e, d in zip(xy, got, strict=True))

    ext += scheme.multiply(cx, cx)
    ext += scheme.encode(z, scale=2.0**50)
    expected = [a * b + a * a + c for a, b, c in zip(x, y, z, strict=True)]
    for got in (decoded(ext), decoded(scheme.relinearize(ext, scheme.rlk))):
        assert all(abs(e - d) < 0.05 for e, d in zip(expected, got, strict=True))


@pytest.mark.parametrize("split_degree", [1, 2])
def test_rescaling_primes_near_the_scale(split_degree):
    """A level chain whose rescaling primes alternate around the scale, drawn
    by `gen_primes_near`, multiplies and rescales, and its scale stays at
    about the scaling factor."""
    from vfhe.arith.impl.rns.polynomial import RNSRing

    order = 2 * N // split_degree
    top = RNSRing.gen_prime(order, 60, split_degree=split_degree)
    near = RNSRing.gen_primes_near(order, 30, 3, [top], split_degree=split_degree)
    special = RNSRing.gen_prime(order, 60, [top, *near], split_degree=split_degree)
    scheme = CKKS_Scheme(
        Ring(N, primes=[top, *near, special], split_degree=split_degree),
        scaling_factor=2**30,
        special_primes=1,
    )
    assert scheme.rings[0].primes == [top, *near]
    key = scheme.key_gen_sparse(N // 8, NOISE)
    scheme.rlk = scheme.gen_rlk(key, key)
    x = _unit_values(N // 2)
    ct = scheme.encrypt(scheme.encode(x), key)
    for k in range(3):
        ct = ct * ct
        assert ct.lvl == k + 1
        assert abs(math.log2(ct.delta) - 30) < 1e-3
    dec = scheme.decode(scheme.decrypt(ct, key), scaling_factor=ct.delta)
    assert all(abs(a**8 - d) < 1e-2 for a, d in zip(x, dec, strict=True))


def test_encrypt_refuses_an_encoding_for_a_lower_level():
    scheme, key = _product_scheme(1)
    message = scheme.encode([0.5], ring=scheme.rings[1])
    with pytest.raises(ValueError, match="every prime of the sample's"):
        scheme.encrypt(message, key)
