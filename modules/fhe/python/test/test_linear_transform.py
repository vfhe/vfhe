# SPDX-FileCopyrightText: 2026 Robin Koestler
# SPDX-License-Identifier: Apache-2.0
"""CKKS linear transforms: BSGS on slot matrices, SlotToCoeff, CoeffToSlot."""

import random

import pytest
from vfhe.arith import Polynomial, Ring, set_generic_only
from vfhe.fhe import CKKS_LinearTransform, CKKS_Scheme, linear_transform
from vfhe.stats import DiscreteGaussian
from vfhe.util import parallel, trace

NOISE = DiscreteGaussian(3.2)

N = 64
M = N // 2
DELTA = 2**40
rng = random.Random(0x1A7)  # noqa: S311 - test data, not a key


@pytest.fixture
def threads():
    """Lets the test's parallel calls use up to 8 threads (vfhe defaults to 1)."""
    parallel.set_num_threads(8)
    yield
    parallel.set_num_threads()


def _values(n):
    return [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]


@pytest.fixture(scope="module")
def setup():
    scheme = CKKS_Scheme(
        Ring(N, prime_size=[60, 40, 40, 40, 60], split_degree=1),
        scaling_factor=DELTA,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(N // 8, NOISE)
    keys: dict[int, object] = {}
    return scheme, key, keys


def _keys(scheme, key, keys, transform):
    for k in transform.rotations:
        if k not in keys:
            keys[k] = scheme.gen_rotation_key(key, k)
    return keys


def _apply_matrix(diagonals, n, z):
    """A z for the n x n matrix with these diagonals, on every block of n."""
    return [
        sum(diag[t % n] * z[(t + d) % len(z)] for d, diag in diagonals.items())
        for t in range(len(z))
    ]


def _close(a, b, tol=1e-3):
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) < tol


@pytest.mark.parametrize("n_threads", [1, 3])
@pytest.mark.parametrize("baby_steps", [None, 1, 5])
@pytest.mark.usefixtures("threads")
def test_sparse_matrix_on_the_slots(setup, n_threads, baby_steps):
    scheme, key, keys = setup
    diagonals = {d: _values(M) for d in (0, 1, 6, 17, 31)}
    lt = CKKS_LinearTransform(scheme, diagonals, scale=2**30, baby_steps=baby_steps)
    z = _values(M)
    ct = scheme.encrypt(scheme.encode(z), key)
    out = lt.apply(ct, _keys(scheme, key, keys, lt), n_threads=n_threads)
    assert out.lvl == 0 and out.delta == DELTA * 2**30
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    assert _close(dec, _apply_matrix(diagonals, M, z))


@pytest.mark.usefixtures("threads")
def test_threads_share_the_baby_rotations():
    # Every giant step reads all the baby rotations; a thread must never see
    # one while another is still transforming it.
    big_n = 256
    scheme = CKKS_Scheme(
        Ring(big_n, prime_size=[60, 50, 50, 60], split_degree=1),
        scaling_factor=2**50,
        special_primes=1,
    )
    key = scheme.key_gen_sparse(big_n // 8, NOISE)
    lt = CKKS_LinearTransform.slot_to_coeff(scheme, scale=2**50)
    keys = {k: scheme.gen_rotation_key(key, k) for k in lt.rotations}
    slots = big_n // 2
    z = _values(slots)
    for n_threads in (2, 4, 8, 2, 4, 8):
        ct = scheme.encrypt(scheme.encode(z), key)
        out = lt.apply(ct, keys, n_threads=n_threads)
        m = scheme.decrypt(out, key).get_polynomial(signed=True)
        got = [complex(m[t], m[t + slots]) / out.delta for t in range(slots)]
        assert _close(got, z)


def test_a_matrix_on_every_block_of_slots(setup):
    # n = 8 of N/2 = 32: the slots hold an 8-periodic vector, and the same
    # matrix acts on each block.
    scheme, key, keys = setup
    n = 8
    diagonals = {d: _values(n) for d in range(n)}
    lt = CKKS_LinearTransform(scheme, diagonals, scale=2**30)
    w = _values(n)
    z = w * (M // n)
    ct = scheme.encrypt(scheme.encode(z), key)
    out = lt.apply(ct, _keys(scheme, key, keys, lt))
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    assert _close(dec, _apply_matrix(diagonals, n, z))


@pytest.mark.parametrize("slots", [M, 8])
def test_slot_to_coeff_puts_the_slots_in_the_coefficients(setup, slots):
    scheme, key, keys = setup
    n, R = slots, M // slots
    lt = CKKS_LinearTransform.slot_to_coeff(scheme, slots=slots, scale=2**30)
    w = _values(n)
    ct = scheme.encrypt(scheme.encode(w * (M // n)), key)
    out = lt.apply(ct, _keys(scheme, key, keys, lt))
    m = scheme.decrypt(out, key).get_polynomial(signed=True)
    got = [complex(m[R * t], m[R * t + M]) / out.delta for t in range(n)]
    assert _close(got, w)
    others = [m[k] for k in range(N) if k % R]
    assert all(abs(c) / out.delta < 1e-3 for c in others)


def test_coeff_to_slot_reads_the_coefficients(setup):
    scheme, key, keys = setup
    lt = CKKS_LinearTransform.coeff_to_slot(scheme, scale=2**30)
    coeffs = [rng.randrange(-(2**40), 2**40) for _ in range(N)]
    pt = Polynomial(scheme.ring).from_bigint_array(coeffs)
    ct = scheme.encrypt(pt, key)
    out = lt.apply(ct, _keys(scheme, key, keys, lt))
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    expected = [complex(coeffs[k], coeffs[k + M]) / DELTA for k in range(M)]
    assert _close(dec, expected)


@pytest.mark.parametrize("slots", [M, 8])
def test_coeff_to_slot_undoes_slot_to_coeff(setup, slots):
    scheme, key, keys = setup
    q1 = scheme.rings[0].primes[-1]
    s2c = CKKS_LinearTransform.slot_to_coeff(scheme, slots=slots, scale=q1)
    w = _values(slots) * (M // slots)
    ct = scheme.encrypt(scheme.encode(w), key)
    mid = scheme.rescale(s2c.apply(ct, _keys(scheme, key, keys, s2c)))
    c2s = CKKS_LinearTransform.coeff_to_slot(
        scheme, slots=slots, lvl=mid.lvl, scale=scheme.rings[1].primes[-1]
    )
    keys_1 = {k: scheme.gen_rotation_key(key, k) for k in c2s.rotations}
    out = scheme.rescale(c2s.apply(mid, keys_1))
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    assert _close(dec, w)


def test_conjugate(setup):
    scheme, key, _ = setup
    z = _values(M)
    ct = scheme.encrypt(scheme.encode(z), key)
    out = scheme.conjugate(ct, scheme.gen_conjugation_key(key))
    dec = scheme.decode(scheme.decrypt(out, key))
    assert _close(dec, [v.conjugate() for v in z])


def test_linear_combination_matches_term_by_term_products(setup):
    scheme, key, _ = setup
    zs = [_values(M) for _ in range(3)]
    ws = [_values(M) for _ in range(3)]
    cts = [scheme.encrypt(scheme.encode(z), key) for z in zs]
    pts = [scheme.encode(w) for w in ws]
    out = scheme.linear_combination(cts, pts)
    assert out.delta == DELTA * scheme.scaling_factor
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    expected = [sum(z[t] * w[t] for z, w in zip(zs, ws, strict=True)) for t in range(M)]
    assert _close(dec, expected)


@pytest.mark.usefixtures("threads")
def test_diagonals_are_encoded_rotated(setup, monkeypatch):
    # rot(diag_(j*b+i), -j*b), encoded in chunks smaller than the input.
    monkeypatch.setattr(linear_transform, "_ENCODE_CHUNK", 2)
    scheme, _, _ = setup
    n, b = 16, 3
    diagonals = {d: _values(n) for d in (0, 1, 5, 6, 10, 15)}
    lt = CKKS_LinearTransform(
        scheme, iter(diagonals.items()), baby_steps=b, n_threads=3
    )
    for d, diag in diagonals.items():
        j, i = divmod(d, b)
        cut = n - j * b
        expected = scheme.encode([*diag[cut:], *diag[:cut]])
        assert lt.plaintexts[j][i].get_polynomial(
            signed=True
        ) == expected.get_polynomial(signed=True)


def _whole(transform):
    """The transform's plaintexts as elements of the level's ring."""
    ring = transform.scheme.rings[transform.lvl]
    return {
        (j, i): p if p.ring.N == ring.N else ring.embed_subring(p)
        for j, row in transform.plaintexts.items()
        for i, p in row.items()
    }


@pytest.mark.parametrize("n, dimension", [(2, 4), (4, 8), (8, N), (M, N)])
def test_diagonals_of_a_small_matrix_stay_in_the_subring(setup, n, dimension):
    # Kept in dimension 2n when N / 2n is at least 8; the plaintexts are those
    # of the whole slot vectors either way.
    scheme, _, _ = setup
    diagonals = {d: _values(n) for d in range(n)}
    lt = CKKS_LinearTransform(scheme, diagonals, scale=2**30, baby_steps=1)
    assert {p.ring.N for row in lt.plaintexts.values() for p in row.values()} == {
        dimension
    }
    for (j, _), p in _whole(lt).items():
        rotated = [diagonals[j][(t - j) % n] for t in range(n)]
        assert p == scheme.encode(rotated, scale=2**30)


@pytest.mark.usefixtures("threads")
def test_encode_batch_matches_one_at_a_time(setup, monkeypatch):
    # Several sizes and scales, in chunks that straddle the matrices.
    monkeypatch.setattr(linear_transform, "_ENCODE_CHUNK", 3)
    scheme, _, _ = setup
    matrices = [
        {d: _values(2) for d in range(2)},
        [(1, _values(2))],
        {d: _values(M) for d in (0, 7, 9, 31)},
        {d: _values(M) for d in range(5)},
    ]
    scales = [2.0**30, 2.0**31, 2.0**31, 2.0**31]
    for batch_scale, each in (
        (scales, scales),
        (2**30, [2**30] * 4),
        (None, [None] * 4),
    ):
        batch = CKKS_LinearTransform.encode_batch(
            scheme, matrices, scale=batch_scale, lvl=1
        )
        for matrix, scale, lt in zip(matrices, each, batch, strict=True):
            alone = CKKS_LinearTransform(scheme, matrix, scale=scale, lvl=1)
            assert (lt.n, lt.lvl, lt.scale) == (alone.n, 1, alone.scale)
            assert lt.rotations == alone.rotations
            assert _whole(lt) == _whole(alone)
    assert CKKS_LinearTransform.encode_batch(scheme, []) == []
    with pytest.raises(ValueError, match="one scale per matrix"):
        CKKS_LinearTransform.encode_batch(scheme, matrices, scale=[1.0])
    with pytest.raises(ValueError, match="at least one diagonal"):
        CKKS_LinearTransform.encode_batch(scheme, [matrices[0], {}])


BIG_N = 256


def _block_scheme():
    scheme = CKKS_Scheme(
        Ring(BIG_N, prime_size=[45, 28, 40, 60], split_degree=1),
        scaling_factor=2**40,
        special_primes=1,
    )
    return scheme, scheme.key_gen_sparse(BIG_N // 8, NOISE), {}


@pytest.fixture(scope="module")
def block_setup():
    return _block_scheme()


def _blocks(scheme, n, lvl=0):
    """2 x 3 blocks: dense, sparse, absent, and used twice."""
    dense, other = ({d: _values(n) for d in range(n)} for _ in range(2))
    sparse = {d: _values(n) for d in (1, n - 1)}
    a, b, c = CKKS_LinearTransform.encode_batch(
        scheme, [dense, other, sparse], scale=2**25, lvl=lvl
    )
    return [[a, None, c], [b, c, a]], [[dense, None, sparse], [other, sparse, dense]]


@pytest.mark.parametrize("n", [4, 16, BIG_N // 2])
@pytest.mark.usefixtures("threads")
def test_a_block_matrix_of_transforms(block_setup, n):
    scheme, key, keys = block_setup
    rows, matrices = _blocks(scheme, n)
    slots = BIG_N // 2
    zs = [_values(n) * (slots // n) for _ in range(3)]
    cts = [scheme.encrypt(scheme.encode(z), key) for z in zs]
    for t in {id(t): t for row in rows for t in row if t is not None}.values():
        _keys(scheme, key, keys, t)
    results = []
    for n_threads in (1, 3, 0):
        outs = scheme.linear_transforms(cts, rows, keys, n_threads)
        results.append([(o.get_a_poly(0).copy(), o.get_b_poly().copy()) for o in outs])
        for out, row in zip(outs, matrices, strict=True):
            assert out.lvl == 0 and out.delta == 2**40 * 2**25
            terms = [
                _apply_matrix(m, n, z)
                for m, z in zip(row, zs, strict=True)
                if m is not None
            ]
            expected = [sum(values) for values in zip(*terms, strict=True)]
            dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
            assert _close(dec, expected)
    assert results[0] == results[1] == results[2]
    # The generic path multiplies by whole plaintexts, exactly the same ones.
    set_generic_only(True)
    try:
        outs = scheme.linear_transforms(cts, rows, keys)
    finally:
        set_generic_only(False)
    assert results[0] == [(o.get_a_poly(0), o.get_b_poly()) for o in outs]


def test_a_traced_block_matrix_is_the_untraced_one():
    # Its own scheme: the tape names a ring by its base, and the bases a test
    # builds are dropped before the next one.
    scheme, key, keys = _block_scheme()
    rows, _ = _blocks(scheme, 4)
    cts = [scheme.encrypt(scheme.encode(_values(4)), key) for _ in range(3)]
    for t in (t for row in rows for t in row if t is not None):
        _keys(scheme, key, keys, t)
    expected = scheme.linear_transforms(cts, rows, keys)
    with trace.recording() as tape:
        outs = scheme.linear_transforms(cts, rows, keys)
    assert tape.untraced == 0
    assert any(e.kind == "mul_addto" for e in tape.events())
    for out, reference in zip(outs, expected, strict=True):
        assert out.get_a_poly(0) == reference.get_a_poly(0)
        assert out.get_b_poly() == reference.get_b_poly()


def test_independent_transforms_and_scaling_factors(block_setup):
    # A diagonal of blocks, on inputs of different deltas; and one row whose
    # terms agree only through the transforms' scales.
    scheme, key, keys = block_setup
    n = 4
    matrices = [{d: _values(n) for d in range(n)} for _ in range(2)]
    zs = [_values(n) * (BIG_N // 2 // n) for _ in range(2)]
    deltas = [2.0**40, 3 * 2.0**38]
    cts = [
        scheme.encrypt(scheme.encode(z, scale=delta), key)
        for z, delta in zip(zs, deltas, strict=True)
    ]
    for ct, delta in zip(cts, deltas, strict=True):
        ct.delta = delta
    a, b = CKKS_LinearTransform.encode_batch(scheme, matrices, scale=2**25)
    _keys(scheme, key, keys, a)
    outs = scheme.linear_transforms(cts, [[a, None], [None, b]], keys)
    set_generic_only(True)
    try:
        generic = scheme.linear_transforms(cts, [[a, None], [None, b]], keys)
    finally:
        set_generic_only(False)
    assert [(c.delta, c.get_b_poly()) for c in generic] == [
        (c.delta, c.get_b_poly()) for c in outs
    ]
    products = [_apply_matrix(m, n, z) for m, z in zip(matrices, zs, strict=True)]
    for out, delta, expected in zip(outs, deltas, products, strict=True):
        assert out.delta == delta * 2**25
        dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
        assert _close(dec, expected)
    with pytest.raises(ValueError, match="one scaling factor"):
        scheme.linear_transforms(cts, [[a, b]], keys)
    row = CKKS_LinearTransform.encode_batch(
        scheme, matrices, scale=[2.0**65 / delta for delta in deltas]
    )
    (out,) = scheme.linear_transforms(cts, [row], keys)
    dec = scheme.decode(scheme.decrypt(out, key), scaling_factor=out.delta)
    assert _close(dec, [x + y for x, y in zip(*products, strict=True)])


def test_transforms_whose_plaintexts_differ_in_form_combine(block_setup, monkeypatch):
    # A block kept in the subring beside one over the whole ring.
    scheme, key, keys = block_setup
    n = 4
    matrices = [{d: _values(n) for d in range(n)} for _ in range(2)]
    a, b = CKKS_LinearTransform.encode_batch(scheme, matrices, scale=2**25)
    monkeypatch.setattr(linear_transform.SubringMatrix, "MIN_RUN", 2 * BIG_N)
    whole = CKKS_LinearTransform(scheme, matrices[1], scale=2**25)
    assert b.in_subring and not whole.in_subring
    cts = [scheme.encrypt(scheme.encode(_values(n)), key) for _ in range(2)]
    _keys(scheme, key, keys, a)
    (mixed,) = scheme.linear_transforms(cts, [[a, whole]], keys)
    monkeypatch.undo()
    (compact,) = scheme.linear_transforms(cts, [[a, b]], keys)
    assert mixed.get_a_poly(0) == compact.get_a_poly(0)
    assert mixed.get_b_poly() == compact.get_b_poly()


def test_block_linear_combinations_keep_track_of_the_scaling_factor(block_setup):
    scheme, key, _ = block_setup
    lt = CKKS_LinearTransform(scheme, {0: _values(4)}, scale=2**25)
    ct = scheme.encrypt(scheme.encode(_values(4)), key)
    (out,) = scheme.block_linear_combinations(
        [ct], [[lt.matrix([0], [0])]], scale=2**25
    )
    assert out.delta == ct.delta * 2**25
    other = ct.copy()
    other.delta *= 2
    block = lt.matrix([0], [0])
    with pytest.raises(ValueError, match="one scaling factor"):
        scheme.block_linear_combinations([ct, other], [[block, block]])


def test_block_matrix_refusals(block_setup):
    scheme, key, keys = block_setup
    rows, _ = _blocks(scheme, 4)
    cts = [scheme.encrypt(scheme.encode(_values(4)), key) for _ in range(3)]
    with pytest.raises(ValueError, match="per ciphertext in every row"):
        scheme.linear_transforms(cts[:2], rows, keys)
    with pytest.raises(ValueError, match="in every row"):
        scheme.linear_transforms(cts, [rows[0], [None] * 3], keys)
    with pytest.raises(ValueError, match="missing rotation keys"):
        scheme.linear_transforms(cts, rows, {})
    other = CKKS_LinearTransform(scheme, {0: _values(4)}, baby_steps=1)
    with pytest.raises(ValueError, match="baby steps"):
        scheme.linear_transforms(cts, [[*rows[0][:2], other]], keys)
    # A ciphertext no row uses takes no part, whatever its level.
    lower = scheme.rescale(cts[1])
    for t in (t for t in rows[0] if t is not None):
        _keys(scheme, key, keys, t)
    unused = scheme.linear_transforms([cts[0], lower, cts[2]], rows[:1], keys)
    used = scheme.linear_transforms([cts[0], cts[2]], [[rows[0][0], rows[0][2]]], keys)
    assert unused[0].get_b_poly() == used[0].get_b_poly()


def test_refusals(setup, monkeypatch):
    scheme, key, _ = setup
    with pytest.raises(ValueError, match="power of two"):
        CKKS_LinearTransform(scheme, {0: _values(6)})
    with pytest.raises(ValueError, match="twice"):
        CKKS_LinearTransform(scheme, [(1, _values(M)), (1, _values(M))])
    monkeypatch.setattr(linear_transform, "_ENCODE_CHUNK", 1)
    with pytest.raises(ValueError, match="twice"):
        CKKS_LinearTransform(scheme, [(1, _values(M)), (1, _values(M))])
    lt = CKKS_LinearTransform(scheme, {0: _values(M), 3: _values(M)})
    ct = scheme.encrypt(scheme.encode(_values(M)), key)
    with pytest.raises(ValueError, match="missing rotation keys"):
        lt.apply(ct, {})
    lower = scheme.rescale(scheme.encrypt(scheme.encode(_values(M)), key))
    with pytest.raises(ValueError, match="level 0"):
        lt.apply(lower, {3: scheme.gen_rotation_key(key, 3)})
