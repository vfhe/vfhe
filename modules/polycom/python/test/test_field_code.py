# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the foldable codes over a field.

Both instantiations share the decoder (round trip plus the degree check),
the fold identity -- folding a codeword equals encoding the folded message,
whole-codeword and per pair -- leaf digests, and parameter validation. The
general code adds what makes it [ZCF24]'s: the encoder is the recursion in
its tables, the tables are distinct and a pure function of the seed, a field
with no 2-adicity is served, the two base encoders agree, and the reported
distance is the paper's recurrence. The Reed-Solomon option keeps the tests
of its structure: the roots' orders and the tower psi_{l-1} = psi_l^2,
agreement with naive evaluation at the bit-reversed negacyclic points, the
`(P(x), P(-x))` pairs.

Every case runs over four fields, one per transform kernel a codeword can go
through: extension fields over a prime below 2^50 and one above it, which
arith's NTT transforms with different kernels, and pseudo-Mersenne fields of
three to six limbs, transformed by arith's `PseudoMersenneNTT`."""

import math

import pytest
from vfhe.arith import Field, FieldVector, PseudoMersenneField
from vfhe.polycom import (
    INSTANTIATIONS,
    FieldFoldableRS,
    bit_reverse,
    foldable_relative_distance,
)
from vfhe.util import parallel

# Extension fields over primes with 2-adicity 20 and 22 (x^2 - w irreducible
# for the given w), and pseudo-Mersenne fields of three to six limbs.
_EXTENSION = {"p50": (562949948178433, 5), "p61": (1152921504577486849, 11)}
_PSEUDO_MERSENNE = {"pmf156": 156, "pmf208": 208, "pmf260": 260, "pmf312": 312}
# 2^61 - 1 has 2-adicity 1: no transform of any length.
_MERSENNE = ((1 << 61) - 1, 3)


def _field(name: str) -> Field:
    if name in _EXTENSION:
        prime, w = _EXTENSION[name]
        return Field(prime, 2, w)
    return PseudoMersenneField.generate(_PSEUDO_MERSENNE[name], two_adicity=10)


@pytest.fixture(params=[*_EXTENSION, *_PSEUDO_MERSENNE])
def field(request):
    return _field(request.param)


@pytest.fixture(params=INSTANTIATIONS)
def instantiation(request):
    return request.param


def _code(field, k0: int = 4, c: int = 4, d: int = 2, **kwargs) -> FieldFoldableRS:
    return FieldFoldableRS(field, k0=k0, c=c, d=d, **kwargs)  # n0 = 16, n_d = 64


def _rs(field, **kwargs) -> FieldFoldableRS:
    return _code(field, instantiation="rs", **kwargs)


def _element(field, value: int):
    """`value` as an element of `field`, whichever implementation it is."""
    return type(field.one)(field, value)


def _random(field, n: int, seed: bytes) -> FieldVector:
    vec = FieldVector(field, n)
    vec.sample_random(seed)
    return vec


def _naive(field, message: FieldVector, x: int):
    """sum_m message[m] * x^m, for an evaluation point x in F_p."""
    p = field.prime
    total = None
    for m, coeff in enumerate(message):
        term = coeff * _element(field, pow(x, m, p))
        total = term if total is None else total + term
    return total


def _folded(field, message: FieldVector, r) -> FieldVector:
    """The message fold the codeword fold must commute with."""
    return FieldVector(
        field,
        [message[2 * i] + r * message[2 * i + 1] for i in range(len(message) // 2)],
    )


# --- both instantiations ---


def test_decode_round_trip_and_degree_check(field, instantiation):
    code = _code(field, instantiation=instantiation)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    assert isinstance(word, FieldVector) and len(word) == code.n_d
    ok, decoded = code.decode(word)
    assert ok and decoded == message
    tampered = word.copy()
    tampered[0] = tampered[0] + field.one
    assert not code.decode(tampered)[0]
    # A list of elements encodes the same as the vector holding them, and
    # encoding does not consume its operand: the same message encodes twice.
    assert code.encode(message.to_list()) == word
    assert code.encode(message) == word


def test_rate_one_code_round_trips(field, instantiation):
    # c = 1: the message already fills the codeword, so nothing is padded and
    # nothing is cut off by the degree check.
    code = _code(field, k0=8, c=1, d=1, instantiation=instantiation)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    assert len(word) == code.n_d == code.k_d
    assert code.decode(word) == (True, message)


def test_fold_commutes_with_message_fold(field, instantiation):
    code = _code(field, instantiation=instantiation)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    r = field.random_element(b"r")
    folded_word = code.fold(word, r, level=code.d)
    assert folded_word == code.encode(_folded(field, message, r))
    # fold_at / fold_pair (the verifier's per-position form) agree with fold.
    for i in range(len(folded_word)):
        assert code.fold_at(word, r, code.d, i) == folded_word[i]


def test_fold_all_the_way_down_stays_a_codeword(field, instantiation):
    code = _code(field, instantiation=instantiation)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    for level in range(code.d, 0, -1):
        r = field.random_element(bytes([level]))
        word = code.fold(word, r, level=level)
        message = _folded(field, message, r)
        assert word == code.encode(message)
    assert len(word) == code.n0
    assert code.decode(word) == (True, message)


def test_leaf_digests(field, instantiation):
    code = _code(field, instantiation=instantiation)
    word = code.encode(_random(field, code.k_d, b"m"))
    digests = code.leaf_digests(word)
    assert len(digests) == 32 * (len(word) // 2)
    for i in range(len(word) // 2):
        assert digests[32 * i : 32 * (i + 1)] == code.leaf_digest(code.pair_at(word, i))
    lo, hi = code.pair_at(word, 0)
    assert code.leaf_digest((hi, lo)) != digests[:32]  # an ordered pair
    with pytest.raises(ValueError, match="whole leaves"):
        code.leaf_digests(word, 3)


def test_parameter_validation(field, instantiation):
    with pytest.raises(ValueError, match="power of two"):
        FieldFoldableRS(field, k0=3, c=8, d=1, instantiation=instantiation)
    with pytest.raises(ValueError, match="d must be at least 1"):
        FieldFoldableRS(field, k0=4, c=4, d=0, instantiation=instantiation)
    code = _code(field, instantiation=instantiation)
    with pytest.raises(ValueError, match="not k0"):
        code.encode(_random(field, 6, b"m"))
    with pytest.raises(ValueError, match="exceeds the level"):
        code.encode(_random(field, 2 * code.k_d, b"m"))
    with pytest.raises(ValueError, match="different field"):
        code.encode(_random(Field(97, 2, 5), code.k_d, b"m"))


def test_short_codeword_round_trips(field, instantiation):
    # n0 = 8 puts the base transform on arith's scalar NTT path, and every
    # level below the vector kernels' padding unit.
    code = FieldFoldableRS(field, k0=2, c=4, d=2, instantiation=instantiation)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    assert len(word) == code.n_d == 32
    assert code.decode(word) == (True, message)
    for level in range(code.d, 0, -1):
        word = code.fold(word, field.random_element(bytes([level])), level=level)
    assert code.decode(word)[0]


def test_fold_agrees_with_the_per_pair_form(field, instantiation):
    """`fold` gives, at every position, what `fold_pair` and `fold_pairs`
    give for that position's pair alone.

    The whole-codeword fold and the one a verifier runs on a single
    authenticated pair are different code paths -- one a kernel over the
    vector, the other element arithmetic -- and a prover and a verifier
    disagreeing about a fold is the failure this catches.
    """
    code = FieldFoldableRS(field, k0=4, c=2, d=6, instantiation=instantiation)
    message = FieldVector(field, code.k_d)
    message.sample_random(b"fold-agreement")
    word = code.encode(message)
    r = field.random_element(b"r")

    for level in range(code.d, 0, -1):
        folded = code.fold(word, r, level=level)
        for i in range(len(folded)):
            lo, hi = code.pair_at(word, i)
            assert folded[i] == code.fold_pair(lo, hi, r, level, i), (
                f"level {level}, {i}"
            )
        positions = list(range(0, len(folded), 3))
        pairs = [code.pair_at(word, i) for i in positions]
        assert code.fold_pairs(
            [lo for lo, _ in pairs], [hi for _, hi in pairs], r, level, positions
        ) == [folded[i] for i in positions]
        word = folded


@pytest.mark.parametrize("twist_field", ["field", "prime"])
def test_fold_fibers_agrees_with_the_fold_chain(field, instantiation, twist_field):
    """Refolding the fiber above a position gives the value the whole-codeword
    fold chain holds there, for every number of folds and starting level, and
    leaves its operand untouched; a fiber read from the codeword is what the
    leaf digests hash."""
    if instantiation == "rs" and twist_field == "prime":
        pytest.skip("the rs code's twists are its evaluation points")
    code = FieldFoldableRS(
        field, k0=4, c=2, d=5, instantiation=instantiation, twist_field=twist_field
    )
    message = _random(field, code.k_d, b"fold-fibers")
    words = {code.d: code.encode(message)}
    challenges = [field.random_element(bytes([level])) for level in range(code.d)]
    for level in range(code.d, 0, -1):
        words[level - 1] = code.fold(words[level], challenges[code.d - level], level)

    for level in range(code.d, 0, -1):
        for steps in range(1, level + 1):
            size = 1 << steps
            below = words[level - steps]
            indices = list(range(0, len(below), 3))
            block = code.fibers_at(words[level], indices, size)
            fibers = [e for j in indices for e in code.fiber_at(words[level], j, size)]
            assert list(block) == fibers
            assert code.check_fibers(block, len(indices), size) is block
            before = FieldVector.concat([block])
            rs = challenges[code.d - level : code.d - level + steps]
            folded = code.fold_fibers(block, rs, level, indices)
            assert folded == below.query(indices), f"level {level}, {steps} folds"
            assert block == before
            digests = code.leaf_digests(words[level], size)
            assert all(
                code.leaf_digests(block, size)[32 * k : 32 * (k + 1)]
                == digests[32 * j : 32 * (j + 1)]
                for k, j in enumerate(indices)
            )

    with pytest.raises(ValueError, match="fibers of 4"):
        code.fold_fibers(FieldVector(field, 6), challenges[:2], code.d, [0, 1])
    with pytest.raises(ValueError, match="folds from level"):
        code.fold_fibers(FieldVector(field, 8), challenges[:3], 2, [0])
    with pytest.raises(ValueError, match=r"vector of 4 .* \(1 fiber\(s\) of 4\)"):
        code.check_fibers(FieldVector(field, 2), 1, 4)
    with pytest.raises(ValueError, match=r"vector of 2 .* \(1 fiber\(s\) of 2\)"):
        code.check_fibers((field.one, field.one), 1, 2)


def test_leaf_digests_go_straight_into_a_tree(field, instantiation):
    """The digests are packed, which is exactly what `Merkle.from_digests`
    reads -- the codeword reaches a root with no object per leaf."""
    from vfhe.crypto import Merkle

    code = FieldFoldableRS(field, k0=4, c=2, d=2, instantiation=instantiation)
    word = code.encode(FieldVector(field, [field(i + 1) for i in range(code.k_d)]))
    digests = code.leaf_digests(word)
    tree = Merkle.from_digests(digests)
    leaves = [digests[i : i + 32] for i in range(0, len(digests), 32)]
    assert len(tree) == len(word) // 2
    assert tree.root == Merkle(leaves, hash=lambda leaf: leaf).root


# --- the general code ---


def test_the_default_is_the_general_code(field):
    code = _code(field)
    assert code.instantiation == "general"
    assert len(code.roots) == 1  # the base transform's, and no other
    with pytest.raises(ValueError, match="instantiation"):
        _code(field, instantiation="fri")


def test_encode_is_the_recursion_in_the_tables(field):
    """`encode_l(m)[2j] = encode_{l-1}(m_even)[j] + encode_{l-1}(m_odd)[j] T_l[j]`
    and the same with `T'_l` at `2j + 1`, written out from the public tables
    against the whole-vector encoder."""
    code = _code(field)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    even = code.encode(message.query(range(0, code.k_d, 2)))
    odd = code.encode(message.query(range(1, code.k_d, 2)))
    twists, twists_odd = code.twists[code.d - 1], code.twists_odd[code.d - 1]
    for j in range(len(even)):
        assert word[2 * j] == even[j] + odd[j] * twists[j]
        assert word[2 * j + 1] == even[j] + odd[j] * twists_odd[j]


def test_twist_tables_are_nonzero_negated_and_seeded(field):
    code = _code(field)
    for level in range(code.d):
        assert len(code.twists[level]) == code.n0 << level
        for t, u in zip(code.twists[level], code.twists_odd[level], strict=True):
            assert t != field.zero and u == -t  # T' = -T, as in the paper
    message = _random(field, code.k_d, b"m")
    same = _code(field, seed=code.seed)
    assert same.twists == code.twists and same.twists_odd == code.twists_odd
    assert same.encode(message) == code.encode(message)
    other = _code(field, seed=b"another public parameter")
    assert other.twists != code.twists
    assert other.encode(message) != code.encode(message)
    # The option has no seeded tables, so the seed changes nothing there.
    assert _rs(field, seed=b"x").encode(message) == _rs(field, seed=b"y").encode(
        message
    )


def test_a_field_without_two_adicity_is_served():
    """Field-agnosticism: with no root of unity of any order the general
    code still encodes, folds and decodes, on a Vandermonde base."""
    field = Field(*_MERSENNE[:1], 2, _MERSENNE[1])
    code = _code(field)
    assert code.roots == []
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    assert code.decode(word) == (True, message)
    r = field.random_element(b"r")
    assert code.fold(word, r, level=code.d) == code.encode(_folded(field, message, r))
    with pytest.raises(ValueError, match="2-adicity"):
        _rs(field)


def test_the_two_base_encoders_agree(field):
    """The transform and the Vandermonde product are encoders of one code:
    the base messages of a message at any level encode to the same codewords
    through either, in the same layout."""
    code = _code(field)
    for level in range(code.d + 1):
        message = _random(field, code.k0 << level, bytes([level]))
        horner = code._base_encode_all(message, level)
        if code._batched is not None:
            assert code._batched.encode_all(message, level) == horner
            assert code._batched.decode_all(horner, level, len(message)) == (
                True,
                message,
            )
        elif level == 0:
            assert code.encode(message) == horner


@pytest.mark.parametrize("twist_field", ["field", "prime"])
def test_encode_batch_is_the_messages_encoded_one_by_one(
    field, instantiation, twist_field
):
    """`count` interleaved messages encode to their codewords end to end, at
    every level, for every count -- the general code's batch is one message
    of more levels stopped early, the RS code's a transform per message."""
    code = _code(field, instantiation=instantiation, twist_field=twist_field)
    for level in range(code.d + 1):
        for count in (1, 2, 8):
            length = code.k0 << level
            messages = [
                _random(field, length, bytes([level, count, c])) for c in range(count)
            ]
            interleaved = FieldVector(
                field, [messages[c][i] for i in range(length) for c in range(count)]
            )
            expected = FieldVector.concat([code.encode(m) for m in messages])
            assert code.encode_batch(interleaved, count) == expected
    with pytest.raises(ValueError, match="power of two"):
        code.encode_batch(_random(field, 3 * code.k0, b"x"), 3)


def test_encode_batch_on_a_vandermonde_base():
    field = Field(*_MERSENNE[:1], 2, _MERSENNE[1])
    code = _code(field)
    assert code._batched is None
    messages = [_random(field, code.k_d, bytes([c])) for c in range(4)]
    interleaved = FieldVector(
        field, [messages[c][i] for i in range(code.k_d) for c in range(4)]
    )
    assert code.encode_batch(interleaved, 4) == FieldVector.concat(
        [code.encode(m) for m in messages]
    )


def test_fold_batch_is_each_codeword_folded_with_its_challenge(field, instantiation):
    code = _code(field, instantiation=instantiation)
    words = [code.encode(_random(field, code.k_d, bytes([c]))) for c in range(3)]
    challenges = [field.random_element(bytes([9, c])) for c in range(3)]
    folded = code.fold_batch(FieldVector.concat(words), challenges, code.d)
    assert folded == FieldVector.concat(
        [code.fold(w, r, code.d) for w, r in zip(words, challenges, strict=True)]
    )
    with pytest.raises(ValueError, match="codewords"):
        code.fold_batch(FieldVector.concat(words), challenges[:2], code.d)


def _same_code(code: FieldFoldableRS, built: FieldFoldableRS, seed: bytes) -> None:
    """`code` encodes, decodes, folds and hashes as `built` does, at every
    level, and reports the same parameters, tables and distance."""
    field = code.field
    assert (code.d, code.k_d, code.n_d) == (built.d, built.k_d, built.n_d)
    assert code.twists == built.twists and code.roots == built.roots
    assert code.base_points == built.base_points
    assert code.relative_distance() == built.relative_distance()
    for level in range(code.d + 1):
        message = _random(field, code.k0 << level, seed + bytes([level]))
        word = code.encode(message)
        assert word == built.encode(message)
        assert bytes(code.leaf_digests(word)) == bytes(built.leaf_digests(word))
        assert code.decode(word) == (True, message)
        batch = FieldVector.concat([message, message])
        assert code.encode_batch(batch, 2) == built.encode_batch(batch, 2)
        if level:
            r = field.random_element(seed + bytes([level, 1]))
            assert code.fold(word, r, level) == built.fold(word, r, level)
            fibers = word.query(range(1 << level))
            assert code.fold_fibers(
                fibers, [r] * level, level, [0]
            ) == built.fold_fibers(fibers, [r] * level, level, [0])
    with pytest.raises(ValueError, match="exceeds"):
        code.encode(_random(field, code.k0 << (code.d + 1), seed))


@pytest.mark.parametrize("twist_field", ["field", "prime"])
def test_truncated_is_the_code_built_with_that_depth(field, instantiation, twist_field):
    options = {"instantiation": instantiation, "twist_field": twist_field}
    deep = _code(field, d=3, **options)
    for depth in range(1, 4):
        _same_code(deep.truncated(depth), _code(field, d=depth, **options), b"t")
    for depth in (0, 4):
        with pytest.raises(ValueError, match="depth"):
            deep.truncated(depth)
    # A truncation of a truncation is the same code again.
    _same_code(deep.truncated(2).truncated(1), _code(field, d=1, **options), b"u")


def test_truncated_on_a_vandermonde_base():
    field = Field(*_MERSENNE[:1], 2, _MERSENNE[1])
    deep = _code(field, d=3)
    assert deep._batched is None
    _same_code(deep.truncated(2), _code(field, d=2), b"v")


def _digests(vector: FieldVector) -> list[bytes]:
    """Return the 32-byte digest of each element of `vector`."""
    digests = vector.hash_elements()
    return [bytes(digests[32 * i : 32 * (i + 1)]) for i in range(len(vector))]


def test_the_vandermonde_base_points_are_distinct_and_nonzero():
    fields = [
        Field(*_MERSENNE[:1], 2, _MERSENNE[1]),
        PseudoMersenneField.generate(260, two_adicity=2),
    ]
    for field in fields:
        for seed in range(4):
            code = _code(field, seed=bytes([seed]) * 32)
            assert code._batched is None
            points = code.base_points
            assert len(points) == code.n0
            points.inverse()  # raises on a zero point
            assert len(set(_digests(points))) == code.n0


def test_a_zero_base_point_is_resampled(monkeypatch):
    """`_sample_points` draws again, under the next attempt's seed, when a
    draw has a zero point: the symbols above a zero point do not depend on
    a base message's higher coefficients."""
    field = Field(*_MERSENNE[:1], 2, _MERSENNE[1])
    sampled = FieldFoldableRS._sampled
    code = _code(field)
    assert code._batched is None
    assert code.base_points == sampled(code, code.n0, b"points", 0)
    attempts: list[int] = []

    def zero_on_the_first_attempt(self, n, tag, attempt, domain=None):
        vector = sampled(self, n, tag, attempt, domain)
        if tag == b"points":
            attempts.append(attempt)
            if attempt == 0:
                vector[3] = field.zero
        return vector

    monkeypatch.setattr(FieldFoldableRS, "_sampled", zero_on_the_first_attempt)
    resampled = _code(field)
    assert attempts == [0, 1]
    assert resampled.base_points == sampled(code, code.n0, b"points", 1)
    resampled.base_points.inverse()
    message = _random(field, resampled.k_d, b"m")
    assert resampled.decode(resampled.encode(message)) == (True, message)


def test_a_field_whose_root_is_off_the_prime_subfield_transforms():
    """2^61 - 1 has 2-adicity 1, but F_(p^2) has roots of unity of every
    two-power order up to 2^61: with ``root_field="field"`` the base
    transform runs in the extension domain, so `roots` (the F_p roots) is
    empty while the encoder is still a transform, and it agrees with the
    Vandermonde product. By default the root must be in F_p, so the same
    field gets the Vandermonde base."""
    field = Field(*_MERSENNE[:1], 2, _MERSENNE[1])
    code = _code(field, root_field="field")
    assert code.roots == [] and code._batched is not None
    assert code._batched.plan.domain == "extension"
    message = _random(field, code.k_d, b"m")
    assert code._batched.encode_all(message, code.d) == code._base_encode_all(
        message, code.d
    )
    default = _code(field)
    assert default.root_field == "prime" and default._batched is None
    assert default.roots == [] and len(default.base_points) == default.n0
    with pytest.raises(ValueError, match="root_field"):
        _code(field, root_field="extension")


def test_zcf24_recurrence_matches_the_paper():
    """[ZCF24, Table 1], every row, at the security parameter each row was
    computed with (the first at 100 bits, the others at 128)."""
    rows = [
        (2**5, 2**20, 16, 31, 100, 0.5044),
        (1, 2**20, 16, 61, 128, 0.484),
        (1, 2**25, 8, 128, 128, 0.557),
        (1, 2**25, 8, 256, 128, 0.728),
    ]
    for k0, k_d, c, field_bits, security_bits, expected in rows:
        d = (k_d // k0).bit_length() - 1
        assert foldable_relative_distance(
            k0, c, d, field_bits, security_bits, bound="zcf24"
        ) == pytest.approx(expected, abs=1e-3)
    with pytest.raises(ValueError, match="field"):
        foldable_relative_distance(4, 4, 2, 1, bound="zcf24")


def test_cccfgs26_bound_is_the_default_and_never_below_zcf24():
    """[CCCFGS26]'s tightening of the same recurrence: it drops the
    `2 (i-1) log2(n0)` term and sharpens `0.6` to `0.585`, so it is at least
    [ZCF24]'s bound everywhere and strictly above it on small fields; on a
    field of at least 2^11 elements it is within 5e-4 of the paper's
    simplified form with `2.002` and `1.001` (the exact form is the tighter
    of the two, by less than that)."""
    cases = [(2**5, 16, 15, 31), (1, 16, 20, 61), (4, 4, 5, 98), (2**8, 4, 8, 180)]
    for k0, c, d, field_bits in cases:
        tight = foldable_relative_distance(k0, c, d, field_bits)
        assert tight == foldable_relative_distance(
            k0, c, d, field_bits, bound="cccfgs26"
        )
        assert tight >= foldable_relative_distance(k0, c, d, field_bits, bound="zcf24")
        # The simplified statement, valid from 2^11 elements on.
        t, n = k0, c * k0
        for _ in range(d):
            n *= 2
            t = 2 * t + (128 + 2.002 * t + 0.585 * n) / (field_bits - 1.001)
        assert tight == pytest.approx(1 - t / n, abs=5e-4)
        assert tight >= 1 - t / n - 1e-12
    assert foldable_relative_distance(1, 16, 20, 61) > (
        foldable_relative_distance(1, 16, 20, 61, bound="zcf24") + 0.01
    )
    assert foldable_relative_distance(1, 1, 1, 61) == 0.0  # rate one: nothing
    with pytest.raises(ValueError, match="field"):
        foldable_relative_distance(4, 4, 2, 1.5)
    with pytest.raises(ValueError, match="bound"):
        foldable_relative_distance(4, 4, 2, 61, bound="tight")


def test_relative_distance_per_instantiation(field):
    """The option reports the exact Reed-Solomon distance of its longest
    level; the general code the recurrence at this field's size, which is
    smaller, and smaller still at a higher security parameter."""
    rs, general = _rs(field, d=5), _code(field, d=5)
    assert rs.relative_distance() == pytest.approx(1 - 1 / rs.c + 1 / rs.n_d)
    assert rs.relative_distance(64) == rs.relative_distance()
    expected = foldable_relative_distance(4, 4, 5, math.log2(field.order), 128)
    assert general.relative_distance() == pytest.approx(expected)
    assert 0 < general.relative_distance() < rs.relative_distance()
    assert general.relative_distance(64) > general.relative_distance(128)
    assert general.relative_distance(bound="zcf24") <= general.relative_distance()


def test_prime_subfield_twists(field):
    """`twist_field="prime"` draws the tables from `F_p`: the fold and the
    encoder agree with the whole-field code's structure (the fold identity,
    the round trip, the per-pair forms), every twist lies in the subfield,
    and the distance bound runs on `log2 p` bits -- over a prime field the
    option is the default code itself."""
    code = _code(field, d=3, twist_field="prime")
    whole = _code(field, d=3)
    assert code.twist_field == "prime" and whole.twists_domain is field
    if field.degree > 1:
        assert code.twists_domain.d == 1 and code.twists_domain.prime == field.prime
        for level in range(code.d):
            assert all(int(t) for t in code.twists[level])  # in F_p, nonzero
        assert code.relative_distance() == pytest.approx(
            foldable_relative_distance(4, 4, 3, math.log2(field.prime), 128)
        )
        assert code.relative_distance() < whole.relative_distance()
    else:
        assert code.twists_domain is field
        message = _random(field, code.k_d, b"m")
        assert code.encode(message) == whole.encode(message)
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    assert code.decode(word) == (True, message)
    r = field.random_element(b"r")
    for level in range(code.d, 0, -1):
        folded = code.fold(word, r, level=level)
        message = _folded(field, message, r)
        assert folded == code.encode(message)
        for i in range(0, len(folded), 5):
            assert code.fold_at(word, r, level, i) == folded[i]
        positions = list(range(0, len(folded), 3))
        pairs = [code.pair_at(word, i) for i in positions]
        assert code.fold_pairs(
            [lo for lo, _ in pairs], [hi for _, hi in pairs], r, level, positions
        ) == [folded[i] for i in positions]
        word = folded
    with pytest.raises(ValueError, match="twist_field"):
        _code(field, twist_field="subfield")


# --- the Reed-Solomon option ---


def test_rs_root_orders_and_level_consistency(field):
    code = _rs(field)
    p = field.prime
    for level, psi in enumerate(code.roots):
        n = code.n0 << level
        assert pow(psi, 2 * n, p) == 1
        assert pow(psi, n, p) == p - 1
    for level in range(code.d, 0, -1):
        assert code.roots[level - 1] == pow(code.roots[level], 2, p)


def test_rs_encode_matches_naive_evaluation(field):
    code = _rs(field)
    message = _random(field, 8, b"m")  # k0 = 4: level 1
    level = code.level_of(message)
    word = code.encode(message)
    n = code.n0 << level
    psi = code.roots[level]
    bits = n.bit_length() - 1
    for j in range(n):
        x = pow(psi, 2 * bit_reverse(j, bits) + 1, field.prime)
        assert word[j] == _naive(field, message, x)


def test_rs_pairs_are_plus_minus(field):
    code = _rs(field)
    p = field.prime
    message = _random(field, code.k_d, b"m")
    word = code.encode(message)
    psi = code.roots[code.d]
    half_bits = (len(word) // 2).bit_length() - 1
    for i in range(len(word) // 2):
        x = pow(psi, 2 * bit_reverse(i, half_bits) + 1, p)
        assert code.twists[code.d - 1][i] == _element(field, x)
        assert code.twists_odd[code.d - 1][i] == _element(field, p - x)
        assert code.pair_at(word, i) == (
            _naive(field, message, x),
            _naive(field, message, p - x),
        )


def test_rs_points_are_distinct_at_every_level(field):
    """The exact distance the option reports holds only because every level
    is an RS code on distinct points: if a level's evaluation points ever
    collided, the code would not be MDS there and the number would be an
    overstatement rather than a bound."""
    code = _rs(field, d=5)
    p = field.prime
    for level in range(code.d + 1):
        n, k = code.n0 << level, code.k0 << level
        points = {pow(code.roots[level], 2 * i + 1, p) for i in range(n)}
        assert len(points) == n, f"level {level} repeats an evaluation point"
        assert code.relative_distance() <= 1 - k / n + 1 / n


def test_rs_needs_the_two_adicity(field):
    with pytest.raises(ValueError, match="2-adicity"):
        # n_d = 2^24 needs order 2^25; every test field is far below that.
        FieldFoldableRS(field, k0=1 << 22, c=2, d=1, instantiation="rs")


def test_rs_over_a_field_arith_cannot_transform_raises():
    class _Unsupported:  # an implementation with no NTT behind it
        two_adicity = 32

    with pytest.raises(NotImplementedError, match="no Reed-Solomon transform"):
        FieldFoldableRS(_Unsupported(), k0=4, c=4, d=2, instantiation="rs")  # pyright: ignore[reportArgumentType]


def _at_thread_limits(compute) -> list:
    """`compute()` at the default limit of one thread, then at 8."""
    results = []
    try:
        for limit in (1, 8):
            parallel.set_num_threads(limit)
            results.append(compute())
    finally:
        parallel.set_num_threads()
    return results


@pytest.mark.parametrize("name", list(_EXTENSION))
def test_rs_kernels_agree_at_any_thread_limit(name):
    """The extension-field transforms run their coefficient planes on
    separate threads once the limit is raised and a plane is above the
    chunk grain (2^16 words). The codeword, the decoded message and the
    degree check are the same at every limit, and a failure confined to the
    last plane is still found."""
    field = _field(name)
    code = _rs(field, k0=1024, c=32, d=1)  # n_d = 2^16
    message = _random(field, code.k_d, b"m")
    serial, threaded = _at_thread_limits(lambda: code.encode(message))
    assert serial == threaded
    for ok, decoded in _at_thread_limits(lambda: code.decode(serial)):
        assert ok and decoded == message
    for coefficients in ([1], [0, 1]):
        tampered = FieldVector.concat([serial])
        tampered[7] = tampered[7] + type(field.one)(field, coefficients)
        decoded = _at_thread_limits(lambda t=tampered: code.decode(t))
        assert not any(ok for ok, _ in decoded)
