# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Reed-Solomon pad commitment: zero-knowledge runs of the
sumcheck, a product sumcheck and a lookup proven with it and verified by a
verifier that shares nothing with the prover, the rejection of every changed
message and of an answer that is not the committed combination, and the
scheme's encoding and parameters."""

from __future__ import annotations

import math
from typing import Any, cast

import pytest
from vfhe.arith import (
    MLE,
    Field,
    FieldVector,
    MLE_Variable,
    Polynomial,
    PseudoMersenneField,
    Ring,
)
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    MessageSpace,
    OracleKind,
    Proof,
    Protocol,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    ZK_Verifier,
)
from vfhe.piop.protocols import LogUpGKR, Sumcheck, SumcheckProd, VirtualEval
from vfhe.piop.relations import Relation_Lookup, Relation_Sum, Relation_SumProd
from vfhe.piop.zero_knowledge import ExposedMessageSpace
from vfhe.polycom import InterleavedReedSolomonCommitment
from vfhe.polycom import pad_commitment as pad_commitment_module

FIELDS = ["pmf", "extension", "quadratic"]

#: Enough queries that a difference between codewords at every position,
#: or at a quarter of them, is caught but with negligible probability.
MANY_QUERIES = 64


#: The 61-bit Mersenne prime. It is 3 mod 4, so -1 is not a square and
#: `x^2 + 1` is irreducible over it.
P61 = (1 << 61) - 1


def _field(name: str) -> Field:
    if name == "quadratic":
        return Field(P61, degree=2, w=P61 - 1)
    return Field(2**255 - 19 if name == "pmf" else P61)


@pytest.fixture(params=FIELDS)
def field(request) -> Field:
    """A pseudo-Mersenne prime field, a scalar prime field (an extension of
    degree one) and its extension of degree two."""
    return _field(request.param)


def _ring() -> Ring:
    return Ring(1024, prime_size=[49], split_degree=4)


def _element(domain: Any, value: int) -> Any:
    if isinstance(domain, Field):
        return domain(value)
    return Polynomial(domain).from_array([value])


def _table(domain: Any, variables: list, entries: list) -> MLE:
    if isinstance(domain, Field):
        return MLE(
            field=domain, variables=variables, evaluations=[domain(e) for e in entries]
        )
    return MLE(ring=domain, variables=variables, evaluations=entries)


def _sum_statement(domain: Any, shift: int = 0) -> Statement:
    """`sum_b f(b) = 1 + 2 + ... + 8`, plus `shift` to make it false."""
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    entries = list(range(1, 9))
    f = _table(domain, variables, entries)
    value = _element(domain, sum(entries) + shift)
    return Statement(Relation_Sum(), oracles=[TableOracle(f)], value=value)


def _product_statement(domain: Any, shift: int = 0) -> Statement:
    """`sum_b f(b) g(b)` over two variables, plus `shift`."""
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    tables = [[1, 2, 3, 4], [5, 6, 7, 8]]
    total = sum(a * b for a, b in zip(*tables, strict=True))
    oracles = [TableOracle(_table(domain, x, e)) for e in tables]
    value = _element(domain, total + shift)
    return Statement(Relation_SumProd(), oracles=oracles, value=value)


def _iop(domain: Any, scheme: Any) -> IOP:
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_SumProd, SumcheckProd())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def _tampered(domain: Any, value: Any) -> Any:
    """Return `value`, a prover message, changed in one place.

    A byte string gets its first byte flipped. A vector, an element or a
    tuple gets one added to its first entry; in a tuple of parts, such as
    an answer, that is the first entry of the first part that is not empty.
    A vector is copied, never written to.
    """
    if isinstance(value, bytes):
        return bytes([value[0] ^ 1]) + value[1:]
    if isinstance(value, FieldVector):
        changed = value.copy()
        changed[0] = changed[0] + value.field(1)
        return changed
    if isinstance(value, tuple):
        for i, part in enumerate(value):
            if not (isinstance(part, tuple) and not part):
                return (*value[:i], _tampered(domain, part), *value[i + 1 :])
        raise ValueError("an empty message cannot be changed")
    return value + _element(domain, 1)


def _exposed_space(iop: IOP, statement: Statement) -> ExposedMessageSpace:
    verifier = cast("ZK_Verifier", iop.verifier)
    return iop.loop.run_until_complete(verifier.exposed_message_space(statement))


# --- honest runs --------------------------------------------------------------


STATEMENTS = {"sumcheck": _sum_statement, "product": _product_statement}


@pytest.mark.parametrize("kind", list(STATEMENTS))
@pytest.mark.parametrize("repetitions", [1, 2])
def test_an_honest_run_is_accepted(field, kind, repetitions):
    statement = STATEMENTS[kind](field)
    prover = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    proof = _iop(field, prover).prove(statement)
    if kind == "product":
        assert "zk/supplied" in proof.labels
        assert "zk/product0" in proof.labels
    verifier = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    assert _iop(field, verifier).verify(statement, proof)


def test_an_honest_run_with_the_default_parameters_is_accepted(field):
    statement = _product_statement(field)
    proof = _iop(field, InterleavedReedSolomonCommitment()).prove(statement)
    assert _iop(field, InterleavedReedSolomonCommitment()).verify(statement, proof)


@pytest.mark.parametrize("kind", list(STATEMENTS))
def test_a_false_claim_is_rejected(field, kind):
    statement = STATEMENTS[kind](field, shift=1)
    proof = _iop(field, InterleavedReedSolomonCommitment(queries=5)).prove(statement)
    assert not _iop(field, InterleavedReedSolomonCommitment(queries=5)).verify(
        statement, proof
    )


def test_the_proof_holds_one_opening_per_commitment(field):
    scheme = InterleavedReedSolomonCommitment(queries=5, repetitions=2)
    iop = _iop(field, scheme)
    proof = iop.prove(_product_statement(field))
    openings = [label for label in proof.labels if label.endswith("/opening")]
    assert openings == ["zk/pad/opening", "zk/mask0/opening", "zk/mask1/opening"]
    # They come last, after the answers.
    assert proof.labels[-3:] == tuple(openings)
    assert proof.labels.index("zk/answer1") < proof.labels.index("zk/pad/opening")
    # The opened positions are a challenge, drawn and not sent.
    assert "zk/queries" in iop.transcript.order
    assert "zk/queries" not in proof.labels
    # Each opening is the symbols of the one domain, the salts and the
    # multiproof, at the `queries` positions.
    exposed_space = _exposed_space(_iop(field, scheme), _product_statement(field))
    depth = scheme.length(exposed_space).bit_length() - 1
    for label in openings:
        symbols, salts, multiproof = dict(proof.messages)[label]
        assert isinstance(symbols, FieldVector) and len(symbols) == 5
        assert len(salts) == 32 * 5
        assert 0 < len(multiproof) <= 32 * 5 * depth
        assert len(multiproof) % 32 == 0
    # The prover keeps no state for the scheme once the proof is made.
    assert not any(
        isinstance(key, tuple) and key and key[0] is scheme
        for key in iop.prover.witnesses
    )


# --- lookups ----------------------------------------------------------------

BETA = 8
NUM_VARS = 6


def _lookup_field() -> Field:
    return PseudoMersenneField.generate(260, two_adicity=8)


def _lookup_statement(field: Field, values: list[int]) -> Statement:
    variables = [MLE_Variable(f"m{i}") for i in range(NUM_VARS)]
    table = MLE(
        field=field, variables=variables, evaluations=[field(v) for v in values]
    )
    return Statement(Relation_Lookup(BETA), oracles=[TableOracle(table)])


def _bounded() -> list[int]:
    """Return the oracle's entries, each below `BETA`, every value met."""
    return [(5 * i + 3) % BETA for i in range(1 << NUM_VARS)]


def _lookup_iop(field: Field, scheme: Any) -> IOP:
    iop = IOP(domain=field, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_Lookup, LogUpGKR(field))
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_lookup_is_proven_and_verified(repetitions):
    field = _lookup_field()
    statement = _lookup_statement(field, _bounded())
    scheme = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    proof = _lookup_iop(field, scheme).prove(statement)
    assert "zk/supplied" in proof.labels
    other = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    assert _lookup_iop(field, other).verify(statement, proof)

    out_of_range = _lookup_statement(field, [*_bounded()[:-1], BETA])
    proof = _lookup_iop(field, scheme).prove(out_of_range)
    assert not _lookup_iop(field, other).verify(out_of_range, proof)


# --- the verifier shares nothing ----------------------------------------------


@pytest.mark.parametrize(
    "parameters",
    [{"queries": 6}, {"inverse_rate": 8}, {"repetitions": 2}],
    ids=["queries", "inverse_rate", "repetitions"],
)
def test_a_verifier_with_other_parameters_rejects(field, parameters):
    statement = _product_statement(field)
    proof = _iop(field, InterleavedReedSolomonCommitment(queries=5)).prove(statement)
    same = InterleavedReedSolomonCommitment(queries=5)
    assert _iop(field, same).verify(statement, proof)
    other = InterleavedReedSolomonCommitment(**{"queries": 5, **parameters})
    assert not _iop(field, other).verify(statement, proof)


# --- changed messages -------------------------------------------------------

# A proof of the product sumcheck with one repetition has 11 messages: the
# pad, two round messages and the final values, the supplied entry, the
# mask, the target, the product coefficients, the answer and two openings.
PRODUCT_MESSAGES = 11


@pytest.fixture(scope="module", params=FIELDS)
def product_proof(request) -> tuple[Field, Proof]:
    """One proof of the product sumcheck with many queries, shared by the
    tests that change it: each changes a copy of one message."""
    field = _field(request.param)
    scheme = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    proof = _iop(field, scheme).prove(_product_statement(field))
    return field, proof


def _verifies(field: Field, messages: list) -> bool:
    scheme = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    return _iop(field, scheme).verify(_product_statement(field), Proof(messages))


def test_the_shared_proof_is_accepted(product_proof):
    field, proof = product_proof
    assert len(proof.labels) == PRODUCT_MESSAGES
    assert _verifies(field, list(proof.messages))


@pytest.mark.parametrize("position", range(PRODUCT_MESSAGES))
def test_a_changed_message_is_rejected(product_proof, position):
    field, proof = product_proof
    messages = list(proof.messages)
    label, value = messages[position]
    messages[position] = (label, _tampered(field, value))
    assert not _verifies(field, messages)


OPENING_PARTS = {"symbol": 0, "salt": 1, "path": 2}


@pytest.mark.parametrize("label", ["zk/pad/opening", "zk/mask0/opening"])
@pytest.mark.parametrize("part", list(OPENING_PARTS))
@pytest.mark.parametrize("index", [0, -1], ids=["first", "last"])
def test_a_changed_opening_is_rejected(product_proof, label, part, index):
    field, proof = product_proof
    messages = list(proof.messages)
    position = proof.labels.index(label)
    opening = list(messages[position][1])
    value = opening[OPENING_PARTS[part]]
    if isinstance(value, bytes):
        changed = bytearray(value)
        changed[index] ^= 1
        opening[OPENING_PARTS[part]] = bytes(changed)
    else:
        changed = value.copy()
        changed[index] = changed[index] + field(1)
        opening[OPENING_PARTS[part]] = changed
    messages[position] = (label, tuple(opening))
    assert not _verifies(field, messages)


def test_a_missing_opening_is_rejected(product_proof):
    field, proof = product_proof
    messages = [m for m in proof.messages if m[0] != "zk/mask0/opening"]
    assert not _verifies(field, messages)


class _CommitsAnotherPad(InterleavedReedSolomonCommitment):
    """Commits, as the pad, to another vector than the one the prover masks
    its messages with: its first entry is doubled."""

    def commit(self, iop, label, exposed_space, vector):
        if label == "zk/pad":
            first = vector[0]
            vector = ((first[0] + first[0], *first[1:]), *vector[1:])
        super().commit(iop, label, exposed_space, vector)


@pytest.mark.parametrize("kind", list(STATEMENTS))
def test_an_answer_that_is_not_the_committed_combination_is_rejected(field, kind):
    # The statement is true and every test holds for the pad the prover
    # used, so only the combination test at the opened positions can tell.
    statement = STATEMENTS[kind](field)
    cheat = _CommitsAnotherPad(queries=MANY_QUERIES)
    proof = _iop(field, cheat).prove(statement)
    verifier = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    assert not _iop(field, verifier).verify(statement, proof)
    # The same setup with the honest scheme is accepted.
    honest = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    proof = _iop(field, honest).prove(statement)
    assert _iop(field, verifier).verify(statement, proof)


# --- two fields in one run ---------------------------------------------------


class _Relation_Both(Relation):
    """`sum f1 f2 = values[0]` over one field and `sum g1 g2 = values[1]`
    over another: two product sums in one statement, whose oracles are
    `f1, f2, g1, g2`."""

    name = "both"
    fields = ("oracles", "values")

    def check(self, statement: Statement) -> bool:
        return all(half.check() for half in _halves(statement))


def _halves(statement: Statement, make: Any = None) -> list[Statement]:
    """Return the two product sums `statement` claims, the first field's
    first. `make(oracles, value)` builds each; by default it is a statement
    of `Relation_SumProd` of its own."""
    f1, f2, g1, g2 = statement.oracles

    def own(oracles: list, value: Any) -> Statement:
        return Statement(Relation_SumProd(), oracles=oracles, value=value)

    build = make or own
    return [build([f1, f2], statement.values[0]), build([g1, g2], statement.values[1])]


class _Split(Protocol):
    """Reduces a `_Relation_Both` statement to its two product sums."""

    reduces_from = _Relation_Both
    reduces_to = (Relation_SumProd,)

    def _split(self, statements: list[Statement]) -> list[Statement]:
        (statement,) = statements

        def make(oracles: list, value: Any) -> Statement:
            return self.reduce([statement], oracles=oracles, value=value)

        return _halves(statement, make)

    async def prove(self, prover, statements):
        return self._split(statements)

    async def verify(self, verifier, statements):
        return self._split(statements)


def _two_fields() -> tuple[Field, Field]:
    return _field("pmf"), _field("extension")


def _both_statement(
    first: Field, second: Field, shifts: tuple[int, int] = (0, 0)
) -> Statement:
    """Return the claim that `sum f g = 70`, for `f = (1, 2, 3, 4)` and
    `g = (5, 6, 7, 8)`, over `first` and over `second`, plus `shifts[0]`
    and `shifts[1]` to make a half false."""
    tables = [[1, 2, 3, 4], [5, 6, 7, 8]]
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    y = [MLE_Variable("y0"), MLE_Variable("y1")]
    oracles = [TableOracle(_table(first, x, e)) for e in tables]
    oracles += [TableOracle(_table(second, y, e)) for e in tables]
    values = (first(70 + shifts[0]), second(70 + shifts[1]))
    return Statement(_Relation_Both(), oracles=oracles, values=values)


def _both_iop(first: Field, scheme: Any) -> IOP:
    iop = IOP(domain=first, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(_Relation_Both, _Split())
    iop.register(Relation_SumProd, SumcheckProd())
    return iop


@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_run_over_two_fields_is_accepted(repetitions):
    first, second = _two_fields()
    statement = _both_statement(first, second)
    prover = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    iop = _both_iop(first, prover)
    proof = iop.prove(statement)
    exposed_space = _exposed_space(_both_iop(first, prover), statement)
    assert exposed_space.domains() == [first, second]
    # One codeword per field under one tree: an opening holds the symbols
    # of each field, then the salts and the paths.
    first_symbols, second_symbols, _, _ = dict(proof.messages)["zk/pad/opening"]
    assert first_symbols.field is first and second_symbols.field is second
    verifier = InterleavedReedSolomonCommitment(queries=5, repetitions=repetitions)
    assert _both_iop(first, verifier).verify(statement, proof)


@pytest.mark.parametrize("shifts", [(1, 0), (0, 1)], ids=["first", "second"])
def test_a_false_claim_in_one_of_two_fields_is_rejected(shifts):
    first, second = _two_fields()
    statement = _both_statement(first, second, shifts)
    proof = _both_iop(first, InterleavedReedSolomonCommitment(queries=5)).prove(
        statement
    )
    verifier = InterleavedReedSolomonCommitment(queries=5)
    assert not _both_iop(first, verifier).verify(statement, proof)


@pytest.mark.parametrize("part", [0, 1], ids=["first", "second"])
def test_a_wrong_pad_in_one_of_two_fields_is_rejected(part):
    # The pad is changed in the part of one field only: the first round
    # message of the sumcheck of that field.
    first, second = _two_fields()
    statement = _both_statement(first, second)
    labels = list(
        _exposed_space(_both_iop(first, IdealPadCommitment()), statement).spaces
    )
    target = labels.index(f"sumcheckprod/{part}/g0")

    class _CommitsAnotherPadPart(InterleavedReedSolomonCommitment):
        def commit(self, iop, label, exposed_space, vector):
            if label == "zk/pad":
                own = vector[target]
                changed = (own[0] + own[0], *own[1:])
                vector = (*vector[:target], changed, *vector[target + 1 :])
            super().commit(iop, label, exposed_space, vector)

    verifier = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    cheat = _CommitsAnotherPadPart(queries=MANY_QUERIES)
    proof = _both_iop(first, cheat).prove(statement)
    assert not _both_iop(first, verifier).verify(statement, proof)
    honest = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    proof = _both_iop(first, honest).prove(statement)
    assert _both_iop(first, verifier).verify(statement, proof)


# --- rings ------------------------------------------------------------------


def test_a_run_over_a_ring_is_refused():
    ring = _ring()
    statement = _sum_statement(ring)
    scheme = InterleavedReedSolomonCommitment(queries=5)
    with pytest.raises(NotImplementedError, match="for fields"):
        _iop(ring, scheme).prove(statement)


class _IdealWithTheDigestOf(IdealPadCommitment):
    """The ideal scheme, seeding the chain and asking for encoding
    randomness as the Reed-Solomon one does, so that its proof reaches the
    Reed-Solomon verifier's combination test."""

    def __init__(self, other: InterleavedReedSolomonCommitment):
        super().__init__()
        self.other = other
        self.encoding_randomness = other.encoding_randomness

    def digest(self) -> bytes:
        return self.other.digest()


def test_a_verifier_over_a_ring_is_refused():
    ring = _ring()
    statement = _sum_statement(ring)
    scheme = InterleavedReedSolomonCommitment(queries=5)
    proof = _iop(ring, _IdealWithTheDigestOf(scheme)).prove(statement)
    with pytest.raises(NotImplementedError, match="for fields"):
        _iop(ring, scheme).verify(statement, proof)


# --- fields of small characteristic -----------------------------------------

#: Enough opened positions for a codeword longer than the characteristic
#: of `_small_characteristic_field`.
MANY_POSITIONS = 1100


def _small_characteristic_field() -> Field:
    """Return `F_(4099^2)`: more elements than a codeword of 8192 symbols
    has, and a characteristic below that length. (2 is not a square modulo
    4099.)"""
    return Field(4099, 2, 2)


def test_the_points_of_a_small_characteristic_repeat():
    field = _small_characteristic_field()
    points = pad_commitment_module._points(field, range(2 * 4099)).to_list()
    assert points[:4099] == points[4099:]
    assert len(set(map(str, points))) == 4099


def test_a_run_over_a_field_of_small_characteristic_is_refused():
    field = _small_characteristic_field()
    statement = _sum_statement(field)
    scheme = InterleavedReedSolomonCommitment(queries=MANY_POSITIONS)
    iop = _iop(field, scheme)
    length = scheme.length(_exposed_space(iop, statement))
    assert field.prime <= length < field.order
    with pytest.raises(ValueError, match=f"characteristic above {length}"):
        iop.prove(statement)


def test_a_verifier_over_a_field_of_small_characteristic_is_refused():
    field = _small_characteristic_field()
    statement = _sum_statement(field)
    scheme = InterleavedReedSolomonCommitment(queries=MANY_POSITIONS)
    proof = _iop(field, _IdealWithTheDigestOf(scheme)).prove(statement)
    with pytest.raises(ValueError, match="characteristic above"):
        _iop(field, scheme).verify(statement, proof)


def test_a_short_codeword_over_that_field_is_accepted():
    # The characteristic, not the field, is what a codeword must stay below.
    field = _small_characteristic_field()
    statement = _sum_statement(field)
    scheme = InterleavedReedSolomonCommitment(queries=5)
    proof = _iop(field, scheme).prove(statement)
    assert _iop(field, InterleavedReedSolomonCommitment(queries=5)).verify(
        statement, proof
    )


# --- the encoding and the parameters ----------------------------------------


def _hand_exposed_space(
    first: Field, second: Field | None, encoding_randomness: int
) -> ExposedMessageSpace:
    """Return an exposed message space with three elements of `first` and,
    when `second` is given, a vector of four entries over it."""
    exposed_space = ExposedMessageSpace(first, encoding_randomness=encoding_randomness)
    exposed_space.spaces["a"] = MessageSpace.elements(first, 3)
    if second is not None:
        exposed_space.spaces["b"] = MessageSpace.vector(second, 4)
    return exposed_space


def test_the_coefficients_are_the_entries_then_the_encoding_randomness(field):
    scheme = InterleavedReedSolomonCommitment(queries=5)
    exposed_space = _hand_exposed_space(field, None, scheme.encoding_randomness)
    vector = exposed_space.sample()
    (coefficients,) = scheme.coefficients(exposed_space, vector)
    assert isinstance(coefficients, FieldVector) and coefficients.field == field
    assert len(coefficients) == 3 + scheme.encoding_randomness
    assert list(coefficients) == [*vector[0], *vector[-1][0]]
    # The encoding randomness is the last `encoding_randomness` coefficients.
    assert list(coefficients)[-scheme.encoding_randomness :] == list(vector[-1][0])


def test_the_coefficients_are_one_vector_per_domain():
    first, second = _field("pmf"), _field("extension")
    scheme = InterleavedReedSolomonCommitment(queries=5)
    exposed_space = _hand_exposed_space(first, second, scheme.encoding_randomness)
    assert exposed_space.domains() == [first, second]
    vector = exposed_space.sample()
    a, b, _, _, encoding_randomness = vector
    coefficients = scheme.coefficients(exposed_space, vector)
    assert [c.field for c in coefficients] == [first, second]
    assert [len(c) for c in coefficients] == [3 + 5, 4 + 5]
    assert list(coefficients[0]) == [*a, *encoding_randomness[0]]
    assert list(coefficients[1]) == [*b, *encoding_randomness[1]]


def test_the_coefficients_over_a_ring_are_not_encoded():
    ring = _ring()
    exposed_space = ExposedMessageSpace(ring, encoding_randomness=2)
    exposed_space.spaces["a"] = MessageSpace.elements(ring, 2)
    scheme = InterleavedReedSolomonCommitment(queries=2)
    with pytest.raises(NotImplementedError, match="for fields"):
        scheme.coefficients(exposed_space, exposed_space.sample())


@pytest.mark.parametrize("inverse_rate", [2, 4, 8])
@pytest.mark.parametrize("queries", [1, 5, 29])
def test_the_length_is_the_least_power_of_two_for_the_rate(inverse_rate, queries):
    first, second = _field("pmf"), _field("extension")
    scheme = InterleavedReedSolomonCommitment(
        queries=queries, inverse_rate=inverse_rate
    )
    exposed_space = _hand_exposed_space(first, second, scheme.encoding_randomness)
    longest = 4 + queries
    m = scheme.length(exposed_space)
    assert m & (m - 1) == 0
    assert inverse_rate * longest <= m < 2 * inverse_rate * longest


@pytest.mark.parametrize("repetitions", [1, 2])
def test_the_soundness_error_follows_its_formula(repetitions):
    first, second = _field("pmf"), _field("extension")
    scheme = InterleavedReedSolomonCommitment(queries=7, repetitions=repetitions)
    exposed_space = _hand_exposed_space(first, second, scheme.encoding_randomness)
    # K = 4 + 7 = 11 coefficients at most, so m = 64 and d = 54; D = 17 is
    # the largest with 3 D < d; the smallest field is 2^61 - 1.
    m, k = 64, 11
    assert scheme.length(exposed_space) == m
    d = m - k + 1
    far = 17
    assert 3 * far < d <= 3 * (far + 1)
    expected = ((far + 2) / ((1 << 61) - 1)) ** repetitions + (1 - (far + 1) / m) ** 7
    assert scheme.soundness_error(exposed_space) == pytest.approx(expected, rel=1e-12)


def test_the_default_queries_meet_the_security_target():
    scheme = InterleavedReedSolomonCommitment()
    assert scheme.queries == 309 and scheme.encoding_randomness == 309
    assert scheme.inverse_rate == 4 and scheme.repetitions == 1
    # The rule: the fewest queries for which ((2 + 1/r) / 3)^queries is at
    # most 2^-bits.
    for bits, rate in [(128, 4), (80, 2), (100, 8)]:
        queries = InterleavedReedSolomonCommitment(
            security_bits=bits, inverse_rate=rate
        ).queries
        miss = (2 + 1 / rate) / 3
        assert queries * -math.log2(miss) >= bits
        assert (queries - 1) * -math.log2(miss) < bits
    assert InterleavedReedSolomonCommitment(queries=5).encoding_randomness == 5


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"inverse_rate": 1}, "inverse_rate"),
        ({"repetitions": 0}, "repetition"),
        ({"queries": 0}, "queries"),
        ({"security_bits": 0}, "queries"),
    ],
)
def test_the_constructor_refuses_bad_parameters(parameters, message):
    with pytest.raises(ValueError, match=message):
        InterleavedReedSolomonCommitment(**parameters)


def test_the_digest_changes_with_each_parameter():
    base = InterleavedReedSolomonCommitment(queries=5)
    assert base.digest() == InterleavedReedSolomonCommitment(queries=5).digest()
    others = [
        InterleavedReedSolomonCommitment(queries=6),
        InterleavedReedSolomonCommitment(queries=5, inverse_rate=8),
        InterleavedReedSolomonCommitment(queries=5, repetitions=2),
    ]
    digests = {base.digest(), *(o.digest() for o in others)}
    assert len(digests) == 4
    # The security target only sets the default queries.
    assert InterleavedReedSolomonCommitment(security_bits=64).digest() != (
        InterleavedReedSolomonCommitment().digest()
    )
    assert InterleavedReedSolomonCommitment(queries=5, security_bits=64).digest() == (
        base.digest()
    )
    # It is not the ideal scheme's.
    assert base.digest() != IdealPadCommitment().digest()
