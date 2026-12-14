# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for basefold with hiding commitments over a field: the commitment
and its opening, the encoding randomness and the hiding of any half of the
opened symbols, evaluation proofs of one or several claims at one or several
points in plain runs, the rejection of every changed message, and
zero-knowledge runs whose basefold messages are shielded and whose claimed
values are masked. Each case runs over an extension field and a
pseudo-Mersenne field, the two field implementations with the transforms of
the Reed-Solomon code."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from vfhe.arith import MLE, Field, FieldVector, MLE_Variable, PseudoMersenneField, Ring
from vfhe.crypto import Merkle
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    Proof,
    Protocol,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    element_digest,
)
from vfhe.piop.protocols import Sumcheck, SumcheckProd
from vfhe.piop.relations import Relation_Sum, Relation_SumProd
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    FieldFoldableRS,
    FoldableRS,
    InterleavedReedSolomonCommitment,
    LayerAnswers,
    query_positions,
)
from vfhe.polycom import basefold as basefold_module
from vfhe.polycom.basefold import BasefoldOpening

if TYPE_CHECKING:
    from vfhe.piop.zero_knowledge import MaskedTranscript

_PRIME, _W = 562949948178433, 5  # 50 bits, 2-adicity 20; x^2 - 5 irreducible

FIELDS = ["extension", "pseudo-mersenne"]

# The code encodes K_D = K0 << D = 32 coefficients, so the scheme commits to
# tables of 16 entries, over 4 variables.
K0, C, D = 4, 4, 3
NUM_VARS = 4
REP = 4

#: Enough queries that a difference between codewords at a quarter of the
#: positions is caught but with negligible probability.
MANY_QUERIES = 64


def _field(name: str) -> Field:
    if name == "extension":
        return Field(_PRIME, 2, _W)
    return PseudoMersenneField.generate(260, two_adicity=10)


@pytest.fixture(params=FIELDS)
def field(request) -> Field:
    """An extension field and a pseudo-Mersenne field."""
    return _field(request.param)


def _code(field: Field, d: int = D) -> FieldFoldableRS:
    return FieldFoldableRS(field, k0=K0, c=C, d=d, instantiation="rs")


def _scheme(field: Field, schedule: list[int] | None = None) -> Basefold:
    return Basefold(_code(field), schedule, hiding=True)


VARIABLES = [MLE_Variable(f"x{i}") for i in range(8)]


def _table(field: Field, seed: bytes, num_vars: int = NUM_VARS) -> MLE:
    """A table of `2^num_vars` entries expanded from `seed`."""
    table = FieldVector(field, 1 << num_vars)
    table.sample_random(seed)
    return MLE(field=field, variables=VARIABLES[:num_vars], evaluations=table)


def _point(field: Field, seed: str = "point") -> dict:
    return {
        var: field.random_element(f"{seed}-{i}".encode())
        for i, var in enumerate(VARIABLES[:NUM_VARS])
    }


def _value(f: MLE, point: dict) -> Any:
    return f.evaluate(point, in_place=False).constant()


# --- the commitment ---------------------------------------------------------


def test_a_commitment_opens_to_its_table(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, opening = scheme.commit(f)
    assert isinstance(opening, BasefoldOpening)
    assert scheme.hiding and scheme.committed_table_size == scheme.code.k_d // 2
    assert opening.tree.salts is not None
    assert scheme.open(oracle.commitment, f, opening)
    # Another table of the same size.
    assert not scheme.open(oracle.commitment, _table(field, b"g"), opening)


def test_an_opening_with_a_changed_salt_does_not_open(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, opening = scheme.commit(f)
    assert opening.tree.salts is not None
    digests = scheme.code.leaf_digests(opening.word, 1 << scheme.schedule[0])
    salts = _flip(opening.tree.salts)
    changed = BasefoldOpening(
        opening.polynomial, opening.word, Merkle.salted(digests, salts)
    )
    assert not scheme.open(oracle.commitment, f, changed)
    # The same rebuilt with the opening's own salts opens.
    same = Merkle.salted(digests, opening.tree.salts)
    assert scheme.open(
        oracle.commitment, f, BasefoldOpening(opening.polynomial, opening.word, same)
    )


def test_an_opening_with_changed_randomness_does_not_open(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, opening = scheme.commit(f)
    table = opening.polynomial.table.copy()
    last = len(table) - 1
    table[last] = table[last] + field.one
    polynomial = MLE(
        field=field, variables=opening.polynomial.variables, evaluations=table
    )
    changed = BasefoldOpening(polynomial, opening.word, opening.tree)
    assert not scheme.open(oracle.commitment, f, changed)


def test_a_commitment_does_not_open_without_its_opening(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    with pytest.raises(TypeError):
        scheme.open(oracle.commitment, f)


def test_two_commitments_to_one_table_differ(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    first, _ = scheme.commit(f)
    second, _ = scheme.commit(f)
    assert first.commitment.root != second.commitment.root


def test_the_scheme_needs_the_reed_solomon_instantiation(field):
    with pytest.raises(ValueError, match="Reed-Solomon"):
        Basefold(FieldFoldableRS(field, k0=K0, c=C, d=D), hiding=True)
    ring = Ring(1024, prime_size=[49], split_degree=4)
    with pytest.raises(ValueError, match="Reed-Solomon"):
        Basefold(FoldableRS(ring, k0=K0, c=C, d=D), hiding=True)


def test_a_table_of_the_wrong_size_is_refused(field):
    scheme = _scheme(field)
    for num_vars in (NUM_VARS - 1, NUM_VARS + 1):
        with pytest.raises(ValueError, match="commits to 16"):
            scheme.commit(_table(field, b"f", num_vars))


def test_the_evaluation_protocol_refuses_a_large_rep(field):
    scheme = _scheme(field)
    assert BasefoldEval(scheme, rep=REP).has_shielded_messages
    assert not BasefoldEval(Basefold(_code(field)), rep=REP).has_shielded_messages
    # One proof opens rep << schedule[0] symbols, at most K_D / 2 = 16.
    BasefoldEval(scheme, rep=8)
    with pytest.raises(ValueError, match="encoding randomness"):
        BasefoldEval(scheme, rep=9)
    with pytest.raises(ValueError, match="encoding randomness"):
        BasefoldEval(_scheme(field, [2, 1]), rep=5)


# --- the encoding randomness ------------------------------------------------


def test_the_committed_table_is_the_table_then_uniform_entries(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    _, first = scheme.commit(f)
    _, second = scheme.commit(f)
    half = len(f.table)
    for opening in (first, second):
        table = opening.polynomial
        assert len(table.table) == scheme.code.k_d == 2 * half
        assert table.variables[:NUM_VARS] == f.variables
        assert table.num_vars == NUM_VARS + 1
        assert table.table.view(0, half) == f.table
    # The randomness half is fresh for each commitment.
    assert first.polynomial.table.view(half, half) != second.polynomial.table.view(
        half, half
    )


def _rank(rows: list[list], field: Field) -> int:
    """Return the rank of the matrix `rows` over `field`, by Gaussian
    elimination."""
    matrix = [list(row) for row in rows]
    rank = 0
    columns = len(matrix[0]) if matrix else 0
    for column in range(columns):
        pivot = next(
            (r for r in range(rank, len(matrix)) if matrix[r][column] != field.zero),
            None,
        )
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        inverse = matrix[rank][column].inverse()
        for r in range(len(matrix)):
            if r != rank and matrix[r][column] != field.zero:
                factor = matrix[r][column] * inverse
                matrix[r] = [
                    x - factor * y for x, y in zip(matrix[r], matrix[rank], strict=True)
                ]
        rank += 1
    return rank


def _randomness_codewords(scheme: Basefold, field: Field) -> list[FieldVector]:
    """Return the codewords of the committed tables `(0, e_i)`, one per
    entry of the randomness half: the columns of the linear map from the
    randomness to the codeword when the table is zero."""
    k_d = scheme.code.k_d
    variables = [*VARIABLES[: k_d.bit_length() - 2], MLE_Variable("randomness")]
    words = []
    for i in range(k_d // 2):
        entries = FieldVector(field, k_d)
        entries[k_d // 2 + i] = field.one
        table = MLE(field=field, variables=variables, evaluations=entries)
        words.append(scheme.code.encode(table.to_coefficients().table))
    return words


@pytest.mark.parametrize("d", [2, 3])
def test_any_half_of_the_symbols_is_uniform_whatever_the_table(field, d):
    # With the table zero, the symbols at `k_d / 2` distinct positions are
    # a square linear map of the randomness. It is invertible, so they are
    # uniform; with any other table they are shifted by a constant.
    scheme = Basefold(_code(field, d), hiding=True)
    k_d, n_d = scheme.code.k_d, scheme.code.n_d
    half = k_d // 2
    words = _randomness_codewords(scheme, field)
    subsets = [list(range(half)), list(range(n_d - half, n_d))]
    subsets += [
        list(query_positions(bytes([seed]) * 32, n_d, 0, half)) for seed in range(4)
    ]
    # Whole fibers, as a proof opens them: leaves of `2^schedule[0]` symbols.
    size = 1 << scheme.schedule[0]
    for seed in range(4):
        leaves = query_positions(bytes([16 + seed]) * 32, n_d // size, 0, half // size)
        subsets.append([j * size + t for j in leaves for t in range(size)])
    for positions in subsets:
        assert len(set(positions)) == half
        rows = [[word[p] for word in words] for p in positions]
        assert _rank(rows, field) == half


# --- plain runs -------------------------------------------------------------


class _Claims(Relation):
    """Evaluation claims, `oracles[c]` at `points[c]` with `values[c]`."""

    name = "claims"
    fields = ("oracles", "points", "values")


class _SplitClaims(Protocol):
    """Reduces `_Claims` to its evaluation claims, in one round."""

    reduces_from = _Claims
    reduces_to = (Relation_Eval,)

    async def prove(self, prover, statements):
        return self._split(statements)

    async def verify(self, verifier, statements):
        return self._split(statements)

    def _split(self, statements: list[Statement]) -> list[Statement]:
        (s,) = statements
        return [
            self.reduce(statements, oracles=(oracle,), point=point, value=value)
            for oracle, point, value in zip(s.oracles, s.points, s.values, strict=True)
        ]


def _iop(
    field: Field,
    scheme: Basefold,
    fiat_shamir: bool = False,
    zero_knowledge: Any = None,
    witnesses: dict | None = None,
    rep: int = REP,
    evaluation: BasefoldEval | None = None,
) -> IOP:
    iop = IOP(domain=field, fiat_shamir=fiat_shamir, zero_knowledge=zero_knowledge)
    iop.register(Relation_Eval, evaluation or BasefoldEval(scheme, rep=rep))
    iop.register(_Claims, _SplitClaims())
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_SumProd, SumcheckProd())
    for oracle, f in (witnesses or {}).items():
        iop.prover.witnesses[oracle] = f
    return iop


def _eval(oracle: Any, point: dict, value: Any) -> Statement:
    return Statement(Relation_Eval(), oracles=(oracle,), point=point, value=value)


def test_an_interactive_evaluation_proof_is_accepted(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    point = _point(field)
    value = _value(f, point)
    assert _iop(field, scheme).run(_eval(oracle, point, value))
    assert not _iop(field, scheme).run(_eval(oracle, point, value + field.one))


def test_a_fiat_shamir_evaluation_proof_is_accepted(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    point = _point(field)
    value = _value(f, point)
    statement = _eval(oracle, point, value)
    proof = _iop(field, scheme, fiat_shamir=True).prove(statement)
    assert _iop(field, scheme, fiat_shamir=True).verify(statement, proof)
    false = _eval(oracle, point, value + field.one)
    proof = _iop(field, scheme, fiat_shamir=True).prove(false)
    assert not _iop(field, scheme, fiat_shamir=True).verify(false, proof)


def test_the_labels_of_a_proof(field):
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    point = _point(field)
    proof = _iop(field, scheme, fiat_shamir=True).prove(
        _eval(oracle, point, _value(f, point))
    )
    (prefix,) = {label.rsplit("/mask", 1)[0] for label in proof.labels[:1]}
    suffixes = [label.removeprefix(prefix + "/") for label in proof.labels]
    assert suffixes == [
        "mask",
        "mask/value",
        "value",
        "g0",
        "pi1",
        "g1",
        "pi2",
        "g2",
        "h0",
        "answers",
    ]


def _claims(field: Field, scheme: Basefold, count: int) -> tuple:
    """Commit to `count` tables; return the oracles, the tables and their
    true values at one point."""
    point = _point(field)
    tables = [_table(field, f"f{c}".encode()) for c in range(count)]
    oracles = [scheme.commit(f)[0] for f in tables]
    values = [_value(f, point) for f in tables]
    return oracles, tables, point, values


@pytest.mark.parametrize("fiat_shamir", [False, True], ids=["interactive", "fs"])
@pytest.mark.parametrize("count", [2, 3])
def test_claims_at_one_point_are_proven_in_one_bundle(field, count, fiat_shamir):
    scheme = _scheme(field)
    oracles, _, point, values = _claims(field, scheme, count)

    def statement(values: list) -> Statement:
        return Statement(
            _Claims(), oracles=oracles, points=[point] * count, values=values
        )

    def verdict(values: list) -> tuple[bool, IOP]:
        if not fiat_shamir:
            iop = _iop(field, scheme)
            return iop.run(statement(values)), iop
        prover = _iop(field, scheme, fiat_shamir=True)
        proof = prover.prove(statement(values))
        return _iop(field, scheme, fiat_shamir=True).verify(
            statement(values), proof
        ), prover

    accepted, iop = verdict(values)
    assert accepted
    masks = [label for label in iop.transcript.order if label.endswith("/mask")]
    assert len(masks) == 1
    for c in range(count):
        wrong = list(values)
        wrong[c] = wrong[c] + field.one
        assert not verdict(wrong)[0]


#: Which commitment each claim is on: one or two commitments, two or three
#: claims, each at a point of its own.
SEVERAL_POINTS = {
    "one-commitment-two-points": [0, 0],
    "one-commitment-three-points": [0, 0, 0],
    "two-commitments-two-points": [0, 1],
    "two-commitments-three-points": [0, 1, 0],
}


def _several_points(field: Field, scheme: Basefold, owners: list[int]) -> tuple:
    """Commit to as many tables as `owners` names; return the oracle of each
    claim, the tables of the claims, their points, all different, and the
    true values there."""
    tables = [_table(field, f"f{c}".encode()) for c in range(max(owners) + 1)]
    committed = [scheme.commit(f)[0] for f in tables]
    points = [_point(field, f"point{m}") for m in range(len(owners))]
    values = [_value(tables[c], point) for c, point in zip(owners, points, strict=True)]
    oracles = [committed[c] for c in owners]
    return oracles, {committed[c]: tables[c] for c in owners}, points, values


@pytest.mark.parametrize("fiat_shamir", [False, True], ids=["interactive", "fs"])
@pytest.mark.parametrize(
    "owners", list(SEVERAL_POINTS.values()), ids=list(SEVERAL_POINTS)
)
def test_claims_at_several_points_are_proven(field, owners, fiat_shamir):
    scheme = _scheme(field)
    oracles, _, points, values = _several_points(field, scheme, owners)

    def statement(values: list) -> Statement:
        return Statement(_Claims(), oracles=oracles, points=points, values=values)

    def verdict(values: list) -> tuple[bool, IOP]:
        if not fiat_shamir:
            iop = _iop(field, scheme)
            return iop.run(statement(values)), iop
        prover = _iop(field, scheme, fiat_shamir=True)
        proof = prover.prove(statement(values))
        return _iop(field, scheme, fiat_shamir=True).verify(
            statement(values), proof
        ), prover

    accepted, iop = verdict(values)
    assert accepted
    order = iop.transcript.order
    # The claims are reduced to one point, then opened in one bundle.
    reduced = [k for k, label in enumerate(order) if label.endswith("/point/q")]
    masks = [k for k, label in enumerate(order) if label.endswith("/mask")]
    assert len(reduced) == len(masks) == 1 and reduced[0] < masks[0]
    for m in range(len(owners)):
        wrong = list(values)
        wrong[m] = wrong[m] + field.one
        assert not verdict(wrong)[0]


@pytest.mark.parametrize("schedule", [[2, 1], [1, 2], [3]])
def test_a_layer_schedule_is_accepted(field, schedule):
    scheme = _scheme(field, schedule)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    point = _point(field)
    value = _value(f, point)
    rep = 2 if schedule[0] > 1 else REP
    assert _iop(field, scheme, rep=rep).run(_eval(oracle, point, value))
    false = _eval(oracle, point, value + field.one)
    assert not _iop(field, scheme, rep=rep).run(false)
    for claimed, expected in ((value, True), (value + field.one, False)):
        statement = _eval(oracle, point, claimed)
        proof = _iop(field, scheme, fiat_shamir=True, rep=rep).prove(statement)
        verifier = _iop(field, scheme, fiat_shamir=True, rep=rep)
        assert verifier.verify(statement, proof) is expected


# --- changed messages -------------------------------------------------------


def _bump(field: Field, value: Any) -> Any:
    """Return `value`, a prover message that is not an answer, changed in
    one place: a byte string's first byte flipped, one added to the first
    entry of a tuple, a vector or a table, or to an element."""
    if isinstance(value, bytes):
        return bytes([value[0] ^ 1]) + value[1:]
    if isinstance(value, MLE):
        return MLE(
            field=field, variables=value.variables, evaluations=value.table + field.one
        )
    if isinstance(value, FieldVector):
        changed = value.copy()
        changed[0] = changed[0] + field.one
        return changed
    if isinstance(value, tuple):
        for i, part in enumerate(value):
            if not (isinstance(part, tuple) and not part):
                return (*value[:i], _bump(field, part), *value[i + 1 :])
        raise ValueError("an empty message cannot be changed")
    return value + field.one


def _flip(data: bytes, index: int = 0) -> bytes:
    changed = bytearray(data)
    changed[index] ^= 1
    return bytes(changed)


#: The parts of the first layer's answer of one committed codeword.
ANSWER_PARTS = ["symbol", "salt", "path"]


def _changed_answer(field: Field, answers: tuple, member: int, part: str) -> tuple:
    """Return `answers` with the first-layer answer of codeword `member`
    (the mask first, then the commitments) changed in its `part`."""
    top, *rest = answers
    layer = top[member]
    leaves, paths, salts = layer.leaves, layer.paths, layer.salts
    if part == "symbol":
        word = leaves[0].copy()
        word[0] = word[0] + field.one
        leaves = (word, *leaves[1:])
    elif part == "salt":
        salts = _flip(salts)
    else:
        paths = _flip(paths)
    changed = LayerAnswers(leaves, paths, salts)
    return ((*top[:member], changed, *top[member + 1 :]), *rest)


def _changed(field: Field, proof: Proof, position: int) -> Proof:
    messages = list(proof.messages)
    label, value = messages[position]
    messages[position] = (label, _bump(field, value))
    return Proof(messages)


def _with_answers(proof: Proof, answers: tuple) -> Proof:
    return Proof(
        [
            (label, answers if label.endswith("/answers") else value)
            for label, value in proof.messages
        ]
    )


PLAIN_MESSAGES = 10


@pytest.fixture(scope="module", params=FIELDS)
def plain_proof(request) -> tuple:
    """One Fiat-Shamir proof of one evaluation claim, shared by the tests
    that change it."""
    field = _field(request.param)
    scheme = _scheme(field)
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    point = _point(field)
    statement = _eval(oracle, point, _value(f, point))
    proof = _iop(field, scheme, fiat_shamir=True).prove(statement)
    return field, scheme, statement, proof


def test_the_shared_plain_proof_is_accepted(plain_proof):
    field, scheme, statement, proof = plain_proof
    assert len(proof.labels) == PLAIN_MESSAGES
    assert _iop(field, scheme, fiat_shamir=True).verify(statement, proof)


@pytest.mark.parametrize("position", range(PLAIN_MESSAGES - 1))
def test_a_changed_message_of_a_plain_proof_is_rejected(plain_proof, position):
    field, scheme, statement, proof = plain_proof
    changed = _changed(field, proof, position)
    assert not _iop(field, scheme, fiat_shamir=True).verify(statement, changed)


@pytest.mark.parametrize("part", ANSWER_PARTS)
@pytest.mark.parametrize("member", [0, 1], ids=["mask", "commitment"])
def test_a_changed_answer_of_a_plain_proof_is_rejected(plain_proof, member, part):
    field, scheme, statement, proof = plain_proof
    answers = dict(proof.messages)[proof.labels[-1]]
    changed = _with_answers(proof, _changed_answer(field, answers, member, part))
    assert not _iop(field, scheme, fiat_shamir=True).verify(statement, changed)


# --- zero-knowledge runs ----------------------------------------------------


def _pad_schemes() -> dict:
    return {
        "ideal": IdealPadCommitment,
        "reed-solomon": lambda: InterleavedReedSolomonCommitment(queries=MANY_QUERIES),
    }


PAD_SCHEMES = list(_pad_schemes())


def _pad_scheme(name: str) -> Any:
    return _pad_schemes()[name]()


def _sum_setup(field: Field, scheme: Basefold, shift: int = 0) -> tuple:
    """A committed table and the claim on its sum, plus `shift`."""
    f = _table(field, b"f")
    oracle, _ = scheme.commit(f)
    total = sum(f.table.to_list(), field.zero) + field(shift)
    statement = Statement(Relation_Sum(), oracles=[oracle], value=total)
    return statement, {oracle: f}


def _product_setup(field: Field, scheme: Basefold, shift: int = 0) -> tuple:
    """Two committed tables and the claim on the sum of their product."""
    f, g = _table(field, b"f"), _table(field, b"g")
    (f_oracle, _), (g_oracle, _) = scheme.commit(f), scheme.commit(g)
    total = sum(
        (a * b for a, b in zip(f.table.to_list(), g.table.to_list(), strict=True)),
        field.zero,
    )
    statement = Statement(
        Relation_SumProd(), oracles=[f_oracle, g_oracle], value=total + field(shift)
    )
    return statement, {f_oracle: f, g_oracle: g}


SETUPS = {"sum": _sum_setup, "product": _product_setup}


@pytest.mark.parametrize("pad", PAD_SCHEMES)
@pytest.mark.parametrize("kind", list(SETUPS))
def test_a_zero_knowledge_run_is_proven_and_verified(field, kind, pad):
    scheme, zk = _scheme(field), _pad_scheme(pad)
    statement, witnesses = SETUPS[kind](field, scheme)
    prover = _iop(field, scheme, True, zk, witnesses)
    proof = prover.prove(statement)
    masks = [label for label in proof.labels if label.endswith("/mask")]
    assert len(masks) == 1
    assert _iop(field, scheme, True, zk).verify(statement, proof)

    false, witnesses = SETUPS[kind](field, scheme, shift=1)
    proof = _iop(field, scheme, True, zk, witnesses).prove(false)
    assert not _iop(field, scheme, True, zk).verify(false, proof)


@pytest.mark.parametrize("kind", list(SETUPS))
def test_the_exposed_messages_of_a_zero_knowledge_run_are_masked(field, kind):
    scheme, zk = _scheme(field), IdealPadCommitment()
    statement, witnesses = SETUPS[kind](field, scheme)
    prover = _iop(field, scheme, True, zk, witnesses)
    proof = prover.prove(statement)
    messages = dict(proof.messages)
    clear = cast("MaskedTranscript", prover.transcript).clear
    (mask_value,) = [label for label in messages if label.endswith("/mask/value")]
    # The mask's value and the round messages are sent masked.
    assert mask_value in clear and messages[mask_value] != clear[mask_value]
    rounds = [label for label in clear if "/g" in label and "basefold" not in label]
    assert rounds
    for label in rounds:
        assert all(
            sent != true
            for sent, true in zip(messages[label], clear[label], strict=True)
        )
    # The basefold messages are shielded: sent as they are, never masked.
    for label in messages:
        if label.startswith("basefold") and label != mask_value:
            assert label not in clear


def test_two_proofs_of_one_statement_share_no_message(field):
    # The round messages and the mask's value are masked, and the basefold
    # messages are those of a fresh mask and fresh challenges.
    scheme, zk = _scheme(field), IdealPadCommitment()
    statement, witnesses = _sum_setup(field, scheme)
    first = dict(_iop(field, scheme, True, zk, witnesses).prove(statement).messages)
    second = dict(_iop(field, scheme, True, zk, witnesses).prove(statement).messages)
    labels = [label for label in first if label.startswith(("sumcheck/", "basefold"))]
    assert any(label.endswith("/mask/value") for label in labels)
    assert any(label.startswith("sumcheck/g") for label in labels)
    for label in labels:
        assert element_digest(first[label]) != element_digest(second[label])


def test_a_plain_basefold_is_refused_in_a_zero_knowledge_run(field):
    plain = Basefold(_code(field))
    f = _table(field, b"f", plain.code.k_d.bit_length() - 1)
    oracle, _ = plain.commit(f)
    iop = IOP(domain=field, fiat_shamir=True, zero_knowledge=IdealPadCommitment())
    iop.register(Relation_Eval, BasefoldEval(plain, rep=REP))
    iop.register(Relation_Sum, Sumcheck())
    iop.prover.witnesses[oracle] = f
    total = sum(f.table.to_list(), field.zero)
    statement = Statement(Relation_Sum(), oracles=[oracle], value=total)
    with pytest.raises(NotImplementedError, match="zero-knowledge"):
        iop.prove(statement)
    # The same registry with the hiding scheme's protocol is let through.
    scheme = _scheme(field)
    hiding, witnesses = _sum_setup(field, scheme)
    zk = IdealPadCommitment()
    proof = _iop(field, scheme, True, zk, witnesses).prove(hiding)
    assert _iop(field, scheme, True, zk).verify(hiding, proof)


@pytest.fixture(scope="module", params=FIELDS)
def zk_proof(request) -> tuple:
    """One zero-knowledge proof of a product sumcheck over two committed
    oracles, with the Reed-Solomon pad commitment, shared by the tests that
    change it."""
    field = _field(request.param)
    scheme = _scheme(field)
    statement, witnesses = _product_setup(field, scheme)
    zk = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    proof = _iop(field, scheme, True, zk, witnesses).prove(statement)
    return field, scheme, statement, proof


def _zk_verifies(field: Field, scheme: Basefold, statement, proof) -> bool:
    zk = InterleavedReedSolomonCommitment(queries=MANY_QUERIES)
    return _iop(field, scheme, True, zk).verify(statement, proof)


# The pad, four sumcheck round messages and their final values, ten
# basefold messages, the supplied entry, the mask, target, product
# coefficients and answer of the argument on the pad, and the two openings.
ZK_MESSAGES = 23


def test_the_shared_zero_knowledge_proof_is_accepted(zk_proof):
    field, scheme, statement, proof = zk_proof
    assert len(proof.labels) == ZK_MESSAGES
    assert _zk_verifies(field, scheme, statement, proof)


@pytest.mark.parametrize("position", range(ZK_MESSAGES))
def test_a_changed_message_of_a_zero_knowledge_proof_is_rejected(zk_proof, position):
    field, scheme, statement, proof = zk_proof
    if proof.labels[position].endswith("/answers"):
        answers = dict(proof.messages)[proof.labels[position]]
        changed = _with_answers(proof, _changed_answer(field, answers, 0, "symbol"))
    else:
        changed = _changed(field, proof, position)
    assert not _zk_verifies(field, scheme, statement, changed)


@pytest.mark.parametrize("part", ANSWER_PARTS)
@pytest.mark.parametrize("member", [0, 1, 2], ids=["mask", "first", "second"])
def test_a_changed_answer_of_a_zero_knowledge_proof_is_rejected(zk_proof, member, part):
    field, scheme, statement, proof = zk_proof
    (label,) = [label for label in proof.labels if label.endswith("/answers")]
    answers = dict(proof.messages)[label]
    changed = _with_answers(proof, _changed_answer(field, answers, member, part))
    assert not _zk_verifies(field, scheme, statement, changed)


def test_the_shielded_checks_run_once_in_a_zero_knowledge_verification(
    zk_proof, monkeypatch
):
    # Every message is bound by the Fiat-Shamir chain, so a changed one is
    # also caught by the argument on the pad. Here the first-layer checks
    # are watched: they run in one of the verifier's runs only, and they are
    # what sees a changed salt.
    field, scheme, statement, proof = zk_proof
    calls: list[tuple[bool, bool]] = []
    check_layer = basefold_module._check_layer

    def watched(*args, **kwargs):
        salted = bool(args[7] if len(args) > 7 else kwargs.get("salted", False))
        try:
            block = check_layer(*args, **kwargs)
        except Rejection:
            calls.append((salted, False))
            raise
        calls.append((salted, True))
        return block

    monkeypatch.setattr(basefold_module, "_check_layer", watched)
    assert _zk_verifies(field, scheme, statement, proof)
    # The mask and the two commitments, once each per query set, salted;
    # the later layers unsalted.
    salted = [ok for is_salted, ok in calls if is_salted]
    assert salted == [True, True, True]
    assert all(ok for _, ok in calls)
    assert any(not is_salted for is_salted, _ in calls)

    calls.clear()
    (label,) = [label for label in proof.labels if label.endswith("/answers")]
    answers = dict(proof.messages)[label]
    changed = _with_answers(proof, _changed_answer(field, answers, 1, "salt"))
    assert not _zk_verifies(field, scheme, statement, changed)
    assert calls == [(True, True), (True, False)]


# --- a prover that opens the true values ------------------------------------


class _OpensTheTrueValue(BasefoldEval):
    """Proves each claim as if its value were the polynomial's true value
    at the point: the mask, the combination's value and the whole opening
    are honest for the true values, whatever the statements claim."""

    def __init__(self, scheme: Basefold, tables: dict):
        super().__init__(scheme, rep=REP)
        self.tables = tables

    def digest(self) -> bytes:
        # The honest protocol's, so that both parties derive one chain.
        return BasefoldEval(self.scheme, rep=REP).digest()

    async def prove(self, prover, statements):
        stand_ins = []
        for statement in statements:
            await statement.resolved()
            (oracle,) = statement.oracles
            true = _value(self.tables[oracle], statement.point)
            stand_ins.append(
                Statement(
                    Relation_Eval(),
                    parents=statement.parents,
                    path=statement.path,
                    oracles=statement.oracles,
                    point=statement.point,
                    value=true,
                )
            )
        return await super().prove(prover, stand_ins)


@pytest.fixture
def rejections(monkeypatch) -> list[str]:
    """The message of every `Rejection` raised in the test, in order."""
    raised: list[str] = []

    def recording(self, *args):
        raised.append(str(args[0]) if args else "")
        Exception.__init__(self, *args)

    monkeypatch.setattr(Rejection, "__init__", recording)
    return raised


COMBINATION = "the combination's value does not match"


def _cheat(field: Field, scheme: Basefold, tables: list[MLE]) -> tuple:
    """Commit to `tables`; return the oracles, the point and the cheating
    prover's protocol."""
    oracles = [scheme.commit(f)[0] for f in tables]
    cheat = _OpensTheTrueValue(scheme, dict(zip(oracles, tables, strict=True)))
    return oracles, _point(field), cheat


def test_a_false_value_opened_as_the_true_one_is_rejected(field, rejections):
    scheme = _scheme(field)
    f = _table(field, b"f")
    (oracle,), point, cheat = _cheat(field, scheme, [f])
    for claimed, expected in ((_value(f, point), True), (_value(f, point) + 1, False)):
        rejections.clear()
        statement = _eval(oracle, point, claimed)
        proof = _iop(field, scheme, True, evaluation=cheat).prove(statement)
        assert _iop(field, scheme, True).verify(statement, proof) is expected
        # Only the test of the combination's value rejects the false claim.
        if expected:
            assert rejections == []
        else:
            assert len(rejections) == 1 and rejections[0].endswith(COMBINATION)


def test_a_false_value_in_a_bundle_opened_as_the_true_one_is_rejected(
    field, rejections
):
    scheme = _scheme(field)
    tables = [_table(field, b"f"), _table(field, b"g")]
    oracles, point, cheat = _cheat(field, scheme, tables)
    values = [_value(f, point) for f in tables]
    for shift, expected in ((0, True), (1, False)):
        rejections.clear()
        claimed = [values[0], values[1] + shift]
        statement = Statement(
            _Claims(), oracles=oracles, points=[point, point], values=claimed
        )
        proof = _iop(field, scheme, True, evaluation=cheat).prove(statement)
        assert _iop(field, scheme, True).verify(statement, proof) is expected
        if expected:
            assert rejections == []
        else:
            assert len(rejections) == 1 and rejections[0].endswith(COMBINATION)


@pytest.mark.parametrize("pad", PAD_SCHEMES)
def test_a_false_value_opened_as_the_true_one_is_rejected_on_the_pad(
    field, pad, rejections
):
    # The combination's value is shielded and the mask's value masked, so
    # their test is an equality test of the run, decided on the pad.
    scheme, zk = _scheme(field), _pad_scheme(pad)
    f = _table(field, b"f")
    (oracle,), point, cheat = _cheat(field, scheme, [f])
    for claimed, expected in ((_value(f, point), True), (_value(f, point) + 1, False)):
        rejections.clear()
        statement = _eval(oracle, point, claimed)
        proof = _iop(field, scheme, True, zk, evaluation=cheat).prove(statement)
        assert _iop(field, scheme, True, zk).verify(statement, proof) is expected
        if expected:
            assert rejections == []
        else:
            # The run's one equality test is that of the combination.
            assert rejections == ["zk: equality test 0 fails on the pad"]


# --- claims at several points in a zero-knowledge run -----------------------


@pytest.mark.parametrize("pad", PAD_SCHEMES)
def test_claims_at_two_points_are_proven_in_a_zero_knowledge_run(field, pad):
    scheme, zk = _scheme(field), _pad_scheme(pad)
    oracles, witnesses, points, values = _several_points(field, scheme, [0, 1])

    def statement(values: list) -> Statement:
        return Statement(_Claims(), oracles=oracles, points=points, values=values)

    prover = _iop(field, scheme, True, zk, witnesses)
    proof = prover.prove(statement(values))
    assert _iop(field, scheme, True, zk).verify(statement(values), proof)
    # The reduction to one point is exposed: its messages are sent masked.
    messages = dict(proof.messages)
    clear = cast("MaskedTranscript", prover.transcript).clear
    reduction = [
        label for label in messages if "/point/g" in label or label.endswith("/point/q")
    ]
    assert any(label.endswith("/point/q") for label in reduction)
    assert any("/point/g" in label for label in reduction)
    for label in reduction:
        assert label in clear
        assert all(
            sent != true
            for sent, true in zip(messages[label], clear[label], strict=True)
        )

    for m in range(2):
        wrong = list(values)
        wrong[m] = wrong[m] + field.one
        proof = _iop(field, scheme, True, zk, witnesses).prove(statement(wrong))
        assert not _iop(field, scheme, True, zk).verify(statement(wrong), proof)


# --- commitments that are not hiding ----------------------------------------


def _plain_setup(field: Field) -> tuple:
    """A non-hiding scheme over the same code, and a Fiat-Shamir proof of
    one evaluation claim."""
    plain = Basefold(_code(field))
    assert not plain.hiding and plain.committed_table_size == plain.code.k_d
    f = _table(field, b"f", plain.code.k_d.bit_length() - 1)
    oracle, opening = plain.commit(f)
    assert opening.tree.salts is None
    point = {
        var: field.random_element(f"plain-{i}".encode())
        for i, var in enumerate(f.variables)
    }
    statement = _eval(oracle, point, _value(f, point))
    proof = _iop(field, plain, fiat_shamir=True).prove(statement)
    return plain, statement, proof


def test_a_scheme_that_is_not_hiding_sends_no_salts(field):
    plain, statement, proof = _plain_setup(field)
    labels = proof.labels
    assert not any(label.endswith("/mask") for label in labels)
    answers = dict(proof.messages)[labels[-1]]
    layers = [answers[0], *answers[1:]]
    assert all(isinstance(layer, LayerAnswers) for layer in layers)
    assert all(layer.salts == b"" for layer in layers)
    assert _iop(field, plain, fiat_shamir=True).verify(statement, proof)


def test_salts_on_an_unsalted_tree_are_rejected(field, rejections):
    plain, statement, proof = _plain_setup(field)
    answers = dict(proof.messages)[proof.labels[-1]]
    top, *rest = answers
    # One salt per opened leaf, as a salted tree's answer has.
    salted = LayerAnswers(top.leaves, top.paths, bytes(32 * REP))
    changed = _with_answers(proof, (salted, *rest))
    assert not _iop(field, plain, fiat_shamir=True).verify(statement, changed)
    assert len(rejections) == 1 and "malformed salts" in rejections[0]
