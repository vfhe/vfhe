# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the WHIR commitment scheme and its evaluation protocol.

Honest runs accept, interactively and as a non-interactive argument, for
one claim and for several claims on one polynomial. Each check of the
verifier is exercised by replaying an honest transcript against a verifier
alone with one message changed, and the test names the rejection it
expects, so that a change caught by another check does not pass for it. A
positive control replays the transcript unchanged.

The commitment's own out-of-domain value, the byte encoding of a proof and
the binding of the parameters under Fiat-Shamir have tests of their own."""

import io

import pytest
from vfhe.arith import MLE, Field, FieldVector, MLE_Variable, PseudoMersenneField, Ring
from vfhe.crypto import DIGEST_LEN, Merkle
from vfhe.piop import (
    IOP,
    CommittedOracle,
    Proof,
    Protocol,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    element_digest,
)
from vfhe.piop.codec import ProofCodec
from vfhe.polycom import (
    LayerAnswers,
    Whir,
    WhirCommitment,
    WhirEval,
    WhirOpening,
    query_positions,
)
from vfhe.polycom.codec import LayerAnswersCodec

_FIELDS = {
    "p50": lambda: Field(562949948178433, 2, 5),
    "pmf156": lambda: PseudoMersenneField.generate(156, two_adicity=10),
    "pmf100-d2": lambda: PseudoMersenneField.generate(100, two_adicity=10, degree=2),
}

# (num_vars, inverse_rate, folding parameters, queries per codeword): two
# iterations, one iteration, three iterations that fold every variable, and
# unequal folding parameters.
_SHAPES = [
    (6, 2, (2, 2), (5, 4)),
    (5, 4, (3,), (6,)),
    (6, 2, (2, 2, 2), (4, 4, 3)),
    (7, 2, (3, 2), (5, 5)),
]
_TWO_ITERATIONS = _SHAPES[0]


@pytest.fixture(params=list(_FIELDS))
def field(request):
    return _FIELDS[request.param]()


@pytest.fixture(
    params=_SHAPES, ids=lambda s: f"m{s[0]}c{s[1]}k{'-'.join(map(str, s[2]))}"
)
def shape(request):
    return request.param


class _Claims(Relation):
    """A bundle of evaluation claims, `claims` = ((oracle, point, value),
    ...); `_FanOut` turns it into one `Relation_Eval` per claim."""

    name = "claims"
    fields = ("claims",)

    def check(self, statement):
        return False


class _FanOut(Protocol):
    reduces_from = _Claims
    reduces_to = (Relation_Eval,)

    def _out(self, statements):
        return [
            self.reduce(statements, Relation_Eval, oracles=(o,), point=p, value=v)
            for s in statements
            for o, p, v in s.claims
        ]

    async def prove(self, prover, statements):
        return self._out(statements)

    async def verify(self, verifier, statements):
        return self._out(statements)


class _Setting:
    """A scheme of the given shape, a committed polynomial and a true
    claim on it."""

    def __init__(self, field, shape, name: str = "f"):
        num_vars, inverse_rate, folding_parameters, queries = shape
        self.field = field
        self.queries = queries
        self.scheme = Whir(field, num_vars, inverse_rate, folding_parameters)
        self.f = self.polynomial(name)
        self.oracle, self.opening = self.scheme.commit(self.f)
        self.point, self.value = self.claim(0)

    def polynomial(self, name: str) -> MLE:
        variables = [MLE_Variable(f"{name}{i}") for i in range(self.scheme.num_vars)]
        table = FieldVector(self.field, 1 << self.scheme.num_vars)
        table.sample_random(name.encode())
        return MLE(field=self.field, variables=variables, evaluations=table)

    def claim(self, index: int) -> tuple[dict, object]:
        point = {
            variable: self.field.random_element(bytes([index, i]) * 16)
            for i, variable in enumerate(self.f.variables)
        }
        return point, self.f.evaluate(point, in_place=False).constant()

    def protocol(self) -> WhirEval:
        return WhirEval(self.scheme, self.queries)

    def iop(self, fiat_shamir: bool = False, protocol: WhirEval | None = None) -> IOP:
        iop = IOP(domain=self.field, fiat_shamir=fiat_shamir)
        iop.register(_Claims, _FanOut())
        iop.register(Relation_Eval, protocol or self.protocol())
        return iop

    def statement(self, value=None, oracle=None, point=None) -> Statement:
        return Statement(
            Relation_Eval(),
            oracles=(self.oracle if oracle is None else oracle,),
            point=self.point if point is None else point,
            value=self.value if value is None else value,
        )


def _honest(setting: _Setting) -> IOP:
    iop = setting.iop()
    assert iop.run(setting.statement())
    return iop


def _replay(setting: _Setting, honest: IOP, tamper, statement=None) -> None:
    """Run the verifier alone on the messages and coins of `honest`, with
    ``tamper(label, value)`` in place of each value. Returns when the
    verifier accepts, and lets its `Rejection` out when it does not."""
    protocol = setting.protocol()
    iop = setting.iop(protocol=protocol)
    for label in honest.transcript.order:
        value = honest.transcript.entries[label].result()
        iop.transcript.write(label, tamper(label, value))
    statement = setting.statement() if statement is None else statement
    iop.loop.run_until_complete(protocol.verify(iop.verifier, [statement]))


def _unchanged(_label, value):
    return value


def test_an_honest_run_is_accepted(field, shape):
    setting = _Setting(field, shape)
    before = setting.f.table.to_list()
    iop = _honest(setting)
    assert setting.f.table.to_list() == before  # the committed table is kept
    assert setting.scheme.open(setting.oracle.commitment, setting.f)
    _replay(setting, iop, _unchanged)  # the positive control of the replays


def test_the_messages_of_two_iterations_in_order(field):
    iop = _honest(_Setting(field, _TWO_ITERATIONS))
    assert iop.transcript.order == [
        "whir/0/combination",
        "whir/0/round0",
        "whir/0/fold0",
        "whir/0/round1",
        "whir/0/fold1",
        "whir/1/root",
        "whir/1/out_of_domain/0",
        "whir/1/out_of_domain_values",
        "whir/0/queries",
        "whir/1/combination",
        "whir/0/columns",
        "whir/1/round0",
        "whir/1/fold0",
        "whir/1/round1",
        "whir/1/fold1",
        "whir/final",
        "whir/1/queries",
        "whir/1/columns",
    ]
    entries = iop.transcript.entries
    assert len(entries["whir/1/root"].result()) == DIGEST_LEN
    assert len(entries["whir/final"].result()) == 4  # two variables are left
    answers = entries["whir/0/columns"].result()
    assert isinstance(answers, LayerAnswers) and len(answers.leaves[0]) == 5 * 4


def test_a_false_value_and_a_wrong_point_are_rejected(field, shape):
    setting = _Setting(field, shape)
    assert not setting.iop().run(setting.statement(value=setting.value + field.one))
    other_point, _ = setting.claim(1)
    assert not setting.iop().run(setting.statement(point=other_point))


def test_several_claims_on_one_polynomial_are_one_run(field, shape):
    setting = _Setting(field, shape)
    claims = [(setting.oracle, *setting.claim(i)) for i in range(3)]
    iop = setting.iop()
    assert iop.run(Statement(_Claims(), claims=tuple(claims)))
    assert iop.transcript.order.count("whir/1/combination") <= 1
    assert sum(label.endswith("/final") for label in iop.transcript.order) == 1
    for wrong in range(3):
        false = [
            (o, p, v + field.one) if i == wrong else (o, p, v)
            for i, (o, p, v) in enumerate(claims)
        ]
        assert not setting.iop().run(Statement(_Claims(), claims=tuple(false)))


def test_claims_on_two_polynomials_are_one_run(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    g = setting.polynomial("g")
    oracle_g, _ = setting.scheme.commit(g)
    point_g = dict(zip(g.variables, setting.point.values(), strict=True))
    value_g = g.evaluate(point_g, in_place=False).constant()
    claims = (
        (setting.oracle, setting.point, setting.value),
        (oracle_g, point_g, value_g),
    )
    iop = setting.iop()
    assert iop.run(Statement(_Claims(), claims=claims))
    assert sum(label.endswith("/final") for label in iop.transcript.order) == 1


def test_fiat_shamir_prove_then_verify(field, shape):
    setting = _Setting(field, shape)
    proof = setting.iop(fiat_shamir=True).prove(setting.statement())
    again = setting.iop(fiat_shamir=True).prove(setting.statement())
    assert [(label, element_digest(value)) for label, value in proof.messages] == [
        (label, element_digest(value)) for label, value in again.messages
    ]
    checker = setting.iop(fiat_shamir=True)
    assert not checker.prover.witnesses
    assert checker.verify(setting.statement(), proof)
    assert not setting.iop(fiat_shamir=True).verify(
        setting.statement(value=setting.value + field.one), proof
    )
    assert not setting.iop(fiat_shamir=True).verify(
        setting.statement(), Proof(proof.messages[:-1])
    )


def test_a_proof_verifies_only_under_its_parameters(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    proof = setting.iop(fiat_shamir=True).prove(setting.statement())
    fewer = WhirEval(setting.scheme, (5, 3))
    assert not setting.iop(fiat_shamir=True, protocol=fewer).verify(
        setting.statement(), proof
    )


def test_a_proof_goes_through_its_byte_encoding(field, shape):
    setting = _Setting(field, shape)
    proof = setting.iop(fiat_shamir=True).prove(setting.statement())
    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
    decoded = ProofCodec(field, message_types=[LayerAnswersCodec()]).decode_strict(
        io.BytesIO(stream.getvalue())
    )
    assert setting.iop(fiat_shamir=True).verify(setting.statement(), decoded)


# One changed message per check of the verifier.


def test_a_round_message_that_does_not_sum_to_the_claim(field, shape):
    setting = _Setting(field, shape)
    honest = _honest(setting)

    def tamper(label, value):
        if label == "whir/0/round0":
            return (value[0] + field.one, value[1], value[2])
        return value

    with pytest.raises(Rejection, match="round 0 of iteration 0"):
        _replay(setting, honest, tamper)


def test_a_last_round_message_with_the_right_sum_fails_the_final_claim(field, shape):
    """The sum of the round is kept and its value at 2 changed: every round
    check passes, the claim left for the final polynomial is wrong."""
    setting = _Setting(field, shape)
    honest = _honest(setting)
    last = len(shape[2]) - 1
    last_round = f"whir/{last}/round{shape[2][last] - 1}"

    def tamper(label, value):
        if label == last_round:
            return (value[0], value[1], value[2] + field.one)
        return value

    with pytest.raises(Rejection, match="does not satisfy the target"):
        _replay(setting, honest, tamper)


def test_a_wrong_final_polynomial_disagrees_with_the_last_codeword(field, shape):
    setting = _Setting(field, shape)
    honest = _honest(setting)

    def tamper(label, value):
        if label == "whir/final":
            return value + FieldVector(field, [1] * len(value))
        return value

    with pytest.raises(Rejection, match="disagrees with the last codeword"):
        _replay(setting, honest, tamper)


def test_a_wrong_out_of_domain_answer_fails_the_next_round(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    honest = _honest(setting)

    def tamper(label, value):
        if label == "whir/1/out_of_domain_values":
            return (value[0] + field.one,)
        return value

    with pytest.raises(Rejection, match="round 0 of iteration 1"):
        _replay(setting, honest, tamper)


def test_changed_columns_fail_their_multiproof(field, shape):
    setting = _Setting(field, shape)
    honest = _honest(setting)

    def tamper(label, value):
        if label == "whir/0/columns":
            columns = value.leaves[0] + FieldVector(field, [1] * len(value.leaves[0]))
            return LayerAnswers((columns,), value.multiproof)
        return value

    with pytest.raises(Rejection, match="iteration 0: Merkle multiproof rejected"):
        _replay(setting, honest, tamper)


def test_a_root_that_nothing_opens_to(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    honest = _honest(setting)

    def tamper(label, value):
        return bytes(DIGEST_LEN) if label == "whir/1/root" else value

    with pytest.raises(Rejection, match="iteration 1: Merkle multiproof rejected"):
        _replay(setting, honest, tamper)


def test_columns_of_other_positions_fail_their_multiproof(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    honest = _honest(setting)
    code = setting.scheme.codes[0]
    seed = honest.transcript.entries["whir/0/queries"].result()
    positions = query_positions(seed, code.num_columns, 0, setting.queries[0])
    others = [(position + 1) % code.num_columns for position in positions]

    def tamper(label, value):
        if label == "whir/0/columns":
            return LayerAnswers(
                (code.columns_at(setting.opening.word, others),),
                setting.opening.tree.open_multiproof(others),
            )
        return value

    with pytest.raises(Rejection, match="Merkle multiproof rejected"):
        _replay(setting, honest, tamper)


@pytest.mark.parametrize(
    "malformed",
    [
        lambda v: (v.leaves, v.multiproof),
        lambda v: LayerAnswers(v.leaves[0], v.multiproof),
        lambda v: LayerAnswers((v.leaves[0], v.leaves[0]), v.multiproof),
        lambda v: LayerAnswers(v.leaves, list(v.multiproof)),  # pyright: ignore[reportArgumentType]
        lambda v: LayerAnswers(v.leaves, v.multiproof, bytes(DIGEST_LEN)),
        lambda v: LayerAnswers((v.leaves[0].to_list(),), v.multiproof),
        lambda v: LayerAnswers((v.leaves[0].query(range(4)),), v.multiproof),
    ],
    ids=[
        "not answers",
        "leaves not a tuple",
        "two words",
        "multiproof not bytes",
        "salts",
        "columns not a vector",
        "too few columns",
    ],
)
def test_malformed_answers_are_rejections(field, malformed):
    setting = _Setting(field, _TWO_ITERATIONS)
    honest = _honest(setting)

    def tamper(label, value):
        return malformed(value) if label == "whir/0/columns" else value

    with pytest.raises(Rejection, match="iteration 0: malformed"):
        _replay(setting, honest, tamper)


def test_a_wrong_codeword_under_a_real_tree_is_caught_by_the_claims(field):
    """A consistent liar: the second codeword encodes another polynomial,
    under a real tree, and its columns open correctly. Every multiproof
    verifies; the folds of the lie do not match the final polynomial."""
    setting = _Setting(field, _TWO_ITERATIONS)
    honest = _honest(setting)
    code = setting.scheme.codes[1]
    word = code.encode(
        _Setting(field, (4, 4, (2,), (4,)), "lie").f.to_coefficients().table
    )
    tree = Merkle.from_digests(code.leaf_digests(word))
    seed = honest.transcript.entries["whir/1/queries"].result()
    positions = query_positions(seed, code.num_columns, 0, setting.queries[1])

    def tamper(label, value):
        if label == "whir/1/root":
            return tree.root
        if label == "whir/1/columns":
            return LayerAnswers(
                (code.columns_at(word, positions),), tree.open_multiproof(positions)
            )
        return value

    with pytest.raises(Rejection, match="disagrees with the last codeword"):
        _replay(setting, honest, tamper)


# The commitment.


def test_the_commitment_carries_the_value_at_its_out_of_domain_point(field, shape):
    setting = _Setting(field, shape)
    scheme, commitment = setting.scheme, setting.oracle.commitment
    (z,) = scheme.out_of_domain_points(commitment.root)
    coefficients = setting.f.to_coefficients().table.to_list()
    horner = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        horner = horner * z + coefficient
    assert commitment.out_of_domain_values == (horner,)
    assert scheme.out_of_domain_points(commitment.root) == [z]
    assert scheme.out_of_domain_points(bytes(DIGEST_LEN)) != [z]
    other = Whir(field, shape[0], shape[1] * 2, shape[2])
    assert other.out_of_domain_points(commitment.root) != [z]


def test_a_commitment_with_a_wrong_out_of_domain_value_opens_to_nothing(field, shape):
    setting = _Setting(field, shape)
    commitment = setting.oracle.commitment
    wrong = WhirCommitment(
        commitment.variables,
        commitment.root,
        (commitment.out_of_domain_values[0] + field.one,),
    )
    assert wrong.digest() != commitment.digest()
    assert not setting.scheme.open(wrong, setting.f)
    oracle = CommittedOracle(commitment.variables, wrong, setting.scheme)
    with pytest.raises(Rejection, match="round 0 of iteration 0"):
        _replay(setting, _honest(setting), _unchanged, setting.statement(oracle=oracle))
    # An honest prover cannot open it either.
    setting.scheme.openings[wrong] = setting.opening
    assert not setting.iop().run(setting.statement(oracle=oracle))


def test_open_tells_the_committed_table_from_another(field, shape):
    setting = _Setting(field, shape)
    commitment = setting.oracle.commitment
    assert setting.scheme.open(commitment, setting.f)
    other = MLE(
        field=field,
        variables=setting.f.variables,
        evaluations=setting.f.table + field.one,
    )
    assert not setting.scheme.open(commitment, other)
    renamed = setting.polynomial("g")
    assert not setting.scheme.open(commitment, renamed)
    assert not setting.scheme.open(commitment, setting.f.table)


def test_commit_stores_the_opening_on_the_prover_or_on_the_scheme(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    assert setting.scheme.openings[setting.oracle.commitment] is setting.opening
    assert isinstance(setting.opening, WhirOpening)
    iop = setting.iop()
    g = setting.polynomial("g")
    oracle, opening = setting.scheme.commit(g, prover=iop.prover)
    assert oracle.commitment not in setting.scheme.openings
    assert iop.prover.witnesses[oracle.commitment] is opening
    assert iop.prover.witnesses[oracle] is g
    point = dict(zip(g.variables, setting.point.values(), strict=True))
    value = g.evaluate(point, in_place=False).constant()
    assert iop.run(setting.statement(value=value, oracle=oracle, point=point))
    # Another prover has no opening for it.
    with pytest.raises(LookupError, match="no opening"):
        setting.iop().run(setting.statement(value=value, oracle=oracle, point=point))


def test_commit_refuses_what_is_not_a_table_of_the_scheme(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    scheme = setting.scheme
    with pytest.raises(TypeError, match="tables of values"):
        scheme.commit(setting.f.to_coefficients())
    with pytest.raises(TypeError, match="tables of values"):
        scheme.commit([1] * 64)  # pyright: ignore[reportArgumentType]
    other_field = Field(1152921504577486849, 2, 11)
    table = FieldVector(other_field, 64)
    with pytest.raises(TypeError, match="tables of values"):
        scheme.commit(MLE(field=other_field, num_vars=6, evaluations=table))
    short = MLE(field=field, num_vars=5, evaluations=FieldVector(field, 32))
    with pytest.raises(ValueError, match="5 variables"):
        scheme.commit(short)
    ring = Ring(256, prime_size=[40], split_degree=4)
    ring_table = MLE(ring=ring, num_vars=1, evaluations=[ring.random_element()] * 2)
    with pytest.raises(TypeError, match="tables of values"):
        scheme.commit(ring_table)


def test_parameters_are_validated(field):
    with pytest.raises(ValueError, match="at least one iteration"):
        Whir(field, 6, 2, ())
    with pytest.raises(ValueError, match="at most num_vars"):
        Whir(field, 6, 2, (4, 3))
    with pytest.raises(ValueError, match="out-of-domain sample"):
        Whir(field, 6, 2, (2, 2), num_out_of_domain_samples=0)
    with pytest.raises(ValueError, match="challenges' field must be"):
        Whir(field, 6, 2, (2, 2), challenge_domain=Field(1152921504577486849, 2, 11))
    assert Whir(field, 6, 2, (2, 2), challenge_domain=field).challenge_domain == field
    scheme = Whir(field, 6, 2, (2, 2))
    assert (scheme.final_vars, [code.num_columns for code in scheme.codes]) == (
        2,
        [32, 16],
    )
    assert [code.length for code in scheme.codes] == [128, 64]
    with pytest.raises(ValueError, match="query counts"):
        WhirEval(scheme, (5,))
    with pytest.raises(ValueError, match="17 queries"):
        WhirEval(scheme, (5, 17))
    with pytest.raises(ValueError, match="0 queries"):
        WhirEval(scheme, (0, 4))


def test_the_scheme_digest_covers_every_parameter(field):
    scheme = Whir(field, 6, 2, (2, 2))
    assert scheme.digest() == Whir(field, 6, 2, (2, 2)).digest()
    others = [
        Whir(field, 7, 2, (2, 2)),
        Whir(field, 6, 4, (2, 2)),
        Whir(field, 6, 2, (2, 3)),
        Whir(field, 6, 2, (2,)),
        Whir(field, 6, 2, (2, 2), num_out_of_domain_samples=2),
    ]
    assert len({scheme.digest(), *(other.digest() for other in others)}) == 6


def test_a_claim_on_an_oracle_of_another_scheme_is_refused(field):
    setting = _Setting(field, _TWO_ITERATIONS)
    other = _Setting(field, _TWO_ITERATIONS, "g")
    with pytest.raises(TypeError, match="not on an oracle committed under this"):
        _replay(
            setting,
            _honest(setting),
            _unchanged,
            other.statement(),
        )


def test_two_out_of_domain_samples_per_codeword(field):
    num_vars, inverse_rate, folding_parameters, _ = _TWO_ITERATIONS
    setting = _Setting(field, _TWO_ITERATIONS)
    setting.scheme = Whir(
        field, num_vars, inverse_rate, folding_parameters, num_out_of_domain_samples=2
    )
    setting.oracle, setting.opening = setting.scheme.commit(setting.f)
    assert len(setting.oracle.commitment.out_of_domain_values) == 2
    iop = _honest(setting)
    assert len(iop.transcript.entries["whir/1/out_of_domain_values"].result()) == 2
    assert "whir/1/out_of_domain/1" in iop.transcript.order

    def tamper(label, value):
        if label == "whir/1/out_of_domain_values":
            return (value[0], value[1] + field.one)
        return value

    with pytest.raises(Rejection, match="round 0 of iteration 1"):
        _replay(setting, iop, tamper)
