# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for WHIR on several committed polynomials, and for oracle messages
compiled with it.

A bundle of claims on several commitments is one run on a combination of
the polynomials [ACFY24b, Construction 7.4], after Basefold's reduction to
a common point. Honest bundles accept, interactively and as an argument;
a false value anywhere is rejected; each message the bundle adds (the
common-point values, the values at the commitments' out-of-domain points,
one answer per commitment on the first codeword) is changed in a
replay, and the test names the rejection it expects.

`WhirMessages` is run under the range proof of `vfhe.piop`, with the
ring-valued table committed by Basefold next to it."""

import io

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
from vfhe.crypto import DIGEST_LEN
from vfhe.piop import (
    IOP,
    OracleKind,
    Protocol,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
)
from vfhe.piop.codec import ProofCodec
from vfhe.piop.protocols import Lookup, RangeDecomposition, Sumcheck, VirtualEval
from vfhe.piop.relations import Relation_Lookup, Relation_Range, Relation_Sum
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    FoldableRS,
    LayerAnswers,
    Whir,
    WhirEval,
    WhirMessages,
    whir_messages,
    whir_parameters,
    whir_soundness_error,
)
from vfhe.polycom.codec import LayerAnswersCodec
from vfhe.polycom.parameters import _whir_message_bits

_FIELDS = {
    "p50": lambda: Field(562949948178433, 2, 5),
    "pmf156": lambda: PseudoMersenneField.generate(156, two_adicity=10),
}
_SHAPE = (6, 2, (2, 2), (5, 4))  # num_vars, inverse_rate, folding, queries


@pytest.fixture(params=list(_FIELDS))
def field(request):
    return _FIELDS[request.param]()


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


class _Bundles:
    """A scheme, three committed polynomials on their own variables, and
    claims on them."""

    def __init__(self, field, samples: int = 1):
        num_vars, inverse_rate, folding_parameters, self.queries = _SHAPE
        self.field = field
        self.scheme = Whir(field, num_vars, inverse_rate, folding_parameters, samples)
        self.polynomials, self.oracles, self.openings = [], [], []
        for name in "fgh":
            variables = [MLE_Variable(f"{name}{i}") for i in range(num_vars)]
            table = FieldVector(field, 1 << num_vars)
            table.sample_random(name.encode())
            f = MLE(field=field, variables=variables, evaluations=table)
            oracle, opening = self.scheme.commit(f)
            self.polynomials.append(f)
            self.oracles.append(oracle)
            self.openings.append(opening)

    def claim(self, which: int, seed: int) -> tuple:
        """A true claim on polynomial `which`, at the point `seed` names
        (the same coordinates for every polynomial)."""
        f = self.polynomials[which]
        point = {
            variable: self.field.random_element(bytes([seed, i]) * 16)
            for i, variable in enumerate(f.variables)
        }
        return (
            self.oracles[which],
            point,
            f.evaluate(point, in_place=False).constant(),
        )

    def claims(self, items) -> tuple:
        return tuple(self.claim(which, seed) for which, seed in items)

    def protocol(self) -> WhirEval:
        return WhirEval(self.scheme, self.queries)

    def iop(self, fiat_shamir: bool = False) -> IOP:
        iop = IOP(domain=self.field, fiat_shamir=fiat_shamir)
        iop.register(_Claims, _FanOut())
        iop.register(Relation_Eval, self.protocol())
        return iop


# (polynomial, point) of each claim.
_BUNDLES = {
    "two polynomials, three points": [(0, 1), (0, 2), (1, 3)],
    "three polynomials, one point": [(0, 5), (1, 5), (2, 5)],
    "three polynomials, four points": [(0, 1), (1, 2), (2, 3), (1, 4)],
}


@pytest.fixture(params=list(_BUNDLES))
def items(request):
    return _BUNDLES[request.param]


def _statement(claims) -> Statement:
    return Statement(_Claims(), claims=tuple(claims))


def _replay(bundles: _Bundles, honest: IOP, claims, tamper) -> None:
    """Run the verifier alone on the messages and coins of `honest`, with
    ``tamper(label, value)`` in place of each value. Returns when it
    accepts, and lets its `Rejection` out when it does not."""
    protocol = bundles.protocol()
    iop = bundles.iop()
    for label in honest.transcript.order:
        value = honest.transcript.entries[label].result()
        iop.transcript.write(label, tamper(label, value))
    # The claims as the fan-out gives them, so that they carry the paths
    # the honest run's labels were written under.
    statements = _FanOut()._out([_statement(claims)])
    iop.loop.run_until_complete(protocol.verify(iop.verifier, statements))


def test_an_honest_bundle_is_one_run(field, items):
    bundles = _Bundles(field)
    claims = bundles.claims(items)
    iop = bundles.iop()
    assert iop.run(_statement(claims))
    order = iop.transcript.order
    assert sum(label.endswith("/final") for label in order) == 1
    same_point = len({seed for _, seed in items}) == 1
    assert ("whir/0/point/q" in order) != same_point
    count = len({which for which, _ in items})
    assert (
        len(iop.transcript.entries["whir/0/0/out_of_domain_values"].result())
        == count * count
    )
    answers = iop.transcript.entries["whir/0/0/columns"].result()
    assert isinstance(answers, tuple) and len(answers) == count
    assert isinstance(iop.transcript.entries["whir/0/1/columns"].result(), LayerAnswers)
    _replay(bundles, iop, claims, lambda _label, value: value)  # positive control


def test_the_messages_of_a_bundle_in_order(field):
    bundles = _Bundles(field)
    iop = bundles.iop()
    assert iop.run(_statement(bundles.claims(_BUNDLES["three polynomials, one point"])))
    assert iop.transcript.order[:6] == [
        "whir/0/0/out_of_domain_values",
        "whir/0/polynomials",
        "whir/0/0/combination",
        "whir/0/0/round0",
        "whir/0/0/fold0",
        "whir/0/0/round1",
    ]


def test_a_false_value_anywhere_is_rejected(field, items):
    bundles = _Bundles(field)
    claims = bundles.claims(items)
    for wrong in range(len(claims)):
        false = [
            (o, p, v + field.one) if i == wrong else (o, p, v)
            for i, (o, p, v) in enumerate(claims)
        ]
        assert not bundles.iop().run(_statement(false))


def test_a_bundle_as_an_argument_and_through_its_bytes(field, items):
    bundles = _Bundles(field)
    claims = bundles.claims(items)
    proof = bundles.iop(fiat_shamir=True).prove(_statement(claims))
    assert bundles.iop(fiat_shamir=True).verify(_statement(claims), proof)
    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
    decoded = ProofCodec(field, message_types=[LayerAnswersCodec()]).decode_strict(
        io.BytesIO(stream.getvalue())
    )
    assert bundles.iop(fiat_shamir=True).verify(_statement(claims), decoded)


def test_a_wrong_value_at_another_commitment_s_sample_fails_the_first_round(field):
    bundles = _Bundles(field)
    claims = bundles.claims(_BUNDLES["two polynomials, three points"])
    honest = bundles.iop()
    assert honest.run(_statement(claims))

    def tamper(label, value):
        # Polynomial 0 at the point of commitment 1.
        if label == "whir/0/0/out_of_domain_values":
            return (value[0], value[1] + field.one, *value[2:])
        return value

    with pytest.raises(Rejection, match="round 0 of iteration 0"):
        _replay(bundles, honest, claims, tamper)

    def own(label, value):
        # Polynomial 0 at the point of its own commitment.
        if label == "whir/0/0/out_of_domain_values":
            return (value[0] + field.one, *value[1:])
        return value

    with pytest.raises(Rejection, match="differs from the commitment's"):
        _replay(bundles, honest, claims, own)


def test_wrong_common_point_values_are_rejected(field):
    bundles = _Bundles(field)
    claims = bundles.claims(_BUNDLES["two polynomials, three points"])
    honest = bundles.iop()
    assert honest.run(_statement(claims))

    def tamper(label, value):
        if label == "whir/0/point/q":
            return (value[0] + field.one, value[1])
        return value

    with pytest.raises(Rejection, match="common-point values do not match"):
        _replay(bundles, honest, claims, tamper)


def test_each_commitment_answers_the_queries_on_the_first_codeword(field):
    bundles = _Bundles(field)
    claims = bundles.claims(_BUNDLES["two polynomials, three points"])
    honest = bundles.iop()
    assert honest.run(_statement(claims))

    def second_changed(label, value):
        if label == "whir/0/0/columns":
            columns = value[1].leaves[0]
            changed = columns + FieldVector(field, [1] * len(columns))
            return (value[0], LayerAnswers((changed,), value[1].multiproof))
        return value

    with pytest.raises(Rejection, match="iteration 0: Merkle multiproof rejected"):
        _replay(bundles, honest, claims, second_changed)

    def swapped(label, value):
        return (value[1], value[0]) if label == "whir/0/0/columns" else value

    with pytest.raises(Rejection, match="iteration 0: Merkle multiproof rejected"):
        _replay(bundles, honest, claims, swapped)

    for malformed in (lambda v: v[0], lambda v: list(v), lambda v: (*v, v[0])):

        def tamper(label, value, malformed=malformed):
            return malformed(value) if label == "whir/0/0/columns" else value

        with pytest.raises(Rejection, match="iteration 0: malformed answers"):
            _replay(bundles, honest, claims, tamper)


def test_two_samples_per_codeword_in_a_bundle(field):
    bundles = _Bundles(field, samples=2)
    claims = bundles.claims(_BUNDLES["three polynomials, four points"])
    iop = bundles.iop()
    assert iop.run(_statement(claims))
    # Three polynomials, each at the two samples of the three commitments.
    assert (
        len(iop.transcript.entries["whir/0/0/out_of_domain_values"].result())
        == 3 * 3 * 2
    )

    def tamper(label, value):
        # Polynomial 0 at the first sample of commitment 1.
        if label == "whir/0/0/out_of_domain_values":
            return (*value[:2], value[2] + field.one, *value[3:])
        return value

    with pytest.raises(Rejection, match="round 0 of iteration 0"):
        _replay(bundles, iop, claims, tamper)


# The soundness error of a bundle.


def test_the_terms_a_bundle_adds():
    # A small field and many queries, so that the terms in the field's
    # size are the whole error and the comparison below sees them.
    size, num_vars, inverse_rate = 2**70, 12, 4
    shape = (size, num_vars, inverse_rate, (4, 4), (600, 600))
    one = whir_soundness_error(*shape, claims=1)
    # With several polynomials the first combination has one claim per
    # sample of each commitment and one at the common point.
    for polynomials, claims, samples in ((2, 2, 1), (3, 7, 1), (3, 5, 2)):
        length = inverse_rate * 2**num_vars
        added = (
            (2 * num_vars + claims - 1) / size
            + (polynomials - 1) / 2 * (2**num_vars / size) ** samples
            + (polynomials - 1) * (length + 1) / size
            + (polynomials * samples) / size
        )
        alone = whir_soundness_error(
            *shape, claims=1, num_out_of_domain_samples=samples
        )
        without_first = alone - (1 + samples - 1) / size
        bundle = whir_soundness_error(
            *shape,
            claims=claims,
            num_out_of_domain_samples=samples,
            polynomials=polynomials,
        )
        # The later codewords' combinations count the samples too, in both.
        assert added > 0.01 * alone
        assert bundle == pytest.approx(without_first + added, rel=1e-9)
    assert whir_soundness_error(*shape, claims=2, polynomials=2) > one
    with pytest.raises(ValueError, match="unique decoding only"):
        whir_soundness_error(*shape, (5, None), claims=2, polynomials=2)
    assert whir_soundness_error(*shape, (None, 5), claims=2, polynomials=2) > 0


def test_parameters_for_a_bundle():
    field = PseudoMersenneField.generate(208, two_adicity=20)
    alone = whir_parameters(field, 16, regime="johnson")
    bundle = whir_parameters(field, 16, regime="johnson", claims=6, polynomials=3)
    assert bundle.soundness_error <= 2.0**-128
    assert bundle.multiplicities[0] is None and alone.multiplicities[0] is not None
    assert any(bundle.multiplicities[1:])
    protocol = WhirEval(
        Whir(field, 16, bundle.inverse_rate, bundle.folding_parameters),
        bundle.queries,
    )
    assert protocol.soundness_error(
        None, multiplicities=bundle.multiplicities, claims=6, polynomials=3
    ) == pytest.approx(bundle.soundness_error)
    with pytest.raises(ValueError, match="one claim per polynomial"):
        whir_parameters(field, 16, claims=2, polynomials=3)


@pytest.mark.parametrize("samples", [1, 2])
def test_a_bundle_s_proof_has_the_counted_size(field, samples):
    """The elements and roots of a real proof, one by one, against the count
    `whir_parameters` compares shapes with; the multiproofs are left out."""
    bundles = _Bundles(field, samples)
    items = _BUNDLES["three polynomials, four points"]
    proof = bundles.iop(fiat_shamir=True).prove(_statement(bundles.claims(items)))
    elements = roots = 0
    for _, message in proof.messages:
        if isinstance(message, bytes):
            roots += 1
        elif isinstance(message, LayerAnswers):
            elements += len(message.leaves[0])
        elif isinstance(message[0], LayerAnswers):
            assert len(message) == 3
            elements += sum(len(answers.leaves[0]) for answers in message)
        else:
            elements += len(message)
    num_vars, _, folding_parameters, queries = _SHAPE
    # An element counts 1 and a root 10^6, so both counts are compared.
    assert (
        _whir_message_bits(
            1, 10**6, num_vars, folding_parameters, queries, samples, polynomials=3
        )
        == elements + 10**6 * roots
    )


def test_the_size_of_a_bundle_decides_its_parameters():
    """Every commitment opens columns of the first codeword, so a large
    bundle prefers shorter columns, and its proof is several times longer."""
    field = PseudoMersenneField.generate(208, two_adicity=20)
    alone = whir_parameters(field, 16)
    bundle = whir_parameters(field, 16, claims=8, polynomials=8)
    assert (alone.folding_parameters[0], bundle.folding_parameters[0]) == (3, 2)
    assert 3 < bundle.proof_bits / alone.proof_bits < 4


# Oracle messages compiled with WHIR.

BOUND = 1 << 6
CHUNKS = 2
ELL = 2
NU = 3
ALPHABET = 1 << 8
KAPPA = 2

#: The oracles the range proof and the lookup send, in transcript order.
SENT = ["range/mu", "read_ts", "final_cts", "f1_WSmu", "f1_RS", "f1_WSt", "f1_S"]


@pytest.fixture(params=[208, 156])
def large_field(request):
    return PseudoMersenneField.generate(request.param, two_adicity=8)


class _RangeProof:
    """The range proof on a table `v` over a ring, committed by Basefold,
    with every table the proof sends committed by WHIR: one scheme for the
    tables of ``2^6`` entries and one for the digit table of ``2^3``."""

    def __init__(self, field, sent=()):
        self.field, self.sent = field, sent
        self.ring = Ring(1 << NU, prime_size=[30, 30], split_degree=1)
        table = [
            Polynomial(self.ring).from_array(
                [(131 * i + 17 * k + 5) % BOUND for k in range(self.ring.N)]
            )
            for i in range(1 << ELL)
        ]
        variables = [MLE_Variable(f"x{i}") for i in range(ELL)]
        self.v_table = MLE(ring=self.ring, variables=variables, evaluations=table)
        self.schemes = [
            scheme
            for scheme in (Whir(field, 6, 2, (2, 2)), Whir(field, 3, 2, (1, 1)))
            if scheme.num_vars not in sent
        ]
        self.queries = {6: (5, 4), 3: (4, 3)}
        self.ring_scheme = Basefold(FoldableRS(self.ring, k0=2, c=4, d=ELL - 1))
        self.v, self.v_opening = self.ring_scheme.commit(self.v_table)
        self.statement = Statement(Relation_Range(BOUND), oracles=[self.v])

    def iop(self, **options) -> IOP:
        messages = WhirMessages(self.schemes, sent=self.sent)
        iop = IOP(domain=self.field, **options)
        iop.register(
            Relation_Range,
            RangeDecomposition(
                self.field,
                ELL + NU,
                ALPHABET,
                KAPPA,
                self.ring,
                CHUNKS,
                messages=messages,
            ),
        )
        iop.register(Relation_Lookup, Lookup(self.field, messages=messages))
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for scheme in self.schemes:
            iop.register(Relation_Eval, WhirEval(scheme, self.queries[scheme.num_vars]))
        iop.register(Relation_Eval, BasefoldEval(self.ring_scheme, rep=4))
        iop.prover.witnesses[self.v] = self.v_table
        iop.prover.witnesses[self.v.commitment] = self.v_opening
        return iop


def _sent(iop: IOP, name: str):
    """The transcript entry of the oracle message `name`."""
    (label,) = [x for x in iop.transcript.order if x.endswith(name)]
    return iop.transcript.entries[label].result()


def test_a_range_proof_compiled_with_whir(large_field):
    setup = _RangeProof(large_field)
    iop = setup.iop()
    assert iop.run(setup.statement)
    for name in SENT:
        root, values = _sent(iop, name)
        assert isinstance(root, bytes) and len(root) == DIGEST_LEN, name
        assert len(values) == 1
    order = iop.transcript.order
    # One run of WHIR per scheme, and Basefold's for `v`.
    assert sum(x.startswith("whir") and x.endswith("/final") for x in order) == 2
    assert sum(x.startswith("basefold") and x.endswith("/answers") for x in order) == 1
    # The oracles a proof sends are committed for its prover.
    assert all(not scheme.openings for scheme in setup.schemes)


def test_a_compiled_range_proof_as_an_argument(large_field):
    setup = _RangeProof(large_field)
    proof = setup.iop(fiat_shamir=True).prove(setup.statement)
    assert setup.iop(fiat_shamir=True).verify(setup.statement, proof)
    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
    decoded = ProofCodec(
        large_field, setup.ring, message_types=[LayerAnswersCodec()]
    ).decode_strict(io.BytesIO(stream.getvalue()))
    assert setup.iop(fiat_shamir=True).verify(setup.statement, decoded)


@pytest.mark.parametrize("part", ["root", "value"])
def test_a_changed_commitment_message_is_rejected(large_field, part):
    setup = _RangeProof(large_field)
    honest = setup.iop()
    assert honest.run(setup.statement)
    iop = setup.iop()
    for label in honest.transcript.order:
        value = honest.transcript.entries[label].result()
        if label.endswith("range/mu"):
            root, values = value
            if part == "root":
                value = (bytes(DIGEST_LEN), values)
            else:
                value = (root, (values[0] + large_field.one,))
        iop.transcript.write(label, value)
    assert not iop.loop.run_until_complete(iop.verifier.verify(setup.statement))


def test_a_size_without_a_scheme_is_sent_as_its_entries(large_field):
    setup = _RangeProof(large_field, sent=(3,))
    iop = setup.iop()
    assert iop.run(setup.statement)
    assert isinstance(_sent(iop, "final_cts"), FieldVector)
    assert isinstance(_sent(iop, "range/mu"), tuple)
    assert (
        sum(x.startswith("whir") and x.endswith("/final") for x in iop.transcript.order)
        == 1
    )


def test_messages_are_one_scheme_per_size(large_field):
    six, three = Whir(large_field, 6, 2, (2, 2)), Whir(large_field, 3, 2, (1, 1))
    with pytest.raises(ValueError, match="two schemes"):
        WhirMessages([six, Whir(large_field, 6, 4, (2, 2))])
    with pytest.raises(ValueError, match="both sent and committed"):
        WhirMessages([six, three], sent=(3,))
    messages = WhirMessages([six, three])
    assert messages.digest() == WhirMessages([three, six]).digest()
    assert messages.digest() != WhirMessages([six]).digest()
    assert messages.digest() != WhirMessages([six], sent=(3,)).digest()
    iop = IOP(domain=large_field)
    table = MLE(field=large_field, num_vars=4, evaluations=FieldVector(large_field, 16))
    with pytest.raises(ValueError, match="no scheme for tables of 2\\^4"):
        messages.send(iop.prover, "t", table)
    sent = WhirMessages([six], sent=(4,)).send(iop.prover, "t", table)
    assert isinstance(sent, TableOracle) and sent.public


def test_whir_messages_chooses_a_scheme_per_size():
    field = Field(562949948178433, 2, 5)
    messages, protocols = whir_messages(field, [10, 2, 12], security_bits=40)
    # A table of four entries has too few columns for the queries: it is
    # sent as its entries.
    assert sorted(messages.schemes) == [10, 12] and messages.sent == {2}
    for protocol in protocols:
        chosen = whir_parameters(field, protocol.scheme.num_vars, security_bits=40)
        assert protocol.queries == chosen.queries
        assert protocol.scheme.folding_parameters == chosen.folding_parameters
        assert messages.schemes[protocol.scheme.num_vars] is protocol.scheme
        assert protocol.soundness_error(None) <= 2.0**-40
    with pytest.raises(ValueError, match="no whir parameters reach"):
        whir_messages(field, [10, 12])
    with pytest.raises(ValueError, match="no table sizes"):
        whir_messages(field, [])
