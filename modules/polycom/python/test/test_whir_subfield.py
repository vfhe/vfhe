# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for WHIR with the tables over a prime field and the challenges in
an extension of it.

The committed codeword and its opened columns are over the prime field;
the claims' points and values, the later codewords and the final
polynomial are over the extension. The same statement is proven by a
scheme over the extension alone, on the embedded table, and the two agree
on what is true. A column outside the prime field is refused."""

import io

import pytest
from vfhe.arith import (
    MLE,
    Field,
    FieldVector,
    MLE_Variable,
    PseudoMersenneField,
    embed,
    is_extension_of_prime_field,
)
from vfhe.piop import (
    IOP,
    Protocol,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
)
from vfhe.piop.codec import ProofCodec
from vfhe.polycom import (
    LayerAnswers,
    SmoothReedSolomon,
    Whir,
    WhirEval,
    whir_parameters,
    whir_soundness_error,
)
from vfhe.polycom.codec import LayerAnswersCodec
from vfhe.polycom.parameters import _whir_message_bits

# (prime, degree of the extension, w of its polynomial x^degree - w): two
# word-size primes and a pseudo-Mersenne prime.
_FIELDS = {
    "p50, degree 2": (562949948178433, 2, 5),
    "p50, degree 4": (562949948178433, 4, 5),
    "p61, degree 2": (1152921504577486849, 2, 11),
    "pmf100, degree 2": (2**100 - 29360127, 2, None),
}
_SHAPE = (6, 2, (2, 2), (5, 4))  # num_vars, inverse_rate, folding, queries


@pytest.fixture(params=list(_FIELDS))
def fields(request):
    prime, degree, w = _FIELDS[request.param]
    return Field(prime, 1), Field(prime, degree, w)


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
    """A scheme with tables over `base` and challenges in `extension`, and
    two committed polynomials."""

    def __init__(self, base, extension):
        num_vars, inverse_rate, folding_parameters, self.queries = _SHAPE
        self.base, self.extension = base, extension
        self.scheme = Whir(
            base, num_vars, inverse_rate, folding_parameters, challenge_domain=extension
        )
        self.tables, self.oracles, self.openings = [], [], []
        for name in "fg":
            variables = [MLE_Variable(f"{name}{i}") for i in range(num_vars)]
            table = FieldVector(base, 1 << num_vars)
            table.sample_random(name.encode())
            f = MLE(field=base, variables=variables, evaluations=table)
            oracle, opening = self.scheme.commit(f)
            self.tables.append(f)
            self.oracles.append(oracle)
            self.openings.append(opening)

    def claim(self, which: int, seed: int) -> tuple:
        """A true claim on polynomial `which` at a point of the extension."""
        f = self.openings[which].polynomial
        point = {
            variable: self.extension.random_element(bytes([seed, i]) * 16)
            for i, variable in enumerate(f.variables)
        }
        return (
            self.oracles[which],
            point,
            f.evaluate(point, in_place=False).constant(),
        )

    def protocol(self) -> WhirEval:
        return WhirEval(self.scheme, self.queries)

    def iop(self, fiat_shamir: bool = False) -> IOP:
        iop = IOP(domain=self.extension, fiat_shamir=fiat_shamir)
        iop.register(_Claims, _FanOut())
        iop.register(Relation_Eval, self.protocol())
        return iop


def _statement(claims) -> Statement:
    return Statement(_Claims(), claims=tuple(claims))


def test_the_supported_pairs_of_fields(fields):
    base, extension = fields
    assert is_extension_of_prime_field(extension, base)
    assert not is_extension_of_prime_field(base, extension)
    assert not is_extension_of_prime_field(extension, extension)
    for prime in (1152921504577486849, 562949948178433, 2**100 - 29360127):
        other = Field(prime, 1)
        assert is_extension_of_prime_field(extension, other) == (other == base)
    assert not is_extension_of_prime_field(extension, PseudoMersenneField.generate(156))
    other = Field(562949948178433 if base.prime > 2**50 else 1152921504577486849, 1)
    with pytest.raises(ValueError, match="challenges' field must be"):
        Whir(extension, 6, 2, (2, 2), challenge_domain=base)
    with pytest.raises(ValueError, match="challenges' field must be"):
        Whir(other, 6, 2, (2, 2), challenge_domain=extension)


def test_embedding_keeps_the_values(fields):
    base, extension = fields
    vector = FieldVector(base, 9)
    vector.sample_random(b"embed")
    embedded = embed(vector, extension)
    assert embedded.field == extension and len(embedded) == 9
    for value, element in zip(vector.to_list(), embedded.to_list(), strict=True):
        assert element == extension(int(value))
    assert vector.to_list()[0] == base(int(vector.to_list()[0]))


def test_the_transposed_evaluation_with_coefficients_in_the_extension(fields):
    """Against its definition, for a code over the prime field."""
    base, extension = fields
    code = SmoothReedSolomon(base, 5, 4, 2)
    positions = [7, 0, 30, 12]
    points = embed(code.points(positions), extension).to_list()
    coefficients = FieldVector(extension, 4)
    coefficients.sample_random(b"transposed")
    powers = code.transposed_evaluation(positions, coefficients).to_list()
    assert len(powers) == 8
    for e, power in enumerate(powers):
        terms = zip(coefficients.to_list(), points, strict=True)
        assert power == sum((c * z**e for c, z in terms), start=extension.zero)


def test_embedded_columns_fold_at_challenges_of_the_extension(fields):
    base, extension = fields
    code = SmoothReedSolomon(base, 5, 2, 3)
    coefficients = FieldVector(base, 32)
    coefficients.sample_random(b"fold")
    word = code.encode(coefficients)
    columns = code.columns_at(word, [3, 0, 5])
    challenges = [extension.random_element(bytes([i]) * 32) for i in range(3)]
    embedded = embed(columns, extension)
    folded = code.fold_columns(embedded, challenges)
    assert folded.field == extension
    # The definition, on the embedded columns.
    entries = [extension(int(c)) for c in columns.to_list()]
    a, b, c = challenges
    for index in range(3):
        column = entries[8 * index : 8 * index + 8]
        expected = extension.zero
        for e, coefficient in enumerate(column):
            term = coefficient
            for bit, challenge in enumerate((a, b, c)):
                if (e >> bit) & 1:
                    term = term * challenge
            expected = expected + term
        assert folded[index] == expected
    for given, mixed in (
        (columns, challenges),
        (embedded, [challenges[0], challenges[1], base.one]),
    ):
        with pytest.raises(ValueError, match="not elements of the columns' field"):
            code.fold_columns(given, mixed)


def test_the_commitment_is_over_the_prime_field_and_its_values_in_the_extension(
    fields,
):
    base, extension = fields
    setting = _Setting(base, extension)
    opening, commitment = setting.openings[0], setting.oracles[0].commitment
    assert opening.word.field == base
    assert opening.polynomial.field == extension
    assert setting.scheme.codes[0].field == base
    assert all(code.field == extension for code in setting.scheme.codes[1:])
    (z,) = setting.scheme.out_of_domain_points(commitment.root)
    assert z.field == extension
    horner = extension.zero
    for coefficient in reversed(setting.tables[0].to_coefficients().table.to_list()):
        horner = horner * z + extension(int(coefficient))
    assert commitment.out_of_domain_values == (horner,)
    assert setting.scheme.open(commitment, setting.tables[0])
    assert not setting.scheme.open(commitment, setting.tables[1])
    with pytest.raises(TypeError, match="tables of values over its field"):
        setting.scheme.commit(opening.polynomial)  # a table over the extension


def test_claims_at_points_of_the_extension(fields):
    setting = _Setting(*fields)
    for claims in (
        [setting.claim(0, 1)],
        [setting.claim(0, 1), setting.claim(0, 2)],
        [setting.claim(0, 1), setting.claim(1, 2), setting.claim(1, 3)],
    ):
        iop = setting.iop()
        assert iop.run(_statement(claims))
        answers = iop.transcript.entries["whir/0/0/columns"].result()
        first = answers if isinstance(answers, LayerAnswers) else answers[0]
        assert first.leaves[0].field == setting.base
        later = iop.transcript.entries["whir/0/1/columns"].result()
        assert later.leaves[0].field == setting.extension
        for wrong in range(len(claims)):
            false = [
                (o, p, v + setting.extension.one) if i == wrong else (o, p, v)
                for i, (o, p, v) in enumerate(claims)
            ]
            assert not setting.iop().run(_statement(false))


def test_one_iteration_checks_the_final_polynomial_on_the_committed_codeword(
    fields,
):
    """With one iteration the last codeword is the committed one, over the
    prime field, and the final polynomial is over the extension."""
    base, extension = fields
    scheme = Whir(base, 5, 4, (3,), challenge_domain=extension)
    table = FieldVector(base, 32)
    table.sample_random(b"one iteration")
    f = MLE(field=base, num_vars=5, evaluations=table)
    oracle, opening = scheme.commit(f)
    point = {
        v: extension.random_element(bytes([i]) * 32) for i, v in enumerate(f.variables)
    }
    value = opening.polynomial.evaluate(point, in_place=False).constant()
    for claimed, accepted in ((value, True), (value + extension.one, False)):
        iop = IOP(domain=extension)
        iop.register(Relation_Eval, WhirEval(scheme, (6,)))
        statement = Statement(
            Relation_Eval(), oracles=(oracle,), point=point, value=claimed
        )
        assert iop.run(statement) == accepted


def test_an_argument_and_its_bytes(fields):
    setting = _Setting(*fields)
    claims = [setting.claim(0, 1), setting.claim(1, 2)]
    proof = setting.iop(fiat_shamir=True).prove(_statement(claims))
    assert setting.iop(fiat_shamir=True).verify(_statement(claims), proof)
    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
    decoded = ProofCodec(
        setting.base, setting.extension, message_types=[LayerAnswersCodec()]
    ).decode_strict(io.BytesIO(stream.getvalue()))
    assert setting.iop(fiat_shamir=True).verify(_statement(claims), decoded)


def test_a_bundle_s_proof_has_the_counted_size(fields):
    """The elements and roots of a real proof on both polynomials, one by
    one, against the count `whir_parameters` compares shapes with: the
    committed codewords' columns at the size of an element of the prime
    field, every other element at the size of one of the extension; the
    multiproofs are left out."""
    setting = _Setting(*fields)
    claims = [setting.claim(0, 1), setting.claim(1, 2), setting.claim(0, 3)]
    proof = setting.iop(fiat_shamir=True).prove(_statement(claims))
    table_elements = elements = roots = 0
    for _, message in proof.messages:
        if isinstance(message, bytes):
            roots += 1
            continue
        if isinstance(message, LayerAnswers):
            message = (message,)
        if isinstance(message[0], LayerAnswers):
            for answers in message:
                columns = answers.leaves[0]
                if columns.field == setting.base:
                    table_elements += len(columns)
                else:
                    elements += len(columns)
        else:
            elements += len(message)
    assert table_elements == 2 * (_SHAPE[3][0] << _SHAPE[2][0])
    num_vars, _, folding_parameters, queries = _SHAPE
    # An element of the extension counts 1, one of the prime field 10^3 and
    # a root 10^7, so the three counts are compared.
    assert (
        _whir_message_bits(
            1,
            10**7,
            num_vars,
            folding_parameters,
            queries,
            1,
            polynomials=2,
            table_element_bits=10**3,
        )
        == elements + 10**3 * table_elements + 10**7 * roots
    )


def test_the_same_claim_under_a_scheme_over_the_extension_alone(fields):
    """The table embedded and committed over the extension: the same claim
    is true, and the proof with the prime-field commitment is smaller."""
    base, extension = fields
    setting = _Setting(base, extension)
    oracle, point, value = setting.claim(0, 7)
    num_vars, inverse_rate, folding_parameters, queries = _SHAPE
    whole = Whir(extension, num_vars, inverse_rate, folding_parameters)
    embedded = MLE(
        field=extension,
        variables=setting.tables[0].variables,
        evaluations=embed(setting.tables[0].table, extension),
    )
    whole_oracle, _ = whole.commit(embedded)

    def proof_bytes(scheme, committed) -> int:
        def iop():
            run = IOP(domain=extension, fiat_shamir=True)
            run.register(Relation_Eval, WhirEval(scheme, queries))
            return run

        statement = {"oracles": (committed,), "point": point, "value": value}
        proof = iop().prove(Statement(Relation_Eval(), **statement))
        assert iop().verify(Statement(Relation_Eval(), **statement), proof)
        stream = io.BytesIO()
        ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
        return len(stream.getvalue())

    assert proof_bytes(setting.scheme, oracle) < proof_bytes(whole, whole_oracle)


def test_a_column_outside_the_prime_field_is_refused(fields):
    base, extension = fields
    setting = _Setting(base, extension)
    claims = [setting.claim(0, 1)]
    honest = setting.iop()
    assert honest.run(_statement(claims))
    protocol = setting.protocol()
    iop = setting.iop()
    for label in honest.transcript.order:
        value = honest.transcript.entries[label].result()
        if label == "whir/0/0/columns":
            value = LayerAnswers((embed(value.leaves[0], extension),), value.multiproof)
        iop.transcript.write(label, value)
    statements = _FanOut()._out([_statement(claims)])
    with pytest.raises(Rejection, match="iteration 0: malformed columns"):
        iop.loop.run_until_complete(protocol.verify(iop.verifier, statements))


def test_parameters_with_challenges_in_an_extension():
    prime = 562949948178433
    base, extension = Field(prime, 1), Field(prime, 4, 5)
    split = whir_parameters(base, 12, challenge_domain=extension)
    whole = whir_parameters(extension, 12)
    assert split.soundness_error <= 2.0**-128
    # Every bound is over the extension: the error of the chosen shape is
    # what a scheme over the extension alone has with the same queries.
    assert split.soundness_error == whir_soundness_error(
        extension.exceptional_set_size,
        12,
        split.inverse_rate,
        split.folding_parameters,
        split.queries,
    )
    # The committed codeword's columns cost a quarter, so the proof is
    # smaller, and the search may spend more of it on them.
    assert split.proof_bits < whole.proof_bits
    with pytest.raises(ValueError, match="no whir parameters reach"):
        whir_parameters(base, 12)  # 49 bits alone
    scheme = Whir(
        base,
        12,
        split.inverse_rate,
        split.folding_parameters,
        challenge_domain=extension,
    )
    assert WhirEval(scheme, split.queries).soundness_error(None) == pytest.approx(
        split.soundness_error
    )


@pytest.mark.parametrize("regime", ["unique", "johnson"])
def test_128_bits_over_a_100_bit_prime(regime):
    """The prime alone has no parameters at 128 bits; with challenges in its
    quadratic extension a proof is made, encoded and verified, and has the
    size the parameters give."""
    base = PseudoMersenneField.generate(100, two_adicity=22)
    extension = PseudoMersenneField(base.prime, degree=2)
    with pytest.raises(ValueError, match="no whir parameters reach"):
        whir_parameters(base, 12, regime=regime)
    chosen = whir_parameters(base, 12, regime=regime, challenge_domain=extension)
    assert chosen.soundness_error <= 2.0**-128
    scheme = Whir(
        base,
        12,
        chosen.inverse_rate,
        chosen.folding_parameters,
        chosen.num_out_of_domain_samples,
        extension,
    )
    table = FieldVector(base, 1 << 12)
    table.sample_random(b"128 bits")
    oracle, opening = scheme.commit(MLE(field=base, num_vars=12, evaluations=table))
    f = opening.polynomial
    point = {v: extension.random_element(bytes([i])) for i, v in enumerate(f.variables)}
    value = f.evaluate(point, in_place=False).constant()

    def iop() -> IOP:
        iop = IOP(domain=extension, fiat_shamir=True)
        iop.register(Relation_Eval, WhirEval(scheme, chosen.queries))
        return iop

    def claim(value) -> Statement:
        return Statement(Relation_Eval(), oracles=(oracle,), point=point, value=value)

    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(
        iop().prove(claim(value)), stream
    )
    assert 8 * len(stream.getvalue()) == pytest.approx(chosen.proof_bits, rel=0.05)
    codec = ProofCodec(base, extension, message_types=[LayerAnswersCodec()])
    proof = codec.decode_strict(io.BytesIO(stream.getvalue()))
    assert iop().verify(claim(value), proof)
    assert not iop().verify(claim(value + 1), proof)
