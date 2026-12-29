# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `Oracle.challenge_domain`: protocols over tables of a prime
field whose challenges are drawn in an extension of it. The reference is the
same claim with every table embedded in the extension: both runs must send
the same messages."""

from __future__ import annotations

import random
from typing import Any

import pytest
from vfhe.arith import (
    MLE,
    Field,
    FieldElement,
    MLE_Variable,
    PseudoMersenneField,
    SparseMLE,
)
from vfhe.circuit import add_gate, gkr, mul_gate
from vfhe.piop import (
    IOP,
    CommittedOracle,
    EqOracle,
    IdealPadCommitment,
    ImplicitOracle,
    OracleKind,
    Proof,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
)
from vfhe.piop.protocols import (
    GKR,
    LinearFormSum,
    OutputTest,
    Sumcheck,
    SumcheckProd,
    SumDefStart,
    VirtualEval,
    Zerocheck,
)
from vfhe.piop.relations import (
    Relation_Equal,
    Relation_Layer,
    Relation_LinearForm,
    Relation_Sum,
    Relation_SumProd,
    Relation_Zero,
)
from vfhe.piop.relations.circuit import Relation_CircuitSparseIndex

N = 4
X = [MLE_Variable(f"x{i}") for i in range(N)]


@pytest.fixture(params=["word", "pseudo_mersenne"])
def fields(request) -> tuple[Any, Any]:
    """A prime field and its quadratic extension."""
    if request.param == "word":
        return Field(562949948178433), Field(562949948178433, 2, 5)
    base = PseudoMersenneField.generate(100, two_adicity=8)
    return base, PseudoMersenneField(base.prime, degree=2)


def _iop(
    domain, strategy: str = "auto", pad: Any = None, fiat_shamir: bool = True
) -> IOP:
    iop = IOP(domain=domain, fiat_shamir=fiat_shamir, zero_knowledge=pad)
    sumcheck = Sumcheck()
    sumcheck.strategy = strategy
    iop.register(Relation_Zero, Zerocheck())
    iop.register(Relation_LinearForm, LinearFormSum())
    iop.register(Relation_Sum, sumcheck)
    iop.register(Relation_SumProd, SumcheckProd())
    iop.register(Relation_CircuitSparseIndex, GKR())
    iop.register(Relation_Equal, OutputTest())
    iop.register(Relation_Layer.Start, SumDefStart())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def _values(count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1 << 40) for _ in range(count)]


class _Tables:
    """Oracles to the same integer tables, held over the prime field with
    challenges in the extension (`small`) or over the extension alone."""

    def __init__(self, fields: tuple, small: bool) -> None:
        self.base, self.extension = fields
        self.small = small
        self.field = self.base if small else self.extension

    def __call__(self, values: list[int], variables=X, public=False) -> TableOracle:
        table = MLE(field=self.field, variables=variables, evaluations=values)
        domain = self.extension if self.small else None
        return TableOracle(table, public, challenge_domain=domain)

    def constraint(self, shift: int = 0) -> VirtualOracle:
        """`a * b - c`, zero on the hypercube, or `shift` in one place."""
        a, b = _values(1 << N, 1), _values(1 << N, 2)
        c = [x * y for x, y in zip(a, b, strict=True)]
        c[5] += shift
        return VirtualOracle(X, [self(a), self(b), self(c)], [(1, (0, 1)), (-1, (2,))])

    def sum(self, shift: int = 0) -> Statement:
        values = _values(1 << N, 3)
        return Statement(
            Relation_Sum(),
            oracles=[self(values)],
            value=self.field(sum(values) + shift),
        )

    def product(self, shift: int = 0) -> Statement:
        a, b = _values(1 << N, 1), _values(1 << N, 2)
        value = self.field(sum(x * y for x, y in zip(a, b, strict=True)) + shift)
        return Statement(Relation_SumProd(), oracles=[self(a), self(b)], value=value)

    def zero(self, shift: int = 0) -> Statement:
        return Statement(Relation_Zero(), oracles=[self.constraint(shift)])

    def linear_form(self, shift: int = 0) -> Statement:
        t, f = _values(1 << N, 4), _values(1 << N, 5)
        return Statement(
            Relation_LinearForm(),
            oracles=[self(f)],
            coefficients=self(t, public=True),
            value=self.field(sum(x * y for x, y in zip(t, f, strict=True)) + shift),
        )

    def circuit(self, shift: int = 0, public: bool = False) -> Statement:
        """`(a + b) + c d` as two layers."""
        circuit = gkr.Circuit(
            num_inputs=4,
            layers=[
                gkr.Layer(gates=[add_gate(0, 1), mul_gate(2, 3)]),
                gkr.Layer(gates=[add_gate(0, 1)]),
            ],
        )
        a, b, c, d = _values(4, 6)
        w_in = self([a, b, c, d], X[:2])
        out = self([a + b + c * d + shift, 0], X[2:3], public=public)
        relation = Relation_CircuitSparseIndex.indexed(circuit, self.field)
        return Statement(relation, oracles=(out, w_in))


CLAIMS = ["sum", "product", "zero", "linear_form", "circuit"]


def _elements(value: Any) -> list:
    if isinstance(value, FieldElement):
        return [value]
    return [e for part in value for e in _elements(part)]


def _transcript(iop: IOP, statement: Statement) -> list:
    """The messages and challenges of a run whose verdict is accept."""
    assert iop.run(statement)
    entries = iop.transcript.entries
    return [(label, entries[label].result()) for label in iop.transcript.order]


@pytest.mark.parametrize("claim", CLAIMS)
@pytest.mark.parametrize("strategy", ["auto", "dense"])
def test_the_messages_are_those_of_the_embedded_tables(fields, claim, strategy):
    """With the same challenges, a run over tables of the prime field sends
    what the run over the embedded tables sends, all of it in the extension."""
    _, extension = fields

    def run(small: bool) -> list:
        rng = random.Random(7)
        iop = _iop(extension, strategy, fiat_shamir=False)

        def fixed(_label: str, domain: Any = None) -> Any:
            assert domain == extension
            return domain.random_exceptional(seed=rng.randbytes(16))

        iop.verifier._draw_challenge = fixed  # type: ignore[method-assign]
        return _transcript(iop, getattr(_Tables(fields, small), claim)())

    small, embedded = run(True), run(False)
    assert [label for label, _ in small] == [label for label, _ in embedded]
    for (label, x), (_, y) in zip(small, embedded, strict=True):
        assert all(e.field == extension for e in _elements(x)), label
        assert x == y, label


@pytest.mark.parametrize("claim", CLAIMS)
def test_a_proof_is_accepted_and_a_false_claim_rejected(fields, claim):
    _, extension = fields
    make = getattr(_Tables(fields, True), claim)
    statement, false = make(), make(1)
    assert _iop(extension).verify(statement, _iop(extension).prove(statement))
    assert not _iop(extension).verify(false, _iop(extension).prove(false))


def test_a_message_in_the_prime_field_is_refused(fields):
    """The verifier reads round messages over the extension only."""
    _, extension = fields
    statement = _Tables(fields, True).sum()
    proof = _iop(extension).prove(statement)
    (label, honest), *rest = proof.messages
    assert label == "sumcheck/g0"
    halves = [
        sum(statement.oracles[0].polynomial.table.to_list()[i::2]) for i in (0, 1)
    ]
    assert honest == tuple(extension(int(half)) for half in halves)
    for wrong in (tuple(halves), (honest[0] + 1, honest[1] - 1)):
        assert not _iop(extension).verify(statement, Proof([(label, wrong), *rest]))


@pytest.mark.parametrize("shift", [0, 1])
def test_a_masked_zerocheck_over_the_prime_field(fields, shift):
    _, extension = fields
    statement = _Tables(fields, True).zero(shift)
    pad = IdealPadCommitment()
    proof = _iop(extension, pad=pad).prove(statement)
    verdict = _iop(extension, pad=pad).verify(statement, proof)
    assert verdict == (shift == 0)


@pytest.mark.parametrize("claim", ["sum", "product", "zero"])
def test_the_soundness_error_is_that_of_the_extension(fields, claim):
    base, extension = fields
    statement = getattr(_Tables(fields, True), claim)()
    protocol = {"sum": Sumcheck, "product": SumcheckProd, "zero": Zerocheck}[claim]()
    degree = 2 if claim == "product" else 1
    expected = degree * N / extension.exceptional_set_size
    assert protocol.soundness_error(statement) == pytest.approx(expected)
    assert extension.exceptional_set_size == base.prime**2


def test_the_domains_of_an_oracle(fields):
    base, extension = fields
    table = MLE(field=base, variables=X, evaluations=_values(1 << N, 1))
    small = TableOracle(table, challenge_domain=extension)
    assert (small.domain, small.challenge_domain) == (base, extension)
    assert TableOracle(table).challenge_domain == base
    # A scheme with one field, and one with two.
    scheme: Any = type("Scheme", (), {"domain": base})()
    assert CommittedOracle(X, None, scheme).challenge_domain == base
    scheme.challenge_domain = extension
    committed = CommittedOracle(X, None, scheme)
    assert (committed.domain, committed.challenge_domain) == (base, extension)
    # An oracle over others: the domain that contains theirs.
    eq = EqOracle(extension, [extension.one] * N, X)
    product = VirtualOracle.weighted(eq, small)
    assert product.domain == product.challenge_domain == extension
    public = VirtualOracle.product([TableOracle(table, public=True), small])
    assert (public.domain, public.challenge_domain) == (base, extension)
    assert ImplicitOracle(X).challenge_domain is None
    with pytest.raises(ValueError, match="challenge_domain"):
        TableOracle(table.embed(extension), challenge_domain=base)


def test_an_evaluation_claim_at_a_point_of_the_hypercube(fields):
    """No coordinate of the point is in the extension, and the values sent
    still are, for dense tables and for a sparse one that is zero there."""
    base, extension = fields
    a = _Tables(fields, True)(_values(1 << N, 1))
    empty = SparseMLE(variables=X, evaluations={3: base(9)}, field=base)
    b = TableOracle(empty, challenge_domain=extension)
    g = VirtualOracle(X, [a, b], [(1, (0,)), (1, (1,))])
    point = dict.fromkeys(X, 0)
    value = a.polynomial.table[0]
    statement = Statement(Relation_Eval(), oracles=[g], point=point, value=value)
    assert _iop(extension).verify(statement, _iop(extension).prove(statement))


def test_a_plain_table_is_queried_in_the_extension(fields):
    """The ideal decider takes a point of the extension for a table that
    names no challenge domain."""
    base, extension = fields
    table = MLE(field=base, variables=X, evaluations=_values(1 << N, 1))
    point = {v: extension.random_element(bytes([i])) for i, v in enumerate(X)}
    value = table.evaluate(point, in_place=False).constant()
    for claimed, holds in ((value, True), (value + 1, False)):
        fields_ = {"oracles": [TableOracle(table)], "point": point, "value": claimed}
        assert Statement(Relation_Eval(), **fields_).check() == holds
