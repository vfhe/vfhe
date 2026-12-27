# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `Zerocheck` and `LinearFormSum`, the reductions of
`Relation_Zero` and `Relation_LinearForm` to a sum: the sum each one emits
against the definition, runs in the clear, with Fiat-Shamir and in
zero-knowledge over a ring and three kinds of field, false claims, changed
messages, the challenge at which a false zero claim passes, and the
statements the linear form refuses."""

from __future__ import annotations

import random
from typing import Any

import pytest
from vfhe.arith import (
    MLE,
    Field,
    MLE_Variable,
    Polynomial,
    PseudoMersenneField,
    Ring,
    RNSRing,
)
from vfhe.piop import (
    IOP,
    ClosedFormOracle,
    EqOracle,
    IdealPadCommitment,
    OracleKind,
    Proof,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
)
from vfhe.piop.protocols import LinearFormSum, Sumcheck, VirtualEval, Zerocheck
from vfhe.piop.relation import hypercube
from vfhe.piop.relations import Relation_LinearForm, Relation_Sum, Relation_Zero

DOMAINS: dict[str, Any] = {
    "ring": lambda: Ring(64, prime_size=[45], split_degree=4),
    "prime": lambda: Field(562949948178433),
    "extension": lambda: Ring(64, prime_size=[45], split_degree=4).residue_field(0),
    "pseudo-mersenne": lambda: PseudoMersenneField.generate(260, two_adicity=8),
}
RUNS = ["interactive", "fiat-shamir", "zero-knowledge"]

NUM_VARS = 3


@pytest.fixture(params=DOMAINS)
def domain(request) -> Any:
    return DOMAINS[request.param]()


def _element(domain: Any, value: int) -> Any:
    """Return the integer `value` as an element of `domain`."""
    if isinstance(domain, RNSRing):
        return Polynomial(domain).from_array([value])
    return domain(value)


def _table(domain: Any, variables: list, values: list) -> MLE:
    """Return the table over `variables` with the integers `values`."""
    entries = [_element(domain, value) for value in values]
    if isinstance(domain, RNSRing):
        return MLE(ring=domain, variables=variables, evaluations=entries)
    return MLE(field=domain, variables=variables, evaluations=entries)


def _variables(count: int = NUM_VARS) -> list:
    return [MLE_Variable(f"x{i}") for i in range(count)]


def _random_values(seed: int, count: int = 1 << NUM_VARS) -> list[int]:
    """Return `count` integers below 2^20: a product of two is below the
    smallest modulus of the tests."""
    rng = random.Random(seed)
    return [rng.randrange(1 << 20) for _ in range(count)]


def _iop(domain: Any, run: str = "interactive", pad: Any = None) -> IOP:
    iop = IOP(
        domain=domain,
        fiat_shamir=run != "interactive",
        zero_knowledge=pad
        or (IdealPadCommitment() if run == "zero-knowledge" else None),
    )
    iop.register(Relation_Zero, Zerocheck())
    iop.register(Relation_LinearForm, LinearFormSum())
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def _holds(domain: Any, run: str, statement: Statement) -> bool:
    """Return the verdict of a run, proven and then verified on its own."""
    if run == "interactive":
        return _iop(domain, run).run(statement)
    pad = IdealPadCommitment() if run == "zero-knowledge" else None
    proof = _iop(domain, run, pad).prove(statement)
    return _iop(domain, run, pad).verify(statement, proof)


def _reduced(iop: IOP, protocol: Any, statement: Statement) -> Statement:
    """Return the one statement the verify half of `protocol` emits."""
    (out,) = iop.loop.run_until_complete(protocol.verify(iop.verifier, [statement]))
    return out


def _eq(point: list, bits: dict, variables: list) -> Any:
    """Return eq~(point, bits) from its definition."""
    value = 1
    for z, v in zip(point, variables, strict=True):
        value = (z if bits[v] else 1 - z) * value
    return value


# --- the zero test ----------------------------------------------------------


def _product_minus_table(domain: Any, x: list, shifted: int | None = None):
    """Return the virtual oracle `a b - c` over random tables with
    `c = a b` on the hypercube, and one is added to entry `shifted` of `c`."""
    a, b = _random_values(1), _random_values(2)
    c = [u * v for u, v in zip(a, b, strict=True)]
    if shifted is not None:
        c[shifted] += 1
    oracles = [TableOracle(_table(domain, x, values)) for values in (a, b, c)]
    return VirtualOracle(x, oracles, [(1, (0, 1)), (-1, (2,))])


@pytest.mark.parametrize("run", RUNS)
def test_a_virtual_oracle_that_is_zero_on_the_hypercube_is_accepted(domain, run):
    """`a b - c` with `c = a b` on the hypercube is in the relation and its
    zero test is accepted in every kind of run."""
    x = _variables()
    statement = Statement(Relation_Zero(), oracles=[_product_minus_table(domain, x)])
    assert statement.check()
    assert _holds(domain, run, statement)


@pytest.mark.parametrize("run", RUNS)
def test_a_zero_table_is_accepted(domain, run):
    """The zero test of a table oracle whose entries are all zero is
    accepted."""
    x = _variables()
    zero = TableOracle(_table(domain, x, [0] * 8))
    statement = Statement(Relation_Zero(), oracles=[zero])
    assert statement.check()
    assert _holds(domain, run, statement)


@pytest.mark.parametrize("shifted", [0, 5, 7])
@pytest.mark.parametrize("run", RUNS)
def test_an_oracle_that_is_not_zero_at_one_point_is_rejected(domain, run, shifted):
    """One entry off by one, at the first, an inner or the last point of
    the hypercube: the statement is not in the relation and the run is
    rejected."""
    x = _variables()
    f = _product_minus_table(domain, x, shifted=shifted)
    statement = Statement(Relation_Zero(), oracles=[f])
    assert not statement.check()
    assert not _holds(domain, run, statement)


def test_zerocheck_emits_the_sum_of_the_definition(domain):
    """The emitted sum claims zero, and its oracle at every hypercube point
    `b` is `eq~(r, b) f(b)` for the challenges `r` of the run, with eq~
    computed from its definition."""
    x = _variables()
    f = _product_minus_table(domain, x, shifted=3)
    iop = _iop(domain)
    out = _reduced(iop, Zerocheck(), Statement(Relation_Zero(), oracles=[f]))
    assert type(out.relation) is Relation_Sum
    assert out.value == _element(domain, 0)
    (summand,) = out.oracles
    point = [iop.transcript.entries[f"zerocheck/r{i}"].result() for i in range(len(x))]
    for bits in hypercube(x):
        assert summand.query(bits) == _eq(point, bits, x) * f.query(bits)


class _ChosenChallenges:
    """A domain of integers whose challenges are `values`, in order."""

    def __init__(self, values: list[int]):
        self._values = iter(values)

    def random_exceptional(self) -> int:
        return next(self._values)


@pytest.mark.parametrize(("point", "passes"), [((2, 3), True), ((3, 2), False)])
def test_a_false_zero_claim_passes_only_at_a_root_of_the_extension(point, passes):
    """The table `[2, 1, 0, 0]` is not zero, and its multilinear extension
    `(1 - x1)(2 - x0)` vanishes where `x0 = 2`: the sum emitted at the
    challenges `(2, 3)` is a true claim, the one at `(3, 2)` is false. This
    is the event `Zerocheck.soundness_error` bounds."""
    x = _variables(2)
    statement = Statement(
        Relation_Zero(),
        oracles=[TableOracle(MLE(variables=x, evaluations=[2, 1, 0, 0]))],
    )
    assert not statement.check()
    iop = IOP(domain=_ChosenChallenges(list(point)))
    out = _reduced(iop, Zerocheck(), statement)
    assert out.check() is passes


def test_zero_on_the_hypercube_does_not_need_the_zero_polynomial(domain):
    """`a a - a` over a table of bits is zero on the hypercube and not at
    the point `(2, 2, 2)`: the zero test accepts it."""
    x = _variables()
    a = TableOracle(_table(domain, x, [0, 1, 1, 0, 1, 0, 0, 1]))
    f = VirtualOracle(x, [a, a], [(1, (0, 1)), (-1, (0,))])
    two = _element(domain, 2)
    assert f.query(dict.fromkeys(x, two)) != _element(domain, 0)
    assert _holds(domain, "interactive", Statement(Relation_Zero(), oracles=[f]))


@pytest.mark.parametrize("name", ["prime", "extension", "pseudo-mersenne"])
def test_zerocheck_over_field_tables_builds_no_equality_table(name, monkeypatch):
    """Over field tables the prover and the verifier of a zero test read
    eq~ from its point: the run never asks an `EqOracle` for its table."""
    field = DOMAINS[name]()

    def refuse(_):
        raise AssertionError("the table of eq~ was built")

    monkeypatch.setattr(EqOracle, "polynomial", property(refuse))
    x = _variables()
    statement = Statement(Relation_Zero(), oracles=[_product_minus_table(field, x)])
    assert _holds(field, "fiat-shamir", statement)


def test_a_changed_round_message_of_a_zero_test_is_rejected(domain):
    """A Fiat-Shamir proof whose first round message is changed, with its
    sum kept, is rejected; so is one whose last message is changed."""
    x = _variables()
    statement = Statement(Relation_Zero(), oracles=[_product_minus_table(domain, x)])
    proof = _iop(domain, "fiat-shamir").prove(statement)
    assert _iop(domain, "fiat-shamir").verify(statement, proof)
    one = _element(domain, 1)
    (label, evals), rest = proof.messages[0], proof.messages[1:]
    moved = Proof([(label, (evals[0] + one, evals[1] - one, *evals[2:])), *rest])
    assert not _iop(domain, "fiat-shamir").verify(statement, moved)
    (label, values), others = proof.messages[-1], proof.messages[:-1]
    changed = Proof([*others, (label, (values[0] + one, *values[1:]))])
    assert not _iop(domain, "fiat-shamir").verify(statement, changed)


def test_zerocheck_sends_no_message(domain):
    """The proof of a zero test holds the messages of the sumcheck and of
    the evaluation of the virtual oracle, and none of the zero test's."""
    x = _variables()
    statement = Statement(Relation_Zero(), oracles=[_product_minus_table(domain, x)])
    proof = _iop(domain, "fiat-shamir").prove(statement)
    labels = [label for label, _ in proof.messages]
    assert labels == [*(f"sumcheck/0/g{i}" for i in range(3)), "virtual/0/0/vals"]


def test_zerocheck_soundness_error_is_the_variable_count_over_the_set(domain):
    """The reported error is `n / |A|` for the oracle's domain, and None
    for a domain whose exceptional set has no known size."""
    x = _variables()
    statement = Statement(Relation_Zero(), oracles=[_product_minus_table(domain, x)])
    error = Zerocheck().soundness_error(statement)
    assert error == len(x) / domain.exceptional_set_size
    assert Zerocheck().soundness_error(statement, domain) == error
    integers = Statement(
        Relation_Zero(), oracles=[TableOracle(MLE(variables=x, evaluations=[0] * 8))]
    )
    assert Zerocheck().soundness_error(integers) is None


# --- the product with a weight oracle ----------------------------------------


def test_weighted_distributes_the_weights_over_the_terms():
    """`weights * (a b - c)` is one products form with the weights as
    constituent 0 of every term; `weights * a` for a table `a` is the one
    product. Both agree with the product of the two values at a point."""
    x = _variables(2)
    a, b, c, w = (
        TableOracle(MLE(variables=x, evaluations=values))
        for values in ([1, 2, 3, 4], [5, 6, 7, 8], [2, 0, 1, 9], [3, 1, 4, 1])
    )
    f = VirtualOracle(x, [a, b, c], [(1, (0, 1)), (-1, (2,))])
    g = VirtualOracle.weighted(w, f)
    assert g.constituents == [w, a, b, c]
    assert g.terms == [(1, (0, 1, 2)), (-1, (0, 3))]
    assert g.variables == x
    point = {x[0]: 5, x[1]: 7}
    assert g.query(point) == w.query(point) * f.query(point)
    h = VirtualOracle.weighted(w, a)
    assert h.constituents == [w, a] and h.terms == [(1, (0, 1))]
    assert h.query(point) == w.query(point) * a.query(point)


def test_weighted_multiplies_two_virtual_oracles_term_by_term():
    """`(2 a + b) (a b - c)` has the constituents of both and the four
    products of their terms, and its value at a point is the product of the
    two values."""
    x = _variables(2)
    a, b, c = (
        TableOracle(MLE(variables=x, evaluations=values))
        for values in ([1, 2, 3, 4], [5, 6, 7, 8], [2, 0, 1, 9])
    )
    w = VirtualOracle(x, [a, b], [(2, (0,)), (1, (1,))])
    f = VirtualOracle(x, [a, b, c], [(1, (0, 1)), (-1, (2,))])
    g = VirtualOracle.weighted(w, f)
    assert g.constituents == [a, b, a, b, c]
    assert g.terms == [
        (2, (0, 2, 3)),
        (-2, (0, 4)),
        (1, (1, 2, 3)),
        (-1, (1, 4)),
    ]
    point = {x[0]: 5, x[1]: 7}
    assert g.query(point) == w.query(point) * f.query(point)


def test_weighted_refuses_weights_over_other_variables():
    """Weights with a variable the oracle does not have are refused."""
    x, y = _variables(2), [MLE_Variable("y")]
    a = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    w = TableOracle(MLE(variables=y, evaluations=[1, 2]))
    with pytest.raises(ValueError, match="map source"):
        VirtualOracle.weighted(w, a)


# --- the linear form ---------------------------------------------------------


def _alternating_signs(domain: Any, x: list) -> ClosedFormOracle:
    """Return the public oracle of the table `(-1)^(b0 + ... + b_(n-1))`,
    evaluated by the formula `prod_i (1 - 2 x_i)` of its multilinear
    extension."""

    def evaluate(coordinates: list) -> Any:
        value = _element(domain, 1)
        for coordinate in coordinates:
            value = value * (1 - coordinate * 2)
        return value

    def table() -> MLE:
        signs = [(-1) ** bin(i).count("1") for i in range(1 << len(x))]
        return _table(domain, x, signs)

    return ClosedFormOracle(x, evaluate, table, b"alternating-signs", domain)


def _coefficients(domain: Any, kind: str, x: list) -> tuple[Any, list]:
    """Return a public oracle of the kind and its table as elements."""
    if kind == "table":
        values = _random_values(3)
        oracle: Any = TableOracle(_table(domain, x, values), public=True)
        return oracle, [_element(domain, value) for value in values]
    if kind == "equality":
        point = [_element(domain, value) for value in _random_values(4, len(x))]
        table = [_eq(point, bits, x) for bits in hypercube(x)]
        return EqOracle(domain, point, x), table
    oracle = _alternating_signs(domain, x)
    return oracle, [oracle.query(bits) for bits in hypercube(x)]


COEFFICIENTS = ["table", "equality", "closed-form"]


def _linear_form(domain: Any, kind: str, shift: int = 0) -> Statement:
    """Return the claim that the linear form of a random table, with
    coefficients of the kind, has its value plus `shift`."""
    x = _variables()
    values = _random_values(5)
    t, coefficients = _coefficients(domain, kind, x)
    total = _element(domain, shift)
    for coefficient, value in zip(coefficients, values, strict=True):
        total = total + coefficient * _element(domain, value)
    return Statement(
        Relation_LinearForm(),
        oracles=[TableOracle(_table(domain, x, values))],
        coefficients=t,
        value=total,
    )


def test_the_linear_form_relation_follows_its_definition():
    """For the tables `[1, 2, 3, 4]` and `[1, 0, 0, 2]` the value is 9, and
    no other; coefficients that are not public are not in the relation."""
    x = _variables(2)
    f = TableOracle(MLE(variables=x, evaluations=[1, 2, 3, 4]))
    t = MLE(variables=x, evaluations=[1, 0, 0, 2])
    public = TableOracle(t, public=True)

    def holds(coefficients: Any, value: int) -> bool:
        return Statement(
            Relation_LinearForm(), oracles=[f], coefficients=coefficients, value=value
        ).check()

    assert holds(public, 9)
    assert not holds(public, 10)
    assert not holds(TableOracle(t), 9)


@pytest.mark.parametrize("kind", COEFFICIENTS)
@pytest.mark.parametrize("run", RUNS)
def test_a_linear_form_with_its_value_is_accepted(domain, run, kind):
    """The linear form of a random table, with a public table, an equality
    polynomial or a closed form as coefficients and the value computed from
    the definition, is in the relation and accepted in every kind of run."""
    statement = _linear_form(domain, kind)
    assert statement.check()
    assert _holds(domain, run, statement)


@pytest.mark.parametrize("kind", COEFFICIENTS)
@pytest.mark.parametrize("run", RUNS)
def test_a_linear_form_with_another_value_is_rejected(domain, run, kind):
    """The value off by one: not in the relation, and rejected."""
    statement = _linear_form(domain, kind, shift=1)
    assert not statement.check()
    assert not _holds(domain, run, statement)


def test_linear_form_emits_the_sum_of_the_product(domain):
    """The emitted sum has the statement's value, and its oracle at every
    hypercube point is the product of the coefficient and the entry."""
    statement = _linear_form(domain, "table")
    (f,), t = statement.oracles, statement.coefficients
    out = _reduced(_iop(domain), LinearFormSum(), statement)
    assert type(out.relation) is Relation_Sum
    assert out.value == statement.value
    (summand,) = out.oracles
    for bits in hypercube(f.variables):
        assert summand.query(bits) == t.query(bits) * f.query(bits)


@pytest.mark.parametrize("kind", COEFFICIENTS)
def test_no_value_of_the_coefficients_is_sent(domain, kind):
    """The proof holds the sumcheck's round messages and one value, that of
    the table at the sumcheck's point: none of the coefficients."""
    statement = _linear_form(domain, kind)
    proof = _iop(domain, "fiat-shamir").prove(statement)
    labels = [label for label, _ in proof.messages]
    assert labels == [*(f"sumcheck/0/g{i}" for i in range(3)), "virtual/0/0/vals"]
    assert len(proof.messages[-1][1]) == 1


def test_a_linear_form_of_a_virtual_oracle_is_accepted(domain):
    """The linear form of `a b`, a virtual oracle, reduces to a sum over
    one products form and is accepted; a wrong value is rejected."""
    x = _variables()
    a, b, weights = _random_values(6), _random_values(7), _random_values(8)
    product = VirtualOracle.product(
        [TableOracle(_table(domain, x, values)) for values in (a, b)]
    )
    t = TableOracle(_table(domain, x, weights), public=True)
    total = _element(domain, 0)
    for w, u, v in zip(weights, a, b, strict=True):
        total = total + _element(domain, w) * _element(domain, u * v)

    def statement(shift: int) -> Statement:
        value = total + _element(domain, shift)
        return Statement(
            Relation_LinearForm(), oracles=[product], coefficients=t, value=value
        )

    assert statement(0).check()
    assert _holds(domain, "fiat-shamir", statement(0))
    assert not _holds(domain, "fiat-shamir", statement(1))


def test_a_linear_form_with_virtual_public_coefficients_is_accepted(domain):
    """Coefficients that are a product of two public tables, a public
    virtual oracle, are evaluated by the verifier like any other: the proof
    holds one value, and a wrong value of the form is rejected."""
    x = _variables()
    w, s, t = _random_values(9), [1, 2, 3, 4, 5, 6, 7, 8], [1, 0, 2, 0, 3, 0, 4, 0]
    coefficients = VirtualOracle.product(
        [TableOracle(_table(domain, x, values), public=True) for values in (s, t)]
    )
    assert coefficients.public
    total = sum(a * b * c for a, b, c in zip(s, t, w, strict=True))

    def statement(shift: int) -> Statement:
        return Statement(
            Relation_LinearForm(),
            oracles=[TableOracle(_table(domain, x, w))],
            coefficients=coefficients,
            value=_element(domain, total + shift),
        )

    assert statement(0).check()
    proof = _iop(domain, "fiat-shamir").prove(statement(0))
    assert _iop(domain, "fiat-shamir").verify(statement(0), proof)
    assert len(proof.messages[-1][1]) == 1
    assert not _holds(domain, "fiat-shamir", statement(1))


def test_a_changed_message_of_a_linear_form_is_rejected(domain):
    """A Fiat-Shamir proof whose first round message is changed, with its
    sum kept, is rejected; so is one whose value of the table is changed."""
    statement = _linear_form(domain, "table")
    proof = _iop(domain, "fiat-shamir").prove(statement)
    assert _iop(domain, "fiat-shamir").verify(statement, proof)
    one = _element(domain, 1)
    (label, evals), rest = proof.messages[0], proof.messages[1:]
    moved = Proof([(label, (evals[0] + one, evals[1] - one, *evals[2:])), *rest])
    assert not _iop(domain, "fiat-shamir").verify(statement, moved)
    (label, values), others = proof.messages[-1], proof.messages[:-1]
    changed = Proof([*others, (label, (values[0] + one,))])
    assert not _iop(domain, "fiat-shamir").verify(statement, changed)


def test_linear_form_refuses_coefficients_that_are_not_public(domain):
    """Both parties refuse coefficients the verifier does not hold."""
    statement = _linear_form(domain, "table")
    hidden = TableOracle(statement.coefficients.polynomial)
    refused = Statement(
        Relation_LinearForm(),
        oracles=statement.oracles,
        coefficients=hidden,
        value=statement.value,
    )
    assert not refused.check()
    with pytest.raises(ValueError, match="public"):
        _iop(domain).run(refused)


def test_linear_form_refuses_coefficients_over_other_variables(domain):
    """Coefficients over fewer variables than the oracle are not in the
    relation, and both parties refuse them."""
    statement = _linear_form(domain, "table")
    (f,) = statement.oracles
    short = TableOracle(_table(domain, f.variables[:2], [1, 2, 3, 4]), public=True)
    refused = Statement(
        Relation_LinearForm(),
        oracles=[f],
        coefficients=short,
        value=statement.value,
    )
    assert not refused.check()
    with pytest.raises(ValueError, match="variables"):
        _iop(domain).run(refused)


def test_linear_form_soundness_error_is_zero(domain):
    """The step draws no challenge and reports the error 0."""
    assert LinearFormSum().soundness_error(_linear_form(domain, "table")) == 0
