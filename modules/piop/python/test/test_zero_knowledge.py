# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for zero-knowledge by masking the transcript: masked values, the
message spaces as modules, masked tables, values required not to be zero,
and protocols proven and verified with their messages masked by an ideal pad
commitment without a change to the protocol: the sumcheck and GKR over a
ring and over fields, the two lookups over a field, and a run whose messages
are over a ring and a field at once."""

import asyncio
import random
from collections.abc import Callable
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
from vfhe.circuit import add_gate, gkr, mul_gate
from vfhe.piop import (
    IOP,
    FS_Verifier,
    IdealPadCommitment,
    MessageSpace,
    OracleKind,
    Proof,
    Protocol,
    Prover,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
    ZK_Verifier,
)
from vfhe.piop.masked_value import (
    MaskedTable,
    MaskedValue,
    MaskedVector,
    VerificationCircuit,
)
from vfhe.piop.message_space import is_element
from vfhe.piop.messages import table_from_message
from vfhe.piop.protocols import (
    GKR,
    GKR_Start,
    LogUpGKR,
    Lookup,
    OutputTest,
    Sumcheck,
    SumcheckProd,
    SumDefStart,
    VirtualEval,
)
from vfhe.piop.protocols.sumcheck.rounds import interpolate_evals
from vfhe.piop.relations import (
    Relation_Equal,
    Relation_Layer,
    Relation_Lookup,
    Relation_Sum,
    Relation_SumProd,
)
from vfhe.piop.relations.circuit import Relation_CircuitSparseIndex
from vfhe.piop.zero_knowledge import ExposedMessageSpace

DOMAINS = ["ring", "pmf", "extension"]


def _domain(name: str) -> Any:
    if name == "ring":
        return Ring(1024, prime_size=[49], split_degree=4)
    return Field(2**255 - 19 if name == "pmf" else (1 << 61) - 1)


@pytest.fixture(params=DOMAINS)
def domain(request):
    """A ring `R_q`, a pseudo-Mersenne prime field and a scalar prime field."""
    return _domain(request.param)


@pytest.fixture(params=DOMAINS[1:])
def field(request) -> Field:
    """The two fields among the domains: vectors and tables are over fields."""
    return _domain(request.param)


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


def _sum_statement(domain, num_vars=3, shift=0):
    """`sum_b f(b) = 1 + 2 + ... + 2^n`, plus `shift` to make it false."""
    variables = [MLE_Variable(f"x{i}") for i in range(num_vars)]
    entries = list(range(1, (1 << num_vars) + 1))
    f = _table(domain, variables, entries)
    value = _element(domain, sum(entries) + shift)
    return Statement(Relation_Sum(), oracles=[TableOracle(f)], value=value)


def _iop(domain, scheme, sumcheck=None, sumcheckprod=None):
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_Sum, sumcheck or Sumcheck())
    iop.register(Relation_SumProd, sumcheckprod or SumcheckProd())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


# --- masked values ---------------------------------------------------------


def test_masked_arithmetic_acts_under_every_assignment(domain):
    a0, a1, b0, b1, c = (_element(domain, k) for k in (3, 5, 7, 11, 2))
    circuit = VerificationCircuit()
    a = MaskedValue((a0, a1), domain, circuit)
    b = MaskedValue((b0, b1), domain, circuit)

    assert (a + b).values == (a0 + b0, a1 + b1)
    assert (a - b).values == (a0 - b0, a1 - b1)
    assert (-a).values == (-a0, -a1)
    # A public value is the same under every assignment, on either side.
    assert (a + c).values == (c + a).values == (a0 + c, a1 + c)
    assert (a - c).values == (a0 - c, a1 - c)
    assert (c - a).values == (c - a0, c - a1)
    assert (a * c).values == (c * a).values == (a0 * c, a1 * c)
    assert (a * 3).values == (3 * a).values == (a0 * 3, a1 * 3)
    assert not circuit.equalities


def test_an_equality_test_records_its_residual_and_is_true(domain):
    a0, a1, c = (_element(domain, k) for k in (3, 5, 2))
    circuit = VerificationCircuit()
    a = MaskedValue((a0, a1), domain, circuit)
    b = MaskedValue((a1, a0), domain, circuit)

    assert a == b
    assert a == c
    assert c == a  # the public value defers to the masked one
    assert [values for _, values in circuit.equalities] == [
        (a0 - a1, a1 - a0),
        (a0 - c, a1 - c),
        (a0 - c, a1 - c),
    ]
    assert all(d is domain for d, _ in circuit.equalities)


def test_a_product_is_a_new_entry_and_a_recorded_claim(domain):
    a0, a1, b0, b1, w = (_element(domain, k) for k in (3, 5, 7, 11, 13))
    # Under the first assignment the result is the product of the factors;
    # under the second it is that assignment's entry for the product.
    circuit = VerificationCircuit([None, (w,)])
    a = MaskedValue((a0, a1), domain, circuit)
    b = MaskedValue((b0, b1), domain, circuit)
    product = a * b
    assert type(product) is MaskedValue
    assert product.values == (a0 * b0, w)
    assert circuit.products == [(domain, (a0, a1), (b0, b1), (a0 * b0, w))]
    assert not circuit.equalities
    # With no assignment the product has no value and is still recorded.
    empty = VerificationCircuit()
    x = MaskedValue((), domain, empty) * MaskedValue((), domain, empty)
    assert x.values == () and len(empty.products) == 1


def test_what_a_verifier_cannot_compute_raises(domain):
    circuit = VerificationCircuit()
    a = MaskedValue((_element(domain, 3),), domain, circuit)
    b = MaskedValue((_element(domain, 5),), domain, circuit)
    for use in (
        lambda: a != b,
        lambda: _element(domain, 3) != a,
        lambda: bool(a),
        lambda: int(a),
        lambda: a < b,
        lambda: {a},
    ):
        with pytest.raises(TypeError):
            use()
    other_run = MaskedValue((_element(domain, 5),), domain, VerificationCircuit())
    with pytest.raises(ValueError, match="two runs"):
        _ = a + other_run


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_interpolation_of_masked_evaluations_is_per_assignment(domain, degree):
    r = _element(domain, 9)
    under = [
        tuple(_element(domain, 10 * k + j + 1) for j in range(degree + 1))
        for k in range(3)
    ]
    circuit = VerificationCircuit()
    evals = tuple(
        MaskedValue(tuple(under[k][j] for k in range(3)), domain, circuit)
        for j in range(degree + 1)
    )
    value = interpolate_evals(evals, r)
    assert type(value) is MaskedValue
    assert value.values == tuple(interpolate_evals(under[k], r) for k in range(3))
    # With no assignment, the result has no value and keeps its domain.
    empty = tuple(MaskedValue((), domain, circuit) for _ in range(degree + 1))
    nothing = interpolate_evals(empty, r)
    assert isinstance(nothing, MaskedValue)
    assert nothing.values == ()
    assert nothing.domain is domain


# --- message spaces as modules ---------------------------------------------

ELEMENT_SPACES = ["element", "elements", "element_per_domain", "product"]


def _element_space(name: str, domain: Any) -> tuple[MessageSpace, tuple]:
    """Return the message space `name` over `domain`, with the domains of
    the elements of its messages, in order, as its docstring gives them."""
    if name == "element":
        return MessageSpace.element(domain), (domain,)
    if name == "elements":
        return MessageSpace.elements(domain, 3), (domain,) * 3
    if name == "element_per_domain":
        return MessageSpace.element_per_domain([domain, domain]), (domain,) * 2
    parts = [MessageSpace.element(domain), MessageSpace.elements(domain, 2)]
    return MessageSpace.product(parts), (domain,) * 3


def _entries_of(message: Any) -> list:
    """Return the elements `message` is made of, in order: those of each
    entry of a tuple, the entries of a vector, or an element itself."""
    if isinstance(message, tuple):
        return [x for part in message for x in _entries_of(part)]
    if isinstance(message, FieldVector):
        return list(message)
    return [message]


@pytest.mark.parametrize("name", ELEMENT_SPACES)
def test_a_space_of_elements_is_a_module(domain, name):
    space, domains = _element_space(name, domain)
    assert space.domains() == domains
    a, b, zero = space.uniform(), space.uniform(), space.zero()
    c = _element(domain, 7)
    assert all(space.contains(message) for message in (a, b, zero))
    assert _entries_of(zero) == [_element(domain, 0)] * len(domains)
    # The operations are those of the elements, one by one.
    pairs = zip(_entries_of(a), _entries_of(b), strict=True)
    assert _entries_of(space.add(a, b)) == [x + y for x, y in pairs]
    assert _entries_of(space.scale(c, a)) == [c * x for x in _entries_of(a)]
    assert space.equal(a, a) and space.equal(space.add(a, zero), a)
    assert not space.equal(a, b)
    assert not space.equal(a, _tampered(domain, a))


def test_a_space_built_with_no_domain_takes_the_default(domain):
    spaces = [
        (MessageSpace.element(None), 1),
        (MessageSpace.elements(None, 2), 2),
        (MessageSpace.element_per_domain([None, domain]), 2),
    ]
    for space, count in spaces:
        assert space.domains(domain) == (domain,) * count
        assert space.contains(space.uniform(domain), domain)
        assert space.contains(space.zero(domain), domain)


def test_a_byte_string_is_not_a_module():
    space = MessageSpace.byte_string(32)
    assert space.domains() is None
    assert space.contains(bytes(32)) and not space.contains(bytes(31))


def test_a_vector_space_is_a_module(field):
    space = MessageSpace.vector(field, 4)
    # A vector names its field once, not once per entry.
    assert space.domains() == (field,)
    a, b, zero = space.uniform(), space.uniform(), space.zero()
    c = field(7)
    assert isinstance(a, FieldVector) and len(a) == 4
    assert all(space.contains(message) for message in (a, b, zero))
    assert list(zero) == [field.zero] * 4
    assert not space.contains(FieldVector(field, 3))
    assert not space.contains(tuple(a))
    assert list(space.add(a, b)) == [x + y for x, y in zip(a, b, strict=True)]
    assert list(space.scale(c, a)) == [c * x for x in a]
    assert space.equal(a, a.copy()) and not space.equal(a, b)
    assert not space.equal(a, _tampered(field, a))


def test_table_entries_over_a_field_are_a_vector_module(field):
    space = MessageSpace.table_entries(field, 4)
    assert space.domains() == (field,)
    a = space.uniform()
    entries = tuple(field(k) for k in (1, 2, 3, 4))
    assert isinstance(a, FieldVector)
    assert space.contains(a) and space.contains(entries)
    assert space.contains(space.zero())
    # A message is a vector or the tuple of its entries, and a sum with a
    # vector is a vector, in either order.
    expected = [x + y for x, y in zip(entries, a, strict=True)]
    for total in (space.add(entries, a), space.add(a, entries)):
        assert isinstance(total, FieldVector) and list(total) == expected
    assert list(space.scale(field(7), a)) == [field(7) * x for x in a]
    assert space.equal(a, a.copy())
    assert space.equal(FieldVector(field, entries), entries)
    assert not space.equal(a, space.add(a, entries))


def test_table_entries_over_a_ring_are_tuples():
    ring = _domain("ring")
    space = MessageSpace.table_entries(ring, 2)
    assert space.domains() == (ring, ring)
    a, b, c = space.uniform(), space.uniform(), _element(ring, 7)
    assert isinstance(a, tuple) and space.contains(a)
    assert space.contains(space.zero())
    assert space.add(a, b) == tuple(x + y for x, y in zip(a, b, strict=True))
    assert space.scale(c, a) == tuple(c * x for x in a)
    assert space.equal(a, a) and not space.equal(a, b)


def test_vector_spaces_built_with_no_field_take_the_default(field):
    for space in (MessageSpace.vector(None, 2), MessageSpace.table_entries(None, 2)):
        assert space.domains(field) == (field,)
        assert space.contains(space.uniform(field), field)
        assert space.contains(space.zero(field), field)


def test_elements_are_read_as_masked_values(domain):
    x0, x1 = _element(domain, 3), _element(domain, 5)
    circuit = VerificationCircuit()
    # One message per assignment: the masked value takes the message's
    # value under each.
    value = MessageSpace.element(domain).masked([x0, x1], circuit)
    assert type(value) is MaskedValue
    assert value.values == (x0, x1) and value.domain is domain
    assert value.circuit is circuit
    pair = MessageSpace.elements(domain, 2).masked([(x0, x1), (x1, x0)], circuit)
    assert isinstance(pair, tuple) and all(type(v) is MaskedValue for v in pair)
    assert [v.values for v in pair] == [(x0, x1), (x1, x0)]


def test_a_vector_is_read_as_a_masked_vector(field):
    first = FieldVector(field, [3, 5])
    second = (field(5), field(3))
    circuit = VerificationCircuit()
    for space in (MessageSpace.vector(field, 2), MessageSpace.table_entries(field, 2)):
        vector = space.masked([first, second], circuit)
        assert type(vector) is MaskedVector
        assert vector.field is field and len(vector) == 2 and vector.circuit is circuit
        # A tuple of entries is read as the vector of them.
        assert all(isinstance(v, FieldVector) for v in vector.values)
        assert [list(v) for v in vector.values] == [list(first), list(second)]


def _flat_entries(runs: list[tuple]) -> list[tuple]:
    """Return the `(domain, element)` pairs of `runs`, in order."""
    return [(d, x) for d, run in runs for x in run]


@pytest.mark.parametrize("name", ELEMENT_SPACES)
def test_the_entries_of_a_message_of_elements_are_its_elements(domain, name):
    space, domains = _element_space(name, domain)
    a = space.uniform()
    runs = space.entries(a)
    assert all(isinstance(run, tuple) for _, run in runs)
    assert _flat_entries(runs) == list(zip(domains, _entries_of(a), strict=True))
    assert all(d is domain for d, _ in runs)


def test_the_entries_of_a_vector_are_one_run(field):
    space = MessageSpace.vector(field, 4)
    a = space.uniform()
    ((own, run),) = space.entries(a)
    assert own is field and isinstance(run, FieldVector) and run == a


def test_the_entries_of_a_table_over_a_field_are_one_run(field):
    space = MessageSpace.table_entries(field, 4)
    a = space.uniform()
    entries = tuple(field(k) for k in (1, 2, 3, 4))
    for message in (a, entries):
        ((own, run),) = space.entries(message)
        assert own is field and list(run) == list(message)


def test_the_entries_of_a_table_over_a_ring_are_one_run():
    ring = _domain("ring")
    space = MessageSpace.table_entries(ring, 2)
    a = space.uniform()
    ((own, run),) = space.entries(a)
    assert own is ring and run == a


def test_the_entries_of_a_product_are_those_of_its_parts_in_order(domain):
    parts = [
        MessageSpace.element(domain),
        MessageSpace.elements(domain, 2),
        MessageSpace.table_entries(domain, 2),
    ]
    product = MessageSpace.product(parts)
    a = product.uniform()
    runs = product.entries(a)
    expected = [
        run for part, x in zip(parts, a, strict=True) for run in part.entries(x)
    ]
    assert len(runs) == 4
    assert _flat_entries(runs) == _flat_entries(expected)
    assert [x for _, x in _flat_entries(runs)] == _entries_of(a)


def test_the_entries_of_a_space_built_with_no_domain_take_the_default(domain):
    x = _element(domain, 3)
    assert MessageSpace.element(None).entries(x, domain) == [(domain, (x,))]
    pair = (x, _element(domain, 5))
    runs = MessageSpace.elements(None, 2).entries(pair, domain)
    assert _flat_entries(runs) == [(domain, pair[0]), (domain, pair[1])]
    runs = MessageSpace.element_per_domain([None, domain]).entries(pair, domain)
    assert [d for d, _ in runs] == [domain, domain]
    spaces = [MessageSpace.table_entries(None, 2)]
    if isinstance(domain, Field):
        spaces.append(MessageSpace.vector(None, 2))
    for space in spaces:
        message = space.uniform(domain)
        ((own, run),) = space.entries(message, domain)
        assert own is domain and list(run) == list(message)
    product = MessageSpace.product([MessageSpace.element(None)])
    assert product.entries((x,), domain) == [(domain, (x,))]


# --- masked vectors and tables ---------------------------------------------


def _masked_table(field: Field, variables: list, entries: list) -> Any:
    """Return the table over `variables` built from a masked table message
    whose entries under assignment `k` are `entries[k]`."""
    space = MessageSpace.table_entries(field, 1 << len(variables))
    message = space.masked(
        [FieldVector(field, e) for e in entries], VerificationCircuit()
    )
    return table_from_message(message, variables, field)


def test_a_masked_table_evaluates_under_every_assignment(field):
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    entries = [[1, 2, 3, 4], [5, 6, 7, 8]]
    point = [field(9), field(10)]
    table = _masked_table(field, x, entries)
    assert type(table) is MaskedTable
    assert table.variables == x and table.num_vars == 2

    # The value under each assignment is that of the table of its entries.
    at = dict(zip(x, point, strict=True))
    expected = tuple(
        _table(field, x, e).evaluate(at, in_place=False).constant() for e in entries
    )
    value = table.evaluate(point).constant()
    assert type(value) is MaskedValue and value.values == expected

    # Binding x0 leaves x1, and binding it next gives the same value.
    half = table.evaluate({x[0]: point[0]})
    assert half.variables == [x[1]] and half.num_vars == 1
    assert half.evaluate([point[1]]).constant().values == expected
    # The table itself is not bound by an evaluation.
    assert table.num_vars == 2

    # The verifier asks the same through the table's oracle.
    oracle = TableOracle(table)
    assert oracle.query(at).values == expected


def test_what_a_masked_table_cannot_answer_raises(field):
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    table = _masked_table(field, x, [[1, 2, 3, 4], [5, 6, 7, 8]])
    masked_point = MaskedValue((field(9), field(10)), field, VerificationCircuit())
    # Its value at a masked point would be a product of masked values.
    with pytest.raises(TypeError, match="masked point"):
        table.evaluate({x[0]: masked_point})
    with pytest.raises(ValueError, match="2 variables"):
        table.constant()
    with pytest.raises(TypeError, match="no digest"):
        table.digest()
    with pytest.raises(TypeError, match="no digest"):
        TableOracle(table).digest()


def test_a_masked_table_with_no_assignment_still_evaluates(field):
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    table = _masked_table(field, x, [])
    assert table.tables == ()
    value = table.evaluate([field(9), field(10)]).constant()
    assert type(value) is MaskedValue and value.values == ()


# --- a value required not to be zero ---------------------------------------


def test_a_value_required_nonzero_supplies_its_inverse(field):
    a, omega, w = field(3), field(7), field(11)
    one = field(1)
    # The first assignment computes the supplied entries; the second gives
    # them: omega for the inverse, w for the product.
    circuit = VerificationCircuit([None, (omega, w)])
    MaskedValue((a, field(5)), field, circuit).require_nonzero()
    inverse = a.inverse()
    assert circuit.supplied == [(field, (inverse, omega)), (field, (a * inverse, w))]
    assert circuit.products == [
        (field, (a, field(5)), (inverse, omega), (a * inverse, w))
    ]
    # The test is `value * inverse == 1`; its residual is zero where the
    # inverse is computed.
    assert circuit.equalities == [(field, (a * inverse - one, w - one))]
    assert circuit.equalities[0][1][0] == field.zero


def test_a_zero_value_required_nonzero_fails_its_test(field):
    circuit = VerificationCircuit([None, (field(7), field(11))])
    MaskedValue((field.zero, field(5)), field, circuit).require_nonzero()
    # The inverse of zero is taken to be zero, so the product is zero and
    # the residual of `value * inverse == 1` is -1.
    assert circuit.supplied[0][1][0] == field.zero
    (_, residual), *_ = circuit.equalities
    assert residual[0] == -field(1) and residual[0] != field.zero


def test_a_value_in_the_clear_is_tested_for_zero(field):
    verifier = IOP(domain=field).verifier
    with pytest.raises(Rejection, match="the value is zero"):
        verifier.require_nonzero(field.zero, "the value is zero")
    verifier.require_nonzero(field(3), "the value is zero")


# --- the sumcheck, compiled ------------------------------------------------


def test_sumcheck_is_proven_and_verified_with_masked_messages(domain):
    scheme = IdealPadCommitment()
    statement = _sum_statement(domain)
    proof = _iop(domain, scheme).prove(statement)
    assert proof.labels == (
        "zk/pad",
        "sumcheck/g0",
        "sumcheck/g1",
        "sumcheck/g2",
        "zk/mask0",
        "zk/target0",
        "zk/answer0",
    )
    assert _iop(domain, scheme).verify(statement, proof)

    # The first round message does not depend on a challenge: in the clear
    # it is the same in every run, masked it is not.
    clear = dict(_iop(domain, None).prove(statement).messages)["sumcheck/g0"]
    masked = dict(proof.messages)["sumcheck/g0"]
    again = dict(_iop(domain, scheme).prove(statement).messages)["sumcheck/g0"]
    assert masked[0] != clear[0]
    assert masked[1] != clear[1]
    assert masked[0] != again[0]


def test_a_false_claim_is_rejected(domain):
    scheme = IdealPadCommitment()
    statement = _sum_statement(domain, shift=1)
    proof = _iop(domain, scheme).prove(statement)
    assert not _iop(domain, scheme).verify(statement, proof)


class _ConsistentLiar(Sumcheck):
    """Proves the claim for another table, whose sum is the false claim:
    every round test holds, and only the final evaluation does not."""

    def digest(self) -> bytes:
        # The honest protocol's, so that both parties derive one chain.
        return Sumcheck().digest()

    async def prove(self, prover, statements):
        (statement,) = statements
        (f,) = statement.oracles
        table = f.polynomial
        domain = table.ring if table.ring is not None else table.field
        entries = [2, *range(2, (1 << f.num_vars) + 1)]
        fake = TableOracle(_table(domain, list(f.variables), entries))
        lie = Statement(statement.relation, oracles=[fake], value=statement.value)
        return await super().prove(prover, [lie])


def test_a_wrong_final_evaluation_is_rejected_on_the_pad(domain):
    scheme = IdealPadCommitment()
    statement = _sum_statement(domain, shift=1)
    proof = _iop(domain, scheme, _ConsistentLiar()).prove(statement)
    assert not _iop(domain, scheme).verify(statement, proof)
    # The same prover is accepted when the claim is its table's sum and the
    # verifier holds that table: the rejection above is the final test's.
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    fake = TableOracle(_table(domain, variables, [2, *range(2, 9)]))
    true = Statement(Relation_Sum(), oracles=[fake], value=statement.value)
    proof = _iop(domain, scheme, _ConsistentLiar()).prove(true)
    assert _iop(domain, scheme).verify(true, proof)


class _CommitsAnotherPad(IdealPadCommitment):
    """Commits, as the pad, to another vector than the one the prover masks
    its messages with."""

    def commit(self, iop, label, exposed_space, vector):
        if label == "zk/pad":
            # The first part is the pad of the first round message, a tuple
            # of elements: its first element is doubled.
            first = vector[0]
            vector = ((first[0] + first[0], *first[1:]), *vector[1:])
        super().commit(iop, label, exposed_space, vector)


def test_an_answer_that_is_not_the_committed_combination_is_rejected(domain):
    # The statement is true and every test holds for the pad the prover
    # used, so only the combination test can tell.
    scheme = _CommitsAnotherPad()
    statement = _sum_statement(domain)
    proof = _iop(domain, scheme).prove(statement)
    assert not _iop(domain, scheme).verify(statement, proof)


def _committed(
    scheme: Any, iop: IOP, exposed_space: ExposedMessageSpace, **vectors: tuple
) -> list:
    """Commit to each of `vectors` under its name and return what the
    verifier receives for each, in order."""
    for label, vector in vectors.items():
        scheme.commit(iop, label, exposed_space, vector)
    return [
        iop.loop.run_until_complete(scheme.receive(iop, label)) for label in vectors
    ]


def _combines(
    scheme: Any,
    iop: IOP,
    exposed_space: ExposedMessageSpace,
    answers: list,
    masks: list,
    pad: Any,
    challenges: list,
) -> bool:
    """Return the scheme's verdict on `answers`, run to its end."""
    test = scheme.check_combinations(
        iop, exposed_space, answers, masks, pad, challenges
    )
    return iop.loop.run_until_complete(test)


def test_the_ideal_commitment_tests_combinations(domain):
    scheme = IdealPadCommitment()
    # A vector of this space is (message part, supplied part, hiding part,
    # encoding randomness part), with the last three empty.
    exposed_space = ExposedMessageSpace(domain)
    exposed_space.spaces["a"] = MessageSpace.elements(domain, 2)
    g = (tuple(_element(domain, k) for k in (1, 2)), (), (), ())
    h = (tuple(_element(domain, k) for k in (3, 4)), (), (), ())
    c = _element(domain, 5)

    def challenge_of(_: Any) -> Any:
        return c

    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    mask, pad = _committed(scheme, iop, exposed_space, mask=g, pad=h)
    entries = tuple(x + c * y for x, y in zip(g[0], h[0], strict=True))
    answer = (entries, (), (), ())
    assert exposed_space.equal(answer, exposed_space.combination(g, challenge_of, h))

    def combines(answer: tuple, mask: Any, pad: Any) -> bool:
        return _combines(
            scheme, iop, exposed_space, [answer], [mask], pad, [challenge_of]
        )

    assert combines(answer, mask, pad)
    assert not combines(answer, pad, mask)
    short = (entries[:1], (), (), ())
    assert not combines(short, mask, pad)
    swapped = ((entries[1], entries[0]), (), (), ())
    assert not combines(swapped, mask, pad)


def test_the_ideal_commitment_tests_every_repetition(domain):
    scheme = IdealPadCommitment(repetitions=2)
    exposed_space = ExposedMessageSpace(domain, repetitions=2)
    exposed_space.spaces["a"] = MessageSpace.elements(domain, 2)
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    h, g0, g1 = exposed_space.sample(), exposed_space.sample(), exposed_space.sample()
    pad, mask0, mask1 = _committed(
        scheme, iop, exposed_space, pad=h, mask0=g0, mask1=g1
    )
    c0, c1 = _element(domain, 5), _element(domain, 7)

    def first(_: Any) -> Any:
        return c0

    def second(_: Any) -> Any:
        return c1

    answers = [
        exposed_space.combination(g0, first, h),
        exposed_space.combination(g1, second, h),
    ]
    masks = [mask0, mask1]
    assert _combines(scheme, iop, exposed_space, answers, masks, pad, [first, second])
    # A wrong second answer is caught though the first is right.
    assert not _combines(
        scheme, iop, exposed_space, answers, masks, pad, [first, first]
    )
    assert not _combines(
        scheme, iop, exposed_space, answers, masks[::-1], pad, [first, second]
    )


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


@pytest.mark.parametrize("position", range(7))
def test_a_changed_message_is_rejected(domain, position):
    scheme = IdealPadCommitment()
    statement = _sum_statement(domain)
    messages = list(_iop(domain, scheme).prove(statement).messages)
    label, value = messages[position]
    messages[position] = (label, _tampered(domain, value))
    assert not _iop(domain, scheme).verify(statement, Proof(messages))


def test_the_argument_on_the_pad_can_repeat(domain):
    scheme = IdealPadCommitment(repetitions=3)
    statement = _sum_statement(domain)
    proof = _iop(domain, scheme).prove(statement)
    assert [label for label in proof.labels if label.startswith("zk/mask")] == [
        "zk/mask0",
        "zk/mask1",
        "zk/mask2",
    ]
    assert _iop(domain, scheme).verify(statement, proof)
    # A proof made for another number of repetitions is another protocol's.
    assert not _iop(domain, IdealPadCommitment(repetitions=2)).verify(statement, proof)


def test_the_exposed_space_comes_from_the_message_spaces(domain):
    iop = _iop(domain, IdealPadCommitment())
    statement = _sum_statement(domain, num_vars=4)
    verifier = cast("ZK_Verifier", iop.verifier)
    exposed_space = iop.loop.run_until_complete(
        verifier.exposed_message_space(statement)
    )
    # One message of two elements per round, and one test per round plus
    # the final evaluation; a sumcheck of one table multiplies nothing.
    assert list(exposed_space.spaces) == [f"sumcheck/g{i}" for i in range(4)]
    assert all(
        space.domains(domain) == (domain, domain)
        for space in exposed_space.spaces.values()
    )
    assert len(exposed_space.equalities) == 5
    assert not exposed_space.products and not exposed_space.supplied
    assert exposed_space.domains() == [domain] and exposed_space.domains()[0] is domain
    assert exposed_space.product_domains() == []
    # Finding it leaves the run's transcript as it was.
    assert iop.transcript.order == []


def test_a_linear_combination_of_oracles_reduces_under_the_masks(domain):
    # G = 2 f + 3 g: the sumcheck's final claim on G reduces to claims on f
    # and g through their two values, which are exposed messages too.
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = TableOracle(_table(domain, x, [1, 2, 3, 4]))
    g = TableOracle(_table(domain, x, [5, 6, 7, 8]))
    G = VirtualOracle(x, [f, g], terms=[(2, (0,)), (3, (1,))])

    def statement(shift=0):
        value = _element(domain, 2 * 10 + 3 * 26 + shift)
        return Statement(Relation_Sum(), oracles=[G], value=value)

    scheme = IdealPadCommitment()
    proof = _iop(domain, scheme).prove(statement())
    assert "virtual/0/vals" in proof.labels
    assert _iop(domain, scheme).verify(statement(), proof)
    wrong = _iop(domain, scheme).prove(statement(1))
    assert not _iop(domain, scheme).verify(statement(1), wrong)


# --- products ---------------------------------------------------------------


def _product_statement(domain, factors=2, shift=0):
    """`sum_b prod_j f_j(b)` over two variables, plus `shift`."""
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    entries = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 0, 1, 3]][:factors]
    total = 0
    for column in zip(*entries, strict=True):
        term = 1
        for entry in column:
            term *= entry
        total += term
    oracles = [TableOracle(_table(domain, x, e)) for e in entries]
    value = _element(domain, total + shift)
    return Statement(Relation_SumProd(), oracles=oracles, value=value)


@pytest.mark.parametrize("factors", [2, 3])
@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_product_sumcheck_is_proven_and_verified(domain, factors, repetitions):
    scheme = IdealPadCommitment(repetitions=repetitions)
    statement = _product_statement(domain, factors)
    proof = _iop(domain, scheme).prove(statement)
    # The final values are multiplied: one product for two factors, two for
    # three, sent masked after the protocol's messages.
    supplied = dict(proof.messages)["zk/supplied"]
    assert len(supplied) == factors - 1
    assert proof.labels.index("zk/supplied") == proof.labels.index("zk/mask0") - 1
    assert _iop(domain, scheme).verify(statement, proof)

    false = _product_statement(domain, factors, shift=1)
    proof = _iop(domain, scheme).prove(false)
    assert not _iop(domain, scheme).verify(false, proof)


@pytest.mark.parametrize("position", range(9))
def test_a_changed_message_of_a_proof_with_products_is_rejected(domain, position):
    scheme = IdealPadCommitment()
    statement = _product_statement(domain)
    messages = list(_iop(domain, scheme).prove(statement).messages)
    assert len(messages) == 9
    label, value = messages[position]
    messages[position] = (label, _tampered(domain, value))
    assert not _iop(domain, scheme).verify(statement, Proof(messages))


class _LiesInTheRound(SumcheckProd):
    """Adds the line `X` to its one round polynomial, which raises the
    claimed sum by one and the final claim by the challenge."""

    def digest(self) -> bytes:
        return SumcheckProd().digest()

    def _round_message(self, factors, var):
        g0, g1, g2 = super()._round_message(factors, var)
        return (g0, g1 + 1, g2 + 2)


def test_a_false_product_is_rejected_by_the_product_test(domain, monkeypatch):
    # f = (1, 3), g = (2, 5): sum f g = 17, and the claim is 18. The prover
    # sends a round polynomial that sums to 18, the true values f(r) and
    # g(r), and as their "product" the false final claim f(r) g(r) + r.
    # Every equality test then holds; only the product is wrong.
    x = [MLE_Variable("x0")]
    f = TableOracle(_table(domain, x, [1, 3]))
    g = TableOracle(_table(domain, x, [2, 5]))
    statement = Statement(
        Relation_SumProd(), oracles=[f, g], value=_element(domain, 18)
    )
    scheme = IdealPadCommitment()
    prover_iop = _iop(domain, scheme, sumcheckprod=_LiesInTheRound())
    honest_product = MaskedValue._product

    def lying_product(self, other):
        # The result is the last supplied entry and the last product: both
        # records change, since the prover sends the first and proves the
        # second.
        result = honest_product(self, other)
        r = prover_iop.transcript.entries["sumcheckprod/r0"].result()
        circuit = self.circuit
        values = tuple(
            value + r if entries is None else value
            for value, entries in zip(
                result.values, circuit.supplied_entries, strict=True
            )
        )
        domain, a, b, _ = circuit.products[-1]
        circuit.products[-1] = (domain, a, b, values)
        circuit.supplied[-1] = (domain, values)
        return self._with(values)

    monkeypatch.setattr(MaskedValue, "_product", lying_product)
    proof = prover_iop.prove(statement)
    monkeypatch.undo()
    assert not _iop(domain, scheme).verify(statement, proof)

    # The same prover without the lie in the product: an equality test fails.
    proof = _iop(domain, scheme, sumcheckprod=_LiesInTheRound()).prove(statement)
    assert not _iop(domain, scheme).verify(statement, proof)


def test_a_product_term_of_a_virtual_oracle_reduces_under_the_masks(domain):
    # G = f g + 3 h has degree two: three evaluations per round, and
    # `VirtualEval` multiplies the values of f and g.
    x = [MLE_Variable("x0"), MLE_Variable("x1")]
    tables = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 0, 1, 3]]
    f, g, h = (TableOracle(_table(domain, x, e)) for e in tables)
    G = VirtualOracle(x, [f, g, h], terms=[(1, (0, 1)), (3, (2,))])
    total = sum(a * b + 3 * c for a, b, c in zip(*tables, strict=True))

    def statement(shift=0):
        value = _element(domain, total + shift)
        return Statement(Relation_Sum(), oracles=[G], value=value)

    scheme = IdealPadCommitment()
    proof = _iop(domain, scheme).prove(statement())
    assert len(dict(proof.messages)["sumcheck/g0"]) == 3
    assert len(dict(proof.messages)["zk/supplied"]) == 1
    assert _iop(domain, scheme).verify(statement(), proof)
    wrong = _iop(domain, scheme).prove(statement(1))
    assert not _iop(domain, scheme).verify(statement(1), wrong)


def _circuit_iop(ring, scheme):
    iop = IOP(domain=ring, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_CircuitSparseIndex, GKR())
    iop.register(Relation_CircuitSparseIndex.Start, GKR_Start())
    iop.register(Relation_Equal, OutputTest())
    iop.register(Relation_Layer.Start, SumDefStart())
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


@pytest.mark.parametrize("public_output", [True, False])
def test_a_layered_circuit_is_proven_and_verified(public_output):
    # (a, b, c, d) -> (a + b, c d) -> (a + b) + c d, by GKR: the output
    # test, a sumcheck and its reduction per layer, composed.
    ring = Ring(1024, prime_size=[49], split_degree=4)
    circuit = gkr.Circuit(
        num_inputs=4,
        layers=[
            gkr.Layer(gates=[add_gate(0, 1), mul_gate(2, 3)]),
            gkr.Layer(gates=[add_gate(0, 1)]),
        ],
    )

    def statement(output):
        w = [MLE_Variable("w0"), MLE_Variable("w1")]
        w_in = TableOracle(MLE(ring=ring, variables=w, evaluations=[1, 2, 3, 4]))
        out = TableOracle(
            MLE(ring=ring, variables=[MLE_Variable("o0")], evaluations=output),
            public=public_output,
        )
        relation = Relation_CircuitSparseIndex.indexed(circuit, ring)
        return Statement(relation, oracles=(out, w_in))

    scheme = IdealPadCommitment()
    proof = _circuit_iop(ring, scheme).prove(statement([15, 0]))
    assert "zk/supplied" in proof.labels
    assert _circuit_iop(ring, scheme).verify(statement([15, 0]), proof)
    wrong = _circuit_iop(ring, scheme).prove(statement([16, 0]))
    assert not _circuit_iop(ring, scheme).verify(statement([16, 0]), wrong)


def test_the_option_needs_fiat_shamir_and_has_no_interactive_run(domain):
    with pytest.raises(ValueError, match="fiat_shamir=True"):
        IOP(domain=domain, zero_knowledge=IdealPadCommitment())
    iop = _iop(domain, IdealPadCommitment())
    with pytest.raises(RuntimeError, match=r"prove\(\) and verify\(\)"):
        iop.run(_sum_statement(domain))


# --- lookups ----------------------------------------------------------------

# beta = 8 and a 64-entry oracle, as in the lookup tests.
BETA = 8
NUM_VARS = 6

LOOKUPS = [Lookup, LogUpGKR]

# The tables each protocol sends before its first challenge: the read
# timestamps and final counts of the memory check, and the multiplicities
# of the table of 2^3 entries. They are the same in every run in the clear.
TABLES_BEFORE_CHALLENGES = {
    Lookup: ["lookup/read_ts", "lookup/final_cts"],
    LogUpGKR: ["logup/m3"],
}


def _lookup_field() -> Field:
    return PseudoMersenneField.generate(260, two_adicity=8)


@pytest.fixture
def lookup_field() -> Field:
    """The pseudo-Mersenne field of the lookup tests."""
    return _lookup_field()


def _lookup_oracle(field: Field, values: list[int]) -> TableOracle:
    variables = [MLE_Variable(f"m{i}") for i in range(NUM_VARS)]
    return TableOracle(
        MLE(field=field, variables=variables, evaluations=[field(v) for v in values])
    )


def _bounded(seed: int = 0) -> list[int]:
    """Return the oracle's entries, each below `BETA`."""
    rng = random.Random(seed)
    return [rng.randrange(BETA) for _ in range(1 << NUM_VARS)]


def _lookup_statement(field: Field, values: list[int]) -> Statement:
    return Statement(Relation_Lookup(BETA), oracles=[_lookup_oracle(field, values)])


def _lookup_iop(field: Field, protocol: type, scheme: IdealPadCommitment | None) -> IOP:
    iop = IOP(domain=field, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_Lookup, protocol(field))
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def _sent_before_any_challenge(iop: IOP) -> list[str]:
    """Return the labels of the messages of a finished run sent before its
    first challenge."""
    transcript = iop.transcript
    labels = []
    for label in transcript.order:
        if label in transcript.derived:
            break
        labels.append(label)
    return labels


@pytest.mark.parametrize("protocol", LOOKUPS, ids=lambda p: p.__name__)
def test_a_lookup_is_proven_and_verified_with_masked_messages(lookup_field, protocol):
    scheme = IdealPadCommitment()
    statement = _lookup_statement(lookup_field, _bounded())
    proof = _lookup_iop(lookup_field, protocol, scheme).prove(statement)
    assert "zk/supplied" in proof.labels
    assert _lookup_iop(lookup_field, protocol, scheme).verify(statement, proof)

    out_of_range = _lookup_statement(lookup_field, [*_bounded()[:-1], BETA])
    proof = _lookup_iop(lookup_field, protocol, scheme).prove(out_of_range)
    assert not _lookup_iop(lookup_field, protocol, scheme).verify(out_of_range, proof)


@pytest.mark.parametrize("protocol", LOOKUPS, ids=lambda p: p.__name__)
def test_the_tables_of_a_lookup_are_sent_masked(lookup_field, protocol):
    statement = _lookup_statement(lookup_field, _bounded())
    clear_iop = _lookup_iop(lookup_field, protocol, None)
    clear = dict(clear_iop.prove(statement).messages)
    labels = TABLES_BEFORE_CHALLENGES[protocol]
    assert _sent_before_any_challenge(clear_iop) == labels

    proof = _lookup_iop(lookup_field, protocol, IdealPadCommitment()).prove(statement)
    masked = dict(proof.messages)
    # Every table is still sent as a vector.
    for label, message in clear.items():
        if isinstance(message, FieldVector):
            assert isinstance(masked[label], FieldVector)
    # A table that no challenge changes differs from the clear one only by
    # its mask.
    for label in labels:
        assert isinstance(clear[label], FieldVector)
        assert masked[label] != clear[label]


def test_logup_supplies_an_inverse_besides_its_products(lookup_field):
    # The verifier requires the oracle side's denominator not to be zero:
    # its inverse is one supplied entry more than the results of the
    # products.
    scheme = IdealPadCommitment()
    statement = _lookup_statement(lookup_field, _bounded())
    proof = _lookup_iop(lookup_field, LogUpGKR, scheme).prove(statement)
    iop = _lookup_iop(lookup_field, LogUpGKR, scheme)
    verifier = cast("ZK_Verifier", iop.verifier)
    exposed_space = iop.loop.run_until_complete(
        verifier.exposed_message_space(statement)
    )
    assert len(dict(proof.messages)["zk/supplied"]) >= len(exposed_space.products) + 1


# A proof of `Lookup` on an in-range oracle has 32 messages: the pad, six
# tables, the grand products, nine sumcheck round messages, ten messages of
# values of virtual oracles, the supplied entries, and the four messages of
# the argument on the pad.
LOOKUP_MESSAGES = 32


@pytest.fixture(scope="module")
def lookup_proof() -> tuple[Field, IdealPadCommitment, Proof]:
    """One proof of `Lookup` on an in-range oracle, shared by the tests
    that change it: each changes a copy of one message."""
    field = _lookup_field()
    scheme = IdealPadCommitment()
    proof = _lookup_iop(field, Lookup, scheme).prove(
        _lookup_statement(field, _bounded())
    )
    return field, scheme, proof


@pytest.mark.parametrize("position", range(LOOKUP_MESSAGES))
def test_a_changed_message_of_a_lookup_proof_is_rejected(lookup_proof, position):
    field, scheme, proof = lookup_proof
    messages = list(proof.messages)
    assert len(messages) == LOOKUP_MESSAGES
    label, value = messages[position]
    messages[position] = (label, _tampered(field, value))
    statement = _lookup_statement(field, _bounded())
    assert not _lookup_iop(field, Lookup, scheme).verify(statement, Proof(messages))


# --- several domains --------------------------------------------------------

PAIRS = [("ring", "pmf"), ("pmf", "extension")]


@pytest.fixture(params=PAIRS, ids=lambda pair: "-".join(pair))
def two_domains(request) -> tuple[Any, Any]:
    """Two different domains: a ring and a field, or two fields."""
    first, second = request.param
    return _domain(first), _domain(second)


def test_scaling_per_domain_over_one_domain_is_scaling(domain):
    c = _element(domain, 7)

    def scalar_of(own: Any) -> Any:
        assert own is domain
        return c

    spaces = [_element_space(name, domain)[0] for name in ELEMENT_SPACES]
    spaces.append(MessageSpace.table_entries(domain, 4))
    if isinstance(domain, Field):
        spaces.append(MessageSpace.vector(domain, 4))
    for space in spaces:
        a = space.uniform()
        assert space.equal(space.scale_per_domain(scalar_of, a), space.scale(c, a))
    # A space built with no domain scales by the default domain's scalar.
    space = MessageSpace.elements(None, 2)
    a = space.uniform(domain)
    assert space.equal(space.scale_per_domain(scalar_of, a, domain), space.scale(c, a))


def test_scaling_per_domain_scales_each_element_by_its_domain(two_domains):
    first, second = two_domains
    c1, c2 = _element(first, 7), _element(second, 11)

    def scalar_of(domain: Any) -> Any:
        return c1 if domain is first else c2

    space = MessageSpace.element_per_domain([first, second, first])
    a = space.uniform()
    assert space.scale_per_domain(scalar_of, a) == (c1 * a[0], c2 * a[1], c1 * a[2])

    # In a product, each part is scaled by the scalar of its own domain.
    parts = [
        (MessageSpace.element(first), c1),
        (MessageSpace.elements(second, 2), c2),
        (MessageSpace.table_entries(first, 2), c1),
        (MessageSpace.vector(second, 2), c2),
    ]
    product = MessageSpace.product([part for part, _ in parts])
    a = product.uniform()
    expected = tuple(part.scale(c, x) for (part, c), x in zip(parts, a, strict=True))
    assert product.equal(product.scale_per_domain(scalar_of, a), expected)


def test_masked_values_of_two_domains_do_not_combine(two_domains):
    first, second = two_domains
    circuit = VerificationCircuit()
    a = MaskedValue((_element(first, 3),), first, circuit)
    b = MaskedValue((_element(second, 5),), second, circuit)
    for use in (lambda: a + b, lambda: a - b, lambda: a * b, lambda: a == b):
        with pytest.raises(NotImplementedError, match="two domains"):
            use()
    assert not circuit.equalities and not circuit.products
    # Each still combines with a public value of its own domain.
    assert (a + _element(first, 1)).values == (_element(first, 4),)
    assert (b * _element(second, 2)).values == (_element(second, 10),)
    assert b == _element(second, 5)
    assert [d for d, _ in circuit.equalities] == [second]


class _Relation_Both(Relation):
    """`sum f1 f2 = values[0]` over a ring and `sum g1 g2 = values[1]` over
    a field: two product sums in one statement, whose oracles are
    `f1, f2, g1, g2`."""

    name = "both"
    fields = ("oracles", "values")

    def check(self, statement: Statement) -> bool:
        return all(half.check() for half in _halves(statement))


def _halves(statement: Statement, make: Callable | None = None) -> list[Statement]:
    """Return the two product sums `statement` claims, the ring's first.

    `make(oracles, value)` builds each; by default it is a statement of
    `Relation_SumProd` of its own.
    """
    f1, f2, g1, g2 = statement.oracles
    build = make or _product_sum
    return [build([f1, f2], statement.values[0]), build([g1, g2], statement.values[1])]


def _product_sum(oracles: list, value: Any) -> Statement:
    """Return the claim `sum prod oracles = value`."""
    return Statement(Relation_SumProd(), oracles=oracles, value=value)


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


def _ring_and_field() -> tuple[Ring, Field]:
    """The ring and the field of a run over both."""
    return _domain("ring"), _domain("pmf")


# The tables f and g of both halves: sum f g = 70.
BOTH_TABLES = [[1, 2, 3, 4], [5, 6, 7, 8]]


def _both_statement(
    ring: Ring, field: Field, tables: list[list[int]], shifts: tuple[int, int] = (0, 0)
) -> Statement:
    """Return the claim that `sum f g`, for `[f, g] = tables`, has its true
    value over `ring` and over `field`, plus `shifts[0]` in the ring and
    `shifts[1]` in the field to make a half false."""
    num_vars = len(tables[0]).bit_length() - 1
    x = [MLE_Variable(f"x{i}") for i in range(num_vars)]
    y = [MLE_Variable(f"y{i}") for i in range(num_vars)]
    total = sum(a * b for a, b in zip(*tables, strict=True))
    oracles = [TableOracle(_table(ring, x, e)) for e in tables]
    oracles += [TableOracle(_table(field, y, e)) for e in tables]
    values = (_element(ring, total + shifts[0]), _element(field, total + shifts[1]))
    return Statement(_Relation_Both(), oracles=oracles, values=values)


def _both_iop(
    ring: Ring, scheme: IdealPadCommitment, sumcheckprod: SumcheckProd | None = None
) -> IOP:
    iop = IOP(domain=ring, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(_Relation_Both, _Split())
    iop.register(Relation_SumProd, sumcheckprod or SumcheckProd())
    return iop


@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_run_over_a_ring_and_a_field_is_proven_and_verified(repetitions):
    ring, field = _ring_and_field()
    scheme = IdealPadCommitment(repetitions=repetitions)
    statement = _both_statement(ring, field, BOTH_TABLES)
    proof = _both_iop(ring, scheme).prove(statement)
    assert _both_iop(ring, scheme).verify(statement, proof)


@pytest.mark.parametrize("shifts", [(1, 0), (0, 1)], ids=["ring", "field"])
def test_a_false_claim_in_one_half_is_rejected(shifts):
    ring, field = _ring_and_field()
    scheme = IdealPadCommitment()
    statement = _both_statement(ring, field, BOTH_TABLES, shifts)
    proof = _both_iop(ring, scheme).prove(statement)
    assert not _both_iop(ring, scheme).verify(statement, proof)


@pytest.mark.parametrize("repetitions", [1, 2])
def test_the_exposed_space_of_a_run_over_a_ring_and_a_field(repetitions):
    ring, field = _ring_and_field()
    iop = _both_iop(ring, IdealPadCommitment(repetitions=repetitions))
    statement = _both_statement(ring, field, BOTH_TABLES)
    verifier = cast("ZK_Verifier", iop.verifier)
    exposed_space = iop.loop.run_until_complete(
        verifier.exposed_message_space(statement)
    )
    assert exposed_space.domains() == [ring, field]
    assert exposed_space.product_domains() == [ring, field]
    # One product per half: the two final values of its sumcheck.
    assert exposed_space.products == [ring, field]
    # One hiding entry per repetition and domain, by repetition first, and
    # no encoding randomness for the ideal scheme.
    vector = exposed_space.sample()
    hiding = vector[exposed_space.hiding_position]
    assert exposed_space.hiding_position == len(vector) - 2 and vector[-1] == ()
    assert len(hiding) == 2 * repetitions
    for i in range(repetitions):
        for d, domain in enumerate((ring, field)):
            assert exposed_space.hiding(i, domain) == 2 * i + d
            assert is_element(domain, hiding[2 * i + d])


def test_the_argument_over_a_ring_and_a_field_works_per_domain():
    ring, field = _ring_and_field()
    scheme = IdealPadCommitment()
    statement = _both_statement(ring, field, BOTH_TABLES)
    proof = _both_iop(ring, scheme).prove(statement)
    # The two coefficients of each domain's product test, the ring's first.
    coefficients = dict(proof.messages)["zk/product0"]
    assert len(coefficients) == 4
    assert all(is_element(ring, x) for x in coefficients[:2])
    assert all(is_element(field, x) for x in coefficients[2:])
    # One challenge per domain, drawn by the verifier, not sent.
    iop = _both_iop(ring, scheme)
    assert iop.verify(statement, proof)
    entries, order = iop.transcript.entries, iop.transcript.order
    assert "zk/c0_0" in order and "zk/c0_1" in order
    assert "zk/c0_0" not in proof.labels and "zk/c0_1" not in proof.labels
    assert is_element(ring, entries["zk/c0_0"].result())
    assert is_element(field, entries["zk/c0_1"].result())


# A proof over a ring and a field has 12 messages: the pad, two round
# messages and the final values of each half, the supplied entries, and the
# four messages of the argument on the pad with the product coefficients.
BOTH_MESSAGES = 12


@pytest.fixture(scope="module")
def both_proof() -> tuple[Ring, Field, IdealPadCommitment, Proof]:
    """One proof over a ring and a field, shared by the tests that change
    it: each changes a copy of one message."""
    ring, field = _ring_and_field()
    scheme = IdealPadCommitment()
    proof = _both_iop(ring, scheme).prove(_both_statement(ring, field, BOTH_TABLES))
    return ring, field, scheme, proof


@pytest.mark.parametrize("position", range(BOTH_MESSAGES))
def test_a_changed_message_of_a_proof_over_two_domains_is_rejected(
    both_proof, position
):
    ring, field, scheme, proof = both_proof
    messages = list(proof.messages)
    assert len(messages) == BOTH_MESSAGES
    label, value = messages[position]
    # The field half's messages are under `sumcheckprod/1/`; every other
    # message is a byte string or starts with an element of the ring.
    domain = field if label.startswith("sumcheckprod/1/") else ring
    messages[position] = (label, _tampered(domain, value))
    statement = _both_statement(ring, field, BOTH_TABLES)
    assert not _both_iop(ring, scheme).verify(statement, Proof(messages))


class _LiesInTheFieldRound(SumcheckProd):
    """Adds the line `X` to its one round polynomial when the tables are
    over a field, as `_LiesInTheRound` does, and is honest over a ring."""

    def digest(self) -> bytes:
        return SumcheckProd().digest()

    def _round_message(self, factors, var):
        message = super()._round_message(factors, var)
        if factors[0].field is None:
            return message
        g0, g1, g2 = message
        return (g0, g1 + 1, g2 + 2)


def test_a_false_product_in_the_field_half_is_rejected(monkeypatch):
    # f = (1, 3), g = (2, 5): sum f g = 17. The ring half claims 17 and is
    # proven honestly. The field half claims 18: the prover sends a round
    # polynomial that sums to 18, the true values f(r) and g(r), and as
    # their product f(r) g(r) + r. Every equality test then holds, and so
    # does the ring's product: only the field's product test can reject.
    ring, field = _ring_and_field()
    statement = _both_statement(ring, field, [[1, 3], [2, 5]], shifts=(0, 1))
    scheme = IdealPadCommitment()
    prover_iop = _both_iop(ring, scheme, _LiesInTheFieldRound())
    honest_product = MaskedValue._product
    # The round challenge of the field half's sumcheck.
    field_challenge = "sumcheckprod/1/r0"

    def lying_product(self: MaskedValue, other: MaskedValue) -> MaskedValue:
        # As in `test_a_false_product_is_rejected_by_the_product_test`, for
        # the field's product only.
        result = honest_product(self, other)
        if not isinstance(self.domain, Field):
            return result
        r = prover_iop.transcript.entries[field_challenge].result()
        circuit = self.circuit
        values = tuple(
            value + r if entries is None else value
            for value, entries in zip(
                result.values, circuit.supplied_entries, strict=True
            )
        )
        domain, a, b, _ = circuit.products[-1]
        circuit.products[-1] = (domain, a, b, values)
        circuit.supplied[-1] = (domain, values)
        return self._with(values)

    monkeypatch.setattr(MaskedValue, "_product", lying_product)
    proof = prover_iop.prove(statement)
    monkeypatch.undo()
    assert field_challenge in prover_iop.transcript.order
    assert not _both_iop(ring, scheme).verify(statement, proof)

    # The same prover without the lie in the product: an equality test fails.
    proof = _both_iop(ring, scheme, _LiesInTheFieldRound()).prove(statement)
    assert not _both_iop(ring, scheme).verify(statement, proof)


def test_the_ideal_commitment_tests_combinations_over_two_domains(two_domains):
    first, second = two_domains
    exposed_space = ExposedMessageSpace(first)
    exposed_space.spaces["a"] = MessageSpace.elements(first, 2)
    exposed_space.spaces["b"] = MessageSpace.elements(second, 2)
    scheme = IdealPadCommitment()
    iop = IOP(domain=first, fiat_shamir=True, zero_knowledge=scheme)
    g, h = exposed_space.sample(), exposed_space.sample()
    mask, pad = _committed(scheme, iop, exposed_space, mask=g, pad=h)

    # The challenges are the integers 5 for `first` and 7 for `second`, so
    # that either one can also multiply the other domain's entries.
    def challenge_of(domain: Any) -> int:
        return 5 if domain is first else 7

    def swapped(domain: Any) -> int:
        return 7 if domain is first else 5

    def first_for_both(_: Any) -> int:
        return 5

    answer = exposed_space.combination(g, challenge_of, h)
    expected = (
        tuple(x + 5 * y for x, y in zip(g[0], h[0], strict=True)),
        tuple(x + 7 * y for x, y in zip(g[1], h[1], strict=True)),
        (),
        (),
        (),
    )
    assert exposed_space.equal(answer, expected)

    def combines(answer: tuple, challenge_of: Callable[[Any], Any]) -> bool:
        return _combines(
            scheme, iop, exposed_space, [answer], [mask], pad, [challenge_of]
        )

    assert combines(answer, challenge_of)
    for wrong in (swapped, first_for_both):
        assert not combines(answer, wrong)
        assert not combines(exposed_space.combination(g, wrong, h), challenge_of)


# --- encoding randomness ----------------------------------------------------


def _small_exposed_space(
    domain: Any, encoding_randomness: int, repetitions: int = 1
) -> ExposedMessageSpace:
    """Return an exposed message space over `domain` with one message of
    two elements, one supplied entry, one product and `encoding_randomness`
    entries of the encoding randomness per domain."""
    exposed_space = ExposedMessageSpace(domain, repetitions, encoding_randomness)
    exposed_space.spaces["a"] = MessageSpace.elements(domain, 2)
    exposed_space.supplied = [domain]
    exposed_space.equalities = [domain]
    exposed_space.products = [domain]
    return exposed_space


@pytest.mark.parametrize("encoding_randomness", [0, 3])
def test_an_exposed_space_ends_with_its_encoding_randomness(
    domain, encoding_randomness
):
    exposed_space = _small_exposed_space(domain, encoding_randomness)
    assert exposed_space.supplied_position == 1 and exposed_space.hiding_position == 2
    for vector in (exposed_space.sample(), exposed_space.zeros()):
        assert len(vector) == 4
        assert exposed_space.space().contains(vector, domain)
        assert len(vector[exposed_space.supplied_position]) == 1
        assert len(vector[exposed_space.hiding_position]) == 1
        if encoding_randomness:
            # One part of `encoding_randomness` entries for the space's one
            # domain.
            (part,) = vector[-1]
            assert len(part) == encoding_randomness
            assert all(is_element(domain, x) for x in part)
        else:
            assert vector[-1] == ()
    assert (
        _entries_of(exposed_space.zeros()[-1])
        == [_element(domain, 0)] * encoding_randomness
    )


def test_the_encoding_randomness_is_uniform(field):
    exposed_space = _small_exposed_space(field, 3)
    first, second = (exposed_space.sample()[-1][0] for _ in range(2))
    assert list(first) != list(second)


@pytest.mark.parametrize("repetitions", [1, 2])
def test_the_entries_of_a_vector_are_grouped_under_its_one_domain(domain, repetitions):
    exposed_space = _small_exposed_space(domain, 3, repetitions)
    vector = exposed_space.sample()
    ((own, runs),) = exposed_space.entries(vector)
    assert own is domain
    # Every entry of the vector, in its order: the message, the supplied
    # entry, the hiding entries and the encoding randomness.
    assert [x for run in runs for x in run] == _entries_of(vector)
    assert len(_entries_of(vector)) == 2 + 1 + repetitions + 3


def test_the_entries_of_a_vector_are_grouped_by_domain(two_domains):
    first, second = two_domains
    exposed_space = ExposedMessageSpace(first, encoding_randomness=2)
    exposed_space.spaces["a"] = MessageSpace.elements(first, 2)
    exposed_space.spaces["b"] = MessageSpace.table_entries(second, 2)
    exposed_space.supplied = [second]
    exposed_space.products = [first]
    assert exposed_space.domains() == [first, second]
    vector = exposed_space.sample()
    a, b, supplied, hiding, encoding_randomness = vector
    assert len(encoding_randomness) == 2
    grouped = exposed_space.entries(vector)
    assert [d for d, _ in grouped] == [first, second]
    entries = [[x for run in runs for x in run] for _, runs in grouped]
    # Each domain's entries in the vector's order, its encoding randomness
    # last.
    assert entries[0] == [*a, *hiding, *_entries_of(encoding_randomness[0])]
    assert entries[1] == [
        *_entries_of(b),
        *supplied,
        *_entries_of(encoding_randomness[1]),
    ]
    for (domain, _), own in zip(grouped, entries, strict=True):
        assert all(is_element(domain, x) for x in own)


class _IdealPadCommitmentWithEncodingRandomness(IdealPadCommitment):
    """The ideal scheme, asking for three entries of encoding randomness
    per domain."""

    encoding_randomness = 3


def _encoding_randomness_of(proof: Proof) -> tuple:
    """Return the part of the encoding randomness of the proof's first
    answer."""
    return dict(proof.messages)["zk/answer0"][-1]


def test_a_run_with_encoding_randomness_is_proven_and_verified(domain):
    scheme = _IdealPadCommitmentWithEncodingRandomness()
    statement = _sum_statement(domain)
    proof = _iop(domain, scheme).prove(statement)
    (encoding_randomness,) = _encoding_randomness_of(proof)
    assert len(encoding_randomness) == 3
    assert _iop(domain, scheme).verify(statement, proof)

    false = _sum_statement(domain, shift=1)
    proof = _iop(domain, scheme).prove(false)
    assert not _iop(domain, scheme).verify(false, proof)


def test_a_product_sumcheck_with_encoding_randomness_is_proven_and_verified(domain):
    scheme = _IdealPadCommitmentWithEncodingRandomness()
    statement = _product_statement(domain)
    proof = _iop(domain, scheme).prove(statement)
    assert len(_encoding_randomness_of(proof)) == 1
    assert _iop(domain, scheme).verify(statement, proof)

    false = _product_statement(domain, shift=1)
    proof = _iop(domain, scheme).prove(false)
    assert not _iop(domain, scheme).verify(false, proof)


def test_a_changed_entry_of_the_encoding_randomness_of_an_answer_is_rejected(domain):
    scheme = _IdealPadCommitmentWithEncodingRandomness()
    statement = _product_statement(domain)
    messages = list(_iop(domain, scheme).prove(statement).messages)
    labels = [label for label, _ in messages]
    position = labels.index("zk/answer0")
    label, answer = messages[position]
    changed = (*answer[:-1], _tampered(domain, answer[-1]))
    messages[position] = (label, changed)
    assert not _iop(domain, scheme).verify(statement, Proof(messages))


# --- shielded messages -------------------------------------------------------


@pytest.mark.parametrize("fiat_shamir", [False, True])
def test_the_shielded_checks_are_made_outside_a_zero_knowledge_run(domain, fiat_shamir):
    made = []

    async def check(value, key):
        made.append((value, key))

    verifier = IOP(domain=domain, fiat_shamir=fiat_shamir).verifier
    asyncio.run(verifier.check_shielded_messages(check, 3, key=5))
    assert made == [(3, 5)]


@pytest.mark.parametrize("shielded", [False, True])
def test_the_shielded_flag_changes_nothing_outside_a_zero_knowledge_run(
    domain, shielded
):
    iop = IOP(domain=domain, fiat_shamir=True)
    value = _element(domain, 7)
    space = MessageSpace.element(domain)
    iop.transcript.write("a", value, shielded=shielded)
    read = iop.transcript.read("a", space, shielded=shielded)
    assert iop.loop.run_until_complete(read) == value
    assert Proof.of(iop.transcript).labels == ("a",)
    assert dict(Proof.of(iop.transcript).messages)["a"] == value


class _Relation_Keyed(Relation):
    """`value` is sent exposed and `key` shielded (synthetic)."""

    name = "keyed"
    fields = ("value", "key")


class _Keyed(Protocol):
    """Sends `value` exposed and `key` shielded; the verifier tests the
    first on masked values and the second as it was sent. `keys` records,
    for each run of the verifier's code where the shielded check is made,
    whether the key held."""

    reduces_from = _Relation_Keyed
    reduces_to = ()

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[bool] = []

    async def prove(self, prover, statements):
        (statement,) = statements
        prover.iop.transcript.write("keyed/value", statement.value)
        prover.iop.transcript.write("keyed/key", statement.key, shielded=True)
        return []

    async def verify(self, verifier, statements):
        (statement,) = statements
        transcript, space = verifier.iop.transcript, MessageSpace.element(None)
        value = await transcript.read("keyed/value", space)
        key = await transcript.read("keyed/key", space, shielded=True)
        if not (value == statement.value):
            raise Rejection("keyed: wrong value")
        await verifier.check_shielded_messages(self._check_key, key, statement.key)
        return []

    async def _check_key(self, key, expected) -> None:
        self.keys.append(bool(key == expected))
        if not self.keys[-1]:
            raise Rejection("keyed: wrong key")


class _Relation_Scaled(Relation):
    """`value` is sent exposed and `key` shielded, and `product` is their
    product (synthetic)."""

    name = "scaled"
    fields = ("value", "key", "product")


class _Scaled(Protocol):
    """Sends `value` exposed and `key` shielded; the verifier multiplies
    the two and tests the key, outside `check_shielded_messages`."""

    reduces_from = _Relation_Scaled
    reduces_to = ()

    async def prove(self, prover, statements):
        (statement,) = statements
        prover.iop.transcript.write("scaled/value", statement.value)
        prover.iop.transcript.write("scaled/key", statement.key, shielded=True)
        return []

    async def verify(self, verifier, statements):
        (statement,) = statements
        transcript, space = verifier.iop.transcript, MessageSpace.element(None)
        value = await transcript.read("scaled/value", space)
        key = await transcript.read("scaled/key", space, shielded=True)
        if not (key == statement.key):
            raise Rejection("scaled: wrong key")
        verifier.require_nonzero(key, "scaled: the key is zero")
        if not (key * value == statement.product):
            raise Rejection("scaled: wrong product")
        if not (value * key + key == statement.product + statement.key):
            raise Rejection("scaled: wrong product, the key on the right")
        return []


def _scaled_iop(domain: Any, scheme: IdealPadCommitment) -> IOP:
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(_Relation_Scaled, _Scaled())
    return iop


def test_a_shielded_message_multiplies_an_exposed_one_outside_the_shielded_checks(
    field,
):
    scheme = IdealPadCommitment()
    value, key = _element(field, 5), _element(field, 11)
    statement = Statement(_Relation_Scaled(), value=value, key=key, product=value * key)
    proof = _scaled_iop(field, scheme).prove(statement)
    # The product with a shielded value is affine: no entry is supplied for it.
    assert "zk/supplied" not in dict(proof.messages)
    assert _scaled_iop(field, scheme).verify(statement, proof)

    wrong = Statement(
        _Relation_Scaled(), value=value, key=key, product=value * key + key
    )
    assert not _scaled_iop(field, scheme).verify(wrong, proof)


@pytest.mark.parametrize("party", ["prover", "verifier"])
def test_a_zero_knowledge_run_refuses_a_party_that_does_not_mask(field, party):
    given: dict[str, Any] = (
        {"prover": Prover} if party == "prover" else {"verifier": FS_Verifier}
    )
    with pytest.raises(ValueError, match="a zero-knowledge run needs a ZK_"):
        IOP(
            domain=field,
            fiat_shamir=True,
            zero_knowledge=IdealPadCommitment(),
            **given,
        )


def _keyed_iop(
    domain: Any, scheme: IdealPadCommitment, protocol: _Keyed | None = None
) -> IOP:
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(_Relation_Keyed, protocol or _Keyed())
    return iop


def test_a_shielded_message_is_sent_as_it_is_and_checked(domain):
    scheme = IdealPadCommitment()
    value, key = _element(domain, 5), _element(domain, 11)
    statement = Statement(_Relation_Keyed(), value=value, key=key)
    proof = _keyed_iop(domain, scheme).prove(statement)
    messages = dict(proof.messages)
    assert messages["keyed/key"] == key
    assert messages["keyed/value"] != value
    # The verifier's code runs several times, and the shielded check in one
    # of the runs only, the one that reads the proof.
    protocol = _Keyed()
    assert _keyed_iop(domain, scheme, protocol).verify(statement, proof)
    assert protocol.keys == [True]

    # A changed shielded message is rejected, and the check on the key
    # sees it.
    changed = [
        (label, message + _element(domain, 1) if label == "keyed/key" else message)
        for label, message in proof.messages
    ]
    protocol = _Keyed()
    assert not _keyed_iop(domain, scheme, protocol).verify(statement, Proof(changed))
    assert protocol.keys == [False]
