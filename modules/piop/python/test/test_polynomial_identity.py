# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `Relation_PolynomialIdentity` and `PolynomialIdentityTest`: the
ideal decider against a schoolbook product, runs in the clear and in
zero-knowledge, identities false in one coefficient of one row, tables whose
variables come in another order, changed and forged messages, the statements
the relation refuses, and the product kernels with and without a transform."""

from __future__ import annotations

from typing import Any

import pytest
from vfhe.arith import MLE, FieldVector, MLE_Variable, PseudoMersenneField, Ring
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    Proof,
    Rejection,
    Statement,
    TableOracle,
)
from vfhe.piop.protocols import PolynomialIdentityTest
from vfhe.piop.protocols import polynomial_identity as protocol_module
from vfhe.piop.relations import Relation_PolynomialIdentity

FIELDS: dict[str, Any] = {
    # The residue field of a split ring has the transform of length 64.
    "extension": lambda: Ring(64, prime_size=[45], split_degree=4).residue_field(0),
    "pseudo-mersenne": lambda: PseudoMersenneField.generate(260, two_adicity=8),
    # Transforms up to length 2 only: longer products are schoolbook ones.
    "no-transform": lambda: PseudoMersenneField.generate(260, two_adicity=2),
}
RUNS = ["interactive", "fiat-shamir", "zero-knowledge"]

LOG_N, LOG_ROWS = 3, 2


@pytest.fixture(params=FIELDS)
def field(request) -> Any:
    return FIELDS[request.param]()


def _uniform(field: Any, variables: list, seed: bytes) -> MLE:
    """Return a table over `variables` expanded from `seed`."""
    entries = FieldVector(field, 1 << len(variables))
    entries.sample_random(seed)
    return MLE(field=field, variables=variables, evaluations=entries)


def _schoolbook(field: Any, a: list, b: list) -> list:
    """Return the `2n` coefficients of the product of two polynomials."""
    product = [field.zero] * (2 * len(a))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            product[i + j] = product[i + j] + x * y
    return product


class _Identity:
    """The identity `A_0 w_0 + A_1 w_1 + 3 w_2 = B` on random tables, with
    row variables in `A_0`, `w_1` and `w_2`: every kind of product the
    relation has. `shifted` adds one to that entry of `B`."""

    def __init__(
        self,
        field: Any,
        log_n: int = LOG_N,
        log_rows: int = LOG_ROWS,
        shifted: int | None = None,
    ):
        n, rows = 1 << log_n, 1 << log_rows
        self.field = field
        self.x = [MLE_Variable(f"x{i}") for i in range(log_n)]
        self.rows = [MLE_Variable(f"row{i}") for i in range(log_rows)]
        every = [*self.x, *self.rows]
        a_0, a_1 = _uniform(field, every, b"a0"), _uniform(field, self.x, b"a1")
        self.w = [
            _uniform(field, self.x, b"w0"),
            _uniform(field, every, b"w1"),
            _uniform(field, every, b"w2"),
        ]
        entries = []
        for row in range(rows):

            def polynomial(table: MLE, row: int = row) -> list:
                start = row * n if table.num_vars > log_n else 0
                return [table.table[start + i] for i in range(n)]

            first = _schoolbook(field, polynomial(a_0), polynomial(self.w[0]))
            second = _schoolbook(field, polynomial(a_1), polynomial(self.w[1]))
            for i, third in enumerate(polynomial(self.w[2])):
                entries.append(
                    first[i] - first[n + i] + second[i] - second[n + i] + third * 3
                )
        if shifted is not None:
            entries[shifted] = entries[shifted] + 1
        self.fields: dict[str, Any] = {
            "oracles": [TableOracle(w) for w in self.w],
            "coefficients": [
                TableOracle(a_0, public=True),
                TableOracle(a_1, public=True),
                3,
            ],
            "value": TableOracle(
                MLE(field=field, variables=every, evaluations=entries), public=True
            ),
            "variables": self.x,
        }

    def statement(self, **changed: Any) -> Statement:
        """Return the statement, with the fields in `changed` replaced."""
        return Statement(Relation_PolynomialIdentity(), **{**self.fields, **changed})


def _iop(field: Any, run: str, pad: Any = None) -> IOP:
    iop = IOP(
        domain=field,
        fiat_shamir=run != "interactive",
        zero_knowledge=pad
        or (IdealPadCommitment() if run == "zero-knowledge" else None),
    )
    iop.register(Relation_PolynomialIdentity, PolynomialIdentityTest())
    return iop


def _holds(field: Any, run: str, statement: Statement) -> bool:
    """Return the verdict of a run, proven and then verified on its own."""
    if run == "interactive":
        return _iop(field, run).run(statement)
    pad = IdealPadCommitment() if run == "zero-knowledge" else None
    proof = _iop(field, run, pad).prove(statement)
    return _iop(field, run, pad).verify(statement, proof)


@pytest.mark.parametrize("run", RUNS)
def test_an_identity_is_proven(field, run):
    assert _holds(field, run, _Identity(field).statement())


@pytest.mark.parametrize("log_rows", [0, 1])
@pytest.mark.parametrize("log_n", [0, 1, 6])
def test_an_identity_of_any_shape_is_proven(field, log_n, log_rows):
    statement = _Identity(field, log_n, log_rows).statement()
    assert _holds(field, "zero-knowledge", statement)


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("shifted", [0, 7, 13, 31])
def test_an_identity_false_in_one_coefficient_is_rejected(field, run, shifted):
    assert not _holds(field, run, _Identity(field, shifted=shifted).statement())


def test_the_ideal_decider_computes_every_row(field):
    assert _Identity(field).statement().check()
    for shifted in (0, 13, 31):
        assert not _Identity(field, shifted=shifted).statement().check()


@pytest.mark.parametrize("run", RUNS)
def test_the_variables_of_a_table_may_come_in_any_order(field, run):
    identity = _Identity(field)
    x, rows = identity.x, identity.rows
    order = [rows[1], x[2], x[0], rows[0], x[1]]
    w = identity.w[1]
    entries = []
    for entry in range(1 << len(order)):
        bits = {v: (entry >> i) & 1 for i, v in enumerate(order)}
        entries.append(w.table[sum(bits[v] << i for i, v in enumerate([*x, *rows]))])
    reordered = TableOracle(MLE(field=field, variables=order, evaluations=entries))
    oracles = identity.fields["oracles"]
    statement = identity.statement(oracles=[oracles[0], reordered, oracles[2]])
    assert statement.check()
    assert _holds(field, run, statement)


# --- coefficients and oracles that both depend on the row -------------------


def _disjoint_rows(field: Any, shifted: int | None = None) -> Statement:
    """Return the identity `A_0 w_0 + c w_1 = B` on random tables over eight
    rows numbered by `u, v, t`: `A_0` holds a polynomial per `(u, t)` and
    `w_0` one per `v`, `c` a constant per `(v, u)` and `w_1` a polynomial per
    `t`. `shifted` adds one to that entry of `B`."""
    n = 1 << LOG_N
    x = [MLE_Variable(f"x{i}") for i in range(LOG_N)]
    u, v, t = (MLE_Variable(name) for name in "uvt")
    a_0 = _uniform(field, [*x, u, t], b"a0")
    w_0 = _uniform(field, [*x, v], b"w0")
    c = _uniform(field, [v, u], b"c")
    w_1 = _uniform(field, [*x, t], b"w1")
    entries = []
    for row in range(8):
        bit_u, bit_v, bit_t = row & 1, row >> 1 & 1, row >> 2
        left = [a_0.table[(bit_u + 2 * bit_t) * n + i] for i in range(n)]
        right = [w_0.table[bit_v * n + i] for i in range(n)]
        product = _schoolbook(field, left, right)
        constant = c.table[bit_v + 2 * bit_u]
        entries += [
            product[i] - product[n + i] + constant * w_1.table[bit_t * n + i]
            for i in range(n)
        ]
    if shifted is not None:
        entries[shifted] = entries[shifted] + 1
    value = MLE(field=field, variables=[*x, u, v, t], evaluations=entries)
    return Statement(
        Relation_PolynomialIdentity(),
        oracles=[TableOracle(w_0), TableOracle(w_1)],
        coefficients=[TableOracle(a_0, public=True), TableOracle(c, public=True)],
        value=TableOracle(value, public=True),
        variables=x,
    )


@pytest.mark.parametrize("run", RUNS)
def test_a_coefficient_and_its_oracle_may_depend_on_different_rows(field, run):
    statement = _disjoint_rows(field)
    assert statement.check()
    assert _holds(field, run, statement)


@pytest.mark.parametrize("row", range(8))
def test_an_identity_false_in_one_of_those_rows_is_rejected(field, row):
    statement = _disjoint_rows(field, shifted=row * (1 << LOG_N) + row)
    assert not statement.check()
    assert not _holds(field, "zero-knowledge", statement)


# --- the messages -----------------------------------------------------------

LABELS = ["polynomial-identity/quotient", "polynomial-identity/values"]


@pytest.fixture(scope="module")
def proven() -> tuple[Any, Statement, IOP, Proof]:
    """An identity, and the IOP and proof of a run that proved it."""
    field = FIELDS["extension"]()
    statement = _Identity(field).statement()
    iop = _iop(field, "fiat-shamir")
    return field, statement, iop, iop.prove(statement)


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_a_changed_value_or_quotient_is_rejected(proven, position):
    field, statement, _, proof = proven
    assert list(proof.labels) == LABELS
    messages = dict(proof.messages)
    values = list(messages[LABELS[1]])
    values[position] = values[position] + 1
    changed = Proof([(LABELS[0], messages[LABELS[0]]), (LABELS[1], tuple(values))])
    assert not _iop(field, "fiat-shamir").verify(statement, changed)
    quotient = messages[LABELS[0]].copy()
    quotient[position] = quotient[position] + 1
    changed = Proof([(LABELS[0], quotient), (LABELS[1], messages[LABELS[1]])])
    assert not _iop(field, "fiat-shamir").verify(statement, changed)


def test_values_that_satisfy_the_identity_but_are_not_the_oracles_are_rejected(
    proven, monkeypatch
):
    field, statement, iop, proof = proven
    messages = dict(proof.messages)
    entries = iop.transcript.entries
    gamma = entries["polynomial-identity/gamma"].result()
    values = list(messages[LABELS[1]])
    # 3 w_2 and k (gamma^N + 1) move by the same amount.
    values[2] = values[2] + gamma ** (1 << LOG_N) + 1
    values[3] = values[3] + 3
    forged = Proof([(LABELS[0], messages[LABELS[0]]), (LABELS[1], tuple(values))])
    reduced = []
    real = PolynomialIdentityTest.verify

    async def recording(self, verifier, statements):
        reduced.extend(await real(self, verifier, statements))
        return reduced

    monkeypatch.setattr(PolynomialIdentityTest, "verify", recording)
    assert not _iop(field, "fiat-shamir").verify(statement, forged)
    # The identity test itself accepts: the evaluation claims are false.
    assert [claim.check() for claim in reduced] == [True, True, False, False]


# --- statements the relation does not have ----------------------------------


def test_malformed_statements_are_refused(field):
    identity = _Identity(field)
    oracles, coefficients = identity.fields["oracles"], identity.fields["coefficients"]
    other = [MLE_Variable(f"y{i}") for i in range(LOG_N)]
    cases: list[tuple[str, dict]] = [
        ("one coefficient per oracle", {"coefficients": coefficients[:2]}),
        ("one coefficient per oracle", {"oracles": [], "coefficients": []}),
        (
            "a row variable in common",
            {"oracles": [oracles[1], oracles[0], oracles[2]]},
        ),
        (
            "lacks a coefficient variable",
            {"oracles": [TableOracle(_uniform(field, other, b"y")), *oracles[1:]]},
        ),
        (
            "a variable the value lacks",
            {
                "oracles": [
                    TableOracle(_uniform(field, [*identity.x, other[0]], b"y")),
                    *oracles[1:],
                ]
            },
        ),
        (
            # A table over some of the coefficient variables is neither a
            # polynomial nor a constant per row.
            "lacks a coefficient variable",
            {
                "coefficients": [
                    TableOracle(_uniform(field, identity.x[:1], b"y"), public=True),
                    *coefficients[1:],
                ]
            },
        ),
        ("public table over a field", {"value": 5}),
    ]
    for message, changed in cases:
        statement = identity.statement(**changed)
        with pytest.raises(ValueError, match=message):
            Relation_PolynomialIdentity.products(statement)
        with pytest.raises(ValueError, match=message):
            _iop(field, "fiat-shamir").prove(statement)


# --- the parts of the protocol ----------------------------------------------


def test_the_soundness_error_counts_the_rows_and_the_degree(field):
    statement = _Identity(field).statement()
    error = PolynomialIdentityTest().soundness_error(statement)
    assert error == (LOG_ROWS + 2 * (1 << LOG_N) - 1) / field.exceptional_set_size


def test_the_evaluation_point_gives_the_value_of_the_polynomial(field):
    variables = [MLE_Variable(f"x{i}") for i in range(LOG_N)]
    table = _uniform(field, variables, b"f")
    gamma = field.random_element(b"gamma")
    scale, z = PolynomialIdentityTest._evaluation_point(field, gamma, LOG_N, "test")
    value = field.zero
    for coefficient in reversed(table.table.to_list()):
        value = value * gamma + coefficient
    assert scale * table.evaluate(z, in_place=False).constant() == value
    # At gamma = -1 a factor 1 + gamma^(2^i) is zero.
    with pytest.raises(Rejection, match="no evaluation point"):
        PolynomialIdentityTest._evaluation_point(field, -field.one, LOG_N, "test")


@pytest.mark.parametrize("size", [1, 2, 8, 64])
def test_the_products_are_those_of_the_schoolbook(field, size):
    if size == 64:
        # Where the third field has no transform.
        expected = not isinstance(field, PseudoMersenneField) or field.two_adicity > 6
        assert protocol_module._has_transform(field, size) == expected
    a, b = FieldVector(field, size), FieldVector(field, size)
    a.sample_random(b"a")
    b.sample_random(b"b")
    product = _schoolbook(field, a.to_list(), b.to_list())
    low, high = product[:size], product[size:]
    assert protocol_module._negacyclic_product(a, b) == FieldVector(
        field, [x - y for x, y in zip(low, high, strict=True)]
    )
    assert protocol_module._cyclic_product(a, b) == FieldVector(
        field, [x + y for x, y in zip(low, high, strict=True)]
    )
    assert protocol_module._upper_half_of_product(a, b) == FieldVector(field, high)
