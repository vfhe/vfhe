# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Polynomial identities: linear equations between polynomials modulo
`X^N + 1`, over a field, on oracles that hold the polynomials' coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.arith.mle import vector_table
from vfhe.piop.oracle import Oracle, TableOracle
from vfhe.piop.relation import Relation, Statement, hypercube

if TYPE_CHECKING:
    from vfhe.arith import MLE_Variable


def _among(variable: Any, variables: list) -> bool:
    """Say whether `variable` is one of `variables`, by identity."""
    return any(variable is v for v in variables)


class Relation_PolynomialIdentity(Relation):
    """`sum_i A_i(X) w_i(X) = B(X)` modulo `X^N + 1` over a field, for every
    row, with the `w_i` in `oracles`, the `A_i` in `coefficients` and `B` in
    `value`.

    A polynomial of degree below `N = 2^n` is a table over the `n` variables
    in `variables`, lowest first: entry `b` is the coefficient of `X^b`. A
    table over more variables holds one polynomial per point of the others,
    the *row* variables, which are those of `value`. The oracles and the
    coefficients share the statement's variable objects.

    - `value` is a public `TableOracle` over `variables` and the row
      variables.
    - Each `w_i` is any oracle over `variables` and some row variables; the
      rows of those it lacks share one polynomial.
    - Each `A_i` is a public `TableOracle` of the same kind, or over row
      variables only, which is one constant per row, or a constant: an
      integer or an element of the field.

    In one product, `A_i` and `w_i` have no row variable in common: the
    product would not be linear in it, and the protocol combines the rows
    by their weights in each row variable.
    """

    name = "polynomial-identity"
    fields = ("oracles", "coefficients", "value", "variables")

    @staticmethod
    def row_variables(statement: Statement) -> list[MLE_Variable]:
        """The variables of `value` that number the rows, in its order."""
        return [
            v for v in statement.value.variables if not _among(v, statement.variables)
        ]

    @classmethod
    def products(cls, statement: Statement) -> list[tuple[Any, Oracle]]:
        """The pairs `(A_i, w_i)` of a statement, whose shape is checked:
        `ValueError` when it is not one this relation has."""
        coefficients, oracles = statement.coefficients, statement.oracles
        if not oracles or len(coefficients) != len(oracles):
            raise ValueError(
                f"one coefficient per oracle, got {len(coefficients)} for "
                f"{len(oracles)} oracles"
            )
        if not isinstance(statement.value, TableOracle) or not vector_table(
            statement.value.polynomial
        ):
            raise ValueError(
                "the value of a polynomial identity is a public table over a field"
            )
        tables = [a for a in coefficients if isinstance(a, Oracle)]
        # The tables that hold one constant per row have no polynomial.
        polynomials = [
            a
            for a in tables
            if any(_among(v, a.variables) for v in statement.variables)
        ]
        for operand in (statement.value, *polynomials, *oracles):
            if not cls.holds_polynomials(statement, operand):
                raise ValueError(f"{operand!r} lacks a coefficient variable")
        for operand in (*tables, *oracles):
            if any(not _among(v, statement.value.variables) for v in operand.variables):
                raise ValueError(f"{operand!r} has a variable the value lacks")
        rows = cls.row_variables(statement)
        for a, w in zip(coefficients, oracles, strict=True):
            if not isinstance(a, Oracle):
                continue
            if not isinstance(a, TableOracle):
                raise ValueError("a coefficient is a public table or a constant")
            if any(_among(v, a.variables) and _among(v, w.variables) for v in rows):
                raise ValueError(
                    "a coefficient and its oracle have a row variable in common"
                )
        return list(zip(coefficients, oracles, strict=True))

    @staticmethod
    def holds_polynomials(statement: Statement, oracle: Oracle) -> bool:
        """Whether `oracle` is over all the coefficient variables, and so
        holds a polynomial per row."""
        return all(_among(v, oracle.variables) for v in statement.variables)

    def check(self, statement: Statement) -> bool:
        """The ideal decider: the products are computed row by row."""
        products = self.products(statement)
        variables = statement.variables
        size = 1 << len(variables)

        def polynomial(oracle: Oracle, row: dict) -> list:
            """The coefficients `oracle` holds at `row`: one, when it is
            over row variables only."""
            fixed = {v: bit for v, bit in row.items() if _among(v, oracle.variables)}
            if not self.holds_polynomials(statement, oracle):
                return [oracle.query(fixed)]
            return [oracle.query({**fixed, **b}) for b in hypercube(variables)]

        for row in hypercube(self.row_variables(statement)):
            total: list = [None] * size
            for a, w in products:
                right = polynomial(w, row)
                left = polynomial(a, row) if isinstance(a, Oracle) else [a]
                for i, x in enumerate(left):
                    for j, y in enumerate(right):
                        term = x * y if i + j < size else -(x * y)
                        k = (i + j) % size
                        total[k] = term if total[k] is None else total[k] + term
            if any(
                x != y
                for x, y in zip(total, polynomial(statement.value, row), strict=True)
            ):
                return False
        return True
