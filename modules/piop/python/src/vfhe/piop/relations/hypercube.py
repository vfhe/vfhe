# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The hypercube relations of the toolbox (piop.md section 4): a sum, a sum
of products, a zero test and a linear form with public coefficients over
{0,1}^n."""

from __future__ import annotations

from vfhe.piop.relation import (
    Relation,
    Statement,
    aligned_tables,
    hypercube,
    hypercube_sum,
    ring_sum_of_products,
    value_of,
)


class Relation_Sum(Relation):
    """sum_{b in {0,1}^n} f(b) == value, for a single oracle f."""

    name = "sum"
    fields = ("oracles", "value")

    def check(self, statement: Statement) -> bool:
        (f,) = statement.oracles
        return hypercube_sum(f) == value_of(statement.value)


class Relation_SumProd(Relation):
    """sum_{b in {0,1}^n} prod_j f_j(b) == value, for oracles f_1..f_k over
    the same variables (an instance whose oracles disagree on them is not
    in the relation)."""

    name = "sumprod"
    fields = ("oracles", "value")

    def check(self, statement: Statement) -> bool:
        first = statement.oracles[0]
        if any(set(f.variables) != set(first.variables) for f in statement.oracles):
            return False
        tables = aligned_tables(statement.oracles)
        if tables is not None and isinstance(tables[0], list):
            return ring_sum_of_products(tables) == value_of(statement.value)
        if tables is not None:
            # One product vector, then folded in place: the first multiply
            # allocates it, the rest write through it. Never into `tables[0]`,
            # which belongs to the oracle.
            product = tables[0]
            if len(tables) > 1:
                product = product * tables[1]
                for table in tables[2:]:
                    product.mul(table, out=product)
            return product.sum() == value_of(statement.value)

        total = None
        for b in hypercube(statement.oracles[0].variables):
            prod = None
            for f in statement.oracles:
                e = f.query(b)
                prod = e if prod is None else prod * e
            total = prod if total is None else total + prod
        return total == value_of(statement.value)


class Relation_Zero(Relation):
    """f(b) == 0 for every b in {0,1}^n, for a single oracle f."""

    name = "zero"
    fields = ("oracles",)

    def check(self, statement: Statement) -> bool:
        (f,) = statement.oracles
        # A field element equals the field's zero, never the integer.
        zero = getattr(f.domain, "zero", 0)
        return all(f.query(b) == zero for b in hypercube(f.variables))


class Relation_LinearForm(Relation):
    """sum_{b in {0,1}^n} t(b) f(b) == value, for an oracle f and public
    coefficients t: a public linear form [AC20] of the table of f.

    For example, for f with the table `[1, 2, 3, 4]` and t with the table
    `[1, 0, 0, 2]`, the value is `1 * 1 + 4 * 2 = 9`.

    - `oracles` holds f.
    - `coefficients` is t, an oracle the verifier evaluates by itself: a
      public table, an `EqOracle`, a `ClosedFormOracle` when the verifier
      has a formula for the coefficients' multilinear extension, or a
      virtual oracle over those.
    - `value` is the claimed value.

    A statement whose `coefficients` is not public, or is not over the
    variables of f, is not in the relation.
    """

    name = "linear_form"
    fields = ("oracles", "coefficients", "value")

    def check(self, statement: Statement) -> bool:
        (f,) = statement.oracles
        t = statement.coefficients
        if not t.public:
            return False
        product = Statement(
            Relation_SumProd(), oracles=[t, f], value=value_of(statement.value)
        )
        return product.check()
