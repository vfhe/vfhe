# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The test of a polynomial identity at a random point [Sch80; Zip79], for
identities modulo `X^N + 1` with the quotient sent by the prover, as
[Bot24] proves the relation of an RLWE ciphertext."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.arith import MLE, FieldVector, MLE_Variable, PseudoMersenneField
from vfhe.piop.evaluation import Relation_Eval
from vfhe.piop.message_space import MessageSpace
from vfhe.piop.messages import OracleMessages
from vfhe.piop.oracle import TableOracle
from vfhe.piop.protocol import Protocol, Rejection, exceptional_set_size
from vfhe.piop.relations import Relation_PolynomialIdentity
from vfhe.piop.virtual import resolve_table

if TYPE_CHECKING:
    from vfhe.arith import Field
    from vfhe.piop.party import Prover, Verifier
    from vfhe.piop.relation import Relation, Statement


def _has_transform(field: Any, size: int) -> bool:
    """Say whether `field` has the negacyclic transform of length `size`."""
    if isinstance(field, PseudoMersenneField):
        return field.degree == 1 and size.bit_length() <= field.two_adicity
    return field.degree % field.root_subfield_degree(size) == 0


def _negacyclic_product(a: FieldVector, b: FieldVector) -> FieldVector:
    """Return the coefficients of `a b` modulo `X^n + 1`, for coefficient
    vectors of length `n`: by the field's transform when it has one of that
    length, by `n` multiples of `b` otherwise."""
    field: Any = a.field
    size = len(a)
    if size == 1:
        return a * b
    if _has_transform(field, size):
        plan = field.ntt_plan(size)

        def transformed(transform: Any, vector: FieldVector) -> FieldVector:
            # One implementation works in place, the other returns a vector.
            work = vector.copy()
            result = transform(work)
            return work if result is None else result

        return transformed(
            plan.inverse,
            transformed(plan.forward, a) * transformed(plan.forward, b),
        )
    total, shifted = FieldVector(field, size), b
    for i in range(size):
        total = total + shifted.scale(a[i])
        shifted = FieldVector.concat(
            [shifted.query([size - 1]).neg(), shifted.query(range(size - 1))]
        )
    return total


def _upper_half_of_product(a: FieldVector, b: FieldVector) -> FieldVector:
    """Return the coefficients of `X^n .. X^(2n-1)` in `a b`, for coefficient
    vectors of length `n`: half the difference of the product modulo
    `X^n - 1`, the sum of its two halves, and modulo `X^n + 1`."""
    difference = _cyclic_product(a, b) - _negacyclic_product(a, b)
    return difference.scale(a.field(2).inverse())


def _cyclic_product(a: FieldVector, b: FieldVector) -> FieldVector:
    """Return the coefficients of `a b` modulo `X^n - 1`. It is the product
    of its remainders modulo `X^(n/2) - 1` and `X^(n/2) + 1`, so it needs no
    transform longer than `n / 2`."""
    size = len(a)
    if size == 1:
        return a * b
    low, high = range(size // 2), range(size // 2, size)
    a_low, a_high, b_low, b_high = (
        vector.query(half) for vector in (a, b) for half in (low, high)
    )
    minus = _cyclic_product(a_low + a_high, b_low + b_high)
    plus = _negacyclic_product(a_low - a_high, b_low - b_high)
    half = a.field(2).inverse()
    return FieldVector.concat([(minus + plus).scale(half), (minus - plus).scale(half)])


class PolynomialIdentityTest(Protocol):
    """`Relation_PolynomialIdentity -> Relation_Eval`: a polynomial identity
    tested at a random point.

    The verifier draws `rho`, one element per row variable, and the rows are
    combined with the weights `eq~(rho, .)`: by the multilinear extensions,
    each `A_i`, `w_i` and `B` is evaluated at `rho` in its row variables,
    which gives one identity between polynomials,

        sum_i A_i(X) w_i(X) = B(X) + k(X) (X^N + 1).

    The prover sends the quotient `k` as an oracle, the verifier draws
    `gamma`, and the prover sends the value of each `w_i` and of `k` that
    gives the identity at `X = gamma`. A table `f` of coefficients gives

        sum_b f(b) gamma^b = prod_i (1 + gamma^(2^i)) f~(z),
        z_i = gamma^(2^i) / (1 + gamma^(2^i)),

    so each value is one evaluation of a multilinear extension, at `z` in
    the coefficient variables and `rho` in the others: one evaluation claim
    per oracle, and one for `k`. The verifier evaluates `B` and the `A_i`
    itself, in time linear in their sizes. There is no sumcheck.
    """

    name = "polynomial-identity"
    reduces_from: type[Relation] = Relation_PolynomialIdentity
    reduces_to: tuple[type[Relation], ...] = (Relation_Eval,)

    def __init__(self, messages: OracleMessages | None = None) -> None:
        # How the quotient is sent: its entries (the ideal model) by default.
        self.messages = OracleMessages() if messages is None else messages

    def parameters(self) -> tuple:
        return (self.messages,)

    def soundness_error(self, statement: Statement, domain: Any = None) -> float | None:
        """`(m + 2N - 1) / |A|` for `2^m` rows of polynomials of degree below
        `N`, with `A` the set the challenges are drawn from.

        If a row's identity is false, the rows' differences combine to zero
        for at most a fraction `m / |A|` of the `rho`. Otherwise the two
        sides of the combined identity differ, whatever `k` is, by a nonzero
        polynomial of degree at most `2N - 1`, which has at most as many
        roots.
        """
        size = exceptional_set_size(statement.value.domain)
        if size is None:
            return None
        rows = len(Relation_PolynomialIdentity.row_variables(statement))
        return (rows + (2 << len(statement.variables)) - 1) / size

    async def prove(
        self, prover: Prover, statements: list[Statement]
    ) -> list[Statement]:
        return await self._run(prover, statements, True)

    async def verify(
        self, verifier: Verifier, statements: list[Statement]
    ) -> list[Statement]:
        return await self._run(verifier, statements, False)

    async def _run(
        self, party: Any, statements: list[Statement], proving: bool
    ) -> list[Statement]:
        """Both halves, which draw the same challenges in the same order and
        emit the same claims."""
        (statement,) = statements
        products = Relation_PolynomialIdentity.products(statement)
        variables = statement.variables
        field = statement.value.domain
        label = f"{self.name}{statement.path}"
        challenge = party.iop.verifier.challenge

        rho = {
            v: await challenge(f"{label}/rho{i}", field)
            for i, v in enumerate(Relation_PolynomialIdentity.row_variables(statement))
        }

        def combined_rows(table: MLE) -> MLE:
            """The polynomial `table` holds, its rows combined at `rho`."""
            fixed = {
                v: r for v, r in rho.items() if any(v is u for u in table.variables)
            }
            return table.evaluate(fixed, in_place=False) if fixed else table

        def combined_coefficient(a: Any) -> Any:
            """The coefficient `a`, its rows combined at `rho`: a polynomial,
            or a constant when `a` is one or holds one per row."""
            if not isinstance(a, TableOracle):
                return a
            combined = combined_rows(a.polynomial)
            if Relation_PolynomialIdentity.holds_polynomials(statement, a):
                return combined
            return combined.constant()

        value = combined_rows(statement.value.polynomial)
        coefficients = [combined_coefficient(a) for a, _ in products]

        quotient_variables = [MLE_Variable(f"k{i}") for i in range(len(variables))]
        tables: list[MLE] = []
        if proving:
            tables = [
                combined_rows(resolve_table(w, party.witnesses)) for _, w in products
            ]
            tables.append(
                MLE(
                    field=field,
                    variables=quotient_variables,
                    evaluations=self._quotient(field, variables, coefficients, tables),
                )
            )
            quotient = self.messages.send(party, f"{label}/quotient", tables[-1])
        else:
            quotient = await self.messages.receive(
                party, f"{label}/quotient", quotient_variables, field
            )

        gamma = await challenge(f"{label}/gamma", field)
        scale, z = self._evaluation_point(field, gamma, len(variables), label)
        at_z = dict(zip(variables, z, strict=True))
        points = [
            {v: at_z[v] if v in at_z else rho[v] for v in w.variables}
            for _, w in products
        ]
        points.append(dict(zip(quotient_variables, z, strict=True)))

        if proving:
            values = tuple(
                table.evaluate(
                    {v: point[v] for v in table.variables}, in_place=False
                ).constant()
                for table, point in zip(tables, points, strict=True)
            )
            party.iop.transcript.write(f"{label}/values", values)
        else:
            values = await party.iop.transcript.read(
                f"{label}/values", MessageSpace.elements(field, len(products) + 1)
            )
            # Divided by `scale`, which every evaluation but a coefficient's
            # carries once.
            left = None
            for a, at_gamma in zip(coefficients, values[:-1], strict=True):
                if isinstance(a, MLE):
                    a = scale * a.evaluate(at_z, in_place=False).constant()
                term = at_gamma * a
                left = term if left is None else left + term
            power = gamma
            for _ in variables:
                power = power * power
            right = values[-1] * (power + field.one)
            right = right + value.evaluate(at_z, in_place=False).constant()
            if not (left == right):
                raise Rejection(f"{label}: the identity does not hold at gamma")

        return [
            self.reduce(statements, oracles=(oracle,), point=point, value=claimed)
            for oracle, point, claimed in zip(
                [*(w for _, w in products), quotient], points, values, strict=True
            )
        ]

    @staticmethod
    def _quotient(
        field: Field, variables: list, coefficients: list, tables: list[MLE]
    ) -> FieldVector:
        """Return the quotient of `sum_i A_i w_i` by `X^N + 1`: the upper
        half of the products, since `X^N = (X^N + 1) - 1`."""

        def vector(table: MLE) -> FieldVector:
            """The table's coefficients, lowest first."""
            order = [table.variables.index(v) for v in variables]
            if order == list(range(len(order))):
                return table.table
            return table.table.query(
                [
                    sum(((b >> i) & 1) << at for i, at in enumerate(order))
                    for b in range(1 << len(order))
                ]
            )

        total = FieldVector(field, 1 << len(variables))
        for a, table in zip(coefficients, tables, strict=True):
            if isinstance(a, MLE):
                total = total + _upper_half_of_product(vector(a), vector(table))
        return total

    @staticmethod
    def _evaluation_point(
        field: Field, gamma: Any, count: int, label: str
    ) -> tuple[Any, list]:
        """Return `prod_i (1 + gamma^(2^i))` and the point `z`, for `count`
        coefficient variables. Fewer than `2^count` elements of the field
        have no such point, and the run is rejected at one."""
        scale, z, power = field.one, [], gamma
        for _ in range(count):
            factor = power + field.one
            if factor == field.zero:
                raise Rejection(f"{label}: gamma has no evaluation point")
            scale = scale * factor
            z.append(power * factor.inverse())
            power = power * power
        return scale, z
