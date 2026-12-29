# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Two reductions to a sum over the hypercube (piop.md, section 4):
`Zerocheck`, for an oracle that is zero everywhere, and `LinearFormSum`,
for a linear form with public coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.piop.oracle import EqOracle
from vfhe.piop.protocol import Protocol, exceptional_set_size
from vfhe.piop.relations import Relation_LinearForm, Relation_Sum, Relation_Zero
from vfhe.piop.virtual import VirtualOracle

if TYPE_CHECKING:
    from vfhe.piop.party import Party, Prover, Verifier
    from vfhe.piop.relation import Relation, Statement


class Zerocheck(Protocol):
    """Reduce the claim that an oracle is zero on the whole hypercube to
    one sum claim, by a random point: the zerocheck [CBBZ23, section 3.2].

    Register it for `Relation_Zero`, next to the protocols that take the sum
    from there::

        iop.register(Relation_Zero, Zerocheck())
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        statement = Statement(Relation_Zero(), oracles=[f])

    `f` can be a virtual oracle, such as `a * b - c` for three committed
    tables, which is how "this constraint holds at every row" is stated.

    The verifier draws `r`, one challenge per variable of `f`, and the claim
    becomes

        sum_{b in {0,1}^n} eq~(r, b) f(b) = 0,

    with eq~ the multilinear equality polynomial. That sum is the value at
    `r` of the multilinear polynomial with the values of `f` on the
    hypercube, which is the zero polynomial exactly when `f` is zero there.

    No message is sent. The equality polynomial is never committed: the
    verifier evaluates it from `r`.
    """

    name = "zerocheck"
    reduces_from: type[Relation] = Relation_Zero
    reduces_to: tuple[type[Relation], ...] = (Relation_Sum,)

    def soundness_error(self, statement: Statement, domain: Any = None) -> float | None:
        """Return `n / |A|`, for an oracle over `n` variables and `A` the
        set the challenges are drawn from, or None when `|A|` is unknown.

        This is the chance that a claim about an oracle that is not zero
        everywhere turns into a true sum claim (piop.md, section 6). It does
        not include the error of the sumcheck that follows.

        :param domain: The ring or field of the challenges. Defaults to the
            oracle's (`Oracle.challenge_domain`).
        """
        (f,) = statement.oracles
        if domain is None:
            domain = f.challenge_domain
        size = exceptional_set_size(domain)
        if size is None:
            return None
        return f.num_vars / size

    async def _reduce_to_sum(
        self, party: Party, statements: list[Statement]
    ) -> list[Statement]:
        (statement,) = statements
        (f,) = statement.oracles
        verifier = party.iop.verifier
        label = f"{self.name}{statement.path}"
        domain = f.challenge_domain
        if domain is None:
            domain = party.iop.domain
        point = [
            await verifier.challenge(f"{label}/r{i}", domain) for i in range(f.num_vars)
        ]
        summand = VirtualOracle.weighted(EqOracle(domain, point, f.variables), f)
        # A field's sums equal its zero, never the integer.
        zero = getattr(domain, "zero", 0)
        return [self.reduce(statements, oracles=[summand], value=zero)]

    async def prove(
        self, prover: Prover, statements: list[Statement]
    ) -> list[Statement]:
        return await self._reduce_to_sum(prover, statements)

    async def verify(
        self, verifier: Verifier, statements: list[Statement]
    ) -> list[Statement]:
        return await self._reduce_to_sum(verifier, statements)


class LinearFormSum(Protocol):
    """Reduce a linear form with public coefficients, `sum_b t(b) f(b) = v`,
    to one sum claim on the product `t f`.

    Register it for `Relation_LinearForm`, next to the protocols that take
    the sum from there::

        iop.register(Relation_LinearForm, LinearFormSum())
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        statement = Statement(
            Relation_LinearForm(), oracles=[f], coefficients=t, value=v
        )

    At the end of the run the verifier holds one evaluation claim on `f`
    and computes the value of `t` at the same point itself. The
    coefficients are never committed, and no value of them is sent.

    The step sends no message and draws no challenge: the two claims are
    the same equation.

    Both parties raise ``ValueError`` for a statement whose coefficients
    are not public, or are not over the variables of `f`.
    """

    name = "linear-form"
    reduces_from: type[Relation] = Relation_LinearForm
    reduces_to: tuple[type[Relation], ...] = (Relation_Sum,)

    def soundness_error(self, statement: Statement, domain: Any = None) -> float:
        """0: the sum claim holds exactly when the linear form's does."""
        return 0.0

    def _reduce_to_sum(self, statements: list[Statement]) -> list[Statement]:
        (statement,) = statements
        (f,) = statement.oracles
        t = statement.coefficients
        if not t.public:
            raise ValueError("the coefficients of a linear form are a public oracle")
        if set(t.variables) != set(f.variables):
            raise ValueError(
                "the coefficients of a linear form are over the oracle's variables"
            )
        summand = VirtualOracle.weighted(t, f)
        return [self.reduce(statements, oracles=[summand], value=statement.value)]

    async def prove(
        self, prover: Prover, statements: list[Statement]
    ) -> list[Statement]:
        return self._reduce_to_sum(statements)

    async def verify(
        self, verifier: Verifier, statements: list[Statement]
    ) -> list[Statement]:
        return self._reduce_to_sum(statements)
