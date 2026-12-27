# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero test and the linear form on committed oracles: a
linear form of a table under a hiding Basefold commitment and a zero test
of a virtual oracle over two such tables, in plain and in zero-knowledge
runs, with a true and a false claim, and the one opening a linear form
costs."""

from __future__ import annotations

from typing import Any

import pytest
from vfhe.arith import MLE, MLE_Variable, Ring
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    OracleKind,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
)
from vfhe.piop.protocols import LinearFormSum, Sumcheck, VirtualEval, Zerocheck
from vfhe.piop.relations import Relation_LinearForm, Relation_Sum, Relation_Zero
from vfhe.polycom import Basefold, BasefoldEval, FieldFoldableRS

NUM_VARS = 4
#: The general code hides through one proof of at most `K0 / 2` queries.
K0, REP = 16, 8


class _Committed:
    """Tables under hiding commitments of their own, and the IOPs that prove
    and verify claims on them."""

    def __init__(self) -> None:
        self.field: Any = Ring(64, prime_size=[45], split_degree=4).residue_field(0)
        self.x = [MLE_Variable(f"x{i}") for i in range(NUM_VARS)]
        self.witnesses: dict = {}
        self.evals: list[BasefoldEval] = []

    def table(self, values: list[int]) -> MLE:
        entries = [self.field(value) for value in values]
        return MLE(field=self.field, variables=self.x, evaluations=entries)

    def commit(self, values: list[int]) -> Any:
        """Return the committed oracle of the table with these entries."""
        f = self.table(values)
        depth = NUM_VARS + 1 - (K0.bit_length() - 1)
        scheme = Basefold(FieldFoldableRS(self.field, K0, 4, depth), hiding=True)
        oracle, _ = scheme.commit(f)
        self.witnesses[oracle] = f
        self.evals.append(BasefoldEval(scheme, rep=REP))
        return oracle

    def iop(self, pad: Any = None) -> IOP:
        iop = IOP(domain=self.field, fiat_shamir=True, zero_knowledge=pad)
        iop.register(Relation_Zero, Zerocheck())
        iop.register(Relation_LinearForm, LinearFormSum())
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for evaluation in self.evals:
            iop.register(Relation_Eval, evaluation)
        iop.prover.witnesses.update(self.witnesses)
        return iop

    def holds(self, statement: Statement, zero_knowledge: bool) -> bool:
        """Prove the statement and return the verifier's verdict."""
        pad = IdealPadCommitment() if zero_knowledge else None
        proof = self.iop(pad).prove(statement)
        return self.iop(pad).verify(statement, proof)


def _values(seed: int) -> list[int]:
    """Return fixed integers below 2^20, other ones for another seed."""
    return [(seed * 7919 + i * i * 104729) % (1 << 20) for i in range(1 << NUM_VARS)]


@pytest.mark.parametrize("shift", [0, 1], ids=["true", "false"])
@pytest.mark.parametrize("zero_knowledge", [False, True], ids=["plain", "masked"])
def test_a_linear_form_of_a_committed_table_is_decided(zero_knowledge, shift):
    """The linear form of a committed table with public coefficients is
    accepted with its value and rejected with its value plus one."""
    run = _Committed()
    w, t = _values(1), _values(2)
    value = sum(a * b for a, b in zip(t, w, strict=True)) + shift
    statement = Statement(
        Relation_LinearForm(),
        oracles=[run.commit(w)],
        coefficients=TableOracle(run.table(t), public=True),
        value=run.field(value),
    )
    assert run.holds(statement, zero_knowledge) is (shift == 0)


def test_a_linear_form_opens_the_one_commitment_once(monkeypatch):
    """A linear form costs one evaluation claim, on the committed table:
    the coefficients reach no evaluation protocol."""
    run = _Committed()
    w, t = _values(1), _values(2)
    oracle = run.commit(w)
    statement = Statement(
        Relation_LinearForm(),
        oracles=[oracle],
        coefficients=TableOracle(run.table(t), public=True),
        value=run.field(sum(a * b for a, b in zip(t, w, strict=True))),
    )
    opened: list = []
    verify = BasefoldEval.verify

    async def recorded(self, verifier, statements):
        opened.extend(s.oracles[0] for s in statements)
        return await verify(self, verifier, statements)

    monkeypatch.setattr(BasefoldEval, "verify", recorded)
    proof = run.iop().prove(statement)
    assert run.iop().verify(statement, proof)
    assert opened == [oracle]


@pytest.mark.parametrize("shifted", [None, 9], ids=["true", "false"])
@pytest.mark.parametrize("zero_knowledge", [False, True], ids=["plain", "masked"])
def test_a_zero_test_over_committed_tables_is_decided(zero_knowledge, shifted):
    """`a b - c` over a public `a` and committed `b` and `c` is accepted when
    `c = a b` on the hypercube and rejected when one entry of `c` is off by
    one."""
    run = _Committed()
    a, b = _values(3), _values(4)
    c = [u * v for u, v in zip(a, b, strict=True)]
    if shifted is not None:
        c[shifted] += 1
    oracles = [TableOracle(run.table(a), public=True), run.commit(b), run.commit(c)]
    one = run.field.one
    f = VirtualOracle(run.x, oracles, [(one, (0, 1)), (-one, (2,))])
    statement = Statement(Relation_Zero(), oracles=[f])
    assert run.holds(statement, zero_knowledge) is (shifted is None)
