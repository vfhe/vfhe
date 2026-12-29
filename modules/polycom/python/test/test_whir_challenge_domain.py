# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `vfhe.piop` protocols over tables committed with WHIR over a
prime field, their challenges drawn in its quadratic extension: a sum, a
product and a zero test, proven, encoded and verified."""

from __future__ import annotations

import io
from typing import Any

import pytest
from vfhe.arith import MLE, FieldVector, MLE_Variable, PseudoMersenneField
from vfhe.piop import (
    IOP,
    OracleKind,
    Proof,
    Relation_Eval,
    Statement,
    VirtualOracle,
)
from vfhe.piop.codec import ProofCodec
from vfhe.piop.protocols import Sumcheck, SumcheckProd, VirtualEval, Zerocheck
from vfhe.piop.relations import Relation_Sum, Relation_SumProd, Relation_Zero
from vfhe.polycom import Whir, WhirEval, whir_parameters
from vfhe.polycom.codec import LayerAnswersCodec


class _Committed:
    """The tables `a`, `b` and `c = a b` over a 100-bit prime field, or `c`
    with one wrong entry, each under a WHIR commitment."""

    def __init__(self, num_vars: int, target: int, wrong: bool = False) -> None:
        self.base: Any = PseudoMersenneField.generate(100, two_adicity=22)
        self.extension: Any = PseudoMersenneField(self.base.prime, degree=2)
        chosen = whir_parameters(
            self.base,
            num_vars,
            target,
            claims=3,
            polynomials=3,
            challenge_domain=self.extension,
        )
        self.soundness_error = chosen.soundness_error
        self.scheme = Whir(
            self.base,
            num_vars,
            chosen.inverse_rate,
            chosen.folding_parameters,
            chosen.num_out_of_domain_samples,
            self.extension,
        )
        self.queries = chosen.queries
        variables = [MLE_Variable(f"x{i}") for i in range(num_vars)]
        a, b = (FieldVector(self.base, 1 << num_vars) for _ in range(2))
        a.sample_random(b"a")
        b.sample_random(b"b")
        c = a * b
        if wrong:
            c[3] = c[3] + 1
        self.tables = (a, b, c)
        self.witnesses, self.oracles = {}, []
        for vector in self.tables:
            table = MLE(field=self.base, variables=variables, evaluations=vector)
            oracle, _ = self.scheme.commit(table)
            self.witnesses[oracle] = table
            self.oracles.append(oracle)

    def iop(self) -> IOP:
        iop = IOP(domain=self.extension, fiat_shamir=True)
        iop.register(Relation_Zero, Zerocheck())
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_SumProd, SumcheckProd())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        iop.register(Relation_Eval, WhirEval(self.scheme, self.queries))
        iop.prover.witnesses.update(self.witnesses)
        return iop

    def statement(self, claim: str, shift: int = 0) -> Statement:
        a, b, c = self.oracles
        if claim == "sum":
            value = self.tables[0].sum() + shift
            return Statement(Relation_Sum(), oracles=[a], value=value)
        if claim == "product":
            value = (self.tables[0] * self.tables[1]).sum() + shift
            return Statement(Relation_SumProd(), oracles=[a, b], value=value)
        terms = [(1, (0, 1)), (-1, (2,))]
        return Statement(
            Relation_Zero(), oracles=[VirtualOracle(a.variables, [a, b, c], terms)]
        )

    def verify(self, statement: Statement, proof: Proof) -> bool:
        """The verdict on the proof read back from its bytes."""
        stream = io.BytesIO()
        ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
        codec = ProofCodec(
            self.base, self.extension, message_types=[LayerAnswersCodec()]
        )
        decoded = codec.decode_strict(io.BytesIO(stream.getvalue()))
        return self.iop().verify(statement, decoded)


@pytest.mark.parametrize("claim", ["sum", "product"])
def test_a_sum_over_committed_tables(claim):
    run = _Committed(8, 60)
    statement, false = run.statement(claim), run.statement(claim, 1)
    assert run.verify(statement, run.iop().prove(statement))
    assert not run.verify(false, run.iop().prove(false))


def test_a_zerocheck_over_committed_tables():
    run = _Committed(8, 60)
    statement = run.statement("zero")
    proof = run.iop().prove(statement)
    assert run.verify(statement, proof)
    # One element altered in each message the sumcheck and the evaluation send.
    checked = 0
    for i, (label, value) in enumerate(proof.messages):
        if not label.startswith(("sumcheck", "virtual")):
            continue
        altered = list(proof.messages)
        altered[i] = (label, (value[0] + run.extension.w, *value[1:]))
        assert not run.verify(statement, Proof(altered)), label
        checked += 1
    assert checked == 8 + 1
    wrong = _Committed(8, 60, wrong=True)
    statement = wrong.statement("zero")
    assert not wrong.verify(statement, wrong.iop().prove(statement))


def test_a_zerocheck_at_128_bits():
    """Every step has an error below 2^-128, which the prime field alone
    does not give: its zero test errs with probability 12 / p."""
    run = _Committed(12, 128)
    statement = run.statement("zero")
    zerocheck = Zerocheck().soundness_error(statement)
    assert zerocheck is not None and zerocheck < 2.0**-128
    assert run.soundness_error <= 2.0**-128
    over_the_prime = Zerocheck().soundness_error(statement, run.base)
    assert over_the_prime is not None and over_the_prime > 2.0**-100
    assert run.verify(statement, run.iop().prove(statement))
