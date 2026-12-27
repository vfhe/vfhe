# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The linear relation of encryptions of zero, proven in zero-knowledge from
end to end: ``b_j = a_j s + e_j`` over R_q for MLWE samples `(a_j, b_j)`
under one secret key, with the key `s` and the errors `e_j` in hiding
commitments.

R_q is the product of its residue fields, and the relation holds in R_q
exactly when it holds in each of them. The tables are the CRT components
(`RNSRing.crt_components`), one set per prime of the modulus, over the
variables that number the samples and the slots; `s` has the slot variables
only. Per prime, a zerocheck of ``b - a s - e`` over the residue field ends
in evaluation claims on the two commitments.

The relation says nothing on the size of the errors, so by itself it is
not a proof of a valid encryption: the last test shows it.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from vfhe.arith import MLE, Field, MLE_Variable, Polynomial, Ring
from vfhe.mlwe.mlwe import MLWE_Scheme
from vfhe.piop import (
    IOP,
    EqOracle,
    IdealPadCommitment,
    OracleKind,
    Protocol,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
)
from vfhe.piop.protocols import Sumcheck, VirtualEval
from vfhe.piop.relations import Relation_Sum
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    FieldFoldableRS,
    InterleavedReedSolomonCommitment,
)
from vfhe.stats import DiscreteGaussian

NOISE = DiscreteGaussian(3.2)

N, SPLIT_DEGREE = 64, 4
LOG_SLOTS, LOG_SAMPLES = 4, 2
#: The general code hides through one proof of at most `K0 / 2` queries.
K0, REP = 16, 8
MODULI = {"one-prime": [45], "two-primes": [45, 45]}

PADS = {
    "ideal": IdealPadCommitment,
    "reed-solomon": lambda: InterleavedReedSolomonCommitment(queries=16),
}


class _Relation_Samples(Relation):
    """``b = a s + e`` in the residue field of every prime: `oracles` has
    `a`, `b`, `s`, `e` for each prime in turn."""

    name = "samples"
    fields = ("oracles",)


class _ZerocheckSamples(Protocol):
    """Reduces the relation to one sum per prime: that of
    ``eq~(tau, x) (b(x) - a(x) s(x) - e(x))`` is zero, for a random `tau`."""

    reduces_from = _Relation_Samples
    reduces_to = (Relation_Sum,)

    async def prove(self, prover, statements):
        return await self._sums(prover, statements)

    async def verify(self, verifier, statements):
        return await self._sums(verifier, statements)

    async def _sums(self, party, statements: list[Statement]) -> list[Statement]:
        (statement,) = statements
        sums = []
        for start in range(0, len(statement.oracles), 4):
            a, b, s, e = statement.oracles[start : start + 4]
            field, prime = a.domain, start // 4
            tau = [
                await party.iop.verifier.challenge(f"samples{prime}/tau{i}", field)
                for i in range(a.num_vars)
            ]
            difference = VirtualOracle(
                a.variables,
                [EqOracle(field, tau, a.variables), a, b, s, e],
                [(field.one, (0, 2)), (-field.one, (0, 1, 3)), (-field.one, (0, 4))],
            )
            sums.append(
                self.reduce(
                    statements, Relation_Sum, oracles=(difference,), value=field.zero
                )
            )
        return sums


class _Samples:
    """Samples of zero under one key, the statement of their linear relation
    and the IOPs that prove and verify it.

    `shifted` adds one to an entry of `b`'s table at that prime only. With
    `any_secret`, the committed `s` is not the key but a random element, and
    the errors are what the relation then makes them.
    """

    def __init__(
        self, moduli: list[int], shifted: int | None = None, any_secret: bool = False
    ):
        ring = Ring(N, prime_size=moduli, split_degree=SPLIT_DEGREE)
        scheme = MLWE_Scheme(ring)
        key = scheme.key_gen(NOISE)
        zero = Polynomial(ring).from_array([0])
        samples = [scheme.sample(zero, key) for _ in range(1 << LOG_SAMPLES)]
        a = [sample.get_a_poly(0) for sample in samples]
        b = [sample.get_b_poly() for sample in samples]
        if any_secret:
            s = ring.random_element()
            e = [b_j - a_j * s for a_j, b_j in zip(a, b, strict=True)]
        else:
            s = key.poly[0]
            e = [scheme.linear_decrypt(sample, key) for sample in samples]
        slots = [MLE_Variable(f"slot{i}") for i in range(LOG_SLOTS)]
        rows = [*(MLE_Variable(f"sample{i}") for i in range(LOG_SAMPLES)), *slots]

        self.ring, self.witnesses = ring, {}
        self.evals: list[BasefoldEval] = []
        oracles: list = []
        for prime in range(len(moduli)):

            def table(elements: list, variables: list, prime: int = prime) -> MLE:
                return MLE(
                    field=ring.residue_field(prime),
                    variables=variables,
                    evaluations=ring.crt_components(elements, prime),
                )

            b_table = table(b, rows)
            if shifted == prime:
                b_table.table[5] = b_table.table[5] + 1
            oracles += [
                TableOracle(table(a, rows), public=True),
                TableOracle(b_table, public=True),
                self._commit(table([s], slots)),
                self._commit(table(e, rows)),
            ]
        self.statement = Statement(_Relation_Samples(), oracles=oracles)

    def _commit(self, f: MLE) -> Any:
        """Commit to `f` under a hiding scheme of its own."""
        depth = f.num_vars + 1 - (K0.bit_length() - 1)
        field = cast("Field", f.field)
        scheme = Basefold(FieldFoldableRS(field, K0, 4, depth), hiding=True)
        oracle, _ = scheme.commit(f)
        self.witnesses[oracle] = f
        self.evals.append(BasefoldEval(scheme, rep=REP))
        return oracle

    def iop(self, pad: Any = None) -> IOP:
        """Return a new IOP, zero-knowledge when a pad commitment is given."""
        iop = IOP(
            domain=self.ring.residue_field(0), fiat_shamir=True, zero_knowledge=pad
        )
        iop.register(_Relation_Samples, _ZerocheckSamples())
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for evaluation in self.evals:
            iop.register(Relation_Eval, evaluation)
        iop.prover.witnesses.update(self.witnesses)
        return iop

    def holds(self, pad: str) -> bool:
        """Prove the relation in zero-knowledge and return the verdict."""
        prover_pad = PADS[pad]()
        # The ideal pad commitment is one object the two parties share.
        verifier_pad = prover_pad if pad == "ideal" else PADS[pad]()
        proof = self.iop(prover_pad).prove(self.statement)
        return self.iop(verifier_pad).verify(self.statement, proof)


@pytest.mark.parametrize("pad", PADS)
@pytest.mark.parametrize("moduli", MODULI.values(), ids=MODULI)
def test_the_samples_of_a_key_are_proven_in_zero_knowledge(moduli, pad):
    assert _Samples(moduli).holds(pad)


@pytest.mark.parametrize("shifted", [0, 1])
@pytest.mark.parametrize("pad", PADS)
def test_a_relation_that_fails_at_one_prime_is_rejected(pad, shifted):
    assert not _Samples(MODULI["two-primes"], shifted=shifted).holds(pad)


def test_every_message_is_masked_or_of_a_hiding_opening():
    samples = _Samples(MODULI["two-primes"])
    iop = samples.iop(IdealPadCommitment())
    exposed = iop.loop.run_until_complete(
        cast("Any", iop.verifier).exposed_message_space(samples.statement)
    ).spaces
    proof = samples.iop(IdealPadCommitment()).prove(samples.statement)
    own = [label for label in proof.labels if not label.startswith("zk/")]
    # The labels of the same proof in the clear: nothing is added or left out.
    assert own == list(samples.iop().prove(samples.statement).labels)
    for label in own:
        # An exposed message is masked; the others are the basefold opening's.
        assert label in exposed or label.startswith("basefold"), label


def test_the_relation_alone_does_not_bound_the_errors():
    # Any secret satisfies it, with the errors b_j - a_j s.
    assert _Samples(MODULI["one-prime"], any_secret=True).holds("ideal")
