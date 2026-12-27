# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Encryptions of zero with bounded errors, proven in zero-knowledge from
end to end: ``b_j = a_j s + e_j`` over R_q with every coefficient of every
`e_j` in ``[-B, B)``, for MLWE samples `(a_j, b_j)` under one secret key and
a modulus `q` of one prime, with the key and the errors in hiding
commitments.

The tables hold coefficients, over an extension `F` of F_q large enough for
the challenges. The shifted errors ``e_j + B``, in ``[0, 2B)``, are
committed as their digits in base `BETA`: a lookup shows that every entry is
a digit, and the errors are the virtual oracle that recomposes them. The
relation is then a polynomial identity modulo ``X^N + 1``,

    a_j s + (e_j + B) = b_j + B (1 + X + ... + X^(N-1)).

The digits are in F_q, being below `BETA`, but the committed `s` is only
known to have coefficients in `F`. An F_q-linear map from `F` to F_q that
fixes 1 takes it to a key over R_q with the same errors.
"""

from __future__ import annotations

from array import array
from typing import Any

import pytest
from vfhe.arith import MLE, FieldVector, MLE_Variable, Polynomial, Ring
from vfhe.mlwe.mlwe import MLWE_Scheme
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    OracleKind,
    Protocol,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    VirtualOracle,
)
from vfhe.piop.protocols import (
    LogUpGKR,
    PolynomialIdentityTest,
    Sumcheck,
    VirtualEval,
)
from vfhe.piop.relations import (
    Relation_Lookup,
    Relation_PolynomialIdentity,
    Relation_Sum,
)
from vfhe.polycom import (
    BasefoldEval,
    BasefoldMessages,
    FieldFoldableRS,
    InterleavedReedSolomonCommitment,
)
from vfhe.stats import DiscreteGaussian

NOISE = DiscreteGaussian(3.2)

N, LOG_N = 64, 6
LOG_SAMPLES = 1

#: Two digits in base 16 hold a shifted error, below 2B = 256.
BETA, LOG_BETA, LOG_DIGITS = 16, 4, 1
BOUND = BETA ** (1 << LOG_DIGITS) // 2

#: The general code hides through one proof of at most `K0 / 2` queries.
K0, REP = 16, 8

PADS = {
    "ideal": IdealPadCommitment,
    "reed-solomon": lambda: InterleavedReedSolomonCommitment(queries=16),
}


class _Relation_BoundedErrors(Relation):
    """``a s + sum_l BETA^l d_l = b`` modulo ``X^N + 1`` for every sample,
    with the digits `d_l` below `BETA`: `oracles` has `s` and the digits,
    `a` and `b` are public, and `variables` are the coefficients'."""

    name = "bounded-errors"
    fields = ("oracles", "a", "b", "variables")


class _Recomposition(Protocol):
    """Reduces the relation to the polynomial identity on the recomposed
    errors and the lookup of the digits. No message."""

    reduces_from = _Relation_BoundedErrors
    reduces_to = (Relation_PolynomialIdentity, Relation_Lookup)

    async def prove(self, prover, statements):
        return self._claims(prover, statements)

    async def verify(self, verifier, statements):
        return self._claims(verifier, statements)

    def _claims(self, _party: Any, statements: list[Statement]) -> list[Statement]:
        (statement,) = statements
        s, digits = statement.oracles
        field, every = statement.b.domain, statement.b.variables
        # sum_l BETA^l d_l is one evaluation of the digits' table in the
        # variables that number them, scaled.
        scale, fixed, power = field.one, {}, field(BETA)
        for v in digits.variables:
            if not any(v is u for u in every):
                scale = scale * (power + 1)
                fixed[v] = power * (power + 1).inverse()
                power = power * power
        errors = VirtualOracle.partial_evaluation(digits, every, fixed, scale)
        return [
            self.reduce(
                statements,
                Relation_PolynomialIdentity,
                oracles=(s, errors),
                coefficients=(statement.a, 1),
                value=statement.b,
                variables=statement.variables,
            ),
            self.reduce(statements, Relation_Lookup(BETA), oracles=(digits,)),
        ]


class _Encryptions:
    """Samples of zero under one key, the statement of their relation and
    the IOPs that prove and verify it.

    `error` is the error of one coefficient of the last sample, whose `b` is
    changed with it, so that the relation still holds. `shifted` adds one to
    a coefficient of `b` alone. With `any_secret` the committed `s` is a
    random element instead of the key, and the errors are what the relation
    then makes them.
    """

    def __init__(
        self, error: int | None = None, shifted: bool = False, any_secret: bool = False
    ):
        ring = Ring(N, prime_size=[45], split_degree=4)
        self.field: Any = ring.residue_field(0)
        self.q = ring.primes[0]
        scheme = MLWE_Scheme(ring)
        key = scheme.key_gen(NOISE)
        zero = Polynomial(ring).from_array([0])
        samples = [scheme.sample(zero, key) for _ in range(1 << LOG_SAMPLES)]
        a = [sample.get_a_poly(0) for sample in samples]
        b = [sample.get_b_poly() for sample in samples]
        s = ring.random_element() if any_secret else key.poly[0]
        e = [b_j - a_j * s for a_j, b_j in zip(a, b, strict=True)]
        a_entries, b_entries, e_entries = (
            [c for element in elements for c in self._coefficients(element)]
            for elements in (a, b, e)
        )
        if error is not None:
            b_entries[-1] += error - e_entries[-1]
            e_entries[-1] = error
        if shifted:
            b_entries[-1] += 1

        shifted_errors = [(c + BOUND) % self.q for c in e_entries]
        # The last digit is not reduced: it is out of the table when the
        # error is out of its bound.
        last = (1 << LOG_DIGITS) - 1
        digits = [
            c // BETA**level if level == last else c // BETA**level % BETA
            for level in range(last + 1)
            for c in shifted_errors
        ]

        x = [MLE_Variable(f"x{i}") for i in range(LOG_N)]
        every = [*x, *(MLE_Variable(f"sample{i}") for i in range(LOG_SAMPLES))]
        levels = [MLE_Variable(f"level{i}") for i in range(LOG_DIGITS)]
        # The digits, the key and the quotient, and the multiplicities.
        sizes = sorted({len(every) + LOG_DIGITS, LOG_N, LOG_BETA})
        code = FieldFoldableRS(self.field, K0, 4, sizes[-1] + 1 - LOG_BETA)
        self.messages = BasefoldMessages.from_code(code, sizes, hiding=True)
        self.witnesses: dict = {}
        self.statement = Statement(
            _Relation_BoundedErrors(),
            oracles=(
                self._commit(self._table(self._coefficients(s), x)),
                self._commit(self._table(digits, [*every, *levels])),
            ),
            a=TableOracle(self._table(a_entries, every), public=True),
            b=TableOracle(
                self._table([c + BOUND for c in b_entries], every), public=True
            ),
            variables=x,
        )

    def _coefficients(self, element: Any) -> list[int]:
        """Return the coefficients of `element`, in ``[0, q)``."""
        element = element.copy()
        element.to_coeff()
        return [int(c) % self.q for c in element.get_polynomial()]

    def _table(self, entries: list[int], variables: list) -> MLE:
        """Return the table of `entries` modulo `q` over `variables`."""
        table = FieldVector(self.field, len(entries))
        table.set_uint64(array("Q", [c % self.q for c in entries]))
        return MLE(field=self.field, variables=variables, evaluations=table)

    def _commit(self, f: MLE) -> Any:
        """Commit to `f` under the hiding scheme of its size."""
        oracle, _ = self.messages.schemes[f.num_vars].commit(f)
        self.witnesses[oracle] = f
        return oracle

    def iop(self, pad: Any = None) -> IOP:
        """Return a new IOP, zero-knowledge when a pad commitment is given."""
        iop = IOP(domain=self.field, fiat_shamir=True, zero_knowledge=pad)
        iop.register(_Relation_BoundedErrors, _Recomposition())
        iop.register(Relation_PolynomialIdentity, PolynomialIdentityTest(self.messages))
        iop.register(Relation_Lookup, LogUpGKR(self.field, self.messages))
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for scheme in self.messages.schemes.values():
            iop.register(Relation_Eval, BasefoldEval(scheme, rep=REP))
        iop.prover.witnesses.update(self.witnesses)
        return iop

    def holds(self, pad: str = "ideal") -> bool:
        """Prove the relation in zero-knowledge and return the verdict."""
        prover_pad = PADS[pad]()
        # The ideal pad commitment is one object the two parties share.
        verifier_pad = prover_pad if pad == "ideal" else PADS[pad]()
        proof = self.iop(prover_pad).prove(self.statement)
        return self.iop(verifier_pad).verify(self.statement, proof)


@pytest.mark.parametrize("pad", PADS)
def test_encryptions_with_bounded_errors_are_proven_in_zero_knowledge(pad):
    assert _Encryptions().holds(pad)


@pytest.mark.parametrize("pad", PADS)
def test_a_relation_that_fails_in_one_coefficient_is_rejected(pad):
    assert not _Encryptions(shifted=True).holds(pad)


@pytest.mark.parametrize(
    ("error", "bounded"),
    [(-BOUND, True), (BOUND - 1, True), (-BOUND - 1, False), (BOUND, False)],
)
def test_the_bound_on_the_errors_is_exact(error, bounded):
    # The relation holds in every case.
    assert _Encryptions(error=error).holds() == bounded


def test_an_element_that_is_not_the_key_is_rejected():
    # It satisfies the relation, with errors that are not small.
    assert not _Encryptions(any_secret=True).holds()


def test_every_message_is_masked_a_root_or_of_a_hiding_opening():
    encryptions = _Encryptions()
    iop = encryptions.iop(IdealPadCommitment())
    verifier: Any = iop.verifier
    exposed = iop.loop.run_until_complete(
        verifier.exposed_message_space(encryptions.statement)
    ).spaces
    proof = encryptions.iop(IdealPadCommitment()).prove(encryptions.statement)
    own = [label for label in proof.labels if not label.startswith("zk/")]
    # The labels of the same proof in the clear: nothing is added or left out.
    assert own == list(encryptions.iop().prove(encryptions.statement).labels)
    roots = [
        label
        for label in own
        if label not in exposed and not label.startswith("basefold")
    ]
    assert roots == ["polynomial-identity/0/quotient", "logup/1/m4"]


def test_every_commitment_is_opened_by_one_proof():
    # The digits have a claim of the identity and one of the lookup; their
    # commitment hides them through one evaluation proof.
    encryptions = _Encryptions()
    proof = encryptions.iop(IdealPadCommitment()).prove(encryptions.statement)
    openings = [label for label in proof.labels if label.endswith("/answers")]
    assert len(openings) == len(encryptions.messages.schemes) == 3
