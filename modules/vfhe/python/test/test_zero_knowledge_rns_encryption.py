# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Encryptions of zero over an RNS modulus, with one key and one bounded
error for all its primes, proven in zero-knowledge from end to end.

For MLWE samples `(a_j, b_j)` over R_q, ``q = q_1 ... q_k``, the proof shows
integer polynomials `s`, with coefficients in ``[-S, S)``, and `e_j`, in
``[-B, B)``, such that ``a_j s + e_j = b_j`` modulo ``X^N + 1`` and every
`q_i`. The primes are taken in groups; `m_g` is the product of a group.

Everything is over one prime field F_p, `p` much larger than the `m_g`. The
prover also commits to the multiples `l_jg`, in ``[-L, L)``, and proves

    a_jg s + e_j - m_g l_jg = b_jg   modulo X^N + 1, over F_p.

The coefficients of the two sides differ, as integers, by less than
``m_g (N S + 1 + L) + B``. When that is at most `p` the equation holds over
the integers, and so modulo `m_g`. Hence the bounds on all three, which are
lookups of digits, as in the one-prime case.
"""

from __future__ import annotations

from math import prod
from typing import Any

import pytest
from vfhe.arith import MLE, MLE_Variable, Polynomial, PseudoMersenneField, Ring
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
from vfhe.piop.virtual import resolve_table
from vfhe.polycom import (
    BasefoldEval,
    BasefoldMessages,
    FieldFoldableRS,
    InterleavedReedSolomonCommitment,
)
from vfhe.stats import DiscreteGaussian

NOISE = DiscreteGaussian(3.2)

N, LOG_N = 64, 6
SAMPLES = 2
#: Four primes of 45 bits, in two groups of two.
PRIMES, GROUP = 4, 2

#: The key's coefficients are one digit in base `2 S`; the errors and the
#: multiples two digits, in bases `ERROR_BASE` and `MULTIPLE_BASE`.
S = 2
ERROR_BASE, MULTIPLE_BASE = 16, 32
B, L = ERROR_BASE**2 // 2, MULTIPLE_BASE**2 // 2

#: The general code hides through one proof of at most `K0 / 2` queries.
K0, REP = 8, 4

PADS = {
    "ideal": IdealPadCommitment,
    "reed-solomon": lambda: InterleavedReedSolomonCommitment(queries=16),
}


def _bits(value: int, variables: list) -> dict:
    """Return the assignment of the bits of `value` to `variables`."""
    return {v: value >> i & 1 for i, v in enumerate(variables)}


def _check_sizes(p: int, moduli: list[int]) -> None:
    """Raise `ValueError` unless the equation over F_p is the one over the
    integers for every modulus, and the honest multiples fit their bound."""
    if N * S + 2 > L or min(moduli) < B:
        raise ValueError("the bound on the multiples is too small")
    if any(m * (N * S + 1 + L) + B > p for m in moduli):
        raise ValueError("a modulus is too large for the field")


class _Relation_RNSSamples(Relation):
    """The equation over F_p and the three bounds. `oracles` has `s + S` and
    the digits of ``e + B`` and ``l + L``; `b` has the shifts added; and
    `variables` are the coefficients', the samples' and the groups'."""

    name = "rns-samples"
    fields = ("oracles", "a", "b", "moduli", "variables")


class _Recomposition(Protocol):
    """Reduces the relation to one polynomial identity on the recomposed
    values and one lookup per table. No message."""

    reduces_from = _Relation_RNSSamples
    reduces_to = (Relation_PolynomialIdentity, Relation_Lookup)

    async def prove(self, prover, statements):
        return self._claims(prover, statements)

    async def verify(self, verifier, statements):
        return self._claims(verifier, statements)

    def _claims(self, _party: Any, statements: list[Statement]) -> list[Statement]:
        (statement,) = statements
        key, errors, multiples = statement.oracles
        field = statement.b.domain
        x, sample, group = statement.variables

        def recomposed(digits: Any, base: int, fixed: dict) -> VirtualOracle:
            """The numbers of two digits in `digits`, whose last variable
            numbers the digits, at the bits in `fixed`."""
            scale = field(base) + 1
            level = {digits.variables[-1]: field(base) * scale.inverse()}
            return VirtualOracle.partial_evaluation(
                digits, [*x, *sample], {**fixed, **level}, scale
            )

        # One product per group: its multiples, times a constant that is the
        # group's modulus in the group's rows and zero in the others.
        oracles: list = [key, recomposed(errors, ERROR_BASE, {})]
        coefficients: list = [statement.a, 1]
        for g, modulus in enumerate(statement.moduli):
            constants = [field.zero] * (1 << len(group))
            constants[g] = -field(modulus)
            table = MLE(field=field, variables=group, evaluations=constants)
            coefficients.append(TableOracle(table, public=True))
            bits = _bits(g, multiples.variables[len(x) + len(sample) : -1])
            oracles.append(recomposed(multiples, MULTIPLE_BASE, bits))
        bases = (2 * S, ERROR_BASE, MULTIPLE_BASE)
        return [
            self.reduce(
                statements,
                Relation_PolynomialIdentity,
                oracles=tuple(oracles),
                coefficients=tuple(coefficients),
                value=statement.b,
                variables=x,
            ),
            *(
                self.reduce(statements, Relation_Lookup(base), oracles=(table,))
                for base, table in zip(bases, statement.oracles, strict=True)
            ),
        ]


def _negacyclic(a: list[int], b: list[int]) -> list[int]:
    """Return the integer coefficients of `a b` modulo ``X^N + 1``."""
    product = [0] * N
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            if i + j < N:
                product[i + j] += u * v
            else:
                product[i + j - N] -= u * v
    return product


class _RNSEncryptions:
    """Samples of zero under one key, the statement on them and the IOPs that
    prove and verify it.

    `key` and `error` replace one coefficient of the key and of the last
    sample's error, and every `b` is recomputed, so that the relation still
    holds. `shifted` adds one to a residue of the last `b` at that prime
    only. The multiples that then do not exist are the integer quotients, or
    with `wraps` the quotients modulo `p`.
    """

    def __init__(
        self,
        key: int | None = None,
        error: int | None = None,
        shifted: int | None = None,
        wraps: bool = False,
    ):
        ring = Ring(N, prime_size=[45] * PRIMES, split_degree=1)
        self.field: Any = PseudoMersenneField.generate(260, two_adicity=10)
        p, primes = self.field.order, list(ring.primes)
        groups = [primes[i : i + GROUP] for i in range(0, PRIMES, GROUP)]
        moduli = [prod(group) for group in groups]
        _check_sizes(p, moduli)

        scheme = MLWE_Scheme(ring)
        secret = scheme.key_gen(NOISE)
        zero = Polynomial(ring).from_array([0])
        samples = [scheme.sample(zero, secret) for _ in range(SAMPLES)]
        s = self._integers(secret.poly[0], signed=True)
        e = [
            self._integers(scheme.linear_decrypt(sample, secret), signed=True)
            for sample in samples
        ]
        a = [self._integers(sample.get_a_poly(0)) for sample in samples]
        b = [self._integers(sample.get_b_poly()) for sample in samples]
        if key is not None or error is not None:
            s[5] = s[5] if key is None else key
            e[-1][5] = e[-1][5] if error is None else error
            b = [
                [
                    (u + v) % prod(primes)
                    for u, v in zip(_negacyclic(a_j, s), e_j, strict=True)
                ]
                for a_j, e_j in zip(a, e, strict=True)
            ]

        a_rows, b_rows, multiples = [], [], []
        ones = [1] * N
        for group, modulus in zip(groups, moduli, strict=True):
            for j in range(SAMPLES):
                a_j = [c % modulus for c in a[j]]
                b_j = [c % modulus for c in b[j]]
                if shifted is not None and primes[shifted] in group and j == 1:
                    # One modulo this prime, zero modulo the group's others.
                    others = modulus // primes[shifted]
                    unit = others * pow(others, -1, primes[shifted])
                    b_j[5] = (b_j[5] + unit) % modulus
                difference = [
                    u + v - w
                    for u, v, w in zip(_negacyclic(a_j, s), e[j], b_j, strict=True)
                ]
                multiples += [
                    c * pow(modulus, -1, p) % p if wraps else c // modulus
                    for c in difference
                ]
                a_rows += a_j
                # The shifts of s, e and l, moved to the public side.
                b_rows += [
                    c + S * t + B - modulus * L
                    for c, t in zip(b_j, _negacyclic(a_j, ones), strict=True)
                ]

        x = [MLE_Variable(f"x{i}") for i in range(LOG_N)]
        sample, group = [MLE_Variable("sample")], [MLE_Variable("group")]
        tables = [
            self._table([c + S for c in s], x),
            self._digits([c + B for e_j in e for c in e_j], ERROR_BASE, [*x, *sample]),
            self._digits(
                [(c + L) % p for c in multiples], MULTIPLE_BASE, [*x, *sample, *group]
            ),
        ]
        # The three tables, the quotient, and the multiplicities of the two
        # larger lookups; those of the smallest are sent as entries.
        sizes = sorted({*(table.num_vars for table in tables), LOG_N, 4, 5})
        code = FieldFoldableRS(self.field, K0, 4, sizes[-1] + 1 - 3)
        built = BasefoldMessages.from_code(code, sizes, hiding=True)
        self.messages = BasefoldMessages(list(built.schemes.values()), sent=(2,))
        self.witnesses: dict = {}
        for table in tables:
            oracle, _ = self.messages.schemes[table.num_vars].commit(table)
            self.witnesses[oracle] = table
        rows = [*x, *sample, *group]
        self.statement = Statement(
            _Relation_RNSSamples(),
            oracles=tuple(self.witnesses),
            a=TableOracle(self._table(a_rows, rows), public=True),
            b=TableOracle(self._table(b_rows, rows), public=True),
            moduli=tuple(moduli),
            variables=(x, sample, group),
        )

    @staticmethod
    def _integers(element: Any, signed: bool = False) -> list[int]:
        """Return the coefficients of `element` modulo `q`."""
        element = element.copy()
        element.to_coeff()
        return element.get_polynomial(signed=signed)

    def _table(self, entries: list[int], variables: list) -> MLE:
        """Return the table of `entries` modulo `p` over `variables`."""
        return MLE(
            field=self.field,
            variables=variables,
            evaluations=[self.field(c % self.field.order) for c in entries],
        )

    def _digits(self, numbers: list[int], base: int, variables: list) -> MLE:
        """Return the table of the two digits of `numbers`, over `variables`
        and one more. The second is not reduced: it is out of the lookup's
        table when the number is out of its bound."""
        digits = [c % base for c in numbers] + [c // base for c in numbers]
        return self._table(digits, [*variables, MLE_Variable("level")])

    def iop(self, pad: Any = None) -> IOP:
        """Return a new IOP, zero-knowledge when a pad commitment is given."""
        iop = IOP(domain=self.field, fiat_shamir=True, zero_knowledge=pad)
        iop.register(_Relation_RNSSamples, _Recomposition())
        iop.register(Relation_PolynomialIdentity, PolynomialIdentityTest(self.messages))
        iop.register(Relation_Lookup, LogUpGKR(self.field, self.messages))
        iop.register(Relation_Sum, Sumcheck())
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        for scheme in self.messages.schemes.values():
            iop.register(Relation_Eval, BasefoldEval(scheme, rep=REP))
        iop.prover.witnesses.update(self.witnesses)
        return iop

    def holds(self, pad: str = "ideal") -> bool:
        """Prove the statement in zero-knowledge and return the verdict."""
        prover_pad = PADS[pad]()
        # The ideal pad commitment is one object the two parties share.
        verifier_pad = prover_pad if pad == "ideal" else PADS[pad]()
        proof = self.iop(prover_pad).prove(self.statement)
        return self.iop(verifier_pad).verify(self.statement, proof)

    def identity_holds(self) -> bool:
        """Say whether the equation over F_p holds, whatever the bounds."""
        identity, *_ = _Recomposition()._claims(None, [self.statement])
        return Statement(
            Relation_PolynomialIdentity(),
            **{
                **identity.fields,
                "oracles": [
                    TableOracle(resolve_table(oracle, self.witnesses))
                    for oracle in identity.oracles
                ],
            },
        ).check()


@pytest.mark.parametrize("pad", PADS)
def test_encryptions_over_an_rns_modulus_are_proven_in_zero_knowledge(pad):
    encryptions = _RNSEncryptions()
    assert encryptions.identity_holds()
    assert encryptions.holds(pad)


@pytest.mark.parametrize("prime", range(PRIMES))
def test_an_error_that_differs_at_one_prime_is_rejected(prime):
    # At every prime alone the sample has a small error.
    assert not _RNSEncryptions(shifted=prime).holds()


@pytest.mark.parametrize(
    ("error", "bounded"), [(-B, True), (B - 1, True), (-B - 1, False), (B, False)]
)
def test_the_bound_on_the_errors_is_exact(error, bounded):
    encryptions = _RNSEncryptions(error=error)
    assert encryptions.identity_holds()
    assert encryptions.holds() == bounded


@pytest.mark.parametrize(
    ("key", "bounded"), [(-S, True), (S - 1, True), (-S - 1, False), (S, False)]
)
def test_the_bound_on_the_key_is_exact(key, bounded):
    encryptions = _RNSEncryptions(key=key)
    assert encryptions.identity_holds()
    assert encryptions.holds() == bounded


def test_multiples_taken_modulo_the_field_are_rejected():
    # They give the equation over F_p for a relation that is false: only
    # their bound tells.
    encryptions = _RNSEncryptions(shifted=0, wraps=True)
    assert encryptions.identity_holds()
    assert not encryptions.holds()


def test_a_modulus_too_large_for_the_field_is_refused():
    p = PseudoMersenneField.generate(260, two_adicity=10).order
    largest = (p - B) // (N * S + 1 + L)
    _check_sizes(p, [largest])
    with pytest.raises(ValueError, match="too large for the field"):
        _check_sizes(p, [largest + 1])


def test_every_commitment_is_opened_by_one_proof():
    encryptions = _RNSEncryptions()
    proof = encryptions.iop(IdealPadCommitment()).prove(encryptions.statement)
    openings = [label for label in proof.labels if label.endswith("/answers")]
    assert len(openings) == len(encryptions.messages.schemes)
