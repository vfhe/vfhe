# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `basefold_parameters`.

It reproduces the parameter estimator of [CCCFGS26] (k0 = 2^8, n0 = 2^10 and
its repetition counts, for 11 to 24 variables over 180- and 260-bit fields
and over R_q with full-field twists); what it returns is what the library
reports on the code and the protocol built from it -- the code's
`relative_distance`, `BasefoldEval.soundness_error` at most 2^-lambda, and
one query fewer above it -- and satisfies the soundness theorem's
conditions; batching costs; a field too small for the target raises; and
`proof_bits` counts the messages of a real opening."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
from vfhe.arith import (
    MLE,
    Field,
    FieldElement,
    FieldVector,
    MLE_Variable,
    Polynomial,
    PseudoMersenneField,
    Ring,
    RNSRing,
)
from vfhe.crypto import DIGEST_LEN
from vfhe.piop import IOP, Protocol, Relation, Relation_Eval, Statement
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    FieldFoldableRS,
    FoldableRS,
    LayerAnswers,
    basefold_messages,
    basefold_parameters,
)
from vfhe.polycom import parameters as parameters_module
from vfhe.polycom.basefold import basefold_soundness_error
from vfhe.polycom.parameters import (
    _expected_multiproof_digests,
    _message_bits,
    _proof_bits,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# The estimator's repetitions for 11 to 24 variables, at lambda = 128 and
# log2|F| = 180 and 260; it picks k0 = 2^8 and n0 = 2^10 for all of them.
_ESTIMATOR = {
    180: [316, 319, 321, 324, 326, 329, 332, 334, 337, 340, 343, 346, 349, 352],
    260: [314, 315, 317, 319, 320, 322, 324, 326, 327, 329, 331, 333, 335, 336],
}


def _ring_180() -> RNSRing:
    """R_q with one 45-bit prime and split degree 4: residue fields of 180
    bits."""
    return Ring(64, prime_size=[45], split_degree=4)


def _field_180() -> Field:
    """`F_(p^4)` for a 45-bit p, a residue field of `_ring_180`."""
    return _ring_180().residue_field(0)


def _pmf_260() -> Field:
    return PseudoMersenneField.generate(260, two_adicity=10)


_DOMAINS: dict[str, Callable[[], Field | RNSRing]] = {
    "f180": _field_180,
    "pmf260": _pmf_260,
    "ring": _ring_180,
}

#: What `soundness_error` is asked about; it reads none of it.
_STATEMENT = Statement(Relation_Eval(), point={}, value=0)


@pytest.mark.parametrize(
    ("name", "bits", "twist_field"),
    [("f180", 180, None), ("pmf260", 260, None), ("ring", 180, "field")],
)
def test_the_estimator_of_cccfgs26_is_reproduced(name, bits, twist_field):
    domain = _DOMAINS[name]()
    for num_vars, rep in zip(range(11, 25), _ESTIMATOR[bits], strict=True):
        p = basefold_parameters(domain, num_vars, twist_field=twist_field)
        assert (p.k0, p.n0, p.d, p.rep) == (256, 1024, num_vars - 8, rep)
        assert p.num_vars == num_vars and p.schedule == (1,) * p.d


# (domain, twist_field): fields with whole-field and prime-subfield twists,
# and R_q with each, the ring's default being the prime.
_CASES = [
    ("f180", None),
    ("f180", "prime"),
    ("pmf260", None),
    ("ring", None),
    ("ring", "field"),
]


@pytest.mark.parametrize(("name", "twist_field"), _CASES)
def test_the_choice_meets_the_library_bounds(name, twist_field):
    domain = _DOMAINS[name]()
    security = 128
    p = basefold_parameters(domain, 10, security, twist_field=twist_field)
    options = {} if twist_field is None else {"twist_field": twist_field}
    if isinstance(domain, Field):
        code = FieldFoldableRS(domain, p.k0, p.c, p.d, **options)
    else:
        code = FoldableRS(domain, p.k0, p.c, p.d, **options)
    assert code.relative_distance(security) == p.distance
    protocol = BasefoldEval(Basefold(code, list(p.schedule)), rep=p.rep)
    error = protocol.soundness_error(_STATEMENT, protocol.domain, p.gamma, p.delta)
    assert error == p.soundness_error <= 2.0**-security
    fewer = basefold_soundness_error(
        domain.exceptional_set_size, p.d, 10, p.rep - 1, p.gamma, p.delta
    )
    assert fewer > 2.0**-security
    # The theorem's conditions, with delta just below their supremum.
    johnson = lambda x: 1 - math.sqrt(1 - x * (1 - p.gamma))  # noqa: E731
    assert p.delta <= johnson(johnson(p.distance))
    assert 3 * p.delta - p.d * p.gamma <= p.distance * (1 + 1e-12)
    assert p.rep < p.n0


def test_prime_subfield_twists_cost_queries():
    field = _field_180()
    whole = basefold_parameters(field, 16)
    prime = basefold_parameters(field, 16, twist_field="prime")
    assert prime.distance < whole.distance and prime.rep > whole.rep


def test_batching_terms_are_charged():
    field = _field_180()
    single = basefold_parameters(field, 14)
    bundle = basefold_parameters(field, 14, claims=4, polynomials=2)
    assert bundle.soundness_error <= 2.0**-128
    assert bundle.proof_bits > single.proof_bits
    code = FieldFoldableRS(field, bundle.k0, bundle.c, bundle.d)
    protocol = BasefoldEval(Basefold(code), rep=bundle.rep)
    error = protocol.soundness_error(
        _STATEMENT, field, bundle.gamma, bundle.delta, claims=4, polynomials=2
    )
    assert error == bundle.soundness_error
    with pytest.raises(ValueError, match="polynomial"):
        basefold_parameters(field, 14, claims=1, polynomials=2)


def test_a_field_too_small_for_the_target_raises():
    field = Field(562949948178433, 2, 5)  # 100 bits
    with pytest.raises(ValueError, match="no basefold parameters"):
        basefold_parameters(field, 12, 128)
    p = basefold_parameters(field, 12, 64)
    assert p.soundness_error <= 2.0**-64 and p.rep < p.n0
    with pytest.raises(ValueError, match="num_vars"):
        basefold_parameters(field, 0)
    with pytest.raises(ValueError, match="c must be a power of two"):
        basefold_parameters(field, 12, 64, inverse_rates=(2, 3))
    with pytest.raises(ValueError, match="twist_field"):
        basefold_parameters(field, 12, 64, twist_field="extension")


def _count(message) -> tuple[int, int, int]:
    """(elements, digests, multiproof digests) in one prover message. The
    digests are the roots and the salts; the multiproofs' are apart."""
    if isinstance(message, (FieldElement, Polynomial)):
        return 1, 0, 0
    if isinstance(message, bytes):
        assert len(message) == DIGEST_LEN
        return 0, 1, 0
    if isinstance(message, LayerAnswers):
        # The salts of a hiding scheme's leaves are digest-sized; a plain
        # scheme's answers have none.
        return (
            _count(message.leaves)[0],
            len(message.salts) // DIGEST_LEN,
            len(message.multiproof) // DIGEST_LEN,
        )
    if isinstance(message, MLE):
        return len(message.table), 0, 0
    counts = [_count(part) for part in message]
    return (
        sum(c[0] for c in counts),
        sum(c[1] for c in counts),
        sum(c[2] for c in counts),
    )


def _separate_path_digests(n0: int, d: int, rep: int, trees: int) -> int:
    """The digests of one authentication path per query in every tree of an
    opening: what its multiproofs hold at most."""
    log_n0 = n0.bit_length() - 1
    return rep * (trees * (log_n0 + d - 1) + (d - 1) * log_n0 + (d - 1) * (d - 2) // 2)


@pytest.mark.parametrize(("depth", "queries"), [(1, 1), (6, 5), (10, 40), (12, 300)])
def test_expected_multiproof_digests_is_the_mean_over_uniform_positions(depth, queries):
    import random

    from vfhe.crypto import Merkle

    rng = random.Random(depth * 1000 + queries)  # noqa: S311 - test data
    runs = 400
    mean = (
        sum(
            Merkle.multiproof_length(
                depth, [rng.randrange(1 << depth) for _ in range(queries)]
            )
            for _ in range(runs)
        )
        / runs
    )
    expected = _expected_multiproof_digests(depth, queries)
    assert expected <= queries * depth
    assert mean == pytest.approx(expected, rel=0.05, abs=0.2)


class _Claims(Relation):
    """A bundle of evaluation claims, `claims` = ((oracle, point, value), ...);
    `_FanOut` turns it into one `Relation_Eval` per claim."""

    name = "claims"
    fields = ("claims",)

    def check(self, statement):
        return False


class _FanOut(Protocol):
    reduces_from = _Claims
    reduces_to = (Relation_Eval,)

    def _out(self, statements):
        return [
            self.reduce(statements, Relation_Eval, oracles=(o,), point=p, value=v)
            for s in statements
            for o, p, v in s.claims
        ]

    async def prove(self, prover, statements):
        return self._out(statements)

    async def verify(self, verifier, statements):
        return self._out(statements)


@pytest.mark.parametrize("kind", ["field", "ring"])
@pytest.mark.parametrize("bundle", [False, True])
def test_proof_bits_counts_the_messages_of_an_opening(kind, bundle):
    """One claim, or three claims at distinct points on two polynomials: the
    elements and digests of the argument string, against the count."""
    k0, c, d, rep, num_vars = 4, 4, 3, 5, 5
    variables = [MLE_Variable(f"x{i}") for i in range(num_vars)]
    names = (b"f", b"g")
    domain: Field | RNSRing
    if kind == "field":
        domain = field = _field_180()
        scheme = Basefold(FieldFoldableRS(field, k0, c, d))
        element_bits = math.log2(field.order)
        tables = [FieldVector(field, 1 << num_vars) for _ in names]
        for table, name in zip(tables, names, strict=True):
            table.sample_random(name)
        fs = [MLE(field=field, variables=variables, evaluations=t) for t in tables]
    else:
        domain = ring = Ring(64, prime_size=[30, 28], split_degree=4)
        scheme = Basefold(FoldableRS(ring, k0, c, d))
        element_bits = ring.N * sum(math.log2(p) for p in ring.primes)
        fs = [
            MLE(
                ring=ring,
                variables=variables,
                evaluations=[ring.random_element() for _ in range(1 << num_vars)],
            )
            for _ in names
        ]

    def point_at(seed: bytes) -> dict:
        if isinstance(domain, Field):
            return {
                v: domain.random_element(seed + bytes([i]))
                for i, v in enumerate(variables)
            }
        return {v: domain.random_exceptional() for v in variables}

    oracles = [scheme.commit(f)[0] for f in fs]

    def claim(which: int, seed: bytes) -> tuple:
        point = point_at(seed)
        value = fs[which].evaluate(point, in_place=False).constant()
        return (oracles[which], point, value)

    if bundle:
        claims = [claim(0, b"z"), claim(1, b"y"), claim(0, b"x")]
    else:
        claims = [claim(0, b"z")]
    iop = IOP(domain=domain, fiat_shamir=True)
    iop.register(_Claims, _FanOut())
    iop.register(Relation_Eval, BasefoldEval(scheme, rep=rep))
    proof = iop.prove(Statement(_Claims(), claims=tuple(claims)))
    elements, digests, multiproof = _count([message for _, message in proof.messages])
    polynomials = 2 if bundle else 1
    expected = _message_bits(
        element_bits, 8 * DIGEST_LEN, k0, d, rep, num_vars, len(claims), polynomials
    )
    assert elements * element_bits + digests * 8 * DIGEST_LEN == pytest.approx(expected)
    assert 0 < multiproof <= _separate_path_digests(c * k0, d, rep, polynomials)


def _hiding_extra_bits(element_bits: float, rep: int, polynomials: int) -> float:
    """Return the bits a hiding scheme's opening adds to that of its
    combination: the mask's root and value, the combination's value, and a
    salt per opened first-layer leaf of the mask and of each polynomial."""
    return 2 * element_bits + 8 * DIGEST_LEN * (1 + rep * (polynomials + 1))


@pytest.mark.parametrize("bundle", [False, True])
def test_proof_bits_counts_the_messages_of_a_hiding_opening(bundle):
    """One claim, or three claims at distinct points on two polynomials, on
    a hiding scheme over the general code, whose code has one variable more
    than the polynomials: the elements and digests of the argument string.
    For one claim the count is also that of an opening of the polynomial
    and the mask, plus the hiding messages."""
    k0, c, d, rep, num_vars = 8, 4, 3, 4, 5
    field = _field_180()
    scheme = Basefold(FieldFoldableRS(field, k0, c, d), hiding=True)
    variables = [MLE_Variable(f"x{i}") for i in range(num_vars)]
    fs = []
    for seed in (b"f", b"g"):
        table = FieldVector(field, 1 << num_vars)
        table.sample_random(seed)
        fs.append(MLE(field=field, variables=variables, evaluations=table))
    oracles = [scheme.commit(f)[0] for f in fs]

    def claim(which: int, seed: bytes) -> tuple:
        point = {
            v: field.random_element(seed + bytes([i])) for i, v in enumerate(variables)
        }
        return (
            oracles[which],
            point,
            fs[which].evaluate(point, in_place=False).constant(),
        )

    if bundle:
        claims = [claim(0, b"z"), claim(1, b"y"), claim(0, b"x")]
    else:
        claims = [claim(0, b"z")]
    iop = IOP(domain=field, fiat_shamir=True)
    iop.register(_Claims, _FanOut())
    iop.register(Relation_Eval, BasefoldEval(scheme, rep=rep))
    proof = iop.prove(Statement(_Claims(), claims=tuple(claims)))
    elements, digests, multiproof = _count([message for _, message in proof.messages])
    element_bits = math.log2(field.order)
    polynomials = 2 if bundle else 1
    counted = elements * element_bits + digests * 8 * DIGEST_LEN
    expected = _message_bits(
        element_bits,
        8 * DIGEST_LEN,
        k0,
        d,
        rep,
        num_vars,
        len(claims),
        polynomials,
        hiding=True,
    )
    assert counted == pytest.approx(expected)
    assert 0 < multiproof <= _separate_path_digests(c * k0, d, rep, polynomials + 1)
    if not bundle:
        with_mask = _message_bits(
            element_bits, 8 * DIGEST_LEN, k0, d, rep, num_vars + 1, 1, 2
        )
        assert counted == pytest.approx(
            with_mask + _hiding_extra_bits(element_bits, rep, 1)
        )


@pytest.mark.parametrize("num_vars", [12, 16])
def test_hiding_parameters_meet_the_library_bounds(num_vars):
    field = _pmf_260()
    security = 128
    p = basefold_parameters(field, num_vars, security, hiding=True)
    assert p.hiding and p.num_vars == num_vars
    # The code has one more variable, the encoding randomness, and a proof
    # opens at most `k0 / 2` columns.
    assert p.d + p.k0.bit_length() - 1 == num_vars + 1
    assert 2 * p.rep <= p.k0 <= 1024 and p.rep < p.n0
    code = FieldFoldableRS(field, p.k0, p.c, p.d)
    assert code.relative_distance(security) == p.distance
    scheme = Basefold(code, list(p.schedule), hiding=True)
    protocol = BasefoldEval(scheme, rep=p.rep)
    error = protocol.soundness_error(_STATEMENT, field, p.gamma, p.delta)
    assert error == p.soundness_error <= 2.0**-security
    element_bits = math.log2(field.order)
    opening = _proof_bits(
        element_bits, 8 * DIGEST_LEN, p.k0, p.n0, p.d, p.rep, num_vars + 1, 1, 2
    )
    assert p.proof_bits == opening + _hiding_extra_bits(element_bits, p.rep, 1)
    # The parameters without hiding are those of the search up to k0 = 256.
    plain = basefold_parameters(field, num_vars, security)
    assert not plain.hiding and plain.num_vars == num_vars
    assert plain == basefold_parameters(field, num_vars, security, max_k0=256)
    assert plain.proof_bits < p.proof_bits


def test_hiding_batching_terms_count_the_mask():
    # At 140 bits over a 180-bit field the 1/|A| terms of the bound are
    # visible in floating point.
    field, security = _field_180(), 140
    bundle = basefold_parameters(
        field, 14, security, claims=4, polynomials=2, hiding=True
    )
    assert bundle.soundness_error <= 2.0**-security
    code = FieldFoldableRS(field, bundle.k0, bundle.c, bundle.d)
    protocol = BasefoldEval(Basefold(code, hiding=True), rep=bundle.rep)
    error = protocol.soundness_error(
        _STATEMENT, field, bundle.gamma, bundle.delta, claims=4, polynomials=2
    )
    assert error == bundle.soundness_error

    def bound(polynomials: int) -> float:
        """Return the bound over the code's variables for `polynomials`."""
        return basefold_soundness_error(
            field.exceptional_set_size,
            bundle.d,
            15,
            bundle.rep,
            bundle.gamma,
            bundle.delta,
            4,
            polynomials,
        )

    # The terms of a bundle of three polynomials, the mask included.
    assert error == bound(3) != bound(2)


def test_hiding_parameters_respect_max_k0():
    field = _pmf_260()
    p = basefold_parameters(field, 16, 64, hiding=True, max_k0=512)
    assert p.k0 <= 512 and 2 * p.rep <= p.k0
    # At 128 bits a proof needs more than 256 queries, so k0 > 512.
    with pytest.raises(ValueError, match="k0 >= 2 rep and k0 <= 512 for hiding"):
        basefold_parameters(field, 16, 128, hiding=True, max_k0=512)


def test_hiding_parameters_raise_where_no_code_holds_the_queries():
    field = _pmf_260()
    # Eight variables give codes of k0 <= 256, too few columns for the
    # queries at 128 bits; the plain scheme has parameters there.
    assert not basefold_parameters(field, 8).hiding
    with pytest.raises(ValueError, match="k0 >= 2 rep and k0 <= 1024 for hiding"):
        basefold_parameters(field, 8, hiding=True)
    with pytest.raises(ValueError, match="need a field"):
        basefold_parameters(_ring_180(), 12, 100, hiding=True)


def _pmf_208() -> Field:
    return PseudoMersenneField.generate(208, two_adicity=8)


def test_messages_commit_the_sizes_with_parameters_and_send_the_rest():
    field = _pmf_208()
    messages, evals = basefold_messages(field, [3, 9, 6, 8], 128)
    assert sorted(messages.schemes) == [8, 9]
    assert messages.sent == {3, 6}
    assert [e.scheme for e in evals] == [messages.schemes[8], messages.schemes[9]]
    for n, protocol in zip([8, 9], evals, strict=True):
        chosen = basefold_parameters(field, n, 128)
        code = protocol.scheme.code
        assert (code.k0, code.c, code.d) == (chosen.k0, chosen.c, chosen.d)
        assert protocol.rep == chosen.rep
        assert protocol.scheme.schedule == list(chosen.schedule)


def test_hiding_messages_have_the_hiding_parameters():
    field = _pmf_260()
    messages, evals = basefold_messages(field, [4, 12], 128, hiding=True)
    assert messages.sent == {4}
    (protocol,) = evals
    chosen = basefold_parameters(field, 12, 128, hiding=True)
    scheme = messages.schemes[12]
    assert protocol.scheme is scheme and scheme.hiding
    assert (scheme.code.k0, scheme.code.d) == (chosen.k0, chosen.d)
    assert protocol.rep == chosen.rep


def test_messages_over_the_ring_use_the_ring_code():
    ring = _ring_180()
    messages, evals = basefold_messages(ring, [9], 100)
    assert isinstance(messages.schemes[9].code, FoldableRS)
    assert evals[0].rep == basefold_parameters(ring, 9, 100).rep


def test_messages_raise_when_no_size_has_parameters():
    with pytest.raises(ValueError, match="no basefold parameters"):
        basefold_messages(_pmf_208(), [3, 6], 128)


def test_messages_raise_on_a_size_without_parameters_above_one_with(monkeypatch):
    real = parameters_module.basefold_parameters

    def missing_ten(domain, num_vars, *args, **kwargs):
        if num_vars == 10:
            raise ValueError("no basefold parameters for 10")
        return real(domain, num_vars, *args, **kwargs)

    monkeypatch.setattr(parameters_module, "basefold_parameters", missing_ten)
    with pytest.raises(ValueError, match="for 10"):
        basefold_messages(_pmf_208(), [9, 10], 128)
