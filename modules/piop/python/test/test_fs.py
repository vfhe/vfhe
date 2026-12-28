# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Fiat-Shamir layer: the transcript's chained prefix hash and
its caches, the element-digest walker, deterministic challenge derivation
(ring and seeded-stub domains), root-statement and registry binding, the
protocol and parameter digests the registry is built from, and end-to-end FS
sumcheck / sumcheckprod runs — two FS runs of the same statement must
produce byte-identical transcripts.
"""

import pytest
from vfhe.arith import (
    MLE,
    Field,
    MLE_Variable,
    Polynomial,
    PseudoMersenneField,
    Ring,
    RNSRing,
)
from vfhe.crypto import hash_bytes
from vfhe.piop import (
    IOP,
    FS_Verifier,
    IdealPadCommitment,
    OracleKind,
    OracleMessages,
    Proof,
    Relation_Eval,
    Statement,
    TableOracle,
    element_digest,
)
from vfhe.piop.fs import expand_bytes
from vfhe.piop.protocols import (
    Lookup,
    RangeDecomposition,
    Sumcheck,
    SumcheckProd,
    VirtualEval,
)
from vfhe.piop.relations import (
    Relation_Range,
    Relation_Sum,
    Relation_SumProd,
)
from vfhe.polycom import Basefold, BasefoldEval, BasefoldMessages, FieldFoldableRS


def _ring() -> RNSRing:
    return Ring(1024, prime_size=[49], split_degree=4)


def _dense_sum_statement(ring: RNSRing, evaluations: list) -> Statement:
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = MLE(ring=ring, variables=v, evaluations=evaluations)
    total = sum(evaluations)
    return Statement(Relation_Sum(), oracles=[TableOracle(f)], value=total)


def _fs_sum_iop(ring: RNSRing) -> IOP:
    iop = IOP(domain=ring, fiat_shamir=True)
    iop.register(Relation_Sum, Sumcheck())
    return iop


def _transcript_digests(iop: IOP) -> list:
    t = iop.transcript
    return [(label, element_digest(t.entries[label].result())) for label in t.order]


def test_transcript_state_chaining_and_caches():
    iop = IOP()
    t = iop.transcript
    t.bind(b"seed")
    with pytest.raises(IndexError):
        t.state(1)  # nothing written yet
    empty = t.state()
    t.write("a", 5)
    s1 = t.state()
    assert t.state(1) == s1 and t.state(0) == empty  # prefixes are lookups
    t.write("b", b"msg")
    s2 = t.state()
    assert s2 != s1 and t.state(1) == s1  # chain extends, cache stable
    assert len(t.digests) == 2  # per-entry digest vector
    with pytest.raises(RuntimeError):
        t.bind(b"late")  # the chain has started; the seed is fixed


def test_transcript_seed_changes_states():
    def state_after(seed: bytes) -> bytes:
        iop = IOP()
        iop.transcript.bind(seed)
        iop.transcript.write("a", 1)
        return iop.transcript.state()

    assert state_after(b"one") != state_after(b"two")


def test_element_digest_walker():
    # Primitives are domain-separated and deterministic.
    assert element_digest(5) == element_digest(5)
    assert element_digest(5) != element_digest(b"\x05")
    assert element_digest("x") != element_digest(b"x")
    assert element_digest(None) != element_digest(0)
    assert element_digest((1, 2)) != element_digest((2, 1))
    # Statements digest over relation + canonical fields.
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = MLE(variables=v, evaluations=[1, 2, 3, 4])
    s1 = Statement(Relation_Sum(), oracles=[TableOracle(f)], value=10)
    s2 = Statement(Relation_Sum(), oracles=[TableOracle(f)], value=10)
    s3 = Statement(Relation_Sum(), oracles=[TableOracle(f)], value=11)
    assert element_digest(s1) == element_digest(s2)
    assert element_digest(s1) != element_digest(s3)
    # Ring-backed tables digest through Polynomial.get_hash.
    ring = _ring()
    g = MLE(ring=ring, variables=v, evaluations=[1, 2, 3, 4])
    h = MLE(ring=ring, variables=v, evaluations=[1, 2, 3, 5])
    assert element_digest(g) == element_digest(g)
    assert element_digest(g) != element_digest(h)
    with pytest.raises(TypeError):
        element_digest(object())


def test_seeded_ring_challenges_are_deterministic():
    ring = _ring()
    a = ring.random_exceptional(seed=b"seed")
    b = ring.random_exceptional(seed=b"seed")
    c = ring.random_exceptional(seed=b"other")
    assert a == b
    assert a != c


def test_expand_bytes():
    assert expand_bytes(b"s", 100) == expand_bytes(b"s", 100)
    assert len(expand_bytes(b"s", 100)) == 100
    assert expand_bytes(b"s", 32) == expand_bytes(b"s", 100)[:32]


def test_fs_sumcheck_deterministic_transcripts():
    ring = _ring()
    runs = []
    for _ in range(2):
        iop = _fs_sum_iop(ring)
        assert isinstance(iop.verifier, FS_Verifier)
        assert iop.run(_dense_sum_statement(ring, [1, 2, 3, 4]))
        runs.append(_transcript_digests(iop))
    assert runs[0] == runs[1]  # fully deterministic, byte-identical


def test_fs_sumcheck_rejects_false_claim():
    ring = _ring()
    iop = _fs_sum_iop(ring)
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = MLE(ring=ring, variables=v, evaluations=[1, 2, 3, 4])
    assert not iop.run(Statement(Relation_Sum(), oracles=[TableOracle(f)], value=11))


def test_fs_challenges_bind_the_statement():
    # Two true statements with the SAME claimed value but different oracles:
    # the chain seed differs, so the first challenge already differs.
    ring = _ring()
    r0 = []
    for evaluations in ([1, 2, 3, 4], [2, 2, 3, 3]):  # both sum to 10
        iop = _fs_sum_iop(ring)
        assert iop.run(_dense_sum_statement(ring, evaluations))
        r0.append(element_digest(iop.transcript.entries["sumcheck/r0"].result()))
    assert r0[0] != r0[1]


def test_fs_sumcheckprod():
    ring = _ring()
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    runs = []
    for _ in range(2):
        f = MLE(ring=ring, variables=v, evaluations=[1, 2, 3, 4])
        g = MLE(ring=ring, variables=v, evaluations=[2, 2, 3, 3])
        iop = IOP(domain=ring, fiat_shamir=True)
        iop.register(Relation_SumProd, SumcheckProd())
        assert iop.run(
            Statement(
                Relation_SumProd(), oracles=[TableOracle(f), TableOracle(g)], value=27
            )
        )
        runs.append(_transcript_digests(iop))
    assert runs[0] == runs[1]


class _SeededDomain:
    """Interactive-and-FS-capable stub: integers derived from seeds."""

    def random_exceptional(self, seed: bytes | None = None) -> int:
        if seed is None:
            raise AssertionError("FS runs must not sample")
        return int.from_bytes(seed[:8], "little")


def test_fs_domain_hook_and_plain_tables():
    # The FS verifier draws through the domain's seeded sampler, and the FS
    # path works over plain (ring-less) tables too.
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = MLE(variables=v, evaluations=[1, 2, 3, 4])
    iop = IOP(domain=_SeededDomain(), fiat_shamir=True)
    iop.register(Relation_Sum, Sumcheck())
    assert iop.run(Statement(Relation_Sum(), oracles=[TableOracle(f)], value=10))


def test_proof_holds_only_prover_messages():
    ring = _ring()
    iop = _fs_sum_iop(ring)
    proof = iop.prove(_dense_sum_statement(ring, [1, 2, 3, 4]))
    # The challenges are recomputable, so they are not carried.
    assert proof.labels == ("sumcheck/g0", "sumcheck/g1")
    assert set(iop.transcript.derived) == {"sumcheck/r0", "sumcheck/r1"}
    assert len(proof) == 2


def test_prove_then_verify_accepts():
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    proof = _fs_sum_iop(ring).prove(statement)
    # A separate IOP, no prover, no witnesses: only the statement + proof.
    assert _fs_sum_iop(ring).verify(statement, proof)


def test_verify_rejects_tampered_message():
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    proof = _fs_sum_iop(ring).prove(statement)
    (label, (g0, g1)), rest = proof.messages[0], proof.messages[1:]
    # Round 0 still sums correctly (g0 + g1 unchanged) but the split moves,
    # so every later challenge changes and the run no longer closes.
    one = Polynomial(ring).from_array([1])
    tampered = Proof([(label, (g0 + one, g1 - one)), *rest])
    assert not _fs_sum_iop(ring).verify(statement, tampered)


def test_verify_rejects_wrong_statement():
    ring = _ring()
    proof = _fs_sum_iop(ring).prove(_dense_sum_statement(ring, [1, 2, 3, 4]))
    other = _dense_sum_statement(ring, [2, 2, 3, 3])  # also sums to 10
    assert not _fs_sum_iop(ring).verify(other, proof)


def test_verify_rejects_malformed_proofs():
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    proof = _fs_sum_iop(ring).prove(statement)
    truncated = Proof(proof.messages[:1])
    assert not _fs_sum_iop(ring).verify(statement, truncated)  # runs out
    reordered = Proof(proof.messages[::-1])
    assert not _fs_sum_iop(ring).verify(statement, reordered)  # out of turn
    padded = Proof([*proof.messages, ("sumcheck/g2", (0, 0))])
    assert not _fs_sum_iop(ring).verify(statement, padded)  # trailing message


def test_prove_verify_require_fiat_shamir():
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    interactive = IOP(domain=ring)
    interactive.register(Relation_Sum, Sumcheck())
    with pytest.raises(RuntimeError):
        interactive.prove(statement)
    with pytest.raises(RuntimeError):
        interactive.verify(statement, Proof(()))


def test_proof_matches_the_interactive_transcript():
    # prove() and run() are the same execution; the proof is just the part
    # of that transcript the verifier cannot recompute.
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    proof = _fs_sum_iop(ring).prove(statement)
    iop = _fs_sum_iop(ring)
    assert iop.run(statement)
    assert Proof.of(iop.transcript).labels == proof.labels
    assert Proof.of(iop.transcript).digest() == proof.digest()


def test_prove_then_verify_sumcheckprod():
    ring = _ring()
    v = [MLE_Variable("x0"), MLE_Variable("x1")]

    def statement() -> Statement:
        f = MLE(ring=ring, variables=v, evaluations=[1, 2, 3, 4])
        g = MLE(ring=ring, variables=v, evaluations=[2, 2, 3, 3])
        return Statement(
            Relation_SumProd(), oracles=[TableOracle(f), TableOracle(g)], value=27
        )

    def iop() -> IOP:
        one = IOP(domain=ring, fiat_shamir=True)
        one.register(Relation_SumProd, SumcheckProd())
        return one

    proof = iop().prove(statement())
    assert iop().verify(statement(), proof)


def test_solo_prover_cannot_read():
    # A prove half that tried to receive a message would hang forever with
    # no counterparty; the transcript refuses instead.
    ring = _ring()

    class _ReadingSumcheck(Sumcheck):
        async def prove(self, prover, statements):
            assert prover.iop is not None
            await prover.iop.transcript.read("nobody/will/write/this")
            return await super().prove(prover, statements)

    iop = IOP(domain=ring, fiat_shamir=True)
    iop.register(Relation_Sum, _ReadingSumcheck())
    with pytest.raises(RuntimeError, match="no counterparty"):
        iop.prove(_dense_sum_statement(ring, [1, 2, 3, 4]))


def test_fs_challenge_bits_deterministic():
    def draw() -> bytes:
        iop = IOP(domain=_SeededDomain(), fiat_shamir=True)
        iop.transcript.bind(b"root")
        return iop.loop.run_until_complete(iop.verifier.challenge_bits("queries", 128))

    one, two = draw(), draw()
    assert one == two and len(one) == 16


# --- the registry: the verifier's configuration ------------------------------


def _pmf_field() -> PseudoMersenneField:
    return PseudoMersenneField.generate(260, two_adicity=8)


def _range(field, ring, **kw) -> RangeDecomposition:
    kw = {"m": 2, "alphabet": 256, "kappa": 2, "chunks": 2, **kw}
    return RangeDecomposition(field, ring=ring, **kw)


def _scheme(field, **kw) -> Basefold:
    return Basefold(FieldFoldableRS(field, k0=4, c=4, d=2, **kw))


def test_registry_digest_binds_the_configuration():
    ring, field = _ring(), _pmf_field()
    scheme = _scheme(field)

    def registry(kappa=2, rep=4, domain=ring, reverse=False) -> IOP:
        iop = IOP(domain=domain, fiat_shamir=True)
        entries = [
            (Relation_Sum, Sumcheck()),
            (Relation_Range, _range(field, ring, kappa=kappa)),
            (Relation_Eval, BasefoldEval(scheme, rep=rep)),
        ]
        for relation, protocol in entries[::-1] if reverse else entries:
            iop.register(relation, protocol)
        return iop

    base = registry().registry_digest()
    assert len(base) == 32
    assert registry().registry_digest() == base
    assert registry(reverse=True).registry_digest() == base
    assert registry(kappa=3).registry_digest() != base
    assert registry(rep=5).registry_digest() != base
    other_ring = Ring(2048, prime_size=[49], split_degree=4)
    assert registry(domain=other_ring).registry_digest() != base
    # A domain without a digest method of its own is accepted.
    plain = IOP(domain=_SeededDomain(), fiat_shamir=True)
    plain.register(Relation_Sum, Sumcheck())
    assert plain.registry_digest() == plain.registry_digest()


def test_fs_challenges_bind_the_registry():
    # The same statement under two registries that differ only in a
    # protocol the run never uses: the chain seed differs, so the first
    # challenge already differs and a proof made under one registry does
    # not verify under the other.
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])

    def wider(ring: RNSRing) -> IOP:
        iop = _fs_sum_iop(ring)
        iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        return iop

    r0 = []
    for make in (_fs_sum_iop, wider):
        iop = make(ring)
        assert iop.run(statement)
        r0.append(element_digest(iop.transcript.entries["sumcheck/r0"].result()))
    assert r0[0] != r0[1]
    proof = _fs_sum_iop(ring).prove(statement)
    assert _fs_sum_iop(ring).verify(statement, proof)
    assert not wider(ring).verify(statement, proof)


def test_protocol_digest_covers_parameters():
    ring, field = _ring(), _pmf_field()
    other_field = Field((1 << 61) - 1, 2, w=3)
    other_ring = Ring(2048, prime_size=[49], split_degree=4)
    scheme = _scheme(field)
    messages = BasefoldMessages([scheme])

    # Each parameter of the range decomposition in turn.
    base = _range(field, ring).digest()
    assert _range(field, ring).digest() == base
    for kw in (
        {"field": other_field},
        {"m": 3},
        {"alphabet": 512},
        {"kappa": 3},
        {"ring": other_ring},
        {"chunks": 4},
        {"messages": messages},
    ):
        args = {"field": field, "ring": ring, **kw}
        assert _range(args.pop("field"), args.pop("ring"), **args).digest() != base

    # The lookup: its field and the way its tables travel.
    base = Lookup(field).digest()
    assert Lookup(field, messages=OracleMessages()).digest() == base
    assert Lookup(other_field).digest() != base
    assert Lookup(field, messages=messages).digest() != base

    # The evaluation protocol: its scheme and repetition count.
    base = BasefoldEval(scheme, rep=4).digest()
    assert BasefoldEval(_scheme(field), rep=4).digest() == base
    assert BasefoldEval(scheme, rep=5).digest() != base
    assert BasefoldEval(_scheme(field, seed=b"other"), rep=4).digest() != base

    # A protocol without parameters is its class.
    assert Sumcheck().digest() == Sumcheck().digest()
    assert Sumcheck().digest() != SumcheckProd().digest()

    # The scheme: its code and its layer schedule.
    code = FieldFoldableRS(field, k0=4, c=4, d=2)
    assert Basefold(code).digest() == Basefold(code, schedule=[1, 1]).digest()
    assert Basefold(code).digest() != Basefold(code, schedule=[2]).digest()

    # The code: each public parameter in turn.
    base = code.digest()
    assert FieldFoldableRS(field, k0=4, c=4, d=2).digest() == base
    varied = [
        FieldFoldableRS(other_field, k0=4, c=4, d=2),
        FieldFoldableRS(field, k0=8, c=4, d=2),
        FieldFoldableRS(field, k0=4, c=8, d=2),
        FieldFoldableRS(field, k0=4, c=4, d=3),
        FieldFoldableRS(field, k0=4, c=4, d=2, seed=b"other"),
        FieldFoldableRS(field, k0=4, c=4, d=2, twist_field="prime"),
    ]
    assert all(other.digest() != base for other in varied)

    # The ring: N, the primes and the splitting degree.
    base = Ring(1024, prime_size=[49], split_degree=4).digest()
    assert ring.digest() == base
    assert Ring(2048, prime_size=[49], split_degree=4).digest() != base
    assert Ring(1024, prime_size=[50], split_degree=4).digest() != base
    assert Ring(1024, prime_size=[49, 49], split_degree=4).digest() != base
    assert Ring(1024, prime_size=[49], split_degree=2).digest() != base

    # The field: the prime, the degree and w.
    p = (1 << 61) - 31
    base = Field(p, 2, w=7).digest()
    assert Field(p, 2, w=7).digest() == base
    assert Field((1 << 49) - 139, 2, w=7).digest() != base
    assert Field(p, 4, w=7).digest() != base
    assert Field(p, 2, w=28).digest() != base


# --- the bytes behind a challenge (docs/HASHING.md) --------------------------


def _chain(*parts: bytes) -> bytes:
    """`chain(p_1, ..., p_k)` of docs/HASHING.md, from `hash_bytes` alone."""
    state = hash_bytes(b"vfhe.chain")
    for part in parts:
        state = hash_bytes(state + part)
    return state


def _expanded(seed: bytes, nbytes: int) -> bytes:
    blocks = [hash_bytes(seed + i.to_bytes(8, "little")) for i in range(nbytes)]
    return b"".join(blocks)[:nbytes]


def _check_documented_chain(iop: IOP, statement: Statement, domain) -> set:
    """Recompute the seed, every chain state and every challenge of the
    finished run of `iop` from the formulas of docs/HASHING.md, with every
    challenge in `domain`. Returns the kinds of challenges met."""
    t = iop.transcript
    assert t.seed == _chain(element_digest(statement), iop.registry_digest())
    state = hash_bytes(b"seed" + t.seed)
    assert t.state(0) == state
    kinds = set()
    for i, label in enumerate(t.order):
        value = t.entries[label].result()
        if label in t.derived:
            tag = b"bits" if isinstance(value, bytes) else b"challenge"
            seed = hash_bytes(state + tag + label.encode())
            if tag == b"bits":
                assert value == _expanded(seed, len(value))
            else:
                assert value == domain.random_exceptional(seed=seed)
            kinds.add(tag)
        state = hash_bytes(state + hash_bytes(label.encode()) + element_digest(value))
        assert t.state(i + 1) == state
    return kinds


def test_chain_and_challenges_follow_the_documented_formulas():
    """Every chain state and challenge of a sumcheck over a ring, plain and
    zero-knowledge over a field, and of a Basefold opening is the documented
    hash of what precedes it."""
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    iop = _fs_sum_iop(ring)
    iop.prove(statement)
    assert _check_documented_chain(iop, statement, ring) == {b"challenge"}

    field = Field((1 << 61) - 1, 2, w=3)
    v = [MLE_Variable("x0"), MLE_Variable("x1")]
    f = MLE(field=field, variables=v, evaluations=[1, 2, 3, 4])
    statement = Statement(
        Relation_Sum(), oracles=[TableOracle(f, public=True)], value=field(10)
    )
    iop = IOP(domain=field, fiat_shamir=True, zero_knowledge=IdealPadCommitment())
    iop.register(Relation_Sum, Sumcheck())
    iop.prove(statement)
    assert iop.transcript.order[0] == "zk/pad"
    assert _check_documented_chain(iop, statement, field) == {b"challenge"}

    scheme = _scheme(field)
    f = MLE(field=field, num_vars=4, evaluations=list(range(16)))
    oracle, opening = scheme.commit(f)
    point = {x: field(i + 2) for i, x in enumerate(f.variables)}
    value = f.evaluate(dict(point), in_place=False).constant()
    statement = Statement(Relation_Eval(), oracles=(oracle,), point=point, value=value)
    iop = IOP(domain=field, fiat_shamir=True)
    iop.register(Relation_Eval, BasefoldEval(scheme, rep=4))
    iop.prover.witnesses[oracle.commitment] = opening
    iop.prove(statement)
    kinds = _check_documented_chain(iop, statement, field)
    assert kinds == {b"challenge", b"bits"}


def test_registry_digest_follows_the_documented_formula():
    """The registry digest is the chain of the domain, the pad commitment and
    the sorted digests of the registered protocols."""
    ring = _ring()
    pad = IdealPadCommitment()
    iop = IOP(domain=ring, fiat_shamir=True, zero_knowledge=pad)
    entries = []
    for relation, protocol, kind in (
        (Relation_Sum, Sumcheck(), None),
        (Relation_SumProd, SumcheckProd(), None),
        (Relation_Eval, VirtualEval(), OracleKind.virtual),
    ):
        iop.register(relation, protocol, kind=kind)
        kind_digest = element_digest(None if kind is None else kind.value)
        entries.append(_chain(element_digest(relation), kind_digest, protocol.digest()))
    expected = _chain(b"registry", ring.digest(), pad.digest(), *sorted(entries))
    assert iop.registry_digest() == expected


def test_a_challenge_changes_with_all_that_precedes_it():
    """The challenge differs when the seed, an earlier message, its label, the
    order of two messages, an earlier challenge's label or the challenge's own
    label changes, and is the same when none of them does."""
    ring = _ring()

    def challenge(seed=b"seed", messages=(("a", 1), ("b", 2)), first="r", label="s"):
        iop = IOP(domain=ring, fiat_shamir=True)
        iop.transcript.bind(seed)
        for name, value in messages:
            iop.transcript.write(name, value)
        iop.loop.run_until_complete(iop.verifier.challenge(first))
        drawn = iop.loop.run_until_complete(iop.verifier.challenge(label))
        return element_digest(drawn)

    drawn = [
        challenge(),
        challenge(seed=b"other"),
        challenge(messages=(("a", 1), ("b", 3))),
        challenge(messages=(("a", 1), ("c", 2))),
        challenge(messages=(("b", 2), ("a", 1))),
        challenge(messages=(("a", 1),)),
        challenge(first="q"),
        challenge(label="t"),
    ]
    assert len(set(drawn)) == len(drawn)
    assert challenge() == drawn[0]


def test_a_context_in_the_seed_ties_the_proof_to_it():
    """A seed set by the caller over a context, the statement and the registry
    is kept by the runners; the proof verifies under that context only, and
    not for another statement."""
    ring = _ring()
    statement = _dense_sum_statement(ring, [1, 2, 3, 4])
    other = _dense_sum_statement(ring, [2, 2, 3, 3])  # also sums to 10

    def iop_in(context: bytes, claim: Statement) -> IOP:
        iop = _fs_sum_iop(ring)
        parts = [element_digest(context), element_digest(claim)]
        iop.transcript.bind(_chain(*parts, iop.registry_digest()))
        return iop

    proof = iop_in(b"A", statement).prove(statement)
    assert iop_in(b"A", statement).verify(statement, proof)
    assert not iop_in(b"B", statement).verify(statement, proof)
    assert not iop_in(b"A", other).verify(other, proof)
    assert not _fs_sum_iop(ring).verify(statement, proof)
