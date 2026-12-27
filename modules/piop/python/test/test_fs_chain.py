# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `FiatShamirChain`, the Fiat-Shamir hash chain used without an
IOP: the chain against its definition, what a challenge depends on (seed,
messages, labels, order), the kinds of challenge, agreement with the
challenges of a Fiat-Shamir IOP run, query positions from a bit-string
challenge, and a sumcheck written by hand and made non-interactive."""

from __future__ import annotations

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
)
from vfhe.crypto import hash_bytes
from vfhe.piop import IOP, FiatShamirChain, Statement, TableOracle, element_digest
from vfhe.piop.fs import expand_bytes
from vfhe.piop.protocols import Sumcheck
from vfhe.piop.relations import Relation_Sum
from vfhe.polycom import query_positions

# A 50-bit prime; x^2 - 5 is irreducible over it.
_PRIME = 562949948178433
SEED = bytes(range(32))


def _make_field(kind: str):
    if kind == "prime":
        return Field(_PRIME)
    if kind == "extension":
        return Field(_PRIME, 2, 5)
    return PseudoMersenneField.generate(260, two_adicity=8)


@pytest.fixture(params=["prime", "extension", "pseudo_mersenne"])
def field(request):
    return _make_field(request.param)


def _ring():
    return Ring(1024, prime_size=[49], split_degree=4)


def _draw_all(chain: FiatShamirChain, field) -> list[bytes]:
    """One challenge of each kind, as digests, then the final state."""
    return [
        element_digest(chain.challenge("r", field)),
        element_digest(chain.challenges("s", field, 2)),
        chain.challenge_bits("bits"),
        chain.state,
    ]


def _messages(field) -> dict:
    """One message of each kind a protocol sends, with a second value of
    the same kind that differs from it."""
    ring = _ring()
    return {
        "bytes": (b"message", b"messagf"),
        "empty bytes": (b"", b"\x00"),
        "integer": (5, -5),
        "string": ("a", "b"),
        "field element": (FieldElement(field, 7), FieldElement(field, 8)),
        "field vector": (FieldVector(field, [1, 2, 3]), FieldVector(field, [1, 2, 4])),
        "ring element": (
            ring.random_exceptional(seed=b"one"),
            ring.random_exceptional(seed=b"two"),
        ),
        "list": (
            [FieldElement(field, 1), b"x", FieldVector(field, [1, 2])],
            [FieldElement(field, 1), b"x", FieldVector(field, [1, 3])],
        ),
        "nested list": ([[1, 2], [3]], [[1], [2, 3]]),
    }


def test_chain_follows_its_definition(field):
    """The state and the three kinds of challenge equal the values computed
    from the definition with `hash_bytes` alone."""
    message = FieldVector(field, [3, 1, 4])
    chain = FiatShamirChain(SEED)
    state = hash_bytes(b"seed" + SEED)
    assert chain.state == state

    chain.absorb("m", message)
    state = hash_bytes(state + hash_bytes(b"m") + element_digest(message))
    assert chain.state == state

    r = chain.challenge("r", field)
    expected = field.random_exceptional(seed=hash_bytes(state + b"challenge" + b"r"))
    assert r == expected
    state = hash_bytes(state + hash_bytes(b"r") + element_digest(expected))
    assert chain.state == state

    bits = chain.challenge_bits("q", 100)
    expected = expand_bytes(hash_bytes(state + b"bits" + b"q"), 13)
    assert bits == expected
    state = hash_bytes(state + hash_bytes(b"q") + element_digest(expected))
    assert chain.state == state

    pair = chain.challenges("t", field, 2)
    for i, value in enumerate(pair):
        label = f"t/{i}".encode()
        expected = field.random_exceptional(
            seed=hash_bytes(state + b"challenge" + label)
        )
        assert value == expected
        state = hash_bytes(state + hash_bytes(label) + element_digest(expected))
    assert chain.state == state


def test_same_calls_give_the_same_challenges(field):
    """Two chains from one seed that make the same calls draw the same
    challenges and end in the same state."""
    runs = []
    for _ in range(2):
        chain = FiatShamirChain(SEED)
        chain.absorb("m", FieldVector(field, [1, 2, 3]))
        runs.append(_draw_all(chain, field))
    assert runs[0] == runs[1]


def test_seed_changes_every_challenge(field):
    """Two seeds that differ in one bit give different challenges of every
    kind, with no message absorbed."""
    other = bytes([SEED[0] ^ 1]) + SEED[1:]
    first = _draw_all(FiatShamirChain(SEED), field)
    second = _draw_all(FiatShamirChain(other), field)
    assert all(a != b for a, b in zip(first, second, strict=True))


def test_every_absorbed_message_changes_every_later_challenge(field):
    """For each kind of message, replacing the message by another of the
    same kind changes each challenge drawn after it, also when other
    messages and challenges come in between."""
    for kind, (message, changed) in _messages(field).items():
        runs = []
        for value in (message, changed):
            chain = FiatShamirChain(SEED)
            chain.absorb("first", value)
            chain.challenge("between", field)
            chain.absorb("second", b"unchanged")
            runs.append(_draw_all(chain, field))
        assert all(a != b for a, b in zip(*runs, strict=True)), kind


def test_challenge_before_a_message_does_not_depend_on_it(field):
    """A challenge depends only on what precedes it: a message absorbed
    after the challenge leaves it unchanged."""
    drawn = []
    for later in (b"one", b"two"):
        chain = FiatShamirChain(SEED)
        chain.absorb("m", b"message")
        drawn.append(chain.challenge("r", field))
        chain.absorb("later", later)
    assert drawn[0] == drawn[1]


def test_labels_separate(field):
    """The same message under two labels, and the same challenge under two
    labels, give different values; a challenge and a bit string under one
    label are derived apart."""
    by_label = []
    for label in ("a", "b"):
        chain = FiatShamirChain(SEED)
        chain.absorb(label, b"message")
        by_label.append(_draw_all(chain, field))
    assert all(a != b for a, b in zip(*by_label, strict=True))

    first, second = FiatShamirChain(SEED), FiatShamirChain(SEED)
    assert first.challenge("a", field) != second.challenge("b", field)
    first, second = FiatShamirChain(SEED), FiatShamirChain(SEED)
    assert first.challenge_bits("a") != second.challenge_bits("b")

    # The byte field with 256 elements would make the two kinds comparable;
    # their seeds are compared instead.
    state = FiatShamirChain(SEED).state
    assert hash_bytes(state + b"challenge" + b"a") != hash_bytes(state + b"bits" + b"a")


def test_two_challenges_in_a_row_differ(field):
    """Challenges drawn one after the other under one label differ, since
    each is absorbed before the next is drawn."""
    chain = FiatShamirChain(SEED)
    assert chain.challenge("r", field) != chain.challenge("r", field)
    assert chain.challenge_bits("b") != chain.challenge_bits("b")
    several = chain.challenges("s", field, 4)
    assert len({element_digest(value) for value in several}) == 4


def test_order_of_messages_matters(field):
    """Two messages absorbed in the other order, each under its own label,
    give different challenges."""
    runs = []
    for order in (("a", "b"), ("b", "a")):
        chain = FiatShamirChain(SEED)
        for label in order:
            chain.absorb(label, label.encode())
        runs.append(_draw_all(chain, field))
    assert all(a != b for a, b in zip(*runs, strict=True))


def test_message_boundaries_matter():
    """A list absorbed as one message differs from its entries absorbed one
    by one, and a label is not confused with the message next to it."""
    whole, parts, shifted = (FiatShamirChain(SEED) for _ in range(3))
    whole.absorb("m", [b"ab", b"c"])
    parts.absorb("m", b"ab")
    parts.absorb("m", b"c")
    shifted.absorb("m", [b"a", b"bc"])
    assert len({whole.state, parts.state, shifted.state}) == 3

    first, second = FiatShamirChain(SEED), FiatShamirChain(SEED)
    first.absorb("ab", "c")
    second.absorb("a", "bc")
    assert first.state != second.state


def test_challenge_is_an_element_of_its_domain(field):
    """A challenge in a field is an element of that field, and one in a
    ring is the ring's seeded exceptional element, in each case absorbed."""
    chain = FiatShamirChain(SEED)
    r = chain.challenge("r", field)
    assert r.field == field
    assert r == r * field.one

    ring = _ring()
    before = chain.state
    c = chain.challenge("c", ring)
    assert isinstance(c, Polynomial)
    assert c == ring.random_exceptional(seed=hash_bytes(before + b"challenge" + b"c"))
    assert chain.state == hash_bytes(before + hash_bytes(b"c") + element_digest(c))


def test_challenge_bits_length_and_bounds():
    """A bit string has ceil(bits / 8) bytes, a longer one drawn in the
    same state extends a shorter one, and fewer than one bit is refused."""
    for bits, length in ((1, 1), (8, 1), (9, 2), (256, 32), (257, 33), (1000, 125)):
        assert len(FiatShamirChain(SEED).challenge_bits("b", bits)) == length
    short = FiatShamirChain(SEED).challenge_bits("b", 64)
    assert FiatShamirChain(SEED).challenge_bits("b", 512)[:8] == short
    assert len(FiatShamirChain(SEED).challenge_bits("b")) == 32
    for bits in (0, -8):
        with pytest.raises(ValueError, match="at least 1"):
            FiatShamirChain(SEED).challenge_bits("b", bits)


def test_no_challenges_leave_the_chain_unchanged(field):
    """Drawing zero challenges returns an empty list and does not move the
    state."""
    chain = FiatShamirChain(SEED)
    before = chain.state
    assert chain.challenges("s", field, 0) == []
    assert chain.state == before


def test_message_without_a_digest_is_refused():
    """A message that `element_digest` does not take raises TypeError and
    leaves the state as it was."""
    chain = FiatShamirChain(SEED)
    before = chain.state
    with pytest.raises(TypeError):
        chain.absorb("m", object())
    with pytest.raises(TypeError):
        chain.absorb("m", [b"fine", 1.5])
    assert chain.state == before


def test_seed_that_is_not_bytes_is_refused():
    """A seed must be bytes: an integer, a string or a statement that was
    not digested raises TypeError."""
    for seed in (32, "seed", [b"seed"], None):
        with pytest.raises(TypeError, match="seed must be bytes"):
            FiatShamirChain(seed)  # pyright: ignore[reportArgumentType]
    assert FiatShamirChain(bytearray(SEED)).state == FiatShamirChain(SEED).state


def _replay(iop: IOP, domains: dict) -> FiatShamirChain:
    """Feed the entries of a finished Fiat-Shamir run of `iop` to a chain,
    drawing each challenge from the chain and comparing it with the one the
    run recorded. `domains` gives the domain of a challenge that was not
    drawn in the IOP's."""
    transcript = iop.transcript
    chain = FiatShamirChain(transcript.seed)
    challenges = 0
    for label in transcript.order:
        recorded = transcript.entries[label].result()
        if label not in transcript.derived:
            chain.absorb(label, recorded)
        elif isinstance(recorded, bytes):
            assert chain.challenge_bits(label, 8 * len(recorded)) == recorded
            challenges += 1
        else:
            domain = domains.get(label, iop.domain)
            assert chain.challenge(label, domain) == recorded
            challenges += 1
    assert challenges
    assert chain.state == transcript.state()
    return chain


def test_chain_draws_the_challenges_of_a_fiat_shamir_iop_run():
    """A chain given the seed and the entries of a Fiat-Shamir sumcheck run
    draws the challenges that run recorded and ends in its state."""
    ring = _ring()
    v = [MLE_Variable("x0"), MLE_Variable("x1"), MLE_Variable("x2")]
    evaluations = [1, 2, 3, 4, 5, 6, 7, 8]
    f = MLE(ring=ring, variables=v, evaluations=evaluations)
    iop = IOP(domain=ring, fiat_shamir=True)
    iop.register(Relation_Sum, Sumcheck())
    assert iop.run(Statement(Relation_Sum(), oracles=[TableOracle(f)], value=36))
    assert len(iop.transcript.derived) >= 3
    _replay(iop, {})


def test_chain_draws_each_kind_of_challenge_as_the_fiat_shamir_verifier(field):
    """Messages written to the transcript of a Fiat-Shamir IOP and
    challenges drawn from its verifier (in the IOP's ring, in a field, and
    bit strings of two lengths) are the ones a chain draws from the same
    seed."""
    ring = _ring()
    iop = IOP(domain=ring, fiat_shamir=True)
    iop.transcript.bind(SEED)
    verifier, wait = iop.verifier, iop.loop.run_until_complete
    iop.transcript.write("m0", FieldVector(field, [1, 2, 3]))
    wait(verifier.challenge("r0"))
    wait(verifier.challenge("r1", field))
    iop.transcript.write("m1", [b"bytes", 5])
    wait(verifier.challenge_bits("q0", 100))
    wait(verifier.challenge_bits("q1"))
    wait(verifier.challenge("r2", field))
    _replay(iop, {"r1": field, "r2": field})


def test_query_positions_from_a_bit_string_challenge():
    """Positions expanded from a bit-string challenge by `query_positions`
    are distinct and in range, both parties derive the same ones, and they
    are the positions of that challenge's bytes as a seed. Another message
    before the challenge gives other positions."""
    span, shift, rep = 1 << 10, 0, 16

    def positions(message: bytes) -> tuple[tuple[int, ...], bytes]:
        chain = FiatShamirChain(SEED)
        chain.absorb("commitment", message)
        seed = chain.challenge_bits("queries")
        return query_positions(seed, span, shift, rep), seed

    prover, seed = positions(b"root")
    verifier, _ = positions(b"root")
    assert prover == verifier == query_positions(seed, span, shift, rep)
    assert len(set(prover)) == rep
    assert all(0 <= position < span for position in prover)
    assert positions(b"other root")[0] != prover


# A sumcheck written by hand: the prover claims the sum of a public table of
# 2^n field elements, the table of a multilinear polynomial f. In round i it
# sends g_i(0) and g_i(1), with g_i the sum over the remaining variables;
# the verifier checks g_i(0) + g_i(1) against the running claim, draws r_i
# and moves the claim to g_i(r_i). At the end the claim must be f(r).


def _fold(table: list, r) -> list:
    """Fix the first variable of a multilinear table to `r`."""
    half = len(table) // 2
    return [table[j] + r * (table[half + j] - table[j]) for j in range(half)]


def _sum(values: list, field):
    total = field.zero
    for value in values:
        total = total + value
    return total


def _sumcheck_chain(field, table: list, claim) -> FiatShamirChain:
    """The chain both parties start from: its seed digests the field, the
    table and the claimed sum."""
    statement = [field.digest(), FieldVector(field, table), claim]
    return FiatShamirChain(element_digest(statement))


def _sumcheck_prove(field, table: list, claim) -> list:
    chain = _sumcheck_chain(field, table, claim)
    proof = []
    i = 0
    while len(table) > 1:
        half = len(table) // 2
        message = [_sum(table[:half], field), _sum(table[half:], field)]
        proof.append(message)
        chain.absorb(f"g{i}", message)
        table = _fold(table, chain.challenge(f"r{i}", field))
        i += 1
    return proof


def _sumcheck_verify(field, table: list, claim, proof: list) -> bool:
    chain = _sumcheck_chain(field, table, claim)
    if len(proof) != len(table).bit_length() - 1:
        return False
    for i, message in enumerate(proof):
        if len(message) != 2 or any(value.field != field for value in message):
            return False
        at_zero, at_one = message
        if at_zero + at_one != claim:
            return False
        chain.absorb(f"g{i}", message)
        r = chain.challenge(f"r{i}", field)
        claim = at_zero + r * (at_one - at_zero)
        table = _fold(table, r)
    return table[0] == claim


def _sumcheck_instance(field, num_vars: int = 3):
    table = [FieldElement(field, 3 * j * j + 1) for j in range(1 << num_vars)]
    return table, _sum(table, field)


def test_hand_written_sumcheck_accepts_an_honest_proof(field):
    """The non-interactive sumcheck built on the chain accepts the honest
    proof of a true sum, and proving twice gives the same proof."""
    table, total = _sumcheck_instance(field)
    proof = _sumcheck_prove(field, table, total)
    assert len(proof) == 3
    assert _sumcheck_verify(field, table, total, proof)
    again = _sumcheck_prove(field, table, total)
    assert element_digest(again) == element_digest(proof)


def test_hand_written_sumcheck_rejects_a_tampered_proof(field):
    """Changing any one value of the proof makes the verifier reject, also
    when the change keeps that round's sum: the next challenge moves."""
    table, total = _sumcheck_instance(field)
    proof = _sumcheck_prove(field, table, total)
    one = field.one
    for i in range(len(proof)):
        for position in range(2):
            tampered = [list(message) for message in proof]
            tampered[i][position] = tampered[i][position] + one
            assert not _sumcheck_verify(field, table, total, tampered)
        shifted = [list(message) for message in proof]
        shifted[i] = [shifted[i][0] + one, shifted[i][1] - one]
        assert not _sumcheck_verify(field, table, total, shifted)
    assert not _sumcheck_verify(field, table, total, proof[:-1])


def test_hand_written_sumcheck_rejects_a_false_sum(field):
    """A prover that follows the protocol on a false sum is rejected, and a
    proof of the true sum does not verify for another table or sum: the
    seed binds the statement."""
    table, total = _sumcheck_instance(field)
    wrong = total + field.one
    assert not _sumcheck_verify(
        field, table, wrong, _sumcheck_prove(field, table, wrong)
    )
    proof = _sumcheck_prove(field, table, total)
    assert not _sumcheck_verify(field, table, wrong, proof)
    other = [*table[:-2], table[-2] + field.one, table[-1] - field.one]
    assert _sum(other, field) == total
    assert not _sumcheck_verify(field, other, total, proof)


def test_hand_written_sumcheck_challenges_depend_on_the_statement(field):
    """Two true statements with the same sum and the same first message
    already differ in their first challenge."""
    table, total = _sumcheck_instance(field)
    # Moving weight inside each half keeps both g_0(0) and g_0(1).
    other = list(table)
    other[0], other[1] = other[0] + field.one, other[1] - field.one
    first_message = [_sum(table[:4], field), _sum(table[4:], field)]
    assert first_message == [_sum(other[:4], field), _sum(other[4:], field)]
    challenges = []
    for instance in (table, other):
        chain = _sumcheck_chain(field, instance, total)
        chain.absorb("g0", first_message)
        challenges.append(chain.challenge("r0", field))
    assert challenges[0] != challenges[1]
