# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Proofs with openings as bytes: the opening answers of Basefold and
BatchFold (`LayerAnswers`, under its own tag) and of the pad commitment.

A proof read from bytes verifies as the one written does: one claim and a
batch over a field and over a ring, a hiding scheme with its salts,
BatchFold, and a zero-knowledge run on a committed pad. A proof with one
byte changed is refused or rejected. A ring opening verifies in a fresh
process whose base holds the primes at other indices, against a commitment
that process computes itself. The size estimate `proof_bits` is compared
with the bytes of a proof.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
from typing import Any

import pytest
from vfhe.arith import (
    MLE,
    Field,
    FieldVector,
    MLE_Variable,
    Polynomial,
    PseudoMersenneField,
    Ring,
)
from vfhe.arith.codec.field import element_size
from vfhe.crypto import DIGEST_LEN
from vfhe.piop import (
    IOP,
    OracleKind,
    Proof,
    Protocol,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
)
from vfhe.piop.codec import MessageWriter, ProofCodec
from vfhe.piop.protocols import Sumcheck, SumcheckProd, VirtualEval
from vfhe.piop.relations import Relation_Sum, Relation_SumProd
from vfhe.polycom import (
    Basefold,
    BasefoldEval,
    BatchFoldEval,
    FieldFoldableRS,
    FoldableRS,
    InterleavedReedSolomonCommitment,
    LayerAnswers,
)
from vfhe.polycom.codec import LayerAnswersCodec
from vfhe.polycom.parameters import _message_bits

DOMAINS = ["extension", "small-prime", "pseudo-mersenne", "ring"]
REP = 4


def _to_bytes(proof: Proof) -> bytes:
    """Return the bytes `ProofCodec` writes for `proof`."""
    stream = io.BytesIO()
    ProofCodec(message_types=[LayerAnswersCodec()]).encode(proof, stream)
    return stream.getvalue()


def _from_bytes(data: bytes, *domains: Any) -> Proof:
    """Return the proof `ProofCodec` reads from the whole of `data`."""
    return ProofCodec(*domains, message_types=[LayerAnswersCodec()]).decode_strict(
        io.BytesIO(data)
    )


def _domain(name: str) -> Any:
    if name == "extension":
        return Field(562949948178433, 2, 5)
    if name == "small-prime":
        return Field(12289, 4, 11)
    if name == "pseudo-mersenne":
        return PseudoMersenneField.generate(260, two_adicity=10)
    return Ring(64, prime_size=[28, 50], split_degree=4)


@pytest.fixture(params=DOMAINS)
def domain(request) -> Any:
    return _domain(request.param)


@pytest.fixture(params=DOMAINS[:3])
def field(request) -> Field:
    return _domain(request.param)


class _Claims(Relation):
    """Evaluation claims, `claims` = ((oracle, point, value), ...)."""

    name = "claims"
    fields = ("claims",)


class _FanOut(Protocol):
    """Reduces `_Claims` to one `Relation_Eval` per claim."""

    reduces_from = _Claims
    reduces_to = (Relation_Eval,)

    def _out(self, statements: list) -> list:
        return [
            self.reduce(statements, Relation_Eval, oracles=(o,), point=p, value=v)
            for s in statements
            for o, p, v in s.claims
        ]

    async def prove(self, prover, statements):
        return self._out(statements)

    async def verify(self, verifier, statements):
        return self._out(statements)


def _table(domain: Any, name: str, num_vars: int) -> MLE:
    """A table of `2^num_vars` entries chosen by `name`, over variables
    named after it."""
    variables = [MLE_Variable(f"{name}{i}") for i in range(num_vars)]
    if isinstance(domain, Field):
        entries = FieldVector(domain, 1 << num_vars)
        entries.sample_random(name.encode())
        return MLE(field=domain, variables=variables, evaluations=entries)
    entries = [domain.random_element() for _ in range(1 << num_vars)]
    return MLE(ring=domain, variables=variables, evaluations=entries)


def _one(domain: Any) -> Any:
    if isinstance(domain, Field):
        return domain.one
    return Polynomial(domain).from_array([1])


def _claim(domain: Any, oracle: Any, f: MLE, seed: str, shift: int = 0) -> tuple:
    """The claim of the value of `f` at a point chosen by `seed`, plus
    `shift` to make it false."""
    if isinstance(domain, Field):
        point = {
            v: domain.random_element(f"{seed}-{i}".encode())
            for i, v in enumerate(f.variables)
        }
    else:
        point = {
            v: Polynomial(domain).from_array([len(seed) + 3 * i + 2])
            for i, v in enumerate(f.variables)
        }
    value = f.evaluate(point, in_place=False).constant()
    for _ in range(shift):
        value = value + _one(domain)
    return (oracle, point, value)


class _Run:
    """A scheme over `domain` with two committed tables, and the statements
    and IOPs of evaluation proofs on them."""

    def __init__(
        self,
        domain: Any,
        hiding: bool = False,
        schedule: list[int] | None = None,
        protocol: type = BasefoldEval,
    ) -> None:
        self.domain = domain
        self.protocol = protocol
        if hiding:
            # The Reed-Solomon instantiation hides for this many queries; one
            # variable of the committed table is the scheme's randomness.
            code = FieldFoldableRS(domain, k0=4, c=4, d=3, instantiation="rs")
        elif isinstance(domain, Field):
            code = FieldFoldableRS(domain, k0=4, c=4, d=2)
        else:
            code = FoldableRS(domain, k0=4, c=4, d=2)
        self.scheme = Basefold(code, schedule, hiding=hiding)
        num_vars = 4
        self.tables = [_table(domain, name, num_vars) for name in ("f", "g")]
        commitments = [self.scheme.commit(f) for f in self.tables]
        self.oracles = [oracle for oracle, _ in commitments]
        self.openings = {o.commitment: opening for o, opening in commitments}

    def statement(self, claims: int = 1, shift: int = 0) -> Statement:
        """A statement of `claims` claims, on the first table then the
        second, at distinct points; the last is false when `shift` is 1."""
        out = [
            _claim(
                self.domain,
                self.oracles[k % 2],
                self.tables[k % 2],
                f"point{k}",
                shift if k == claims - 1 else 0,
            )
            for k in range(claims)
        ]
        return Statement(_Claims(), claims=tuple(out))

    def iop(self, prover: bool = False) -> IOP:
        iop = IOP(domain=self.domain, fiat_shamir=True)
        iop.register(_Claims, _FanOut())
        iop.register(Relation_Eval, self.protocol(self.scheme, rep=REP))
        if prover:
            iop.prover.witnesses.update(self.openings)
        return iop

    def check(self, claims: int, *domains: Any) -> Proof:
        """Prove `claims` claims, and check that the proof read from its
        bytes, with `domains` next to the run's own, is accepted for them
        and rejected for a false claim. Return the proof."""
        proof = self.iop(prover=True).prove(self.statement(claims))
        data = _to_bytes(proof)
        back = _from_bytes(data, self.domain, *domains)
        assert _to_bytes(back) == data
        assert self.iop().verify(self.statement(claims), back)
        assert not self.iop().verify(self.statement(claims, shift=1), back)
        return proof


@pytest.mark.parametrize("claims", [1, 3])
def test_a_basefold_proof_read_from_bytes_verifies(domain, claims):
    """One claim, and three claims on two polynomials in one batched
    opening: the answers travel as `LayerAnswers` and verify after the
    round trip."""
    proof = _Run(domain).check(claims)
    answers = [value for label, value in proof.messages if label.endswith("/answers")]
    assert len(answers) == 1
    layers = answers[0]
    first = layers[0][0] if isinstance(layers[0], tuple) else layers[0]
    assert isinstance(first, LayerAnswers)


def test_a_proof_under_a_layer_schedule_round_trips(domain):
    """Two folds per committed codeword: one layer, whose leaves are fibers
    of four symbols."""
    _Run(domain, schedule=[2]).check(2)


def test_a_hiding_basefold_proof_round_trips(field):
    """A hiding scheme's answers carry the salts of the first layer's
    leaves, and its proof a mask's root and values: all of it reads back."""
    proof = _Run(field, hiding=True).check(1)
    (answers,) = [v for label, v in proof.messages if label.endswith("/answers")]
    assert all(len(layer.salts) == REP * DIGEST_LEN for layer in answers[0])


@pytest.mark.parametrize("claims", [1, 3])
def test_a_batchfold_proof_round_trips(claims):
    """BatchFold over a ring: ring leaves under the commitments' trees, and
    one field vector per prime under each later layer's shared tree. Its
    messages have elements of the ring's residue fields, which the reader
    passes next to the ring."""
    ring = _domain("ring")
    residue_fields = [ring.residue_field(i) for i in range(ring.ell)]
    run = _Run(ring, protocol=BatchFoldEval)
    with pytest.raises(ValueError, match="not among the domains"):
        _from_bytes(_to_bytes(run.iop(prover=True).prove(run.statement(1))), ring)
    proof = run.check(claims, *residue_fields)
    (answers,) = [v for label, v in proof.messages if label.endswith("/answers")]
    assert all(type(word) is list for layer in answers[0] for word in layer.leaves)
    assert all(isinstance(word, FieldVector) for word in answers[1].leaves)


def _sum_statement(field: Field, shift: int = 0) -> Statement:
    """`sum_b f(b) g(b)` for two tables of small integers, plus `shift`."""
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    rows = [[k * 8 + i + 1 for i in range(8)] for k in range(2)]
    oracles = [
        TableOracle(
            MLE(field=field, variables=variables, evaluations=[field(e) for e in row])
        )
        for row in rows
    ]
    total = sum(a * b for a, b in zip(*rows, strict=True))
    return Statement(Relation_SumProd(), oracles=oracles, value=field(total + shift))


def _zero_knowledge_iop(field: Field) -> IOP:
    scheme = InterleavedReedSolomonCommitment(queries=5)
    iop = IOP(domain=field, fiat_shamir=True, zero_knowledge=scheme)
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_SumProd, SumcheckProd())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


def test_a_zero_knowledge_proof_on_a_committed_pad_round_trips(field):
    """The pad commitment's openings are tuples of vectors, salts and a
    multiproof: the proof reads back, and a verifier with a commitment
    scheme of its own accepts it, and rejects it for a false claim."""
    proof = _zero_knowledge_iop(field).prove(_sum_statement(field))
    assert any(label.endswith("/opening") for label in proof.labels)
    data = _to_bytes(proof)
    back = _from_bytes(data, field)
    assert _to_bytes(back) == data
    assert _zero_knowledge_iop(field).verify(_sum_statement(field), back)
    assert not _zero_knowledge_iop(field).verify(_sum_statement(field, 1), back)


def test_a_changed_byte_never_gives_an_accepted_opening(domain):
    """With any one byte of a Basefold proof changed, at positions spread
    over the proof, the bytes are refused, or they read as a proof with
    those very bytes that the verifier rejects, returning False."""
    run = _Run(domain)
    data = _to_bytes(run.iop(prover=True).prove(run.statement(2)))
    step = max(1, len(data) // 120)
    for at in range(0, len(data), step):
        for change in (0x01, 0x80):
            bad = data[:at] + bytes([data[at] ^ change]) + data[at + 1 :]
            try:
                proof = _from_bytes(bad, domain)
            except (ValueError, EOFError):
                continue
            assert _to_bytes(proof) == bad
            assert not run.iop().verify(run.statement(2), proof), at


# --- the bytes of a LayerAnswers --------------------------------------------


def _written(value: Any) -> bytes:
    writer = MessageWriter([LayerAnswersCodec()])
    writer.write(value)
    return bytes(writer.out)


def test_the_bytes_of_layer_answers_are_the_ones_stated():
    """A `LayerAnswers` is its tag, its leaves as a tuple of words, then
    the multiproof and the salts, each behind its number of bytes."""
    field = Field(12289)
    word = FieldVector(field, [1, 2, 3])
    answers = LayerAnswers((word,), bytes(range(64)), bytes(32))
    assert _written(answers) == (
        b"\x40"
        + (b"\x04\x01" + b"\x08\x00\x03" + b"\x01\x00\x02\x00\x03\x00")
        + (b"\x40" + bytes(range(64)))
        + (b"\x20" + bytes(32))
    )
    assert LayerAnswersCodec.tag == 0x40 and LayerAnswersCodec.type is LayerAnswers


def test_a_word_of_a_ring_code_is_a_list_and_nothing_else():
    """A ring word is a list of ring elements, written as the tuple of
    them and read back as a list. Leaves in any other form are refused when
    written: a word given as a tuple, leaves given as a list, a word of
    integers."""
    ring = _domain("ring")
    a, b = ring.random_element(), ring.random_element()
    proof = Proof([("answers", (LayerAnswers(([a, b],), b"", b""),))])
    ((_, (back,)),) = _from_bytes(_to_bytes(proof), ring).messages
    assert type(back.leaves) is tuple and type(back.leaves[0]) is list
    assert back.leaves[0] == [a, b]
    assert back.multiproof == b"" and back.salts == b""
    for leaves in (((a, b),), [[a, b]], ([1, 2],), (b"ab",)):
        with pytest.raises(TypeError, match="tuple of words"):
            answers = LayerAnswers(leaves, b"", b"")  # pyright: ignore[reportArgumentType]
            _to_bytes(Proof([("answers", answers)]))
    with pytest.raises(TypeError, match="are bytes"):
        answers = LayerAnswers(([a],), bytearray(32), b"")  # pyright: ignore[reportArgumentType]
        _to_bytes(Proof([("answers", answers)]))


def test_leaves_that_are_not_words_are_refused_when_read():
    """Bytes under the tag of a `LayerAnswers` whose leaves are an integer,
    or a tuple holding a byte string, are not a proof."""
    header = b"\x02\x18\x01"
    for leaves in (b"\x03\x00", b"\x04\x01\x02\x01x"):
        with pytest.raises(ValueError, match="leaves"):
            _from_bytes(header + b"\x40" + leaves + b"\x00\x00")
    assert _from_bytes(header + b"\x40\x04\x00\x00\x00")


# --- sizes --------------------------------------------------------------------


def _count(message: Any) -> tuple[int, int, int]:
    """The elements, the 32-byte digests and salts outside multiproofs, and
    the multiproof bytes of `message`."""
    if isinstance(message, LayerAnswers):
        elements = sum(len(word) for word in message.leaves)
        return elements, len(message.salts) // DIGEST_LEN, len(message.multiproof)
    if isinstance(message, bytes):
        return 0, len(message) // DIGEST_LEN, 0
    if isinstance(message, tuple | FieldVector):
        if isinstance(message, FieldVector):
            return len(message), 0, 0
        counts = [_count(part) for part in message]
        return tuple(sum(c[i] for c in counts) for i in range(3))  # pyright: ignore[reportReturnType]
    return 1, 0, 0


@pytest.mark.parametrize("claims", [1, 3])
def test_the_size_estimate_counts_what_the_bytes_hold(field, claims):
    """The bytes of an opening against `basefold_parameters`' count of its
    messages: the proof holds the elements and digests the estimate counts,
    each element in whole bytes, plus its multiproofs, and the rest of the
    encoding (the header, tags and counts) is at most 8 bytes a message
    and 64 bytes."""
    run = _Run(field)
    proof = run.iop(prover=True).prove(run.statement(claims))
    elements, digests, multiproof = _count(tuple(v for _, v in proof.messages))
    polynomials = min(claims, 2)
    element_bits = field.order.bit_length() - 1
    estimate = _message_bits(
        element_bits, 8 * DIGEST_LEN, 4, 2, REP, 4, claims, polynomials
    )
    assert elements * element_bits + digests * 8 * DIGEST_LEN == pytest.approx(
        estimate, rel=1e-3
    )
    payload = elements * element_size(field) + digests * DIGEST_LEN + multiproof
    size = len(_to_bytes(proof))
    assert payload < size <= payload + 8 * len(proof) + 64
    assert 8 * size >= estimate + 8 * multiproof


# --- another process ----------------------------------------------------------

_CHILD = textwrap.dedent(
    """
    import json, sys
    from vfhe.arith import MLE, MLE_Variable, Polynomial, Ring
    from vfhe.piop import IOP, Relation_Eval, Statement
    from vfhe.piop.codec import ProofCodec
    from vfhe.polycom.codec import LayerAnswersCodec
    from vfhe.polycom import Basefold, BasefoldEval, FoldableRS

    primes, entries, path = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
    # Rings over other primes first, so that the base of this process holds
    # the proof's primes at other indices than the writer's did.
    Ring(64, prime_size=[30, 31, 33], split_degree=4)
    Ring(64, primes=primes[::-1], prime_size=[p.bit_length() for p in primes[::-1]],
         split_degree=4)
    ring = Ring(64, primes=primes, prime_size=[p.bit_length() for p in primes],
                split_degree=4)
    scheme = Basefold(FoldableRS(ring, k0=4, c=4, d=2))
    variables = [MLE_Variable(f"x{i}") for i in range(4)]
    f = MLE(ring=ring, variables=variables, evaluations=entries)
    oracle, _ = scheme.commit(f)
    point = {v: Polynomial(ring).from_array([i + 2]) for i, v in enumerate(variables)}
    value = f.evaluate(point, in_place=False).constant()

    def verify(shift):
        iop = IOP(domain=ring, fiat_shamir=True)
        iop.register(Relation_Eval, BasefoldEval(scheme, rep=4))
        claimed = value + Polynomial(ring).from_array([shift])
        statement = Statement(Relation_Eval(), oracles=(oracle,), point=point,
                              value=claimed)
        with open(path, "rb") as file:
            proof = ProofCodec(
                ring, message_types=[LayerAnswersCodec()]
            ).decode_strict(file)
            return iop.verify(statement, proof)

    print(json.dumps({"indices": list(ring.prime_indices),
                      "root": oracle.commitment.root.hex(),
                      "true": verify(0), "false": verify(1)}))
    """
)


def test_a_ring_opening_verifies_in_a_process_with_the_primes_at_other_indices(
    tmp_path,
):
    """A Basefold proof over a ring, written to a file, is verified by a
    fresh process that built other rings first, so that its base holds the
    primes at other indices. That process commits to the same table itself
    and finds the same root, accepts the proof for the true value and
    rejects it for another."""
    ring = _domain("ring")
    scheme = Basefold(FoldableRS(ring, k0=4, c=4, d=2))
    variables = [MLE_Variable(f"x{i}") for i in range(4)]
    entries = [7 * i + 1 for i in range(16)]
    f = MLE(ring=ring, variables=variables, evaluations=entries)
    oracle, opening = scheme.commit(f)
    point = {v: Polynomial(ring).from_array([i + 2]) for i, v in enumerate(variables)}
    value = f.evaluate(point, in_place=False).constant()
    iop = IOP(domain=ring, fiat_shamir=True)
    iop.register(Relation_Eval, BasefoldEval(scheme, rep=REP))
    iop.prover.witnesses[oracle.commitment] = opening
    proof = iop.prove(
        Statement(Relation_Eval(), oracles=(oracle,), point=point, value=value)
    )
    path = tmp_path / "proof.vfhe"
    path.write_bytes(_to_bytes(proof))
    # The child picks its own engine: under an emulator it runs on the bare CPU.
    env = {k: v for k, v in os.environ.items() if k != "VFHE_ENGINE"}
    out = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            _CHILD,
            json.dumps(ring.primes),
            json.dumps(entries),
            str(path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    got = json.loads(out.stdout)
    assert got["indices"] != list(ring.prime_indices)
    assert got["root"] == oracle.commitment.root.hex()
    assert got["true"] is True
    assert got["false"] is False
