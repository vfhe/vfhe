# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Proofs as bytes: `ProofCodec`, the format of `vfhe.piop.codec`, and the
sizes it gives.

Every kind of value round-trips, with the bytes of small values pinned
against the format's tables. A proof read from bytes verifies as the one
written does, for sumcheck proofs over each kind of domain, with products,
with tables sent as oracle messages, and zero-knowledge; in a fresh process
whose ring base holds the primes at other indices too. Bytes that the
writer does not produce are refused with `ValueError` or `EOFError`: cut,
extended and changed proofs, every second encoding of a value, counts that
announce more than there is.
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
from _vfhe_proto.vfhe.piop.io.v1 import io_pb2 as pb
from vfhe.arith import (
    MLE,
    Field,
    FieldVector,
    MLE_Variable,
    Polynomial,
    Ring,
    RNSRing,
)
from vfhe.arith import repr as Repr
from vfhe.arith.codec import FieldCodec, RingCodec
from vfhe.piop import (
    IOP,
    IdealPadCommitment,
    OracleKind,
    Proof,
    Relation_Eval,
    Statement,
    TableOracle,
)
from vfhe.piop.codec import (
    HEADER_GROUP,
    MAX_DEPTH,
    MessageReader,
    MessageTypeCodec,
    MessageWriter,
    ProofCodec,
)
from vfhe.piop.protocols import Lookup, Sumcheck, SumcheckProd, VirtualEval
from vfhe.piop.relations import Relation_Lookup, Relation_Sum, Relation_SumProd

DOMAINS = [
    "ring",
    "small-ring",
    "pmf",
    "pmf-extension",
    "prime",
    "extension",
    "small-prime",
]


def _to_bytes(proof: Proof) -> bytes:
    """Return the bytes `ProofCodec` writes for `proof`."""
    stream = io.BytesIO()
    ProofCodec().encode(proof, stream)
    return stream.getvalue()


def _from_bytes(data: bytes, *domains: Any) -> Proof:
    """Return the proof `ProofCodec` reads from the whole of `data`."""
    return ProofCodec(*domains).decode_strict(io.BytesIO(data))


def _domain(name: str) -> Any:
    """A domain by name: a ring whose rows fill their words and one whose
    rows end in padding bits, a pseudo-Mersenne field, the quadratic
    extension of another, a prime field of a 61-bit prime, an extension of a
    50-bit prime, and an extension of a prime below 2^14, whose vectors hold
    16-bit words."""
    if name == "ring":
        return Ring(64, prime_size=[28, 50], split_degree=4)
    if name == "small-ring":
        return Ring(16, prime_size=[14, 31, 45], split_degree=1)
    if name == "pmf":
        return Field(2**255 - 19)
    if name == "pmf-extension":
        return Field(2**100 - 29360127, 2)
    if name == "prime":
        return Field((1 << 61) - 1)
    if name == "extension":
        return Field(562949948178433, 2, 5)
    return Field(12289, 4, 11)


@pytest.fixture(params=DOMAINS)
def domain(request) -> Any:
    return _domain(request.param)


@pytest.fixture(params=DOMAINS[2:])
def field(request) -> Field:
    return _domain(request.param)


def _element(domain: Any, seed: int) -> Any:
    """An element of `domain` chosen by `seed`, with every coordinate set."""
    if isinstance(domain, Field):
        return domain.random_element(f"element-{seed}".encode())
    values = [(seed + 1) * (7919 * i + 104729) for i in range(domain.N)]
    out = Polynomial(domain).from_bigint_array(values)
    # Elements are held in either domain.
    out.to_repr(Repr.ntt if seed % 2 else Repr.coeff)
    return out


def _vector(field: Field, count: int) -> FieldVector:
    vector = FieldVector(field, count)
    vector.sample_random(b"proof-codec-vector")
    return vector


def _values(domain: Any) -> list:
    """One message of every kind the format covers, over `domain`."""
    a, b, c = (_element(domain, k) for k in range(3))
    values: list = [
        bytes(range(32)),
        b"",
        b"short",
        bytes(100),
        0,
        1,
        -1,
        127,
        128,
        -128,
        -129,
        2**200,
        -(2**200),
        (),
        a,
        (a,),
        (a, b, c),
        (a, (), (b, c), bytes(32), 5, ((a,),)),
    ]
    if isinstance(domain, Field):
        values += [_vector(domain, 0), _vector(domain, 1), _vector(domain, 37)]
        values.append((_vector(domain, 3), (a, b), bytes(64), bytes(96)))
    return values


def _equal(a: Any, b: Any) -> bool:
    """Whether two messages are the same value of the same type."""
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _body(proof: Proof) -> bytes:
    """The bytes of `proof` after its header."""
    data = _to_bytes(proof)
    return data[
        len(data) - (len(data) - ProofCodec().sizes_by_group(proof)[HEADER_GROUP]) :
    ]


def test_every_kind_of_value_round_trips(domain):
    """A proof with one message of every kind reads back with equal messages
    of the same types, elements in the reader's domain, no labels, and the
    same bytes when written again."""
    proof = Proof((f"m/{i}", value) for i, value in enumerate(_values(domain)))
    data = _to_bytes(proof)
    back = _from_bytes(data, domain)
    assert not back.has_labels and proof.has_labels
    assert back.labels == ("",) * len(proof)
    for (_, written), (_, read) in zip(proof.messages, back.messages, strict=True):
        assert _equal(written, read)
    assert _to_bytes(back) == data
    assert _to_bytes(proof) == data
    element = back.messages[14][1]
    owner = element.field if isinstance(domain, Field) else element.ring
    assert owner is domain


def test_the_bytes_of_values_are_the_ones_the_format_states():
    """The body of a proof, against the table of tags written by hand: a
    digest, a byte string, integers, a tuple, and elements of two fields."""
    extension = Field(12289, 2, 11)
    prime = Field((1 << 61) - 1)
    x = extension.one + extension.one
    proof = Proof(
        [
            ("a", bytes(range(32))),
            ("b", b"ab"),
            ("c", (0, -1, 128)),
            ("d", (prime(5), prime(6))),
            ("e", x),
            ("f", (x, prime(5))),
        ]
    )
    expected = b"".join(
        [
            b"\x01" + bytes(range(32)),
            b"\x02\x02ab",
            b"\x04\x03" + b"\x03\x00" + b"\x03\x01\xff" + b"\x03\x02\x80\x00",
            # Field 0 is the first one met: two elements of 8 bytes.
            b"\x07\x00\x02" + (5).to_bytes(8, "little") + (6).to_bytes(8, "little"),
            # Field 1: two coefficients of 2 bytes, the one of x^0 first.
            b"\x06\x01" + b"\x02\x00\x00\x00",
            b"\x04\x02"
            + b"\x06\x01\x02\x00\x00\x00"
            + b"\x06\x00"
            + bytes([5, *[0] * 7]),
        ]
    )
    assert _body(proof) == expected


def test_a_ring_element_is_its_tight_rows_in_the_ntt_domain():
    """A ring element takes its tag, its ring index and `N` residues of each
    prime's bit length, whichever domain it is held in, and is read back in
    the NTT domain."""
    ring = _domain("ring")
    p = _element(ring, 0)
    assert p.repr == Repr.coeff
    bits = sum((q - 1).bit_length() for q in ring.primes)
    held_coeff = _body(Proof([("a", p)]))
    assert len(held_coeff) == 2 + ring.N * bits // 8
    q = p.copy()
    q.to_repr(Repr.ntt)
    assert _body(Proof([("a", q)])) == held_coeff
    assert p.repr == Repr.coeff
    ((_, back),) = _from_bytes(_to_bytes(Proof([("a", p)])), ring).messages
    assert back.repr == Repr.ntt and back == p


def test_the_header_names_each_domain_once_in_the_order_met():
    """Two fields and a ring, met in the order field, ring, field: the
    header lists them so, a second object with the parameters of a listed
    field adds nothing, and a proof with no element has an empty header."""
    ring, first, second = _domain("ring"), _domain("prime"), _domain("pmf")
    twin = Field((1 << 61) - 1)
    assert twin is not first
    proof = Proof(
        [
            ("a", first(1)),
            ("b", _element(ring, 1)),
            ("c", (second(2), twin(3))),
        ]
    )
    stream = io.BytesIO(_to_bytes(proof))
    header = ProofCodec._header.decode(stream)
    assert [RingCodec(ring).from_message(m) for m in header.rings] == [ring]
    assert [FieldCodec(first, second).from_message(m) for m in header.fields] == [
        first,
        second,
    ]
    assert header.messages == 3
    back = _from_bytes(_to_bytes(proof), second, ring, first)
    assert back.messages[2][1][1].field is first
    # Elements of two objects for one field are one run of elements.
    pair = Proof([("a", (first(1), twin(2)))])
    assert _body(pair) == b"\x07\x00\x02" + bytes([1, *[0] * 7, 2, *[0] * 7])
    assert _from_bytes(_to_bytes(pair), twin).messages[0][1] == (twin(1), twin(2))
    assert _to_bytes(Proof([("a", b"x")])) == b"\x02\x18\x01" + b"\x02\x01x"


def test_types_the_format_does_not_cover_are_refused():
    """A message of a type with no encoding raises `TypeError`, at any
    depth: a bool, a float, a string, a list, None."""
    for value in (True, 1.5, "text", [1, 2], None, (1, (2, [3]))):
        with pytest.raises(TypeError, match="no encoding"):
            _to_bytes(Proof([("a", value)]))


def test_values_nest_to_the_stated_depth_and_no_deeper():
    """A value at depth `MAX_DEPTH` is written and read; one level more is
    refused by the writer, and by the reader when the bytes say it."""
    value: Any = 7
    for _ in range(MAX_DEPTH - 1):
        value = (value,)
    data = _to_bytes(Proof([("a", value)]))
    assert _equal(_from_bytes(data).messages[0][1], value)
    with pytest.raises(ValueError, match="nested deeper"):
        _to_bytes(Proof([("a", (value,))]))
    deeper = b"\x02\x18\x01" + b"\x04\x01" * MAX_DEPTH + b"\x03\x00"
    with pytest.raises(ValueError, match="nested deeper"):
        _from_bytes(deeper)
    with pytest.raises(ValueError, match="nested deeper"):
        _from_bytes(b"\x02\x18\x01" + b"\x04\x01" * 100000)


# --- proofs of the protocols ------------------------------------------------


def _table(domain: Any, variables: list, entries: list) -> MLE:
    if isinstance(domain, Field):
        return MLE(
            field=domain, variables=variables, evaluations=[domain(e) for e in entries]
        )
    return MLE(ring=domain, variables=variables, evaluations=entries)


def _constant(domain: Any, value: int) -> Any:
    if isinstance(domain, Field):
        return domain(value)
    return Polynomial(domain).from_array([value])


def _sum_statement(domain: Any, shift: int = 0, factors: int = 1) -> Statement:
    """`sum_b prod_k f_k(b)` for tables of small integers over three
    variables, plus `shift` to make the claim false."""
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    tables = [[3 * k + i + 1 for i in range(8)] for k in range(factors)]
    total = 0
    for row in zip(*tables, strict=True):
        product = 1
        for entry in row:
            product *= entry
        total += product
    oracles = [TableOracle(_table(domain, variables, t)) for t in tables]
    relation = Relation_Sum() if factors == 1 else Relation_SumProd()
    return Statement(relation, oracles=oracles, value=_constant(domain, total + shift))


def _iop(domain: Any, zero_knowledge: Any = None) -> IOP:
    iop = IOP(domain=domain, fiat_shamir=True, zero_knowledge=zero_knowledge)
    iop.register(Relation_Sum, Sumcheck())
    iop.register(Relation_SumProd, SumcheckProd())
    iop.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
    return iop


@pytest.mark.parametrize("factors", [1, 2])
def test_a_sumcheck_proof_read_from_bytes_verifies_as_the_one_written(domain, factors):
    """The proof read back is accepted for the statement proven and
    rejected for another, as the proof itself is."""
    proof = _iop(domain).prove(_sum_statement(domain, factors=factors))
    back = _from_bytes(_to_bytes(proof), domain)
    assert _iop(domain).verify(_sum_statement(domain, factors=factors), proof)
    assert _iop(domain).verify(_sum_statement(domain, factors=factors), back)
    wrong = _sum_statement(domain, shift=1, factors=factors)
    assert not _iop(domain).verify(wrong, proof)
    assert not _iop(domain).verify(_sum_statement(domain, 1, factors), back)


def test_a_zero_knowledge_proof_read_from_bytes_verifies(domain):
    """A proof with masked messages and the messages of the argument on the
    pad round-trips and verifies; with one byte of a masked message changed
    it is rejected."""
    scheme = IdealPadCommitment()
    proof = _iop(domain, scheme).prove(_sum_statement(domain, factors=2))
    data = _to_bytes(proof)
    back = _from_bytes(data, domain)
    assert _to_bytes(back) == data
    assert _iop(domain, scheme).verify(_sum_statement(domain, factors=2), back)
    assert not _iop(domain, scheme).verify(_sum_statement(domain, 1, 2), back)


def _lookup_run(field: Field) -> tuple:
    """A lookup statement, that eight entries are below 16, whose proof
    sends tables as oracle messages, and the IOP factory of its runs."""
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    values = [field(v) for v in (3, 0, 15, 7, 7, 1, 12, 9)]
    oracle = TableOracle(MLE(field=field, variables=variables, evaluations=values))

    def statement() -> Statement:
        return Statement(Relation_Lookup(16), oracles=[oracle])

    def iop() -> IOP:
        out = IOP(domain=field, fiat_shamir=True)
        out.register(Relation_Lookup, Lookup(field))
        out.register(Relation_Sum, Sumcheck())
        out.register(Relation_Eval, VirtualEval(), kind=OracleKind.virtual)
        return out

    return statement, iop


def test_a_proof_with_tables_sent_as_messages_round_trips(field):
    """A lookup proof in the ideal model sends whole tables, as field
    vectors: it reads back and verifies."""
    statement, iop = _lookup_run(field)
    proof = iop().prove(statement())
    assert any(isinstance(value, FieldVector) for _, value in proof.messages)
    back = _from_bytes(_to_bytes(proof), field)
    assert iop().verify(statement(), back)


# --- sizes --------------------------------------------------------------------


def test_sizes_by_label_add_up_to_the_size(domain):
    """The groups of `sizes_by_group` add up to the length of the bytes, the default groups are the labels' first
    components, `key` regroups the same bytes, and a group named as the
    header's is refused."""
    proof = _iop(domain).prove(_sum_statement(domain, factors=2))
    data = _to_bytes(proof)
    assert len(_to_bytes(proof)) == len(data)
    sizes = ProofCodec().sizes_by_group(proof)
    assert set(sizes) == {"header", *(label.split("/")[0] for label in proof.labels)}
    assert sum(sizes.values()) == len(data)
    one_group = ProofCodec().sizes_by_group(proof, key=lambda _: "all")
    assert one_group == {"header": sizes["header"], "all": len(data) - sizes["header"]}
    with pytest.raises(ValueError, match="the header's"):
        ProofCodec().sizes_by_group(proof, key=lambda _: "header")
    per_message = ProofCodec().sizes_by_group(proof, key=lambda label: label)
    first = proof.labels[0]
    assert per_message[first] == len(_body(Proof(proof.messages[:1])))


def test_a_proof_read_from_bytes_has_no_labels_to_group_by(domain):
    proof = _iop(domain).prove(_sum_statement(domain))
    back = _from_bytes(_to_bytes(proof), domain)
    assert len(_to_bytes(back)) == len(_to_bytes(proof))
    with pytest.raises(ValueError, match="no labels"):
        ProofCodec().sizes_by_group(back)
    assert "without labels" in repr(back)


# --- bytes that are not a proof ---------------------------------------------


def _refused(data: bytes, *domains: Any) -> bool:
    """Whether `data` is refused as a proof, by one of the two exceptions a
    reader raises."""
    try:
        _from_bytes(data, *domains)
    except (ValueError, EOFError):
        return True
    return False


def test_a_proof_cut_anywhere_is_refused(domain):
    """Every proper prefix of a proof's bytes raises `EOFError` or
    `ValueError`, and nothing else."""
    proof = _iop(domain).prove(_sum_statement(domain))
    data = _to_bytes(proof)
    step = max(1, len(data) // 400)
    for cut in [*range(0, len(data), step), len(data) - 1]:
        assert _refused(data[:cut], domain), cut


def test_bytes_after_a_proof_are_refused(domain):
    data = _to_bytes(_iop(domain).prove(_sum_statement(domain)))
    with pytest.raises(ValueError, match="trailing"):
        _from_bytes(data + b"\x00", domain)


def test_a_changed_byte_never_gives_an_accepted_proof(domain):
    """With any one byte changed, the bytes are refused, or they read as a
    proof with those very bytes that the verifier rejects, returning False."""
    statement = _sum_statement(domain)
    data = _to_bytes(_iop(domain).prove(statement))
    step = max(1, len(data) // 150)
    for at in range(0, len(data), step):
        for change in (0x01, 0x80, 0xFF):
            bad = data[:at] + bytes([data[at] ^ change]) + data[at + 1 :]
            try:
                proof = _from_bytes(bad, domain)
            except (ValueError, EOFError):
                continue
            assert _to_bytes(proof) == bad
            assert not _iop(domain).verify(_sum_statement(domain), proof), at


def test_an_element_at_or_above_its_modulus_is_refused(domain):
    """A field coefficient or a ring residue with every bit set is not
    below its prime: the proof is refused, not reduced."""
    proof = Proof([("a", _element(domain, 1))])
    data = _to_bytes(proof)
    size = len(_body(proof)) - 2
    high = data[: len(data) - size] + b"\xff" * size
    with pytest.raises(ValueError, match=r"not below|non-canonical"):
        _from_bytes(high, domain)


def test_a_padding_bit_of_a_ring_row_is_refused():
    """The rows of a ring of degree 16 end in padding bits; a proof with one
    of them set is refused."""
    ring = _domain("small-ring")
    assert any(ring.N * (q - 1).bit_length() % 64 for q in ring.primes)
    data = _to_bytes(Proof([("a", _element(ring, 1))]))
    assert _from_bytes(data, ring)
    with pytest.raises(ValueError, match="padding"):
        _from_bytes(data[:-1] + bytes([data[-1] | 0x80]), ring)


def _with_body(proof: Proof, body: bytes, messages: int | None = None) -> bytes:
    """The header of `proof`, with another count of messages when given,
    followed by `body`."""
    stream = io.BytesIO(_to_bytes(proof))
    header = ProofCodec._header.decode(stream)
    if messages is not None:
        header.messages = messages
    out = io.BytesIO()
    ProofCodec._header.encode(header, out)
    return out.getvalue() + body


def test_a_second_encoding_of_a_value_is_refused():
    """Each value has one encoding: the other ways to write the same value
    are refused."""
    field = _domain("prime")
    one = (1).to_bytes(8, "little")
    proof = Proof([("a", (field(1), field(1)))])
    assert _body(proof) == b"\x07\x00\x02" + one + one
    for body, reason in [
        # Elements of one field as a tuple of single elements.
        (b"\x04\x02" + (b"\x06\x00" + one) * 2, "one field written as a tuple"),
        # A run of no element in place of the empty tuple.
        (b"\x07\x00\x00", "no field element"),
        # A count with a zero byte more.
        (b"\x07\x00\x82\x00" + one + one, "shortest form"),
    ]:
        with pytest.raises(ValueError, match=reason):
            _from_bytes(_with_body(proof, body), field)
    empty = Proof([("a", b"x")])
    for body, reason in [
        (b"\x02\x20" + bytes(32), "digest written as a byte string"),
        (b"\x03\x01\x00", "integer not in shortest form"),
        (b"\x03\x02\x7f\x00", "integer not in shortest form"),
        (b"\x03\x02\xff\xff", "integer not in shortest form"),
        (b"\x09", "unknown message tag"),
        (b"\x00", "unknown message tag"),
        (b"\x7f", "unknown message tag"),
        (b"\xff", "unknown message tag"),
        (b"\x06\x00" + one, "field index"),
        (b"\x05\x00" + bytes(8), "ring index"),
        (b"\x03\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01", "past 63 bits"),
    ]:
        with pytest.raises(ValueError, match=reason):
            _from_bytes(_with_body(empty, body))


def test_a_header_that_is_not_the_one_of_the_messages_is_refused():
    """A field no message names, a field named twice, fields listed out of
    the order they are met in, a field the reader was not given, a header
    with a protobuf field more, and a header size not in shortest form."""
    first, second = _domain("prime"), _domain("pmf")
    proof = Proof([("a", first(1)), ("b", second(2))])
    data = _to_bytes(proof)
    assert _from_bytes(data, first, second)
    with pytest.raises(ValueError, match="not among the domains"):
        _from_bytes(data, first)
    with pytest.raises(ValueError, match="not among the domains"):
        _from_bytes(data)
    stream = io.BytesIO(data)
    header = ProofCodec._header.decode(stream)
    body = stream.read()

    def rebuilt(change) -> bytes:
        other = pb.Proof()
        other.CopyFrom(header)
        change(other)
        out = io.BytesIO()
        ProofCodec._header.encode(other, out)
        return out.getvalue() + body

    def swap(h: pb.Proof) -> None:
        fields = [h.fields[1], h.fields[0]]
        del h.fields[:]
        h.fields.extend(fields)

    assert rebuilt(lambda _: None) == data
    with pytest.raises(ValueError, match="named twice"):
        _from_bytes(rebuilt(lambda h: h.fields.append(h.fields[0])), first, second)
    third = _domain("extension")
    with pytest.raises(ValueError, match="no message names"):
        _from_bytes(
            rebuilt(lambda h: h.fields.append(FieldCodec().to_message(third))),
            first,
            second,
            third,
        )
    # Swapped, the first message names the pmf field and reads 8 bytes of it.
    assert _refused(rebuilt(swap), first, second)
    # An unknown protobuf field (number 15, a varint) after the known ones.
    size, rest = data[0], data[1:]
    extra = bytes([size + 2]) + rest[:size] + b"\x78\x01" + rest[size:]
    with pytest.raises(ValueError, match="one encoding"):
        _from_bytes(extra, first, second)
    padded = bytes([size | 0x80, 0x00]) + rest
    with pytest.raises(ValueError, match="shortest form"):
        _from_bytes(padded, first, second)


def test_a_ring_under_other_ntt_roots_is_refused():
    """The rows are NTT values, which mean the same only under the same
    roots: a header whose ring names another root is refused."""
    ring = _domain("ring")
    data = _to_bytes(Proof([("a", _element(ring, 1))]))
    stream = io.BytesIO(data)
    header = ProofCodec._header.decode(stream)
    header.rings[0].roots[0] += 1
    out = io.BytesIO()
    ProofCodec._header.encode(header, out)
    with pytest.raises(ValueError, match="other roots of unity"):
        _from_bytes(out.getvalue() + stream.read(), ring)


class _CountingStream(io.BytesIO):
    """A stream that records the largest read asked of it."""

    largest = 0

    def read(self, size: int | None = -1) -> bytes:
        self.largest = max(self.largest, -1 if size is None else size)
        return super().read(size)


def test_a_count_reserves_nothing_before_its_bytes_arrive(field):
    """Counts that announce 2^62 values or elements, with nothing after
    them: the reader raises `EOFError` without asking the stream for more
    than a bounded chunk at a time."""
    proof = Proof([("a", (field.one, field.one))])
    huge = b"\xff\xff\xff\xff\xff\xff\xff\xff\x3f"
    for body in (
        b"\x04" + huge,
        b"\x02" + huge,
        b"\x03" + huge,
        b"\x07\x00" + huge,
        b"\x08\x00" + huge,
    ):
        stream = _CountingStream(_with_body(proof, body))
        with pytest.raises(EOFError):
            ProofCodec(field).decode(stream)
        assert 0 < stream.largest <= 1 << 16
    stream = _CountingStream(_with_body(proof, b"", messages=2**63))
    with pytest.raises(EOFError):
        ProofCodec(field).decode(stream)


def test_proofs_chain_on_one_stream(domain):
    """`ProofCodec.decode` consumes the bytes of one proof and no more, so
    two proofs read back from one stream."""
    first = _iop(domain).prove(_sum_statement(domain))
    second = _iop(domain).prove(_sum_statement(domain, factors=2))
    codec = ProofCodec(domain)
    stream = io.BytesIO()
    codec.encode(first, stream)
    codec.encode(second, stream)
    stream.seek(0)
    assert _iop(domain).verify(_sum_statement(domain), codec.decode(stream))
    assert _iop(domain).verify(
        _sum_statement(domain, factors=2), codec.decode_strict(stream)
    )


def test_a_codec_takes_rings_and_fields_only():
    with pytest.raises(TypeError, match="ring or a field"):
        ProofCodec(5)  # pyright: ignore[reportArgumentType]


# --- message types of other packages ----------------------------------------


class _Pair:
    """A message type of the tests: two values."""

    def __init__(self, left: Any, right: Any) -> None:
        self.left, self.right = left, right


class _PairCodec(MessageTypeCodec):
    tag = 0x7E
    type = _Pair

    def write(self, message: _Pair, writer: MessageWriter) -> None:
        writer.write(message.left)
        writer.write(message.right)

    def read(self, reader: MessageReader) -> _Pair:
        return _Pair(reader.read(), reader.read())


def test_a_message_type_of_another_package_is_written_under_its_tag():
    """A codec built with a message type's codec writes and reads that type,
    and elements inside it name the proof's fields like any other. A codec
    built without it refuses the type on both sides. A tag or a type given
    twice, and a tag outside the range, are refused when the codec is
    built."""
    field = _domain("extension")
    codec = ProofCodec(field, message_types=[_PairCodec()])
    proof = Proof([("a", (_Pair(field.one, (_Pair(5, b"x"),)), field.one))])
    stream = io.BytesIO()
    codec.encode(proof, stream)
    data = stream.getvalue()
    assert b"\x04\x02\x7e" in data
    ((_, (pair, one)),) = codec.decode_strict(io.BytesIO(data)).messages
    assert pair.left == field.one and one == field.one
    assert pair.right[0].left == 5 and pair.right[0].right == b"x"

    with pytest.raises(TypeError, match="no encoding"):
        _to_bytes(proof)
    with pytest.raises(ValueError, match="unknown message tag"):
        _from_bytes(data, field)
    with pytest.raises(ValueError, match="given twice"):
        ProofCodec(message_types=[_PairCodec(), _PairCodec()])
    out_of_range = _PairCodec()
    out_of_range.tag = 0x10
    with pytest.raises(ValueError, match="not a tag"):
        ProofCodec(message_types=[out_of_range])


# --- another process ----------------------------------------------------------

_CHILD = textwrap.dedent(
    """
    import json, sys
    from vfhe.arith import MLE, MLE_Variable, Polynomial, Ring
    from vfhe.piop import IOP, Statement, TableOracle
    from vfhe.piop.codec import ProofCodec
    from vfhe.piop.protocols import Sumcheck
    from vfhe.piop.relations import Relation_Sum

    primes, path = json.loads(sys.argv[1]), sys.argv[2]
    # Rings over other primes first, so that the base of this process holds
    # the proof's primes at other indices than the writer's did.
    Ring(64, prime_size=[30, 31, 33], split_degree=4)
    Ring(64, primes=primes[::-1], prime_size=[p.bit_length() for p in primes[::-1]],
         split_degree=4)
    ring = Ring(64, primes=primes, prime_size=[p.bit_length() for p in primes],
                split_degree=4)

    def statement(shift):
        variables = [MLE_Variable(f"x{i}") for i in range(3)]
        entries = list(range(1, 9))
        f = MLE(ring=ring, variables=variables, evaluations=entries)
        value = Polynomial(ring).from_array([sum(entries) + shift])
        return Statement(Relation_Sum(), oracles=[TableOracle(f)], value=value)

    def verify(shift):
        iop = IOP(domain=ring, fiat_shamir=True)
        iop.register(Relation_Sum, Sumcheck())
        with open(path, "rb") as f:
            return iop.verify(statement(shift), ProofCodec(ring).decode_strict(f))

    print(json.dumps({"indices": list(ring.prime_indices), "true": verify(0),
                      "false": verify(1)}))
    """
)


def test_a_proof_verifies_in_a_process_with_the_primes_at_other_indices(tmp_path):
    """A proof over a ring, written to a file, is read and verified by a
    fresh process that built other rings first: its base holds the primes at
    other indices, and it accepts the proof for the statement proven and
    rejects it for another."""
    ring: RNSRing = _domain("ring")
    variables = [MLE_Variable(f"x{i}") for i in range(3)]
    entries = list(range(1, 9))
    f = MLE(ring=ring, variables=variables, evaluations=entries)
    value = Polynomial(ring).from_array([sum(entries)])
    statement = Statement(Relation_Sum(), oracles=[TableOracle(f)], value=value)
    iop = IOP(domain=ring, fiat_shamir=True)
    iop.register(Relation_Sum, Sumcheck())
    path = tmp_path / "proof.vfhe"
    path.write_bytes(_to_bytes(iop.prove(statement)))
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
            str(path),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    got = json.loads(out.stdout)
    assert got["indices"] != list(ring.prime_indices)
    assert got["true"] is True
    assert got["false"] is False
