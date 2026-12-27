# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`ProofCodec`: a proof as a header, then its prover messages."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from _vfhe_proto.vfhe.piop.io.v1 import io_pb2 as pb
from google.protobuf.message import DecodeError
from vfhe.arith import Field, RNSRing
from vfhe.arith.codec import FieldCodec, RingCodec
from vfhe.arith.codec.field import field_message_parameters
from vfhe.arith.codec.rows import ntt_roots
from vfhe.arith.impl.rns.polynomial import RingParameters
from vfhe.piop.transcript import Proof
from vfhe.util.io import Codec
from vfhe.util.io.protobuf import MessageBytesCodec

from .message import MessageReader, MessageTypeCodec, MessageWriter

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence
    from typing import IO

    from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as arith_pb

#: What `ProofCodec.sizes_by_group` counts the header under.
HEADER_GROUP = "header"


def label_first_component(label: str) -> str:
    """Return the part of the transcript label `label` before its first
    ``/``: ``"sumcheck"`` for ``"sumcheck/0/g3"``."""
    return label.split("/", 1)[0]


class ProofCodec(Codec[Proof]):
    """Encode a `Proof` to a stream of bytes, and decode it.

    For a proof whose messages are ring and field elements, vectors, digests
    and tuples of those, to and from a file::

        codec = ProofCodec(field)
        with open("proof.vfhe", "wb") as f:
            codec.encode(proof, f)
        with open("proof.vfhe", "rb") as f:
            proof = codec.decode_strict(f)
        accepted = iop.verify(statement, proof)

    A proof that holds a message type of another package needs that type's
    codec: ``ProofCodec(field, message_types=[LayerAnswersCodec()])`` for a
    proof with the openings of `vfhe.polycom`.

    What is written is a header, then the prover's messages back to back.
    The header is the ``Proof`` message of ``vfhe.piop.io.v1``, which names
    the rings and fields of the messages. Each message is one value in the
    format of `vfhe.piop.codec.message`. Labels are not written: a proof
    read back has none, and a verifier replays it by the order of its
    messages alone.

    To decode, give the reader's own rings and fields as `domains`. The
    elements read belong to them. `decode` raises `ValueError` for a proof
    that names any other ring or field: nothing is built from what the
    stream says. A ring is matched by its degree, split degree and primes
    in order, and its NTT roots must be the ones the proof was written
    under. A field is matched by its kind, prime, degree and the `w` of its
    defining polynomial ``x^d - w``. Encoding needs no domains.

    `message_types` are the `MessageTypeCodec`s of the message types of
    other packages that the proofs hold. The writer and the reader are
    built with the same ones.

    A proof has one encoding, which depends on its messages only. `decode`
    raises `ValueError` for any other bytes, so
    ``encode(decode(data)) == data`` whenever `decode` returns. It raises
    `EOFError` when the stream ends inside the proof, and nothing else.
    """

    _header = MessageBytesCodec(pb.Proof)

    def __init__(
        self,
        *domains: RNSRing | Field,
        message_types: Sequence[MessageTypeCodec] = (),
    ) -> None:
        self.message_types = tuple(message_types)
        # Refuses a tag or a type given twice before anything is written.
        MessageWriter(self.message_types)
        for domain in domains:
            if not isinstance(domain, RNSRing | Field):
                raise TypeError(
                    f"a domain is a ring or a field, not a {type(domain).__name__}"
                )
        self.rings = RingCodec(*(d for d in domains if isinstance(d, RNSRing)))
        self.fields = FieldCodec(*(d for d in domains if isinstance(d, Field)))

    def _header_of(
        self, rings: list[RNSRing], fields: list[Field], messages: int
    ) -> pb.Proof:
        """Return the header of a proof of `messages` messages whose values
        name `rings` and `fields`."""
        return pb.Proof(
            rings=[self.rings.to_message(ring) for ring in rings],
            fields=[self.fields.to_message(field) for field in fields],
            messages=messages,
        )

    def encode(self, obj: Proof, stream: IO[bytes], /) -> None:
        writer = MessageWriter(self.message_types)
        for _, value in obj.messages:
            writer.write(value)
        header = self._header_of(writer.rings, writer.fields, len(obj))
        self._header.encode(header, stream)
        stream.write(writer.out)

    def sizes_by_group(
        self, proof: Proof, key: Callable[[str], Hashable] = label_first_component
    ) -> dict[Hashable, int]:
        """Return how many bytes of the encoding of `proof` each group of
        its messages takes. The length of the encoding is the sum of the
        values.

        A message's group is ``key(label)`` of its transcript label; the
        default is the label's first component. The result maps each group
        to the bytes of its messages, and `HEADER_GROUP` to the header's. The
        values add up to the length of the encoding.

        Raises `ValueError` for a proof without labels, which is what
        `decode` returns, and for a group that is `HEADER_GROUP` itself.
        """
        if not proof.has_labels:
            raise ValueError("a proof read from bytes has no labels to group by")
        writer = MessageWriter(self.message_types)
        sizes: dict[Hashable, int] = {HEADER_GROUP: 0}
        for label, value in proof.messages:
            start = len(writer.out)
            writer.write(value)
            group = key(label)
            if group == HEADER_GROUP:
                raise ValueError(f"{label}: its group is the header's, {group!r}")
            sizes[group] = sizes.get(group, 0) + len(writer.out) - start
        header = io.BytesIO()
        self._header.encode(
            self._header_of(writer.rings, writer.fields, len(proof)), header
        )
        sizes[HEADER_GROUP] += header.tell()
        return sizes

    def decode(self, stream: IO[bytes], /) -> Proof:
        # The header is read here and not through `MessageBytesCodec`: its
        # bytes are needed below, and its size must be in shortest form. A
        # size that announces more than the stream holds ends in `EOFError`.
        reader = MessageReader(stream, (), ())
        size = reader.read_count()
        data = reader.read_bytes(size)
        header = pb.Proof()
        try:
            header.ParseFromString(data)
        except DecodeError as e:
            raise ValueError(f"malformed proof: {e}") from e
        rings = [self._known_ring(message) for message in header.rings]
        fields = [self._known_field(message) for message in header.fields]
        if len(set(rings)) != len(rings) or len(set(fields)) != len(fields):
            raise ValueError("malformed proof: a ring or a field named twice")
        # A protobuf message has many encodings. The header of this proof
        # has one: the one written from the reader's rings and fields.
        expected = self._header_of(rings, fields, header.messages)
        if expected.SerializeToString() != data:
            raise ValueError("malformed proof: the header is not in its one encoding")
        reader = MessageReader(stream, rings, fields, self.message_types)
        values = [reader.read() for _ in range(header.messages)]
        if reader.rings_met != len(rings) or reader.fields_met != len(fields):
            raise ValueError("malformed proof: a ring or a field no message names")
        return Proof.from_values(values)

    def _known_ring(self, message: arith_pb.Ring) -> RNSRing:
        """Return the reader's ring that `message` names. Raises
        `ValueError` when there is none, or when the proof was written
        under other NTT roots than the ring's."""
        key = RingParameters(message.n, message.split_degree, tuple(message.primes))
        ring = self.rings.rings.get(key)
        if ring is None:
            raise ValueError("the proof names a ring that is not among the domains")
        if list(message.roots) != ntt_roots(ring):
            raise ValueError(
                "the proof holds NTT-domain rows written with other roots of unity"
            )
        return ring

    def _known_field(self, message: arith_pb.Field) -> Field:
        """Return the reader's field that `message` names. Raises
        `ValueError` when there is none."""
        field = self.fields.fields.get(field_message_parameters(message))
        if field is None:
            raise ValueError("the proof names a field that is not among the domains")
        return field
