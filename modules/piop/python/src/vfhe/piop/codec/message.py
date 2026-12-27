# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The bytes of one prover message: `MessageWriter`, `MessageReader`, and
`MessageTypeCodec` for the message types of other packages.

A message is written as a *value*: one tag byte, then what the tag says.
A count or an index is an unsigned LEB128 integer, seven bits a byte, low
bits first, in its shortest form.

==== =============== ====================================================
tag  value           after the tag
==== =============== ====================================================
0x01 digest          32 bytes
0x02 byte string     count, then that many bytes; not 32 of them
0x03 integer         count, then that many bytes: the integer in two's
                     complement, little-endian, in its shortest form
                     (zero has no byte)
0x04 tuple           count, then that many values
0x05 ring element    ring index, then the element's rows
0x06 field element   field index, then the element's bytes
0x07 field elements  field index, count (at least 1), then the elements'
                     bytes end to end: a tuple of elements of one field
0x08 field vector    field index, count, then the elements' bytes end to
                     end
0x40 to 0x7f         a message type of another package (`MessageTypeCodec`)
==== =============== ====================================================

A ring or field index is a position in the list of rings or of fields the
messages are written with (`MessageWriter.rings`, `MessageWriter.fields`).
A ring element's rows are the row encoding of `vfhe.arith.codec`, tight, in
the NTT domain. A field element's bytes are those of
`vfhe.arith.codec.field`.

A value has one encoding. A tuple of one or more elements of one field is
written as field elements, never as a tuple of values, and 32 bytes are
written as a digest. `MessageReader` refuses every other form, and with it
a residue or a coefficient that is not below its prime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as arith_pb
from vfhe.arith import FieldElement, FieldVector, RNSPolynomial
from vfhe.arith import repr as Repr
from vfhe.arith.codec.field import (
    FieldParameters,
    element_size,
    elements_bytes,
    elements_from_bytes,
    field_parameters,
    vector_bytes,
    vector_from_bytes,
)
from vfhe.arith.codec.rows import RowReader, RowWriter
from vfhe.crypto import DIGEST_LEN

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import IO

    from vfhe.arith import Field, RNSRing
    from vfhe.arith.impl.rns.polynomial import RingParameters

_DIGEST = 0x01
_BYTE_STRING = 0x02
_INTEGER = 0x03
_TUPLE = 0x04
_RING_ELEMENT = 0x05
_FIELD_ELEMENT = 0x06
_FIELD_ELEMENTS = 0x07
_FIELD_VECTOR = 0x08

#: The tags a `MessageTypeCodec` may take.
MESSAGE_TYPE_TAGS = range(0x40, 0x80)

#: How deep values may nest. The value of a message is at depth 1, and a
#: value inside a tuple, or inside another package's type, one deeper than it.
MAX_DEPTH = 16

#: The most bytes asked of a stream in one read, so that a count read from
#: the stream reserves memory only as the bytes it announces arrive.
_READ_CHUNK = 1 << 16

#: The longest count: 9 bytes of seven bits, below 2^63.
_MAX_COUNT_BYTES = 9


def _integer_size(value: int) -> int:
    """Return the number of bytes of the shortest two's complement form of
    `value`: 0 for 0, 1 from -128 to 127, 2 from -32768 to 32767."""
    if not value:
        return 0
    return ((value if value > 0 else ~value).bit_length() + 8) // 8


class MessageTypeCodec(ABC):
    """The codec of one type of prover message that the format has no tag
    for: a class of another package, written under a tag of its own.

    A subclass names the class as `type` and one of `MESSAGE_TYPE_TAGS` as
    `tag`, and writes `write` and `read`. A `ProofCodec` is built with the
    codecs of the message types its proofs hold.
    """

    #: The tag byte of the type's values, one of `MESSAGE_TYPE_TAGS`.
    tag: int
    #: The class of the messages, matched exactly, not by subclass.
    type: type

    @abstractmethod
    def write(self, message: Any, writer: MessageWriter) -> None:
        """Write the parts of `message` through `writer` (`write`,
        `write_count`, `write_bytes`). The tag is already written. Raises
        `TypeError` or `ValueError` for a message it cannot write."""

    @abstractmethod
    def read(self, reader: MessageReader) -> Any:
        """Return the message that `write` wrote, read through `reader`
        (`read`, `read_count`, `read_bytes`). Raises `ValueError` for bytes
        that `write` does not produce."""


def _by_tag_and_type(
    message_types: Sequence[MessageTypeCodec],
) -> tuple[dict[int, MessageTypeCodec], dict[type, MessageTypeCodec]]:
    """Return the codecs of `message_types` by tag and by type. Raises
    `ValueError` for a tag outside `MESSAGE_TYPE_TAGS`, and for a tag or a
    type that two of them have."""
    by_tag: dict[int, MessageTypeCodec] = {}
    by_type: dict[type, MessageTypeCodec] = {}
    for codec in message_types:
        if codec.tag not in MESSAGE_TYPE_TAGS:
            raise ValueError(f"tag {codec.tag:#x} is not a tag of message types")
        if codec.tag in by_tag or codec.type in by_type:
            raise ValueError(
                f"tag {codec.tag:#x} or type {codec.type.__name__} is given twice"
            )
        by_tag[codec.tag] = codec
        by_type[codec.type] = codec
    return by_tag, by_type


class MessageWriter:
    """Writes prover messages, one value each, to the buffer `out`.

    `rings` and `fields` are the rings and fields the values written so far
    have elements of, in the order they were first met: the lists a value's
    ring or field index points into. Two rings, or two fields, with the
    same parameters are one entry.

    `message_types` are the codecs of the message types of other packages
    that the messages may hold.
    """

    def __init__(self, message_types: Sequence[MessageTypeCodec] = ()) -> None:
        _, self._message_types = _by_tag_and_type(message_types)
        self.out = bytearray()
        self.rings: list[RNSRing] = []
        self.fields: list[Field] = []
        self._ring_index: dict[RingParameters, int] = {}
        self._field_index: dict[FieldParameters, int] = {}
        self._row_writers: list[RowWriter] = []
        self._depth = 0

    def write_count(self, count: int) -> None:
        """Write the count or index `count`, at least 0 and below 2^63."""
        if not 0 <= count < 1 << 63:
            raise ValueError(f"{count} is not a count below 2^63")
        while count > 0x7F:
            self.out.append(count & 0x7F | 0x80)
            count >>= 7
        self.out.append(count)

    def write_bytes(self, data: bytes | bytearray | memoryview) -> None:
        """Write `data` as it is, with no count."""
        self.out += data

    def write(self, value: Any) -> None:
        """Write `value` as one value of the format.

        Raises `TypeError` for a value the format does not cover, and
        `ValueError` for one it cannot write: a polynomial that holds no
        value, or values nested deeper than `MAX_DEPTH`.
        """
        self._depth += 1
        try:
            if self._depth > MAX_DEPTH:
                raise ValueError(f"values nested deeper than {MAX_DEPTH}")
            self._write(value)
        finally:
            self._depth -= 1

    def _write(self, value: Any) -> None:
        out = self.out
        kind = type(value)
        if kind is bytes:
            if len(value) == DIGEST_LEN:
                out.append(_DIGEST)
            else:
                out.append(_BYTE_STRING)
                self.write_count(len(value))
            out += value
        elif kind is tuple:
            field = self._common_field(value)
            if field is not None:
                out.append(_FIELD_ELEMENTS)
                self.write_count(self._index_of_field(field))
                self.write_count(len(value))
                if all(x.field is field for x in value):
                    out += elements_bytes(field, value)
                else:
                    # Field objects with the same parameters: each element
                    # goes through its own.
                    for x in value:
                        out += elements_bytes(x.field, (x,))
                return
            out.append(_TUPLE)
            self.write_count(len(value))
            for item in value:
                self.write(item)
        elif isinstance(value, RNSPolynomial):
            if value.repr not in (Repr.coeff, Repr.ntt):
                raise ValueError("cannot write a polynomial that holds no value")
            out.append(_RING_ELEMENT)
            index = self._index_of_ring(value.ring)
            self.write_count(index)
            # A copy only if it converts.
            view = value._viewed_as(Repr.ntt)
            out += self._row_writers[index].rows(view.obj)
        elif isinstance(value, FieldElement):
            out.append(_FIELD_ELEMENT)
            self.write_count(self._index_of_field(value.field))
            out += elements_bytes(value.field, (value,))
        elif isinstance(value, FieldVector):
            out.append(_FIELD_VECTOR)
            self.write_count(self._index_of_field(value.field))
            self.write_count(len(value))
            out += vector_bytes(value)
        elif kind is int:
            out.append(_INTEGER)
            size = _integer_size(value)
            self.write_count(size)
            out += value.to_bytes(size, "little", signed=True)
        elif kind in self._message_types:
            codec = self._message_types[kind]
            out.append(codec.tag)
            codec.write(value, self)
        else:
            raise TypeError(f"no encoding for a message of type {kind.__name__}")

    @staticmethod
    def _common_field(values: tuple) -> Field | None:
        """Return the field of `values` when they are one or more elements
        of one field, by its parameters, else None."""
        if not values or not all(isinstance(x, FieldElement) for x in values):
            return None
        field = values[0].field
        key = field_parameters(field)
        if all(
            x.field is field or field_parameters(x.field) == key for x in values[1:]
        ):
            return field
        return None

    def _index_of_ring(self, ring: RNSRing) -> int:
        """Return the position of `ring` in `rings`, adding it when it is new."""
        index = self._ring_index.get(ring.parameters)
        if index is None:
            index = self._ring_index[ring.parameters] = len(self.rings)
            self.rings.append(ring)
            self._row_writers.append(RowWriter(ring, arith_pb.PACKING_TIGHT))
        return index

    def _index_of_field(self, field: Field) -> int:
        """Return the position of `field` in `fields`, adding it when it is new."""
        key = field_parameters(field)
        index = self._field_index.get(key)
        if index is None:
            index = self._field_index[key] = len(self.fields)
            self.fields.append(field)
        return index


class MessageReader:
    """Reads prover messages from `stream`, one value each, as
    `MessageWriter` wrote them with the lists `rings` and `fields`.

    The elements read belong to these very rings and fields, which are the
    reader's own objects. A reader takes nothing from the stream on trust:
    every `read` raises `EOFError` when the stream ends inside the value and
    `ValueError` for bytes a writer does not produce, and it reserves memory
    for the bytes that arrived, not for a count that announces them.

    `rings_met` and `fields_met` count the rings and the fields the values
    read so far have named. A writer numbers them in the order it meets
    them, so a value that names one out of that order is refused.
    """

    def __init__(
        self,
        stream: IO[bytes],
        rings: Sequence[RNSRing],
        fields: Sequence[Field],
        message_types: Sequence[MessageTypeCodec] = (),
    ) -> None:
        self._message_types, _ = _by_tag_and_type(message_types)
        self.stream = stream
        self.rings = list(rings)
        self.fields = list(fields)
        self.rings_met = 0
        self.fields_met = 0
        self._row_readers = [RowReader(r, arith_pb.PACKING_TIGHT) for r in self.rings]
        self._depth = 0

    def read_bytes(self, count: int) -> bytes:
        """Return the next `count` bytes of the stream."""
        out = bytearray()
        while len(out) < count:
            chunk = self.stream.read(min(count - len(out), _READ_CHUNK))
            if not chunk:
                raise EOFError("truncated proof")
            out += chunk
        return bytes(out)

    def read_count(self) -> int:
        """Return the count or index at the head of the stream. Raises
        `ValueError` for one that is not in its shortest form or not below
        2^63."""
        count = 0
        for shift in range(0, 7 * _MAX_COUNT_BYTES, 7):
            byte = self.read_bytes(1)[0]
            count |= (byte & 0x7F) << shift
            if not byte & 0x80:
                if byte == 0 and shift:
                    raise ValueError("malformed proof: a count not in shortest form")
                return count
        raise ValueError("malformed proof: a count past 63 bits")

    def read(self) -> Any:
        """Return the value at the head of the stream."""
        return self._read_value_and_element_field()[0]

    def _read_value_and_element_field(self) -> tuple[Any, int | None]:
        """Return the value at the head of the stream with its field
        index, or with None when it is not written as a single field
        element. A tuple is refused when all its values are single elements
        of one field."""
        self._depth += 1
        try:
            if self._depth > MAX_DEPTH:
                raise ValueError(
                    f"malformed proof: values nested deeper than {MAX_DEPTH}"
                )
            tag = self.read_bytes(1)[0]
            if tag == _FIELD_ELEMENT:
                index = self._read_field_index()
                field = self.fields[index]
                data = self.read_bytes(element_size(field))
                return elements_from_bytes(field, data)[0], index
            return self._read_value_after_tag(tag), None
        finally:
            self._depth -= 1

    def _read_value_after_tag(self, tag: int) -> Any:
        """Return the value whose tag, `tag`, was just read: any value but
        a single field element."""
        if tag == _DIGEST:
            return self.read_bytes(DIGEST_LEN)
        if tag == _BYTE_STRING:
            count = self.read_count()
            if count == DIGEST_LEN:
                raise ValueError("malformed proof: a digest written as a byte string")
            return self.read_bytes(count)
        if tag == _INTEGER:
            size = self.read_count()
            value = int.from_bytes(self.read_bytes(size), "little", signed=True)
            if size != _integer_size(value):
                raise ValueError("malformed proof: an integer not in shortest form")
            return value
        if tag == _TUPLE:
            return self._read_tuple()
        if tag == _RING_ELEMENT:
            index = self._read_ring_index()
            ring, rows = self.rings[index], self._row_readers[index]
            out = RNSPolynomial(ring)
            rows.read(self.read_bytes(rows.size), out.obj)
            out.repr = Repr.ntt
            return out
        if tag in (_FIELD_ELEMENTS, _FIELD_VECTOR):
            field = self.fields[self._read_field_index()]
            count = self.read_count()
            data = self.read_bytes(count * element_size(field))
            if tag == _FIELD_VECTOR:
                return vector_from_bytes(field, data)
            if not count:
                raise ValueError("malformed proof: no field element in a run of them")
            return tuple(elements_from_bytes(field, data))
        codec = self._message_types.get(tag)
        if codec is None:
            raise ValueError(
                f"unknown message tag {tag:#x}: a message type the codec was "
                "not built with, or of a newer vfhe?"
            )
        return codec.read(self)

    def _read_tuple(self) -> tuple:
        """Return the tuple whose count is at the head of the stream."""
        count = self.read_count()
        items = []
        element_fields = set()
        for _ in range(count):
            item, element_field = self._read_value_and_element_field()
            items.append(item)
            element_fields.add(element_field)
        if count and len(element_fields) == 1 and None not in element_fields:
            raise ValueError(
                "malformed proof: elements of one field written as a tuple of values"
            )
        return tuple(items)

    def _read_ring_index(self) -> int:
        """Return the ring index at the head of the stream."""
        index = self.read_count()
        if index > self.rings_met or index >= len(self.rings):
            raise ValueError("malformed proof: a ring index out of order")
        self.rings_met = max(self.rings_met, index + 1)
        return index

    def _read_field_index(self) -> int:
        """Return the field index at the head of the stream."""
        index = self.read_count()
        if index > self.fields_met or index >= len(self.fields):
            raise ValueError("malformed proof: a field index out of order")
        self.fields_met = max(self.fields_met, index + 1)
        return index
