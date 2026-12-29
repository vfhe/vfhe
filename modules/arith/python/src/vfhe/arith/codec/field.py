# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""`FieldCodec`: a field by its parameters, and the bytes of field elements and vectors.

An element is written in a fixed number of bytes, `element_size`, and a
vector or a sequence of elements as its elements' bytes end to end:

- an element of an extension field ``F_p[x] / (x^d - w)`` is its ``d``
  coefficients, the one of ``x^0`` first, each as ``ceil(bitlen(p) / 8)``
  little-endian bytes;
- an element of a pseudo-Mersenne field is `PseudoMersenneElement.to_bytes`:
  ``ceil(bitlen(p) / 8)`` big-endian bytes. An element of its quadratic
  extension is its two coefficients in that form, the one of ``x^0`` first.

A coefficient or an element at or above ``p`` is refused on reading, so a
value has one encoding.
"""

from __future__ import annotations

import sys
from array import array
from typing import TYPE_CHECKING, NamedTuple

from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as pb
from vfhe.arith.base import Field, FieldElement, FieldVector
from vfhe.arith.impl.field.field import ExtensionField
from vfhe.arith.impl.pmf.pseudo_mersenne import PseudoMersenneField
from vfhe.arith.impl.pmf.vector import PseudoMersenneVector
from vfhe.arith.impl.pmf.vector_extension import PseudoMersenneExtensionVector
from vfhe.util.io.protobuf import ObjectMessageCodec

if TYPE_CHECKING:
    from collections.abc import Sequence

if sys.byteorder != "little":
    raise ImportError("vfhe codecs write little-endian words as they are in memory")


class FieldParameters(NamedTuple):
    """What makes two fields the same field to a codec."""

    #: How the field holds its elements: a ``FieldKind`` of the schema.
    kind: int
    modulus: int
    degree: int
    #: The constant of the defining polynomial ``x^degree - w``; 0 for a
    #: prime field.
    w: int


def field_parameters(field: Field) -> FieldParameters:
    """Return the parameters of `field`. Raises `TypeError` for a field that
    is neither an extension field nor a pseudo-Mersenne field."""
    if isinstance(field, PseudoMersenneField):
        return FieldParameters(
            pb.FIELD_KIND_PSEUDO_MERSENNE, field.prime, field.degree, field.w
        )
    if isinstance(field, ExtensionField):
        w = field.w if field.d > 1 else 0
        return FieldParameters(pb.FIELD_KIND_EXTENSION, field.prime, field.d, w)
    raise TypeError(f"no codec for a {type(field).__name__}")


class FieldCodec(ObjectMessageCodec[Field, pb.Field]):
    """A field by its parameters.

    A field read back is one of ``known`` where the parameters match, else
    it is built once and handed back again for every later record of it,
    from the parameters the stream gives: a reader of a stream it does not
    trust passes every field it expects. A reader that computes with what
    it reads passes its own fields, since elements of two field objects do
    not mix. Other codecs embed its message through
    `to_message` and `from_message`. Thread-unsafe: the codec remembers what
    it reads, so each thread decodes through its own.
    """

    message = pb.Field

    def __init__(self, *known: Field) -> None:
        self.fields: dict[FieldParameters, Field] = {
            field_parameters(f): f for f in known
        }

    def to_message(self, field: Field) -> pb.Field:
        kind, modulus, degree, w = field_parameters(field)
        if w >> 64:
            raise ValueError(f"a field's w is written in 64 bits; {w} does not fit")
        return pb.Field(
            kind=kind,  # pyright: ignore[reportArgumentType] - an enum value
            modulus=modulus.to_bytes((modulus.bit_length() + 7) // 8, "little"),
            degree=degree,
            w=w,
        )

    def from_message(self, message: pb.Field) -> Field:
        key = field_message_parameters(message)
        field = self.fields.get(key)
        if field is None:
            if key.kind == pb.FIELD_KIND_PSEUDO_MERSENNE:
                field = Field(
                    key.modulus,
                    key.degree,
                    key.w if key.degree > 1 else None,
                    implementation="pmf",
                )
            else:
                field = Field(
                    key.modulus,
                    key.degree,
                    key.w if key.degree > 1 else None,
                    implementation="field",
                )
            self.fields[key] = field
        return field


def field_message_parameters(message: pb.Field) -> FieldParameters:
    """Return the parameters a `Field` message names, without building the
    field. Raises `ValueError` for a message this library cannot read: an
    unknown kind, a modulus with a zero last byte, a degree of 0, a prime
    field with a `w`, or an extension over a pseudo-Mersenne prime without
    one."""
    if message.kind not in (pb.FIELD_KIND_EXTENSION, pb.FIELD_KIND_PSEUDO_MERSENNE):
        raise ValueError(f"unknown field kind {message.kind}: written by a newer vfhe?")
    if not message.modulus or message.modulus[-1] == 0:
        raise ValueError("malformed field: the modulus is not in its shortest form")
    key = FieldParameters(
        message.kind,
        int.from_bytes(message.modulus, "little"),
        message.degree,
        message.w,
    )
    has_w = key.w != 0
    is_pseudo_mersenne = key.kind == pb.FIELD_KIND_PSEUDO_MERSENNE
    if (
        key.degree < 1
        or (key.degree == 1 and has_w)
        or (is_pseudo_mersenne and key.degree > 1 and not has_w)
    ):
        raise ValueError("malformed field: a degree or a w its kind does not have")
    return key


def _coefficient_size(field: Field) -> int:
    """Bytes of one coefficient of an element of `field` over its prime."""
    return (field.prime.bit_length() + 7) // 8


def element_size(field: Field) -> int:
    """Return the number of bytes one element of `field` is written in.

    For example, 16 for the degree-2 extension of a 61-bit prime (two
    coefficients of 8 bytes), 4 for the degree-2 extension of a 14-bit prime,
    and 26 for a 208-bit pseudo-Mersenne prime or for the quadratic extension
    of a 104-bit one.
    """
    if isinstance(field, PseudoMersenneField):
        return field.byte_length
    if isinstance(field, ExtensionField):
        return field.d * _coefficient_size(field)
    raise TypeError(f"no codec for a {type(field).__name__}")


def vector_bytes(vector: FieldVector) -> bytes:
    """Return the bytes of `vector`: its elements' bytes end to end, in
    order, ``len(vector) * element_size(vector.field)`` bytes.
    `vector_from_bytes` reads them back."""
    field = vector.field
    if isinstance(vector, PseudoMersenneVector | PseudoMersenneExtensionVector):
        return vector.to_bytes()
    if not isinstance(field, ExtensionField):
        raise TypeError(f"no codec for a vector over a {type(field).__name__}")
    width, stride = _coefficient_size(field), element_size(field)
    out = bytearray(len(vector) * stride)
    for j, plane in enumerate(vector.coefficients()):
        words = plane.tobytes()
        # Byte k of every coefficient j, one strided copy.
        for k in range(width):
            out[j * width + k :: stride] = words[k::8]
    return bytes(out)


def vector_from_bytes(
    field: Field, data: bytes | bytearray | memoryview
) -> FieldVector:
    """Return the vector over `field` that `vector_bytes` wrote as `data`.

    Its length follows from the data: one element per ``element_size(field)``
    bytes. Raises `ValueError` for a length that is not a multiple of that,
    and for an element that is not in its one encoding: a coefficient, or a
    pseudo-Mersenne element, at or above the prime.
    """
    if isinstance(field, PseudoMersenneField):
        if field.degree > 1:
            return PseudoMersenneExtensionVector.from_bytes(field, data)
        return PseudoMersenneVector.from_bytes(field, data)
    if not isinstance(field, ExtensionField):
        raise TypeError(f"no codec for a vector over a {type(field).__name__}")
    width, stride = _coefficient_size(field), element_size(field)
    if len(data) % stride:
        raise ValueError(
            f"encoding must be a multiple of {stride} bytes, got {len(data)}"
        )
    count = len(data) // stride
    vector = FieldVector(field, count)
    if not count:
        return vector
    planes = []
    for j in range(field.d):
        words = bytearray(8 * count)
        for k in range(width):
            words[k::8] = data[j * width + k :: stride]
        plane = array("Q")
        plane.frombytes(words)
        if max(plane) >= field.prime:
            raise ValueError("encoding holds a coefficient that is not below the prime")
        planes.append(plane)
    vector.set_coefficients(planes)
    return vector


def elements_bytes(field: Field, elements: Sequence[FieldElement]) -> bytes:
    """Return the bytes of `elements`, elements of `field`: their bytes end
    to end, in order, as `vector_bytes` writes the vector that holds them.
    `elements_from_bytes` reads them back."""
    return vector_bytes(FieldVector(field, list(elements)))


def elements_from_bytes(
    field: Field, data: bytes | bytearray | memoryview
) -> list[FieldElement]:
    """Return the elements of `field` that `elements_bytes` wrote as `data`,
    in order. Raises `ValueError` as `vector_from_bytes` does."""
    return vector_from_bytes(field, data).to_list()
