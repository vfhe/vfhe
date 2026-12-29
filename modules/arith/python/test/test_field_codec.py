# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Fields through vfhe.util.io, and the bytes of field elements and vectors.

A field round-trips by its parameters, to the reader's own object when it
has one. The bytes of a vector are checked against the definition written
out in Python, for every word width a field vector has, and a coefficient
or an element that is not below the prime is refused on reading.
"""

from __future__ import annotations

import io

import pytest
from _vfhe_proto.vfhe.arith.io.v1 import io_pb2 as pb
from vfhe.arith import (
    ExtensionField,
    ExtensionFieldElement,
    Field,
    FieldVector,
    PseudoMersenneExtensionElement,
    PseudoMersenneField,
)
from vfhe.arith.codec import FieldCodec
from vfhe.arith.codec.field import (
    element_size,
    elements_bytes,
    elements_from_bytes,
    field_message_parameters,
    field_parameters,
    vector_bytes,
    vector_from_bytes,
)

#: (modulus, degree, w): a prime below 2^14, whose vectors hold 16-bit words,
#: alone and extended; a 31-bit, a 50-bit and a 61-bit prime; two
#: pseudo-Mersenne primes; and the quadratic extension of a third.
FIELDS = [
    (12289, 1, None),
    (12289, 2, 11),
    (12289, 4, 11),
    (2013265921, 4, 11),
    (562949948178433, 2, 5),
    ((1 << 61) - 1, 1, None),
    (2**192 - 237, 1, None),
    (2**255 - 19, 1, None),
    (2**100 - 29360127, 2, None),
]


@pytest.fixture(params=FIELDS, ids=lambda f: f"{f[0].bit_length()}b-d{f[1]}")
def field(request) -> Field:
    modulus, degree, w = request.param
    return Field(modulus, degree, w) if degree > 1 else Field(modulus)


def _vector(field: Field, count: int) -> FieldVector:
    vector = FieldVector(field, count)
    vector.sample_random(b"field-codec")
    return vector


def _reference(vector: FieldVector) -> bytes:
    """The bytes of `vector` from the definition, one element at a time."""
    field = vector.field
    width = (field.prime.bit_length() + 7) // 8
    out = b""
    for element in vector.to_list():
        if isinstance(element, PseudoMersenneExtensionElement):
            for coefficient in element.coefficients:
                out += int(coefficient).to_bytes(width, "big")
        elif isinstance(field, PseudoMersenneField):
            out += int(element).to_bytes(width, "big")
        else:
            assert isinstance(field, ExtensionField)
            assert isinstance(element, ExtensionFieldElement)
            for j in range(field.d):
                out += int(element.value[j]).to_bytes(width, "little")
    return out


def test_a_field_reads_back_as_the_readers_own(field):
    """A field written and read through a codec that knows it is that very
    object; a codec that knows none builds one with the same parameters,
    once."""
    codec = FieldCodec(field)
    stream = io.BytesIO()
    codec.encode(field, stream)
    data = stream.getvalue()
    assert codec.decode_strict(io.BytesIO(data)) is field
    fresh = FieldCodec()
    built = fresh.decode(io.BytesIO(data))
    assert built is not field
    assert type(built) is type(field)
    assert field_parameters(built) == field_parameters(field)
    assert fresh.decode(io.BytesIO(data)) is built


@pytest.mark.parametrize("count", [0, 1, 2, 9, 64])
def test_the_bytes_of_a_vector_are_its_elements_end_to_end(field, count):
    """`vector_bytes` against the definition, its length, and the way back."""
    vector = _vector(field, count)
    data = vector_bytes(vector)
    assert len(data) == count * element_size(field)
    assert data == _reference(vector)
    back = vector_from_bytes(field, data)
    assert len(back) == count and back.field is field
    assert back == vector
    assert vector_from_bytes(field, memoryview(data)) == vector


def test_an_element_size_is_its_coefficients_bytes():
    """The sizes the docstring gives as examples."""
    assert element_size(Field((1 << 61) - 1, 2, 3)) == 16
    assert element_size(Field(12289, 2, 11)) == 4
    assert element_size(PseudoMersenneField.generate(208)) == 26
    assert element_size(PseudoMersenneField.generate(104, degree=2)) == 26


def test_elements_are_written_as_the_vector_that_holds_them(field):
    elements = _vector(field, 5).to_list()
    data = elements_bytes(field, elements)
    assert data == vector_bytes(FieldVector(field, elements))
    assert elements_from_bytes(field, data) == elements
    assert elements_bytes(field, []) == b"" and elements_from_bytes(field, b"") == []


def test_bytes_of_another_length_are_refused(field):
    data = vector_bytes(_vector(field, 3))
    for bad in (data[:-1], data + b"\x00"):
        with pytest.raises(ValueError, match="multiple"):
            vector_from_bytes(field, bad)


def test_a_value_not_below_the_prime_is_refused(field):
    """Each coefficient, or pseudo-Mersenne element, set to the prime
    itself, to the prime plus one, and to all ones, in turn, in a vector of
    three: every one is refused, where the prime minus one is read."""
    vector = _vector(field, 3)
    data = vector_bytes(vector)
    if isinstance(field, PseudoMersenneField):
        width, order = element_size(field), "big"
    else:
        width, order = (field.prime.bit_length() + 7) // 8, "little"
    for at in range(0, len(data), width):
        below = (field.prime - 1).to_bytes(width, order)
        assert vector_from_bytes(field, data[:at] + below + data[at + width :])
        for value in (field.prime, field.prime + 1, (1 << (8 * width)) - 1):
            if value >> (8 * width):
                continue
            bad = data[:at] + value.to_bytes(width, order) + data[at + width :]
            with pytest.raises(ValueError, match=r"not below|non-canonical"):
                vector_from_bytes(field, bad)


def _field_message(**fields) -> pb.Field:
    base = {"kind": pb.FIELD_KIND_EXTENSION, "modulus": b"\x01\x30", "degree": 1}
    return pb.Field(**{**base, **fields})


def test_what_a_field_message_may_not_carry():
    """A kind this library does not know, a modulus with a zero last byte
    or no byte, a degree of 0, a `w` on a prime field, and a degree on a
    pseudo-Mersenne field."""
    assert field_message_parameters(_field_message()) == field_parameters(Field(12289))
    for bad, reason in [
        (_field_message(kind=pb.FIELD_KIND_UNSPECIFIED), "unknown field kind"),
        (_field_message(kind=7), "unknown field kind"),  # pyright: ignore[reportArgumentType]
        (_field_message(modulus=b"\x01\x30\x00"), "shortest form"),
        (_field_message(modulus=b""), "shortest form"),
        (_field_message(degree=0), "degree"),
        (_field_message(w=3), "degree or a w"),
        (_field_message(kind=pb.FIELD_KIND_PSEUDO_MERSENNE, degree=2), "degree"),
    ]:
        with pytest.raises(ValueError, match=reason):
            field_message_parameters(bad)
        with pytest.raises(ValueError, match=reason):
            FieldCodec().from_message(bad)


def test_a_field_of_another_kind_has_no_codec():
    class Other:
        prime = 7

    with pytest.raises(TypeError, match="no codec"):
        field_parameters(Other())  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="no codec"):
        element_size(Other())  # pyright: ignore[reportArgumentType]
