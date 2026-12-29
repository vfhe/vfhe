# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Vectors over the quadratic extension of a pseudo-Mersenne prime field.

An element ``a_0 + a_1 x`` of the extension is two elements of F_p, so a
vector of n of them is two `PseudoMersenneVector`s of length n: `components`,
the one of the ``a_0`` first. An operation that is linear over F_p, such as an
addition or a gather, runs the prime field's kernel on each component. A
product of two vectors is three products of components (Karatsuba), with
``x^2 = w``. A digest or an encoding is the prime field's, of the vector with
the coefficients of each element next to each other.

There is no kernel of the extension's own, so an operation reads its operands
several times. The products work through a long vector in windows that fit the
cache (`FieldVector.chunks`), and a digest first copies the vector.
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from vfhe.arith.base import FieldVector, _check_reindex, index_buffer

from .pseudo_mersenne import PseudoMersenneElement, PseudoMersenneExtensionElement
from .vector import PseudoMersenneVector

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .pseudo_mersenne import PseudoMersenneField


class PseudoMersenneExtensionVector(FieldVector):
    """n elements of a `PseudoMersenneField` of degree 2.

    ``FieldVector(field, values)`` builds it. A product also takes a vector
    over the prime field ``field.base``, which costs two products of vectors
    in place of three. Every operation with a single element also takes an
    int or an element of the prime field.
    """

    #: The parent every element belongs to.
    field: PseudoMersenneField

    #: The coefficients of the elements: ``components[j][i]`` is the
    #: coefficient of ``x^j`` in element ``i``.
    components: tuple[PseudoMersenneVector, PseudoMersenneVector]

    def __init__(self, field: PseudoMersenneField, values: int | Iterable) -> None:
        """
        Build from a length, or from a sequence of values.

        An int gives that many zeros. A sequence gives one element per entry:
        an element of the field, an element of its prime field, or an int.
        """
        self.field = field
        if isinstance(values, int):
            self.components = (
                PseudoMersenneVector(field.base, values),
                PseudoMersenneVector(field.base, values),
            )
            return
        rows = [self._coerce_element(value).coefficients for value in values]
        self.components = (
            PseudoMersenneVector(field.base, [row[0] for row in rows]),
            PseudoMersenneVector(field.base, [row[1] for row in rows]),
        )

    @classmethod
    def _of(
        cls, field: PseudoMersenneField, components: Iterable[PseudoMersenneVector]
    ) -> PseudoMersenneExtensionVector:
        """The vector over ``field`` with these ``components``, not copied."""
        result = cls.__new__(cls)
        result.field = field
        first, second = components
        result.components = (first, second)
        return result

    def _like(self, n: int | None = None) -> PseudoMersenneExtensionVector:
        return self._of(self.field, (c._like(n) for c in self.components))

    def _destination(self, out, n: int | None = None) -> PseudoMersenneExtensionVector:
        """Where a result goes: `out` when given, a fresh vector otherwise."""
        if out is None:
            return self._like(n)
        out = self._same_field(out, "out")
        want = len(self) if n is None else n
        if len(out) != want:
            raise ValueError(f"out holds {len(out)} elements, not {want}")
        return out

    def _same_field(self, other, name: str) -> PseudoMersenneExtensionVector:
        """Return ``other`` once checked to be a vector over this field."""
        if not isinstance(other, PseudoMersenneExtensionVector):
            if isinstance(other, FieldVector):
                raise ValueError(f"{name} belongs to a different field")
            raise TypeError(f"{name} must be a FieldVector, not {type(other).__name__}")
        if other.field != self.field:
            raise ValueError(f"{name} belongs to a different field")
        return other

    def _coerce_element(self, value) -> PseudoMersenneExtensionElement:
        """Promote `value` to an element of this field, or raise."""
        if isinstance(value, PseudoMersenneExtensionElement):
            if value.field != self.field:
                raise ValueError("element belongs to a different field")
            return value
        if isinstance(value, PseudoMersenneElement):
            return PseudoMersenneExtensionElement(self.field, [value])
        if isinstance(value, int) and not isinstance(value, bool):
            return PseudoMersenneExtensionElement(self.field, value)
        raise TypeError(f"cannot use {type(value).__name__} as a field element")

    # --- access ---

    def __len__(self) -> int:
        return len(self.components[0])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int) -> PseudoMersenneExtensionElement:
        return PseudoMersenneExtensionElement(
            self.field, [c[index] for c in self.components]
        )

    def __setitem__(self, index: int, value) -> None:
        element = self._coerce_element(value)
        for c, a in zip(self.components, element.coefficients, strict=True):
            c[index] = a

    def to_list(self) -> list[PseudoMersenneExtensionElement]:
        """Every element, in index order."""
        rows = zip(*(c.to_list() for c in self.components), strict=True)
        return [PseudoMersenneExtensionElement(self.field, row) for row in rows]

    def copy(self) -> PseudoMersenneExtensionVector:
        """An independent vector with the same contents."""
        return self._of(self.field, (c.copy() for c in self.components))

    def set_uint64(self, values, start=0, shift=0, width=64, high=None) -> None:
        """See `FieldVector.set_uint64`."""
        a0, a1 = self.components
        a0.set_uint64(values, start, shift, width, high)
        a1.set_uint64(array("Q", bytes(8 * len(memoryview(values)))), start)

    def set_radix_decomposition(
        self, values, width, digits, high=None, columns=1
    ) -> None:
        """See `FieldVector.set_radix_decomposition`."""
        a0, a1 = self.components
        a0.set_radix_decomposition(values, width, digits, high, columns)
        a1.set_uint64(array("Q", bytes(8 * len(memoryview(values)) * digits)))

    def to_uint64(self) -> array | None:
        """See `FieldVector.to_uint64`."""
        a0, a1 = self.components
        if a1 != PseudoMersenneVector(self.field.base, len(self)):
            return None
        return a0.to_uint64()

    # --- arithmetic ---

    def _linear(self, name: str, other, out) -> PseudoMersenneExtensionVector:
        """The method ``name`` of the components, ``add`` or ``sub``, applied
        to each with the matching component of ``other``: a vector over this
        field, or one element."""
        if isinstance(other, FieldVector):
            parts = self._same_field(other, "the operand").components
        else:
            parts = self._coerce_element(other).coefficients
        result = self._destination(out)
        for c, part, r in zip(self.components, parts, result.components, strict=True):
            getattr(c, name)(part, out=r)
        return result

    def add(self, other, out=None) -> PseudoMersenneExtensionVector:
        """`self + other` into `out` when given."""
        return self._linear("add", other, out)

    def sub(self, other, out=None) -> PseudoMersenneExtensionVector:
        """`self - other` into `out` when given."""
        return self._linear("sub", other, out)

    def rsub(self, other, out=None) -> PseudoMersenneExtensionVector:
        """`other - self` for one element `other`."""
        element = self._coerce_element(other)
        result = self._destination(out)
        for c, a, r in zip(
            self.components, element.coefficients, result.components, strict=True
        ):
            c.rsub(a, out=r)
        return result

    def neg(self, out=None) -> PseudoMersenneExtensionVector:
        """`-self` into `out` when given."""
        result = self._destination(out)
        for c, r in zip(self.components, result.components, strict=True):
            c.neg(out=r)
        return result

    def mul(self, other, out=None) -> PseudoMersenneExtensionVector:
        """`self * other` into `out` when given, for a vector over this field
        or over its prime field, or for one element."""
        if isinstance(other, PseudoMersenneVector):
            if other.field != self.field.base:
                raise ValueError("the operand belongs to a different field")
            result = self._destination(out)
            for c, r in zip(self.components, result.components, strict=True):
                c.mul(other, out=r)
            return result
        if not isinstance(other, FieldVector):
            return self.scale(other, out)
        other = self._same_field(other, "the operand")
        if len(other) != len(self):
            raise ValueError(f"length mismatch: {len(self)} and {len(other)}")
        result = self._destination(out)
        # Live in a window: the six components and three intermediates.
        for start, length in self.components[0].chunks(live=9):
            a0, a1 = (c.view(start, length) for c in self.components)
            b0, b1 = (c.view(start, length) for c in other.components)
            r0, r1 = (c.view(start, length) for c in result.components)
            low, high = a0.mul(b0), a1.mul(b1)
            # (a_0 + a_1)(b_0 + b_1) - a_0 b_0 - a_1 b_1 = a_0 b_1 + a_1 b_0.
            # The operands are not read after this line, so the result may
            # overwrite one of them.
            cross = a0.add(a1).mul(b0.add(b1))
            cross.sub(low, out=cross).sub(high, out=r1)
            high.scale(self.field.w, out=high).add(low, out=r0)
        return result

    def scale(self, value, out=None) -> PseudoMersenneExtensionVector:
        """Every element multiplied by one element, into `out` when given."""
        s0, s1 = self._coerce_element(value).coefficients
        result = self._destination(out)
        if not s1:
            for c, r in zip(self.components, result.components, strict=True):
                c.scale(s0, out=r)
            return result
        # Live in a window: the four components and three intermediates.
        for start, length in self.components[0].chunks(live=7):
            a0, a1 = (c.view(start, length) for c in self.components)
            r0, r1 = (c.view(start, length) for c in result.components)
            high, cross = a1.scale(s1 * self.field.w), a0.scale(s1)
            a0.scale(s0, out=r0).add(high, out=r0)
            a1.scale(s0, out=r1).add(cross, out=r1)
        return result

    def fma(self, b, c, out=None) -> PseudoMersenneExtensionVector:
        """`self + b * c` into `out` when given: the product, then the sum."""
        return self.add(self._same_field(b, "b").mul(c), out)

    def __add__(self, other) -> PseudoMersenneExtensionVector:
        return self.add(other)

    __radd__ = __add__

    def __sub__(self, other) -> PseudoMersenneExtensionVector:
        return self.sub(other)

    def __rsub__(self, other) -> PseudoMersenneExtensionVector:
        return self.rsub(other)

    def __neg__(self) -> PseudoMersenneExtensionVector:
        return self.neg()

    def __mul__(self, other) -> PseudoMersenneExtensionVector:
        return self.mul(other)

    __rmul__ = __mul__

    def sum(self) -> PseudoMersenneExtensionElement:
        """The sum of every element; zero for an empty vector."""
        return PseudoMersenneExtensionElement(
            self.field, [c.sum() for c in self.components]
        )

    def inverse(self) -> PseudoMersenneExtensionVector:
        """See `FieldVector.inverse`: the conjugates ``a_0 - a_1 x`` divided
        by the norms ``a_0^2 - w a_1^2``, which are in the prime field."""
        a0, a1 = self.components
        inverses = (a0 * a0 - (a1 * a1).scale(self.field.w)).inverse()
        return self._of(self.field, (a0 * inverses, (-a1) * inverses))

    def frobenius(self, k: int = 1) -> PseudoMersenneExtensionVector:
        """See `FieldVector.frobenius`: ``a_0 - a_1 x`` for an odd ``k``."""
        # One element's map checks `k` and gives the sign of a_1.
        sign = PseudoMersenneExtensionElement(self.field, [0, 1]).frobenius(k)
        a0, a1 = self.components
        return self._of(self.field, (a0.copy(), a1.scale(sign.coefficients[1])))

    # --- movement ---

    def split_even_odd(
        self, block=1, out=None
    ) -> tuple[PseudoMersenneExtensionVector, PseudoMersenneExtensionVector]:
        """See `FieldVector.split_even_odd`."""
        self._checked_block(block)
        if out is None:
            out = None, None
        if not isinstance(out, tuple) or len(out) != 2:
            raise TypeError("out must be a pair of vectors, one per half")
        even, odd = (self._destination(part, len(self) // 2) for part in out)
        for c, e, o in zip(
            self.components, even.components, odd.components, strict=True
        ):
            c.split_even_odd(block, out=(e, o))
        return even, odd

    @staticmethod
    def interleave(even, odd, out=None) -> PseudoMersenneExtensionVector:
        """See `FieldVector.interleave`."""
        odd = even._same_field(odd, "the odd half")
        if len(even) != len(odd):
            raise ValueError(f"length mismatch: {len(even)} and {len(odd)}")
        result = even._destination(out, 2 * len(even))
        for e, o, r in zip(
            even.components, odd.components, result.components, strict=True
        ):
            PseudoMersenneVector.interleave(e, o, out=r)
        return result

    @staticmethod
    def concat(vectors: list, out=None) -> PseudoMersenneExtensionVector:
        """See `FieldVector.concat`."""
        vectors = list(vectors)
        if not vectors:
            raise ValueError("concat needs at least one vector")
        first = vectors[0]
        for vector in vectors:
            first._same_field(vector, "a vector")
        result = first._destination(out, sum(len(v) for v in vectors))
        for j, r in enumerate(result.components):
            PseudoMersenneVector.concat([v.components[j] for v in vectors], out=r)
        return result

    def query(self, indices) -> PseudoMersenneExtensionVector:
        """See `FieldVector.query`."""
        if index_buffer(indices) is None:
            indices = list(indices)  # read once per component
        return self._of(self.field, (c.query(indices) for c in self.components))

    def reindex(self, bits, offset: int = 0, out=None) -> PseudoMersenneExtensionVector:
        """See `FieldVector.reindex`."""
        if out is self:
            raise ValueError("reindex cannot write over the vector it reads")
        bits = list(bits)
        _check_reindex(bits, offset, len(self))
        result = self._destination(out, 1 << len(bits))
        for c, r in zip(self.components, result.components, strict=True):
            c.reindex(bits, offset, out=r)
        return result

    def view(
        self, start: int = 0, length: int | None = None
    ) -> PseudoMersenneExtensionVector:
        """See `FieldVector.view`."""
        return self._of(self.field, (c.view(start, length) for c in self.components))

    def chunk_length(self, live: int = 4) -> int:
        """See `FieldVector.chunk_length`; an element is one word per limb of
        each component."""
        return self.components[0].chunk_length(2 * max(live, 1))

    def chain_bytes(self, live: int = 4) -> int:
        """See `FieldVector.chain_bytes`."""
        return self.components[0].chain_bytes(2 * max(live, 1))

    @property
    def padding_unit(self) -> int:
        """See `FieldVector.padding_unit`."""
        return self.components[0].padding_unit

    # --- encoding and digests ---

    def _interleaved(self) -> PseudoMersenneVector:
        """The 2n coefficients as one vector over the prime field, those of
        an element next to each other."""
        return PseudoMersenneVector.interleave(*self.components)

    def to_bytes(self) -> bytes:
        """Every element's canonical encoding, end to end in order:
        ``len(self) * field.byte_length`` bytes. `from_bytes` reads them
        back."""
        return self._interleaved().to_bytes()

    @classmethod
    def from_bytes(
        cls, field: PseudoMersenneField, data: bytes | bytearray | memoryview
    ) -> PseudoMersenneExtensionVector:
        """Decode what `to_bytes` writes into a vector over ``field``.

        The length follows from the data. Raises ValueError for a length that
        is not a multiple of ``field.byte_length``, and for a coefficient at
        or above the prime.
        """
        width = field.byte_length
        if len(data) % width:
            raise ValueError(
                f"encoding must be a multiple of {width} bytes, got {len(data)}"
            )
        coefficients = PseudoMersenneVector.from_bytes(field.base, data)
        return cls._of(field, coefficients.split_even_odd())

    def hash(self) -> bytes:
        """BLAKE3 over every element's canonical encoding, in order, 32
        bytes."""
        return self._interleaved().hash()

    def hash_elements(self, group: int = 1, stride: int = 1) -> memoryview:
        """See `FieldVector.hash_elements`. A digest covers the canonical
        encodings of its elements."""
        return self._interleaved().hash_elements(2 * group, 2 * stride)

    def hash_columns(self, group: int = 1, stride: int = 1) -> memoryview:
        """See `FieldVector.hash_columns`. A digest covers the canonical
        encodings of its elements."""
        if (
            group < 1
            or stride < 1
            or stride % self.padding_unit
            or group * stride > len(self)
        ):
            # The front checks the arguments, and gathers short rows, which
            # no view can start at.
            return super().hash_columns(group, stride)
        # Row i of the matrix becomes two rows, the a_0 of its elements and
        # then the a_1, so a column holds each element's two coefficients one
        # after the other.
        rows = [
            c.view(i * stride, stride) for i in range(group) for c in self.components
        ]
        return PseudoMersenneVector.concat(rows).hash_columns(2 * group, stride)

    # --- sampling and equality ---

    def sample_random(self, seed: bytes, start: int = 0) -> None:
        """See `FieldVector.sample_random`. The coefficients of element ``i``
        of the sequence are the elements ``2 i`` and ``2 i + 1`` of the prime
        field's sequence from the same seed."""
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError(f"start must be an int, not {type(start).__name__}")
        draws = PseudoMersenneVector(self.field.base, 2 * len(self))
        draws.sample_random(seed, 2 * start)
        draws.split_even_odd(out=self.components)

    def __eq__(self, other: object) -> bool:
        """Equal length and equal elements, over the same field."""
        if not isinstance(other, PseudoMersenneExtensionVector):
            return NotImplemented
        return self.field == other.field and self.components == other.components

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __repr__(self) -> str:
        return f"PseudoMersenneExtensionVector(n={len(self)}, {self.field!r})"
