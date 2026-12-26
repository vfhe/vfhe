# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Vectors of `ExtensionField` elements, as d coefficient planes.

The plane layout -- coefficient j of every element contiguous -- is what makes
a vector worth having: each operation becomes a fixed number of calls into the
engine-tuned eltwise kernels over length-n runs, instead of n calls over one
d-word element. The words are 16 bits for a prime below 2^14 and 64 bits
otherwise (`ExtensionField.word_bytes`). The C side states the layout contract at the `FieldVector`
declaration in ``arith.h``; this module is what allocates buffers meeting it.
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from vfhe.arith._alloc import aligned64, aligned64_unset
from vfhe.arith.base import (
    FieldVector,
    _check_bit_field,
    _check_fold_product_sums,
    _check_reindex,
    _sample_positions,
    encode_product_sums,
    index_buffer,
    product_sums_fit_kernel,
)
from vfhe.util.bindings import ffi, lib

from .field import ExtensionFieldElement

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from vfhe.arith.base import FieldElement

    from .field import ExtensionField


def _check_coefficients(
    n: int, d: int, coefficients: Sequence[array | memoryview], start: int
) -> int:
    """The preconditions of `FieldVector.set_coefficients` on a vector of `n`
    elements of a degree-`d` extension; returns the number of elements."""
    if len(coefficients) != d:
        raise ValueError(f"expected {d} coefficient buffers, got {len(coefficients)}")
    count = None
    for buffer in coefficients:
        view = memoryview(buffer)
        if view.itemsize != 8 or view.format not in ("Q", "L"):
            raise TypeError("coefficients must be buffers of 64-bit unsigned integers")
        if count is None:
            count = len(view)
        elif len(view) != count:
            raise ValueError("the coefficient buffers differ in length")
    count = count or 0
    if not 0 <= start <= start + count <= n:
        raise ValueError(f"{count} elements from {start} into {n} elements")
    return count


class ExtensionFieldVector(FieldVector):
    """n elements of one `ExtensionField`, held in d coefficient planes."""

    #: The parent every element belongs to.
    field: ExtensionField

    def __init__(self, field: ExtensionField, values: int | Iterable) -> None:
        """
        Build from a length, or from a sequence of values.

        An int allocates that many zeros. A sequence builds one element per
        entry, each accepted in the forms `ExtensionFieldElement` takes: an element of
        the same field, an int, or a list of up to d coefficients.
        """
        self.field = field
        if isinstance(values, bool):
            raise TypeError("values is a length or a sequence, not a bool")
        if isinstance(values, int):
            if values < 0:
                raise ValueError(f"length must not be negative, got {values}")
            self._allocate(values, zeroed=True)
            return
        values = list(values)
        # Not zeroed: `_write_range` below writes every one of them.
        self._allocate(len(values))
        if values:
            self._write_range(0, values)

    def _allocate(self, n: int, zeroed: bool = False) -> None:
        """Reserve d padded planes and the struct the kernels read them from.

        **Undefined by default**, because almost every vector here is about to
        be written whole -- by a kernel, or by `_write_range`. `zeroed` is for
        the one case that is not: a caller asking for a vector of zeros.

        The padding past `n` is zeroed either way. The arithmetic reads and
        writes it, so it must hold reduced values whatever the data words
        hold; `field_vec_clear_padding` does it in one call over d planes
        rather than a slice assignment per plane from Python.
        """
        field = self.field
        self._n = n
        self._allocated_n = lib.field_vec_padded_length(n, field.mod)
        # Kept alive as attributes: the struct holds borrowed pointers into them.
        allocator = aligned64 if zeroed else aligned64_unset
        self._planes = [
            allocator(f"{field.word_type}[]", self._allocated_n) for _ in range(field.d)
        ]
        self._point_at(self._planes)
        if not zeroed:
            lib.field_vec_clear_padding(self._struct)

    def _point_at(self, planes: list) -> None:
        """Build the struct the kernels read this vector from: `_n` and
        `_allocated_n` elements of the field, coefficient ``j`` at
        ``planes[j]``. The planes hold the field's words, which decides the
        member of the struct that points at them."""
        field = self.field
        self._plane_ptrs = ffi.new(f"{field.word_type}*[]", planes)
        self._struct = ffi.new("FieldVector")
        if field.word_bytes == 2:
            self._struct.coeffs16 = self._plane_ptrs
        else:
            self._struct.coeffs = self._plane_ptrs
        self._struct.n = self._n
        self._struct.allocated_n = self._allocated_n
        self._struct.d = field.d
        self._struct.w = field.w
        self._struct.mod = field.mod

    def _like(self, n: int | None = None) -> ExtensionFieldVector:
        """A destination over the same field, this length unless told another.

        Left **unzeroed**: every caller here hands it straight to a kernel
        that writes all of it. That is the internal counterpart of
        `FieldVector(field, n)`, which does promise zeros -- so an operation
        producing a result uses this and a caller asking for a vector gets
        that one.
        """
        result = ExtensionFieldVector.__new__(ExtensionFieldVector)
        result.field = self.field
        result._allocate(self._n if n is None else n)
        return result

    def _coerce_element(self, value) -> ExtensionFieldElement:
        """Promote `value` to an element of this field, or raise."""
        if isinstance(value, ExtensionFieldElement):
            if value.field is not self.field:
                raise ValueError("element belongs to a different field")
            return value
        if isinstance(value, (int, list, tuple)) and not isinstance(value, bool):
            return ExtensionFieldElement(
                self.field, list(value) if not isinstance(value, int) else value
            )
        raise TypeError(f"cannot use {type(value).__name__} as a field element")

    def _write_range(self, start: int, values: list) -> None:
        """Transpose `values` into the planes with one call, not one per value.

        Plain integers take a shortcut. They are scalars of F_p, so only plane
        0 is nonzero, and a whole run of them goes in with one slice assignment
        per plane -- the copying then happens in C. The general path below
        builds an element per value, which is the right cost for a handful and
        the wrong one for a table of n constants: that was most of what
        building a code's twist tables used to spend.
        """
        d = self.field.d
        count = len(values)
        if count and all(type(value) is int for value in values):
            prime = self.field.prime
            self._planes[0][start : start + count] = [v % prime for v in values]
            zeros = [0] * count
            for j in range(1, d):
                self._planes[j][start : start + count] = zeros
            return
        flat = ffi.new("uint64_t[]", count * d)
        for i, value in enumerate(values):
            element = self._coerce_element(value)
            for j in range(d):
                flat[i * d + j] = element.value[j]
        lib.field_vec_set_range(self._struct, start, flat, count)

    def __len__(self) -> int:
        return self._n

    def __iter__(self):
        """Yield each element, in index order. Each is a copy (see `__getitem__`)."""
        for i in range(self._n):
            yield self[i]

    def __getitem__(self, index: int) -> ExtensionFieldElement:
        """
        The element at `index`, as a detached copy.

        Writing to the returned element does not touch the vector; assign
        through `__setitem__` to change one.
        """
        index = self._checked_index(index)
        out = ffi.new("uint64_t[]", self.field.d)
        lib.field_vec_get_element(out, self._struct, index)
        return ExtensionFieldElement(self.field, out)

    def __setitem__(self, index: int, value) -> None:
        """Replace the element at `index`."""
        index = self._checked_index(index)
        element = self._coerce_element(value)
        lib.field_vec_set_element(self._struct, index, element.value)

    def _checked_index(self, index: int) -> int:
        """Normalize a negative index and reject one out of range."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"index must be an int, not {type(index).__name__}")
        if index < 0:
            index += self._n
        if not 0 <= index < self._n:
            raise IndexError(f"index out of range for a vector of {self._n}")
        return index

    def to_list(self) -> list[ExtensionFieldElement]:
        """Every element, in index order."""
        d = self.field.d
        if self._n == 0:
            return []
        flat = ffi.new("uint64_t[]", self._n * d)
        lib.field_vec_get_range(flat, self._struct, 0, self._n)
        # One memmove an element rather than a word at a time: the d words are
        # already contiguous and adjacent in `flat`, so the split is a copy,
        # not a gather, and Python has no business doing it a word at a time.
        width = d * 8
        source = ffi.cast("char *", flat)
        elements = []
        for i in range(self._n):
            out = ffi.new("uint64_t[]", d)
            ffi.memmove(out, source + i * width, width)
            elements.append(ExtensionFieldElement(self.field, out))
        return elements

    def copy(self) -> ExtensionFieldVector:
        """An independent vector with the same contents."""
        result = self._like()
        lib.field_vec_copy(result._struct, self._struct)
        return result

    def set_uint64(
        self,
        values: array | memoryview,
        start: int = 0,
        shift: int = 0,
        width: int = 64,
        high: array | memoryview | None = None,
    ) -> None:
        """See `FieldVector.set_uint64`; one call for all the values."""
        count = _check_bit_field(self._n, values, start, shift, width, high)
        if count:
            lib.field_vec_set_uint64(
                self._struct,
                start,
                ffi.from_buffer("uint64_t[]", values),
                ffi.NULL if high is None else ffi.from_buffer("uint64_t[]", high),
                count,
                shift,
                width,
            )

    def to_uint64(self) -> array | None:
        """See `FieldVector.to_uint64`; one call for the whole vector."""
        out = array("Q", bytes(8 * self._n))
        if self._n and not lib.field_vec_get_uint64(
            ffi.from_buffer("uint64_t[]", out), self._struct
        ):
            return None
        return out

    def coefficients(self) -> list[array]:
        """See `FieldVector.coefficients`; one copy per coefficient."""
        width = self.field.word_bytes
        out = []
        for plane in self._plane_ptrs:
            words = memoryview(ffi.buffer(plane, width * self._n))
            out.append(array("Q", words.cast("H") if width == 2 else words.tobytes()))
        return out

    def set_coefficients(
        self, coefficients: Sequence[array | memoryview], start: int = 0
    ) -> None:
        """See `FieldVector.set_coefficients`; one call per coefficient."""
        count = _check_coefficients(self._n, self.field.d, coefficients, start)
        if count:
            for j, values in enumerate(coefficients):
                lib.field_vec_set_coefficient(
                    self._struct, j, start, ffi.from_buffer("uint64_t[]", values), count
                )

    def _destinations(
        self, out, n: int
    ) -> tuple[ExtensionFieldVector, ExtensionFieldVector]:
        """The two destinations `split_even_odd` writes, checked as a pair."""
        if out is None:
            return self._like(n), self._like(n)
        if not isinstance(out, tuple) or len(out) != 2:
            raise TypeError("out must be a pair of vectors, one per half")
        return self._destination(out[0], n), self._destination(out[1], n)

    def _destination(self, out, n: int | None = None) -> ExtensionFieldVector:
        """Where a result goes: `out` when given, a fresh vector otherwise.

        An `out` is what lets a chunked expression reuse one buffer instead of
        allocating per operation -- the half of the fusion story that `view`
        does not cover.
        """
        if out is None:
            return self._like(n)
        if not isinstance(out, ExtensionFieldVector):
            raise TypeError(f"out must be a FieldVector, not {type(out).__name__}")
        if out.field is not self.field:
            raise ValueError("out belongs to a different field")
        want = self._n if n is None else n
        if len(out) != want:
            raise ValueError(f"out holds {len(out)} elements, not {want}")
        return out

    def _is_subfield_table(self, other) -> bool:
        """Whether `other` is a vector over this field's prime subfield: the
        degree-1 field with the same prime, whose vectors hold one plane and
        whose products with this field's vectors are plane-wise."""
        return (
            isinstance(other, ExtensionFieldVector)
            and other.field is not self.field
            and other.field.d == 1
            and other.field.prime == self.field.prime
        )

    def _table(self, other, name: str, n: int | None = None) -> ExtensionFieldVector:
        """A table operand: a vector over this field or over its prime
        subfield, `n` elements long (this vector's length unless given)."""
        if not isinstance(other, ExtensionFieldVector):
            raise TypeError(f"{name} must be a FieldVector, not {type(other).__name__}")
        if other.field is not self.field and not self._is_subfield_table(other):
            raise ValueError(f"{name} belongs to a different field")
        want = self._n if n is None else n
        if len(other) != want:
            raise ValueError(f"{name} holds {len(other)} elements, not {want}")
        return other

    def _binary(self, other, vector_kernel, scalar_kernel, out=None, plane_kernel=None):
        """Apply the elementwise kernel, or the broadcast one for an element
        -- or, for an operation that has one, the plane kernel for a vector
        over the prime subfield."""
        result = self._destination(out)
        if isinstance(other, ExtensionFieldVector):
            if plane_kernel is not None and self._is_subfield_table(other):
                self._table(other, "other")
                plane_kernel(result._struct, self._struct, other._struct)
                return result
            if other.field is not self.field:
                raise ValueError("vectors belong to different fields")
            if len(other) != self._n:
                raise ValueError(f"length mismatch: {self._n} and {len(other)}")
            vector_kernel(result._struct, self._struct, other._struct)
            return result
        element = self._coerce_element(other)
        scalar_kernel(result._struct, self._struct, element.value)
        return result

    def add(self, other, out=None) -> ExtensionFieldVector:
        """`self + other` into `out` when given -- `__add__` with a destination."""
        return self._binary(other, lib.field_vec_add, lib.field_vec_add_scalar, out)

    def sub(self, other, out=None) -> ExtensionFieldVector:
        """`self - other` into `out` when given."""
        return self._binary(other, lib.field_vec_sub, lib.field_vec_sub_scalar, out)

    def mul(self, other, out=None) -> ExtensionFieldVector:
        """`self * other` into `out` when given."""
        return self._binary(
            other, lib.field_vec_mul, lib.field_vec_scale, out, lib.field_vec_mul_plane
        )

    def rsub(self, other, out=None) -> ExtensionFieldVector:
        """`other - self` for one element `other`, in one pass."""
        element = self._coerce_element(other)
        result = self._destination(out)
        lib.field_vec_scalar_sub(result._struct, element.value, self._struct)
        return result

    def neg(self, out=None) -> ExtensionFieldVector:
        """`-self` into `out` when given."""
        result = self._destination(out)
        lib.field_vec_neg(result._struct, self._struct)
        return result

    def fma(self, b, c, out=None) -> ExtensionFieldVector:
        """`self + b * c`, the product formed and consumed in one pass.

        Four streams through memory rather than the six a multiply and an add
        take, and no intermediate vector at all. `c` is a vector or one
        element; with `out` and `view` it is what makes a chunked expression
        allocation-free.
        """
        if not isinstance(b, ExtensionFieldVector):
            raise TypeError(f"b must be a FieldVector, not {type(b).__name__}")
        if b.field is not self.field:
            raise ValueError("vectors belong to different fields")
        if len(b) != self._n:
            raise ValueError(f"length mismatch: {self._n} and {len(b)}")
        result = self._destination(out)
        if isinstance(c, ExtensionFieldVector):
            self._table(c, "c")
            if self._is_subfield_table(c):
                lib.field_vec_fma_plane(
                    result._struct, self._struct, b._struct, c._struct
                )
            else:
                lib.field_vec_fma(result._struct, self._struct, b._struct, c._struct)
        else:
            element = self._coerce_element(c)
            lib.field_vec_fma_scalar(
                result._struct, self._struct, b._struct, element.value
            )
        return result

    def __add__(self, other) -> ExtensionFieldVector:
        """Elementwise sum, or the sum with one element broadcast."""
        return self._binary(other, lib.field_vec_add, lib.field_vec_add_scalar)

    def __radd__(self, other) -> ExtensionFieldVector:
        """``other + self``; addition commutes, so this is `__add__`."""
        return self.__add__(other)

    def __sub__(self, other) -> ExtensionFieldVector:
        """Elementwise difference, or the difference with one element."""
        return self._binary(other, lib.field_vec_sub, lib.field_vec_sub_scalar)

    def __rsub__(self, other) -> ExtensionFieldVector:
        """
        ``other - self``, where `other` is one element.

        NOT symmetric with `__sub__`: subtraction does not commute, so this is
        the reversed-operand kernel rather than a delegation.
        """
        return self.rsub(other)

    def __neg__(self) -> ExtensionFieldVector:
        """Elementwise negation."""
        result = self._like()
        lib.field_vec_neg(result._struct, self._struct)
        return result

    def __mul__(self, other) -> ExtensionFieldVector:
        """
        The elementwise (Hadamard) product, or the product with one element.

        A vector operand multiplies position by position; an element (or an
        int) multiplies every position, the same as `scale`.
        """
        return self._binary(
            other, lib.field_vec_mul, lib.field_vec_scale, None, lib.field_vec_mul_plane
        )

    def __rmul__(self, other) -> ExtensionFieldVector:
        """``other * self``; multiplication commutes, so this is `__mul__`."""
        return self.__mul__(other)

    def scale(self, value, out=None) -> ExtensionFieldVector:
        """Every element multiplied by one field element, into `out` when given."""
        element = self._coerce_element(value)
        result = self._destination(out)
        lib.field_vec_scale(result._struct, self._struct, element.value)
        return result

    def sum(self) -> ExtensionFieldElement:
        """The sum of every element; zero for an empty vector."""
        out = ffi.new("uint64_t[]", self.field.d)
        lib.field_vec_sum(out, self._struct)
        return ExtensionFieldElement(self.field, out)

    def inverse(self) -> ExtensionFieldVector:
        """
        The elementwise inverse, by Montgomery's trick.

        One inversion and three multiplications per element rather than n
        inversions. Raises ValueError if any element is zero.
        """
        result = self._like()
        if lib.field_vec_inv(result._struct, self._struct) == 0:
            raise ValueError("vector contains an element that is not invertible")
        return result

    def split_even_odd(
        self,
        block: int = 1,
        out: tuple[ExtensionFieldVector, ExtensionFieldVector] | None = None,
    ) -> tuple[ExtensionFieldVector, ExtensionFieldVector]:
        """
        Deinterleave into the even-indexed and odd-indexed halves.

        Requires an even length; each half holds n / 2 elements. `block`
        deinterleaves runs of that many elements instead of single ones.
        """
        block = self._checked_block(block)
        half = self._n // 2
        even, odd = self._destinations(out, half)
        lib.field_vec_split_blocks(even._struct, odd._struct, self._struct, block)
        return even, odd

    def fold_twisted(self, untwist, r, out=None) -> ExtensionFieldVector:
        """`FieldVector.fold_twisted`, which documents the operation,
        computed by the native kernel `field_vec_fold_twisted` in one call.
        `untwist` may be a vector over this field or over its prime
        subfield."""
        half = len(self) // 2
        self._table(untwist, "untwist", half)
        result = self._destination(out, half)
        lib.field_vec_fold_twisted(
            result._struct,
            self._struct,
            untwist._struct,
            self._coerce_element(r).value,
        )
        return result

    def fold_twisted_blocks(self, untwist, r, out=None) -> ExtensionFieldVector:
        """`FieldVector.fold_twisted_blocks`, which documents the operation,
        computed by the native kernel `field_vec_fold_twisted_blocks` in one
        call. `untwist` may be a vector over this field or over its prime
        subfield; `r` is a vector over this field."""
        m, count = len(untwist), len(r)
        if self._n != 2 * m * count:
            raise ValueError(f"{self._n} elements are not {count} blocks of 2 * {m}")
        self._table(untwist, "untwist", m)
        if not isinstance(r, ExtensionFieldVector) or r.field is not self.field:
            raise ValueError("r must be a vector over this field")
        result = self._destination(out, m * count)
        lib.field_vec_fold_twisted_blocks(
            result._struct, self._struct, untwist._struct, r._struct
        )
        return result

    @staticmethod
    def fma_interleave(a, b, c_even, c_odd, out=None) -> ExtensionFieldVector:
        """`a + b * c_even` and `a + b * c_odd`, interleaved into one vector."""
        if not isinstance(a, ExtensionFieldVector) or not isinstance(
            b, ExtensionFieldVector
        ):
            raise TypeError("fma_interleave takes two ExtensionFieldVectors")
        if b.field is not a.field:
            raise ValueError("operands belong to different fields")
        if len(b) != len(a):
            raise ValueError(f"length mismatch: {len(a)} and {len(b)}")
        result = a._destination(out, 2 * len(a))
        multipliers = []
        for name, c in (("c_even", c_even), ("c_odd", c_odd)):
            if isinstance(c, ExtensionFieldVector):
                if c.field is not a.field:
                    raise ValueError(f"{name} belongs to a different field")
                if len(c) != len(a):
                    raise ValueError(f"{name} holds {len(c)} elements, not {len(a)}")
                multipliers += [c._struct, ffi.NULL]
            else:
                multipliers += [ffi.NULL, a._coerce_element(c).value]
        lib.field_vec_fma_interleave(result._struct, a._struct, b._struct, *multipliers)
        return result

    @staticmethod
    def lift_twisted(a, b, twist, out=None) -> ExtensionFieldVector:
        """`FieldVector.lift_twisted`, which documents the operation,
        computed by the native kernel `field_vec_lift_twisted` in one call.
        The kernel forms each product once per pair, reads a short table
        cyclically without copying it, and writes each pair while it is still
        in cache. `twist` may be a vector over this field or over its prime
        subfield."""
        if not isinstance(a, ExtensionFieldVector) or not isinstance(
            b, ExtensionFieldVector
        ):
            raise TypeError("lift_twisted takes two ExtensionFieldVectors")
        if b.field is not a.field:
            raise ValueError("operands belong to different fields")
        if len(b) != len(a):
            raise ValueError(f"length mismatch: {len(a)} and {len(b)}")
        if not isinstance(twist, ExtensionFieldVector):
            raise TypeError("twist must be a FieldVector")
        period = len(twist)
        if period == 0 or len(a) % period:
            raise ValueError(f"a table of {period} does not divide {len(a)} positions")
        a._table(twist, "twist", period)
        # The kernel reads a repeated table by whole 64-byte vectors.
        group = 64 // a.field.word_bytes
        if period < len(a) and (period % group or period & (period - 1)):
            # Too short or too ragged for the kernel to read cyclically: a
            # tiled table, lifted to this field if it is a subfield one.
            table = twist
            if a._is_subfield_table(table):
                table = ExtensionFieldVector(a.field, [int(e) for e in table])
            table = ExtensionFieldVector.concat([table] * (len(a) // period))
            return ExtensionFieldVector.fma_interleave(a, b, table, -table, out)
        result = a._destination(out, 2 * len(a))
        lib.field_vec_lift_twisted(
            result._struct, a._struct, b._struct, twist._struct, period
        )
        return result

    @staticmethod
    def interleave(even, odd, out=None) -> ExtensionFieldVector:
        """Even positions from `even`, odd from `odd`: the inverse of `split_even_odd`."""
        if not isinstance(even, ExtensionFieldVector) or not isinstance(
            odd, ExtensionFieldVector
        ):
            raise TypeError("interleave takes two ExtensionFieldVectors")
        if even.field is not odd.field:
            raise ValueError("cannot interleave vectors over different fields")
        if len(even) != len(odd):
            raise ValueError(f"length mismatch: {len(even)} and {len(odd)}")
        result = even._destination(out, 2 * len(even))
        lib.field_vec_interleave(result._struct, even._struct, odd._struct)
        return result

    @staticmethod
    def concat(vectors: list, out=None) -> ExtensionFieldVector:
        """One vector holding every element of `vectors`, in order."""
        vectors = list(vectors)
        if not vectors:
            raise ValueError("concat needs at least one vector")
        first = vectors[0]
        for vector in vectors:
            if not isinstance(vector, ExtensionFieldVector):
                raise TypeError(f"cannot concatenate a {type(vector).__name__}")
            if vector.field is not first.field:
                raise ValueError("cannot concatenate vectors over different fields")
        result = first._destination(out, sum(len(v) for v in vectors))
        parts = ffi.new("FieldVector[]", [v._struct for v in vectors])
        lib.field_vec_concat(result._struct, parts, len(vectors))
        return result

    def query(self, indices) -> ExtensionFieldVector:
        """The elements at `indices`, gathered, as `FieldVector.query`
        documents."""
        view = index_buffer(indices)
        if view is None:
            positions = [self._checked_index(i) for i in indices]
            result = self._like(len(positions))
            if positions:
                # _checked_index has already rejected everything out of range,
                # so the kernel's own answer cannot be false here.
                lib.field_vec_gather(
                    result._struct,
                    self._struct,
                    ffi.new("uint64_t[]", positions),
                    len(positions),
                )
            return result

        # Already the kernel's layout: nothing copied, and the bound tested
        # there rather than once per index here.
        count = len(view)
        result = self._like(count)
        if count and not lib.field_vec_gather(
            result._struct, self._struct, ffi.from_buffer("uint64_t[]", view), count
        ):
            raise IndexError(
                f"index out of range for a vector of {self._n}: "
                f"{next(i for i in view if i >= self._n)}"
            )
        return result

    def reindex(self, bits, offset: int = 0, out=None) -> ExtensionFieldVector:
        """Read this vector through a map of index bits, as
        `FieldVector.reindex` documents, in one native pass."""
        checked = _check_reindex(bits, offset, self._n)
        if out is self:
            raise ValueError("reindex cannot write over the vector it reads")
        result = self._destination(out, 1 << len(checked))
        # Checked above, so the kernel cannot refuse it.
        lib.field_vec_reindex(
            result._struct,
            self._struct,
            ffi.new("int64_t[]", checked),
            len(checked),
            offset,
        )
        return result

    def fold(self, r, block: int = 1) -> ExtensionFieldVector:
        """``lo + r * (hi - lo)`` per pair, in one kernel pass.

        The pair partner sits `block` positions away -- adjacent by default,
        the two halves at ``block = n // 2``.
        """
        block = self._checked_block(block)
        element = self._coerce_element(r)
        result = self._like(self._n // 2)
        lib.field_vec_fold_blocks(result._struct, self._struct, block, element.value)
        return result

    def _check_partner(self, other: FieldVector, name: str) -> None:
        """Check that `other` is a vector over this field and of this
        vector's length, as the inner products of the two folds need."""
        if not isinstance(other, ExtensionFieldVector):
            raise TypeError(f"{name} takes an ExtensionFieldVector")
        if other.field is not self.field:
            raise ValueError("vectors belong to different fields")
        if len(other) != self._n:
            raise ValueError(f"length mismatch: {self._n} and {len(other)}")

    def fold_inner_products(self, other: FieldVector) -> tuple:
        """Compute `FieldVector.fold_inner_products` (documented there) with
        the native kernel `field_vec_fold_inner_products`, in one pass over
        both vectors.

        A field of degree above `FIELD_FOLD_MAX_DEGREE` takes the front's
        whole-vector body instead.
        """
        self._check_partner(other, "fold_inner_products")
        self._checked_block(1)
        if self.field.d > lib.FIELD_FOLD_MAX_DEGREE:
            return FieldVector.fold_inner_products(self, other)
        evals = [self._new_value() for _ in range(3)]
        lib.field_vec_fold_inner_products(*evals, self._struct, other._struct)
        return tuple(ExtensionFieldElement(self.field, value) for value in evals)

    def fold_and_inner_products(
        self, other: FieldVector, r: FieldElement | int
    ) -> tuple:
        """Compute `FieldVector.fold_and_inner_products` (documented there)
        with the native kernel `field_vec_fold_and_inner_products`, in one
        pass over both vectors.

        A field of degree above `FIELD_FOLD_MAX_DEGREE` makes the separate
        calls instead: the two folds, then their inner products.
        """
        self._check_partner(other, "fold_and_inner_products")
        if self._n % 4:
            raise ValueError(f"length {self._n} is not a multiple of 4")
        if self.field.d > lib.FIELD_FOLD_MAX_DEGREE:
            return FieldVector.fold_and_inner_products(self, other, r)
        element = self._coerce_element(r)
        a, b = self._like(self._n // 2), self._like(self._n // 2)
        evals = [self._new_value() for _ in range(3)]
        lib.field_vec_fold_and_inner_products(
            a._struct, b._struct, *evals, self._struct, other._struct, element.value
        )
        return a, b, tuple(ExtensionFieldElement(self.field, value) for value in evals)

    @staticmethod
    def fold_product_sums(
        tables: list, sums: list, nodes: int, weights: FieldVector | None = None
    ) -> list[tuple]:
        """Compute `FieldVector.fold_product_sums` (documented there) with
        the native kernel `field_vec_fold_product_sums`, in one pass over the
        tables.

        A shape or a degree past the kernel's bounds (the `FIELD_FOLD_MAX_*`
        constants of `arith.h`), or an empty list of sums, takes the front's
        whole-vector body instead.
        """
        tables = list(tables)
        _check_fold_product_sums(tables, sums, nodes, weights)
        shape = _encode_for_kernel(tables, sums, nodes, weights)
        if shape is None:
            return FieldVector._fold_product_sums(tables, sums, nodes, weights)
        first = tables[0]
        evals = [first._new_value() for _ in range(len(sums) * nodes)]
        lib.field_vec_fold_product_sums(
            ffi.new("uint64_t *[]", evals),
            ffi.new("FieldVector[]", [t._struct for t in tables]),
            len(tables),
            ffi.from_buffer("uint64_t[]", shape),
            nodes,
            ffi.NULL if weights is None else weights._struct,
        )
        return _wrap_sums(first.field, evals, len(sums), nodes)

    @staticmethod
    def fold_and_product_sums(
        tables: list,
        r: FieldElement | int,
        sums: list,
        nodes: int,
        weights: FieldVector | None = None,
    ) -> tuple:
        """Compute `FieldVector.fold_and_product_sums` (documented there)
        with the native kernel `field_vec_fold_and_product_sums`, in one pass
        over the tables.

        A shape or a degree past the kernel's bounds, or an empty list of
        sums, makes the separate calls instead: the folds, then their product
        sums.
        """
        tables = list(tables)
        _check_fold_product_sums(tables, sums, nodes, None)
        first = tables[0]
        if len(first) % 4:
            raise ValueError(f"length {len(first)} is not a multiple of 4")
        half = len(first) // 2
        if weights is not None and len(weights) != half // 2:
            raise ValueError(f"{len(weights)} weights for {half // 2} pairs")
        shape = _encode_for_kernel(tables, sums, nodes, weights)
        if shape is None:
            folded = [t.fold(r) for t in tables]
            return folded, FieldVector._fold_product_sums(folded, sums, nodes, weights)
        element = first._coerce_element(r)
        folded = [first._like(half) for _ in tables]
        evals = [first._new_value() for _ in range(len(sums) * nodes)]
        lib.field_vec_fold_and_product_sums(
            ffi.new("FieldVector[]", [t._struct for t in folded]),
            ffi.new("uint64_t *[]", evals),
            ffi.new("FieldVector[]", [t._struct for t in tables]),
            len(tables),
            element.value,
            ffi.from_buffer("uint64_t[]", shape),
            nodes,
            ffi.NULL if weights is None else weights._struct,
        )
        return folded, _wrap_sums(first.field, evals, len(sums), nodes)

    def _new_value(self):
        """A zeroed native buffer of one element's d coefficients."""
        return ffi.new("uint64_t[]", self.field.d)

    def chunk_length(self, live: int = 4) -> int:
        """`FieldVector.chunk_length`, with an element taking d words, one
        per coefficient plane. Whole cache lines of a plane, except for a
        chunk that is the whole vector."""
        width = self.field.word_bytes
        length = self._chunk_length(self.field.d * width, live)
        line = 64 // width
        return length if length < line or length == self._n else length // line * line

    def chain_bytes(self, live: int = 4) -> int:
        """`FieldVector.chain_bytes`, with an element taking d words, one per
        coefficient plane."""
        return len(self) * self.field.d * self.field.word_bytes * max(live, 1)

    @property
    def padding_unit(self) -> int:
        """The unit `FieldVector.padding_unit` describes: the 8 words of a
        64-byte vector for the 64-bit planes, whose kernels work on whole
        vectors, and 1 for the 16-bit ones, whose kernels need no alignment
        and stop at the last element."""
        return 1 if self.field.word_bytes == 2 else 8

    def view(self, start: int = 0, length: int | None = None) -> ExtensionFieldVector:
        """`length` elements from `start`, over this vector's own planes.

        `FieldVector.view` states what `start` and `length` must satisfy
        against `padding_unit`. The view holds a reference to this vector, so
        the planes outlive it.
        """
        start, length = self._checked_view(start, length, self.padding_unit)
        result = ExtensionFieldVector.__new__(ExtensionFieldVector)
        result.field = self.field
        result._n = length
        result._allocated_n = lib.field_vec_padded_length(length, self.field.mod)
        # The planes are the parent's, offset from where the parent itself
        # reads them -- a view of a view starts where that view does, not at
        # the buffers' beginning. `_planes` holds the buffers alive rather
        # than owning any.
        result._planes = self._planes
        result._point_at([plane + start for plane in self._plane_ptrs])
        return result

    def frobenius(self, k: int = 1) -> ExtensionFieldVector:
        """`ExtensionFieldElement.frobenius` on every element, as the d
        whole-plane scalings it is."""
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, not {type(k).__name__}")
        if k < 0:
            raise ValueError("k must not be negative; the group is cyclic of order d")
        result = self._like()
        lib.field_vec_frobenius(result._struct, self._struct, k)
        return result

    def sample_random_at(self, seed: bytes, indices) -> None:
        """`FieldVector.sample_random_at`, which documents the operation."""
        view = index_buffer(indices)
        if view is None:
            positions = _sample_positions(indices, self._n)
            buffer = ffi.new("uint64_t[]", positions) if positions else ffi.NULL
        else:
            if len(view) != self._n:
                raise ValueError(f"expected {self._n} indices, got {len(view)}")
            buffer = ffi.from_buffer("uint64_t[]", view) if self._n else ffi.NULL
        if self._n:
            lib.field_vec_sample_random_at(
                self._struct, seed, len(seed), buffer, self._n
            )

    def sample_random(self, seed: bytes, start: int = 0) -> None:
        """Fill with uniform elements drawn from `seed`, in place, taking the
        sequence from position `start`."""
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError(f"start must be an int, not {type(start).__name__}")
        if start < 0:
            raise ValueError(f"start must not be negative, got {start}")
        lib.field_vec_sample_random(self._struct, seed, len(seed), start)

    def hash(self) -> bytes:
        """BLAKE3 over every element in index order, 32 bytes."""
        out = ffi.new("uint8_t[32]")
        lib.field_vec_hash(out, self._struct)
        return bytes(out)

    def _digests(self, count: int, kernel, group: int, stride: int) -> memoryview:
        """The kernel's own output buffer, viewed rather than copied.

        It already writes one digest per window, contiguously, which is the
        packed layout `FieldVector.hash_elements` and `hash_columns` document,
        so there is nothing to do but hand it over. The view holds the buffer alive and is read-only, which
        is what makes it safe to pass somewhere that will not copy it either.
        """
        if count == 0:
            return memoryview(b"")
        out = ffi.new("uint8_t[]", count * 32)
        kernel(out, self._struct, group, stride)
        return memoryview(ffi.buffer(out)).toreadonly()

    def hash_elements(self, group: int = 1, stride: int = 1) -> memoryview:
        """Every window's digest, packed, as `FieldVector.hash_elements`
        documents."""
        if group < 1 or stride < 1:
            raise ValueError(
                f"group and stride must be positive, got {group}, {stride}"
            )
        count = lib.field_vec_hash_count(self._struct, group, stride)
        return self._digests(count, lib.field_vec_hash_elements, group, stride)

    def hash_columns(self, group: int = 1, stride: int = 1) -> memoryview:
        """Every column's digest, packed, as `FieldVector.hash_columns`
        documents."""
        if group < 1 or stride < 1:
            raise ValueError(
                f"group and stride must be positive, got {group}, {stride}"
            )
        count = lib.field_vec_hash_column_count(self._struct, group, stride)
        return self._digests(count, lib.field_vec_hash_columns, group, stride)

    def __eq__(self, other: object) -> bool:
        """Equal length and equal elements, over the same field."""
        if not isinstance(other, ExtensionFieldVector):
            return NotImplemented
        if other.field is not self.field:
            return False
        return bool(lib.field_vec_is_equal(self._struct, other._struct))

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __repr__(self) -> str:
        return f"ExtensionFieldVector(n={self._n}, d={self.field.d})"


def _encode_for_kernel(
    tables: list, sums: list, nodes: int, weights: FieldVector | None
) -> array | None:
    """Encode `sums` for the native kernel `field_vec_fold_product_sums`,
    or return None when the kernel cannot take the call, which then runs the
    front's generic body.

    The kernel cannot take it when an operand is not an extension-field
    vector over the tables' field, when the field's degree is above
    `FIELD_FOLD_MAX_DEGREE`, or when the call does not fit the kernel's
    limits (`product_sums_fit_kernel`). The encoding is
    `encode_product_sums`'s.
    """
    operands = tables if weights is None else [*tables, weights]
    if not all(isinstance(v, ExtensionFieldVector) for v in operands):
        return None
    field = tables[0].field
    if any(v.field is not field for v in operands):
        return None
    if field.d > lib.FIELD_FOLD_MAX_DEGREE:
        return None
    limits = (
        lib.FIELD_FOLD_MAX_TABLES,
        lib.FIELD_FOLD_MAX_NODES,
        lib.FIELD_FOLD_MAX_SUMS,
        lib.FIELD_FOLD_MAX_PRODUCTS,
        lib.FIELD_FOLD_MAX_FACTORS,
    )
    if not product_sums_fit_kernel(tables, sums, nodes, limits):
        return None
    return encode_product_sums(sums)


def _wrap_sums(
    field: ExtensionField, evals: list, count: int, nodes: int
) -> list[tuple]:
    """Wrap the kernel's output buffers `evals` as field elements: `count`
    sums, one tuple of `nodes` elements each, in the order of the sums the
    kernel was given."""
    return [
        tuple(ExtensionFieldElement(field, evals[s * nodes + t]) for t in range(nodes))
        for s in range(count)
    ]
