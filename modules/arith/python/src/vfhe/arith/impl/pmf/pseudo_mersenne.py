# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""
Arithmetic over a pseudo-Mersenne prime p = 2^n - c (the Crandall family), and
over its quadratic extension.

Representation contract, mirrored by the C side and relied upon by the tuned
AVX-512 IFMA kernels:

- An element is ``_LANES`` uint64 words -- one zmm register -- holding
  ``L = ceil(n / 52)`` limbs of 52 bits in lanes ``0..L-1``, little-endian.
  Lanes ``L.._LANES-1`` are ALWAYS zero.
- Buffers are 64-byte aligned, so the tuned engine can load an element as a
  single ``__m512i``.
- Every operation returns a CANONICAL result: value in ``[0, p)``, every limb
  below 2^52, padding lanes zero. Lazy reduction is deliberately not offered --
  IFMA truncates both multiplicands to 52 bits, so carrying back below 2^52
  after a multiply is a hardware requirement, not a policy choice.
- Reduction folds on ``2^(52L) == e (mod p)`` with ``e = c << (52L - n)``. That
  ``e`` must fit one limb is what bounds ``c``, and hence which ``n`` are usable.

None of this is constant-time: exponents and seeds are public values.

An element ``a_0 + a_1 x`` of the extension ``F_p[x]/(x^2 - w)`` is its two
coefficients, elements of F_p, and its arithmetic is the kernels above applied
to them.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vfhe.arith._alloc import aligned64
from vfhe.arith.base import Field, FieldElement
from vfhe.arith.number_theory import (
    gen_pseudo_mersenne_prime,
    is_irreducible_binomial,
    is_prime,
)
from vfhe.arith.registry import register
from vfhe.arith.spec import Capability, Constraints, Spec
from vfhe.crypto import hash_bytes
from vfhe.util.bindings import ffi, lib

if TYPE_CHECKING:
    from collections.abc import Sequence


_LIMB_BITS = 52
_LIMB_MASK = (1 << _LIMB_BITS) - 1
_LANES = 8
_SUPPORTED_LIMBS = (2, 3, 4, 5, 6)


def _layout(bits: int) -> tuple[int, int]:
    """
    Return ``(limbs, shift)`` for an ``n``-bit pseudo-Mersenne prime.

    ``limbs = ceil(bits / 52)`` and ``shift = 52 * limbs - bits``. Raises
    ValueError when no kernel covers that limb count.
    """
    limbs = -(-bits // _LIMB_BITS)
    if limbs not in _SUPPORTED_LIMBS:
        windows = ", ".join(
            f"{ell} limbs: n in {_LIMB_BITS * (ell - 1) + 1}..{_LIMB_BITS * ell}"
            for ell in _SUPPORTED_LIMBS
        )
        raise ValueError(f"n={bits} needs {limbs} limbs; only {windows} have kernels")
    return limbs, _LIMB_BITS * limbs - bits


def is_pseudo_mersenne(modulus: int) -> bool:
    """Whether ``modulus`` is a pseudo-Mersenne the kernels here cover.

    True when ``modulus = 2^n - c`` needs a supported limb count and the fold
    constant ``c << shift`` fits one 52-bit limb -- the structural test
    `Field` applies before routing a modulus to this implementation.
    Primality is not checked; the constructor does that.
    """
    bits = modulus.bit_length()
    limbs = -(-bits // _LIMB_BITS)
    if limbs not in _SUPPORTED_LIMBS:
        return False
    shift = _LIMB_BITS * limbs - bits
    c = (1 << bits) - modulus
    return (c << shift) >> _LIMB_BITS == 0


def _pack_into(buf, value: int, limbs: int) -> None:
    """Write ``value`` into ``buf`` as ``limbs`` 52-bit limbs, zeroing the rest."""
    for i in range(limbs):
        buf[i] = (value >> (i * _LIMB_BITS)) & _LIMB_MASK
    for i in range(limbs, _LANES):
        buf[i] = 0


def _unpack(buf, limbs: int) -> int:
    """Recombine ``limbs`` 52-bit limbs of ``buf`` into an integer."""
    return sum(int(buf[i]) << (i * _LIMB_BITS) for i in range(limbs))


class PseudoMersenneField(Field):
    """F_p for a pseudo-Mersenne prime p, or its quadratic extension
    F_(p^2), with the kernels in C.

    For example, over a prime of 100 bits::

        base = PseudoMersenneField.generate(100, two_adicity=22)
        field = PseudoMersenneField(base.prime, degree=2)
        x = FieldElement(field, [0, 1])
        assert x * x == field(field.w) and field.base == base
    """

    #: 0, 1 and 2 as elements, built once with the field.
    zero: Any
    one: Any
    two: Any

    #: The prime field F_p: the field itself when `degree` is 1.
    base: PseudoMersenneField

    #: The constant of the defining polynomial ``x^2 - w``, below the prime; 0
    #: when `degree` is 1.
    w: int

    def __init__(self, modulus: int, degree: int = 1, w: int | None = None) -> None:
        """
        Build the field for an explicit prime.

        Raises ValueError for a prime whose bit-length has no kernel, for one
        whose fold constant ``e = c << shift`` does not fit a 52-bit limb,
        for a degree other than 1 and 2, and for a ``w`` that is a square
        modulo the prime, for which ``x^2 - w`` defines no field, or that is
        not below ``2^52``, which the kernels need.
        Primality is checked with ``number_theory.is_prime``, a fixed-base
        probable-prime test -- adequate for primes from our own generator,
        not a defence against a hostile ``p``.

        :param modulus: The prime p.
        :param degree: 1 for F_p, 2 for its quadratic extension.
        :param w: The constant of the defining polynomial ``x^2 - w``, taken
            modulo the prime. By default the least one that defines a field:
            the least quadratic non-residue. Ignored when ``degree`` is 1.
        """
        if degree not in (1, 2):
            raise ValueError(
                f"degree={degree} is not supported over a pseudo-Mersenne prime; "
                "the degree is 1 or 2"
            )
        if not isinstance(modulus, int) or isinstance(modulus, bool):
            raise TypeError(f"modulus must be an int, not {type(modulus).__name__}")
        if modulus <= 2:
            raise ValueError(f"modulus={modulus} must exceed 2")

        self.bits = modulus.bit_length()
        self.limbs, self.shift = _layout(self.bits)
        self.prime = modulus
        self.c = (1 << self.bits) - modulus
        self.lanes = _LANES

        # The bound that actually matters is on the fold constant, not on c.
        c_bits = self.bits - _LIMB_BITS * (self.limbs - 1)
        self.fold = self.c << self.shift
        if self.fold >> _LIMB_BITS:
            raise ValueError(
                f"c={self.c} exceeds {c_bits} bits, so the fold constant "
                f"c << {self.shift} = {self.fold} would not fit a 52-bit limb; "
                f"for n={self.bits} the reduction needs c < 2**{c_bits}"
            )
        if not is_prime(modulus):
            raise ValueError(f"modulus={modulus} is not prime")

        # Memoized on demand: the least quadratic non-residue, the roots of
        # unity by order, the transform plans by length, and the inverse of
        # k! by k (`lagrange_interpolate`).
        self._non_residue: int | None = None
        self._roots: dict[int, Any] = {}
        self._plans: dict[int, Any] = {}
        self._inverse_factorials: dict[int, PseudoMersenneElement] = {}

        self.d = self.degree = degree
        self.w = 0
        if degree == 1:
            self.base = self
            params = lib.pmf_new_params(self.bits, self.c)
            if params == ffi.NULL:
                raise ValueError(
                    f"C rejected n={self.bits}, c={self.c}; see stderr for the reason"
                )
            # The extension has none: a kernel runs on its base field.
            self._params = ffi.gc(params, lib.pmf_free_params)
            if lib.pmf_limbs(self._params) != self.limbs:
                raise RuntimeError("C and Python disagree on the limb count")
        else:
            self.base = PseudoMersenneField(modulus)
            self.w = self._quadratic_non_residue() if w is None else w % modulus
            if not is_irreducible_binomial(modulus, degree, self.w):
                raise ValueError(
                    f"w={self.w} is a square modulo the prime, so x^2 - w does "
                    "not define a field"
                )
            if self.w >> _LIMB_BITS:
                raise ValueError(f"w={self.w} is not below 2^{_LIMB_BITS}")
            self.spec = _PMF_EXTENSION

        self.zero = self(0)
        self.one = self(1)
        self.two = self(2)

    @property
    def order(self) -> int:
        return self.prime**self.degree

    @property
    def two_adicity(self) -> int:
        """
        The largest ``k`` with ``2^k`` dividing ``p - 1``.

        It bounds the roots of unity available: `root_of_unity` exists for
        orders up to ``2^k``, and a negacyclic transform of length ``n``
        needs order ``2n``, so the longest is ``2^(k - 1)``.
        """
        below = self.prime - 1
        return (below & -below).bit_length() - 1

    @classmethod
    def generate(
        cls,
        bits: int,
        two_adicity: int = 0,
        max_two_adicity: int | None = None,
        degree: int = 1,
    ) -> PseudoMersenneField:
        """
        Search for a suitable prime of the given bit-length and build the field
        of that ``degree`` over it.

        Delegates to ``number_theory.gen_pseudo_mersenne_prime``, bounding ``c``
        by ``52 - shift`` bits rather than the default 52 -- the real constraint
        is on the fold constant ``c << shift``, not on ``c`` alone.

        The achievable 2-adicity falls off sharply as ``bits`` moves below
        ``52 * limbs``, because the budget for ``c`` is only
        ``bits - 52 * (limbs - 1)`` bits wide. ``bits`` of 104, 156, 208, 260
        and 312 (2 to 6 limbs) are the roomiest choices.
        """
        _, shift = _layout(bits)
        prime = gen_pseudo_mersenne_prime(
            bits,
            two_adicity,
            max_two_adicity=max_two_adicity,
            max_c_bits=_LIMB_BITS - shift,
        )
        return cls(prime, degree)

    def __call__(self, value: int) -> Any:
        """Reduce an integer into the field."""
        if self.degree == 1:
            return PseudoMersenneElement(self, value)
        return PseudoMersenneExtensionElement(self, value)

    @property
    def byte_length(self) -> int:
        """Bytes in the canonical encoding of an element."""
        return self.degree * ((self.bits + 7) // 8)

    def _uniform_from_seed(self, seed: bytes) -> Any:
        if self.degree > 1:
            return self.element_from_seed(seed, 0)
        buf = self._new_buffer()
        lib.pmf_sample_random(buf, seed, len(seed), self._params)
        return self._wrap(buf)

    def element_from_seed(self, seed: bytes, index: int) -> Any:
        """`Field.element_from_seed`. The coefficients of element ``index`` of
        the extension are the draws ``2 * index`` and ``2 * index + 1`` of the
        prime field."""
        if self.degree == 1:
            return super().element_from_seed(seed, index)
        return PseudoMersenneExtensionElement(
            self,
            [
                self.base.element_from_seed(seed, self.degree * index + j)
                for j in range(self.degree)
            ],
        )

    def digest_elements(self, elements) -> bytes:
        """`Field.digest_elements`: the BLAKE3 hash of the elements'
        encodings, end to end."""
        if self.degree == 1:
            return super().digest_elements(elements)
        elements = list(elements)
        if any(getattr(e, "field", None) != self for e in elements):
            raise ValueError("element belongs to a different field")
        return hash_bytes(b"".join(e.to_bytes() for e in elements))

    if TYPE_CHECKING:
        # `Field` spells the samplers once against `_uniform_from_seed`;
        # these say what they yield here. Declarations only -- the inherited
        # implementations are what run.
        def random_element(self, seed: bytes | None = None) -> Any: ...
        def random_exceptional(
            self, seed: bytes | None = None, bound: int | None = None
        ) -> Any: ...

    def random(self, seed: bytes) -> Any:
        """Sample a uniform element deterministically from ``seed``.

        The same as `random_element` with a seed, which is the name shared by
        every `Field`.
        """
        return self._uniform_from_seed(seed)

    def from_bytes(self, data: bytes) -> Any:
        """
        Decode a canonical encoding of exactly ``byte_length`` bytes: the
        big-endian value for the prime field, the coefficients' encodings end
        to end for the extension.

        Rejects anything else: a wrong length, or a value at or above ``p``,
        which would give one field element two encodings.
        """
        if len(data) != self.byte_length:
            raise ValueError(
                f"encoding must be {self.byte_length} bytes, got {len(data)}"
            )
        if self.degree > 1:
            width = self.base.byte_length
            return PseudoMersenneExtensionElement(
                self,
                [
                    self.base.from_bytes(data[j * width : (j + 1) * width])
                    for j in range(self.degree)
                ],
            )
        buf = self._new_buffer()
        if lib.pmf_from_bytes(buf, data, self._params) == 0:
            raise ValueError("encoding is not a canonical element of this field")
        return self._wrap(buf)

    def root_of_unity(self, log_order: int) -> Any:
        """
        A primitive ``2^log_order``-th root of unity, memoized.

        Derived from the least quadratic non-residue ``g`` as
        ``g ** ((p - 1) / 2^log_order)``, so it needs no factorization of
        ``p - 1``. Every order's root comes from that one ``g``, which ties
        the roots of successive orders together by squaring:
        ``root_of_unity(k - 1) == root_of_unity(k) ** 2``. That is the
        convention arith's RNS transforms follow, and what lets a fold across
        transform lengths line up.

        Note that a generator of the full group F_p^* is NOT offered:
        verifying one requires factoring ``p - 1``, which is not feasible at
        these sizes, and an NTT needs only the 2-primary subgroup. Raises
        ValueError for ``log_order`` above `two_adicity`. Over the extension
        it is the same root, which lies in F_p.
        """
        if not isinstance(log_order, int) or isinstance(log_order, bool):
            raise TypeError(f"log_order must be an int, not {type(log_order).__name__}")
        if not 0 <= log_order <= self.two_adicity:
            raise ValueError(
                f"no primitive 2^{log_order}-th root of unity: "
                f"p - 1 has 2-adicity {self.two_adicity}"
            )
        root = self._roots.get(log_order)
        if root is None:
            exponent = (self.prime - 1) >> log_order
            root = self(pow(self._quadratic_non_residue(), exponent, self.prime))
            self._roots[log_order] = root
        return root

    def _quadratic_non_residue(self) -> int:
        """The least quadratic non-residue, by Euler's criterion; memoized."""
        if self._non_residue is None:
            g = 2
            while pow(g, (self.prime - 1) // 2, self.prime) != self.prime - 1:
                g += 1
            self._non_residue = g
        return self._non_residue

    def ntt_plan(self, n: int) -> Any:
        """
        The negacyclic transform of length ``n`` over this field, one per length.

        See `PseudoMersenneNTT` for the basis and output order, and for the
        lengths a field admits, and `PseudoMersenneExtensionNTT` for the
        extension.
        """
        plan = self._plans.get(n)
        if plan is None:
            # Imported here: the ntt module imports this one at load time.
            from .ntt import PseudoMersenneExtensionNTT, PseudoMersenneNTT

            if self.degree == 1:
                plan = PseudoMersenneNTT(self, n)
            else:
                plan = PseudoMersenneExtensionNTT(self, n)
            self._plans[n] = plan
        return plan

    def lagrange_interpolate(self, values, x) -> Any:
        """`Field.lagrange_interpolate`, computed over the prime field in one
        native call (`pmf_lagrange_interpolate`) for up to
        ``ARITH_LAGRANGE_MAX_VALUES`` values, and by the generic definition
        for more and over the extension."""
        count = len(values)
        if self.degree > 1 or not 0 < count <= lib.ARITH_LAGRANGE_MAX_VALUES:
            return super().lagrange_interpolate(values, x)
        if not all(
            isinstance(v, PseudoMersenneElement) and v.field.prime == self.prime
            for v in (*values, x)
        ):
            raise TypeError("lagrange_interpolate takes elements of this field")
        k = count - 1
        inverse = self._inverse_factorials.get(k)
        if inverse is None:
            inverse = self(pow(math.factorial(k), -1, self.prime))
            self._inverse_factorials[k] = inverse
        out = self._new_buffer()
        lib.pmf_lagrange_interpolate(
            out,
            ffi.new("uint64_t *[]", [v._buf for v in values]),
            count,
            x._buf,
            inverse._buf,
            self._params,
        )
        return self._wrap(out)

    def _wrap(self, buf) -> PseudoMersenneElement:
        """Adopt a C output buffer as an element, without copying."""
        element = object.__new__(PseudoMersenneElement)
        element.field = self
        element._buf = buf
        return element

    def _new_buffer(self):
        """Allocate one zeroed, 64-byte-aligned element buffer."""
        return aligned64("uint64_t[]", _LANES)

    def __eq__(self, other: object) -> bool:
        """
        Two fields are equal when their primes, their degrees and their
        ``w`` are.

        Compared by value rather than object identity, so a field built
        twice in two modules still accepts its own elements on both sides.
        """
        if not isinstance(other, PseudoMersenneField):
            return NotImplemented
        return (self.prime, self.degree, self.w) == (
            other.prime,
            other.degree,
            other.w,
        )

    def __hash__(self) -> int:
        """Hash of the parameters `__eq__` compares, so equal fields hash
        equally."""
        return hash((self.prime, self.degree, self.w))

    def __repr__(self) -> str:
        """Name the shape, e.g. ``PseudoMersenneField(2^260 - 22527, 5 limbs)``."""
        if self.degree > 1:
            return (
                f"PseudoMersenneField(2^{self.bits} - {self.c}, {self.limbs} limbs, "
                f"degree {self.degree}, w={self.w})"
            )
        return f"PseudoMersenneField(2^{self.bits} - {self.c}, {self.limbs} limbs)"


class PseudoMersenneElement(FieldElement):
    """
    An element of a ``PseudoMersenneField``.

    Immutable by construction -- there are no in-place operators and no setters
    -- which is what makes ``__hash__`` sound.
    """

    __slots__ = ("_buf", "field")

    #: The parent, whose limb layout and native parameters the kernels read.
    field: PseudoMersenneField

    def __init__(self, field: PseudoMersenneField, value: int = 0) -> None:
        """Reduce ``value`` into ``field`` and pack it into a fresh buffer."""
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"value must be an int, not {type(value).__name__}")
        self.field = field
        self._buf = field._new_buffer()
        # Python's % already returns a non-negative representative for negatives.
        _pack_into(self._buf, value % field.prime, field.limbs)

    def _coerce(self, other: object) -> PseudoMersenneElement | None:
        """
        Promote ``other`` to an element of the same field, or None if impossible.

        Accepts an element over an equal prime, or an int (excluding bool, so
        that ``True + a`` is a TypeError rather than quietly meaning ``1 + a``).
        Callers turn None into NotImplemented so Python raises, and so the
        reflected operand gets its turn.
        """
        if isinstance(other, PseudoMersenneElement):
            return other if other.field.prime == self.field.prime else None
        if isinstance(other, int) and not isinstance(other, bool):
            return PseudoMersenneElement(self.field, other)
        return None

    def _binary(self, other: object, kernel):
        """Coerce, allocate an output buffer, and make the single C call."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        out = self.field._new_buffer()
        kernel(out, self._buf, rhs._buf, self.field._params)
        return self.field._wrap(out)

    def __add__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """``self + other``. Returns NotImplemented if ``other`` will not coerce."""
        return self._binary(other, lib.pmf_add)

    def __radd__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """
        ``other + self``, the reflected form, which is what makes ``1 + a`` work.

        Python reaches here only after ``type(other).__add__`` has declined.
        Addition commutes, so this just delegates to ``__add__``.
        """
        return self.__add__(other)

    def __sub__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """``self - other``."""
        return self._binary(other, lib.pmf_sub)

    def __rsub__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """
        ``other - self``, the reflected form, which is what makes ``1 - a`` work.

        NOT symmetric: subtraction does not commute, so this must compute
        ``other - self`` and cannot delegate to ``__sub__``. Written out rather
        than routed through ``_binary`` precisely so the operand order is visible
        at the call site -- getting it backwards is the classic bug here.
        """
        lhs = self._coerce(other)
        if lhs is None:
            return NotImplemented
        out = self.field._new_buffer()
        lib.pmf_sub(out, lhs._buf, self._buf, self.field._params)
        return self.field._wrap(out)

    def __neg__(self) -> PseudoMersenneElement:
        """``-self``, i.e. ``p - self``, and zero for zero."""
        out = self.field._new_buffer()
        lib.pmf_neg(out, self._buf, self.field._params)
        return self.field._wrap(out)

    def __mul__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """``self * other``, the merged multiply-and-reduce."""
        return self._binary(other, lib.pmf_mul)

    def __rmul__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """
        ``other * self``, the reflected form, which is what makes ``2 * a`` work.

        Multiplication commutes, so this just delegates to ``__mul__``.
        """
        return self.__mul__(other)

    def square(self) -> PseudoMersenneElement:
        """Equivalent to ``self * self``, via a kernel free to specialize."""
        out = self.field._new_buffer()
        lib.pmf_mul(out, self._buf, self._buf, self.field._params)
        return self.field._wrap(out)

    def __pow__(self, exponent: int) -> PseudoMersenneElement:
        """
        Square-and-multiply. The exponent is not reduced mod ``p - 1``.

        A negative exponent is Python-level sugar: it inverts first, so it costs
        two C calls rather than one.
        """
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise TypeError(f"exponent must be an int, not {type(exponent).__name__}")
        base = self.inverse() if exponent < 0 else self
        exponent = abs(exponent)
        result = self.field.one
        while exponent:
            if exponent & 1:
                result = result * base
            exponent >>= 1
            if exponent:
                base = base.square()
        return result

    def inverse(self) -> PseudoMersenneElement:
        """
        Return the multiplicative inverse, computed as ``a^(p-2)`` (Fermat)
        in one C call.

        Raises ZeroDivisionError for zero.
        """
        out = self.field._new_buffer()
        if not lib.pmf_inverse(out, self._buf, self.field._params):
            raise ZeroDivisionError("zero has no inverse")
        return self.field._wrap(out)

    def __truediv__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """Sugar for ``self * other.inverse()``; two C calls rather than one."""
        divisor = self._coerce(other)
        if divisor is None:
            return NotImplemented
        return self * divisor.inverse()

    def __rtruediv__(self, other: PseudoMersenneElement | int) -> PseudoMersenneElement:
        """
        ``other / self``, the reflected form, which is what makes ``3 / a`` work.

        NOT symmetric: this is ``other * self.inverse()``, so the inverse is
        taken of ``self``, not of ``other``.
        """
        dividend = self._coerce(other)
        if dividend is None:
            return NotImplemented
        return dividend * self.inverse()

    def __eq__(self, other: object) -> bool:
        """
        Compare by field prime and value.

        An int is never equal to an element: coercion is unambiguous in
        arithmetic, where the modulus comes from the element, but not in
        equality, where an int is not a residue class.
        """
        if not isinstance(other, PseudoMersenneElement):
            return NotImplemented
        if other.field.prime != self.field.prime:
            return False
        return bool(lib.pmf_is_equal(self._buf, other._buf, self.field._params))

    def __hash__(self) -> int:
        """
        Hash of ``(field prime, value)``, consistent with ``__eq__``.

        Sound only because elements are immutable and always canonical: one
        value has exactly one representation, so equal elements hash equally.
        """
        return hash((self.field.prime, int(self)))

    def __bool__(self) -> bool:
        """False for zero, True otherwise, so ``if a:`` tests non-zero."""
        return any(self._buf[i] for i in range(self.field.limbs))

    def __int__(self) -> int:
        """The canonical representative in ``[0, p)``, unpacked from the limbs."""
        return _unpack(self._buf, self.field.limbs)

    def to_bytes(self) -> bytes:
        """Canonical fixed-width big-endian encoding, ``byte_length`` bytes."""
        out = ffi.new("uint8_t[]", self.field.byte_length)
        lib.pmf_to_bytes(out, self._buf, self.field._params)
        return bytes(ffi.buffer(out))

    def to_limbs(self) -> list[int]:
        """All ``_LANES`` words, padding included, for tests that pin the layout."""
        return [int(self._buf[i]) for i in range(_LANES)]

    def hash(self) -> bytes:
        """
        BLAKE3 over the canonical encoding, 32 bytes.

        Hashing the encoding rather than the raw limbs keeps the digest
        independent of the representation and of the padding lanes, so the two
        engines cannot disagree.
        """
        out = ffi.new("uint8_t[32]")
        lib.pmf_hash(out, self._buf, self.field._params)
        return bytes(out)

    #: The same digest under the name this implementation grew up with.
    digest = hash

    def __repr__(self) -> str:
        """Unambiguous form: the hex value plus the modulus it lives in."""
        return (
            f"PseudoMersenneElement({int(self):#x}, "
            f"field=2^{self.field.bits} - {self.field.c})"
        )

    def __str__(self) -> str:
        """The decimal value alone, for printing."""
        return str(int(self))


class PseudoMersenneExtensionElement(FieldElement):
    """
    An element ``a_0 + a_1 x`` of a `PseudoMersenneField` of degree 2, where
    ``x^2 = w``.

    Immutable, like the elements of the prime field. An operand may also be an
    int or an element of the prime field, which stands for ``a_0`` alone.
    """

    __slots__ = ("coefficients", "field")

    #: The parent.
    field: PseudoMersenneField

    #: ``(a_0, a_1)``, elements of ``field.base``.
    coefficients: tuple[PseudoMersenneElement, ...]

    def __init__(
        self,
        field: PseudoMersenneField,
        value: int | Sequence[int | PseudoMersenneElement] = 0,
    ) -> None:
        """
        Build an element of ``field``.

        ``value`` is an int, reduced into the prime field, or the
        coefficients ``a_0, a_1`` as ints or elements of the prime field. A
        missing ``a_1`` is zero.
        """
        given = [value] if isinstance(value, int) else list(value)
        if len(given) > field.degree:
            raise ValueError(
                f"{len(given)} coefficients for a field of degree {field.degree}"
            )
        base = field.base
        given += [0] * (field.degree - len(given))
        for a in given:
            if isinstance(a, PseudoMersenneElement) and a.field != base:
                raise ValueError("a coefficient belongs to a different field")
        self.field = field
        self.coefficients = tuple(
            a if isinstance(a, PseudoMersenneElement) else base(a) for a in given
        )

    @classmethod
    def _of(
        cls,
        field: PseudoMersenneField,
        a0: PseudoMersenneElement,
        a1: PseudoMersenneElement,
    ) -> PseudoMersenneExtensionElement:
        """The element ``a0 + a1 x`` of ``field``, from elements of its prime
        field, which are not checked."""
        element = object.__new__(cls)
        element.field = field
        element.coefficients = (a0, a1)
        return element

    def _coerce(self, other: object) -> PseudoMersenneExtensionElement | None:
        """Promote ``other`` to an element of this field, or None if
        impossible."""
        if isinstance(other, PseudoMersenneExtensionElement):
            return other if other.field == self.field else None
        if isinstance(other, PseudoMersenneElement):
            if other.field != self.field.base:
                return None
            return PseudoMersenneExtensionElement(self.field, [other])
        if isinstance(other, int) and not isinstance(other, bool):
            return PseudoMersenneExtensionElement(self.field, other)
        return None

    def __add__(self, other) -> PseudoMersenneExtensionElement:
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        (a0, a1), (b0, b1) = self.coefficients, rhs.coefficients
        return self._of(self.field, a0 + b0, a1 + b1)

    def __sub__(self, other) -> PseudoMersenneExtensionElement:
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        (a0, a1), (b0, b1) = self.coefficients, rhs.coefficients
        return self._of(self.field, a0 - b0, a1 - b1)

    def __rsub__(self, other) -> PseudoMersenneExtensionElement:
        lhs = self._coerce(other)
        return NotImplemented if lhs is None else lhs - self

    def __neg__(self) -> PseudoMersenneExtensionElement:
        a0, a1 = self.coefficients
        return self._of(self.field, -a0, -a1)

    def __mul__(self, other) -> PseudoMersenneExtensionElement:
        """``self * other``: ``(a_0 b_0 + w a_1 b_1) + (a_0 b_1 + a_1 b_0) x``."""
        rhs = self._coerce(other)
        if rhs is None:
            return NotImplemented
        field = self.field
        base = field.base
        (a0, a1), (b0, b1) = self.coefficients, rhs.coefficients
        out0, out1 = base._new_buffer(), base._new_buffer()
        lib.pmf_ext_mul(
            out0, out1, a0._buf, a1._buf, b0._buf, b1._buf, field.w, base._params
        )
        return self._of(field, base._wrap(out0), base._wrap(out1))

    def __pow__(self, exponent: int) -> PseudoMersenneExtensionElement:
        """``self ** exponent``, by squaring. A negative exponent inverts
        first."""
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise TypeError(f"exponent must be an int, not {type(exponent).__name__}")
        base = self.inverse() if exponent < 0 else self
        exponent = abs(exponent)
        result = self.field.one
        while exponent:
            if exponent & 1:
                result = result * base
            exponent >>= 1
            if exponent:
                base = base * base
        return result

    def frobenius(self, k: int = 1) -> PseudoMersenneExtensionElement:
        """``self ** (prime ** k)``: ``a_0 - a_1 x`` for an odd ``k``, and the
        element itself for an even one."""
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, not {type(k).__name__}")
        if k < 0:
            raise ValueError("k must not be negative; the group is cyclic of order 2")
        a0, a1 = self.coefficients
        return PseudoMersenneExtensionElement(self.field, [a0, -a1 if k & 1 else a1])

    def inverse(self) -> PseudoMersenneExtensionElement:
        """
        Return the multiplicative inverse: ``a_0 - a_1 x`` divided by the
        norm ``a_0^2 - w a_1^2``, with one inversion in the prime field.

        Raises ZeroDivisionError for zero.
        """
        a0, a1 = self.coefficients
        # The norm of a nonzero element is not zero, since w is no square.
        scale = (a0 * a0 - a1 * a1 * self.field.w).inverse()
        return PseudoMersenneExtensionElement(self.field, [a0 * scale, -a1 * scale])

    def __truediv__(self, other) -> PseudoMersenneExtensionElement:
        divisor = self._coerce(other)
        return NotImplemented if divisor is None else self * divisor.inverse()

    def __rtruediv__(self, other) -> PseudoMersenneExtensionElement:
        dividend = self._coerce(other)
        return NotImplemented if dividend is None else dividend * self.inverse()

    def __eq__(self, other: object) -> bool:
        """Compare by field and value. Neither an int nor an element of the
        prime field is ever equal to an element of the extension."""
        if not isinstance(other, PseudoMersenneExtensionElement):
            return NotImplemented
        return self.field == other.field and self.coefficients == other.coefficients

    def __hash__(self) -> int:
        return hash((self.field, self.coefficients))

    def __bool__(self) -> bool:
        """False for zero, True otherwise."""
        return any(self.coefficients)

    def __int__(self) -> int:
        """``a_0`` as an int in ``[0, p)``. Raises ValueError when ``a_1`` is
        not zero."""
        a0, a1 = self.coefficients
        if a1:
            raise ValueError("an element outside the prime field is not an integer")
        return int(a0)

    def to_bytes(self) -> bytes:
        """Canonical encoding, ``field.byte_length`` bytes: that of ``a_0``,
        then that of ``a_1``."""
        return b"".join(a.to_bytes() for a in self.coefficients)

    def hash(self) -> bytes:
        """BLAKE3 over the canonical encoding, 32 bytes."""
        return hash_bytes(self.to_bytes())

    def __repr__(self) -> str:
        a0, a1 = (int(a) for a in self.coefficients)
        return (
            f"PseudoMersenneExtensionElement([{a0:#x}, {a1:#x}], field={self.field!r})"
        )


# Imported here, at the bottom: the vector modules import this one above.
from .vector import PseudoMersenneVector  # noqa: E402
from .vector_extension import PseudoMersenneExtensionVector  # noqa: E402

#: F_p for p = 2^n - c, one element per vector register, scalar kernels in C.
#: Its elements are field scalars, so there are no quotient-polynomial-ring or
#: tower operations, and its canonical form is its only representation.
PMF_LIMB = register(
    Spec(
        implementation="pmf",
        backend="limb52",
        parent_cls=PseudoMersenneField,
        element_cls=PseudoMersenneElement,
        vector_cls=PseudoMersenneVector,
        capabilities=(Capability.CORE | Capability.EXACT | Capability.DOMAINS_COINCIDE),
        constraints=Constraints(max_prime_bits=_LIMB_BITS * max(_SUPPORTED_LIMBS)),
    )
)

#: F_(p^2) over the same primes. Not registered, since `PMF_LIMB` names the
#: same class; the constructor sets it on a field of degree 2.
_PMF_EXTENSION = replace(
    PMF_LIMB,
    element_cls=PseudoMersenneExtensionElement,
    vector_cls=PseudoMersenneExtensionVector,
)

# The spec of the class, and of its fields of degree 1.
PseudoMersenneField.spec = PMF_LIMB
