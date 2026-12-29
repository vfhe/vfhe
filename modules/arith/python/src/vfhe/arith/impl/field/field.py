# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

from vfhe.arith.base import Field, FieldElement
from vfhe.arith.number_theory import is_irreducible_binomial, is_prime
from vfhe.arith.registry import register
from vfhe.arith.spec import Capability, Constraints, Spec
from vfhe.util.bindings import ffi, lib


class ExtensionField(Field):
    """F_(p^d) as F_p[x]/(x^d - w), with scalar 64-bit coefficient kernels."""

    #: 0, 1 and 2 as elements, built once with the field; `inv_two` is the
    #: inverse of `two`, which halving needs on every call.
    zero: ExtensionFieldElement
    one: ExtensionFieldElement
    two: ExtensionFieldElement
    inv_two: ExtensionFieldElement

    def __init__(self, modulus: int, degree: int = 1, w: int | None = None) -> None:
        """
        Build F_(modulus^degree) with defining polynomial ``x^degree - w``.

        ``modulus`` must be prime, and ``x^degree - w`` irreducible over
        F_modulus; both are checked, and ``ValueError`` is raised when one
        fails. For example, ``ExtensionField(97, 2, 5)`` is a field, and
        ``ExtensionField(97, 2, 4)`` is refused: 4 is a square, so
        ``x^2 - 4 = (x - 2)(x + 2)``. ``w`` is taken modulo ``modulus``. It is
        required for degrees above 1, and ignored for ``degree=1``, which has
        no defining polynomial.
        """
        if degree > 1 and w is None:
            raise TypeError(f"degree={degree} needs w, with x^{degree} - w irreducible")
        if not is_prime(modulus):
            raise ValueError(f"modulus={modulus} is not prime")
        w = 0 if w is None else w % modulus
        if degree > 1 and not is_irreducible_binomial(modulus, degree, w):
            raise ValueError(
                f"x^{degree} - {w} is not irreducible modulo {modulus}, so it "
                "does not define a field"
            )
        self.prime = modulus
        self.w = w
        self.d = degree
        # A Field is pure modular arithmetic, so the modulus is all it needs.
        self.mod = lib.mod_new(modulus)
        if self.mod == ffi.NULL:
            raise ValueError(
                f"modulus {modulus} is too wide for the native kernels; "
                "see stderr for the bound"
            )

        #: Bytes of a word in the planes of this field's vectors: 2 for a prime
        #: below 2^14, and 8. `word_type` is its C type.
        self.word_bytes: int = lib.field_vec_word_bytes(self.mod)
        self.word_type: str = "uint16_t" if self.word_bytes == 2 else "uint64_t"

        # Precompute constants
        self.zero = ExtensionFieldElement(self, [0] * degree)
        self.one = ExtensionFieldElement(self, [1] + [0] * (degree - 1))
        self.two = ExtensionFieldElement(self, [2] + [0] * (degree - 1))
        self.inv_two = self.two.inverse()

    def __eq__(self, other: object) -> bool:
        """Say whether `other` is the same field: an `ExtensionField` with the
        same prime, the same degree and, for degrees above 1, the same
        ``w``. Vectors of equal fields can be combined."""
        if self is other:
            return True
        if not isinstance(other, ExtensionField):
            return NotImplemented
        return (self.prime, self.d) == (other.prime, other.d) and (
            self.d == 1 or self.w == other.w
        )

    def __hash__(self) -> int:
        """Return a hash of the prime and the degree."""
        return hash((self.prime, self.d))

    def __call__(self, value: int) -> ExtensionFieldElement:
        """``value`` reduced into the field, as its constant coefficient."""
        return ExtensionFieldElement(self, value)

    def lagrange_interpolate(self, values, x) -> ExtensionFieldElement:
        """`Field.lagrange_interpolate`, computed in one native call
        (`field_ext_lagrange_interpolate`) for up to
        ``ARITH_LAGRANGE_MAX_VALUES`` values, and by the generic definition
        for more."""
        count = len(values)
        if not 0 < count <= lib.ARITH_LAGRANGE_MAX_VALUES or count > self.prime:
            return cast(
                "ExtensionFieldElement", super().lagrange_interpolate(values, x)
            )
        if not all(
            isinstance(v, ExtensionFieldElement) and v.field == self
            for v in (*values, x)
        ):
            raise TypeError("lagrange_interpolate takes elements of this field")
        out = ffi.new("uint64_t[]", self.d)
        if not lib.field_ext_lagrange_interpolate(
            out,
            ffi.new("uint64_t *[]", [v.value for v in values]),
            count,
            x.value,
            self.d,
            self.w,
            self.mod,
        ):
            return cast(
                "ExtensionFieldElement", super().lagrange_interpolate(values, x)
            )
        return ExtensionFieldElement(self, out)

    @property
    def degree(self) -> int:
        """The extension degree. `d` is the same value under the short name
        the coefficient kernels are written in terms of."""
        return self.d

    @property
    def order(self) -> int:
        return self.prime**self.d

    @property
    def two_adicity(self) -> int:
        """
        The largest ``k`` with ``2^k`` dividing ``p - 1``.

        A transform over this field's coefficient planes needs a primitive
        2n-th root of unity in F_p, so ``log2(n) + 1`` at most this. It is 1
        for many primes -- among them ``2^61 - 1`` -- and such a field admits
        no transform of length above 1.
        """
        below = self.prime - 1
        return (below & -below).bit_length() - 1

    def root_subfield_degree(self, n: int) -> int:
        """The degree of the smallest subfield holding a primitive 2n-th root
        of unity: the least k with ``p**k == 1 (mod 2n)``.

        **Not a choice** -- every primitive 2n-th root generates that same
        subfield, so a transform whose evaluation domain must avoid F_p needs
        this above 1, and one that must avoid every proper subfield needs it to
        equal `degree`. The prime is what decides it, not the root.
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n & (n - 1):
            raise ValueError(f"n must be a power of two, got {n}")
        return lib.field_ext_root_subfield_degree(n, self.mod)

    def _resolve_ntt_domain(self, n: int, domain: str) -> str:
        """Which of the two transforms a request names, with the reason it
        cannot be served when it cannot.

        ``'auto'`` takes the base domain wherever it exists, that being the
        faster one. ``'extension'`` is refused rather than silently downgraded
        when every 2n-th root lies in F_p: a caller asking for it wants the
        domain *outside* the prime subfield, and the prime is what decides
        whether that is available.
        """
        if domain not in ("auto", "base", "extension"):
            raise ValueError(
                f"domain must be 'auto', 'base' or 'extension', got {domain!r}"
            )
        in_base = (self.prime - 1) % (2 * n) == 0
        if domain == "auto":
            return "base" if in_base else "extension"
        if domain == "base":
            if not in_base:
                raise ValueError(
                    f"no primitive {2 * n}-th root of unity in F_p: {2 * n} does "
                    f"not divide p - 1. The extension has one; pass "
                    f"domain='extension' for it."
                )
            return "base"
        if in_base:
            raise ValueError(
                f"every primitive {2 * n}-th root of unity lies in F_p for this "
                f"prime, so no extension domain exists at this length: {2 * n} "
                f"divides p - 1. A domain outside F_p needs a prime where it "
                f"does not (see root_subfield_degree)."
            )
        return "extension"

    def root_of_unity(self, n: int, domain: str = "auto") -> ExtensionFieldElement:
        """A primitive 2n-th root of unity, i.e. an element with
        ``psi ** n == -1``.

        ``domain`` says where it must live: ``'base'`` for F_p, ``'extension'``
        for outside it, ``'auto'`` (the default) for whichever exists, base
        first. A base-domain root is the one arith's own transform plan chose,
        so the two agree; an extension one is deterministic in
        ``(p, d, w, n)``, so the same field gives the same root on every run
        and engine.

        Raises ValueError when the requested domain has no such element --
        `root_subfield_degree` is what predicts that -- and for an extension
        root of a field of degree above `FIELD_NTT_MAX_DEGREE` (16).
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n & (n - 1):
            raise ValueError(f"n must be a power of two, got {n}")
        if self._resolve_ntt_domain(n, domain) == "base":
            # Read off arith's plan rather than re-derived: `ntt_new_plan` picks
            # its own root and takes none, so agreeing with it is the only way
            # a caller's twists match what the transform actually used.
            return self(lib.ntt_plan_root(self.ntt_plan(n, "base")._base_plan))
        if self.d > lib.FIELD_NTT_MAX_DEGREE:
            raise ValueError(
                f"degree {self.d} is above {lib.FIELD_NTT_MAX_DEGREE}, the largest "
                f"with a transform outside F_p"
            )
        value = ffi.new("uint64_t[]", self.d)
        if not lib.field_ext_root_of_unity(value, n, self.d, self.w, self.mod):
            raise ValueError(
                f"no primitive {2 * n}-th root of unity in F_(p^{self.d}): "
                f"{2 * n} does not divide p**{self.d} - 1"
            )
        return ExtensionFieldElement(self, value)

    def ntt_points(self, root: int, n: int) -> Any:
        """The points a length-`n` negacyclic transform at `root` evaluates
        at, in the transform's own output order.

        Position `i` holds ``root ** (2 * r(i) + 1)``, where ``r`` reverses
        the ``log2(n)`` index bits -- the permutation the transform leaves in
        its output, so after `ExtensionFieldNTT.forward` position `i` of a
        block holds the polynomial's value at entry `i` of this table.

        Under that reversal the entries are consecutive odd powers of `root`,
        so one pass of multiplications produces the whole table where writing
        the definition out is a modular exponentiation per entry. `root` is a
        scalar of F_p.
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n & (n - 1):
            raise ValueError(f"n must be a power of two, got {n}")
        # Imported here: the vector module imports this one at load time.
        from .vector import ExtensionFieldVector

        points = ExtensionFieldVector(self, n)
        lib.field_ntt_points(points._struct, root % self.prime, n.bit_length() - 1)
        return points

    def ntt_plan(self, n: int, domain: str = "auto") -> Any:
        """The negacyclic transform of length ``n`` over this field, one per
        length and domain.

        ``domain`` says where the root of unity lives and therefore which of
        the two implementations runs; ``'auto'`` takes the base domain wherever
        it exists, that being about 3x the faster. See `ExtensionFieldNTT` for
        the basis, the output order, and the batch layout -- **which is not the
        same for the two domains**.
        """
        plans = getattr(self, "_plans", None)
        if plans is None:
            plans = self._plans = {}
        key = (n, self._resolve_ntt_domain(n, domain))
        plan = plans.get(key)
        if plan is None:
            # Imported here: the ntt module imports this one at load time.
            from .ntt import ExtensionFieldNTT

            plan = plans[key] = ExtensionFieldNTT(self, n, key[1])
        return plan

    def _uniform_from_seed(self, seed: bytes) -> ExtensionFieldElement:
        element = ExtensionFieldElement(self)
        element.sample_random(seed)
        return element

    def digest_elements(self, elements) -> bytes:
        """`Field.digest_elements`, which documents the operation.

        An element already holds its d coefficients contiguously, and a
        vector's digest is those coefficients one element after another -- so
        the coefficients the hash covers can be laid out directly and handed to
        the kernel as `count * d` of them. No vector, and one buffer instead of
        a plane apiece.
        """
        elements = [
            e
            if isinstance(e, ExtensionFieldElement)
            else ExtensionFieldElement(self, e)
            for e in elements
        ]
        if any(e.field.prime != self.prime or e.field.d != self.d for e in elements):
            raise ValueError("element belongs to a different field")
        d = self.d
        flat = ffi.new("uint64_t[]", len(elements) * d)
        base = ffi.cast("uint64_t *", flat)
        for i, element in enumerate(elements):
            ffi.memmove(base + i * d, element.value, d * 8)
        out = ffi.new("uint8_t[32]")
        lib.field_hash_words(out, flat, len(elements) * d, self.prime)
        return bytes(out)

    def element_from_seed(self, seed: bytes, index: int) -> ExtensionFieldElement:
        """Samples the element at position `index` based on `seed` and `index`.
        The result, per element, is the same as calling `FieldVector.sample_random` for the entire vector."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"index must be an int, not {type(index).__name__}")
        if index < 0:
            raise ValueError(f"index must not be negative, got {index}")
        value = ffi.new("uint64_t[]", self.d)
        lib.field_vec_sample_random_element(
            value, seed, len(seed), index, self.d, self.prime
        )
        return ExtensionFieldElement(self, value)

    if TYPE_CHECKING:
        # `Field` spells the samplers once against `_uniform_from_seed`;
        # these say what they yield here. Declarations only -- the inherited
        # implementations are what run.
        def random_element(
            self, seed: bytes | None = None
        ) -> ExtensionFieldElement: ...
        def random_exceptional(
            self, seed: bytes | None = None, bound: int | None = None
        ) -> ExtensionFieldElement: ...

    def __del__(self) -> None:
        if getattr(self, "mod", None):
            with contextlib.suppress(Exception):  # lib may be torn down already
                lib.mod_free(self.mod)


class ExtensionFieldElement(FieldElement):
    """One element of an `ExtensionField`: d coefficients over F_p."""

    #: The parent, whose `d`, `w` and native modulus the kernels below read.
    field: ExtensionField
    #: The d coefficients, low degree first, as a native ``uint64_t[d]``.
    value: Any

    def __init__(self, field: ExtensionField, value=None) -> None:
        """
        Build an element of ``field``.

        ``value`` is a list of up to d coefficients, low degree first; an
        int, taken as the constant coefficient; a native ``uint64_t[d]``
        to adopt; or None for zero.
        """
        self.field = field
        if value is None:
            self.value = ffi.new("uint64_t[]", field.d)
        elif isinstance(value, (list, tuple)):
            if not (len(value) <= field.d):
                raise ValueError("len(value) <= field.d")
            self.value = ffi.new("uint64_t[]", field.d)
            for i, val in enumerate(value):
                self.value[i] = val % field.prime
        elif isinstance(value, int):
            self.value = ffi.new("uint64_t[]", field.d)
            self.value[0] = value % field.prime
        else:
            # Assume it's a ffi cdata uint64_t[]
            self.value = value

    def _operands(
        self, other: object
    ) -> tuple[ExtensionFieldElement, ExtensionFieldElement] | None:
        """
        ``self`` and ``other`` as two elements of one field, or None if
        ``other`` cannot be an operand.

        ``other`` is an element of the same field, an int (excluding bool)
        reduced into it, or an element of the prime field when ``self`` is
        in an extension of it, or the reverse; the two are then in the
        extension. Callers turn None into NotImplemented rather than a
        TypeError: it is what lets the reflected operand take its turn, so
        `element + vector` reaches the vector's __radd__.
        """
        if isinstance(other, ExtensionFieldElement):
            a, b = self.field, other.field
            if a is b or a == b:
                return self, other
            if a.prime == b.prime and b.d == 1:
                return self, ExtensionFieldElement(a, int(other.value[0]))
            if a.prime == b.prime and a.d == 1:
                return ExtensionFieldElement(b, int(self.value[0])), other
            return None
        if isinstance(other, int) and not isinstance(other, bool):
            return self, ExtensionFieldElement(self.field, other)
        return None

    def __add__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        lhs, rhs = operands
        field = lhs.field
        res_val = ffi.new("uint64_t[]", field.d)
        lib.field_ext_add(res_val, lhs.value, rhs.value, field.d, field.prime)
        return ExtensionFieldElement(field, res_val)

    def __radd__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        """``other + self``; addition commutes, so this is `__add__`."""
        return self.__add__(other)

    def __sub__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        lhs, rhs = operands
        field = lhs.field
        res_val = ffi.new("uint64_t[]", field.d)
        lib.field_ext_sub(res_val, lhs.value, rhs.value, field.d, field.prime)
        return ExtensionFieldElement(field, res_val)

    def __rsub__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        """``other - self``: the operands reversed, not a delegation to `__sub__`."""
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        rhs, lhs = operands
        field = lhs.field
        res_val = ffi.new("uint64_t[]", field.d)
        lib.field_ext_sub(res_val, lhs.value, rhs.value, field.d, field.prime)
        return ExtensionFieldElement(field, res_val)

    def __neg__(self) -> ExtensionFieldElement:
        res_val = ffi.new("uint64_t[]", self.field.d)
        lib.field_ext_neg(res_val, self.value, self.field.d, self.field.prime)
        return ExtensionFieldElement(self.field, res_val)

    def __mul__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        lhs, rhs = operands
        field = lhs.field
        res_val = ffi.new("uint64_t[]", field.d)
        lib.field_ext_mul(res_val, lhs.value, rhs.value, field.d, field.w, field.mod)
        return ExtensionFieldElement(field, res_val)

    def __rmul__(self, other: ExtensionFieldElement | int) -> ExtensionFieldElement:
        """``other * self``; multiplication commutes, so this is `__mul__`."""
        return self.__mul__(other)

    def __pow__(self, exponent: int) -> ExtensionFieldElement:
        """
        Square-and-multiply. The exponent is not reduced mod the group order.

        Every bit of it is passed to the kernel, as the little-endian words
        the exponent actually has -- an exponent phrased as a power of the
        field order outgrows any fixed width almost at once (``p ** 3`` is
        183 bits over a 61-bit prime), and a width silently truncated to is a
        wrong answer that looks like a right one.

        A negative exponent is Python-level sugar: it inverts first, so it
        costs two C calls rather than one.
        """
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise TypeError(f"exponent must be an int, not {type(exponent).__name__}")
        base = self.inverse() if exponent < 0 else self
        exponent = abs(exponent)
        words = []
        while exponent:
            words.append(exponent & 0xFFFFFFFFFFFFFFFF)
            exponent >>= 64
        res_val = ffi.new("uint64_t[]", self.field.d)
        lib.field_ext_pow(
            res_val,
            base.value,
            ffi.new("uint64_t[]", words or [0]),
            len(words),
            self.field.d,
            self.field.w,
            self.field.mod,
        )
        return ExtensionFieldElement(self.field, res_val)

    def frobenius(self, k: int = 1) -> ExtensionFieldElement:
        """``self ** (p ** k)``, as the coefficient map it is.

        A permutation of the d coefficient positions with one constant each,
        derived from ``(p, d, w)`` -- not the exponentiation
        `FieldElement.frobenius` defines it as. ``k`` counts modulo d, the order of the group.
        """
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, not {type(k).__name__}")
        if k < 0:
            raise ValueError("k must not be negative; the group is cyclic of order d")
        res_val = ffi.new("uint64_t[]", self.field.d)
        lib.field_ext_frobenius(
            res_val, self.value, k, self.field.d, self.field.w, self.field.mod
        )
        return ExtensionFieldElement(self.field, res_val)

    def inverse(self) -> ExtensionFieldElement:
        res_val = ffi.new("uint64_t[]", self.field.d)
        ret = lib.field_ext_inv(
            res_val, self.value, self.field.d, self.field.w, self.field.mod
        )
        if ret == 0:
            raise ValueError("Element not invertible")
        return ExtensionFieldElement(self.field, res_val)

    def sample_random(self, seed: bytes):
        lib.field_sample_random_element(
            self.value, seed, len(seed), self.field.d, self.field.prime
        )

    def __int__(self) -> int:
        """The constant coefficient, when it is the whole element.

        Raises ValueError for an element of degree above 0, which has no
        integer value: dropping the other coefficients silently would make
        ``int(a) == int(b)`` for elements that differ.
        """
        if any(self.value[i] for i in range(1, self.field.d)):
            raise ValueError(
                f"element of F_(p^{self.field.d}) is not a scalar; no integer value"
            )
        return int(self.value[0])

    def hash(self) -> bytes:
        out = ffi.new("uint8_t[32]")
        lib.field_hash_words(out, self.value, self.field.d, self.field.prime)
        return bytes(out)

    def __repr__(self):
        coeffs = [self.value[i] for i in range(self.field.d)]
        return f"ExtensionFieldElement({coeffs})"

    def __eq__(self, other):
        """Compare by field and value: an element of the prime field is
        never equal to one of an extension of it."""
        if not isinstance(other, ExtensionFieldElement):
            return NotImplemented
        # Fields compared first: the kernel reads `d` coefficients of both.
        return self.field == other.field and bool(
            lib.field_ext_is_equal(self.value, other.value, self.field.d)
        )

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal


# Imported here, at the bottom: the vector module imports ExtensionFieldElement above.
from .vector import ExtensionFieldVector  # noqa: E402

#: A degree-d extension of F_p by scalar modular arithmetic. Its elements are
#: scalars, so it carries no quotient-polynomial-ring or tower operations, and
#: its two domains are the same representation.
FIELD_SCALAR = register(
    Spec(
        implementation="field",
        backend="scalar",
        parent_cls=ExtensionField,
        element_cls=ExtensionFieldElement,
        vector_cls=ExtensionFieldVector,
        capabilities=(
            Capability.CORE
            | Capability.SAMPLING
            | Capability.EXACT
            | Capability.DOMAINS_COINCIDE
        ),
        # 62 bits, not 64: values are lazy in [0, 4q) between butterfly
        # stages, so the widest reduction radix, 2^64, needs 4q <= 2^64.
        constraints=Constraints(max_prime_bits=62),
    )
)

# `spec` binds to the class because each class here serves exactly one; a
# class serving several must set it per instance instead.
ExtensionField.spec = FIELD_SCALAR
