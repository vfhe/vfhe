# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The contract every arithmetic parent satisfies, and what follows from it.

An implementation supplies a data structure and a handful of primitives, and
states which capability groups it carries; everything expressible from those
lives here once instead of in each implementation. A consumer that needs a
property of the domain asks the parent for it rather than inspecting the
parent's type or attributes.

`ArithParent` is a base class, not a Protocol: the generic methods below are
inherited, and `isinstance` against it is the supported way to ask whether an
object is an arithmetic domain at all.

The classes here are also the **declared API**. `Ring`, `Polynomial`, `Field`,
`FieldElement` and `FieldVector` are front classes: calling one builds the
resolved implementation's class (see `_ImplementationDispatch`), so the member
a caller may rely on for *any* implementation is the member declared here. A
front declares only what is representation-independent; a caller that needs an
implementation's own coordinates -- an RNS prime set, a pseudo-Mersenne limb
layout -- names that implementation's class instead.

Every declaration carries the signature and the documentation for the
operation, so an editor can complete a call from the front class and a reader
does not have to find the implementation to learn what a parameter means. A
declaration's body raises NotImplementedError: reaching one means the
implementation resolved for the parent does not provide that operation, which
is the same answer `require` gives from the capability flags, one level later.
"""

from __future__ import annotations

import math
from abc import ABC, ABCMeta, abstractmethod
from array import array
from typing import TYPE_CHECKING, Any, ClassVar

from vfhe.crypto import (
    SEED_BYTES,
    chain_digest,
    entropy,
    hash_bytes,
    int_digest,
    seeded,
)
from vfhe.util._cpu import last_level_cache_bytes

from .registry import registered, resolve
from .spec import Capability, Domain, Spec

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from typing import Self

    from .impl.rns.polynomial import RNSPolynomial, RNSRing


#: The context string of the seeded exceptional samplers, so that a ring and
#: a field draw the same integers from one seed (`Field.random_exceptional`).
#: The ring's sampler is native (`polynomial_RNS_sample_exceptional`) and
#: passes the same string.
_EXCEPTIONAL_CONTEXT = b"exceptional"


class ArithParent(ABC):
    """A set of elements with arithmetic: a ring, a field, a quotient ring.

    Subclasses set `spec` and implement `exceptional_set_size`. Everything
    else has a default here that an implementation may override when it can
    do better.
    """

    #: The (implementation, backend) this parent was built for.
    spec: Spec

    @property
    def implementation(self) -> str:
        return self.spec.implementation

    @property
    def backend(self) -> str:
        return self.spec.backend

    @property
    def capabilities(self) -> Capability:
        return self.spec.capabilities

    def supports(self, capability: Capability) -> bool:
        """Whether this parent carries every flag in `capability`.

        The cheap check a caller makes before an operation an implementation
        may not define at all, so the failure is a clear message here rather
        than a not-implemented answer deeper in.
        """
        return self.spec.has(capability)

    def require(self, capability: Capability) -> None:
        """Raise TypeError unless this parent carries `capability`."""
        if not self.supports(capability):
            missing = capability & ~self.capabilities
            raise TypeError(
                f"{type(self).__name__} ({self.spec}) does not support {missing!r}"
            )

    @property
    def domains_coincide(self) -> bool:
        """Whether the canonical and mul domains are one representation."""
        return self.supports(Capability.DOMAINS_COINCIDE)

    def mul_domain(self) -> Domain:
        """The domain multiplication needs operands to be in."""
        return Domain.CANONICAL if self.domains_coincide else Domain.MUL

    @property
    @abstractmethod
    def exceptional_set_size(self) -> int:
        """|A| for an exceptional set of this domain.

        A set whose pairwise differences are all invertible. Protocols with
        soundness in the size of the challenge set read this rather than
        deriving it from the domain's internals, which differ per
        implementation.
        """


class _ImplementationDispatch(ABCMeta):
    """Constructing a generic front class builds its resolved implementation.

    A class that defines ``_concrete`` in its own namespace is a front:
    calling it strips the ``implementation=`` / ``backend=`` keywords, asks
    ``_concrete`` for the class those select, and constructs that class once,
    normally. Subclasses do not inherit front behavior -- a concrete class
    constructs as itself.

    A type checker does not follow this: to it, ``Ring(...)`` is a call to
    `Ring`. Two things make that read correctly. Each front provides a
    concrete body for every member it inherits as abstract, so it is not an
    abstract class to instantiate; and a front whose default implementation is
    known -- `Ring`, `Polynomial` -- declares a ``__new__`` under
    ``TYPE_CHECKING`` giving the constructor's parameters and the class it
    yields. Those declarations exist only for the checker; the dispatch below
    is what runs.
    """

    def __call__(cls, *args, **kwargs):
        concrete = cls.__dict__.get("_concrete")
        if concrete is None:
            return super().__call__(*args, **kwargs)
        implementation = kwargs.pop("implementation", None)
        backend = kwargs.pop("backend", None)
        target = concrete(implementation, backend, *args, **kwargs)
        return target(*args, **kwargs)


def check_spec_keywords(
    cls: type, implementation: str | None, backend: str | None
) -> None:
    """Raise unless ``(implementation, backend)`` resolves to `cls`.

    A front strips both keywords and uses them to pick the class, so an
    implementation reached that way never sees them. Constructed directly it
    does, and this is how it checks them: naming a spec that is not this class
    is an error rather than a silently ignored argument. Both None accepts.
    """
    if implementation is None and backend is None:
        return
    spec = resolve(implementation or cls.spec.implementation, backend)
    if spec.parent_cls is not cls:
        raise LookupError(
            f"{implementation or cls.spec.implementation}/{backend or 'default'} "
            f"resolves to {spec.parent_cls.__name__}, not {cls.__name__}"
        )


class Ring(ArithParent, metaclass=_ImplementationDispatch):
    """A quotient polynomial ring, independent of how its elements are stored.

    ``Ring(...)`` builds the default implementation (RNS, whose class is
    `RNSRing` and whose parameters the constructor below documents); pass
    ``implementation=`` / ``backend=`` to name another. Subclasses hold one
    representation each and everything specific to it; what is true for every
    representation belongs here.

    What that split means for a caller: the members below are the ones any
    implementation of a quotient polynomial ring offers. An RNS ring's own
    coordinates -- its primes, its RNS mask, its shared base, the split degree
    of the incomplete transform -- are `RNSRing`'s, because another
    representation of the same mathematical ring has none of them. Code that
    reads them should say `RNSRing`, which is also what ``Ring(...)`` returns.

    Rings compare equal by their parameters: two `RNSRing` objects over the
    same primes are one ring, whichever object holds it.
    """

    if TYPE_CHECKING:
        # Declaration only; `_ImplementationDispatch.__call__` is what runs.
        def __new__(
            cls,
            N: int,
            mod_size: int | None = None,
            split_degree: int | None = None,
            primes: list[int] | None = None,
            mask: int | None = None,
            prime_size: int | list[int] = 49,
            exceptional_set_size: int = 128,
            *,
            implementation: str | None = None,
            backend: str | None = None,
        ) -> RNSRing:
            """Build a quotient ring Z_q[X]/(X^N + 1).

            The modulus is given one of four ways, and exactly one is needed:
            a total bit budget (``mod_size``), explicit per-prime bit sizes
            (``prime_size`` as a list), an explicit prime pool (``primes``), or
            a ``mask`` selecting a subset of a pool. The rest of the
            parameters are the ring's shape.

            :param N: Degree of the quotient: elements are polynomials modulo
                ``X**N + 1``. A power of two.
            :param mod_size: Total modulus width in bits. The prime count is
                ``ceil(mod_size / prime_size)`` with ``prime_size`` a scalar.
            :param split_degree: Split degree of the incomplete transform: the
                number of coefficients each residue slot holds. Left None it
                is chosen as the smallest power of two making the residue
                fields at least ``exceptional_set_size`` large.
            :param primes: Pool of RNS primes to draw from, in the base's
                order. Left None the primes are generated to fit
                ``prime_size``.
            :param mask: Bitmask over ``primes`` selecting this ring's primes,
                by their index in the shared RNS base. Needs ``primes``. Use
                it to build a non-nested level chain.
            :param prime_size: Per-prime width in bits: one int for every
                prime, or a list giving each. A list also fixes the prime
                count.
            :param exceptional_set_size: Target size for the ring's
                exceptional set, which is what ``split_degree`` is chosen from
                when it is not given. Ignored once ``split_degree`` is
                explicit.
            :param implementation: Name the representation instead of taking
                the default (``'rns'``).
            :param backend: Name how that representation's operations run
                instead of taking its best available.
            """
            ...

    #: Degree of the quotient: elements are polynomials modulo ``X**N + 1``.
    N: int

    @staticmethod
    def _concrete(
        implementation: str | None, backend: str | None, *_args, **_kwargs
    ) -> type:
        return resolve(implementation or "rns", backend).parent_cls

    # --- the generic C interface ---

    @property
    def arith_ring(self):
        """This ring's handle in the generic C interface (an ``ArithRing``).

        The handle the representation-independent kernels take. Shared and
        never freed, so it is safe to hold: a structure built over a ring may
        point at it, and nothing can prove the last one is gone.
        """
        raise NotImplementedError

    # --- the tower of quotients ---

    def is_quotient_ring(self, parent: Ring) -> bool:
        """Whether ``self`` is a quotient of ``parent``.

        True when every one of this ring's residues is present in ``parent``,
        so an element of ``parent`` reduces into this ring without a base
        conversion.
        """
        raise NotImplementedError

    def intersec(self, other: Ring) -> Ring:
        """The smaller of two nested rings: where a binary operation lands.

        One of the two must be a quotient of the other, and that one is
        returned; a pair that is not nested is an error rather than a
        silently widened result.
        """
        raise NotImplementedError

    def union(self, other: Ring) -> Ring:
        """The smallest ring both ``self`` and ``other`` are quotients of.

        Neither ring need contain the other, so this is not `intersec`
        reversed.
        """
        raise NotImplementedError

    # --- sampling ---

    def random_element(self, ntt: bool = True) -> Polynomial:
        """A uniform element of the ring.

        :param ntt: Return it in the mul domain (the NTT domain, for RNS)
            rather than the canonical one. The default costs nothing, since
            the sampler writes residues directly.
        """
        raise NotImplementedError

    def random_element_from(
        self, distribution: Any, ntt: bool = True, seed: bytes | None = None
    ) -> Polynomial:
        """Sample an element whose coefficients are independent samples of
        ``distribution``.

        Returns a new element of the ring. Without a seed the coefficients
        are fresh, from the entropy stream. For example,
        ``ring.random_element_from(UniformTernary())`` has every coefficient
        uniform in ``{-1, 0, 1}``, and
        ``ring.random_element_from(CenteredBinomial(2))`` has centered
        binomial coefficients.

        With ``seed``, the coefficients are the first ``N`` samples of
        ``distribution.sample(N, seed)``, in order: the same element
        wherever it is computed, for a distribution whose seeded samples are
        the same everywhere. A distribution without a seeded sampler raises
        ``ValueError``.

        :param distribution: A distribution on the integers, an object of
            `vfhe.stats` such as ``DiscreteGaussian(3.2)``.
        :param ntt: Return the element in the mul domain (the NTT domain,
            for RNS) rather than the canonical one.
        :param seed: The bytes the coefficients are computed from. Whoever
            has the seed can compute the element.
        """
        raise NotImplementedError

    def random_gaussian_element(self, sigma: float, ntt: bool = True) -> Polynomial:
        """An element with discrete-Gaussian coefficients of width ``sigma``.

        :param sigma: Standard deviation, in coefficients.
        :param ntt: Convert to the mul domain before returning. Sampling is
            always done in the canonical domain, so True adds a transform.
        """
        raise NotImplementedError

    def random_exceptional(
        self, seed: bytes | None = None, ntt: bool = True
    ) -> Polynomial:
        """A uniform element of the ring's exceptional set: a new
        `Polynomial` filled by `Polynomial.sample_exceptional`, which says
        what the set is.

        :param seed: Derive the element from this seed; a fresh one is drawn
            when it is None.
        :param ntt: Return it in the mul domain rather than the canonical one.
        """
        raise NotImplementedError

    @property
    def exceptional_set_size(self) -> int:
        """|A| for an exceptional set of this ring."""
        raise NotImplementedError

    def digest(self) -> bytes:
        """A 32-byte digest of the parameters that fix the arithmetic (for an
        `RNSRing`: the degree `N`, the primes in order and the splitting
        degree). Two rings with equal digests are the same ring to a
        transcript."""
        raise NotImplementedError


class Polynomial(metaclass=_ImplementationDispatch):
    """An element of a `Ring`, in whatever representation the ring uses.

    ``Polynomial(ring, ...)`` builds the ring's own element type: the class
    comes from the ring's spec, so a polynomial is always matched to its
    ring's implementation and a caller never names the concrete class.

    The members below are the ones every representation of a ring element
    offers. The RNS element's own surface -- its native handle, its
    representation flag and the transforms that move between representations,
    the per-prime coefficient matrix -- is `RNSPolynomial`'s, which is what
    ``Polynomial(ring)`` returns for an `RNSRing`.

    An element is mutable: the in-place operators and the ``from_*`` loaders
    write into the buffer it already owns, while the binary operators return a
    fresh element. Readers never mutate -- reading a value does not change the
    representation of the object read.
    """

    if TYPE_CHECKING:
        # Declaration only; `_ImplementationDispatch.__call__` is what runs.
        def __new__(
            cls,
            ring: Ring,
            repr: Any = ...,
        ) -> RNSPolynomial:
            """Allocate an element of ``ring``, holding no value yet.

            The ``implementation=`` / ``backend=`` keywords the other fronts
            take are accepted and ignored here: the ring has already fixed
            both.

            :param ring: The parent. Its spec decides the class built.
            :param repr: The representation to mark the fresh buffer as
                holding; the default says "allocated, never written", which is
                what a caller wants before a ``from_*`` loader or an output
                parameter fills it in.
            """
            ...

    #: The parent this element belongs to.
    ring: Ring

    @staticmethod
    def _concrete(
        _implementation: str | None,
        _backend: str | None,
        ring: Ring | None = None,
        *_args,
        **_kwargs,
    ) -> type:
        if ring is None:
            raise TypeError("Polynomial(ring) needs the ring it belongs to")
        element_cls = ring.spec.element_cls
        if element_cls is None:
            raise TypeError(f"{ring.spec} has no element type")
        return element_cls

    # --- loading and reading values ---

    def from_array(self, array: Sequence[int]) -> Polynomial:
        """Load integer coefficients, low degree first, and return ``self``.

        Shorter than the ring's degree is padded with zeros. Values are taken
        as signed and reduced into the modulus.
        """
        raise NotImplementedError

    def from_bigint_array(self, array: Sequence[int]) -> Polynomial:
        """Load coefficients too wide for a machine word, and return ``self``.

        The path `from_array` cannot take: it reads each value as an int64,
        so a coefficient at full modulus width has to come through here.
        """
        raise NotImplementedError

    def get_polynomial(self, signed: bool = False) -> list[int]:
        """The coefficients as Python integers, low degree first.

        Over several primes, each coefficient is rebuilt from its residues as
        a Python integer, one big-integer computation per coefficient. When
        the residues are enough, `to_uint64` returns them in one native call.

        :param signed: Report each coefficient as the representative of
            smallest absolute value, in ``(-q/2, q/2]``, rather than in
            ``[0, q)``. What to use when the coefficients are noise.
        """
        raise NotImplementedError

    def __iter__(self) -> Iterator:
        """Iterate the value in whatever per-residue rows the representation
        keeps. Present for compatibility with a list; not an efficient
        iterator, and `get_polynomial` is what returns plain integers."""
        raise NotImplementedError

    def copy(self) -> Polynomial:
        """A fresh element with the same value and representation."""
        raise NotImplementedError

    def __copy__(self) -> Polynomial:
        return self.copy()

    # --- identity ---

    def get_hash(self) -> list[int]:
        """A 256-bit digest of the value, as four 64-bit words.

        Taken in the mul domain, so the same value hashes the same however the
        element is currently stored. Host-endian and width-dependent: an
        identifier within one process, not across builds.
        """
        raise NotImplementedError

    def digest(self) -> bytes:
        """A 32-byte digest of the value: the four words of `get_hash`,
        little-endian, one after another."""
        return b"".join(int(word).to_bytes(8, "little") for word in self.get_hash())

    def get_hash_pointer(self):
        """`get_hash` left in native memory, for a caller that passes it on."""
        raise NotImplementedError

    def __hash__(self):
        raise TypeError(
            "not a Python hashable object. Call polynomial.get_hash() for cryptographic hash"
        )

    def __eq__(self, value) -> bool:
        """Value equality, against another element, an int, or a list of ints.

        An int compares against the constant polynomial; a list against the
        per-residue constant terms.
        """
        raise NotImplementedError

    # --- the generic C interface ---

    def as_element(self):
        """This element as an ``ArithElement`` for the generic C interface.

        A view, not a copy: the returned struct points at the same storage, so
        it must not outlive this element. Pass it straight into the call that
        uses it; an implementation may return the same struct each time.
        """
        raise NotImplementedError

    # --- ring structure ---

    def automorphism(self, gen: int):
        """``self(X**gen)``: the Galois automorphism of the quotient ring.

        ``gen`` is odd and below ``2 * ring.N``, so that ``X -> X**gen``
        permutes the quotient. Returns a fresh element.
        """
        raise NotImplementedError

    # --- movement in the tower ---

    def base_extend(
        self, ring: Ring | None = None, out: Polynomial | None = None
    ) -> Polynomial:
        """This value in a *larger* ring, up to a multiple of this modulus.

        The result is congruent to this element modulo ``M``, this ring's
        modulus, but is not generally equal to it: the fast conversion behind
        it writes ``x + u * M`` for some ``u`` below this ring's number of
        primes. Reducing back into this ring recovers ``x``, and algebra that
        absorbs multiples of ``M`` never sees the difference. Where the integer
        itself is wanted, use `convert_base` with ``exact=True``.

        Pass the destination ``ring`` to allocate the result, or ``out`` to
        write into an element that already exists.
        """
        raise NotImplementedError

    def convert_base(
        self,
        ring: Ring | None = None,
        out: Polynomial | None = None,
        exact: bool = False,
    ) -> Polynomial:
        """The same value, written over a different set of primes.

        `base_extend` only adds primes. This also drops them, so neither ring
        need contain the other. Nothing is scaled on the way -- `round_division`
        is the operation that divides as it drops primes.

        **The default conversion is not exact:** it writes ``x + u * M``, where
        ``M`` is this ring's modulus and ``u`` is some integer below its number
        of primes. The result is right modulo ``M`` and only modulo ``M``,
        which is all `base_extend`'s callers need -- they reduce back, or their
        algebra absorbs multiples of ``M``. Where neither holds, the term lands
        in the answer at the full size of ``M``.

        ``exact=True`` removes it, for roughly a tenth again of the cost.
        ``u`` is recovered in floating point, so ``x``, as its representative
        in ``[0, M)``, must stay clear of both ends: it needs about
        ``2^-46 * M``, and a quarter of ``M`` is ample. A value that may lie
        anywhere in ``[0, M)`` cannot use it; a signed value much smaller than
        ``M`` qualifies by adding ``M/2`` before and subtracting it after,
        which centers it too.

        Pass the destination ``ring`` to allocate the result, or ``out`` to
        write into an element that already exists.
        """
        raise NotImplementedError

    def mod_reduce(
        self, ring: Ring | None = None, out: Polynomial | None = None
    ) -> Polynomial:
        """This value reduced into a smaller ring of the same tower.

        The modulus shrinks and the value is kept: exact where the smaller
        modulus can hold it. `round_division` is the other direction of the
        same move, dividing the value as it drops the residues.

        Pass the destination ``ring`` to allocate the result, or ``out`` to
        write into an element that already exists.
        """
        raise NotImplementedError

    def round_division(self, ring: Ring) -> Polynomial:
        """Divide by the residues ``ring`` drops, rounding, **in place**.

        The rescale primitive: the value is divided by the product of the
        residues that ``ring`` does not have, to the nearest integer, and
        ``self.ring`` becomes ``ring``. Returns ``self``.

        Not to be confused with `MLWE.round_division`, which moves a whole
        ciphertext and takes a level.
        """
        raise NotImplementedError

    def floor_division(self, ring: Ring) -> Polynomial:
        """`round_division` truncating instead of rounding, in place."""
        raise NotImplementedError

    def round_division_approximate(self, ring: Ring) -> Polynomial:
        """`round_division` through the fast base conversion of the remainder,
        in place: cheaper, and rounded with an error of up to half the number
        of residues dropped. Returns ``self``.
        """
        raise NotImplementedError

    def decompose_digit(
        self,
        ring: Ring,
        primes: list[int],
        log_base: int = 0,
        level: int = 0,
        dropped: int = 0,
        centered: bool = False,
    ) -> Polynomial:
        """A digit of this value's residues, as a new element of ``ring``.

        With ``log_base`` 0, the residue modulo the ``primes`` given: one of
        this ring's primes, or several, whose residue modulo their product is
        carried to ``ring`` by the fast base conversion; as stored, or
        ``centered``. With a ``log_base``, ``primes`` is one prime and the
        digit is digit ``level`` of its residue in base ``2**log_base``, the
        ``dropped`` lowest digits rounded away, unsigned or, if ``centered``,
        balanced. ``ring`` need not hold the primes of this one.
        """
        raise NotImplementedError

    def rescale_to_power_of_two(self, k: int):
        """``round(2^k * c / q)`` for each coefficient, as ``N`` machine words.

        The rescale for a target modulus that is not one this ring's moduli can
        express, which is how an element leaves for a scheme that works at a
        power of two. Coefficients are taken as centered representatives and
        the results modulo 2^k, so a word is the two's-complement pattern of a
        signed value. Exact: the rounding is not carried out in floating point.

        :param k: Width of the target modulus, 1 to 64.
        :returns: A native ``uint64_t[N]``.
        """
        raise NotImplementedError

    def scaled_lift(self, ring: Ring, delta: Any = None) -> Polynomial:
        """This value lifted to a larger ring and scaled by ``delta``.

        The base-extension behind a rescale between moduli that are not nested
        quotients of one another.

        :param ring: The destination ring, which must contain this one.
        :param delta: The per-residue scaling factor, as the native array the
            ring builds (``RNSRing.modulus_ratio(..., return_pointer=True)``).
            None scales by the product of the primes ``ring`` adds: the value
            ``x`` modulo ``q`` becomes ``(Q/q) * x`` modulo ``Q``, exactly.
            Only that default is an operation of the generic interface: with
            ``delta`` given, the lift is not recorded on the execution tape.
        """
        raise NotImplementedError

    # --- sampling into this element ---

    def sample_uniform(self, ntt: bool = True) -> Polynomial:
        """Overwrite with a uniform element of the ring; returns ``self``."""
        raise NotImplementedError

    def sample_gaussian(self, sigma: float, ntt: bool = True) -> Polynomial:
        """Overwrite with discrete-Gaussian coefficients; returns ``self``."""
        raise NotImplementedError

    def sample(
        self, distribution: Any, ntt: bool = True, seed: bytes | None = None
    ) -> Polynomial:
        """Overwrite with coefficients that are independent samples of
        ``distribution``; returns ``self``. See `Ring.random_element_from`,
        which makes a new element this way."""
        raise NotImplementedError

    def sample_exceptional(
        self, seed: bytes | None = None, ntt: bool = True
    ) -> Polynomial:
        """Overwrite with a uniform element of the ring's exceptional set;
        returns ``self``.

        The set is the elements whose CRT components (`crt_components`),
        at every prime, are all one element ``beta = a_0 + a_1 x + ... +
        a_(d-1) x^(d-1)`` of the residue field, ``d = split_degree``, with
        integers ``a_j`` below the smallest prime p_min -- the same integers
        at every prime. There are ``p_min^d`` of them
        (`exceptional_set_size`). Two distinct ones differ by an element
        whose components are all ``beta - beta'``; its coefficients differ
        by integers in ``(-p_min, p_min)``, not all 0, so it is nonzero in
        every residue field, and the difference is invertible. Their
        evaluation points are thus one point in every slot.

        The ``a_j`` are uniform below p_min: drawn from ``seed`` by
        `vfhe.crypto.seeded`, or fresh by `vfhe.crypto.entropy` when it is
        None.
        """
        raise NotImplementedError

    # --- arithmetic ---

    def __add__(self, other) -> Polynomial:
        """``self + other``, for another element or an int."""
        raise NotImplementedError

    def __radd__(self, other) -> Polynomial:
        return self.__add__(other)

    def __iadd__(self, other) -> Self:
        """``self += other``, reusing this element's buffer."""
        raise NotImplementedError

    def __sub__(self, other) -> Polynomial:
        """``self - other``, for another element or an int."""
        raise NotImplementedError

    def __rsub__(self, other) -> Polynomial:
        return (-self) + other

    def __isub__(self, other) -> Self:
        """``self -= other``, reusing this element's buffer."""
        raise NotImplementedError

    def __mul__(self, other) -> Polynomial:
        """``self * other``: another element, an int, or one int per residue.

        Both operands are moved to the mul domain first, and the result lands
        in the smaller of the two rings.
        """
        raise NotImplementedError

    def __rmul__(self, other) -> Polynomial:
        return self.__mul__(other)

    def __imul__(self, other) -> Self:
        """``self *= other``, reusing this element's buffer.

        The form to prefer in a loop: the binary operators allocate a result
        per iteration, which dominates the kernels they call.
        """
        raise NotImplementedError

    def __neg__(self) -> Polynomial:
        raise NotImplementedError


class Field(ArithParent, metaclass=_ImplementationDispatch):
    """A finite field F_(p^d).

    ``Field(modulus, degree=1, ...)`` builds a concrete implementation. The
    first two parameters are the ones every implementation takes:

    - ``modulus`` -- the prime p.
    - ``degree`` -- the extension degree d; 1 (the default) is the prime
      field F_p. Some implementations serve only ``degree=1``.

    Anything after them is implementation-specific -- the extension field,
    for instance, takes ``w`` defining ``x**degree - w``.

    Left unnamed, the implementation is chosen from the parameters: a
    ``degree``-1 modulus above 64 bits that is a pseudo-Mersenne prime the
    ``pmf`` kernels cover resolves to ``pmf``; everything else resolves to
    ``field``, the extension field over a `Modulus`. Pass ``implementation=``
    / ``backend=`` to name one explicitly; either way the modulus width is
    checked against the resolved backend's constraints.

    Unlike `Ring`, the members below are the whole common surface and every
    implementation carries all of them: the two that exist differ in how an
    element is stored, not in what a field offers. An implementation may add
    to it -- `PseudoMersenneField` also serves transform plans and roots of
    unity -- and code that uses such an addition names that class.
    """

    if TYPE_CHECKING:
        # Declaration only; `_ImplementationDispatch.__call__` is what runs.
        def __init__(
            self,
            modulus: int,
            degree: int = 1,
            w: int | None = None,
            *,
            implementation: str | None = None,
            backend: str | None = None,
        ) -> None:
            """Build F_(modulus^degree).

            :param modulus: The characteristic p, a prime. Capped at 62 bits
                by the native kernels, which reduce from a lazy range four
                times the modulus.
            :param degree: The extension degree d. 1 is the prime field.
            :param w: For ``degree > 1``, the constant in the defining
                polynomial ``x**degree - w``, which the caller is responsible
                for making irreducible. Ignored at ``degree=1``, and not
                accepted by an implementation that serves only prime fields.
            :param implementation: Name the representation instead of letting
                the modulus choose (``'field'`` or ``'pmf'``).
            :param backend: Name how that representation's operations run
                instead of taking its best available.
            """

    @staticmethod
    def _concrete(
        implementation: str | None,
        backend: str | None,
        modulus: int | None = None,
        degree: int = 1,
        *_args,
        **_kwargs,
    ) -> type:
        bits = modulus.bit_length() if isinstance(modulus, int) else None
        if implementation is None:
            implementation = "field"
            if degree == 1 and isinstance(modulus, int) and modulus.bit_length() > 64:
                # Imported here: impl modules import this one at load time.
                from .impl.pmf.pseudo_mersenne import is_pseudo_mersenne

                if is_pseudo_mersenne(modulus):
                    implementation = "pmf"
        return resolve(implementation, backend, prime_bits=bits).parent_cls

    #: The characteristic: the prime p this field is built over.
    prime: int

    #: The extension degree d. 1 for a prime field. `d` is the short name for
    #: the same value, which is what the coefficient kernels are written in
    #: terms of.
    degree: int
    d: int

    #: 0, 1 and 2 as elements, built once with the field.
    zero: FieldElement
    one: FieldElement
    two: FieldElement

    @property
    def order(self) -> int:
        """The number of elements of the field, ``prime**degree``."""
        raise NotImplementedError

    @property
    def two_adicity(self) -> int:
        """The largest ``k`` with ``2**k`` dividing ``prime - 1``.

        A transform over this field needs a primitive 2n-th root of unity, so
        ``log2(n) + 1`` is at most this. It is 1 for many primes -- among them
        ``2**61 - 1`` -- and such a field admits no transform of length above
        1.
        """
        raise NotImplementedError

    def __call__(self, value: int) -> FieldElement:
        """``value`` reduced into the field: the short way to build an element.

        `FieldElement(field, value)` is the same thing spelled out, and takes
        the forms this does not (a coefficient list, for an extension field).
        """
        raise NotImplementedError

    @property
    def exceptional_set_size(self) -> int:
        """|A| for any field is its order: every nonzero difference of two
        field elements is invertible, so the whole field is exceptional."""
        return self.order

    def digest(self) -> bytes:
        """A 32-byte digest of the parameters that fix the arithmetic: the
        prime, the degree and, for an extension, the constant `w` of its
        defining polynomial `x^degree - w`. Two fields with equal digests are
        the same field to a transcript."""
        parts = [b"field", int_digest(int(self.prime)), int_digest(int(self.degree))]
        w = getattr(self, "w", 0) if self.degree > 1 else 0
        parts.append(int_digest(int(w)))
        return chain_digest(parts)

    def lagrange_interpolate(self, values, x) -> FieldElement:
        """Evaluate at `x` the polynomial that takes the value ``values[t]`` at
        the integer ``t``, for ``t = 0, 1, ..., k`` with ``k = len(values) -
        1``.

        That polynomial is the Lagrange interpolant on the nodes ``0, ...,
        k``, of degree at most `k`. For example, ``values = [3, 4, 7]`` are
        the values of ``t^2 + 3`` at 0, 1 and 2, so at ``x = 5`` the result
        is 28.

        The Lagrange denominator of node `t` is ``prod_{j != t} (t - j) =
        (-1)^(k-t) t! (k-t)!``. All of them are therefore known from the
        integer ``k!``, whose inverse is computed modulo `prime`: no field
        element is inverted.

        This definition works for any field. An implementation may replace it
        with a native one.

        Raises ValueError when `values` is empty, or when the nodes are not
        distinct in this field (``len(values) > prime``).

        :param values: the polynomial's values at ``0, 1, ..., k``, elements
            of this field.
        :param x: the point to evaluate at, an element of this field.
        """
        count = len(values)
        if count == 0:
            raise ValueError("lagrange_interpolate needs at least one value")
        if count > self.prime:
            raise ValueError(
                f"{count} integer nodes are not distinct modulo {self.prime}"
            )
        k = count - 1
        if k == 0:
            return values[0]
        diffs = [x - j for j in range(count)]
        suffix = [self.one] * count  # suffix[t] = prod_{j > t} (x - j)
        for t in range(k, 0, -1):
            suffix[t - 1] = suffix[t] * diffs[t]
        total = self.zero
        prefix = self.one
        binomial = 1
        for t in range(count):
            term = values[t] * (prefix * suffix[t]) * binomial
            total = total - term if (k - t) & 1 else total + term
            prefix = prefix * diffs[t]
            binomial = binomial * (k - t) // (t + 1)
        return total * pow(math.factorial(k), -1, self.prime)

    def _uniform_from_seed(self, seed: bytes) -> FieldElement:
        """One uniform element, a pure function of ``seed``.

        The single sampling primitive an implementation supplies; the public
        samplers below are spelled once here in terms of it.
        """
        raise NotImplementedError

    def digest_elements(self, elements) -> bytes:
        """The digest of a handful of elements, without building a vector.

        Exactly ``FieldVector(self, elements).hash()``, and so exactly the
        matching entry of `FieldVector.hash_elements` -- the same bytes, in
        index order, one element after another.

        What it avoids is the vector. A vector of two elements still
        allocates a plane per coefficient, the pointer table and the struct
        the kernels read -- at a handful of elements that is most of the cost
        and none of it is hashing. Use it where the elements are already
        objects and a vector would exist only to be hashed; hash a vector you
        already have.
        """
        return FieldVector(self, list(elements)).hash()

    def element_from_seed(self, seed: bytes, index: int) -> FieldElement:
        """Samples the element at position `index` based on `seed` and `index`.
        The result, per element, is the same as calling `FieldVector.sample_random` for the entire vector.

        This is different from ``field.element_from_seed(seed, i)``, which would sample randomness based on the `seed` only.
        """
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"index must be an int, not {type(index).__name__}")
        if index < 0:
            raise ValueError(f"index must not be negative, got {index}")
        one = FieldVector(self, 1)
        one.sample_random(seed, index)
        return one[0]

    def random_element(self, seed: bytes | None = None) -> FieldElement:
        """A uniform element of the field.

        Deterministic from ``seed`` when one is given -- the same seed gives
        the same element on every engine -- and expanded from a fresh
        ``vfhe.crypto`` seed otherwise.
        """
        if seed is None:
            seed = entropy.bytes(SEED_BYTES)
        return self._uniform_from_seed(seed)

    def random_exceptional(
        self, seed: bytes | None = None, bound: int | None = None
    ) -> FieldElement:
        """A uniform element of the field's exceptional set, which for a field
        is the whole field: `random_element`, deterministic from ``seed`` when
        one is given.

        With ``bound``, a uniform element of the subset whose ``degree``
        coefficients are integers below ``bound`` instead (``bound^degree``
        elements; any subset of a field is exceptional), drawn by
        `vfhe.crypto.seeded` as `Ring.random_exceptional` draws its
        components' coefficients: with ``bound`` the ring's smallest prime
        and the residue field at one of its primes, this is every CRT
        component there of the ring element from the same seed, so fields of
        different characteristic read one ring element alike.
        """
        if bound is None:
            return self.random_element(seed)
        if seed is None:
            coefficients = entropy.below_many(self.degree, bound)
        else:
            coefficients = seeded.below_many(
                self.degree, bound, _EXCEPTIONAL_CONTEXT, seed
            )
        if self.degree == 1:
            return FieldElement(self, coefficients[0])
        return FieldElement(self, coefficients)


class FieldElement(metaclass=_ImplementationDispatch):
    """One element of a `Field`, in whatever representation the field uses.

    ``FieldElement(field, value)`` builds the field's own element type: the
    class comes from the field's spec, so an element is always matched to its
    field's implementation and a caller never names the concrete class.

    Elements are immutable in use: every operator returns a fresh element.
    An int on either side of an operator is reduced into the field first, so
    ``element + 3`` and ``3 - element`` both work; anything else returns
    NotImplemented, which is what lets the other operand's reflected method
    take its turn -- ``element * vector`` reaches the vector.

    An implementation must provide the arithmetic primitives and `inverse`,
    `hash` and equality. `square` and division have a default here written
    against those, which an implementation may replace with a cheaper one.

    Prefer a `FieldVector` wherever the same operation applies to many
    elements: one call into C rather than n.
    """

    __slots__ = ()

    if TYPE_CHECKING:
        # Declaration only; `_ImplementationDispatch.__call__` is what runs.
        def __init__(
            self,
            field: Field,
            value: int | Sequence[int] | None = None,
            *,
            implementation: str | None = None,
            backend: str | None = None,
        ) -> None:
            """Build an element of ``field``.

            :param field: The parent. Its spec decides the class built.
            :param value: An int, reduced into the field; a sequence of
                coefficients, low degree first, for an extension field; or
                None for zero. An implementation serving only prime fields
                takes the int form alone.
            :param implementation: Ignored -- the field already fixes the
                implementation. Accepted so that every front takes the same
                keywords.
            :param backend: Ignored, as ``implementation``.
            """

    #: The parent this element belongs to.
    field: Field

    @staticmethod
    def _concrete(
        _implementation: str | None,
        _backend: str | None,
        field: Field | None = None,
        *_args,
        **_kwargs,
    ) -> type:
        if field is None:
            raise TypeError("FieldElement(field) needs the field it belongs to")
        element_cls = field.spec.element_cls
        if element_cls is None:
            raise TypeError(f"{field.spec} has no element type")
        return element_cls

    def __add__(self, other: FieldElement | int) -> FieldElement:
        raise NotImplementedError

    def __radd__(self, other: FieldElement | int) -> FieldElement:
        """``other + self``; addition commutes, so this is `__add__`."""
        return self.__add__(other)

    def __sub__(self, other: FieldElement | int) -> FieldElement:
        raise NotImplementedError

    def __rsub__(self, other: FieldElement | int) -> FieldElement:
        """``other - self``: the operands reversed, not a delegation."""
        raise NotImplementedError

    def __neg__(self) -> FieldElement:
        raise NotImplementedError

    def __mul__(self, other: FieldElement | int) -> FieldElement:
        raise NotImplementedError

    def __rmul__(self, other: FieldElement | int) -> FieldElement:
        """``other * self``; multiplication commutes, so this is `__mul__`."""
        return self.__mul__(other)

    def __pow__(self, exponent: int) -> FieldElement:
        """``self ** exponent``. The exponent is a plain integer, not reduced
        modulo the group order."""
        raise NotImplementedError

    def square(self) -> FieldElement:
        """``self * self``, which an implementation may do cheaper."""
        return self.__mul__(self)

    def frobenius(self, k: int = 1) -> FieldElement:
        """``self ** (prime ** k)``: the k-th power of the Frobenius
        automorphism.

        It generates the Galois group of the field over its prime subfield,
        which is cyclic of order ``degree``, so ``k`` matters only modulo
        ``degree`` and the identity is ``k = 0``. Over a prime field it is
        the identity for every ``k``.

        Spelled here as the exponentiation it is defined as, one power of
        the characteristic at a time rather than by raising to ``p ** k`` in
        one go. The two cost the same -- both walk ``k * log2(p)`` bits -- and
        this way the exponent stays one word wide however large ``k`` is. An
        implementation that can compute it as the F_p-linear map on
        coefficients it also is -- a permutation of the positions with a
        constant each -- replaces this.
        """
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"k must be an int, not {type(k).__name__}")
        if k < 0:
            raise ValueError("k must not be negative; the group is cyclic of order d")
        result = self
        for _ in range(k % self.field.degree):
            result = result**self.field.prime
        return result

    def inverse(self) -> FieldElement:
        """The multiplicative inverse. Raises ValueError for zero."""
        raise NotImplementedError

    def __truediv__(self, other: FieldElement | int) -> FieldElement:
        """``self / other``: one inversion and one multiplication."""
        rhs = other if isinstance(other, FieldElement) else self.field(other)
        return self.__mul__(rhs.inverse())

    def __rtruediv__(self, other: FieldElement | int) -> FieldElement:
        """``other / self``."""
        lhs = other if isinstance(other, FieldElement) else self.field(other)
        return lhs.__mul__(self.inverse())

    def __int__(self) -> int:
        """The value as a Python integer.

        Defined where the element is a scalar -- a prime field, or an
        extension element whose only nonzero coefficient is the constant one.
        An implementation raises rather than silently dropping coefficients.
        """
        raise NotImplementedError

    def __bool__(self) -> bool:
        """False exactly for zero."""
        return self != self.field.zero

    def hash(self) -> bytes:
        """A 32-byte digest of the value.

        The leaf digest a Merkle tree over field elements takes. Pinned to the
        canonical value, so an element digests the same however it was built;
        host-dependent, so it identifies within one process, not across
        builds.
        """
        raise NotImplementedError

    def digest(self) -> bytes:
        """A 32-byte digest of the value: the same bytes as `hash`."""
        return self.hash()

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal


#: How many bytes one window of `FieldVector.chunks` covers, across every
#: vector the sequence has in hand. Sized to a core's own L2 rather than the
#: shared last level, so that a window stays resident while the sequence runs
#: over it even when other cores are busy.
CHUNK_BUDGET_BYTES = 2 << 20

#: How far past the last level of cache a sequence must reach before
#: `FieldVector.chunks` splits it into windows. Below this it hands back a
#: single window, because a sequence whose vectors nearly fit is already
#: reading them from cache and windowing it would only add work.
CHUNK_CACHE_MARGIN = 4


#: Buffer formats `index_buffer` accepts: unsigned, and 8 bytes wide once the
#: itemsize agrees. Signed ones are excluded on purpose -- a negative index
#: means "from the end" in a sequence and would be a huge positive here.
_INDEX_FORMATS = frozenset({"Q", "L", "N"})


def _sample_positions(indices, length: int) -> list[int]:
    """`indices` as a list of sequence positions, checked, for an
    implementation with no kernel to hand them to.

    Positions into the draw stream rather than into a vector, so the only
    bound is that they are not negative -- a caller may ask for a position no
    fill has ever reached.
    """
    positions = [int(i) for i in indices]
    if len(positions) != length:
        raise ValueError(f"expected {length} indices, got {len(positions)}")
    if any(i < 0 for i in positions):
        raise ValueError("indices must not be negative")
    return positions


def index_buffer(indices):
    """`indices` as a one-dimensional buffer of unsigned 64-bit items, or None
    when it is not one and has to be walked as a sequence.

    Kept here rather than in an implementation because the fast path is part
    of `FieldVector.query`'s contract, and every implementation with a gather
    kernel decides the same way.
    """
    try:
        view = memoryview(indices)
    except TypeError:
        return None
    if view.ndim != 1 or not view.c_contiguous:
        return None
    if view.itemsize != 8 or view.format not in _INDEX_FORMATS:
        return None
    return view


def _check_reindex(bits, offset: int, length: int) -> list[int]:
    """Check `FieldVector.reindex`'s `bits` and `offset` against a vector of
    `length` elements, and return `bits` as the kernels take it: one int per
    bit of the result's indices, -1 where `bits` has None.

    Raises ValueError when `bits` has more than 63 entries, when an entry
    is a negative int, when `offset` is negative, when the map would read a
    source bit twice, when `offset` sets a source bit, or when the map would
    read past the end.
    """
    bits = [None if b is None else int(b) for b in bits]
    if len(bits) > 63:
        raise ValueError(f"cannot reindex onto 2^{len(bits)} elements")
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    mapped = 0
    for b in bits:
        if b is None:
            continue
        if b < 0:
            raise ValueError(f"a source bit must be non-negative or None, got {b}")
        if mapped >> b & 1:
            raise ValueError(f"source bit {b} is read twice")
        mapped |= 1 << b
    if offset & mapped:
        raise ValueError("offset sets a source bit")
    if offset | mapped >= length:
        raise ValueError(
            f"the map reads index {offset | mapped} of a vector of {length}"
        )
    return [-1 if b is None else b for b in bits]


def _check_bit_field(
    n: int,
    values: array | memoryview,
    start: int,
    shift: int,
    width: int,
    high: array | memoryview | None = None,
) -> int:
    """The preconditions of `FieldVector.set_uint64` on a vector of `n`
    elements; returns the number of values."""
    words = 64 if high is None else 128
    if not 0 <= shift < words or not 1 <= width <= 64:
        raise ValueError(
            f"need 0 <= shift < {words} and 1 <= width <= 64, got {shift}, {width}"
        )
    for buffer in (values,) if high is None else (values, high):
        view = memoryview(buffer)
        if view.itemsize != 8 or view.format not in ("Q", "L"):
            raise TypeError("values must be buffers of 64-bit unsigned integers")
    count = len(memoryview(values))
    if high is not None and len(memoryview(high)) != count:
        raise ValueError("values and high differ in length")
    if not 0 <= start <= start + count <= n:
        raise ValueError(f"{count} values from {start} into {n} elements")
    return count


def _check_radix_decomposition(
    n: int,
    values: array | memoryview,
    width: int,
    digits: int,
    high: array | memoryview | None = None,
    columns: int = 1,
) -> int:
    """The preconditions of `FieldVector.set_radix_decomposition` on a vector of `n`
    elements; returns the number of values."""
    if not 1 <= width <= 64 or digits < 0 or columns < 1:
        raise ValueError(
            "need 1 <= width <= 64, digits >= 0 and columns >= 1, "
            f"got {width}, {digits}, {columns}"
        )
    # The values only have to fit as digits, checked below, not as elements.
    count = _check_bit_field(len(memoryview(values)), values, 0, 0, width, high)
    if count % columns:
        raise ValueError(f"{count} values do not fill rows of {columns} columns")
    if digits * count > n:
        raise ValueError(f"{digits} digits of {count} values into {n} elements")
    return count


def product_sums_fit_kernel(
    tables: list, sums: list, nodes: int, limits: tuple[int, int, int, int, int]
) -> bool:
    """Check whether a call of `FieldVector.fold_product_sums` fits a native
    kernel's fixed limits.

    `limits` is the kernel's ``(tables, nodes, sums, products, factors)``
    maxima: how many tables, nodes and sums it takes, how many products over
    all the sums together, and how many factors in any one product. An empty
    list of sums does not fit: the kernels need at least one.
    """
    max_tables, max_nodes, max_sums, max_products, max_factors = limits
    products = [product for entry in sums for product in entry]
    return (
        bool(sums)
        and len(tables) <= max_tables
        and nodes <= max_nodes
        and len(sums) <= max_sums
        and len(products) <= max_products
        and all(len(factors) <= max_factors for _, factors in products)
    )


def encode_product_sums(sums: list) -> array:
    """Flatten `sums` into the array of words the native fold kernels read.

    `sums` is the argument of `FieldVector.fold_product_sums`: a list of
    sums, each a list of signed products ``(sign, factors)``, with ``sign``
    1 or -1 and ``factors`` the indices of the tables multiplied. The words
    are, in order: the number of sums; then, for each sum, the number of
    its products; and for each product, 1 if its sign is -1 and 0
    otherwise, the number of its factors, and the factors' indices.

    For example, the one sum ``f_0 f_1 - f_2``, written
    ``[[(1, (0, 1)), (-1, (2,))]]``, becomes ``[1, 2, 0, 2, 0, 1, 1, 1, 2]``:
    one sum of two products; then ``+``, two factors, tables 0 and 1; then
    ``-``, one factor, table 2.

    The words come back as an ``array.array("Q", ...)`` (unsigned 64-bit
    integers), which the kernels take without a copy.
    """
    words = [len(sums)]
    for entry in sums:
        words.append(len(entry))
        for sign, factors in entry:
            words += [int(sign < 0), len(factors), *factors]
    return array("Q", words)


def _check_fold_product_sums(
    tables: list, sums: list, nodes: int, weights: FieldVector | None
) -> None:
    """The preconditions of `FieldVector.fold_product_sums`."""
    length = len(tables[0])
    if length % 2:
        raise ValueError(f"length {length} is odd; the tables are read in pairs")
    for table in tables:
        if len(table) != length:
            raise ValueError(f"length mismatch: {length} and {len(table)}")
        if table.field != tables[0].field:
            raise ValueError("tables belong to different fields")
    if weights is not None:
        if len(weights) != length // 2:
            raise ValueError(f"{len(weights)} weights for {length // 2} pairs")
        if weights.field != tables[0].field:
            raise ValueError("weights belong to a different field")
    if nodes < 1:
        raise ValueError(f"need at least one node, got {nodes}")
    for products in sums:
        if not products:
            raise ValueError("a sum needs at least one product")
        for sign, factors in products:
            if sign not in (1, -1):
                raise ValueError(f"a sign is 1 or -1, got {sign}")
            if not factors or any(not 0 <= j < len(tables) for j in factors):
                raise ValueError(f"factors {factors} do not index the tables")


class FieldVector(metaclass=_ImplementationDispatch):
    """Many elements of one `Field`, held together in one buffer.

    A vector exists because a length-n operation costs one call into C
    instead of n: the kernels see whole arrays, so they vectorize across
    elements and the per-element boundary crossing disappears. Prefer it to a
    Python list of elements wherever the same operation applies to all of
    them.

    ``FieldVector(field, n)`` builds n zeros and ``FieldVector(field,
    values)`` builds from a sequence; either way the class comes from the
    field's spec, so a vector is always matched to its field's
    implementation and a caller never names the concrete class. A field whose
    implementation has no vector type raises TypeError.

    An implementation must provide the operations whose cost is the point --
    elementwise ``+ - *``, broadcast against a single element, `scale`,
    `sum`, and the movement and encoding it needs. The rest have a default
    here, written once against those: correct for any implementation, and
    replaceable by one that can do better.

    Vectors are mutable through `__setitem__`, so they are not hashable;
    `hash` is the digest of the contents, as on an element. Every arithmetic
    operation returns a fresh vector rather than writing into an operand.
    """

    if TYPE_CHECKING:
        # Declaration only; `_ImplementationDispatch.__call__` is what runs.
        def __init__(
            self,
            field: Field,
            values: int | Iterable,
            *,
            implementation: str | None = None,
            backend: str | None = None,
        ) -> None:
            """Build a vector over ``field``.

            :param field: The parent of every element. Its spec decides the
                class built.
            :param values: A length, which builds that many zeros, or a
                sequence of elements and ints to load.
            :param implementation: Ignored -- the field already fixes the
                implementation. Accepted so that every front takes the same
                keywords.
            :param backend: Ignored, as ``implementation``.
            """

    #: The parent every element belongs to.
    field: Field

    # An implementation stores a vector as *planes*: one buffer per
    # coefficient (or limb) of an element, holding that coefficient of every
    # element contiguously, each padded to a length the kernels can run in
    # whole groups. That is what makes an operation a fixed number of calls
    # over length-n runs instead of n calls over one element, and the C side
    # states the contract at the vector declaration in ``arith.h``. The three
    # members below are that storage; they are not private to one
    # implementation, they are the layout every implementation here meets.

    #: The native handle the kernels take (a ``FieldVector`` / ``PMFVector``
    #: struct pointing at this vector's planes). Borrowed: it must not
    #: outlive the vector that owns them.
    _struct: Any
    #: One buffer per coefficient or limb, each `_allocated_n` words long.
    _planes: list[Any]
    #: Padded length of each plane: at least ``len(self)``, rounded up to what
    #: the kernels process in whole groups.
    _allocated_n: int

    @staticmethod
    def _concrete(
        _implementation: str | None,
        _backend: str | None,
        field: Field | None = None,
        *_args,
        **_kwargs,
    ) -> type:
        if field is None:
            raise TypeError("FieldVector(field, values) needs the field")
        vector_cls = field.spec.vector_cls
        if vector_cls is None:
            raise TypeError(
                f"{field.spec} has no vector type; "
                f"registered implementations with one: "
                f"{[str(s) for s in registered().values() if s.vector_cls]}"
            )
        return vector_cls

    #: A vector holds elements, so it cannot be a dict key: `hash` below is a
    #: digest of the contents, not an identity.
    __hash__: ClassVar[None] = None

    # --- shape and access ---

    def __len__(self) -> int:
        raise NotImplementedError

    def __iter__(self) -> Iterator[FieldElement]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> FieldElement:
        """The element at ``index``, negative counting from the end."""
        raise NotImplementedError

    def __setitem__(self, index: int, value) -> None:
        """Write an element or an int at ``index``, in place."""
        raise NotImplementedError

    def to_list(self) -> list[FieldElement]:
        """The contents as a list of elements, in order.

        One call into C for the whole buffer; the per-element cost that
        remains is building the Python objects.
        """
        raise NotImplementedError

    def copy(self) -> FieldVector:
        """A fresh vector with the same contents."""
        raise NotImplementedError

    def set_uint64(
        self,
        values: array | memoryview,
        start: int = 0,
        shift: int = 0,
        width: int = 64,
        high: array | memoryview | None = None,
    ) -> None:
        """Element ``start + i`` becomes ``(v_i >> shift) mod 2^width``, for
        every ``i < len(values)``, in place, where ``v_i = values[i] +
        2^64 high[i]`` (``values[i]`` without `high`).

        `values` and `high` are ``array('Q')``s (or any buffers of 64-bit
        unsigned integers) of one length that fits from `start`. With the
        defaults this loads the integers themselves; with a `shift` and a
        `width` it loads one bit field of each, such as one base-``2^width``
        digit. Needs ``1 <= width <= 64`` and ``0 <= shift < 64``, or
        ``< 128`` with `high`.
        """
        count = _check_bit_field(len(self), values, start, shift, width, high)
        mask = (1 << width) - 1
        for i in range(count):
            value = values[i] if high is None else values[i] | high[i] << 64
            self[start + i] = (value >> shift) & mask

    def set_radix_decomposition(
        self,
        values: array | memoryview,
        width: int,
        digits: int,
        high: array | memoryview | None = None,
        columns: int = 1,
    ) -> None:
        """The base-``2^width`` digits of the integers ``v_i = values[i] +
        2^64 high[i]`` (``values[i]`` without `high`), least significant
        first, one block of ``len(values)`` elements per digit: element ``j *
        len(values) + i`` becomes ``(v_i >> (j * width)) mod 2^width`` for
        ``j < digits``, in place. Digits past bit 128 are zero.

        With `columns`, the values are read as a matrix of ``len(values) //
        columns`` rows of `columns` entries, stored row by row, and every
        block holds it column by column: element ``j * len(values) + k * rows
        + i`` is digit ``j`` of ``v_(i * columns + k)``.

        `values` and `high` are as in `set_uint64`. Needs ``1 <= width <=
        64``, `columns` dividing ``len(values)`` and ``digits * len(values)
        <= len(self)``; the elements past the blocks are left as they are.
        """
        count = _check_radix_decomposition(
            len(self), values, width, digits, high, columns
        )
        rows = count // columns
        mask = (1 << width) - 1
        for at in range(count):
            value = values[at] if high is None else values[at] | high[at] << 64
            i, k = divmod(at, columns)
            for j in range(digits):
                self[j * count + k * rows + i] = (value >> (j * width)) & mask

    def to_uint64(self) -> array | None:
        """The elements as an ``array('Q')``, or None when one of them is not
        an integer below ``2^64``."""
        out = array("Q")
        for element in self:
            value = int(element)
            if value >> 64:
                return None
            out.append(value)
        return out

    def coefficients(self) -> list[array]:
        """The coordinates of the elements over the prime subfield: over
        ``F_p[x] / (x^d - w)``, entry ``i`` of the ``j``-th ``array('Q')`` is
        the coefficient of ``x^j`` in element ``i``, for ``j < d``. Defined
        for the extension fields of word-sized primes (`ExtensionField`,
        including ``d = 1``)."""
        raise NotImplementedError(
            f"{type(self.field).__name__} elements have no coefficients of 64 bits"
        )

    def set_coefficients(
        self, coefficients: Sequence[array | memoryview], start: int = 0
    ) -> None:
        """Element ``start + i`` becomes ``sum_j (coefficients[j][i] mod p)
        x^j``, for every ``i`` below the common length of the ``d`` buffers
        of 64-bit unsigned integers in `coefficients` (``array('Q')``s, say),
        which must fit from `start`. The inverse of `coefficients`, with the
        same domain."""
        raise NotImplementedError(
            f"{type(self.field).__name__} elements have no coefficients of 64 bits"
        )

    # --- arithmetic ---

    def __add__(self, other) -> FieldVector:
        """Elementwise ``self + other``, or broadcast against one element."""
        raise NotImplementedError

    def __radd__(self, other) -> FieldVector:
        raise NotImplementedError

    def __sub__(self, other) -> FieldVector:
        """Elementwise ``self - other``, or broadcast against one element."""
        raise NotImplementedError

    def __rsub__(self, other) -> FieldVector:
        raise NotImplementedError

    def __neg__(self) -> FieldVector:
        raise NotImplementedError

    def __mul__(self, other) -> FieldVector:
        """Elementwise ``self * other``, or broadcast against one element."""
        raise NotImplementedError

    def __rmul__(self, other) -> FieldVector:
        raise NotImplementedError

    def scale(self, value, out: FieldVector | None = None) -> FieldVector:
        """Every element multiplied by one element (or int): the broadcast
        `__mul__` under the name that says there is no second vector."""
        raise NotImplementedError

    # --- the same operations, with a destination ---
    #
    # Every dunder above allocates its result, which is right for an expression
    # written once and wrong for one written per chunk: there the intermediates
    # are the same shape every time and want one buffer, not a new one. These
    # take `out` for that, and `view` supplies the chunks -- the two together
    # are what let a fused expression stay in Python.

    def add(self, other, out: FieldVector | None = None) -> FieldVector:
        """`self + other`, into `out` when given."""
        raise NotImplementedError

    def sub(self, other, out: FieldVector | None = None) -> FieldVector:
        """`self - other`, into `out` when given."""
        raise NotImplementedError

    def mul(self, other, out: FieldVector | None = None) -> FieldVector:
        """`self * other`, into `out` when given."""
        raise NotImplementedError

    def rsub(self, other, out: FieldVector | None = None) -> FieldVector:
        """``other - self`` for one element ``other``, into `out` when given.

        Not `sub` with the operands swapped: subtraction does not commute, and
        this is the one kernel for it. Worth a name because the alternative --
        negate, then add -- is two passes where this is one.
        """
        raise NotImplementedError

    def neg(self, out: FieldVector | None = None) -> FieldVector:
        """`-self`, into `out` when given."""
        raise NotImplementedError

    def fma(self, b, c, out: FieldVector | None = None) -> FieldVector:
        """``self + b * c``, with the product formed and consumed in one pass.

        The one fused expression worth a primitive, because it is the shape
        most of them reduce to. A multiply and an add move the product through
        memory twice and allocate a vector nothing else reads; this does
        neither. ``c`` is a vector or one element.

        An implementation without a fused kernel still gives the right answer
        the long way round, so a caller may always write it.
        """
        raise NotImplementedError

    def sum(self) -> FieldElement:
        """The sum of every element, as one element."""
        raise NotImplementedError

    def __pow__(self, exponent: int) -> FieldVector:
        """Elementwise ``self ** exponent`` by square-and-multiply.

        The exponent is a plain integer, not reduced modulo the group order.
        Negative exponents are not accepted: invert first, which is one batch
        inversion rather than n.
        """
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise TypeError(f"exponent must be an int, not {type(exponent).__name__}")
        if exponent < 0:
            raise ValueError("negative exponent; call inverse() first")
        result = type(self)(self.field, [self.field.one] * len(self))
        base = self.copy()
        while exponent > 0:
            if exponent & 1:
                result = result * base
            exponent >>= 1
            if exponent:
                base = base * base
        return result

    def inverse(self) -> FieldVector:
        """The elementwise inverse, by Montgomery's trick.

        One inversion plus three multiplications per element, rather than n
        inversions: the prefix products are formed, the last is inverted, and
        a reverse sweep peels each factor back off. Raises ValueError if any
        element is zero.
        """
        n = len(self)
        if n == 0:
            return type(self)(self.field, 0)
        elements = self.to_list()
        prefix = []
        running = self.field.one
        for element in elements:
            running = running * element
            prefix.append(running)
        running = running.inverse()  # raises for a zero anywhere in the product
        inverses: list[Any] = [None] * n
        for i in range(n - 1, 0, -1):
            inverses[i] = running * prefix[i - 1]
            running = running * elements[i]
        inverses[0] = running
        return type(self)(self.field, inverses)

    # --- movement ---

    def split_even_odd(
        self, block: int = 1, out: tuple[FieldVector, FieldVector] | None = None
    ) -> tuple[FieldVector, FieldVector]:
        """The elements at even and at odd positions, as two half vectors:
        the inverse of `interleave`.

        ``block`` reads the vector as alternating runs of that many elements
        rather than as single ones: run 0 goes to the first result, run 1 to
        the second, run 2 to the first again, and so on. ``block = 1`` is the
        plain deinterleave; ``block = len(self) // 2`` is the two halves. It
        must divide ``len(self) // 2``.
        """
        raise NotImplementedError

    def _checked_block(self, block: int) -> int:
        """``block`` validated against the length: a positive divisor of half
        of it, with the length itself even."""
        if not isinstance(block, int) or isinstance(block, bool):
            raise TypeError(f"block must be an int, not {type(block).__name__}")
        n = len(self)
        if n % 2:
            raise ValueError(f"length {n} is odd; cannot split into halves")
        if block < 1 or (n // 2) % block:
            raise ValueError(f"block {block} does not divide the half-length {n // 2}")
        return block

    def _block_split_indices(self, block: int) -> tuple[list[int], list[int]]:
        """The two index lists `split_even_odd(block)` collects, for an
        implementation with no kernel of its own for the strided case."""
        block = self._checked_block(block)
        n = len(self)
        lo = [at + i for at in range(0, n, 2 * block) for i in range(block)]
        hi = [at + block + i for at in range(0, n, 2 * block) for i in range(block)]
        return lo, hi

    def chunk_length(self, live: int = 4) -> int:
        """How many elements one window of `chunks` covers.

        `chunks` is the usual way to reach this; take it directly to size a
        scratch vector before the loop starts.

        :param live: How many vectors of this length the sequence has in hand
            at once -- its operands, its result and any scratch.
        :returns: A multiple of `padding_unit`, so `view` accepts it, and
            never longer than this vector.
        """
        raise NotImplementedError

    def _chunk_length(self, element_bytes: int, live: int) -> int:
        """`chunk_length` once an implementation has said what one of its
        elements costs. Only that width differs between implementations, so
        the rest of the sizing lives here."""
        unit = self.padding_unit
        budget = CHUNK_BUDGET_BYTES // (element_bytes * max(live, 1))
        length = max(unit, (budget // unit) * unit)
        return max(min(length, len(self)), 1)

    def chunks(self, live: int = 4):
        """``(start, length)`` windows covering this vector, for running a
        sequence of operations a piece at a time.

        Use it when several operations run over the same long vectors one
        after another. Written the direct way, each operation reads the whole
        vector back from memory before the next one starts; driven through
        these windows, each piece is loaded once and every operation in the
        sequence runs on it while it is still in cache. `view` cuts the
        operands to a window and every operation takes an ``out=``, so the
        sequence is the same calls in the same order::

            scratch = FieldVector(field, max(n for _, n in a.chunks()))
            for start, length in a.chunks():
                x, y = a.view(start, length), b.view(start, length)
                t = scratch.view(0, length)
                x.sub(y, out=t)
                y.fma(t, t, out=result.view(start, length))

        Windows are only worth taking when the vectors are large enough that
        the sequence would otherwise stream them from memory repeatedly, so
        **this yields a single window covering the whole vector until they
        are**, and the loop above is then exactly the direct form. That means
        it is always safe to write; there is no size below which it costs
        something.

        :param live: How many vectors of this length the sequence has in
            hand at once -- its operands, its result and any scratch. It sets
            how wide a window can be, so an underestimate makes them too wide
            to help.
        :returns: ``(start, length)`` pairs in order, together covering the
            vector exactly. `start` and all but the final `length` are
            multiples of `padding_unit`, so `view` accepts every one of them.
        """
        total = len(self)
        length = total if self._fits_cache(live) else self.chunk_length(live)
        for start in range(0, max(total, 1), max(length, 1)):
            yield start, min(length, total - start)

    def _fits_cache(self, live: int) -> bool:
        """Whether a sequence holding `live` vectors of this shape stays near
        enough to cache that splitting it into windows would not pay.

        True when this machine does not report its cache size, so that an
        unknown machine runs the sequence whole rather than on a guess.
        """
        cache = last_level_cache_bytes()
        if cache is None:
            return True
        return self.chain_bytes(live) <= cache * CHUNK_CACHE_MARGIN

    def chain_bytes(self, live: int = 4) -> int:
        """How many bytes a sequence holding `live` vectors of this length
        touches in total.

        What decides whether `chunks` splits into windows, and the figure to
        compare against `last_level_cache_bytes` when reasoning about a sequence: one
        vector can sit well inside the cache while the sequence around it
        does not fit at all.
        """
        raise NotImplementedError

    @property
    def padding_unit(self) -> int:
        """What `view`'s `start` and `length` must be multiples of.

        The width the implementation's buffers are padded to -- its eltwise
        kernels' vector length. `view` states the rule in terms of it; this is
        how a caller learns the number, so that code laying a computation out
        in views can decide where the views can begin rather than guessing a
        kernel constant.
        """
        raise NotImplementedError

    def _like(self, n: int | None = None) -> FieldVector:
        """A vector of this kind and field, `n` elements, contents undefined.

        For a result a kernel is about to write whole. The implementations
        provide it; the operations declared here build their destinations
        through it.
        """
        raise NotImplementedError

    def _destination(
        self, out: FieldVector | None, n: int | None = None
    ) -> FieldVector:
        """Where a result goes: `out` once checked, or a fresh `_like(n)`."""
        raise NotImplementedError

    def _checked_view(
        self, start: int, length: int | None, unit: int
    ) -> tuple[int, int]:
        """``(start, length)`` for `view`, checked against this vector and the
        padding unit its buffers were allocated to.

        ``start`` must be a multiple of ``unit`` so that the view's planes are
        aligned as the kernels require, and ``length`` a multiple of it too
        unless the view runs to the end of this vector -- which is the one
        case where the padding rounding up to ``unit`` is the parent's own.
        """
        n = len(self)
        for name, value in (("start", start), ("length", length)):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
        if length is None:
            length = n - start
        if start < 0 or length < 0 or start + length > n:
            raise ValueError(
                f"view {start}..{start + length} is not inside a vector of {n}"
            )
        if start % unit:
            raise ValueError(f"view start {start} is not a multiple of {unit}")
        if length % unit and start + length != n:
            raise ValueError(
                f"view length {length} is not a multiple of {unit} and does "
                "not reach the end of the vector"
            )
        return start, length

    def view(self, start: int = 0, length: int | None = None) -> FieldVector:
        """``length`` elements from ``start``, sharing this vector's buffers.

        No copy: the result reads and writes the same memory, so a change
        through one is visible through the other, and it keeps this vector
        alive for as long as it lives. That is what lets a cache-blocked
        algorithm stay in Python -- take a view per block and hand it to the
        same whole-vector operations -- where `query` would copy each block.

        The kernels' preconditions are what constrain the two arguments, and
        an implementation states its padding unit: ``start`` must be a
        multiple of it, so the view's buffers are aligned as they were
        allocated to be, and ``length`` must be too unless the view reaches
        the end of this vector. Writing through a view whose length is not a
        whole number of units would otherwise reach into the next elements of
        the parent, which are not the view's to touch.
        """
        raise NotImplementedError

    def frobenius(self, k: int = 1) -> FieldVector:
        """`FieldElement.frobenius` applied to every element.

        An implementation that has the coefficient map replaces this, which
        is the elementwise spelling of the definition.
        """
        return type(self)(self.field, [e.frobenius(k) for e in self.to_list()])

    @staticmethod
    def concat(vectors: list, out: FieldVector | None = None) -> FieldVector:
        """One vector holding every element of `vectors`, in order.

        Reached on the front, so it **dispatches to the operands' own
        implementation** rather than running the generic body below. Without
        that, the documented spelling `FieldVector.concat(...)` would take the
        Python path even where a kernel exists -- the body here is the fallback
        for an implementation that has none, not the normal route.
        """
        vectors = list(vectors)
        if not vectors:
            raise ValueError("concat needs at least one vector")
        own = type(vectors[0]).concat
        if own is not FieldVector.concat:
            return own(vectors, out)
        field = vectors[0].field
        for vector in vectors:
            if vector.field != field:
                raise ValueError("cannot concatenate vectors over different fields")
        values = [e for v in vectors for e in v]
        if out is None:
            return type(vectors[0])(field, values)
        for i, value in enumerate(values):
            out[i] = value
        return out

    @staticmethod
    def fma_interleave(
        a: FieldVector,
        b: FieldVector,
        c_even,
        c_odd,
        out: FieldVector | None = None,
    ) -> FieldVector:
        """Two `fma`s sharing operands, written straight into one vector::

            out[2i]     = a[i] + b[i] * c_even[i]
            out[2i + 1] = a[i] + b[i] * c_odd[i]

        The result has twice the length of `a`. `c_even` and `c_odd` are each
        a vector of `a`'s length or a single element, independently.

        Doing it in one call rather than as two `fma`s and an `interleave`
        keeps the two halves out of memory: they are produced and consumed a
        window at a time, so at large sizes the result is written once rather
        than the halves being written, read back and written again.

        Reached on the front, so it dispatches to the operands' own
        implementation, for the reason `concat` gives.

        :param a: the addend, and the length the operands share.
        :param b: the multiplicand both products share.
        :param c_even: multiplier for the even output positions.
        :param c_odd: multiplier for the odd output positions.
        :param out: where to write, of length ``2 * len(a)``; a new vector
            when omitted.
        :returns: `out`, or the vector allocated for the result.
        """
        if not isinstance(a, FieldVector) or not isinstance(b, FieldVector):
            raise TypeError("fma_interleave takes two vectors")
        own = type(a).fma_interleave
        if own is not FieldVector.fma_interleave:
            return own(a, b, c_even, c_odd, out)
        if len(b) != len(a):
            raise ValueError(f"length mismatch: {len(a)} and {len(b)}")
        result = a._destination(out, 2 * len(a))

        def cut(c, start: int, length: int):
            return c.view(start, length) if isinstance(c, FieldVector) else c

        # Live at once: a, b, the two scratch halves, the result's two
        # halves, and whichever of the multipliers is a vector.
        live = 6 + sum(isinstance(c, FieldVector) for c in (c_even, c_odd))
        windows = list(a.chunks(live=live))
        span = max(length for _, length in windows)
        even, odd = a._like(span), a._like(span)
        for start, length in windows:
            operand, factor = a.view(start, length), b.view(start, length)
            half_even, half_odd = even.view(0, length), odd.view(0, length)
            operand.fma(factor, cut(c_even, start, length), out=half_even)
            operand.fma(factor, cut(c_odd, start, length), out=half_odd)
            type(a).interleave(
                half_even, half_odd, out=result.view(2 * start, 2 * length)
            )
        return result

    @staticmethod
    def lift_twisted(a, b, twist, out: FieldVector | None = None) -> FieldVector:
        """Two vectors combined through a table, into adjacent pairs::

            out[2i]     = a[i] + b[i] * twist[i mod len(twist)]
            out[2i + 1] = a[i] - b[i] * twist[i mod len(twist)]

        The inverse move to `fold_twisted`. The product is formed once per
        pair, and a table shorter than `a` -- its length dividing `len(a)` --
        is read cyclically rather than tiled to `a`'s length. `twist` is a
        vector over `a`'s field or, where the implementation supports it,
        over its prime subfield (see `fold_twisted`).

        Dispatches to the operands' own implementation, for the reason
        `concat` gives; the body here tiles the table and calls
        `fma_interleave` with it and its negation.
        """
        if not isinstance(a, FieldVector) or not isinstance(b, FieldVector):
            raise TypeError("lift_twisted takes two vectors")
        own = type(a).lift_twisted
        if own is not FieldVector.lift_twisted:
            return own(a, b, twist, out)
        if not isinstance(twist, FieldVector):
            raise TypeError("twist must be a FieldVector")
        if len(twist) == 0 or len(a) % len(twist):
            raise ValueError(
                f"a table of {len(twist)} does not divide {len(a)} positions"
            )
        table = (
            twist
            if len(twist) == len(a)
            else type(a).concat([twist] * (len(a) // len(twist)))
        )
        return type(a).fma_interleave(a, b, table, -table, out)

    @staticmethod
    def interleave(even, odd, out: FieldVector | None = None) -> FieldVector:
        """The vector with `even` at the even positions and `odd` at the odd
        ones: the inverse of `split_even_odd`. Both must have the same length.

        Dispatches to the operands' own implementation, for the reason `concat`
        gives.
        """
        if not isinstance(even, FieldVector) or not isinstance(odd, FieldVector):
            raise TypeError("interleave takes two vectors")
        own = type(even).interleave
        if own is not FieldVector.interleave:
            return own(even, odd, out)
        if len(even) != len(odd):
            raise ValueError(f"length mismatch: {len(even)} and {len(odd)}")
        if even.field != odd.field:
            raise ValueError("cannot interleave vectors over different fields")
        merged: list[Any] = [None] * (2 * len(even))
        merged[0::2] = even.to_list()
        merged[1::2] = odd.to_list()
        if out is None:
            return type(even)(even.field, merged)
        for i, value in enumerate(merged):
            out[i] = value
        return out

    def query(self, indices) -> FieldVector:
        """The elements at `indices`, gathered into a new vector.

        `indices` is any sequence of ints, negative ones counting from the
        end.

        It may instead be a **buffer of unsigned 64-bit indices** -- an
        ``array("Q")``, a memoryview cast to one, anything with 8-byte
        unsigned items -- and then nothing is converted or checked per index:
        the buffer goes to the kernel as it stands and the bound is tested
        there. That matters once the gather is as long as the vector, where
        a Python call per index costs many times the gather itself; and a
        caller gathering the same positions more than once builds the buffer
        a single time and keeps it.

        Negative indices cannot be written in that form, so a buffer's
        indices must already be in range; one that is not raises `IndexError`
        as the sequence form does. A buffer of *signed* items is taken as a
        plain sequence rather than silently read as unsigned.
        """
        return type(self)(self.field, [self[i] for i in indices])

    def reindex(
        self, bits, offset: int = 0, out: FieldVector | None = None
    ) -> FieldVector:
        """Read this vector through a map of index bits.

        The result has ``2^len(bits)`` elements. Its element ``i`` is element
        ``offset + sum_j ((i >> j) & 1) * 2^bits[j]`` of this vector, where
        the sum skips the ``j`` with ``bits[j]`` None: bit ``j`` of ``i`` is
        then ignored. For example, with ``bits = [None, 0]`` and
        ``offset = 2``, the result is ``[v[2], v[2], v[3], v[3]]``.

        Read the vectors as multilinear tables, with bit ``j`` of an index as
        variable ``j``. Then variable ``j`` of the result is variable
        ``bits[j]`` of this table, or, where ``bits[j]`` is None, a variable
        the result does not depend on. The variables of this table that
        `bits` does not name are fixed to their bits in `offset`. One call
        thus restricts a table to 0/1 values of some variables, renames the
        others and adds new ones.

        Raises ValueError when `bits` has more than 63 entries or a negative
        one, when `offset` is negative, when a source bit (an entry of `bits`
        that is not None) appears twice or is set in `offset`, or when an
        index read is past the end. Also raises ValueError when `out` is this
        vector or does not hold ``2^len(bits)`` elements.

        :param bits: one entry per bit of the result's indices: its source
            bit, the bit of this vector's indices it supplies, or None.
        :param offset: the bits of this vector's indices that are the same
            for every element read.
        :param out: where to write: a vector of ``2^len(bits)`` elements,
            not this one. A new vector when omitted.
        :returns: `out`, or the vector allocated for the result.
        """
        checked = _check_reindex(bits, offset, len(self))
        if out is self:
            raise ValueError("reindex cannot write over the vector it reads")
        if out is not None and len(out) != 1 << len(checked):
            raise ValueError(f"out holds {len(out)} elements, not {1 << len(checked)}")
        sources = [offset]
        for b in checked:
            sources += sources if b < 0 else [s | 1 << b for s in sources]
        gathered = self.query(sources)
        if out is None:
            return gathered
        for i in range(len(gathered)):
            out[i] = gathered[i]
        return out

    def fold_twisted(
        self,
        untwist: FieldVector,
        r,
        out: FieldVector | None = None,
    ) -> FieldVector:
        """The fold that undoes `lift_twisted`, recombining the two halves
        with the element `r`.

        This vector is read as adjacent pairs ``(u_i, v_i) = (self[2i],
        self[2i + 1])``, and the result has one element per pair::

            out[i] = (u_i + v_i) / 2 + (u_i - v_i) * untwist[i] * r

        If the pairs were made by ``lift_twisted(a, b, t)``, then
        ``u_i + v_i = 2 a[i]`` and ``u_i - v_i = 2 b[i] t[i]``; so with
        ``untwist = 1 / (2 t)`` the result is ``a + r * b``. The result and
        the table are half this vector's length. The field's characteristic
        must be odd, so that 2 is invertible.

        Over an extension field the table may also be a vector over the
        **prime subfield** -- the degree-1 field with the same prime -- and
        its product with `r` is then one prime-field multiply per coefficient
        plane. `mul`, `fma` and `lift_twisted` take such a table the same way.

        :param untwist: the per-position table; ``1 / (2 t)`` undoes a lift
            with table `t`.
        :param r: the element the halves are recombined with.
        :param out: where to write, of half this length; a new vector when
            omitted.
        :returns: `out`, or the vector allocated for the result.
        """
        half = len(self) // 2
        if len(untwist) != half:
            raise ValueError(f"untwist holds {len(untwist)} elements, not {half}")
        result = self._destination(out, half)
        one = self.field.one
        c = untwist.scale(r)
        c.add((one + one).inverse(), out=c)
        lo, hi = self.split_even_odd()
        lo.sub(hi, out=lo)
        return hi.fma(lo, c, out=result)

    def fold_twisted_blocks(
        self,
        untwist: FieldVector,
        r: FieldVector,
        out: FieldVector | None = None,
    ) -> FieldVector:
        """`fold_twisted` applied to ``count = len(r)`` vectors at once, all
        with the same table and each with its own element.

        This vector holds the `count` vectors end to end, ``2m`` elements
        each, and the result holds their folds end to end, ``m`` elements
        each: block ``b`` of the result is
        ``self[2bm : 2(b + 1)m].fold_twisted(untwist, r[b])``. The table may
        be over the prime subfield, as for `fold_twisted`.

        :param untwist: the table every block is folded with, ``m`` long.
        :param r: the element each block is recombined with, one per block.
        :param out: where to write, of half this length; a new vector when
            omitted.
        :returns: `out`, or the vector allocated for the result.
        """
        m, count = len(untwist), len(r)
        if len(self) != 2 * m * count:
            raise ValueError(f"{len(self)} elements are not {count} blocks of 2 * {m}")
        result = self._destination(out, m * count)
        parts = [
            self.query(range(2 * m * b, 2 * m * (b + 1))).fold_twisted(untwist, rb)
            for b, rb in enumerate(r)
        ]
        return type(self).concat(parts, out=result)

    def fold(self, r, block: int = 1) -> FieldVector:
        """``even + r * (odd - even)`` over adjacent pairs, half the length.

        Position ``i`` of the result is ``self[2i] + r * (self[2i+1] -
        self[2i])``: the interpolation that binds the low variable of a
        multilinear table to ``r``. ``r`` is one element
        (or an int). Requires an even length.

        ``block`` moves the pair partner ``block`` positions away instead of
        one, pairing the runs `split_even_odd` splits on: ``block = 1`` binds
        the low variable of a table and ``block = len(self) // 2`` the high
        one, with the positions in between reached by the powers of two
        between. The result is in the same order either way -- the bound
        variable's index is the one that disappears.
        """
        even, odd = self.split_even_odd(block)
        return even + (odd - even).scale(r)

    def fold_inner_products(self, other: FieldVector) -> tuple:
        """The inner product of the two vectors folded at ``t``, for ``t`` =
        0, 1 and 2, as three elements.

        With ``(u_i, v_i)`` the adjacent pairs of this vector and ``(x_i,
        y_i)`` those of `other`, this is the quadratic::

            q(t) = sum_i (u_i + t (v_i - u_i)) (x_i + t (y_i - x_i))

        at those three points: ``q(t)`` is the inner product of
        ``self.fold(t)`` and ``other.fold(t)``. Both vectors have the same
        even length; they may be the same vector.

        An implementation with a kernel reads each vector once and allocates
        nothing; the body here splits both vectors and runs the products and
        sums as whole-vector operations.
        """
        if len(other) != len(self):
            raise ValueError(f"length mismatch: {len(self)} and {len(other)}")
        u, v = self.split_even_odd()
        x, y = other.split_even_odd()
        return (
            (u * x).sum(),
            (v * y).sum(),
            ((v * 2 - u) * (y * 2 - x)).sum(),
        )

    def fold_and_inner_products(
        self, other: FieldVector, r: FieldElement | int
    ) -> tuple:
        """``(a, b, sums)`` with ``a = self.fold(r)``, ``b = other.fold(r)``
        and ``sums = a.fold_inner_products(b)``.

        Both vectors have the same length, a multiple of 4, so that the
        folds have an even length. An implementation with a kernel reads
        each vector once, writing the folds and summing their pairs in the
        same pass; the body here makes the three calls.
        """
        if len(other) != len(self):
            raise ValueError(f"length mismatch: {len(self)} and {len(other)}")
        if len(self) % 4:
            raise ValueError(f"length {len(self)} is not a multiple of 4")
        a, b = self.fold(r), other.fold(r)
        return a, b, a.fold_inner_products(b)

    @staticmethod
    def fold_product_sums(
        tables: list, sums: list, nodes: int, weights: FieldVector | None = None
    ) -> list[tuple]:
        """Weighted sums of signed products of the tables folded at ``t`` =
        0 .. ``nodes - 1``.

        With ``(u_ji, v_ji)`` the adjacent pairs of ``tables[j]`` and
        ``f_ji(t) = u_ji + t (v_ji - u_ji)`` its fold at ``t``, each entry
        of `sums` is a list of signed products ``(sign, factors)``, ``sign``
        1 or -1 and ``factors`` a nonempty tuple of indices into `tables`,
        and stands for the polynomial::

            S(t) = sum_i w_i sum_(sign, factors) sign * prod_(j in factors) f_ji(t)

        with ``w_i = weights[i]``, or 1 without `weights`. Returns
        ``(S(0), ..., S(nodes - 1))`` for each entry. The tables have one
        even length ``2m`` and `weights` has ``m`` elements; an index may
        appear in several products, and more than once in one.

        Reached on the front, it dispatches to the tables' own
        implementation; the body here runs it as whole-vector operations, a
        fixed number of them per table, product and node.
        """
        tables = list(tables)
        if not tables:
            raise ValueError("fold_product_sums needs at least one table")
        own = type(tables[0]).fold_product_sums
        if own is not FieldVector.fold_product_sums:
            return own(tables, sums, nodes, weights)
        return FieldVector._fold_product_sums(tables, sums, nodes, weights)

    @staticmethod
    def _fold_product_sums(
        tables: list, sums: list, nodes: int, weights: FieldVector | None
    ) -> list[tuple]:
        """`fold_product_sums` as whole-vector operations: each table's
        pairs split once and its folds at the nodes formed as ``v + (t - 1)
        (v - u)``, then each product and sum over those."""
        _check_fold_product_sums(tables, sums, nodes, weights)
        folds: dict[int, list] = {}
        for j in sorted({j for products in sums for _, f in products for j in f}):
            u, v = tables[j].split_even_odd()
            values = [u, v][:nodes]
            if nodes > 2:
                d = v - u
                for _ in range(nodes - 2):
                    values.append(values[-1] + d)
            folds[j] = values
        result = []
        for products in sums:
            evals = []
            for t in range(nodes):
                total: Any = None
                for sign, factors in products:
                    term = folds[factors[0]][t]
                    for j in factors[1:]:
                        term = term * folds[j][t]
                    if total is None:
                        total = -term if sign < 0 else term
                    else:
                        total = total - term if sign < 0 else total + term
                if weights is not None:
                    total = total * weights
                evals.append(total.sum())
            result.append(tuple(evals))
        return result

    @staticmethod
    def fold_and_product_sums(
        tables: list,
        r: FieldElement | int,
        sums: list,
        nodes: int,
        weights: FieldVector | None = None,
    ) -> tuple:
        """``(folded, sums)`` with ``folded = [t.fold(r) for t in tables]``
        and ``sums = FieldVector.fold_product_sums(folded, sums, nodes,
        weights)``.

        The tables have one length, a multiple of 4, so that the folds have
        an even length ``2m``, and `weights` has ``m`` elements. An
        implementation with a kernel reads each table once, writing the
        folds and summing their pairs in the same pass; the body here makes
        the calls.
        """
        tables = list(tables)
        if not tables:
            raise ValueError("fold_and_product_sums needs at least one table")
        own = type(tables[0]).fold_and_product_sums
        if own is not FieldVector.fold_and_product_sums:
            return own(tables, r, sums, nodes, weights)
        if len(tables[0]) % 4:
            raise ValueError(f"length {len(tables[0])} is not a multiple of 4")
        folded = [t.fold(r) for t in tables]
        return folded, FieldVector._fold_product_sums(folded, sums, nodes, weights)

    # --- sampling and digests ---

    def sample_random(self, seed: bytes, start: int = 0) -> None:
        """Overwrite every element with a uniform one, in place.

        A pure function of ``seed``: the same seed fills the same vector on
        every engine.

        ``start`` fills from that position of the same sequence rather than
        from its beginning, so a window of a long vector can be built on its
        own -- position ``j`` here is position ``start + j`` of the sequence
        a vector filled from 0 would hold, and `Field.element_from_seed` is
        the single-position form of the same definition.
        """
        raise NotImplementedError

    def sample_random_at(self, seed: bytes, indices) -> None:
        """Overwrite every element with the seeded one at the matching entry
        of `indices`, in place.

        The **same sequence** `sample_random` fills from, read at scattered
        positions rather than a contiguous window: entry ``k`` becomes what
        position ``indices[k]`` of that sequence holds, which is what
        `Field.element_from_seed` returns for it. Positions may repeat and
        need not be sorted, and they are positions in the sequence, not in
        this vector -- there is no upper bound on them. `indices` must be as
        long as this vector.

        `indices` takes the forms `query` does, a buffer of unsigned 64-bit
        values included, and for the same reason: the point of this over a
        call per position is that nothing happens per position outside C.
        """
        positions = _sample_positions(indices, len(self))
        for k, index in enumerate(positions):
            window = type(self)(self.field, 1)
            window.sample_random(seed, index)
            self[k] = window[0]

    def _sample_random_replayed(self, seed: bytes, start: int) -> None:
        """`sample_random` from `start` for an implementation whose draw
        stream can only be walked from the beginning: the values before
        `start` are produced and dropped, so this costs O(start + len(self)).
        """
        full = type(self)(self.field, start + len(self))
        full.sample_random(seed)
        for i in range(len(self)):
            self[i] = full[start + i]

    def hash(self) -> bytes:
        """A 32-byte digest of the whole vector's contents."""
        raise NotImplementedError

    def digest(self) -> bytes:
        """A 32-byte digest of the vector: its `hash` under a tag of its own,
        so that a vector of one element does not digest like that element."""
        return hash_bytes(b"field-vector" + self.hash())

    def hash_elements(self, group: int = 1, stride: int = 1) -> memoryview:
        """One digest per window of elements, packed: the leaves a Merkle
        tree over this vector takes.

        A window is a **contiguous** run: window ``k`` covers elements
        ``k * stride`` through ``k * stride + group - 1``, in index order, and
        only whole windows count. So ``stride`` is the distance between one
        window's start and the next -- ``group == stride`` tiles the vector,
        a larger ``stride`` leaves gaps, a smaller one overlaps.

        The digests come back **packed**: 32 bytes per window in window order,
        empty when no whole window fits, so window ``k`` is
        ``digests[32 * k : 32 * (k + 1)]``. That is the layout the kernel
        writes and the layout a tree builder or a transcript reads, so neither
        end has to slice. A caller that wants an object per window can cut
        them out, but at a long vector's window count that is the expensive form
        and should be its own decision rather than the default.

        The return is a **read-only memoryview of the kernel's own buffer**,
        not a copy of it: it compares, slices, joins and converts like
        `bytes`, and `ffi.from_buffer` hands it back to C without copying, so
        a long vector's digests reach a Merkle tree without ever being
        duplicated. It keeps the C allocation alive for as long as it lives.
        `bytes(digests)` is the copy, when a caller wants one -- and it is
        what a caller needs to hash the digests or key a dict by them, which
        a view over mutable storage cannot do.

        Digests of elements a fixed distance apart, in place of consecutive
        ones, are `hash_columns`. Neither method is a special case of the
        other, which is why they are two names.

        :param group: How many consecutive elements go into each digest.
        :param stride: Distance between the starts of consecutive windows.
        """
        raise NotImplementedError

    def hash_columns(self, group: int = 1, stride: int = 1) -> memoryview:
        """Hash the columns of the vector read as a matrix, one digest per
        column.

        The first ``group * stride`` elements are read as a matrix of
        ``group`` rows of ``stride`` elements, stored row after row. Column
        ``k`` is the elements at ``k``, ``k + stride``, ``k + 2 * stride``,
        ..., one from every row, and its digest covers them in that order.

        Returns the ``stride`` digests packed, 32 bytes per column: column
        ``k`` is ``digests[32 * k : 32 * (k + 1)]``. The result is a
        read-only view, as `hash_elements` returns. It is empty when
        ``group * stride > len(self)``.

        For example, a vector of 6 elements with ``group = 2`` and
        ``stride = 3`` has three columns: elements ``(0, 3)``, ``(1, 4)``
        and ``(2, 5)``.

        `hash_elements` digests runs of consecutive elements, which are the
        rows of such a matrix; neither method is the other with different
        arguments.

        An implementation without a kernel gathers each column and hashes
        it, which gives the same digests one call at a time.

        :param group: How many elements a column has: the number of rows.
        :param stride: The distance between two elements of a column: the
            length of a row, and the number of columns.
        """
        if group < 1 or stride < 1:
            raise ValueError(
                f"group and stride must be positive, got {group}, {stride}"
            )
        if group * stride > len(self):
            return memoryview(b"")
        return memoryview(
            b"".join(
                self.query(range(k, k + group * stride, stride)).hash()
                for k in range(stride)
            )
        )

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)
