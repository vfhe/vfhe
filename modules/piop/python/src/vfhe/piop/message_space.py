# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Message spaces: the set each prover message is taken from.

In an interactive proof, the prover's message of a round is an element of
that round's message space, a set fixed by the protocol and the instance
[CO25, §3.5]: three elements of a field for a round polynomial of degree
two, 32 bytes for a Merkle root. What the prover actually wrote under a
label can be anything. A verifier therefore names the message space when it
reads, `Transcript.read(label, space)`, and the transcript rejects a message
outside it before the protocol computes with it. A message space is a
function of the public statement only, never of an earlier message.

A message space names the domain of its elements as a protocol names the
domain of a challenge: the oracle's (`Oracle.domain`), which is None when
the oracle does not know it, and the domain is then the IOP's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.arith import Field, FieldElement, FieldVector, Polynomial, Ring
from vfhe.crypto import entropy

from .masked_value import MaskedValue, MaskedVector, VerificationCircuit

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence


def is_element(domain: Any, value: Any) -> bool:
    """Say whether `value` is one element of `domain`.

    For a `Field`, an element is a `FieldElement` whose field equals
    `domain`. For a `Ring`, it is a `Polynomial` whose ring equals `domain`.
    Any other `domain` stands for the integers, and an element is an `int`.
    """
    return _all_elements(domain, (value,))


def _all_elements(domain: Any, values: Iterable) -> bool:
    """Say whether every one of `values` is an element of `domain`
    (`is_element` of each)."""
    if isinstance(domain, Field):
        return all(
            isinstance(x, FieldElement) and (x.field is domain or x.field == domain)
            for x in values
        )
    if isinstance(domain, Ring):
        return all(
            isinstance(x, Polynomial) and (x.ring is domain or x.ring == domain)
            for x in values
        )
    return all(isinstance(x, int) for x in values)


def _describe(domain: Any) -> str:
    """A short name of `domain` for a rejection message."""
    if domain is None:
        return "the IOP's domain"
    if isinstance(domain, Field | Ring):
        return f"a {type(domain).__name__}"
    return "the integers"


#: The length in bytes of the seed a uniform vector is expanded from.
_SEED_BYTES = 32


def _uniform_element(domain: Any) -> Any:
    """Return a uniform element of the ring or field `domain`."""
    if isinstance(domain, Field | Ring):
        return domain.random_element()
    raise TypeError(
        f"no uniform element of {type(domain).__name__}: not a ring or field"
    )


def _zero_element(domain: Any) -> Any:
    """Return the zero of the ring or field `domain`."""
    if isinstance(domain, Field):
        return domain.zero
    return Polynomial(domain).from_array([0])


def _as_vector(field: Field, message: Any) -> FieldVector:
    """Return `message`, a vector over `field` or a tuple of its elements,
    as a `FieldVector`."""
    if isinstance(message, FieldVector):
        return message
    return FieldVector(field, list(message))


class MessageSpace:
    """The message space of one prover message: the set the message must
    belong to.

    `contains(message, default_domain)` is whether the message is in the
    set. The static methods build the message spaces of the library's
    protocols. A protocol with a message of another kind subclasses this and
    gives `contains` and `__str__`, which completes the sentence
    "expected ..." of a rejection.

    A message space whose messages are made of elements of a ring or field
    is a module over it: `domains` names the domain of each element, and
    `uniform`, `zero`, `add`, `scale` and `equal` are the module's
    operations on messages. A zero-knowledge run masks the messages of such
    a space with them, and its verifier reads `masked` in place of the
    message; `entries` lists a message's elements domain by domain. A
    space that is not a module (byte strings) has `domains` None and none
    of these.
    """

    __slots__ = ()

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        """Say whether `message` is in this message space.

        `default_domain` is the domain of the elements of a message space
        built with the domain None: `Transcript.read` passes the IOP's.
        """
        raise NotImplementedError

    def domains(self, default_domain: Any = None) -> tuple | None:
        """Return the domains of the elements this space's messages are
        made of, with None read as `default_domain`: one per element of a
        tuple, the field alone for a vector. Returns None for a space that
        is not a module, whose messages are not made of elements."""
        return None

    def uniform(self, default_domain: Any = None) -> Any:
        """Return a uniform message of this space."""
        raise NotImplementedError

    def zero(self, default_domain: Any = None) -> Any:
        """Return the zero message of this space."""
        raise NotImplementedError

    def add(self, a: Any, b: Any) -> Any:
        """Return the sum of the messages `a` and `b`."""
        raise NotImplementedError

    def scale(self, scalar: Any, a: Any) -> Any:
        """Return the message `a` multiplied by `scalar`, an element of the
        space's domain."""
        raise NotImplementedError

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        """Return the message `a` with each of its elements multiplied by
        the scalar of its own domain, `scalar_of(domain)`. For a space over
        one domain it is `scale(scalar_of(domain), a)`."""
        raise NotImplementedError

    def equal(self, a: Any, b: Any) -> bool:
        """Say whether the messages `a` and `b` are equal."""
        raise NotImplementedError

    def masked(
        self,
        messages: Sequence,
        circuit: VerificationCircuit,
        default_domain: Any = None,
    ) -> Any:
        """Return what a verifier reads in place of a masked message: the
        message with a masked value for each element, or a `MaskedVector`
        for a vector, whose values are those of `messages`, one message per
        assignment of the run that records in `circuit`."""
        raise NotImplementedError

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        """Return the elements the message `a` is made of, in order, as
        runs over one domain: a list of `(domain, elements)`, where
        `elements` is a `FieldVector` over `domain` or a tuple of elements
        of `domain`."""
        raise NotImplementedError

    @staticmethod
    def element(domain: Any) -> MessageSpace:
        """Return `domain` itself as a message space: one element of
        `domain` (`is_element`)."""
        return _Element(domain)

    @staticmethod
    def elements(domain: Any, count: int) -> MessageSpace:
        """Return the message space of the tuples of `count` elements of
        `domain`."""
        return _Elements(domain, count)

    @staticmethod
    def element_per_domain(domains: Sequence) -> MessageSpace:
        """Return the message space of the tuples with one element of each
        of `domains`, in order: entry `i` is an element of `domains[i]`."""
        return _ElementPerDomain(tuple(domains))

    @staticmethod
    def vector(field: Field | None, count: int) -> MessageSpace:
        """Return the message space of the `FieldVector`s of `count` entries
        over `field`."""
        return _Vector(field, count)

    @staticmethod
    def table_entries(domain: Any, count: int) -> MessageSpace:
        """Return the message space of the tables of `count` entries over
        `domain`, as `table_message` writes a table: a `FieldVector` over
        `domain`, or a tuple of `count` elements of `domain`."""
        return _TableEntries(domain, count)

    @staticmethod
    def byte_string(length: int) -> MessageSpace:
        """Return the message space of the byte strings of `length` bytes."""
        return _ByteString(length)

    @staticmethod
    def product(spaces: Sequence[MessageSpace]) -> MessageSpace:
        """Return the product of `spaces`: the message space of the tuples
        with one message of each of `spaces`, in order."""
        return _Product(tuple(spaces))


class _ElementPerDomain(MessageSpace):
    """Tuples with one element per domain; the other spaces of tuples of
    elements are this one with their own list of domains."""

    __slots__ = ("_domains",)

    def __init__(self, domains: tuple):
        self._domains = domains

    def domains(self, default_domain: Any = None) -> tuple:
        return tuple(default_domain if d is None else d for d in self._domains)

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        domains = self._domains
        return (
            isinstance(message, tuple)
            and len(message) == len(domains)
            and all(
                is_element(default_domain if d is None else d, x)
                for d, x in zip(domains, message, strict=True)
            )
        )

    def uniform(self, default_domain: Any = None) -> Any:
        return tuple(_uniform_element(d) for d in self.domains(default_domain))

    def zero(self, default_domain: Any = None) -> Any:
        return tuple(_zero_element(d) for d in self.domains(default_domain))

    def add(self, a: Any, b: Any) -> Any:
        return tuple(x + y for x, y in zip(a, b, strict=True))

    def scale(self, scalar: Any, a: Any) -> Any:
        return tuple(scalar * x for x in a)

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        domains = self.domains(default_domain)
        return tuple(scalar_of(d) * x for d, x in zip(domains, a, strict=True))

    def equal(self, a: Any, b: Any) -> bool:
        return len(a) == len(b) and all(x == y for x, y in zip(a, b, strict=True))

    def masked(
        self,
        messages: Sequence,
        circuit: VerificationCircuit,
        default_domain: Any = None,
    ) -> Any:
        return tuple(
            MaskedValue(tuple(message[j] for message in messages), domain, circuit)
            for j, domain in enumerate(self.domains(default_domain))
        )

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        return [(d, (x,)) for d, x in zip(self.domains(default_domain), a, strict=True)]

    def __str__(self) -> str:
        return f"a tuple of {len(self._domains)} elements, one per domain"


class _Elements(_ElementPerDomain):
    __slots__ = ("count", "domain")

    def __init__(self, domain: Any, count: int):
        super().__init__((domain,) * count)
        self.domain = domain
        self.count = count

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        domain = default_domain if self.domain is None else self.domain
        return (
            isinstance(message, tuple)
            and len(message) == self.count
            and _all_elements(domain, message)
        )

    def __str__(self) -> str:
        return f"a tuple of {self.count} elements of {_describe(self.domain)}"


class _Element(MessageSpace):
    __slots__ = ("domain",)

    def __init__(self, domain: Any):
        self.domain = domain

    def _domain(self, default_domain: Any) -> Any:
        return default_domain if self.domain is None else self.domain

    def domains(self, default_domain: Any = None) -> tuple:
        return (self._domain(default_domain),)

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        return is_element(self._domain(default_domain), message)

    def uniform(self, default_domain: Any = None) -> Any:
        return _uniform_element(self._domain(default_domain))

    def zero(self, default_domain: Any = None) -> Any:
        return _zero_element(self._domain(default_domain))

    def add(self, a: Any, b: Any) -> Any:
        return a + b

    def scale(self, scalar: Any, a: Any) -> Any:
        return scalar * a

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        return scalar_of(self._domain(default_domain)) * a

    def equal(self, a: Any, b: Any) -> bool:
        return bool(a == b)

    def masked(
        self,
        messages: Sequence,
        circuit: VerificationCircuit,
        default_domain: Any = None,
    ) -> Any:
        return MaskedValue(tuple(messages), self._domain(default_domain), circuit)

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        return [(self._domain(default_domain), (a,))]

    def __str__(self) -> str:
        return f"one element of {_describe(self.domain)}"


class _Vector(MessageSpace):
    __slots__ = ("count", "field")

    def __init__(self, field: Field | None, count: int):
        self.field = field
        self.count = count

    def _field(self, default_domain: Any) -> Any:
        return default_domain if self.field is None else self.field

    def domains(self, default_domain: Any = None) -> tuple:
        return (self._field(default_domain),)

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        field = self._field(default_domain)
        return (
            isinstance(message, FieldVector)
            and (message.field is field or message.field == field)
            and len(message) == self.count
        )

    def uniform(self, default_domain: Any = None) -> Any:
        vector = FieldVector(self._field(default_domain), self.count)
        vector.sample_random(entropy.bytes(_SEED_BYTES))
        return vector

    def zero(self, default_domain: Any = None) -> Any:
        return FieldVector(self._field(default_domain), self.count)

    def add(self, a: Any, b: Any) -> Any:
        return _as_vector(b.field, a) + b

    def scale(self, scalar: Any, a: Any) -> Any:
        return scalar * a

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        return scalar_of(self._field(default_domain)) * a

    def equal(self, a: Any, b: Any) -> bool:
        return bool(a == b)

    def masked(
        self,
        messages: Sequence,
        circuit: VerificationCircuit,
        default_domain: Any = None,
    ) -> Any:
        field = self._field(default_domain)
        vectors = tuple(_as_vector(field, message) for message in messages)
        return MaskedVector(vectors, field, self.count, circuit)

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        field = self._field(default_domain)
        return [(field, _as_vector(field, a))]

    def __str__(self) -> str:
        return f"a vector of {self.count} entries over {_describe(self.field)}"


class _TableEntries(MessageSpace):
    """The entries of a table: a vector's module over a field, where a
    message may also be the tuple of the entries, and a tuple's over a
    ring."""

    __slots__ = ("count", "domain")

    def __init__(self, domain: Any, count: int):
        self.domain = domain
        self.count = count

    def _module(self, default_domain: Any = None) -> MessageSpace:
        domain = default_domain if self.domain is None else self.domain
        if isinstance(domain, Field):
            return _Vector(domain, self.count)
        return _Elements(domain, self.count)

    def domains(self, default_domain: Any = None) -> tuple | None:
        return self._module(default_domain).domains()

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        domain = default_domain if self.domain is None else self.domain
        if isinstance(message, FieldVector):
            field = message.field
            return (field is domain or field == domain) and len(message) == self.count
        return (
            isinstance(message, tuple)
            and len(message) == self.count
            and _all_elements(domain, message)
        )

    def uniform(self, default_domain: Any = None) -> Any:
        return self._module(default_domain).uniform()

    def zero(self, default_domain: Any = None) -> Any:
        return self._module(default_domain).zero()

    def add(self, a: Any, b: Any) -> Any:
        if isinstance(a, FieldVector) or isinstance(b, FieldVector):
            field = a.field if isinstance(a, FieldVector) else b.field
            return _as_vector(field, a) + _as_vector(field, b)
        return tuple(x + y for x, y in zip(a, b, strict=True))

    def scale(self, scalar: Any, a: Any) -> Any:
        if isinstance(a, FieldVector):
            return scalar * a
        return tuple(scalar * x for x in a)

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        domain = default_domain if self.domain is None else self.domain
        return self.scale(scalar_of(domain), a)

    def equal(self, a: Any, b: Any) -> bool:
        if isinstance(a, FieldVector) and isinstance(b, FieldVector):
            return bool(a == b)
        return len(a) == len(b) and all(x == y for x, y in zip(a, b, strict=True))

    def masked(
        self,
        messages: Sequence,
        circuit: VerificationCircuit,
        default_domain: Any = None,
    ) -> Any:
        return self._module(default_domain).masked(messages, circuit)

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        return [(default_domain if self.domain is None else self.domain, a)]

    def __str__(self) -> str:
        return f"{self.count} table entries over {_describe(self.domain)}"


class _ByteString(MessageSpace):
    __slots__ = ("length",)

    def __init__(self, length: int):
        self.length = length

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        return isinstance(message, bytes) and len(message) == self.length

    def __str__(self) -> str:
        return f"{self.length} bytes"


class _Product(MessageSpace):
    __slots__ = ("spaces",)

    def __init__(self, spaces: tuple):
        self.spaces = spaces

    def domains(self, default_domain: Any = None) -> tuple | None:
        domains: list = []
        for space in self.spaces:
            own = space.domains(default_domain)
            if own is None:
                return None
            domains += own
        return tuple(domains)

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        return (
            isinstance(message, tuple)
            and len(message) == len(self.spaces)
            and all(
                space.contains(part, default_domain)
                for space, part in zip(self.spaces, message, strict=True)
            )
        )

    def uniform(self, default_domain: Any = None) -> Any:
        return tuple(space.uniform(default_domain) for space in self.spaces)

    def zero(self, default_domain: Any = None) -> Any:
        return tuple(space.zero(default_domain) for space in self.spaces)

    def add(self, a: Any, b: Any) -> Any:
        return tuple(
            space.add(x, y) for space, x, y in zip(self.spaces, a, b, strict=True)
        )

    def scale(self, scalar: Any, a: Any) -> Any:
        return tuple(
            space.scale(scalar, x) for space, x in zip(self.spaces, a, strict=True)
        )

    def scale_per_domain(
        self, scalar_of: Callable[[Any], Any], a: Any, default_domain: Any = None
    ) -> Any:
        return tuple(
            space.scale_per_domain(scalar_of, x, default_domain)
            for space, x in zip(self.spaces, a, strict=True)
        )

    def equal(self, a: Any, b: Any) -> bool:
        return len(a) == len(b) == len(self.spaces) and all(
            space.equal(x, y) for space, x, y in zip(self.spaces, a, b, strict=True)
        )

    def entries(self, a: Any, default_domain: Any = None) -> list[tuple]:
        runs: list[tuple] = []
        for space, x in zip(self.spaces, a, strict=True):
            runs += space.entries(x, default_domain)
        return runs

    def __str__(self) -> str:
        return f"a tuple of {len(self.spaces)} messages, one per space"
