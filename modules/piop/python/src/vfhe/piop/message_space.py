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

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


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


class MessageSpace:
    """The message space of one prover message: the set the message must
    belong to.

    `contains(message, default_domain)` is whether the message is in the
    set. The static methods build the message spaces of the library's
    protocols. A protocol with a message of another kind subclasses this and
    gives `contains` and `__str__`, which completes the sentence
    "expected ..." of a rejection.
    """

    __slots__ = ()

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        """Say whether `message` is in this message space.

        `default_domain` is the domain of the elements of a message space
        built with the domain None: `Transcript.read` passes the IOP's.
        """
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


class _Element(MessageSpace):
    __slots__ = ("domain",)

    def __init__(self, domain: Any):
        self.domain = domain

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        domain = default_domain if self.domain is None else self.domain
        return is_element(domain, message)

    def __str__(self) -> str:
        return f"one element of {_describe(self.domain)}"


class _Elements(MessageSpace):
    __slots__ = ("count", "domain")

    def __init__(self, domain: Any, count: int):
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


class _ElementPerDomain(MessageSpace):
    __slots__ = ("domains",)

    def __init__(self, domains: tuple):
        self.domains = domains

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        domains = self.domains
        return (
            isinstance(message, tuple)
            and len(message) == len(domains)
            and all(
                is_element(default_domain if d is None else d, x)
                for d, x in zip(domains, message, strict=True)
            )
        )

    def __str__(self) -> str:
        return f"a tuple of {len(self.domains)} elements, one per domain"


class _Vector(MessageSpace):
    __slots__ = ("count", "field")

    def __init__(self, field: Field | None, count: int):
        self.field = field
        self.count = count

    def contains(self, message: Any, default_domain: Any = None) -> bool:
        field = default_domain if self.field is None else self.field
        return (
            isinstance(message, FieldVector)
            and (message.field is field or message.field == field)
            and len(message) == self.count
        )

    def __str__(self) -> str:
        return f"a vector of {self.count} entries over {_describe(self.field)}"


class _TableEntries(MessageSpace):
    __slots__ = ("count", "domain")

    def __init__(self, domain: Any, count: int):
        self.domain = domain
        self.count = count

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
