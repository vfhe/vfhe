# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The Fiat-Shamir hash chain as an object of its own, for a non-interactive
protocol written without an `IOP`."""

from __future__ import annotations

from typing import Any

from vfhe.crypto import hash_bytes

from .digest import element_digest
from .fs import expand_bytes


class FiatShamirChain:
    """Derive the challenges of a non-interactive protocol from the messages
    sent before them.

    Use it when you write a protocol by hand, outside an `IOP`. The prover
    and the verifier each build a chain from the same seed and make the same
    calls in the same order:

    - `absorb(label, message)` for each message the prover sends;
    - `challenge`, `challenges` or `challenge_bits` for each reply of the
      verifier.

    Every challenge then depends on the seed and on everything absorbed or
    drawn before it, labels included. For example, one round of a protocol
    over a field::

        chain = FiatShamirChain(element_digest([parameters, statement]))
        chain.absorb("commitment", root)
        r = chain.challenge("r", field)
        chain.absorb("answer", value)
        positions_seed = chain.challenge_bits("queries")

    The verifier runs the same five lines on the messages it received, and
    gets the same ``r`` and the same bytes.

    The chain follows the rule of an `IOP` with ``fiat_shamir=True``, which
    ``docs/HASHING.md`` gives under "The Fiat-Shamir chain". Other
    implementations call this object a transcript [CO25]; here a
    `Transcript` is the record of the messages, and the chain keeps only the
    hash state.

    :param seed: What the proof is about, as bytes. It must cover the
        statement and every public parameter of the protocol, for instance
        ``element_digest([parameters, statement])``: a challenge that does
        not depend on the statement can be chosen before the statement is,
        which breaks soundness [DMWG23]. A seed that is not bytes raises
        ``TypeError``.

    [CO25] Chiesa, Orrù. A Fiat-Shamir Transformation From Duplex Sponges.
    TCC 2025.
    [DMWG23] Dao, Miller, Wright, Grubbs. Weak Fiat-Shamir Attacks on
    Modern Proof Systems. IEEE S&P 2023.
    """

    __slots__ = ("_state",)

    def __init__(self, seed: bytes | bytearray | memoryview):
        if not isinstance(seed, bytes | bytearray | memoryview):
            raise TypeError(f"the seed must be bytes, got {type(seed).__name__}")
        self._state = hash_bytes(b"seed" + bytes(seed))

    @property
    def state(self) -> bytes:
        """The 32-byte state after the calls made so far."""
        return self._state

    def absorb(self, label: str, message: Any) -> None:
        """Extend the chain with `message`, a message of the prover.

        :param label: The name of the message in the protocol.
        :param message: Any value `element_digest` takes, for instance
            bytes, an integer, a field or ring element, a field vector, or
            a list of those. A value of another type raises ``TypeError``.
        """
        self._state = hash_bytes(
            self._state + hash_bytes(label.encode()) + element_digest(message)
        )

    def challenge(self, label: str, domain: Any) -> Any:
        """Draw the challenge `label` in `domain`, and extend the chain with
        it.

        Returns a uniform element of `domain` when it is a field. When it
        is a ring, returns a uniform element of the ring's exceptional set,
        the set a ring's challenges are drawn from.

        :param label: The name of the challenge in the protocol.
        :param domain: A `vfhe.arith` field or ring.
        """
        seed = hash_bytes(self._state + b"challenge" + label.encode())
        value = domain.random_exceptional(seed=seed)
        self.absorb(label, value)
        return value

    def challenges(self, label: str, domain: Any, count: int) -> list:
        """Draw `count` challenges in `domain`, one after the other.

        Returns the list whose entry ``i`` is
        ``challenge(f"{label}/{i}", domain)``.
        """
        return [self.challenge(f"{label}/{i}", domain) for i in range(count)]

    def challenge_bits(self, label: str, bits: int = 256) -> bytes:
        """Draw the bit-string challenge `label`, and extend the chain with
        it.

        Returns ``ceil(bits / 8)`` bytes. The bytes have no structure: the
        protocol turns them into what it needs by a rule both parties
        apply. For the positions at which to query a committed vector, that
        rule is `vfhe.polycom.query_positions`.

        :param label: The name of the challenge in the protocol.
        :param bits: How many bits to draw, at least 1.
        """
        if bits < 1:
            raise ValueError(f"bits must be at least 1, got {bits}")
        seed = hash_bytes(self._state + b"bits" + label.encode())
        value = expand_bytes(seed, (bits + 7) // 8)
        self.absorb(label, value)
        return value
