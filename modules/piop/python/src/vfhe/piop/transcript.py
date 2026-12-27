# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""The transcript of one run and the proof it leaves (piop.md section 5):
the labeled record of exchanged messages, its Fiat-Shamir chain, the
argument string of a non-interactive run, and the futures protocol values
are exchanged through."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from vfhe.crypto import chain_digest, hash_bytes

from .digest import element_digest
from .protocol import Rejection

if TYPE_CHECKING:
    from .iop import IOP
    from .message_space import MessageSpace


def _loop_of(iop: IOP | None):
    """The event loop an IOP future attaches to: the IOP's, else the current one."""
    if iop is not None:
        return iop.loop
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop


class Transcript:
    """The ordered, labeled record of the messages exchanged in one run.

    `write` appends an entry and fixes its position in the canonical order;
    `read` awaits the entry with that label, so a receiver can be scheduled
    before its sender — underneath, entries are futures. Labels follow
    Merlin-style transcripts: they are part of the record (domain
    separation), not debug metadata, and a label can be written only once.
    The write order is the canonical order a Fiat-Shamir transformation
    hashes (piop.md §5); FS never touches this interface — a derandomized
    verifier subtype interacts with the same transcript.
    """

    def __init__(self, iop: IOP | None = None):
        self.iop = iop
        self.entries = {}  # label -> Variable
        self.order = []  # labels in write order — the canonical order
        self.derived = set()  # labels the verifier derived, not prover messages
        self.seed = b""  # sigma_0 pre-image: the root statement digest
        self.digests = []  # per-entry digests, extended lazily by state()
        self._states = []  # chain values: _states[i] hashes entries[: i+1]
        self._proof = None  # replay source: the prover messages being read back
        self._read = 0  # how many of them the verifier has consumed

    def _entry(self, label: str) -> Variable:
        var = self.entries.get(label)
        if var is None:
            var = self.entries[label] = Variable(label, self.iop)
        return var

    def write(self, label: str, value, derived: bool = False, shielded: bool = False):
        """Append `value` under `label`; rewriting a label is an error.

        `derived=True` marks a verifier-computed entry (a challenge): part
        of the chain like any other, but not a prover message, so it is
        recomputed rather than stored in the proof.

        `shielded=True` marks a *shielded* message [DHRR26, Def. 4.1]: one
        that a zero-knowledge run sends as it is, because the protocol that
        writes it argues itself that it shows nothing (the root of a hiding
        commitment, the opening of a uniform polynomial). The verifier
        reads it with the same flag. Other runs ignore the flag.
        """
        self._entry(label).set_result(value)
        self.order.append(label)
        if derived:
            self.derived.add(label)
        return value

    async def read(
        self, label: str, space: MessageSpace | None = None, shielded: bool = False
    ):
        """Return the value written under `label`, awaiting it if it is not
        written yet.

        `shielded=True` reads a message that was written shielded (`write`).

        Reading is the verifier's side of the wire. Against a live prover
        the await blocks until the message is written; against a stored
        proof (`replay`) it consumes that proof's next message, which must
        be the one expected — a single forward pass, no random access.

        `space` is the message space of this message (`MessageSpace`), the
        set the protocol takes it from: a message outside it raises
        `Rejection`, so the caller computes only with a message of the type,
        the length and the domain it named; a message space that names no
        domain means the IOP's. A protocol gives the message space of every
        message it reads. Without one the message is returned as it was
        written, and checking it is the caller's job.
        """
        entry = self._entry(label)
        if self._proof is not None and not entry.done():
            self._consume(label)
        elif self._proof is None and self.iop is not None and self.iop.solo:
            raise RuntimeError(
                f"read of {label!r} with no counterparty: a prover-only run "
                "cannot receive messages (only verify halves read)"
            )
        # Shielded: a reader cancelled while waiting (a sub-protocol of an
        # AND-composition that another one's failure stops) must not cancel
        # the entry itself, which the writer still has to set.
        value = await asyncio.shield(entry)
        if space is not None and not space.contains(
            value, None if self.iop is None else self.iop.domain
        ):
            raise Rejection(f"{label}: expected {space}")
        return value

    def _consume(self, label: str) -> None:
        """Take the next message of the replayed proof, which must be the
        one the verifier is asking for."""
        assert self._proof is not None
        if self._read >= len(self._proof):
            raise Rejection(f"proof exhausted; verifier expected {label!r}")
        expected, value = self._proof.messages[self._read]
        # A proof read from bytes has no labels: its order alone says which
        # message this is, and the reader's message space what it must be.
        if self._proof.has_labels and expected != label:
            raise Rejection(
                f"proof out of order: verifier expected {label!r}, "
                f"proof continues with {expected!r}"
            )
        self._read += 1
        self.write(label, value)

    def replay(self, proof: Proof) -> None:
        """Feed `proof`'s messages to this transcript as the verifier reads
        them, in place of a live prover."""
        if self.order:
            raise RuntimeError("transcript already used; replay into a fresh IOP")
        self._proof = proof

    @property
    def fully_read(self) -> bool:
        """Whether a replayed proof was consumed to its end.

        The end-of-input check, and not a tidiness one: bytes a verifier
        never reads make the proof **malleable** — an adversary appends or
        alters them to obtain a second, distinct accepting proof of the same
        statement, costing strong simulation-extractability [CFRG-FS, §6.2;
        spongefish's `check_eof`]. Unread messages must reject.
        """
        return self._proof is None or self._read == len(self._proof)

    def messages(self) -> tuple:
        """The prover messages, in write order — everything the verifier
        cannot recompute for itself. This is the proof (`Proof.of`)."""
        return tuple(
            (label, self.entries[label].result())
            for label in self.order
            if label not in self.derived
        )

    def bind(self, seed: bytes) -> None:
        """Set the seed of the Fiat-Shamir chain, which every derived
        challenge depends on.

        You normally do not call this. When a Fiat-Shamir run starts, the
        `IOP` sets the seed from the statement and from its registered
        protocols, so that every challenge depends on the claim being
        proven. Leaving the statement out is the "weak Fiat-Shamir" bug
        [DMWG23].

        Call it yourself only to tie proofs to a context of your own, such
        as an application or a session. The seed you set replaces the
        `IOP`'s, so it must cover the statement and the protocols too, and
        the prover and the verifier must set the same one before
        `IOP.prove` and `IOP.verify`. ``docs/HASHING.md``, "Adding a context
        of your own", has the recipe.

        Raises ``RuntimeError`` once the chain has hashed an entry.
        """
        if self._states:
            raise RuntimeError("transcript chain already started; bind earlier")
        self.seed = seed

    def state(self, upto: int | None = None) -> bytes:
        """Return the state of the Fiat-Shamir chain after the first `upto`
        entries, or after all the entries written so far.

        The state is a 32-byte hash that depends on the seed and on the
        label and the value of every entry up to there, in order. The
        prover's messages and the verifier's challenges are both entries.
        ``docs/HASHING.md``, "The entries", gives the formula.

        Do not change a value after writing it: an entry is hashed the
        first time a state that covers it is asked for, not when it is
        written.

        Raises ``IndexError`` when fewer than `upto` entries are written.
        """
        # The chain is the BCS one, sigma_i = H(rt_i | sigma_{i-1}) [BCS16],
        # one link per entry: entry digests and states are cached, so a new
        # entry costs one link and an earlier prefix is a lookup.
        if upto is None:
            upto = len(self.order)
        if upto > len(self.order):
            raise IndexError(f"only {len(self.order)} entries written")
        while len(self._states) < upto:
            i = len(self._states)
            label = self.order[i]
            self.digests.append(element_digest(self.entries[label].result()))
            previous = self._states[i - 1] if i else hash_bytes(b"seed" + self.seed)
            self._states.append(
                hash_bytes(previous + hash_bytes(label.encode()) + self.digests[i])
            )
        return self._states[upto - 1] if upto else hash_bytes(b"seed" + self.seed)


class Proof:
    """The *argument string* of one Fiat-Shamir run: its prover messages,
    in the order they were written.

    "Argument string" is the term of art [CY24, §4.1; CO25, §2.1] and "NARG
    string" its implementation spelling [CFRG-FS, §2]; this class keeps the
    readable name. Deliberately not called a transcript — that word is the
    interactive record, prover *and* verifier messages both [CFRG-FS, §2].

    Only the prover's messages: the challenges are a deterministic function
    of what precedes them, so carrying them would store what the verifier
    recomputes anyway — and invite a verifier to trust them. ("The argument
    string pi contains a salt tau and all IP prover messages (and none of
    the IP verifier messages)" [CO25, §4.3].) The statement is not part of
    it either; public input travels separately and is bound into the chain
    seed.

    Labels ride along so a replay can detect a message arriving out of turn.
    They are redundant in principle (the verifier knows what it expects
    next), and the byte encoding drops them: a proof read from bytes
    (`vfhe.piop.codec.ProofCodec`) has `has_labels` False and the empty string for every
    label, and a replay takes its messages by their order alone.
    """

    __slots__ = ("has_labels", "messages")

    def __init__(self, messages):
        self.messages = tuple((str(label), value) for label, value in messages)
        #: Whether the messages carry the labels they were written under.
        self.has_labels = True

    @classmethod
    def from_values(cls, values) -> Proof:
        """Return the proof whose messages are `values`, in order, with no
        labels, which is what a byte encoding holds. Its `digest()` is not
        that of the proof with labels."""
        proof = cls(("", value) for value in values)
        proof.has_labels = False
        return proof

    @classmethod
    def of(cls, transcript: Transcript) -> Proof:
        """The proof recorded by a completed prover run."""
        return cls(transcript.messages())

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.messages)

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)

    def digest(self) -> bytes:
        """A digest of the whole proof (`element_digest` hook)."""
        return chain_digest([b"proof"] + [element_digest(m) for m in self.messages])

    def __repr__(self) -> str:
        if not self.has_labels:
            return f"Proof({len(self)} messages, without labels)"
        return f"Proof({len(self)} messages: {', '.join(self.labels)})"


class Value(asyncio.Future):
    """An anonymous protocol value that may not be computed yet (e.g. the
    evaluation of an MLE at a point containing unresolved challenges)."""

    def __init__(self, iop: IOP | None = None, value=None):
        self.iop = iop
        super().__init__(loop=_loop_of(iop))
        if value is not None:
            self.set_result(value)


class Variable(asyncio.Future):
    """A named protocol variable, typically a verifier challenge r_i."""

    def __init__(self, name: str, iop: IOP | None = None, value=None):
        self.name = name
        self.iop = iop
        super().__init__(loop=_loop_of(iop))
        if value is not None:
            self.set_result(value)
