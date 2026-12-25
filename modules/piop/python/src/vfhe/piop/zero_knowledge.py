# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Zero-knowledge by masking the transcript.

The construction is the one of Longfellow [FS24] and VEIL [DHRR26, §4],
after [CD98]. Before the first message the prover commits to a uniform
vector, the *pad* `h`, with one entry per element of the *exposed* messages:
the algebraic messages the verifier computes with. It then runs the protocol
unchanged, except that each exposed message `v` is sent as the masked
message `v' = v + h`. The masked messages are uniform, so they show nothing.
The verifier cannot decide its checks on them; instead the prover shows, by
an argument on the committed pad, that the checks hold on `v' - h`.

The verifier's equality tests are an affine map of the exposed messages,
`res(v) = A v - b`, one coordinate per test, and the verifier accepts when
`res(v) = 0`. That is the claim `A h = res(v')` on the pad, and it is
proven as follows [CFW26, Construction 7.2], once per repetition:

1. the prover commits to a second uniform vector, the mask `g`, and sends
   the target `A g`;
2. the verifier sends a challenge `c`;
3. the prover sends the answer `z = g + c h`, which is uniform;
4. the verifier tests `A z = A g + c res(v')`, and that `z` is that
   combination of the two committed vectors.

Neither party ever needs `A` as a matrix. The map `res` is the verifier's
own code: run on masked values (`masked_value.py`), it evaluates `res`
under any assignment of the exposed messages that both parties know, and
`A x = res(x) - res(0)`. So the protocols are not rewritten, and their
verifiers do not know they are compiled.

The product of two masked values is not affine in the exposed messages.
Its result is therefore one more exposed entry `w`, which the prover sends
masked after the protocols' last message, and `a b = w` joins the claim,
with `a`, `b`, `w` affine. A value required not to be zero is treated the
same way: its inverse is one more entry, and their product must be one.
All the products of a run are proven together, as in QuickSilver [YSWW21]
and by the same answers `z`. For an affine `a`
and `Q_a = c a(v') - (a(z) - a(0))`, the combination
`sum_k chi_k (Q_(a_k) Q_(b_k) - c Q_(w_k))` over random weights `chi_k` is
a polynomial of degree two in `c`, whose leading coefficient vanishes when
every product holds. The prover sends the two other coefficients before it
sees `c`, hidden by one more entry of the pad and of the mask, and the
verifier tests the identity at `c`.

A `PadCommitment` is the commitment to the pad and the masks with the test
of step 4. `IdealPadCommitment` is the ideal one, and polycom has one
that commits by a Reed-Solomon encoding and a Merkle tree. The message
spaces the verifier names when it reads (`message_space.py`) say which
messages are exposed and make up the exposed message space, the space the
pad is a vector of.

The exposed messages of a run may be over several domains, a ring and a
field say. Each equality test and each product must then be over one
domain, and the argument runs over all of them at once: one pad, one mask
and one answer, with one challenge `c`, one set of weights and one hidden
pair of coefficients per domain.

Not compiled yet: messages that are not made of elements of a ring or
field, a check that mixes two domains (a lift from one to another), and
the commitments of oracles, whose evaluations a verifier still learns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vfhe.crypto import chain_digest, entropy, hash_bytes, int_digest

from .fs import FS_Verifier
from .masked_value import MaskedValue, VerificationCircuit
from .message_space import MessageSpace
from .party import Prover
from .protocol import Rejection
from .transcript import Transcript

if TYPE_CHECKING:
    from collections.abc import Callable

    from .relation import Statement

#: The length in bytes of an ideal commitment's handle.
_HANDLE_BYTES = 32


#: The label under which the prover sends the supplied entries, masked: the
#: results of the products and the inverses, which no protocol sends.
SUPPLIED = "zk/supplied"


def _same(a: Any, b: Any) -> bool:
    """Say whether `a` and `b` are one domain."""
    return a is b or a == b


class ExposedMessageSpace:
    """The message space of the exposed messages of a run and of the
    entries the compiler adds, with the checks on them.

    `spaces[label]` is the message space of the exposed message read under
    `label`, in the order the verifier reads the messages. `supplied[n]` is
    the domain of the `n`-th supplied entry (`VerificationCircuit`),
    `equalities[j]` that of the verifier's `j`-th equality test on masked
    values, and `products[k]` that of its `k`-th product. All are functions
    of the public statement, so the prover knows them before it sends
    anything and the verifier derives the same ones.

    The entries may be over several domains, as long as each check is over
    one: `domains()` lists them, and the argument on the pad draws one
    challenge per domain and repetition.

    A vector of this space is a tuple of parts, a message of `space()`:

    - one part per exposed message, in the order of `spaces`;
    - the supplied entries, at index `supplied_position`;
    - the entries that hide the product tests, at index `hiding_position`:
      one per repetition of the argument and per domain that has products
      (`hiding` gives an entry's index in this part);
    - the encoding randomness: `encoding_randomness` entries per domain,
      which no check reads and a pad commitment asks for
      (`PadCommitment.encoding_randomness`).

    The pad, a mask and an answer are such vectors.
    """

    def __init__(
        self,
        default_domain: Any = None,
        repetitions: int = 1,
        encoding_randomness: int = 0,
    ):
        self.spaces: dict[str, MessageSpace] = {}
        self.supplied: list = []
        self.equalities: list = []
        self.products: list = []
        self.default_domain = default_domain
        self.repetitions = repetitions
        self.encoding_randomness = encoding_randomness

    @property
    def supplied_position(self) -> int:
        """The index, in a vector, of the part of the supplied entries."""
        return len(self.spaces)

    @property
    def hiding_position(self) -> int:
        """The index, in a vector, of the part of the hiding entries."""
        return len(self.spaces) + 1

    def domains(self) -> list:
        """Return the domains of the exposed entries and of the checks,
        each once, in the order they are met."""
        found: list = []
        entries: list = []
        for space in self.spaces.values():
            entries += space.domains(self.default_domain) or ()
        for domain in [*entries, *self.supplied, *self.equalities, *self.products]:
            if not any(_same(domain, d) for d in found):
                found.append(domain)
        return found

    def product_domains(self) -> list:
        """Return the domains that have products, each once, in order."""
        found: list = []
        for domain in self.products:
            if not any(_same(domain, d) for d in found):
                found.append(domain)
        return found

    def position(self, label: str) -> int:
        """Return the index, in a vector, of the part for the message read
        under `label`."""
        return list(self.spaces).index(label)

    def hiding(self, repetition: int, domain: Any) -> int:
        """Return the index, in the part of the hiding entries, of the one
        that hides the product test of `domain` in `repetition`."""
        domains = self.product_domains()
        for position, known in enumerate(domains):
            if _same(domain, known):
                return repetition * len(domains) + position
        raise ValueError("the domain has no product, so no hiding entry")

    def supplied_space(self) -> MessageSpace:
        """Return the message space of the supplied entries."""
        return MessageSpace.element_per_domain(self.supplied)

    def coefficients_space(self) -> MessageSpace:
        """Return the message space of the coefficients of one repetition's
        product tests: two elements per domain that has products."""
        return MessageSpace.element_per_domain(
            [d for domain in self.product_domains() for d in (domain, domain)]
        )

    def encoding_randomness_space(self) -> MessageSpace:
        """Return the message space of the encoding randomness:
        `encoding_randomness` entries of each of `domains()`, in order."""
        if not self.encoding_randomness:
            return MessageSpace.product([])
        return MessageSpace.product(
            [
                MessageSpace.table_entries(d, self.encoding_randomness)
                for d in self.domains()
            ]
        )

    def space(self) -> MessageSpace:
        """Return the message space of a vector."""
        return MessageSpace.product(
            [
                *self.spaces.values(),
                self.supplied_space(),
                MessageSpace.element_per_domain(
                    self.product_domains() * self.repetitions
                ),
                self.encoding_randomness_space(),
            ]
        )

    def entries(self, vector: tuple) -> list[tuple]:
        """Return the entries of `vector` domain by domain: `(domain, runs)`
        for each of `domains()`, in order, where `runs` lists the vector's
        entries over that domain in the vector's order, each run a
        `FieldVector` or a tuple of elements."""
        runs = self.space().entries(vector, self.default_domain)
        return [
            (domain, [run for d, run in runs if _same(d, domain)])
            for domain in self.domains()
        ]

    def sample(self) -> tuple:
        """Return a uniform vector."""
        return self.space().uniform(self.default_domain)

    def zeros(self) -> tuple:
        """Return the zero vector."""
        return self.space().zero(self.default_domain)

    def combination(
        self, g: tuple, challenge_of: Callable[[Any], Any], h: tuple
    ) -> tuple:
        """Return the vector `g + c h`, where each entry of `h` is
        multiplied by the challenge of its own domain,
        `challenge_of(domain)`."""
        space = self.space()
        return space.add(
            g, space.scale_per_domain(challenge_of, h, self.default_domain)
        )

    def equal(self, a: tuple, b: tuple) -> bool:
        """Say whether the vectors `a` and `b` are equal."""
        return self.space().equal(a, b)

    def target_space(self) -> MessageSpace:
        """Return the message space of a target: one element per equality
        test."""
        return MessageSpace.element_per_domain(self.equalities)


class PadCommitment:
    """A commitment to the pad and to the masks of a zero-knowledge run,
    with a test that each answer is the combination of two committed
    vectors.

    A vector is one of an `ExposedMessageSpace`. `repetitions` is how many
    times the argument on the pad runs, each with its own mask and
    challenges. `encoding_randomness` is how many uniform entries per domain
    the scheme needs at the end of every vector, the randomness of its
    encoding; an answer holds the same combination of them as of the other
    entries.

    The methods take the IOP of the run: they write to and read from its
    transcript, and draw their challenges from its verifier.
    """

    repetitions: int = 1
    encoding_randomness: int = 0

    def digest(self) -> bytes:
        """Return a 32-byte digest of the scheme and its parameters, which a
        Fiat-Shamir chain is seeded with."""
        raise NotImplementedError

    def commit(
        self, iop: Any, label: str, exposed_space: ExposedMessageSpace, vector: tuple
    ) -> None:
        """Commit to `vector`, a vector of `exposed_space`, and write the
        commitment under `label`. The prover's side."""
        raise NotImplementedError

    async def receive(self, iop: Any, label: str) -> Any:
        """Read the commitment written under `label` and return it. The
        verifier's side."""
        raise NotImplementedError

    async def open(
        self, iop: Any, exposed_space: ExposedMessageSpace, labels: list[str]
    ) -> None:
        """Write what `check_combinations` reads about the vectors committed
        under `labels`, the pad's label first and then one per mask. The
        prover's side, after its last answer."""
        raise NotImplementedError

    async def check_combinations(
        self,
        iop: Any,
        exposed_space: ExposedMessageSpace,
        answers: list[tuple],
        masks: list,
        pad: Any,
        challenges: list,
    ) -> bool:
        """Say whether every `answers[i]`, a vector of `exposed_space`, is
        `g + c h` for the vectors `g` and `h` committed as `masks[i]` and
        `pad`, each entry of `h` multiplied by the challenge of its domain,
        `challenges[i](domain)` (`ExposedMessageSpace.combination`). The
        verifier's side, after it has read the answers."""
        raise NotImplementedError


class IdealPadCommitment(PadCommitment):
    """The ideal pad commitment: this object keeps the committed vectors
    and answers the combination test from them.

    A commitment is a random handle, so it binds perfectly and shows
    nothing. It is a model for tests, as `OracleMessages` is for oracles:
    the prover's IOP and the verifier's must be given the same object, and
    nothing is proven to a verifier that does not trust it.
    """

    def __init__(self, repetitions: int = 1):
        if repetitions < 1:
            raise ValueError("at least one repetition")
        self.repetitions = repetitions
        self._vectors: dict[bytes, Any] = {}

    def digest(self) -> bytes:
        return chain_digest(
            [hash_bytes(b"ideal-pad-commitment"), int_digest(self.repetitions)]
        )

    def commit(
        self, iop: Any, label: str, exposed_space: ExposedMessageSpace, vector: tuple
    ) -> None:
        handle = entropy.bytes(_HANDLE_BYTES)
        self._vectors[handle] = vector
        iop.transcript.write(label, handle)

    async def receive(self, iop: Any, label: str) -> bytes:
        handle = await iop.transcript.read(
            label, MessageSpace.byte_string(_HANDLE_BYTES)
        )
        if handle not in self._vectors:
            raise Rejection(f"{label}: not a commitment of this ideal pad commitment")
        return handle

    async def open(
        self, iop: Any, exposed_space: ExposedMessageSpace, labels: list[str]
    ) -> None:
        pass

    async def check_combinations(
        self,
        iop: Any,
        exposed_space: ExposedMessageSpace,
        answers: list[tuple],
        masks: list,
        pad: Any,
        challenges: list,
    ) -> bool:
        h = self._vectors[pad]
        return all(
            exposed_space.equal(
                answer, exposed_space.combination(self._vectors[mask], c, h)
            )
            for answer, mask, c in zip(answers, masks, challenges, strict=True)
        )


def _mark_shielded(message: Any) -> Any:
    """Set `is_shielded` on `message`, a masked value or a tuple of them,
    and return it."""
    for value in message if isinstance(message, tuple) else (message,):
        if type(value) is MaskedValue:
            value.is_shielded = True
    return message


class _Challenges:
    """One repetition's challenges, one per domain: called with a domain, it
    returns that domain's."""

    __slots__ = ("challenges", "domains")

    def __init__(self, domains: list, challenges: list):
        self.domains = domains
        self.challenges = challenges

    def __call__(self, domain: Any) -> Any:
        for known, challenge in zip(self.domains, self.challenges, strict=True):
            if _same(domain, known):
                return challenge
        raise KeyError("no challenge was drawn for this domain")


class _Evaluation:
    """One run of the verifier's code on masked values. There are three
    kinds of run:

    - *Layout* (`assignments` None, `consume` False): the prover's run
      before it has sent anything. The masked values have no values, and
      `exposed_space` collects the exposed messages the code reads.
    - *Reading* (`assignments` None, `consume` True): the verifier's run
      that takes the messages from the proof. It collects the same.
    - *Assignment* (`assignments` given): a run on a transcript that holds
      every message. The exposed entries take their values from each of
      `assignments`, vectors of `exposed_space`. In the prover's own
      assignment, the exposed messages themselves, the part of the
      supplied entries is None: they are computed there.

    `circuit` receives the equality tests, the products and the supplied
    entries of the run.
    """

    __slots__ = ("assignments", "circuit", "consume", "exposed_space")

    def __init__(
        self,
        exposed_space: ExposedMessageSpace,
        assignments: list[tuple] | None = None,
        consume: bool = False,
    ):
        self.exposed_space = exposed_space
        self.assignments = assignments
        self.consume = consume
        supplied = exposed_space.supplied_position
        self.circuit = VerificationCircuit([a[supplied] for a in assignments or []])


class MaskedTranscript(Transcript):
    """The transcript of a zero-knowledge run.

    While the prover runs the protocols (`pad` is set), `write` masks each
    exposed message with its part of the pad and keeps the message itself
    in `clear`. While the verifier's code is evaluated (`evaluation` is
    set), `read` returns masked values for the exposed messages. Otherwise
    it is a `Transcript`.
    """

    def __init__(self, iop: Any = None):
        super().__init__(iop)
        self.exposed_space: ExposedMessageSpace | None = None
        self.pad: tuple | None = None
        self.clear: dict[str, Any] = {}
        self.evaluation: _Evaluation | None = None

    def write(
        self, label: str, value: Any, derived: bool = False, shielded: bool = False
    ) -> Any:
        if self.pad is not None and not derived and not shielded:
            assert self.exposed_space is not None
            space = self.exposed_space.spaces.get(label)
            if space is None:
                raise NotImplementedError(
                    f"{label}: the verifier reads this message with no message "
                    "space of ring or field elements, and messages sent as "
                    "they are are not compiled yet"
                )
            self.clear[label] = value
            value = space.add(value, self.pad[self.exposed_space.position(label)])
        return super().write(label, value, derived)

    async def read(
        self, label: str, space: MessageSpace | None = None, shielded: bool = False
    ) -> Any:
        """Return the message under `label` as the current run of the
        verifier's code sees it (`_Evaluation`): a masked value for each
        element of an exposed message, and the message itself for a
        shielded message or one that is not made of ring or field elements.
        In a layout run no message exists: a shielded message is read as a
        placeholder, and an exposed message that is not made of elements is
        refused."""
        run = self.evaluation
        if run is None:
            return await super().read(label, space)
        default = run.exposed_space.default_domain
        if shielded:
            if run.assignments is not None:
                return self.entries[label].result()
            if run.consume:
                return await super().read(label, space)
            # A layout run: no message exists yet. A message that is not
            # made of ring or field elements (a Merkle root) is read as
            # None. Any other is read as one placeholder per element,
            # marked shielded.
            if space is None or space.domains(default) is None:
                return None
            return _mark_shielded(space.masked((), run.circuit, default))
        if space is None or space.domains(default) is None:
            if run.assignments is None and not run.consume:
                raise NotImplementedError(
                    f"{label}: messages with no message space of ring or field "
                    "elements are not compiled yet"
                )
            if run.assignments is None:
                return await super().read(label, space)
            return self.entries[label].result()
        if run.assignments is None:
            if run.consume:
                await super().read(label, space)
            run.exposed_space.spaces[label] = space
            return space.masked((), run.circuit, default)
        position = run.exposed_space.position(label)
        messages = [assignment[position] for assignment in run.assignments]
        return space.masked(messages, run.circuit, default)


class ZK_Verifier(FS_Verifier):
    """The verifier of a zero-knowledge run: it evaluates the protocols'
    verifiers on masked values and decides by the argument on the pad
    (module docstring). Challenges are derived as by `FS_Verifier`."""

    def _new_exposed_space(self) -> ExposedMessageSpace:
        scheme = cast("PadCommitment", self.iop.zero_knowledge)
        return ExposedMessageSpace(
            self.iop.domain, scheme.repetitions, scheme.encoding_randomness
        )

    def refuse_commitment_schemes(self) -> None:
        """Raise `NotImplementedError` when the registry holds the
        evaluation protocol of a commitment scheme that is not written for
        zero-knowledge runs (`Protocol.has_shielded_messages`): its messages would show
        the committed polynomial."""
        for protocol in self.iop.protocols.values():
            if protocol.scheme is not None and not protocol.has_shielded_messages:
                raise NotImplementedError(
                    f"{type(protocol).__name__}: this evaluation protocol of "
                    "a commitment scheme is not written for zero-knowledge "
                    "runs"
                )

    async def check_shielded_messages(self, check, *args, **kwargs) -> None:
        """Make the checks in the run that reads the proof, and in no other
        run of the `verify` code (`Verifier.check_shielded_messages`)."""
        run = cast("MaskedTranscript", self.iop.transcript).evaluation
        if run is None or (run.assignments is None and run.consume):
            await check(*args, **kwargs)

    async def _evaluate(self, statement: Statement, run: _Evaluation) -> _Evaluation:
        """Run the verify halves from `statement` and the deciders of the
        terminal statements, with `run` giving the masked values."""
        transcript = cast("MaskedTranscript", self.iop.transcript)
        transcript.evaluation = run
        try:
            terminal = await self._drive("verify", statement._fork())
            for stmt in terminal:
                if not (await stmt.resolved()).check():
                    raise Rejection("a terminal statement does not hold")
        finally:
            transcript.evaluation = None
        if run.assignments is None:
            exposed_space, circuit = run.exposed_space, run.circuit
            exposed_space.supplied = [domain for domain, _ in circuit.supplied]
            exposed_space.equalities = [domain for domain, _ in circuit.equalities]
            exposed_space.products = [domain for domain, *_ in circuit.products]
        return run

    async def exposed_message_space(self, statement: Statement) -> ExposedMessageSpace:
        """Return the exposed message space of a run on `statement`,
        without reading or writing the run's transcript: the verify halves
        run against an empty transcript of their own, with challenges that
        are not the run's."""
        iop = self.iop
        kept, iop.transcript = iop.transcript, MaskedTranscript(iop)
        try:
            run = await self._evaluate(
                statement, _Evaluation(self._new_exposed_space())
            )
        finally:
            iop.transcript = kept
        return run.exposed_space

    async def evaluate(
        self,
        statement: Statement,
        exposed_space: ExposedMessageSpace,
        assignments: list[tuple],
    ) -> VerificationCircuit:
        """Return the verifier's equality tests, products and supplied
        entries under each of `assignments`, vectors of `exposed_space`, on a
        transcript that holds every message and challenge of the run."""
        run = await self._evaluate(statement, _Evaluation(exposed_space, assignments))
        return run.circuit

    async def verify(self, statement: Statement) -> bool:
        """Read the proof, evaluate the verify halves under the masked
        messages, the answers and the zero vector, and decide by the
        argument on the pad."""
        iop = self.iop
        scheme = cast("PadCommitment", iop.zero_knowledge)
        transcript = iop.transcript
        rounds = range(scheme.repetitions)
        self.refuse_commitment_schemes()
        try:
            pad = await scheme.receive(iop, "zk/pad")
            reading = _Evaluation(self._new_exposed_space(), consume=True)
            exposed_space = (await self._evaluate(statement, reading)).exposed_space
            domains = exposed_space.domains()
            supplied: tuple = ()
            if exposed_space.supplied:
                supplied = await transcript.read(
                    SUPPLIED, exposed_space.supplied_space()
                )
            weights = [
                [
                    await self.challenge(f"zk/weight{i}_{k}", domain)
                    for k, domain in enumerate(exposed_space.products)
                ]
                for i in rounds
            ]
            masks = [await scheme.receive(iop, f"zk/mask{i}") for i in rounds]
            targets = [
                await transcript.read(f"zk/target{i}", exposed_space.target_space())
                for i in rounds
            ]
            coefficients = [
                await transcript.read(
                    f"zk/product{i}", exposed_space.coefficients_space()
                )
                for i in rounds
                if exposed_space.products
            ]
            challenges = [
                _Challenges(
                    domains,
                    [
                        await self.challenge(f"zk/c{i}_{d}", domain)
                        for d, domain in enumerate(domains)
                    ],
                )
                for i in rounds
            ]
            space = exposed_space.space()
            answers = [await transcript.read(f"zk/answer{i}", space) for i in rounds]
            masked = (
                *(transcript.entries[label].result() for label in exposed_space.spaces),
                supplied,
                (),
                (),
            )
            circuit = await self.evaluate(
                statement, exposed_space, [masked, *answers, exposed_space.zeros()]
            )

            for j, (domain, values) in enumerate(circuit.equalities):
                at_masked, at_zero = values[0], values[-1]
                for i in rounds:
                    c = challenges[i](domain)
                    if not (values[1 + i] - at_zero == targets[i][j] + c * at_masked):
                        raise Rejection(f"zk: equality test {j} fails on the pad")
            for i in rounds:
                for p, domain in enumerate(exposed_space.product_domains()):
                    c = challenges[i](domain)
                    hidden = exposed_space.hiding(i, domain)
                    total = answers[i][exposed_space.hiding_position][hidden]
                    for weight, (d, a, b, w) in zip(
                        weights[i], circuit.products, strict=True
                    ):
                        if not _same(d, domain):
                            continue
                        qa, qb, qw = (c * x[0] - (x[1 + i] - x[-1]) for x in (a, b, w))
                        total = total + weight * (qa * qb - c * qw)
                    constant, linear = coefficients[i][2 * p : 2 * p + 2]
                    if not (total == constant + c * linear):
                        raise Rejection("zk: the products fail on the pad")
            if not await scheme.check_combinations(
                iop, exposed_space, answers, masks, pad, challenges
            ):
                raise Rejection("zk: an answer is not the committed combination")
        except Rejection:
            return False
        return True


class ZK_Prover(Prover):
    """The prover of a zero-knowledge run: it commits to a pad, runs the
    protocols with its exposed messages masked, and proves on the pad that
    the verifier's tests and products hold (module docstring)."""

    async def prove(self, statement: Statement) -> list[Statement]:
        """Prove `statement` with masked messages.

        The prover runs the verifier's code to lay out the pad. A statement
        that this code rejects whatever the prover sends, on public data
        alone, has no proof: `Rejection` is raised.
        """
        iop = self.iop
        scheme = cast("PadCommitment", iop.zero_knowledge)
        verifier = cast("ZK_Verifier", iop.verifier)
        transcript = cast("MaskedTranscript", iop.transcript)
        rounds = range(scheme.repetitions)
        verifier.refuse_commitment_schemes()

        exposed_space = await verifier.exposed_message_space(statement)
        domains = exposed_space.domains()
        pad = exposed_space.sample()
        scheme.commit(iop, "zk/pad", exposed_space, pad)

        transcript.exposed_space, transcript.pad = exposed_space, pad
        try:
            terminal = await self._drive("prove", statement)
        finally:
            transcript.pad = None

        # Under the exposed messages themselves, where the supplied entries
        # are computed, then under the masks and the zero vector.
        clear = (
            *(transcript.clear[label] for label in exposed_space.spaces),
            None,
            (),
            (),
        )
        masks = [exposed_space.sample() for _ in rounds]
        circuit = await verifier.evaluate(
            statement, exposed_space, [clear, *masks, exposed_space.zeros()]
        )
        if exposed_space.supplied:
            computed = tuple(values[0] for _, values in circuit.supplied)
            masking = pad[exposed_space.supplied_position]
            transcript.write(
                SUPPLIED, exposed_space.supplied_space().add(computed, masking)
            )
        weights = [
            [
                await verifier.challenge(f"zk/weight{i}_{k}", domain)
                for k, domain in enumerate(exposed_space.products)
            ]
            for i in rounds
        ]
        for i, mask in enumerate(masks):
            scheme.commit(iop, f"zk/mask{i}", exposed_space, mask)
        for i in rounds:
            transcript.write(
                f"zk/target{i}",
                tuple(values[1 + i] - values[-1] for _, values in circuit.equalities),
            )
        for i in rounds if exposed_space.products else ():
            # The product test of a domain is a polynomial in the challenge
            # c, of degree one when the products hold. Its two coefficients,
            # for the mask g of this repetition and with a_l the linear
            # part of a, are
            #   constant: sum_k chi_k a_l(g) b_l(g)
            #   linear:   sum_k chi_k (w_l(g) - a(v) b_l(g) - b(v) a_l(g))
            # each plus a hiding entry: the mask's for the first, the pad's
            # for the second.
            coefficients: list = []
            for domain in exposed_space.product_domains():
                hidden = exposed_space.hiding(i, domain)
                part = exposed_space.hiding_position
                constant, linear = masks[i][part][hidden], pad[part][hidden]
                for weight, (d, a, b, w) in zip(
                    weights[i], circuit.products, strict=True
                ):
                    if not _same(d, domain):
                        continue
                    ga, gb, gw = (x[-1] - x[1 + i] for x in (a, b, w))
                    constant = constant + weight * (ga * gb)
                    linear = linear + weight * (a[0] * gb + b[0] * ga - gw)
                coefficients += [constant, linear]
            transcript.write(f"zk/product{i}", tuple(coefficients))
        # Every challenge is drawn before the first answer is sent.
        challenges = [
            _Challenges(
                domains,
                [
                    await verifier.challenge(f"zk/c{i}_{d}", domain)
                    for d, domain in enumerate(domains)
                ],
            )
            for i in rounds
        ]
        for i, mask in enumerate(masks):
            answer = exposed_space.combination(mask, challenges[i], pad)
            transcript.write(f"zk/answer{i}", answer)
        await scheme.open(
            iop, exposed_space, ["zk/pad", *(f"zk/mask{i}" for i in rounds)]
        )
        return terminal
