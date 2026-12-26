# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""A pad commitment by a Reed-Solomon encoding and a Merkle tree.

A zero-knowledge run of the piop module (`vfhe.piop.zero_knowledge`) commits
to a pad and to masks, and its verifier must test that each answer is the
combination `g + c h` of two committed vectors.
`InterleavedReedSolomonCommitment` is that commitment, as in Ligero
[AHIV17] and its uses for masked transcripts [FS24; DHRR26]:

- A vector is encoded domain by domain. Its entries over one field, with
  `encoding_randomness` uniform entries after them, are the coefficients of
  a polynomial, and the codeword is the polynomial's values at the points
  `1, ..., m`. The field's characteristic must exceed `m`, so that the
  points are distinct. With `encoding_randomness` at least the number of
  opened positions, the opened symbols are uniform whatever the other
  entries are: the code is zero-knowledge [ISVW13].
- The commitment is the root of one Merkle tree with salted leaves
  (`Merkle.salted`) over the `m` positions. The leaf of a position holds
  that position's symbol in each domain, so an unopened leaf shows nothing.
- After the answers, the verifier draws `queries` distinct positions. The
  prover opens every commitment there, and the verifier tests, at these
  positions, that the codeword of each answer is the combination of the
  opened symbols. The encoding is linear, so an honest answer passes.

Only fields are encoded: a run whose exposed entries are over a ring is
refused.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from vfhe.arith import Field, FieldVector
from vfhe.crypto import (
    DIGEST_LEN,
    Merkle,
    chain_digest,
    hash_bytes,
    int_digest,
    join_digests,
)
from vfhe.piop import MessageSpace, PadCommitment, Rejection

from .queries import query_positions

if TYPE_CHECKING:
    from vfhe.piop.zero_knowledge import ExposedMessageSpace

#: The label of the challenge the opened positions are derived from.
QUERIES = "zk/queries"


def _points(field: Field, positions: Any) -> FieldVector:
    """Return the evaluation points of `positions` as a vector over
    `field`: position `j` has the point `j + 1`."""
    return FieldVector(field, [field(j + 1) for j in positions])


def _require_distinct_points(field: Field, m: int) -> None:
    """Raise `ValueError` unless the evaluation points `1, ..., m` are
    distinct in `field`, which is when its characteristic exceeds `m`. A
    field of more than `m` elements is not enough: in an extension of
    `F_p` the points repeat with period `p`."""
    if field.prime <= m:
        raise ValueError(
            f"a codeword of {m} symbols needs a field of characteristic above {m}"
        )


def _evaluate(coefficients: FieldVector, points: FieldVector) -> FieldVector:
    """Return the values at `points` of the polynomial with
    `coefficients`, lowest degree first, by Horner's rule on the whole
    vector of points."""
    values = FieldVector(coefficients.field, len(points))
    for j in reversed(range(len(coefficients))):
        values.mul(points, out=values)
        values.add(coefficients[j], out=values)
    return values


class InterleavedReedSolomonCommitment(PadCommitment):
    """A pad commitment that encodes each vector with a zero-knowledge
    Reed-Solomon code and commits to the codeword with a Merkle tree
    (module docstring).

    :param queries: How many distinct positions the verifier opens; also
        `encoding_randomness`, the uniform entries the code adds per domain.
        The default is the fewest for which the query term of
        `soundness_error` is at most `2^-security_bits`.
    :param security_bits: The target the default `queries` is chosen for.
    :param inverse_rate: The codeword of a domain is at least this many
        times as long as its coefficients. At least 2.
    :param repetitions: How many times the argument on the pad runs. One is
        enough over a field of more than about `2^security_bits` elements.
    """

    def __init__(
        self,
        queries: int | None = None,
        security_bits: int = 128,
        inverse_rate: int = 4,
        repetitions: int = 1,
    ):
        if inverse_rate < 2:
            raise ValueError(f"inverse_rate must be at least 2, got {inverse_rate}")
        if repetitions < 1:
            raise ValueError("at least one repetition")
        if queries is None:
            # One query misses a word at relative distance (1 - rate) / 3
            # with probability (2 + rate) / 3.
            miss = (2 + 1 / inverse_rate) / 3
            queries = math.ceil(security_bits / -math.log2(miss))
        if queries < 1:
            raise ValueError(f"queries must be at least 1, got {queries}")
        self.queries = queries
        self.encoding_randomness = queries
        self.inverse_rate = inverse_rate
        self.repetitions = repetitions

    def digest(self) -> bytes:
        return chain_digest(
            [
                hash_bytes(b"interleaved-reed-solomon-commitment"),
                int_digest(self.queries),
                int_digest(self.inverse_rate),
                int_digest(self.repetitions),
            ]
        )

    def coefficients(
        self, exposed_space: ExposedMessageSpace, vector: tuple
    ) -> list[FieldVector]:
        """Return the entries of `vector`, a vector of `exposed_space`, as
        one vector of coefficients per domain, in the order of
        `exposed_space.domains()`. Raises `NotImplementedError` for a domain
        that is not a field."""
        found = []
        for domain, runs in exposed_space.entries(vector):
            if not isinstance(domain, Field):
                raise NotImplementedError(
                    f"entries over a {type(domain).__name__} are not encoded: "
                    "this pad commitment is for fields"
                )
            vectors = [
                run if isinstance(run, FieldVector) else FieldVector(domain, list(run))
                for run in runs
            ]
            found.append(
                vectors[0] if len(vectors) == 1 else FieldVector.concat(vectors)
            )
        return found

    def length(self, exposed_space: ExposedMessageSpace) -> int:
        """Return the length `m` of a codeword for `exposed_space`: the
        least power of two that is `inverse_rate` times the longest domain's
        number of coefficients, the encoding randomness included."""
        longest = max(
            len(c) for c in self.coefficients(exposed_space, exposed_space.zeros())
        )
        return 1 << (self.inverse_rate * longest - 1).bit_length()

    def soundness_error(self, exposed_space: ExposedMessageSpace) -> float:
        """Return the error this scheme's parameters are chosen by, for a
        run with `exposed_space`:

            ((D + 2) / |F|)^repetitions + (1 - (D + 1) / m)^queries

        where `m` is the codeword length, `F` the smallest domain, and `D`
        the largest integer with `3 D < d`, for `d = m - K + 1` the least
        minimum distance among the domains' codes (`K` coefficients). The
        first term bounds the chance that a combination hides a committed
        word `D`-far from the code, or a false check, from every
        repetition; the second, that the opened positions miss `D + 1`
        disagreements.
        """
        coefficients = self.coefficients(exposed_space, exposed_space.zeros())
        m = self.length(exposed_space)
        distance = m - max(len(c) for c in coefficients) + 1
        far = (distance - 1) // 3
        smallest = min(c.field.order for c in coefficients)
        return ((far + 2) / smallest) ** self.repetitions + (
            1 - (far + 1) / m
        ) ** self.queries

    def _leaf_digests(self, symbols: list[FieldVector]) -> Any:
        """Return the digests of the leaves that hold the symbols of each
        domain, before salting: the digest of the symbol for one domain,
        the digest of the symbols' digests for several."""
        digests = [s.hash_elements() for s in symbols]
        return digests[0] if len(digests) == 1 else join_digests(digests)

    def commit(
        self, iop: Any, label: str, exposed_space: ExposedMessageSpace, vector: tuple
    ) -> None:
        m = self.length(exposed_space)
        codewords = []
        for coefficients in self.coefficients(exposed_space, vector):
            _require_distinct_points(coefficients.field, m)
            codewords.append(
                _evaluate(coefficients, _points(coefficients.field, range(m)))
            )
        tree = Merkle.salted(self._leaf_digests(codewords))
        iop.prover.witnesses[self, label] = (codewords, tree)
        iop.transcript.write(label, tree.root)

    async def receive(self, iop: Any, label: str) -> tuple[str, bytes]:
        """Read the root written under `label` and return it with the
        label, which names the commitment's opening."""
        root = await iop.transcript.read(label, MessageSpace.byte_string(DIGEST_LEN))
        return label, root

    async def _positions(
        self, iop: Any, exposed_space: ExposedMessageSpace
    ) -> tuple[int, ...]:
        """Draw the opened positions of a run with `exposed_space`."""
        seed = await iop.verifier.challenge_bits(QUERIES)
        return query_positions(seed, self.length(exposed_space), 0, self.queries)

    def _opening_space(
        self,
        exposed_space: ExposedMessageSpace,
        positions: tuple[int, ...],
        depth: int,
    ) -> MessageSpace:
        """The message space of one commitment's opening at `positions` of
        a tree of depth `depth`: per domain the opened symbols, then the
        salts and the multiproof of the opened leaves, whose length the
        positions fix."""
        digests = Merkle.multiproof_length(depth, positions)
        return MessageSpace.product(
            [
                *(
                    MessageSpace.vector(d, self.queries)
                    for d in exposed_space.domains()
                ),
                MessageSpace.byte_string(DIGEST_LEN * self.queries),
                MessageSpace.byte_string(DIGEST_LEN * digests),
            ]
        )

    async def open(
        self, iop: Any, exposed_space: ExposedMessageSpace, labels: list[str]
    ) -> None:
        positions = await self._positions(iop, exposed_space)
        for label in labels:
            codewords, tree = iop.prover.witnesses.pop((self, label))
            iop.transcript.write(
                f"{label}/opening",
                (
                    *(codeword.query(positions) for codeword in codewords),
                    tree.salts_at(positions),
                    tree.open_multiproof(positions),
                ),
            )

    async def check_combinations(
        self,
        iop: Any,
        exposed_space: ExposedMessageSpace,
        answers: list[tuple],
        masks: list,
        pad: Any,
        challenges: list,
    ) -> bool:
        domains = exposed_space.domains()
        if not all(isinstance(d, Field) for d in domains):
            raise NotImplementedError("this pad commitment is for fields")
        for domain in domains:
            _require_distinct_points(domain, self.length(exposed_space))
        positions = await self._positions(iop, exposed_space)
        # The tree has one leaf per position of a codeword.
        depth = (self.length(exposed_space) - 1).bit_length()
        space = self._opening_space(exposed_space, positions, depth)
        opened = []
        for label, root in [pad, *masks]:
            *symbols, salts, multiproof = await iop.transcript.read(
                f"{label}/opening", space
            )
            leaves = self._leaf_digests(symbols)
            if not Merkle.verify_multiproof(
                root, depth, positions, multiproof, leaves, salts
            ):
                raise Rejection(f"{label}/opening: not the committed leaves")
            opened.append(symbols)
        points = [_points(d, positions) for d in domains]
        for answer, mask, c in zip(answers, opened[1:], challenges, strict=True):
            coefficients = self.coefficients(exposed_space, answer)
            for d, domain in enumerate(domains):
                expected = mask[d] + c(domain) * opened[0][d]
                if _evaluate(coefficients[d], points[d]) != expected:
                    return False
        return True
