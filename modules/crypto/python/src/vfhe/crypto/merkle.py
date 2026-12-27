# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Binary Merkle trees over BLAKE3.

A vector commitment: `Merkle(leaves)` commits to a list of arbitrary Python
objects, `open(index)` produces the sibling path of one leaf, and the static
`verify` replays that path against the root. The tree lives in C
(`c/src/merkle.c`) - this layer only turns leaves into digests and moves
32-byte buffers across the cffi boundary, so the per-leaf Python cost is one
`.hash()` call.

Leaf hashing is the one thing a leaf type must provide: a `.hash()` method
returning the leaf's digest (`vfhe.arith.FieldElement` has one), or a
`hash=` callable passed to `Merkle` / `Merkle.verify` for types that do not
(e.g. `hash=lambda p: p.get_hash()`). Nothing else about a leaf is assumed -
in particular the tree never keeps a copy of one, only a reference.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence

from vfhe.util.bindings import ffi, lib

from .prng import entropy

# Node size, in bytes: BLAKE3's default output length.
DIGEST_LEN = 32


def hash_bytes(data: bytes) -> bytes:
    """The BLAKE3 digest of `data`, the hash function the tree is built from.

    Useful as the `hash=` argument for leaves that are already byte strings,
    and as the reference hash when checking a root by hand.

    Do not use it to hash data of your own application when the result must
    not be confused with a hash the library computes: the library hashes its
    leaves and elements this same way. ``docs/HASHING.md``, "Hashing in
    your own application", says what to use instead.
    """
    out = ffi.new("uint8_t[]", DIGEST_LEN)
    lib.merkle_hash(out, data, len(data))
    return bytes(out)


def join_digests(parts: Sequence[bytes | bytearray | memoryview]) -> bytes:
    """Leaf digests that join several packed digest arrays index by index:
    digest i is the BLAKE3 digest of digest i of every array in `parts`,
    concatenated in order.

    The arrays hold the same number of `DIGEST_LEN`-byte digests. A tree
    over the result (`Merkle.from_digests`) has one leaf per index, and that
    leaf commits to the leaf at that index of every array: several codewords
    of one length committed by one tree. Computed natively in one call.
    """
    if not parts:
        raise ValueError("join_digests needs at least one array")
    length = len(parts[0])
    if length % DIGEST_LEN or any(len(part) != length for part in parts):
        raise ValueError(
            f"the arrays must hold the same number of {DIGEST_LEN}-byte digests"
        )
    count = length // DIGEST_LEN
    buffers = [ffi.from_buffer(part) for part in parts]
    pointers = ffi.new("const uint8_t *[]", buffers)
    out = ffi.new("uint8_t[]", length)
    lib.merkle_join_digests(out, pointers, len(parts), count)
    return bytes(ffi.buffer(out))


def _as_digest(value) -> bytes:
    """Normalize a hash value to `DIGEST_LEN` raw bytes.

    Bytes-like values pass through (what `FieldElement.hash()` returns); a
    sequence of four ints is packed little-endian, so the library's other
    hash producer, an element's `get_hash()` (a `uint64_t[4]` read back as
    ints), also works as a `hash=` callable.
    """
    if isinstance(value, bytes | bytearray | memoryview):
        digest = bytes(value)
    elif isinstance(value, Sequence) and len(value) == DIGEST_LEN // 8:
        digest = b"".join(int(word).to_bytes(8, "little") for word in value)
    else:
        raise TypeError(
            f"a hash must be {DIGEST_LEN} bytes or {DIGEST_LEN // 8} 64-bit "
            f"words, got {type(value).__name__}"
        )
    if len(digest) != DIGEST_LEN:
        raise ValueError(f"a hash must be {DIGEST_LEN} bytes, got {len(digest)}")
    return digest


def leaf_digest(leaf, hash: Callable | None = None) -> bytes:
    """The digest of one leaf: `hash(leaf)` if given, else `leaf.hash()`."""
    if hash is not None:
        return _as_digest(hash(leaf))
    try:
        leaf_hash = leaf.hash
    except AttributeError:
        raise TypeError(
            f"leaf of type {type(leaf).__name__} has no .hash() method; pass an "
            "explicit hash= callable"
        ) from None
    return _as_digest(leaf_hash())


class MerklePath:
    """A Merkle opening: the sibling digests along one leaf's path, bottom-up.

    `siblings[i]` is the sibling of the path node at height `i`, so the list
    is `log2(size)` long. The leaf index is deliberately *not* part of the
    path: a verifier checks the position it queried itself, never one the
    prover sent.

    The path is held as **one buffer**, not a digest object per sibling.
    That is the layout `merkle_open` writes and the layout `merkle_verify`
    reads, so both ends of a query answer touch it whole; cutting it into
    `log2(size)` objects and validating each, only to join them again on the
    way into the verifier, is work no one asked for. A caller that does want
    them apart reads `siblings`, which builds the tuple then.
    """

    __slots__ = ("_packed", "_siblings")

    def __init__(
        self,
        siblings: Sequence[bytes] | None = None,
        *,
        packed: bytes | None = None,
    ):
        """A path from the sibling digests, or from them already packed end
        to end. Exactly one of the two; `from_bytes` names the second."""
        if (siblings is None) == (packed is None):
            raise TypeError("a path takes either siblings or a packed buffer")
        if packed is not None:
            if len(packed) % DIGEST_LEN:
                raise ValueError(
                    f"a packed path must be a multiple of {DIGEST_LEN} bytes, "
                    f"got {len(packed)}"
                )
            self._packed = bytes(packed)
        else:
            self._packed = b"".join(_as_digest(s) for s in siblings or ())
        self._siblings: tuple[bytes, ...] | None = None

    @classmethod
    def from_bytes(cls, packed: bytes) -> MerklePath:
        """A path from the siblings already packed end to end -- what
        `merkle_open` produces, taken without being cut up."""
        return cls(packed=packed)

    @property
    def siblings(self) -> tuple[bytes, ...]:
        """The sibling digests, one object each -- cut from the buffer on
        first use, since most callers only ever hand the whole path on."""
        if self._siblings is None:
            self._siblings = tuple(
                self._packed[i : i + DIGEST_LEN]
                for i in range(0, len(self._packed), DIGEST_LEN)
            )
        return self._siblings

    def __len__(self) -> int:
        return len(self._packed) // DIGEST_LEN

    def to_bytes(self) -> bytes:
        """The siblings concatenated, the layout the C verifier reads."""
        return self._packed

    def digest(self) -> bytes:
        """A 32-byte digest of the path, over its sibling digests in order."""
        return hash_bytes(b"merkle-path" + self._packed)

    def __repr__(self) -> str:
        return f"MerklePath({[s.hex() for s in self.siblings]})"


class Merkle:
    """A binary Merkle tree committing to `leaves`, built on construction.

    The root is `self.root`; `open(index)` opens a leaf and the static
    `verify(root, log_size, index, path, leaf)` checks an opening against a
    root and the tree's depth. Each
    leaf must expose `.hash()`, or `hash=` must supply the leaf hash for it
    (see the module docstring). A leaf count that is not a power of two is
    padded with zero digests.

    The same object may be recommitted, reusing the C tree allocation. A
    tree built from leaf objects stores them in `leaves`: change them in
    place (keeping their number) and call `commit()`. A tree built from
    packed digests (`from_digests`) stores no leaf data in the object, since
    the C tree holds its own copy of the digests: pass the new digests,
    `commit(digests)`.
    """

    def __init__(
        self,
        leaves: Sequence | None = None,
        hash: Callable | None = None,
        *,
        digests: bytes | bytearray | memoryview | None = None,
    ):
        """A tree over `leaves`, or over `digests` already packed end to end.

        Exactly one of the two. `from_digests` is the name for the second,
        and says why it exists.
        """
        if (leaves is None) == (digests is None):
            raise TypeError("a Merkle tree takes either leaves or packed digests")
        if digests is not None:
            if len(digests) == 0 or len(digests) % DIGEST_LEN:
                raise ValueError(
                    f"packed digests must be a non-zero multiple of {DIGEST_LEN} "
                    f"bytes, got {len(digests)}"
                )
            self.leaves = None
            self.hash = None
            self._size = len(digests) // DIGEST_LEN
        else:
            self.leaves = list(leaves)  # type: ignore[arg-type]
            if not self.leaves:
                raise ValueError("a Merkle tree needs at least one leaf")
            self.hash = hash
            self._size = len(self.leaves)
        self.log_size = (self._size - 1).bit_length()
        self.obj = lib.merkle_new(self._size)
        self.root = self.commit(digests)
        #: The leaves' salts, `DIGEST_LEN` bytes per leaf in leaf order, for
        #: a tree built by `salted`; None otherwise.
        self.salts: bytes | None = None

    @classmethod
    def from_digests(cls, digests: bytes | bytearray | memoryview) -> Merkle:
        """A tree over leaf digests already packed end to end.

        `digests` is `DIGEST_LEN` bytes per leaf, contiguous -- the layout the
        C tree builder reads, so **nothing is materialised per leaf**. The
        ordinary constructor holds a Python object per leaf and calls a hash
        through it; past a few hundred thousand leaves that object churn, not
        the hashing and not the tree, is most of what committing costs.

        `digests` is anything bytes-like: `bytes`, or the read-only view of
        a kernel's own output buffer that `FieldVector.hash_elements`
        returns, which reaches the tree builder without being copied at all.

        The tree reads the buffer once, while it is built, and does not keep
        it: the C tree copies the digests, so the buffer can be freed or
        changed afterwards without affecting the tree. Recommit with new
        digests by `commit(digests)`.

        It has no `leaves` list, since not building one is the point -- `open`
        and `verify` need only the digests and the index.
        """
        return cls(digests=digests)

    def __del__(self) -> None:
        # interpreter shutdown may already have torn the lib down
        with contextlib.suppress(Exception):
            lib.merkle_free(self.obj)

    def __len__(self) -> int:
        return self._size

    def commit(self, digests: bytes | bytearray | memoryview | None = None) -> bytes:
        """(Re)build the tree and return the root.

        How depends on how the tree was built:

        - **From leaf objects** (`Merkle(leaves, hash=...)`): the object
          stores the leaves, in its `leaves` list. `commit()` hashes the
          list's current contents again, so a caller may change leaves in
          place (keeping their number) and recommit. It takes no `digests`.
        - **From packed digests** (`Merkle.from_digests`): the object stores
          no leaf data; only the C tree holds the digests. `commit(digests)`
          must be given the new digests, as many `DIGEST_LEN`-byte digests
          as the tree has leaves.
        """
        if self.leaves is not None:
            if digests is not None:
                raise TypeError("a tree over leaves is recommitted from its leaves")
            digests = b"".join(leaf_digest(leaf, self.hash) for leaf in self.leaves)
        elif digests is None:
            raise TypeError(
                "a tree over packed digests is recommitted with new digests"
            )
        elif len(digests) != self._size * DIGEST_LEN:
            raise ValueError(
                f"{self._size} digests of {DIGEST_LEN} bytes expected, "
                f"got {len(digests)} bytes"
            )
        # from_buffer rather than letting cffi convert: it takes any bytes-like
        # without a Python copy; merkle_commit copies the digests into the tree.
        lib.merkle_commit(self.obj, ffi.from_buffer("uint8_t[]", digests))
        out = ffi.new("uint8_t[]", DIGEST_LEN)
        lib.merkle_get_root(out, self.obj)
        self.root = bytes(out)
        return self.root

    def open(self, index: int) -> MerklePath:
        """The opening of the `index`-th leaf."""
        if not 0 <= index < self._size:
            raise IndexError(f"leaf index {index} out of range for {len(self)} leaves")
        if self.log_size == 0:  # a single leaf: the root is its digest
            return MerklePath([])
        out = ffi.new("uint8_t[]", DIGEST_LEN * self.log_size)
        lib.merkle_open(out, self.obj, index)
        return MerklePath.from_bytes(ffi.buffer(out))

    def open_many(self, indices: Sequence[int]) -> bytes:
        """Open several leaves in one call: the opening of each of `indices`,
        as `open(i).to_bytes()` gives it, packed end to end in that order.

        Returns one `bytes` buffer. The opening of `indices[k]` is bytes
        ``k * 32 * depth`` to ``(k + 1) * 32 * depth - 1``, for `depth` the
        tree's `log_size`; it is empty for a tree of one leaf. The openings
        are concatenated, not compressed: siblings shared by several paths,
        and repeated indices, are sent once per index. `verify_many` reads
        this layout.
        """
        for index in indices:
            if not 0 <= index < self._size:
                raise IndexError(
                    f"leaf index {index} out of range for {len(self)} leaves"
                )
        count = len(indices)
        if self.log_size == 0 or count == 0:
            return b""
        out = ffi.new("uint8_t[]", DIGEST_LEN * self.log_size * count)
        lib.merkle_open_many(out, self.obj, ffi.new("uint64_t[]", list(indices)), count)
        return bytes(ffi.buffer(out))

    def open_multiproof(self, indices: Sequence[int]) -> bytes:
        """Open the leaves at `indices` together, as one multiproof.

        Returns the digests a verifier needs besides the opened leaves to
        recompute the root, each once, packed end to end.

        The verifier hashes upwards from every opened leaf, and at each node
        it reaches it needs the node's sibling. It computes the sibling
        itself when the sibling is an opened leaf or lies above one. The
        multiproof holds all the other siblings: level by level from the
        leaves up to the root's two children, and by increasing position
        within a level. `open_many` sends every sibling of every path
        instead, so the multiproof is never longer, and it is under half
        the size for a few hundred leaves of a tree of 2^15.

        For example, in a tree of 8 leaves with ``indices = [6, 2, 3]``,
        the multiproof is three digests: leaf 7 (the sibling of leaf 6),
        then nodes 0 and 2 of the level of four nodes (the siblings of
        nodes 1 and 3, which lie above the opened leaves). Leaves 2 and 3
        are each other's siblings, so nothing is sent for them.
        `open_many` would return 9 digests.

        `indices` may be in any order and may repeat a position; the
        result depends only on the set of positions. It holds no positions:
        the verifier gives the same ones to `verify_multiproof`.

        This is the optimal set of authentication nodes of [AE18], which
        calls it the authentication octopus.

        [AE18] Aumasson, Endignoux. Improving Stateless Hash-Based
        Signatures. CT-RSA 2018.
        """
        for index in indices:
            if not 0 <= index < self._size:
                raise IndexError(
                    f"leaf index {index} out of range for {len(self)} leaves"
                )
        count = len(indices)
        if self.log_size == 0 or count == 0:
            return b""
        native = ffi.new("uint64_t[]", list(indices))
        length = lib.merkle_multiproof_length(self.log_size, native, count)
        out = ffi.new("uint8_t[]", DIGEST_LEN * length)
        lib.merkle_open_multiproof(out, self.obj, native, count)
        return bytes(ffi.buffer(out))

    @staticmethod
    def multiproof_length(log_size: int, indices: Sequence[int]) -> int:
        """Count the digests in the multiproof of the leaves at `indices`
        of a tree with ``2 ** log_size`` leaves.

        The count depends on the positions and not on the tree, so a
        verifier knows how long the multiproof it is about to read must
        be. For ``log_size = 3`` and ``indices = [6, 2, 3]`` it is 3
        (`open_multiproof` lists them).
        """
        return int(
            lib.merkle_multiproof_length(
                log_size, ffi.new("uint64_t[]", list(indices)), len(indices)
            )
        )

    @classmethod
    def salted(
        cls,
        digests: bytes | bytearray | memoryview,
        salts: bytes | None = None,
    ) -> Merkle:
        """A tree over salted leaves [BCS16, §3]: leaf `i` is the digest of
        digest `i` of `digests` followed by salt `i`, `DIGEST_LEN` bytes
        each (`join_digests`).

        The salts are fresh and uniform, or `salts` when given, which
        rebuilds a tree from an opening. The tree keeps them as `salts`.
        With them a leaf's digest shows nothing about the leaf, so the
        authentication paths of some leaves show nothing about the others;
        an opened leaf comes with its salt (`salts_at`), and `verify_many`
        takes the salts of the leaves it checks.
        """
        if salts is None:
            salts = entropy.bytes(len(digests))
        tree = cls(digests=join_digests([digests, salts]))
        tree.salts = salts
        return tree

    def salts_at(self, indices: Sequence[int]) -> bytes:
        """The salts of the leaves at `indices` of a salted tree, end to end
        in that order."""
        if self.salts is None:
            raise ValueError("the tree is not salted")
        return b"".join(
            self.salts[DIGEST_LEN * i : DIGEST_LEN * (i + 1)] for i in indices
        )

    @staticmethod
    def verify(
        root: bytes,
        log_size: int,
        index: int,
        path: MerklePath,
        leaf,
        hash: Callable | None = None,
    ) -> bool:
        """Check that `leaf` sits at position `index` of the tree with `root`
        and depth `log_size`, by its authentication path.

        Returns True when the root recomputed from the leaf and `path` is
        `root`. Returns False otherwise, and also when `path` does not have
        `log_size` siblings or `index` is not below ``2 ** log_size``.

        :param log_size: The depth of the tree: it has ``2 ** log_size``
            leaves, counting the padding. `Merkle.log_size` on the prover's
            side.
        :param path: The path `open` gives for `index`.
        :param hash: The leaf hash, when the leaf has no ``hash()`` method.
        """
        if len(path) != log_size:
            return False
        return bool(
            lib.merkle_verify(
                _as_digest(root),
                index,
                path.to_bytes(),
                len(path),
                leaf_digest(leaf, hash),
            )
        )

    @staticmethod
    def verify_many(
        root: bytes,
        log_size: int,
        indices: Sequence[int],
        paths: bytes | bytearray | memoryview,
        leaf_digests: bytes | bytearray | memoryview,
        salts: bytes | None = None,
    ) -> int | None:
        """Check the openings of several leaves of the tree with `root` and
        depth `log_size` in one call, given the leaves' digests.

        Returns None when every opening authenticates, else the first `k`
        whose opening does not.

        Leaf `k` sits at position `indices[k]`, and its digest
        (`leaf_digest`) is bytes ``32 k`` to ``32 k + 31`` of
        `leaf_digests`. `paths` holds the leaves' authentication paths end
        to end in the same order, as `open_many` writes them: `log_size`
        siblings of 32 bytes for each leaf. For a salted tree (`salted`),
        `salts` holds the leaves' salts in the same order, and
        `leaf_digests` the digests before salting.

        Raises ``ValueError`` when `leaf_digests` or `salts` does not hold
        one 32-byte value per index, or `paths` is not `log_size` siblings
        per index.
        """
        count = len(indices)
        if len(leaf_digests) != DIGEST_LEN * count:
            raise ValueError("one 32-byte digest per index")
        if salts is not None:
            if len(salts) != DIGEST_LEN * count:
                raise ValueError("one 32-byte salt per index")
            if count:
                leaf_digests = join_digests([leaf_digests, salts])
        if len(paths) != DIGEST_LEN * log_size * count:
            raise ValueError(
                f"{len(paths)} bytes of openings are not {count} openings of "
                f"{log_size} siblings of {DIGEST_LEN} bytes"
            )
        if count == 0:
            return None
        failed = lib.merkle_verify_many(
            _as_digest(root),
            ffi.new("uint64_t[]", list(indices)),
            ffi.from_buffer("uint8_t[]", paths),
            log_size,
            ffi.from_buffer("uint8_t[]", leaf_digests),
            count,
        )
        return None if failed < 0 else int(failed)

    @staticmethod
    def verify_multiproof(
        root: bytes,
        log_size: int,
        indices: Sequence[int],
        proof: bytes | bytearray | memoryview,
        leaf_digests: bytes | bytearray | memoryview,
        salts: bytes | None = None,
    ) -> bool:
        """Check that the leaves with `leaf_digests` sit at `indices` of
        the tree with `root`, using their multiproof.

        Returns True when the root recomputed from the leaves and `proof`
        is `root`. Returns False otherwise, and also when

        - a position is negative, or at or above ``2 ** log_size``;
        - a position is given twice with two different digests or salts;
        - `proof` is longer or shorter than the multiproof of these
          positions (`multiproof_length`), or not a whole number of
          digests.

        It does not tell which leaf is wrong.

        `log_size` is the depth of the tree: it has ``2 ** log_size``
        leaves, counting the padding. `proof` is what `open_multiproof`
        returns for the same positions. Leaf `k` sits at position
        `indices[k]`, and its digest is bytes ``32 k`` to ``32 k + 31`` of
        `leaf_digests`, as for `verify_many`. For a salted tree, `salts`
        holds the leaves' salts in the same order, and `leaf_digests` the
        digests before salting.

        Raises ValueError when `leaf_digests` or `salts` does not hold one
        32-byte value per index.
        """
        count = len(indices)
        if len(leaf_digests) != DIGEST_LEN * count:
            raise ValueError("one 32-byte digest per index")
        if salts is not None:
            if len(salts) != DIGEST_LEN * count:
                raise ValueError("one 32-byte salt per index")
            if count:
                leaf_digests = join_digests([leaf_digests, salts])
        if len(proof) % DIGEST_LEN or any(index < 0 for index in indices):
            return False
        return bool(
            lib.merkle_verify_multiproof(
                _as_digest(root),
                log_size,
                ffi.new("uint64_t[]", list(indices)),
                count,
                ffi.from_buffer("uint8_t[]", leaf_digests),
                ffi.from_buffer("uint8_t[]", proof),
                len(proof) // DIGEST_LEN,
            )
        )
