# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for vfhe.crypto.merkle: the C-backed BLAKE3 Merkle tree, its openings,
and the leaf-hashing contract (`.hash()` or an explicit `hash=` callable).
"""

import pytest
from vfhe.arith import Field, FieldElement, Polynomial, Ring
from vfhe.crypto import Merkle, MerklePath, entropy, join_digests
from vfhe.crypto.merkle import DIGEST_LEN, hash_bytes, leaf_digest


class HashableLeaf:
    """The contract a leaf type must satisfy: a `.hash()` returning bytes."""

    def __init__(self, value: bytes):
        self.value = value

    def hash(self) -> bytes:
        return hash_bytes(self.value)


@pytest.fixture
def node_digest(reference):
    """The digest of an inner node from its two children, by the definition:
    the BLAKE3 keyed hash of `left + right` under the key ``vfhe Merkle
    node``, zero-padded to 32 bytes, computed by the tests' own BLAKE3."""
    key = reference.padded_key(b"vfhe Merkle node")
    return lambda left, right: reference.blake3_keyed(key, left + right)


def random_leaves(count: int) -> list[HashableLeaf]:
    return [HashableLeaf(entropy.bytes(48)) for _ in range(count)]


@pytest.mark.parametrize("size", [1, 2, 8, 64])
def test_open_verifies_every_leaf(size):
    leaves = random_leaves(size)
    tree = Merkle(leaves)
    assert len(tree) == size
    assert len(tree.root) == DIGEST_LEN
    for index, leaf in enumerate(leaves):
        path = tree.open(index)
        assert len(path) == max(0, (size - 1).bit_length())
        assert Merkle.verify(tree.root, tree.log_size, index, path, leaf)


def test_verify_rejects_tampering():
    leaves = random_leaves(16)
    tree = Merkle(leaves)
    index = 5
    path = tree.open(index)
    assert Merkle.verify(tree.root, tree.log_size, index, path, leaves[index])

    # wrong leaf, wrong position, wrong sibling, wrong root
    assert not Merkle.verify(tree.root, tree.log_size, index, path, leaves[index + 1])
    assert not Merkle.verify(tree.root, tree.log_size, index + 1, path, leaves[index])
    tampered = list(path.siblings)
    tampered[0] = bytes(b ^ 1 for b in tampered[0])
    assert not Merkle.verify(
        tree.root, tree.log_size, index, MerklePath(tampered), leaves[index]
    )
    assert not Merkle.verify(
        bytes(DIGEST_LEN), tree.log_size, index, path, leaves[index]
    )


@pytest.mark.parametrize("size", [1, 2, 8, 64])
def test_open_many_is_open_on_each_leaf_end_to_end(size):
    tree = Merkle(random_leaves(size))
    indices = [size - 1, 0, size // 2, 0]
    packed = tree.open_many(indices)
    assert packed == b"".join(tree.open(i).to_bytes() for i in indices)
    assert tree.open_many([]) == b""
    if size == 1:
        assert packed == b""


def test_verify_many_is_verify_on_each_leaf():
    leaves = random_leaves(32)
    tree = Merkle(leaves)
    indices = [3, 17, 3, 31, 0]
    paths = tree.open_many(indices)
    width = len(paths) // len(indices)
    digests = b"".join(leaf_digest(leaves[i]) for i in indices)
    assert Merkle.verify_many(tree.root, tree.log_size, indices, paths, digests) is None
    assert Merkle.verify_many(tree.root, tree.log_size, [], b"", b"") is None
    # The first leaf that does not authenticate, wherever it is.
    for bad in range(len(indices)):
        moved = list(indices)
        moved[bad] = (moved[bad] + 1) % 32
        assert (
            Merkle.verify_many(tree.root, tree.log_size, moved, paths, digests) == bad
        )
        tampered = bytearray(paths)
        tampered[bad * width] ^= 1
        assert (
            Merkle.verify_many(
                tree.root, tree.log_size, indices, bytes(tampered), digests
            )
            == bad
        )
        # One opening a sibling short: the buffer no longer splits into one
        # opening per index.
        short = paths[: bad * width] + paths[bad * width + DIGEST_LEN :]
        with pytest.raises(ValueError, match="are not 5 openings"):
            Merkle.verify_many(tree.root, tree.log_size, indices, short, digests)
    with pytest.raises(ValueError, match="one 32-byte digest"):
        Merkle.verify_many(
            tree.root, tree.log_size, indices, paths, digests[:-DIGEST_LEN]
        )


def test_root_is_deterministic_and_binding():
    leaves = random_leaves(8)
    assert Merkle(leaves).root == Merkle(list(leaves)).root
    other = list(leaves)
    other[3] = HashableLeaf(other[3].value + b"!")
    assert Merkle(other).root != Merkle(leaves).root
    swapped = list(leaves)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    assert Merkle(swapped).root != Merkle(leaves).root


def test_root_matches_hand_computed_tree(node_digest):
    leaves = random_leaves(4)
    digests = [leaf.hash() for leaf in leaves]
    left = node_digest(digests[0], digests[1])
    right = node_digest(digests[2], digests[3])
    assert Merkle(leaves).root == node_digest(left, right)


def test_non_power_of_two_pads_with_zero_digests():
    leaves = random_leaves(3)
    padded = [*leaves, HashableLeaf(b"")]
    # the pad leaf's own hash is irrelevant: only its digest reaches the tree
    tree = Merkle(leaves)
    reference = Merkle(
        padded,
        hash=lambda leaf: bytes(DIGEST_LEN) if leaf is padded[3] else leaf.hash(),
    )
    assert tree.root == reference.root
    for index, leaf in enumerate(leaves):
        assert Merkle.verify(tree.root, tree.log_size, index, tree.open(index), leaf)


def test_recommit_reuses_the_tree():
    leaves = random_leaves(8)
    tree = Merkle(leaves)
    first = tree.root
    held = tree.leaves
    assert held is not None  # a tree built from leaves keeps them
    held[2] = HashableLeaf(b"replaced")
    second = tree.commit()
    assert second != first
    assert tree.root == second
    assert Merkle.verify(second, tree.log_size, 2, tree.open(2), held[2])


def test_explicit_hash_callable_and_missing_hash_method():
    leaves = [entropy.bytes(32) for _ in range(8)]
    with pytest.raises(TypeError, match=r"no \.hash\(\) method"):
        Merkle(leaves)
    tree = Merkle(leaves, hash=hash_bytes)
    assert Merkle.verify(
        tree.root, tree.log_size, 3, tree.open(3), leaves[3], hash=hash_bytes
    )
    # the same leaf under a different hash must not verify
    assert not Merkle.verify(
        tree.root,
        tree.log_size,
        3,
        tree.open(3),
        leaves[3],
        hash=lambda x: hash_bytes(x + b"x"),
    )


def test_library_leaf_types():
    field = Field((1 << 61) - 31, 4, 7)
    elements = [FieldElement(field, [i + 1, i + 2, i + 3, i + 4]) for i in range(8)]
    tree = Merkle(elements)  # FieldElement.hash() satisfies the contract
    assert Merkle.verify(tree.root, tree.log_size, 4, tree.open(4), elements[4])

    ring = Ring(1024, prime_size=[49], split_degree=4)
    polys = [Polynomial(ring).from_array([i + 1, i + 2]) for i in range(8)]
    # Polynomial has no .hash(); its get_hash() returns four 64-bit words
    tree = Merkle(polys, hash=lambda p: p.get_hash())
    assert Merkle.verify(
        tree.root, tree.log_size, 6, tree.open(6), polys[6], hash=lambda p: p.get_hash()
    )


def test_rejects_bad_hash_values_and_empty_leaves():
    with pytest.raises(ValueError, match="at least one leaf"):
        Merkle([])
    with pytest.raises(ValueError, match=f"{DIGEST_LEN} bytes"):
        Merkle([b"short"], hash=lambda leaf: leaf)
    with pytest.raises(TypeError, match="64-bit words"):
        Merkle([1], hash=lambda leaf: leaf)
    assert leaf_digest(b"", hash=hash_bytes) == hash_bytes(b"")


class TestFromDigests:
    """A tree over leaf digests that were never Python objects.

    The point of the constructor is what it does *not* do, so the checks are
    that it agrees exactly with the tree built the ordinary way -- same root,
    same openings, same length -- for inputs where both are possible.
    """

    @staticmethod
    def digests(count: int) -> list[bytes]:
        return [hash_bytes(b"leaf-%d" % i) for i in range(count)]

    @pytest.mark.parametrize("count", [1, 2, 3, 8, 17])
    def test_agrees_with_the_object_path(self, count):
        leaves = self.digests(count)
        packed = Merkle.from_digests(b"".join(leaves))
        objects = Merkle(leaves, hash=lambda leaf: leaf)
        assert packed.root == objects.root
        assert len(packed) == len(objects) == count
        for index in range(count):
            assert packed.open(index).siblings == objects.open(index).siblings
            # the leaves are already digests, so verify needs the identity too
            assert Merkle.verify(
                packed.root,
                packed.log_size,
                index,
                packed.open(index),
                leaves[index],
                hash=lambda x: x,
            )

    def test_recommits_from_the_digests_it_is_given(self):
        """A tree over packed digests has no leaf list to walk, so it is
        recommitted with the new digests; the same digests give the same
        root, and other digests the root a fresh tree over them has."""
        leaves = self.digests(8)
        tree = Merkle.from_digests(b"".join(leaves))
        first = tree.root
        assert tree.commit(b"".join(leaves)) == first
        other = b"".join(self.digests(9)[1:])
        assert tree.commit(other) == Merkle.from_digests(other).root
        assert tree.root == Merkle.from_digests(other).root

    def test_recommitting_needs_digests_of_the_same_count(self):
        tree = Merkle.from_digests(b"".join(self.digests(8)))
        with pytest.raises(TypeError, match="new digests"):
            tree.commit()
        with pytest.raises(ValueError, match="8 digests"):
            tree.commit(b"".join(self.digests(7)))
        objects = Merkle(self.digests(8), hash=lambda leaf: leaf)
        with pytest.raises(TypeError, match="from its leaves"):
            objects.commit(b"".join(self.digests(8)))

    def test_any_bytes_like_buffer_is_accepted(self):
        """The producer hands over a read-only view of a C buffer, not
        `bytes`; a tree has to take that and anything else bytes-like, and
        give the same root for the same bytes."""
        leaves = self.digests(8)
        packed = b"".join(leaves)
        roots = {
            Merkle.from_digests(form).root
            for form in (packed, bytearray(packed), memoryview(packed))
        }
        assert len(roots) == 1

    def test_the_buffer_is_read_once_and_not_kept(self):
        """The C tree copies the digests while it is built, and the tree
        holds no reference to the buffer: changing the buffer afterwards
        changes neither the root nor an opening, and the buffer can be
        freed."""
        import gc
        import weakref

        leaves = self.digests(8)
        buffer = bytearray(b"".join(leaves))
        tree = Merkle.from_digests(buffer)
        first, path = tree.root, tree.open(3)
        buffer[0] ^= 0xFF
        assert tree.root == first
        assert tree.open(3).siblings == path.siblings

        class _Digests(bytearray):
            """A bytearray that can be weakly referenced."""

        held = _Digests(b"".join(leaves))
        alive = weakref.ref(held)
        tree = Merkle.from_digests(held)
        del held
        gc.collect()
        assert alive() is None
        assert tree.root == first

    def test_a_buffer_that_is_not_whole_digests_is_refused(self):
        for bad in (b"", b"\x00" * 31, b"\x00" * 33):
            with pytest.raises(ValueError, match="multiple of"):
                Merkle.from_digests(bad)


def test_join_digests_hashes_each_index_across_the_arrays():
    parts = [bytes(range(i, i + 96)) for i in (0, 7, 50)]
    joined = join_digests(parts)
    assert len(joined) == 96
    for j in range(3):
        expected = hash_bytes(b"".join(part[32 * j : 32 * (j + 1)] for part in parts))
        assert joined[32 * j : 32 * (j + 1)] == expected
    # Read-only views are accepted, as a kernel's digest buffer is one.
    assert join_digests([memoryview(part) for part in parts]) == joined
    with pytest.raises(ValueError):
        join_digests([parts[0], parts[1][:64]])
    with pytest.raises(ValueError):
        join_digests([])


# --- salted trees ---------------------------------------------------------------


def _digests(count: int) -> bytes:
    return b"".join(hash_bytes(bytes([i])) for i in range(count))


def test_a_salted_tree_verifies_with_the_salts_of_the_opened_leaves():
    digests = _digests(16)
    tree = Merkle.salted(digests)
    assert tree.salts is not None and len(tree.salts) == len(digests)
    indices = [3, 0, 15, 7]
    paths = tree.open_many(indices)
    opened = b"".join(digests[DIGEST_LEN * i : DIGEST_LEN * (i + 1)] for i in indices)
    salts = tree.salts_at(indices)
    assert len(salts) == DIGEST_LEN * len(indices)
    assert salts[:DIGEST_LEN] == tree.salts[3 * DIGEST_LEN : 4 * DIGEST_LEN]
    assert (
        Merkle.verify_many(tree.root, tree.log_size, indices, paths, opened, salts)
        is None
    )
    # Without the salts, the digests are not the tree's leaves.
    assert Merkle.verify_many(tree.root, tree.log_size, indices, paths, opened) == 0
    # A changed salt or a changed leaf fails at its index.
    changed_salt = bytearray(salts)
    changed_salt[DIGEST_LEN * 2] ^= 1
    assert (
        Merkle.verify_many(
            tree.root, tree.log_size, indices, paths, opened, bytes(changed_salt)
        )
        == 2
    )
    changed_leaf = bytearray(opened)
    changed_leaf[DIGEST_LEN * 1] ^= 1
    assert (
        Merkle.verify_many(
            tree.root, tree.log_size, indices, paths, bytes(changed_leaf), salts
        )
        == 1
    )


def test_a_salted_tree_is_rebuilt_from_its_salts():
    digests = _digests(8)
    tree = Merkle.salted(digests)
    assert tree.salts is not None
    assert Merkle.salted(digests, tree.salts).root == tree.root
    assert Merkle.salted(digests).root != tree.root
    # Its leaves are the digests joined with the salts.
    joined = Merkle.from_digests(join_digests([digests, tree.salts]))
    assert joined.root == tree.root


def test_an_unsalted_tree_has_no_salts():
    tree = Merkle.from_digests(_digests(8))
    assert tree.salts is None
    with pytest.raises(ValueError, match="not salted"):
        tree.salts_at([0])


def test_verify_many_needs_one_salt_per_index():
    digests = _digests(8)
    tree = Merkle.salted(digests)
    indices = [1, 2]
    paths = tree.open_many(indices)
    opened = digests[DIGEST_LEN : 3 * DIGEST_LEN]
    salts = tree.salts_at(indices)
    for wrong in (salts[:-1], salts + b"\0", salts[:DIGEST_LEN]):
        with pytest.raises(ValueError, match="salt"):
            Merkle.verify_many(tree.root, tree.log_size, indices, paths, opened, wrong)


def _siblings_to_send(log_size: int, indices) -> list[tuple[int, int]]:
    """Which nodes a multiproof of the leaves at `indices` must hold, as
    (level, position) pairs in the order it holds them. Level `log_size` is
    the leaves, level 0 the root.

    Written from the definition, with sets and no ordered walk: at every
    level, a node above an opened leaf needs its sibling, and the sibling is
    sent unless it is above an opened leaf too."""
    reached = set(indices)
    sent = []
    for level in range(log_size, 0, -1):
        sent += [(level, n ^ 1) for n in sorted(reached) if n ^ 1 not in reached]
        reached = {n >> 1 for n in reached}
    return sent


def _tree_levels(digests: list[bytes], log_size: int, node_digest) -> list[list[bytes]]:
    """Every level of the tree over `digests`, computed in Python with
    `node_digest`: `levels[i]` holds the `2 ** i` nodes of level `i`."""
    level = digests + [bytes(DIGEST_LEN)] * ((1 << log_size) - len(digests))
    levels = [level]
    while len(level) > 1:
        level = [node_digest(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        levels.insert(0, level)
    return levels


def test_open_multiproof_of_the_documented_example(node_digest):
    """A tree of 8 leaves with leaves 6, 2 and 3 opened: leaf 7, then nodes
    0 and 2 of the level of four nodes."""
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(8)]
    tree = Merkle.from_digests(b"".join(digests))
    levels = _tree_levels(digests, 3, node_digest)
    assert tree.open_multiproof([6, 2, 3]) == digests[7] + levels[2][0] + levels[2][2]
    assert Merkle.multiproof_length(3, [6, 2, 3]) == 3
    assert len(tree.open_many([6, 2, 3])) == 9 * DIGEST_LEN


@pytest.mark.parametrize("log_size", [0, 1, 2, 3, 4])
def test_multiproof_of_every_set_of_leaves_of_a_small_tree(log_size, node_digest):
    """For every non-empty set of leaves: the multiproof is the siblings the
    definition lists, taken from a tree computed in Python; it verifies; and
    it stops verifying when any one opened leaf or any one of its digests is
    changed."""
    size = 1 << log_size
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(size)]
    tree = Merkle.from_digests(b"".join(digests))
    levels = _tree_levels(digests, log_size, node_digest)
    other = entropy.bytes(DIGEST_LEN)
    for chosen in range(1, 1 << size):
        indices = [i for i in range(size) if chosen >> i & 1]
        sent = _siblings_to_send(log_size, indices)
        proof = tree.open_multiproof(indices)
        assert proof == b"".join(levels[level][node] for level, node in sent)
        assert Merkle.multiproof_length(log_size, indices) == len(sent)
        leaves = [digests[i] for i in indices]

        def verifies(leaves=leaves, proof=proof, indices=indices):
            return Merkle.verify_multiproof(
                tree.root, log_size, indices, proof, b"".join(leaves)
            )

        assert verifies()
        if log_size == 4 and chosen % 97:
            continue  # the changes below on a sample of the 65535 sets
        for k in range(len(leaves)):
            assert not verifies(leaves=[*leaves[:k], other, *leaves[k + 1 :]])
        for k in range(len(sent)):
            changed = proof[: 32 * k] + other + proof[32 * (k + 1) :]
            assert not verifies(proof=changed)


@pytest.mark.parametrize("size", [1, 2, 5, 8, 64, 1000])
@pytest.mark.parametrize("count", [1, 2, 7, 40])
def test_multiproof_of_random_leaves_in_any_order_with_repeats(
    size, count, node_digest
):
    """Trees whose size is not a power of two, leaves in the order drawn
    with one position repeated: the multiproof is the siblings the
    definition lists, is no longer than separate openings, is the same for
    the sorted set, and verifies with the leaves in either order."""
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(size)]
    tree = Merkle.from_digests(b"".join(digests))
    levels = _tree_levels(digests, tree.log_size, node_digest)
    indices = [int.from_bytes(entropy.bytes(4), "little") % size for _ in range(count)]
    indices[-1] = indices[0]  # a repeated position
    proof = tree.open_multiproof(indices)
    sent = _siblings_to_send(tree.log_size, indices)
    assert proof == b"".join(levels[level][node] for level, node in sent)
    assert Merkle.multiproof_length(tree.log_size, indices) == len(sent)
    assert len(proof) <= len(tree.open_many(sorted(set(indices))))
    assert tree.open_multiproof(sorted(set(indices))) == proof

    packed = b"".join(digests[i] for i in indices)
    assert Merkle.verify_multiproof(tree.root, tree.log_size, indices, proof, packed)
    order = list(reversed(range(count)))
    assert Merkle.verify_multiproof(
        tree.root,
        tree.log_size,
        [indices[k] for k in order],
        proof,
        b"".join(digests[indices[k]] for k in order),
    )


def test_open_multiproof_of_every_leaf_and_of_none_is_empty():
    digests = b"".join(entropy.bytes(DIGEST_LEN) for _ in range(16))
    tree = Merkle.from_digests(digests)
    assert tree.open_multiproof(range(16)) == b""
    assert Merkle.verify_multiproof(tree.root, 4, list(range(16)), b"", digests)
    assert tree.open_multiproof([]) == b""
    assert Merkle.verify_multiproof(tree.root, 4, [], b"", b"")
    assert not Merkle.verify_multiproof(tree.root, 4, [], bytes(DIGEST_LEN), b"")
    with pytest.raises(IndexError):
        tree.open_multiproof([16])


def test_verify_multiproof_rejects_tampering():
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(64)]
    tree = Merkle.from_digests(b"".join(digests))
    indices = [3, 40, 41, 17, 3]
    proof = tree.open_multiproof(indices)
    packed = b"".join(digests[i] for i in indices)

    def check(root=tree.root, log_size=6, at=indices, proof=proof, leaves=packed):
        return Merkle.verify_multiproof(root, log_size, at, proof, leaves)

    assert check()
    flip = lambda data, k: data[:k] + bytes([data[k] ^ 1]) + data[k + 1 :]  # noqa: E731
    assert not check(root=bytes(DIGEST_LEN))
    for k in range(0, len(proof), DIGEST_LEN):
        assert not check(proof=flip(proof, k))
    for k in range(len(indices)):
        # Leaf 0 and leaf 4 are the same position: changing one alone gives
        # that position two digests.
        assert not check(leaves=flip(packed, DIGEST_LEN * k))
    assert not check(at=[3, 40, 41, 16, 3])
    assert not check(at=[3 + 64, 40, 41, 17, 3 + 64])
    assert not check(at=[-1, 40, 41, 17, 3])
    assert not check(proof=proof + bytes(DIGEST_LEN))
    assert not check(proof=proof[:-DIGEST_LEN])
    assert not check(log_size=5)
    assert not check(log_size=7)
    with pytest.raises(ValueError, match="one 32-byte digest per index"):
        check(leaves=packed[:-1])
    assert not check(proof=proof[:-1])


def test_multiproof_of_a_salted_tree_takes_the_salts():
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(32)]
    tree = Merkle.salted(b"".join(digests))
    indices = [9, 30, 8, 9]
    proof = tree.open_multiproof(indices)
    packed = b"".join(digests[i] for i in indices)
    salts = tree.salts_at(indices)
    assert Merkle.verify_multiproof(tree.root, 5, indices, proof, packed, salts)
    assert not Merkle.verify_multiproof(tree.root, 5, indices, proof, packed)
    wrong = bytes(DIGEST_LEN) + salts[DIGEST_LEN:]
    assert not Merkle.verify_multiproof(tree.root, 5, indices, proof, packed, wrong)


def test_an_inner_node_is_not_a_leaf_and_a_leaf_is_not_a_node(node_digest):
    """A node's digest is a keyed hash and a leaf's a plain one. So the 64
    bytes of a node's two children, given as a leaf under the path of the
    node, do not verify at any depth; and the root of a tree of two leaves
    is not the plain hash of the two leaf digests."""
    digests = [entropy.bytes(DIGEST_LEN) for _ in range(8)]
    tree = Merkle.from_digests(b"".join(digests))
    children = digests[2] + digests[3]
    path_of_the_node = MerklePath(tree.open(2).siblings[1:])
    for log_size in (2, 3):
        assert not Merkle.verify(
            tree.root, log_size, 1, path_of_the_node, children, hash=hash_bytes
        )
    pair = Merkle.from_digests(digests[0] + digests[1])
    assert pair.root == node_digest(digests[0], digests[1])
    assert pair.root != hash_bytes(digests[0] + digests[1])


def test_verify_takes_the_depth_of_the_tree():
    """A path that is not as long as the tree is deep is refused: by `verify`
    with False, and by `verify_many` with an error."""
    leaves = random_leaves(16)
    tree = Merkle(leaves)
    path = tree.open(5)
    assert Merkle.verify(tree.root, 4, 5, path, leaves[5])
    assert not Merkle.verify(tree.root, 3, 5, path, leaves[5])
    assert not Merkle.verify(tree.root, 5, 5, path, leaves[5])
    assert not Merkle.verify(tree.root, 3, 5, MerklePath(path.siblings[:3]), leaves[5])
    digest = leaf_digest(leaves[5])
    assert Merkle.verify_many(tree.root, 4, [5], path.to_bytes(), digest) is None
    with pytest.raises(ValueError, match="are not 1 openings of 3 siblings"):
        Merkle.verify_many(tree.root, 3, [5], path.to_bytes(), digest)
