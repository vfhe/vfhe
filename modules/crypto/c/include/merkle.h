// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef VFHE_MERKLE_H
#define VFHE_MERKLE_H
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // Binary Merkle tree over BLAKE3 digests. Defined in crypto/c/src/merkle.c.
    //
    // Every node is a MERKLE_DIGEST_LEN-byte digest: a leaf's digest is
    // supplied by the caller (the Python layer hashes leaf objects, which may
    // be anything), an internal node is the BLAKE3 keyed hash of
    // left || right under the key "vfhe Merkle node", zero-padded to 32 bytes.
    // The key keeps nodes apart from leaves: a leaf's digest is a plain hash,
    // so a leaf of 64 bytes does not have the digest of a node. Levels are
    // numbered from the root: level 0 holds the root, level `log_size` the
    // (padded) leaves, so level i holds 2^i digests. A leaf count that is not
    // a power of two is padded with zero digests up to 1 << log_size, which
    // makes the root well defined for any size (the leaf count is public
    // protocol data, so the padding is not a domain-separation concern).
    //
    // Digest buffers are plain byte arrays, never aliased between input and
    // output.

#define MERKLE_DIGEST_LEN 32

    typedef struct _Merkle
    {
        uint8_t **levels; // levels[i] = 2^i digests; levels[log_size] = leaves
        uint64_t size;    // leaves committed to (<= 1 << log_size)
        uint64_t log_size;
    } *Merkle;

    // The BLAKE3 digest of an arbitrary byte string - the hash the tree is
    // built from, exposed so callers can hash leaves with the same function.
    void merkle_hash(uint8_t *out, const uint8_t *in, uint64_t len);

    // Joined leaf digests: digest i of `out` is the BLAKE3 digest of digest i
    // of every one of the `part_count` arrays `parts`, concatenated in order.
    // Each array holds `count` digests of MERKLE_DIGEST_LEN bytes, packed. A
    // tree over `out` commits to all the arrays' leaves at once, one leaf per
    // index. A large join is split across up to the library's thread limit
    // (parallel.h), with the same result at any number of threads.
    void merkle_join_digests(uint8_t *out, const uint8_t *const *parts, uint64_t part_count,
                             uint64_t count);

    // A tree for `size` leaves (>= 1); allocates all levels once, so the same
    // object can be committed to repeatedly.
    Merkle merkle_new(uint64_t size);
    void merkle_free(Merkle mk);

    // Fill the leaf level with `size` digests (MERKLE_DIGEST_LEN bytes each,
    // contiguous) and rebuild every internal level. A large level is hashed
    // on up to the library's thread limit (parallel.h), with the same tree at
    // any number of threads.
    void merkle_commit(Merkle mk, const uint8_t *leaf_digests);
    void merkle_get_root(uint8_t *out, Merkle mk);

    // The opening of leaf `index` (< 1 << log_size): the `log_size` sibling
    // digests from the leaf's level upwards, so out[i] is the sibling of the
    // node on the path at height i. `out` holds log_size * MERKLE_DIGEST_LEN
    // bytes.
    void merkle_open(uint8_t *out, Merkle mk, uint64_t index);
    // The openings of leaves indices[0 .. count), each as merkle_open writes
    // it, end to end: the opening of indices[k] starts at
    // out + k * log_size * MERKLE_DIGEST_LEN. Every index is below
    // 1 << log_size, as for merkle_open.
    void merkle_open_many(uint8_t *out, Merkle mk, const uint64_t *indices, uint64_t count);

    // Recompute the root from a leaf digest and its opening, and compare:
    // `path_len` sibling digests, `index` the leaf position they belong to.
    // Returns false for an index at or above 2^path_len, a position no path of
    // that length reaches.
    bool merkle_verify(const uint8_t *root, uint64_t index, const uint8_t *path, uint64_t path_len,
                       const uint8_t *leaf_digest);
    // Check the openings of `count` leaves of one tree, each as merkle_verify
    // does. Leaf k sits at position indices[k], its digest is at
    // leaf_digests + k * MERKLE_DIGEST_LEN, and its opening is the `path_len`
    // sibling digests at paths + k * path_len * MERKLE_DIGEST_LEN. `path_len`
    // is not checked against the tree's depth, which the caller knows.
    // Returns -1 when every opening authenticates, else the first k that
    // does not.
    int64_t merkle_verify_many(const uint8_t *root, const uint64_t *indices, const uint8_t *paths,
                               uint64_t path_len, const uint8_t *leaf_digests, uint64_t count);

    // Multiproofs: one opening for several leaves together.
    //
    // A verifier that recomputes the root from the opened leaves hashes
    // upwards from each of them, and at every node it reaches it needs the
    // node's sibling. It computes a sibling itself when the sibling is a leaf
    // it was given or lies above one. The multiproof is the list of all the
    // other siblings, each once: level by level from the leaves' level up to
    // the root's two children, and by increasing position within a level.
    //
    // For example, in a tree of 8 leaves (log_size = 3) with leaves 2, 3 and 6
    // opened, the multiproof is three digests: leaf 7 (the sibling of leaf 6),
    // then nodes 0 and 2 of level 2 (the siblings of nodes 1 and 3, which lie
    // above the opened leaves). Leaves 2 and 3 are each other's siblings, and
    // so are the two nodes of level 1, so nothing is sent for them. Three
    // separate openings would hold 9 digests.
    //
    // The list depends on the set of opened positions only. `indices` may
    // come in any order and may repeat a position.

    // Write the multiproof of the leaves indices[0 .. count) of `mk` to `out`.
    // Returns the number of digests written, which is
    // merkle_multiproof_length(mk->log_size, indices, count) and never more
    // than count * log_size; `out` must hold that many. Every index must be
    // below 1 << log_size.
    uint64_t merkle_open_multiproof(uint8_t *out, Merkle mk, const uint64_t *indices,
                                    uint64_t count);
    // Count the digests in the multiproof of the leaves indices[0 .. count) of
    // a tree of depth `log_size`. Needs no tree: a verifier calls it to know
    // the size of the multiproof it is about to read.
    uint64_t merkle_multiproof_length(uint64_t log_size, const uint64_t *indices, uint64_t count);
    // Recompute the root of a tree of depth `log_size` from `count` leaf
    // digests and their multiproof, and compare it with `root`. Leaf k sits at
    // position indices[k] and its digest is at
    // leaf_digests + k * MERKLE_DIGEST_LEN. `proof` holds `proof_len` digests.
    //
    // Returns true when the recomputed root is `root`. Returns false
    // otherwise, and also when
    // - an index is at or above 1 << log_size;
    // - a position is given twice with two different digests;
    // - `proof_len` is not merkle_multiproof_length(log_size, indices, count).
    // With count = 0 it returns true for proof_len = 0 and false otherwise.
    bool merkle_verify_multiproof(const uint8_t *root, uint64_t log_size, const uint64_t *indices,
                                  uint64_t count, const uint8_t *leaf_digests, const uint8_t *proof,
                                  uint64_t proof_len);

#ifdef __cplusplus
}
#endif

#endif // VFHE_MERKLE_H
