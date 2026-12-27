// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "merkle.h"

#include <blake3.h>
#include <stdlib.h>
#include <string.h>

#include "crypto.h"
#include "alloc.h"
#include "parallel.h"

// -------------------------------------------------------------
// Binary Merkle tree over BLAKE3 digests
// -------------------------------------------------------------
// Leaf hashing happens outside this file: the caller hands `merkle_commit` the
// leaf digests, so the tree is oblivious to what a leaf is. Everything here is
// the digest arithmetic - build the levels bottom-up, read a root, copy the
// siblings of one path, and replay a path. See merkle.h for the level layout
// and the zero padding of non-power-of-two leaf counts.

// The key an inner node is hashed under: a name, zero-padded to the key
// length. A leaf's digest is a plain hash, so no leaf digest is the digest of
// a node, whatever the leaf holds.
static const uint8_t NODE_KEY[BLAKE3_KEY_LEN] = "vfhe Merkle node";

static void merkle_hash_pair(uint8_t *out, const uint8_t *left, const uint8_t *right)
{
    blake3_hasher hasher;
    blake3_hasher_init_keyed(&hasher, NODE_KEY);
    blake3_hasher_update(&hasher, left, MERKLE_DIGEST_LEN);
    blake3_hasher_update(&hasher, right, MERKLE_DIGEST_LEN);
    blake3_hasher_finalize(&hasher, out, MERKLE_DIGEST_LEN);
}

void merkle_hash(uint8_t *out, const uint8_t *in, uint64_t len)
{
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, in, len);
    blake3_hasher_finalize(&hasher, out, MERKLE_DIGEST_LEN);
}

// Input bytes a chunk of joined digests hashes at least when the join runs on
// several threads, so that a chunk's hashing outweighs handing it to a thread;
// a join under two of these stays on the calling thread.
#define JOIN_PARALLEL_BYTES (256u << 10)
// Chunks per thread, so that threads finishing early take another one.
#define JOIN_CHUNKS_PER_THREAD 4

// Joined digests [first, last).
static void join_digests_range(uint8_t *out, const uint8_t *const *parts, uint64_t part_count,
                               uint64_t first, uint64_t last)
{
    for (uint64_t i = first; i < last; i++)
    {
        blake3_hasher hasher;
        blake3_hasher_init(&hasher);
        for (uint64_t p = 0; p < part_count; p++)
            blake3_hasher_update(&hasher, parts[p] + i * MERKLE_DIGEST_LEN, MERKLE_DIGEST_LEN);
        blake3_hasher_finalize(&hasher, out + i * MERKLE_DIGEST_LEN, MERKLE_DIGEST_LEN);
    }
}

typedef struct
{
    uint8_t *out;
    const uint8_t *const *parts;
    uint64_t part_count, count, per_chunk;
} JoinJob;

static void join_digests_chunk(void *ctx, uint64_t c)
{
    const JoinJob *job = (const JoinJob *)ctx;
    const uint64_t first = c * job->per_chunk;
    const uint64_t last = first + job->per_chunk < job->count ? first + job->per_chunk : job->count;
    join_digests_range(job->out, job->parts, job->part_count, first, last);
}

void merkle_join_digests(uint8_t *out, const uint8_t *const *parts, uint64_t part_count,
                         uint64_t count)
{
    const uint64_t most_chunks = count * part_count * MERKLE_DIGEST_LEN / JOIN_PARALLEL_BYTES;
    const uint64_t threads = vfhe_threads_for(0, most_chunks);
    if (threads <= 1)
    {
        join_digests_range(out, parts, part_count, 0, count);
        return;
    }
    uint64_t chunks = threads * JOIN_CHUNKS_PER_THREAD;
    if (chunks > most_chunks)
        chunks = most_chunks;
    const uint64_t per_chunk = (count + chunks - 1) / chunks;
    JoinJob job = {out, parts, part_count, count, per_chunk};
    vfhe_parallel_for((count + per_chunk - 1) / per_chunk, 0, join_digests_chunk, &job);
}

Merkle merkle_new(uint64_t size)
{
    if (size < 1)
        return NULL;
    Merkle mk = (Merkle)safe_malloc(sizeof(*mk));
    mk->size = size;
    // log_size = ceil(log2(size))
    mk->log_size = 0;
    while ((1ULL << mk->log_size) < size)
        mk->log_size++;
    mk->levels = (uint8_t **)safe_malloc((mk->log_size + 1) * sizeof(uint8_t *));
    for (uint64_t i = 0; i <= mk->log_size; i++)
    {
        mk->levels[i] = (uint8_t *)safe_aligned_malloc((1ULL << i) * MERKLE_DIGEST_LEN);
    }
    return mk;
}

void merkle_free(Merkle mk)
{
    if (mk == NULL)
        return;
    for (uint64_t i = 0; i <= mk->log_size; i++)
        free(mk->levels[i]);
    free(mk->levels);
    free(mk);
}

void merkle_commit(Merkle mk, const uint8_t *leaf_digests)
{
    uint8_t *leaves = mk->levels[mk->log_size];
    const uint64_t padded = 1ULL << mk->log_size;
    memcpy(leaves, leaf_digests, mk->size * MERKLE_DIGEST_LEN);
    memset(&leaves[mk->size * MERKLE_DIGEST_LEN], 0, (padded - mk->size) * MERKLE_DIGEST_LEN);

    // A level's nodes are independent, and node j's two children are already
    // adjacent -- so the level below *is* the batch, one 64-byte input per
    // node, with nothing to gather. hash_batch fills the SIMD lanes with them,
    // which is an order of magnitude over a hasher per node and is most of
    // what building a large tree costs. hash_batch spreads a large level
    // across threads by itself and keeps a small one on the calling thread.
    for (int64_t i = (int64_t)mk->log_size - 1; i >= 0; i--)
        hash_batch_keyed(mk->levels[i], mk->levels[i + 1], 1ULL << i, 2 * MERKLE_DIGEST_LEN,
                         NODE_KEY);
}

void merkle_get_root(uint8_t *out, Merkle mk) { memcpy(out, mk->levels[0], MERKLE_DIGEST_LEN); }

void merkle_open(uint8_t *out, Merkle mk, uint64_t index)
{
    for (uint64_t i = mk->log_size; i > 0; i--)
    {
        memcpy(&out[(mk->log_size - i) * MERKLE_DIGEST_LEN],
               &mk->levels[i][(index ^ 1) * MERKLE_DIGEST_LEN], MERKLE_DIGEST_LEN);
        index >>= 1;
    }
}

void merkle_open_many(uint8_t *out, Merkle mk, const uint64_t *indices, uint64_t count)
{
    for (uint64_t k = 0; k < count; k++)
        merkle_open(out + k * mk->log_size * MERKLE_DIGEST_LEN, mk, indices[k]);
}

bool merkle_verify(const uint8_t *root, uint64_t index, const uint8_t *path, uint64_t path_len,
                   const uint8_t *leaf_digest)
{
    // A path of path_len siblings reaches leaves 0 to 2^path_len - 1 only. A
    // larger index shares its low bits with one of them, and would verify
    // against that leaf's path.
    if (path_len < 64 && (index >> path_len) != 0)
        return false;
    uint8_t node[MERKLE_DIGEST_LEN], next[MERKLE_DIGEST_LEN];
    memcpy(node, leaf_digest, MERKLE_DIGEST_LEN);
    for (uint64_t i = 0; i < path_len; i++)
    {
        const uint8_t *sibling = &path[i * MERKLE_DIGEST_LEN];
        if (index & 1)
            merkle_hash_pair(next, sibling, node);
        else
            merkle_hash_pair(next, node, sibling);
        memcpy(node, next, MERKLE_DIGEST_LEN);
        index >>= 1;
    }
    return memcmp(node, root, MERKLE_DIGEST_LEN) == 0;
}

int64_t merkle_verify_many(const uint8_t *root, const uint64_t *indices, const uint8_t *paths,
                           uint64_t path_len, const uint8_t *leaf_digests, uint64_t count)
{
    const uint64_t stride = path_len * MERKLE_DIGEST_LEN;
    for (uint64_t k = 0; k < count; k++)
        if (!merkle_verify(root, indices[k], paths + k * stride, path_len,
                           leaf_digests + k * MERKLE_DIGEST_LEN))
            return (int64_t)k;
    return -1;
}

// -------------------------------------------------------------
// Multiproofs
// -------------------------------------------------------------
// To recompute the root from several leaves, a verifier hashes upwards from
// each of them. At every node it reaches it needs the node's sibling. Some
// siblings it has computed itself, because they are above another opened leaf;
// the others must be sent. A multiproof is the list of the siblings sent.
//
// Prover and verifier find that list by the same walk. They keep the positions
// of the nodes reached at one level in increasing order, starting with the
// opened leaves. Two nodes of the list are siblings exactly when they are
// neighbours in it, the first at an even position 2i and the second at 2i + 1:
// those two need nothing. Any other node needs its sibling, which is the next
// digest of the multiproof. Either way the node's parent, at half its
// position, joins the list of the level above, and that list is again in
// increasing order without repeats. The walk ends below the root.
//
// The leaves arrive in the caller's order, so they are sorted by position
// first. The sort is the C library's: for a few hundred leaves it is a few
// percent of the hashing that follows.

static int compare_positions(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// Whether node k of `positions`, a level's nodes in increasing order, is
// followed by its sibling.
static inline bool next_is_sibling(const uint64_t *positions, uint64_t count, uint64_t k)
{
    return !(positions[k] & 1) && k + 1 < count && positions[k + 1] == positions[k] + 1;
}

// The walk over the leaves `indices` of a tree of depth `log_size`, without
// the hashing: returns how many digests the multiproof holds, and with a tree
// copies them to `out`.
static uint64_t multiproof_walk(uint8_t *out, Merkle mk, uint64_t log_size, const uint64_t *indices,
                                uint64_t count)
{
    if (count == 0)
        return 0;
    uint64_t *positions = (uint64_t *)safe_malloc(count * sizeof(uint64_t));
    memcpy(positions, indices, count * sizeof(uint64_t));
    qsort(positions, count, sizeof(uint64_t), compare_positions);
    uint64_t live = 1;
    for (uint64_t k = 1; k < count; k++)
        if (positions[k] != positions[live - 1])
            positions[live++] = positions[k];

    uint64_t written = 0;
    for (uint64_t level = log_size; level > 0; level--)
    {
        // The parents overwrite the list from its start: parent `parents` is
        // written after node k >= parents was read.
        uint64_t parents = 0;
        for (uint64_t k = 0; k < live; k++)
        {
            const uint64_t position = positions[k];
            if (next_is_sibling(positions, live, k))
                k++;
            else
            {
                if (mk != NULL)
                    memcpy(&out[written * MERKLE_DIGEST_LEN],
                           &mk->levels[level][(position ^ 1) * MERKLE_DIGEST_LEN],
                           MERKLE_DIGEST_LEN);
                written++;
            }
            positions[parents++] = position >> 1;
        }
        live = parents;
    }
    free(positions);
    return written;
}

uint64_t merkle_multiproof_length(uint64_t log_size, const uint64_t *indices, uint64_t count)
{
    return multiproof_walk(NULL, NULL, log_size, indices, count);
}

uint64_t merkle_open_multiproof(uint8_t *out, Merkle mk, const uint64_t *indices, uint64_t count)
{
    return multiproof_walk(out, mk, mk->log_size, indices, count);
}

// A leaf given to the verifier: its position in the tree, and which of the
// caller's leaves it is.
typedef struct
{
    uint64_t position;
    uint64_t leaf;
} OpenedLeaf;

static int compare_opened_leaves(const void *a, const void *b)
{
    const OpenedLeaf *x = (const OpenedLeaf *)a, *y = (const OpenedLeaf *)b;
    if (x->position != y->position)
        return (x->position > y->position) - (x->position < y->position);
    return (x->leaf > y->leaf) - (x->leaf < y->leaf);
}

bool merkle_verify_multiproof(const uint8_t *root, uint64_t log_size, const uint64_t *indices,
                              uint64_t count, const uint8_t *leaf_digests, const uint8_t *proof,
                              uint64_t proof_len)
{
    if (count == 0)
        return proof_len == 0;
    if (log_size >= 64)
        return false;

    OpenedLeaf *opened = (OpenedLeaf *)safe_malloc(count * sizeof(OpenedLeaf));
    bool valid = true;
    for (uint64_t k = 0; k < count; k++)
    {
        valid &= (indices[k] >> log_size) == 0;
        opened[k] = (OpenedLeaf){.position = indices[k], .leaf = k};
    }
    qsort(opened, count, sizeof(OpenedLeaf), compare_opened_leaves);

    // The nodes of the level in hand: positions in increasing order, and the
    // digest of each. A position given several times is kept once, and its
    // digests must agree.
    uint64_t *positions = (uint64_t *)safe_malloc(count * sizeof(uint64_t));
    uint8_t *digests = (uint8_t *)safe_malloc(count * MERKLE_DIGEST_LEN);
    uint64_t live = 0;
    for (uint64_t k = 0; k < count && valid; k++)
    {
        const uint8_t *digest = &leaf_digests[opened[k].leaf * MERKLE_DIGEST_LEN];
        if (live > 0 && positions[live - 1] == opened[k].position)
        {
            valid =
                memcmp(&digests[(live - 1) * MERKLE_DIGEST_LEN], digest, MERKLE_DIGEST_LEN) == 0;
            continue;
        }
        positions[live] = opened[k].position;
        memcpy(&digests[live++ * MERKLE_DIGEST_LEN], digest, MERKLE_DIGEST_LEN);
    }
    free(opened);

    uint64_t read = 0;
    for (uint64_t level = log_size; level > 0 && valid; level--)
    {
        uint64_t parents = 0;
        for (uint64_t k = 0; k < live; k++)
        {
            const uint64_t position = positions[k];
            const uint8_t *node = &digests[k * MERKLE_DIGEST_LEN];
            uint8_t parent[MERKLE_DIGEST_LEN];
            if (next_is_sibling(positions, live, k))
            {
                merkle_hash_pair(parent, node, node + MERKLE_DIGEST_LEN);
                k++;
            }
            else if (read == proof_len)
            {
                valid = false;
                break;
            }
            else if (position & 1)
                merkle_hash_pair(parent, &proof[read++ * MERKLE_DIGEST_LEN], node);
            else
                merkle_hash_pair(parent, node, &proof[read++ * MERKLE_DIGEST_LEN]);
            positions[parents] = position >> 1;
            memcpy(&digests[parents++ * MERKLE_DIGEST_LEN], parent, MERKLE_DIGEST_LEN);
        }
        live = parents;
    }
    // After the walk the one node left is the root.
    valid = valid && read == proof_len && memcmp(digests, root, MERKLE_DIGEST_LEN) == 0;
    free(positions);
    free(digests);
    return valid;
}
