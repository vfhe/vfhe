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

static void merkle_hash_pair(uint8_t *out, const uint8_t *left, const uint8_t *right)
{
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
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
        hash_batch(mk->levels[i], mk->levels[i + 1], 1ULL << i, 2 * MERKLE_DIGEST_LEN);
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
