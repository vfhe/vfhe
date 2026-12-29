// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The Reed-Solomon code over an RNS ring. The transform runs per prime and the
// codeword is gathered coefficient by coefficient, so the whole file is tied to
// the representation; only the signatures are generic, so a field version can
// sit beside it under the same entry points.
#include "rscode.h"
// RNS row width and accessors: this file is the RNS backend of the code.
#include "arith_internal.h"
#include <arith_generic.h>

#include <string.h>

#include "alloc.h"
#include "crypto.h"
#include "parallel.h"

// -------------------------------------------------------------
// Reed-Solomon (foldable) code over R_q, per RNS prime
// -------------------------------------------------------------
// The transform itself is arith's negacyclic NTT of the codeword length:
// gather one (prime, coefficient slot) column of the message vector into a
// scratch buffer, zero-pad it to the codeword length, transform, scatter the
// result back into the same column of the output vector. See rscode.h for the
// evaluation-point layout the fold depends on.

NTT_Plan *rs_new_plans(RNS_Base base, uint64_t rns_mask, uint64_t size)
{
    const uint64_t rows = (uint64_t)(rns_mask_get_last_active_index(rns_mask) + 1);
    NTT_Plan *plans = (NTT_Plan *)safe_malloc(sizeof(NTT_Plan) * rows);
    for (uint64_t i = 0; i < rows; i++)
    {
        // Borrow the RNS_Base's modulus: one set of Barrett constants per prime,
        // shared by this code's plan at every level.
        plans[i] = (rns_mask & (1ULL << i)) ? ntt_new_plan(size, base->mods[i]) : NULL;
    }
    return plans;
}

void rs_free_plans(NTT_Plan *plans, uint64_t count)
{
    for (uint64_t i = 0; i < count; i++)
    {
        if (plans[i] != NULL)
            ntt_free_plan(plans[i]);
    }
    free(plans);
}

uint64_t rs_plans_root(NTT_Plan *plans, uint64_t index)
{
    return plans[index] == NULL ? 0 : plans[index]->root_of_unity;
}

// Codeword words a chunk of columns transforms at least when a transform runs
// on several threads, so that a chunk's gather, transform and scatter outweigh
// handing it to a thread.
#define RS_PARALLEL_WORDS (1u << 16)
// Chunks per thread, so that threads finishing early take another one.
#define RS_CHUNKS_PER_THREAD 4
// A chunk's columns are a multiple of this many coefficient slots, so two
// chunks never write into one 64-byte line of an output row.
#define RS_COLUMN_ALIGN 32

// Row `i` of element k of `x`, in the member that holds rows of its word. The
// caller has looked the word up once for the prime; here it is one load an element.
#define ROW(rows, x, k, i) (arith_rns_polynomial(&(x)[k])->rows[i])

// A codeword is transformed in the words of its rows. Rows of 32-bit words take
// 64-bit ones at a length their own transform does not cover (ntt_w32_applies).

// The column of prime `i` (base index), coefficient slot `j`: in[0..degree)
// zero-padded to `size`, transformed, written to out[0..size). `codeword`
// holds `size` 64-bit words.
#define ENCODE_COLUMN(T, rows, W, transform)                                                       \
    do                                                                                             \
    {                                                                                              \
        W *c = codeword;                                                                           \
        for (uint64_t k = 0; k < degree; k++)                                                      \
            c[k] = ROW(rows, in, k, i)[j];                                                         \
        memset(&c[degree], 0, sizeof(W) * (size - degree));                                        \
        transform(c, c, plan);                                                                     \
        for (uint64_t k = 0; k < size; k++)                                                        \
            ROW(rows, out, k, i)[j] = (T)c[k];                                                     \
    } while (0)

static inline void encode_column(ArithElement *out, ArithElement *in, uint64_t size,
                                 uint64_t degree, NTT_Plan plan, uint64_t i, uint64_t j,
                                 ModWord word, void *codeword)
{
    if (word == MOD_WORD_16)
        ENCODE_COLUMN(uint16_t, rows16, uint16_t, ntt_forward_w16);
    else if (word == MOD_WORD_32 && ntt_w32_applies(plan->n, plan->mod->q))
        ENCODE_COLUMN(uint32_t, rows32, uint32_t, ntt_forward_w32);
    else if (word == MOD_WORD_32)
        ENCODE_COLUMN(uint32_t, rows32, uint64_t, ntt_forward);
    else
        ENCODE_COLUMN(uint64_t, rows64, uint64_t, ntt_forward);
}

// The inverse of encode_column, writing the message to out[0..degree) when
// `out` is non-NULL; returns whether the coefficients above `degree` vanish: a
// codeword of this code inverts to a message that was zero-padded there.
#define DECODE_COLUMN(T, rows, W, transform)                                                       \
    do                                                                                             \
    {                                                                                              \
        W *c = codeword;                                                                           \
        for (uint64_t k = 0; k < size; k++)                                                        \
            c[k] = ROW(rows, in, k, i)[j];                                                         \
        transform(c, c, plan);                                                                     \
        if (out != NULL)                                                                           \
            for (uint64_t k = 0; k < degree; k++)                                                  \
                ROW(rows, out, k, i)[j] = (T)c[k];                                                 \
        for (uint64_t k = degree; k < size; k++)                                                   \
            if (c[k] != 0)                                                                         \
                return 0;                                                                          \
        return 1;                                                                                  \
    } while (0)

static inline int decode_column(ArithElement *out, ArithElement *in, uint64_t size, uint64_t degree,
                                NTT_Plan plan, uint64_t i, uint64_t j, ModWord word, void *codeword)
{
    if (word == MOD_WORD_16)
        DECODE_COLUMN(uint16_t, rows16, uint16_t, ntt_reverse_w16);
    else if (word == MOD_WORD_32 && ntt_w32_applies(plan->n, plan->mod->q))
        DECODE_COLUMN(uint32_t, rows32, uint32_t, ntt_reverse_w32);
    else if (word == MOD_WORD_32)
        DECODE_COLUMN(uint32_t, rows32, uint64_t, ntt_reverse);
    else
        DECODE_COLUMN(uint64_t, rows64, uint64_t, ntt_reverse);
}

// The columns of a transform on several threads. Column c is slot c % N of
// the (c / N)-th active prime; a chunk is a run of consecutive columns.
typedef struct
{
    ArithElement *out, *in;
    uint64_t size, degree;
    NTT_Plan *plans;
    RNS_Base base;
    const uint64_t *rows; // the active base indices, ascending
    uint64_t columns, per_chunk;
    int *is_codeword; // decode only: one flag per chunk
} ColumnsJob;

// How many chunks a transform of `columns` columns of `size` words is split
// into, with `per_chunk` columns each; 1 when it runs on the calling thread.
static uint64_t column_chunks(uint64_t columns, uint64_t size, uint64_t *per_chunk)
{
    const uint64_t most_chunks = columns * size / RS_PARALLEL_WORDS;
    const uint64_t threads = vfhe_threads_for(0, most_chunks);
    if (threads <= 1)
        return 1;
    uint64_t chunks = threads * RS_CHUNKS_PER_THREAD;
    if (chunks > most_chunks)
        chunks = most_chunks;
    uint64_t per = (columns + chunks - 1) / chunks;
    per = (per + RS_COLUMN_ALIGN - 1) / RS_COLUMN_ALIGN * RS_COLUMN_ALIGN;
    *per_chunk = per;
    return (columns + per - 1) / per;
}

static void encode_chunk(void *ctx, uint64_t c)
{
    const ColumnsJob *job = (const ColumnsJob *)ctx;
    const uint64_t N = job->base->N;
    const uint64_t first = c * job->per_chunk;
    const uint64_t last =
        first + job->per_chunk < job->columns ? first + job->per_chunk : job->columns;
    void *codeword = safe_aligned_malloc(sizeof(uint64_t) * job->size);
    for (uint64_t col = first; col < last; col++)
    {
        const uint64_t i = job->rows[col / N];
        encode_column(job->out, job->in, job->size, job->degree, job->plans[i], i, col % N,
                      rns_row_word(job->base, i), codeword);
    }
    free(codeword);
}

static void decode_chunk(void *ctx, uint64_t c)
{
    const ColumnsJob *job = (const ColumnsJob *)ctx;
    const uint64_t N = job->base->N;
    const uint64_t first = c * job->per_chunk;
    const uint64_t last =
        first + job->per_chunk < job->columns ? first + job->per_chunk : job->columns;
    void *codeword = safe_aligned_malloc(sizeof(uint64_t) * job->size);
    int ok = 1;
    for (uint64_t col = first; col < last && ok; col++)
    {
        const uint64_t i = job->rows[col / N];
        ok = decode_column(job->out, job->in, job->size, job->degree, job->plans[i], i, col % N,
                           rns_row_word(job->base, i), codeword);
    }
    job->is_codeword[c] = ok;
    free(codeword);
}

// The active base indices of `rns_mask` below `l`, ascending; returns how many.
static uint64_t active_rows(uint64_t *rows, uint64_t rns_mask, uint64_t l)
{
    uint64_t count = 0;
    for (uint64_t i = 0; i < l; i++)
        if (rns_mask & (1ULL << i))
            rows[count++] = i;
    return count;
}

void rs_encode(ArithElement *out, ArithElement *in, uint64_t size, uint64_t degree, NTT_Plan *plans)
{
    RNS_Base base = arith_rns_polynomial(&in[0])->base;
    const uint64_t N = base->N;
    const uint64_t rns_mask = arith_rns_polynomial(&in[0])->rns_mask;

    for (uint64_t k = 0; k < size; k++)
    {
        arith_rns_polynomial(&out[k])->rns_mask = rns_mask;
    }

    // Every (prime, slot) column is an independent codeword.
    uint64_t rows[64], per_chunk = 0;
    const uint64_t columns = active_rows(rows, rns_mask, base->l) * N;
    const uint64_t chunks = column_chunks(columns, size, &per_chunk);
    if (chunks > 1)
    {
        ColumnsJob job = {out, in, size, degree, plans, base, rows, columns, per_chunk, NULL};
        vfhe_parallel_for(chunks, 0, encode_chunk, &job);
        return;
    }

    void *codeword = safe_aligned_malloc(sizeof(uint64_t) * size);
    for (uint64_t i = 0; i < base->l; i++)
    {
        if (!(rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(base, i);
        for (uint64_t j = 0; j < N; j++)
            encode_column(out, in, size, degree, plans[i], i, j, word, codeword);
    }
    free(codeword);
}

int rs_decode(ArithElement *out, ArithElement *in, uint64_t size, uint64_t degree, NTT_Plan *plans)
{
    RNS_Base base = arith_rns_polynomial(&in[0])->base;
    const uint64_t N = base->N;
    const uint64_t rns_mask = arith_rns_polynomial(&in[0])->rns_mask;

    if (out != NULL)
    {
        for (uint64_t k = 0; k < degree; k++)
        {
            arith_rns_polynomial(&out[k])->rns_mask = rns_mask;
        }
    }

    uint64_t rows[64], per_chunk = 0;
    const uint64_t columns = active_rows(rows, rns_mask, base->l) * N;
    const uint64_t chunks = column_chunks(columns, size, &per_chunk);
    if (chunks > 1)
    {
        // A chunk stops at its first column that fails the degree check; the
        // answer is whether every chunk passed.
        int *is_codeword = (int *)safe_malloc(sizeof(int) * chunks);
        ColumnsJob job = {out,  in,   size,    degree,    plans,
                          base, rows, columns, per_chunk, is_codeword};
        vfhe_parallel_for(chunks, 0, decode_chunk, &job);
        int all = 1;
        for (uint64_t c = 0; c < chunks; c++)
            all &= is_codeword[c];
        free(is_codeword);
        return all;
    }

    void *codeword = safe_aligned_malloc(sizeof(uint64_t) * size);
    int is_codeword = 1;
    for (uint64_t i = 0; i < base->l && is_codeword; i++)
    {
        if (!(rns_mask & (1ULL << i)))
            continue;
        const ModWord word = rns_row_word(base, i);
        for (uint64_t j = 0; j < N && is_codeword; j++)
            is_codeword = decode_column(out, in, size, degree, plans[i], i, j, word, codeword);
    }
    free(codeword);
    return is_codeword;
}

// -------------------------------------------------------------
// One level of the foldable code over R_q: the encoder's step and the fold
// -------------------------------------------------------------
// Both compute each pair of symbols on its own, so threads share out the pairs.

typedef struct
{
    ArithElement *a, *b;        // rs_encode_level's pairs, rewritten in place
    ArithElement *out, *in, *r; // rs_fold's operands
    const uint64_t *scalars;    // row_count of them per pair
    const uint64_t *rows;
    uint64_t row_count, pairs, chunks;
} PairsJob;

// Chunk `c` holds the pairs [first, last).
static void chunk_pairs(const PairsJob *job, uint64_t c, uint64_t *first, uint64_t *last)
{
    *first = job->pairs * c / job->chunks;
    *last = job->pairs * (c + 1) / job->chunks;
}

// Runs `chunk` over all the pairs, on several threads when their symbols, of
// `N` coefficients, hold enough words.
static void for_pairs(PairsJob *job, uint64_t N, void (*chunk)(void *, uint64_t))
{
    uint64_t most_chunks = 2 * job->pairs * job->row_count * N / RS_PARALLEL_WORDS;
    if (most_chunks > job->pairs)
        most_chunks = job->pairs;
    const uint64_t threads = vfhe_threads_for(0, most_chunks);
    if (threads <= 1)
    {
        job->chunks = 1;
        chunk(job, 0);
        return;
    }
    job->chunks = threads * RS_CHUNKS_PER_THREAD;
    if (job->chunks > most_chunks)
        job->chunks = most_chunks;
    vfhe_parallel_for(job->chunks, 0, chunk, job);
}

// Coefficients the encoder's step takes at a time, so that a block's operands
// stay in the L1 cache between its operations.
#define ENCODE_BLOCK 512

static void encode_level_chunk(void *ctx, uint64_t c)
{
    const PairsJob *job = (const PairsJob *)ctx;
    const RNS_Base base = arith_rns_polynomial(&job->a[0])->base;
    const uint64_t N = base->N, block = N < ENCODE_BLOCK ? N : ENCODE_BLOCK;
    _Alignas(64) uint64_t scaled[ENCODE_BLOCK];
    uint64_t first, last;
    chunk_pairs(job, c, &first, &last);
    for (uint64_t j = first; j < last; j++)
    {
        RNS_Polynomial a = arith_rns_polynomial(&job->a[j]);
        RNS_Polynomial b = arith_rns_polynomial(&job->b[j]);
        for (uint64_t k = 0; k < job->row_count; k++)
        {
            const uint64_t i = job->rows[k], twist = job->scalars[j * job->row_count + k];
            const ModWord word = rns_row_word(base, i);
            Modulus mod = base->mods[i];
            for (uint64_t s = 0; s < N; s += block)
            {
                void *x = row_at(rns_row(a, i), word, s), *y = row_at(rns_row(b, i), word, s);
                RNS_KERNEL(word, mod_eltwise_scale, (void *)scaled, y, twist, block, mod);
                RNS_KERNEL(word, mod_eltwise_sub, y, x, (void *)scaled, block, mod);
                RNS_KERNEL(word, mod_eltwise_add, x, x, (void *)scaled, block, mod);
            }
        }
    }
}

void rs_encode_level(ArithElement *a, ArithElement *b, const uint64_t *twists, uint64_t pairs,
                     const uint64_t *rows, uint64_t row_count)
{
    if (pairs == 0)
        return;
    PairsJob job = {
        .a = a, .b = b, .scalars = twists, .rows = rows, .row_count = row_count, .pairs = pairs};
    for_pairs(&job, arith_rns_polynomial(&a[0])->base->N, encode_level_chunk);
}

// With b = (lo - hi) s and s = 1 / (2 T), the fold hi + b T + b r is
// hi + (lo - hi) (s r + 1/2): one scaling and one product. The constant 1/2 is
// added to the first N / split_degree words of a row, which hold the
// constant terms of its residues.
static void fold_chunk(void *ctx, uint64_t c)
{
    const PairsJob *job = (const PairsJob *)ctx;
    RNS_Polynomial r = arith_rns_polynomial(job->r);
    const RNS_Base base = r->base;
    const uint64_t N = base->N;
    RNS_Polynomial difference = polynomial_new_RNS_polynomial(N, r->rns_mask, base);
    RNS_Polynomial factor = polynomial_new_RNS_polynomial(N, r->rns_mask, base);
    uint64_t first, last;
    chunk_pairs(job, c, &first, &last);
    for (uint64_t j = first; j < last; j++)
    {
        RNS_Polynomial hi = arith_rns_polynomial(&job->in[2 * j + 1]);
        RNS_Polynomial out = arith_rns_polynomial(&job->out[j]);
        polynomial_sub_RNS_polynomial(difference, arith_rns_polynomial(&job->in[2 * j]), hi);
        for (uint64_t k = 0; k < job->row_count; k++)
        {
            const uint64_t i = job->rows[k], scale = job->scalars[j * job->row_count + k];
            const ModWord word = rns_row_word(base, i);
            Modulus mod = base->mods[i];
            void *f = rns_row(factor, i);
            RNS_KERNEL(word, mod_eltwise_scale, f, rns_row(r, i), scale, N, mod);
            RNS_KERNEL(word, mod_eltwise_add_scalar, f, f, (mod->q + 1) / 2, N / base->split_degree,
                       mod);
            RNS_ROW_COPY(out, hi, i, N);
        }
        polynomial_mul_addto_RNS_polynomial(out, difference, factor);
    }
    free_RNS_polynomial(difference);
    free_RNS_polynomial(factor);
}

void rs_fold(ArithElement *out, ArithElement *in, ArithElement *r, const uint64_t *scales,
             uint64_t pairs, const uint64_t *rows, uint64_t row_count)
{
    PairsJob job = {.out = out,
                    .in = in,
                    .r = r,
                    .scalars = scales,
                    .rows = rows,
                    .row_count = row_count,
                    .pairs = pairs};
    for_pairs(&job, arith_rns_polynomial(r)->base->N, fold_chunk);
}

// -------------------------------------------------------------
// Merkle leaf digests of a codeword over R_q
// -------------------------------------------------------------
// A leaf is `size` adjacent symbols, and its digest is the BLAKE3 digest of
// the symbols' own digests concatenated in order, a symbol's digest being
// polynomial_RNS_get_hash's. The symbols' digests are staged a block at a
// time and the block's leaves hashed from them with one hash_batch call.

// Bytes of a digest, as hash_stream_digest and hash_batch write it.
#define DIGEST_LEN 32
// Symbols whose digests a block stages: 128 KiB of digests.
#define LEAF_BLOCK_SYMBOLS 4096
// Symbol bytes a chunk of leaves hashes at least when the digests run on
// several threads, so that a chunk's hashing outweighs handing it to a thread.
#define LEAF_PARALLEL_BYTES (256u << 10)
// Chunks per thread, so that threads finishing early take another one.
#define LEAF_CHUNKS_PER_THREAD 4

// The digests of leaves [first, last).
static void leaf_digests_range(uint8_t *out, ArithElement *word, uint64_t leaf_size, uint64_t first,
                               uint64_t last)
{
    const uint64_t block = leaf_size < LEAF_BLOCK_SYMBOLS ? LEAF_BLOCK_SYMBOLS / leaf_size : 1;
    uint8_t *staged = (uint8_t *)safe_malloc(block * leaf_size * DIGEST_LEN);
    void *state = safe_malloc(hash_stream_size());
    for (uint64_t leaf = first; leaf < last; leaf += block)
    {
        const uint64_t leaves = last - leaf < block ? last - leaf : block;
        for (uint64_t s = 0; s < leaves * leaf_size; s++)
        {
            hash_stream_init(state);
            polynomial_RNS_hash_update(state, arith_rns_polynomial(&word[leaf * leaf_size + s]));
            hash_stream_digest(state, &staged[s * DIGEST_LEN]);
        }
        hash_batch(&out[leaf * DIGEST_LEN], staged, leaves, leaf_size * DIGEST_LEN);
    }
    free(state);
    free(staged);
}

typedef struct
{
    uint8_t *out;
    ArithElement *word;
    uint64_t leaf_size, leaves, per_chunk;
} LeavesJob;

static void leaf_digests_chunk(void *ctx, uint64_t c)
{
    const LeavesJob *job = (const LeavesJob *)ctx;
    const uint64_t first = c * job->per_chunk;
    const uint64_t last =
        first + job->per_chunk < job->leaves ? first + job->per_chunk : job->leaves;
    leaf_digests_range(job->out, job->word, job->leaf_size, first, last);
}

void rs_leaf_digests(uint8_t *out, ArithElement *word, uint64_t length, uint64_t leaf_size)
{
    const uint64_t leaves = length / leaf_size;
    if (leaves == 0)
        return;
    // The symbols of a codeword share a ring, so the first one's rows give the
    // bytes each symbol hashes.
    RNS_Polynomial first = arith_rns_polynomial(&word[0]);
    uint64_t symbol_bytes = 0;
    for (uint64_t i = 0; i < first->base->l; i++)
        if (first->rns_mask & (1ULL << i))
            symbol_bytes += first->base->N * rns_row_word(first->base, i);
    const uint64_t most_chunks = leaves * leaf_size * symbol_bytes / LEAF_PARALLEL_BYTES;
    const uint64_t threads = vfhe_threads_for(0, most_chunks);
    if (threads <= 1)
    {
        leaf_digests_range(out, word, leaf_size, 0, leaves);
        return;
    }
    uint64_t chunks = threads * LEAF_CHUNKS_PER_THREAD;
    if (chunks > most_chunks)
        chunks = most_chunks;
    // An even number of leaves per chunk: two chunks never write into one
    // 64-byte line of `out`.
    uint64_t per_chunk = (leaves + chunks - 1) / chunks;
    per_chunk += per_chunk & 1;
    LeavesJob job = {out, word, leaf_size, leaves, per_chunk};
    vfhe_parallel_for((leaves + per_chunk - 1) / per_chunk, 0, leaf_digests_chunk, &job);
}
