// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// What the files of the field vector kernels share: one call as its chunks see
// it, and running it on the library's threads.
#ifndef VFHE_FIELD_VECTOR_JOB_H
#define VFHE_FIELD_VECTOR_JOB_H

#include <arith.h>
#include <stdbool.h>
#include "../vec_chunks.h"

// --- running a kernel on the library's threads -----------------------------
//
// An elementwise kernel is a loop over a range of positions; a windowed one a
// loop over windows. On one thread it runs once over the whole range;
// otherwise once per chunk (vec_chunks.h), each chunk a multiple of
// MOD_MIN_VECTOR_LEN positions (or of the window), so every plane offset stays
// 64-byte aligned and the eltwise kernels keep their no-tail contract.

// The fewest positions a chunk covers, by what a position costs.
// One addition or subtraction per coefficient, bounded by memory traffic.
#define FIELD_VEC_ADD_GRAIN (1u << 15)
// At least one extension-field product per position.
#define FIELD_VEC_PRODUCT_GRAIN (1u << 13)
// Hashing, in bytes of elements hashed: a gather and a compression per 64
// bytes.
#define FIELD_VEC_HASH_GRAIN_BYTES (256u << 10)

typedef struct FieldVecJob FieldVecJob;

// A kernel's operands, and its loop over [begin, end) of the range it splits.
// Which operand fields are used is up to the kernel.
struct FieldVecJob
{
    void (*range)(const FieldVecJob *job, uint64_t begin, uint64_t end);
    VecChunks chunks;
    FieldVector out, a, b, c, c2;
    const uint64_t *s, *s2;
    uint64_t *words;
    uint64_t window, period;
    uint64_t group, window_step, element_step;
    uint8_t *bytes;
    const VecReindex *reindex;
};

static inline void field_vec_chunk(void *ctx, uint64_t chunk)
{
    const FieldVecJob *job = (const FieldVecJob *)ctx;
    job->range(job, vec_chunk_begin(&job->chunks, chunk), vec_chunk_end(&job->chunks, chunk));
}

// Plans the chunks of [0, total), a multiple of `unit` each; false when the
// kernel gets one thread.
static inline bool field_vec_split(FieldVecJob *job, uint64_t total, uint64_t grain, uint64_t unit)
{
    return vec_chunks_plan(&job->chunks, total, grain, unit);
}

static inline void field_vec_run_chunks(FieldVecJob *job)
{
    vfhe_parallel_for(job->chunks.count, 0, field_vec_chunk, job);
}

// job->range over [0, total), split across threads when they are allowed.
static inline void field_vec_run(FieldVecJob *job, uint64_t total, uint64_t grain, uint64_t unit)
{
    if (field_vec_split(job, total, grain, unit))
        field_vec_run_chunks(job);
    else
        job->range(job, 0, total);
}

#endif // VFHE_FIELD_VECTOR_JOB_H
