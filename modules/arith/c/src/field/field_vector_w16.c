// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The field vector operations on planes of 16-bit words: the kernels
// field_vector.c calls for a prime below 2^14. arith.h documents the operations.
//
// Each is one pass that reads its operands, computes a word of results in
// registers and writes them, with no scratch vector, whatever the operation
// fuses: an element's d coefficients are d registers of 32 lanes (mod_w16.h).
// The passes over extension elements are compiled for the degrees 1, 2, 4 and
// 8, where their loops unroll into straight-line code, and once for any other
// degree up to W16_MAX_D.
//
// The kernels take any range of positions, touch nothing past a vector's n
// elements, and read a word of every operand before they write it, so an output
// may be an input.
#include <arith.h>
#include <assert.h>
#include <string.h>
#include "alloc.h"
#include "arith_internal.h"
#include "field_vector_job.h"
#include "field_element_w16.h"
#include "field_vector_w16.h"

// The fewest positions a chunk covers: for a pass bounded by memory traffic, and
// for one with at least one extension product per position.
#define W16_ADD_GRAIN (1u << 16)
#define W16_PRODUCT_GRAIN (W16_LANES > 1 ? 1u << 16 : 1u << 13)
// Chunks start on a whole cache line of residues.
#define W16_UNIT 32

// BODY(job, begin, end, d) as BODY##_range(job, begin, end), one instance per
// degree. Each is a function of its own, so that a stack frame holds one
// degree's words.
#define W16_RANGE_AT(BODY, SUFFIX, DEGREE)                                                         \
    static __attribute__((noinline)) void BODY##SUFFIX(const FieldVecJob *job, uint64_t begin,     \
                                                       uint64_t end)                               \
    {                                                                                              \
        BODY(job, begin, end, DEGREE);                                                             \
    }
#define W16_RANGE(BODY)                                                                            \
    W16_RANGE_AT(BODY, _d1, 1)                                                                     \
    W16_RANGE_AT(BODY, _d2, 2)                                                                     \
    W16_RANGE_AT(BODY, _d4, 4)                                                                     \
    W16_RANGE_AT(BODY, _d8, 8)                                                                     \
    W16_RANGE_AT(BODY, _any, job->a->d)                                                            \
    static void BODY##_range(const FieldVecJob *job, uint64_t begin, uint64_t end)                 \
    {                                                                                              \
        switch (job->a->d)                                                                         \
        {                                                                                          \
        case 1:                                                                                    \
            BODY##_d1(job, begin, end);                                                            \
            break;                                                                                 \
        case 2:                                                                                    \
            BODY##_d2(job, begin, end);                                                            \
            break;                                                                                 \
        case 4:                                                                                    \
            BODY##_d4(job, begin, end);                                                            \
            break;                                                                                 \
        case 8:                                                                                    \
            BODY##_d8(job, begin, end);                                                            \
            break;                                                                                 \
        default:                                                                                   \
            BODY##_any(job, begin, end);                                                           \
            break;                                                                                 \
        }                                                                                          \
    }

// --- degrees above W16_MAX_D ----------------------------------------------------
//
// One element at a time, on field_ext_mul: the kernels below keep an element in
// arrays of W16_MAX_D words. job->group says which operation the job is.
enum
{
    LARGE_NONE, // the job's own range takes every degree
    LARGE_MUL,
    LARGE_FMA,
    LARGE_FMA_INTERLEAVE,
    LARGE_LIFT,
    LARGE_FOLD,
    LARGE_FOLD_TWISTED
};

// Entry `at` of a table as an element: d planes, or one of prime-field scalars.
static void large_table_entry(uint64_t *x, const FieldVector table, uint64_t at, uint64_t d)
{
    memset(x, 0, d * sizeof(uint64_t));
    field_vec_get_element(x, table, at);
}

static void large_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector a = job->a, out = job->out;
    const uint64_t d = a->d, q = a->mod->q, m = job->window;
    uint64_t *words = (uint64_t *)safe_malloc(4 * d * sizeof(uint64_t));
    uint64_t *x = words, *y = words + d, *z = words + 2 * d, *r = words + 3 * d;
    for (uint64_t i = begin; i < end; i++)
        switch (job->group)
        {
        case LARGE_MUL:
            field_vec_get_element(x, a, i);
            if (job->b != NULL)
                field_vec_get_element(y, job->b, i);
            field_ext_mul(r, x, job->b != NULL ? y : job->s, d, a->w, a->mod);
            field_vec_set_element(out, i, r);
            break;
        case LARGE_FMA:
        case LARGE_FMA_INTERLEAVE:
            field_vec_get_element(x, a, i);
            field_vec_get_element(y, job->b, i);
            for (int h = 0; h < (job->group == LARGE_FMA ? 1 : 2); h++)
            {
                const FieldVector c = h ? job->c2 : job->c;
                if (c != NULL)
                    large_table_entry(z, c, i, d);
                field_ext_mul(r, y, c != NULL ? z : (h ? job->s2 : job->s), d, a->w, a->mod);
                field_ext_add(r, x, r, d, q);
                field_vec_set_element(out, job->group == LARGE_FMA ? i : 2 * i + (uint64_t)h, r);
            }
            break;
        case LARGE_LIFT:
            field_vec_get_element(x, a, i);
            field_vec_get_element(y, job->b, i);
            large_table_entry(z, job->c, i % job->period, d);
            field_ext_mul(r, y, z, d, a->w, a->mod);
            field_ext_add(y, x, r, d, q);
            field_vec_set_element(out, 2 * i, y);
            field_ext_sub(y, x, r, d, q);
            field_vec_set_element(out, 2 * i + 1, y);
            break;
        case LARGE_FOLD:
            field_vec_get_element(x, a, i + i / m * m);
            field_vec_get_element(y, a, i + i / m * m + m);
            field_ext_sub(y, y, x, d, q);
            field_ext_mul(r, y, job->s, d, a->w, a->mod);
            field_ext_add(r, x, r, d, q);
            field_vec_set_element(out, i, r);
            break;
        default: // LARGE_FOLD_TWISTED
            field_vec_get_element(x, a, 2 * i);
            field_vec_get_element(y, a, 2 * i + 1);
            large_table_entry(z, job->c, i % m, d);
            field_ext_mul(r, z, job->s + i / m * d, d, a->w, a->mod);
            r[0] = add_modq(r[0], (q + 1) / 2, q);
            field_ext_sub(x, x, y, d, q);
            field_ext_mul(z, x, r, d, a->w, a->mod);
            field_ext_add(z, z, y, d, q);
            field_vec_set_element(out, i, z);
            break;
        }
    free(words);
}

// Runs a job of extension products over n positions; `large` is what large_range
// does for it at the degrees its own range does not take.
static void run_products(FieldVecJob *job, uint64_t n, uint64_t large)
{
    assert(job->a->mod->q & 1);
    if (job->a->d > W16_MAX_D && large != LARGE_NONE)
    {
        job->range = large_range;
        job->group = large;
    }
    field_vec_run(job, n, W16_PRODUCT_GRAIN, W16_UNIT);
}

// --- sums, plane by plane -----------------------------------------------------

#define W16_PLANE_RANGE(NAME, KERNEL_CALL)                                                         \
    static void NAME##_range(const FieldVecJob *job, uint64_t begin, uint64_t end)                 \
    {                                                                                              \
        const uint64_t n = end - begin;                                                            \
        const Modulus mod = job->a->mod;                                                           \
        for (uint64_t j = 0; j < job->a->d; j++)                                                   \
        {                                                                                          \
            uint16_t *out = job->out->coeffs16[j] + begin;                                         \
            const uint16_t *a = job->a->coeffs16[j] + begin;                                       \
            KERNEL_CALL;                                                                           \
        }                                                                                          \
    }
W16_PLANE_RANGE(add, mod_eltwise_add_w16(out, a, job->b->coeffs16[j] + begin, n, mod))
W16_PLANE_RANGE(sub, mod_eltwise_sub_w16(out, a, job->b->coeffs16[j] + begin, n, mod))
W16_PLANE_RANGE(add_scalar, mod_eltwise_add_scalar_w16(out, a, job->s[j], n, mod))
W16_PLANE_RANGE(sub_scalar, mod_eltwise_sub_scalar_w16(out, a, job->s[j], n, mod))
W16_PLANE_RANGE(scalar_sub, mod_eltwise_scalar_sub_w16(out, job->s ? job->s[j] : 0, a, n, mod))

void field_vec_add_w16(FieldVector out, const FieldVector a, const FieldVector b)
{
    FieldVecJob job = {.range = add_range, .out = out, .a = a, .b = b};
    field_vec_run(&job, a->n, W16_ADD_GRAIN, W16_UNIT);
}

void field_vec_sub_w16(FieldVector out, const FieldVector a, const FieldVector b)
{
    FieldVecJob job = {.range = sub_range, .out = out, .a = a, .b = b};
    field_vec_run(&job, a->n, W16_ADD_GRAIN, W16_UNIT);
}

void field_vec_add_scalar_w16(FieldVector out, const FieldVector a, const uint64_t *s)
{
    FieldVecJob job = {.range = add_scalar_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->n, W16_ADD_GRAIN, W16_UNIT);
}

void field_vec_sub_scalar_w16(FieldVector out, const FieldVector a, const uint64_t *s)
{
    FieldVecJob job = {.range = sub_scalar_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->n, W16_ADD_GRAIN, W16_UNIT);
}

void field_vec_scalar_sub_w16(FieldVector out, const uint64_t *s, const FieldVector a)
{
    FieldVecJob job = {.range = scalar_sub_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->n, W16_ADD_GRAIN, W16_UNIT);
}

void field_vec_sum_w16(uint64_t *out, const FieldVector a)
{
    for (uint64_t j = 0; j < a->d; j++)
    {
        const uint16_t *plane = a->coeffs16[j];
        uint64_t total = 0;
        for (uint64_t i = 0; i < a->n;)
        {
            // 2^18 words below 2^14 fit a 32-bit sum.
            const uint64_t stop = a->n - i < (1u << 18) ? a->n : i + (1u << 18);
            uint32_t sum = 0;
            for (; i < stop; i++)
                sum += plane[i];
            total += sum;
        }
        out[j] = total % a->mod->q;
    }
}

// --- products -----------------------------------------------------------------

W16_INLINE void mul(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        W16 y[W16_MAX_D];
        load_element(x, a, i, live, d);
        load_element(y, b, i, live, d);
        w16_ext_mul(x, x, y, d, &F);
        store_element(out, i, live, x, d);
    });
}
W16_RANGE(mul)

void field_vec_mul_w16(FieldVector out, const FieldVector a, const FieldVector b)
{
    FieldVecJob job = {.range = mul_range, .out = out, .a = a, .b = b};
    run_products(&job, a->n, LARGE_MUL);
}

W16_INLINE void scale(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    W16Multiplier M;
    w16_multiplier(&M, job->s, d, job->a->w, job->a->mod);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        load_element(x, a, i, live, d);
        w16_ext_scale(x, NULL, x, &M, d, &F);
        store_element(out, i, live, x, d);
    });
}
W16_RANGE(scale)

void field_vec_scale_w16(FieldVector out, const FieldVector a, const uint64_t *s)
{
    FieldVecJob job = {.range = scale_range, .out = out, .a = a, .s = s};
    run_products(&job, a->n, LARGE_MUL);
}

W16_INLINE void fma_vector(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    W16_PLANES(c, job->c);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        W16 y[W16_MAX_D];
        W16 z[W16_MAX_D];
        load_element(x, a, i, live, d);
        load_element(y, b, i, live, d);
        load_element(z, c, i, live, d);
        w16_ext_mul(y, y, z, d, &F);
        add_element(x, x, y, d, F.q);
        store_element(out, i, live, x, d);
    });
}
W16_RANGE(fma_vector)

void field_vec_fma_w16(FieldVector out, const FieldVector a, const FieldVector b,
                       const FieldVector c)
{
    FieldVecJob job = {.range = fma_vector_range, .out = out, .a = a, .b = b, .c = c};
    run_products(&job, a->n, LARGE_FMA);
}

W16_INLINE void fma_scalar(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    W16Multiplier M;
    w16_multiplier(&M, job->s, d, job->a->w, job->a->mod);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        W16 y[W16_MAX_D];
        load_element(x, a, i, live, d);
        load_element(y, b, i, live, d);
        w16_ext_scale(x, x, y, &M, d, &F);
        store_element(out, i, live, x, d);
    });
}
W16_RANGE(fma_scalar)

void field_vec_fma_scalar_w16(FieldVector out, const FieldVector a, const FieldVector b,
                              const uint64_t *s)
{
    FieldVecJob job = {.range = fma_scalar_range, .out = out, .a = a, .b = b, .s = s};
    run_products(&job, a->n, LARGE_FMA);
}

// job->c is a table of prime-field scalars, one plane.
static void mul_plane_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_mul_w16(job->out->coeffs16[j] + begin, job->a->coeffs16[j] + begin,
                            job->c->coeffs16[0] + begin, end - begin, job->a->mod);
}

void field_vec_mul_plane_w16(FieldVector out, const FieldVector a, const FieldVector t)
{
    FieldVecJob job = {.range = mul_plane_range, .out = out, .a = a, .c = t};
    run_products(&job, a->n, LARGE_NONE);
}

W16_INLINE void fma_plane(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    const uint16_t *table = job->c->coeffs16[0];
    W16_FOR_EACH_WORD(i, live, begin, end, {
        const W16 t = w16_load(table + i, live);
        W16_EACH(d, uint64_t j = 0, j < d, j++, {
            const W16 product = w16_mul(w16_load(b[j] + i, live), t, &F);
            w16_store(out[j] + i, live, w16_add(w16_load(a[j] + i, live), product, F.q));
        });
    });
}
W16_RANGE(fma_plane)

void field_vec_fma_plane_w16(FieldVector out, const FieldVector a, const FieldVector b,
                             const FieldVector t)
{
    FieldVecJob job = {.range = fma_plane_range, .out = out, .a = a, .b = b, .c = t};
    run_products(&job, a->n, LARGE_FMA);
}

// --- products written as pairs --------------------------------------------------

// job->c and job->s are c_even and s_even, job->c2 and job->s2 c_odd and s_odd.
W16_INLINE void fma_interleave(const FieldVecJob *job, uint64_t begin, uint64_t end,
                               const uint64_t d)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    const FieldVector c[2] = {job->c, job->c2};
    const uint64_t *s[2] = {job->s, job->s2};
    W16Multiplier M[2];
    uint16_t *factor[2][W16_MAX_D];
    for (int h = 0; h < 2; h++)
    {
        if (c[h] != NULL)
            memcpy(factor[h], c[h]->coeffs16, d * sizeof(uint16_t *));
        else
            w16_multiplier(&M[h], s[h], d, job->a->w, job->a->mod);
    }
    const bool vector[2] = {c[0] != NULL, c[1] != NULL};
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        W16 y[W16_MAX_D];
        W16 r[2][W16_MAX_D];
        load_element(x, a, i, live, d);
        load_element(y, b, i, live, d);
        W16_EACH(2, int h = 0, h < 2, h++, {
            if (vector[h])
            {
                load_element(r[h], factor[h], i, live, d);
                w16_ext_mul(r[h], y, r[h], d, &F);
                add_element(r[h], x, r[h], d, F.q);
            }
            else
                w16_ext_scale(r[h], x, y, &M[h], d, &F);
        });
        W16_EACH(d, uint64_t j = 0, j < d, j++,
                 { w16_store_pairs(out[j] + 2 * i, live, r[0][j], r[1][j]); });
    });
}
W16_RANGE(fma_interleave)

void field_vec_fma_interleave_w16(FieldVector out, const FieldVector a, const FieldVector b,
                                  const FieldVector c_even, const uint64_t *s_even,
                                  const FieldVector c_odd, const uint64_t *s_odd)
{
    FieldVecJob job = {.range = fma_interleave_range,
                       .out = out,
                       .a = a,
                       .b = b,
                       .c = c_even,
                       .c2 = c_odd,
                       .s = s_even,
                       .s2 = s_odd};
    run_products(&job, a->n, LARGE_FMA_INTERLEAVE);
}

// job->c is the table: d planes, or one when `plane`. A periodic table is read at
// i mod period; its period is a whole number of words, so a word never straddles
// two repetitions.
W16_INLINE void lift(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d,
                     const bool plane)
{
    const W16Field F = w16_field(job->a->mod, job->a->w);
    const uint64_t wrap = job->period < job->a->n ? job->period - 1 : ~0ULL;
    uint16_t *table[W16_MAX_D];
    memcpy(table, job->c->coeffs16, (plane ? 1 : d) * sizeof(uint16_t *));
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_PLANES(b, job->b);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 x[W16_MAX_D];
        W16 y[W16_MAX_D];
        W16 t[W16_MAX_D];
        load_element(x, a, i, live, d);
        load_element(y, b, i, live, d);
        load_element(t, table, i & wrap, live, plane ? 1 : d);
        if (plane)
        {
            W16_EACH(d, uint64_t j = 0, j < d, j++, { y[j] = w16_mul(y[j], t[0], &F); });
        }
        else
            w16_ext_mul(y, y, t, d, &F);
        W16_EACH(d, uint64_t j = 0, j < d, j++, {
            w16_store_pairs(out[j] + 2 * i, live, w16_add(x[j], y[j], F.q),
                            w16_sub(x[j], y[j], F.q));
        });
    });
}
W16_INLINE void lift_by_elements(const FieldVecJob *job, uint64_t begin, uint64_t end,
                                 const uint64_t d)
{
    lift(job, begin, end, d, false);
}
W16_INLINE void lift_by_plane(const FieldVecJob *job, uint64_t begin, uint64_t end,
                              const uint64_t d)
{
    lift(job, begin, end, d, true);
}
W16_RANGE(lift_by_elements)
W16_RANGE(lift_by_plane)

void field_vec_lift_twisted_w16(FieldVector out, const FieldVector a, const FieldVector b,
                                const FieldVector t, uint64_t period)
{
    assert(period >= a->n || (period % W16_UNIT == 0 && (period & (period - 1)) == 0));
    FieldVecJob job = {.range = t->d < a->d ? lift_by_plane_range : lift_by_elements_range,
                       .out = out,
                       .a = a,
                       .b = b,
                       .c = t,
                       .period = period};
    run_products(&job, a->n, LARGE_LIFT);
}

// --- folds ------------------------------------------------------------------------

W16_INLINE void fold(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    W16Multiplier M;
    const W16Field F = fold_multiplier(&M, job->a, job->s, d);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 u[W16_MAX_D];
        W16 v[W16_MAX_D];
        W16_EACH(d, uint64_t j = 0, j < d, j++,
                 { w16_load_pairs(&u[j], &v[j], a[j] + 2 * i, live); });
        fold_word(u, u, v, &M, d, &F);
        store_element(out, i, live, u, d);
    });
}
W16_RANGE(fold)

// The pairs are job->window apart: a run of that many positions of `out` reads
// two consecutive runs of `a`.
W16_INLINE void fold_runs(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d)
{
    const uint64_t block = job->window;
    W16Multiplier M;
    const W16Field F = fold_multiplier(&M, job->a, job->s, d);
    W16_PLANES(out, job->out);
    W16_PLANES(a, job->a);
    for (uint64_t at = begin; at < end;)
    {
        const uint64_t run = at / block, stop = (run + 1) * block < end ? (run + 1) * block : end;
        const uint64_t lo = run * block; // position at of `out` reads a[lo + at]
        W16_FOR_EACH_WORD(i, live, at, stop, {
            W16 u[W16_MAX_D];
            W16 v[W16_MAX_D];
            load_element(u, a, lo + i, live, d);
            load_element(v, a, lo + i + block, live, d);
            fold_word(u, u, v, &M, d, &F);
            store_element(out, i, live, u, d);
        });
        at = stop;
    }
}
W16_RANGE(fold_runs)

void field_vec_fold_blocks_w16(FieldVector out, const FieldVector a, uint64_t block,
                               const uint64_t *r)
{
    FieldVecJob job = {.range = block == 1 ? fold_range : fold_runs_range,
                       .out = out,
                       .a = a,
                       .s = r,
                       .window = block};
    run_products(&job, a->n / 2, LARGE_FOLD);
}

// job->a is the word, job->c the table of m entries (d planes, or one when
// `plane`), and job->s holds one element per block of m outputs, d words each.
// An output is computed as v + (u - v) c, c = untwist r + 1/2, which is
// (u + v) / 2 + (u - v) untwist r with one product by a fixed element and one
// product.
W16_INLINE void fold_twisted(const FieldVecJob *job, uint64_t begin, uint64_t end, const uint64_t d,
                             const bool plane)
{
    const FieldVector word = job->a;
    const uint64_t m = job->window;
    const W16Field F = w16_field(word->mod, word->w);
    const W16 half = w16_set1((uint32_t)((word->mod->q + 1) / 2));
    uint16_t *table[W16_MAX_D];
    memcpy(table, job->c->coeffs16, (plane ? 1 : d) * sizeof(uint16_t *));
    W16_PLANES(out, job->out);
    W16_PLANES(a, word);
    for (uint64_t at = begin; at < end;)
    {
        const uint64_t block = at / m, first = block * m;
        const uint64_t stop = first + m < end ? first + m : end;
        W16Multiplier M;
        w16_multiplier(&M, job->s + block * d, d, word->w, word->mod);
        W16_FOR_EACH_WORD(i, live, at, stop, {
            W16 u[W16_MAX_D];
            W16 v[W16_MAX_D];
            W16 c[W16_MAX_D];
            load_element(c, table, i - first, live, plane ? 1 : d);
            if (plane)
            {
                const W16 t = c[0];
                W16_EACH(d, uint64_t j = 0, j < d, j++,
                         { c[j] = w16_scale_by(t, &M, j + d - 1, &F); });
            }
            else
                w16_ext_scale(c, NULL, c, &M, d, &F);
            c[0] = w16_add(c[0], half, F.q);
            W16_EACH(d, uint64_t j = 0, j < d, j++,
                     { w16_load_pairs(&u[j], &v[j], a[j] + 2 * i, live); });
            sub_element(u, u, v, d, F.q);
            w16_ext_mul(u, u, c, d, &F);
            add_element(u, u, v, d, F.q);
            store_element(out, i, live, u, d);
        });
        at = stop;
    }
}
W16_INLINE void fold_twisted_by_elements(const FieldVecJob *job, uint64_t begin, uint64_t end,
                                         const uint64_t d)
{
    fold_twisted(job, begin, end, d, false);
}
W16_INLINE void fold_twisted_by_plane(const FieldVecJob *job, uint64_t begin, uint64_t end,
                                      const uint64_t d)
{
    fold_twisted(job, begin, end, d, true);
}
W16_RANGE(fold_twisted_by_elements)
W16_RANGE(fold_twisted_by_plane)

void field_vec_fold_twisted_w16(FieldVector out, const FieldVector word, const FieldVector untwist,
                                const uint64_t *r, uint64_t blocks, bool in_order)
{
    const uint64_t m = untwist->n;
    if (m * blocks == 0)
        return;
    FieldVecJob job = {.range = untwist->d < word->d ? fold_twisted_by_plane_range
                                                     : fold_twisted_by_elements_range,
                       .out = out,
                       .a = word,
                       .c = untwist,
                       .s = r,
                       .window = m};
    if (in_order && word->d <= W16_MAX_D)
        job.range(&job, 0, m * blocks);
    else if (in_order)
    {
        job.group = LARGE_FOLD_TWISTED;
        large_range(&job, 0, m * blocks);
    }
    else
        run_products(&job, m * blocks, LARGE_FOLD_TWISTED);
}
