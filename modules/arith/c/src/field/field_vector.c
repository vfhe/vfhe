// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// Vectors of extension-field elements, stored as d coefficient planes.
//
// The plane layout is the whole point: with the coefficients of position j of
// every element contiguous, the arithmetic here is a fixed number of
// mod_eltwise_* calls -- the engine-tuned kernels -- over length-allocated_n
// runs, independent of how many elements the vector holds. The contract those
// planes satisfy is stated at the declaration in arith.h.
#include <arith.h>
#include <blake3.h>
#include <string.h>
#include "arith_internal.h"
#include "alloc.h"
#include "field_vector_job.h"
#include "field_vector_w16.h"
#include <crypto.h>

uint64_t field_vec_word_bytes(Modulus mod)
{
    return mod_word(mod->q) == MOD_WORD_16 ? sizeof(uint16_t) : sizeof(uint64_t);
}

uint64_t field_vec_padded_length(uint64_t n, Modulus mod)
{
    const uint64_t unit = 64 / field_vec_word_bytes(mod);
    return ((n + unit - 1) / unit) * unit;
}

// Plane j of a vector from element `at` on, whatever its words, for the moves
// that only copy bytes.
static inline uint8_t *plane_bytes(const FieldVector a, uint64_t j, uint64_t at)
{
    return field_vec_is_w16(a) ? (uint8_t *)(a->coeffs16[j] + at) : (uint8_t *)(a->coeffs[j] + at);
}
static inline uint64_t word_bytes(const FieldVector a)
{
    return field_vec_is_w16(a) ? sizeof(uint16_t) : sizeof(uint64_t);
}

// The words of a plane an operation covers: the padding too at 64 bits, where the
// kernels take whole SIMD vectors, and the n elements alone at 16 bits, whose
// vectors may be windows with another vector's elements right after them.
static inline uint64_t length_written(const FieldVector a)
{
    return field_vec_is_w16(a) ? a->n : a->allocated_n;
}

void field_vec_clear_padding(FieldVector a)
{
    if (a->allocated_n <= a->n)
        return;
    for (uint64_t j = 0; j < a->d; j++)
        memset(plane_bytes(a, j, a->n), 0, (a->allocated_n - a->n) * word_bytes(a));
}

// Positions [begin, end) of each operand of an elementwise kernel, as vectors
// of their own over `planes` (5 * d pointers): views[0..4] are out, a, b, c and
// c2, those that are NULL left unset.
static void field_vec_views(struct _FieldVector *views, uint64_t **planes, const FieldVecJob *job,
                            uint64_t begin, uint64_t end)
{
    const FieldVector operands[5] = {job->out, job->a, job->b, job->c, job->c2};
    for (uint64_t v = 0; v < 5; v++)
    {
        const FieldVector x = operands[v];
        if (x == NULL)
            continue;
        views[v] = *x;
        views[v].coeffs = planes + v * job->a->d;
        for (uint64_t j = 0; j < x->d; j++)
            views[v].coeffs[j] = x->coeffs[j] + begin;
        views[v].n = views[v].allocated_n = end - begin;
    }
}

// The plane pointers field_vec_views needs, from the stack up to
// FIELD_MAX_STACK_D.
#define FIELD_VEC_VIEW_PLANES(planes, d)                                                           \
    uint64_t *planes##_stack[5 * FIELD_MAX_STACK_D];                                               \
    uint64_t **planes = (d) <= FIELD_MAX_STACK_D                                                   \
                            ? planes##_stack                                                       \
                            : (uint64_t **)safe_malloc(5 * (d) * sizeof(uint64_t *))
#define FIELD_VEC_FREE_VIEW_PLANES(planes, d)                                                      \
    do                                                                                             \
    {                                                                                              \
        if ((d) > FIELD_MAX_STACK_D)                                                               \
            free(planes);                                                                          \
    } while (0)

static void field_vec_add_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_add(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin,
                        job->b->coeffs[j] + begin, end - begin, job->a->mod);
}

void field_vec_add(FieldVector out, const FieldVector a, const FieldVector b)
{
    if (field_vec_is_w16(out))
    {
        field_vec_add_w16(out, a, b);
        return;
    }
    FieldVecJob job = {.range = field_vec_add_range, .out = out, .a = a, .b = b};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

static void field_vec_sub_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_sub(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin,
                        job->b->coeffs[j] + begin, end - begin, job->a->mod);
}

void field_vec_sub(FieldVector out, const FieldVector a, const FieldVector b)
{
    if (field_vec_is_w16(out))
    {
        field_vec_sub_w16(out, a, b);
        return;
    }
    FieldVecJob job = {.range = field_vec_sub_range, .out = out, .a = a, .b = b};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

static void field_vec_neg_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_negate(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin, end - begin,
                           job->a->mod);
}

void field_vec_neg(FieldVector out, const FieldVector a)
{
    if (field_vec_is_w16(out))
    {
        field_vec_scalar_sub_w16(out, NULL, a);
        return;
    }
    FieldVecJob job = {.range = field_vec_neg_range, .out = out, .a = a};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

static void field_vec_add_scalar_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_add_scalar(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin, job->s[j],
                               end - begin, job->a->mod);
}

void field_vec_add_scalar(FieldVector out, const FieldVector a, const uint64_t *s)
{
    if (field_vec_is_w16(out))
    {
        field_vec_add_scalar_w16(out, a, s);
        return;
    }
    FieldVecJob job = {.range = field_vec_add_scalar_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

static void field_vec_sub_scalar_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_sub_scalar(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin, job->s[j],
                               end - begin, job->a->mod);
}

void field_vec_sub_scalar(FieldVector out, const FieldVector a, const uint64_t *s)
{
    if (field_vec_is_w16(out))
    {
        field_vec_sub_scalar_w16(out, a, s);
        return;
    }
    FieldVecJob job = {.range = field_vec_sub_scalar_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

// s - a = -(a - s): the eltwise layer has no reversed-operand kernel.
static void field_vec_scalar_sub_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
    {
        uint64_t *out = job->out->coeffs[j] + begin;
        mod_eltwise_sub_scalar(out, job->a->coeffs[j] + begin, job->s[j], end - begin, job->a->mod);
        mod_eltwise_negate(out, out, end - begin, job->a->mod);
    }
}

void field_vec_scalar_sub(FieldVector out, const uint64_t *s, const FieldVector a)
{
    if (field_vec_is_w16(out))
    {
        field_vec_scalar_sub_w16(out, s, a);
        return;
    }
    FieldVecJob job = {.range = field_vec_scalar_sub_range, .out = out, .a = a, .s = s};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

// The schoolbook product of two degree-(d-1) polynomials, one plane at a time,
// followed by the fold on x^d == w. Same shape as field_ext_mul, with each
// coefficient-times-coefficient replaced by a whole-plane kernel call.
//
// Done over the whole vector at once the 2d^2 + d - 1 passes would each sweep a
// (2d-1)-plane accumulator, so beyond the last private cache every pass reloads
// it from memory and the rate is set by bandwidth rather than by the kernels.
// The product is therefore tiled: the same passes run over FIELD_VEC_MUL_TILE
// elements at a time out of one scratch that stays resident, which holds the
// in-cache rate at any length. The tile is a multiple of the eltwise vector
// width and the planes are 64-byte aligned, so every tile meets the kernels'
// length and alignment preconditions -- including the last, since allocated_n
// is itself a whole number of vector widths.
#define FIELD_VEC_MUL_TILE 4096

static void field_vec_mul_generic(FieldVector out, const FieldVector a, const void *b_or_scalar,
                                  int b_is_vector)
{
    const uint64_t d = a->d, len = a->allocated_n;
    const uint64_t wide = 2 * d - 1;
    const uint64_t tile = len < FIELD_VEC_MUL_TILE ? len : FIELD_VEC_MUL_TILE;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(wide * tile * sizeof(uint64_t));

    for (uint64_t base = 0; base < len; base += tile)
    {
        const uint64_t run = len - base < tile ? len - base : tile;
        for (uint64_t k = 0; k < wide; k++)
            memset(scratch + k * tile, 0, run * sizeof(uint64_t));

        for (uint64_t i = 0; i < d; i++)
        {
            for (uint64_t j = 0; j < d; j++)
            {
                uint64_t *acc = scratch + (i + j) * tile;
                if (b_is_vector)
                {
                    const FieldVector b = (const FieldVector)b_or_scalar;
                    mod_eltwise_mul_addto(acc, a->coeffs[i] + base, b->coeffs[j] + base, run,
                                          a->mod);
                }
                else
                {
                    const uint64_t *s = (const uint64_t *)b_or_scalar;
                    mod_eltwise_fma(acc, a->coeffs[i] + base, s[j], run, a->mod);
                }
            }
        }

        for (uint64_t i = wide; i-- > d;)
            mod_eltwise_fma(scratch + (i - d) * tile, scratch + i * tile, a->w, run, a->mod);

        // Copied only now, so `out` may alias either input: this tile's inputs
        // are read before it is overwritten, and later tiles are untouched.
        for (uint64_t j = 0; j < d; j++)
            memcpy(out->coeffs[j] + base, scratch + j * tile, run * sizeof(uint64_t));
    }
    free(scratch);
}

static void field_vec_mul_whole(FieldVector out, const FieldVector a, const FieldVector b)
{
    if (field_fused_applies(a->mod, a->d, a->allocated_n))
    {
        field_fused_mul(out->coeffs, a->coeffs, b->coeffs, a->allocated_n, a->d, a->w, a->mod);
        return;
    }
    field_vec_mul_generic(out, a, (const void *)b, 1);
}

static void field_vec_scale_whole(FieldVector out, const FieldVector a, const uint64_t *s)
{
    if (field_fused_applies(a->mod, a->d, a->allocated_n))
    {
        field_fused_scale(out->coeffs, a->coeffs, s, a->allocated_n, a->d, a->w, a->mod);
        return;
    }
    field_vec_mul_generic(out, a, (const void *)s, 0);
}

// The products, and the fused multiply-adds below, split by positions: each
// chunk runs the whole-vector kernel on views of its positions.
static void field_vec_mul_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    struct _FieldVector v[5];
    FIELD_VEC_VIEW_PLANES(planes, job->a->d);
    field_vec_views(v, planes, job, begin, end);
    field_vec_mul_whole(&v[0], &v[1], &v[2]);
    FIELD_VEC_FREE_VIEW_PLANES(planes, job->a->d);
}

void field_vec_mul(FieldVector out, const FieldVector a, const FieldVector b)
{
    if (field_vec_is_w16(out))
    {
        field_vec_mul_w16(out, a, b);
        return;
    }
    FieldVecJob job = {.range = field_vec_mul_range, .out = out, .a = a, .b = b};
    if (field_vec_split(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN))
        field_vec_run_chunks(&job);
    else
        field_vec_mul_whole(out, a, b);
}

static void field_vec_scale_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    struct _FieldVector v[5];
    FIELD_VEC_VIEW_PLANES(planes, job->a->d);
    field_vec_views(v, planes, job, begin, end);
    field_vec_scale_whole(&v[0], &v[1], job->s);
    FIELD_VEC_FREE_VIEW_PLANES(planes, job->a->d);
}

void field_vec_scale(FieldVector out, const FieldVector a, const uint64_t *s)
{
    if (field_vec_is_w16(out))
    {
        field_vec_scale_w16(out, a, s);
        return;
    }
    FieldVecJob job = {.range = field_vec_scale_range, .out = out, .a = a, .s = s};
    if (field_vec_split(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN))
        field_vec_run_chunks(&job);
    else
        field_vec_scale_whole(out, a, s);
}

// out = a + b * c, in one pass where the fused kernel applies. Everywhere else
// it is the product into a scratch vector and then the add -- the same answer,
// and the allocation this exists to avoid.
static void field_vec_fma_generic(FieldVector out, const FieldVector a, const FieldVector b,
                                  const void *c_or_scalar, int c_is_vector)
{
    const uint64_t d = a->d, len = a->allocated_n;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(d * len * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)malloc(d * sizeof(uint64_t *));
    struct _FieldVector prod = *out;

    prod.coeffs = planes;
    for (uint64_t j = 0; j < d; j++)
        planes[j] = scratch + j * len;

    if (c_is_vector)
        field_vec_mul(&prod, b, (const FieldVector)c_or_scalar);
    else
        field_vec_scale(&prod, b, (const uint64_t *)c_or_scalar);
    field_vec_add(out, a, &prod);

    free(planes);
    free(scratch);
}

static void field_vec_fma_whole(FieldVector out, const FieldVector a, const FieldVector b,
                                const FieldVector c)
{
    if (field_fused_applies(a->mod, a->d, a->allocated_n))
    {
        field_fused_fma(out->coeffs, a->coeffs, b->coeffs, c->coeffs, a->allocated_n, a->d, a->w,
                        a->mod);
        return;
    }
    field_vec_fma_generic(out, a, b, (const void *)c, 1);
}

static void field_vec_fma_scalar_whole(FieldVector out, const FieldVector a, const FieldVector b,
                                       const uint64_t *s)
{
    if (field_fused_applies(a->mod, a->d, a->allocated_n))
    {
        field_fused_fma_scalar(out->coeffs, a->coeffs, b->coeffs, s, a->allocated_n, a->d, a->w,
                               a->mod);
        return;
    }
    field_vec_fma_generic(out, a, b, (const void *)s, 0);
}

static void field_vec_fma_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    struct _FieldVector v[5];
    FIELD_VEC_VIEW_PLANES(planes, job->a->d);
    field_vec_views(v, planes, job, begin, end);
    field_vec_fma_whole(&v[0], &v[1], &v[2], &v[3]);
    FIELD_VEC_FREE_VIEW_PLANES(planes, job->a->d);
}

void field_vec_fma(FieldVector out, const FieldVector a, const FieldVector b, const FieldVector c)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fma_w16(out, a, b, c);
        return;
    }
    FieldVecJob job = {.range = field_vec_fma_range, .out = out, .a = a, .b = b, .c = c};
    if (field_vec_split(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN))
        field_vec_run_chunks(&job);
    else
        field_vec_fma_whole(out, a, b, c);
}

static void field_vec_fma_scalar_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    struct _FieldVector v[5];
    FIELD_VEC_VIEW_PLANES(planes, job->a->d);
    field_vec_views(v, planes, job, begin, end);
    field_vec_fma_scalar_whole(&v[0], &v[1], &v[2], job->s);
    FIELD_VEC_FREE_VIEW_PLANES(planes, job->a->d);
}

void field_vec_fma_scalar(FieldVector out, const FieldVector a, const FieldVector b,
                          const uint64_t *s)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fma_scalar_w16(out, a, b, s);
        return;
    }
    FieldVecJob job = {.range = field_vec_fma_scalar_range, .out = out, .a = a, .b = b, .s = s};
    if (field_vec_split(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN))
        field_vec_run_chunks(&job);
    else
        field_vec_fma_scalar_whole(out, a, b, s);
}

// Scratch for the two halves `field_vec_fma_interleave` produces, sized to
// stay in a core's own cache between being written and being read back.
#define FMA_INTERLEAVE_SCRATCH_BYTES (256u * 1024u)

// The windows from `begin` up to `end` of field_vec_fma_interleave: job->c
// and job->s are c_even and s_even, job->c2 and job->s2 c_odd and s_odd.
static void field_vec_fma_interleave_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector out = job->out, a = job->a, b = job->b, c_even = job->c, c_odd = job->c2;
    const uint64_t *s_even = job->s, *s_odd = job->s2;
    const uint64_t d = a->d, n = a->n, padded = end, window = job->window;

    // One window's two halves, plus the operand views that read it.
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(2 * d * window * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)safe_malloc(6 * d * sizeof(uint64_t *));
    struct _FieldVector even = *a, odd = *a, av = *a, bv = *a, cev = *a, cov = *a;

    even.coeffs = planes;
    odd.coeffs = planes + d;
    av.coeffs = planes + 2 * d;
    bv.coeffs = planes + 3 * d;
    cev.coeffs = planes + 4 * d;
    cov.coeffs = planes + 5 * d;
    for (uint64_t j = 0; j < d; j++)
    {
        even.coeffs[j] = scratch + j * window;
        odd.coeffs[j] = scratch + (d + j) * window;
    }

    for (uint64_t start = begin; start < padded; start += window)
    {
        const uint64_t len = (padded - start < window) ? padded - start : window;
        for (uint64_t j = 0; j < d; j++)
        {
            av.coeffs[j] = a->coeffs[j] + start;
            bv.coeffs[j] = b->coeffs[j] + start;
            if (c_even != NULL)
                cev.coeffs[j] = c_even->coeffs[j] + start;
            if (c_odd != NULL)
                cov.coeffs[j] = c_odd->coeffs[j] + start;
        }
        even.n = odd.n = av.n = bv.n = cev.n = cov.n = len;
        even.allocated_n = odd.allocated_n = av.allocated_n = len;
        bv.allocated_n = cev.allocated_n = cov.allocated_n = len;

        if (c_even != NULL)
            field_vec_fma(&even, &av, &bv, &cev);
        else
            field_vec_fma_scalar(&even, &av, &bv, s_even);
        if (c_odd != NULL)
            field_vec_fma(&odd, &av, &bv, &cov);
        else
            field_vec_fma_scalar(&odd, &av, &bv, s_odd);

        // Only the elements the vector really holds are interleaved: `out` is
        // padded for 2n, which is not the same as two n-element paddings.
        if (start < n)
        {
            const uint64_t take = (n - start < len) ? n - start : len;
            for (uint64_t j = 0; j < d; j++)
                vec_interleave_u64(out->coeffs[j] + 2 * start, even.coeffs[j], odd.coeffs[j], take);
        }
    }

    free(planes);
    free(scratch);
}

// The window of a windowed kernel over `padded` positions keeping `planes`
// planes of d words a position in FMA_INTERLEAVE_SCRATCH_BYTES.
static uint64_t field_vec_scratch_window(uint64_t planes, uint64_t d, uint64_t padded)
{
    uint64_t window = FMA_INTERLEAVE_SCRATCH_BYTES / (planes * d * sizeof(uint64_t));
    window -= window % MOD_MIN_VECTOR_LEN;
    if (window < MOD_MIN_VECTOR_LEN)
        window = MOD_MIN_VECTOR_LEN;
    if (window > padded)
        window = padded;
    return window;
}

// Whether a plane of `out` shares memory with a plane of `in`. A fold
// written over its own word reads, at each window, pairs past the positions
// earlier windows wrote, so it is correct only one window after another.
static bool field_vec_planes_overlap(const FieldVector out, const FieldVector in)
{
    for (uint64_t i = 0; i < out->d; i++)
        for (uint64_t j = 0; j < in->d; j++)
        {
            const uint8_t *o = plane_bytes(out, i, 0), *w = plane_bytes(in, j, 0);
            if (o < plane_bytes(in, j, in->allocated_n) &&
                w < plane_bytes(out, i, out->allocated_n))
                return true;
        }
    return false;
}

// Windows are independent and each carries its own scratch, so the windowed
// kernels split by runs of whole windows.
static void field_vec_run_windows(FieldVecJob *job, uint64_t total)
{
    const uint64_t grain =
        job->window < FIELD_VEC_PRODUCT_GRAIN ? FIELD_VEC_PRODUCT_GRAIN : job->window;
    field_vec_run(job, total, grain, job->window);
}

void field_vec_fma_interleave(FieldVector out, const FieldVector a, const FieldVector b,
                              const FieldVector c_even, const uint64_t *s_even,
                              const FieldVector c_odd, const uint64_t *s_odd)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fma_interleave_w16(out, a, b, c_even, s_even, c_odd, s_odd);
        return;
    }
    const uint64_t padded = a->allocated_n;
    if (padded == 0)
        return;
    FieldVecJob job = {.range = field_vec_fma_interleave_range,
                       .out = out,
                       .a = a,
                       .b = b,
                       .c = c_even,
                       .c2 = c_odd,
                       .s = s_even,
                       .s2 = s_odd,
                       .window = field_vec_scratch_window(2, a->d, padded)};
    field_vec_run_windows(&job, padded);
}

// Product with a table of prime-field scalars, one per position: `t` holds a
// single plane (d == 1) over the same modulus, and out[i] = a[i] * t[i] is
// each of a's d planes scaled position-wise by it -- d eltwise passes, no
// cross-plane terms and no reduction by w, against the 2d^2 + d - 1 passes of
// the full product. `out` may alias `a`.
static void field_vec_mul_plane_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        mod_eltwise_mul(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin,
                        job->c->coeffs[0] + begin, end - begin, job->a->mod);
}

void field_vec_mul_plane(FieldVector out, const FieldVector a, const FieldVector t)
{
    if (field_vec_is_w16(out))
    {
        field_vec_mul_plane_w16(out, a, t);
        return;
    }
    FieldVecJob job = {.range = field_vec_mul_plane_range, .out = out, .a = a, .c = t};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN);
}

// out = a + b * t for the same kind of table. `out` may alias any operand:
// the product goes through one scratch plane.
static void field_vec_fma_plane_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const uint64_t len = end - begin;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(len * sizeof(uint64_t));
    for (uint64_t j = 0; j < job->a->d; j++)
    {
        mod_eltwise_mul(scratch, job->b->coeffs[j] + begin, job->c->coeffs[0] + begin, len,
                        job->a->mod);
        mod_eltwise_add(job->out->coeffs[j] + begin, job->a->coeffs[j] + begin, scratch, len,
                        job->a->mod);
    }
    free(scratch);
}

void field_vec_fma_plane(FieldVector out, const FieldVector a, const FieldVector b,
                         const FieldVector t)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fma_plane_w16(out, a, b, t);
        return;
    }
    FieldVecJob job = {.range = field_vec_fma_plane_range, .out = out, .a = a, .b = b, .c = t};
    field_vec_run(&job, a->allocated_n, FIELD_VEC_PRODUCT_GRAIN, MOD_MIN_VECTOR_LEN);
}

// A table is either d planes (an element per position) or one (a prime-field
// scalar per position); this picks the product for it.
static void mul_by_table(FieldVector out, const FieldVector a, const FieldVector t)
{
    if (t->d == 1 && a->d > 1)
        field_vec_mul_plane(out, a, t);
    else
        field_vec_mul(out, a, t);
}

// From `a`, `b` and a table `t`,
//
//     out[2i]     = a[i] + b[i] * t[i mod period]
//     out[2i + 1] = a[i] - b[i] * t[i mod period]
//
// The product is formed once per pair -- the two positions differ only by its
// sign -- and the pair is interleaved while still cached, so `out` is written
// once. A table shorter than `a` is read cyclically in place rather than tiled
// out to a's length. `t` is d planes or one.
//
// `period` is the table's length. Below a->n it must be a power of two and a
// whole number of eltwise vectors, so that the windows below never straddle a
// repetition; at or above a->n the table is read like `a` itself.
// The windows from `begin` up to `end` of field_vec_lift_twisted; job->c is
// the table.
static void field_vec_lift_twisted_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector out = job->out, a = job->a, b = job->b, t = job->c;
    const uint64_t d = a->d, n = a->n, padded = end, window = job->window, period = job->period;
    const int periodic = period < n;

    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(2 * d * window * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)safe_malloc(5 * d * sizeof(uint64_t *));
    struct _FieldVector prod = *a, odd = *a, av = *a, bv = *a, tv = *t;

    prod.coeffs = planes;
    odd.coeffs = planes + d;
    av.coeffs = planes + 2 * d;
    bv.coeffs = planes + 3 * d;
    tv.coeffs = planes + 4 * d;
    for (uint64_t j = 0; j < d; j++)
    {
        prod.coeffs[j] = scratch + j * window;
        odd.coeffs[j] = scratch + (d + j) * window;
    }

    for (uint64_t start = begin; start < padded; start += window)
    {
        const uint64_t len = (padded - start < window) ? padded - start : window;
        const uint64_t offset = periodic ? start % period : start;
        for (uint64_t j = 0; j < d; j++)
        {
            av.coeffs[j] = a->coeffs[j] + start;
            bv.coeffs[j] = b->coeffs[j] + start;
        }
        for (uint64_t j = 0; j < t->d; j++)
            tv.coeffs[j] = t->coeffs[j] + offset;
        prod.n = odd.n = av.n = bv.n = tv.n = len;
        prod.allocated_n = odd.allocated_n = av.allocated_n = len;
        bv.allocated_n = tv.allocated_n = len;

        mul_by_table(&prod, &bv, &tv);
        field_vec_sub(&odd, &av, &prod);
        field_vec_add(&prod, &av, &prod);

        if (start < n)
        {
            const uint64_t take = (n - start < len) ? n - start : len;
            for (uint64_t j = 0; j < d; j++)
                vec_interleave_u64(out->coeffs[j] + 2 * start, prod.coeffs[j], odd.coeffs[j], take);
        }
    }

    free(planes);
    free(scratch);
}

void field_vec_lift_twisted(FieldVector out, const FieldVector a, const FieldVector b,
                            const FieldVector t, uint64_t period)
{
    if (field_vec_is_w16(out))
    {
        field_vec_lift_twisted_w16(out, a, b, t, period);
        return;
    }
    const uint64_t padded = a->allocated_n;
    if (padded == 0)
        return;

    uint64_t window = field_vec_scratch_window(2, a->d, padded);
    if (period < a->n)
    {
        // A power of two no larger than the period, so that every window
        // start is a multiple of the window and every window lies inside one
        // repetition of the table.
        uint64_t pow2 = MOD_MIN_VECTOR_LEN;
        while (pow2 * 2 <= window)
            pow2 *= 2;
        window = pow2 < period ? pow2 : period;
    }
    FieldVecJob job = {.range = field_vec_lift_twisted_range,
                       .out = out,
                       .a = a,
                       .b = b,
                       .c = t,
                       .window = window,
                       .period = period};
    field_vec_run_windows(&job, padded);
}

// `word` read as adjacent pairs, folded with the table and one element r:
//
//     out[i] = (word[2i] + word[2i + 1]) / 2
//              + (word[2i] - word[2i + 1]) * untwist[i] * r
//
// computed as word[2i + 1] + (word[2i] - word[2i + 1]) * c[i] with
// c[i] = untwist[i] * r + 1/2: two products per pair. The passes run a
// window at a time so that the split's two halves and `c` stay cached instead
// of being streamed back from memory between each one.
//
// The windows from `begin` up to `end`; job->a is the word, job->c the table.
static void field_vec_fold_twisted_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector out = job->out, word = job->a, untwist = job->c;
    const uint64_t *r = job->s;
    const uint64_t d = word->d, padded = end, window = job->window;
    const uint64_t half = (word->mod->q + 1) / 2;

    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(3 * d * window * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)safe_malloc(6 * d * sizeof(uint64_t *));
    struct _FieldVector lo = *out, hi = *out, c = *out, pair = *word, t2i = *untwist, dst = *out;

    lo.coeffs = planes;
    hi.coeffs = planes + d;
    c.coeffs = planes + 2 * d;
    pair.coeffs = planes + 3 * d;
    t2i.coeffs = planes + 4 * d;
    dst.coeffs = planes + 5 * d;
    for (uint64_t j = 0; j < d; j++)
    {
        lo.coeffs[j] = scratch + j * window;
        hi.coeffs[j] = scratch + (d + j) * window;
        c.coeffs[j] = scratch + (2 * d + j) * window;
    }

    for (uint64_t start = begin; start < padded; start += window)
    {
        const uint64_t len = (padded - start < window) ? padded - start : window;
        // The result is padded to n and `word` to 2n, and those round
        // up differently, so the last window can ask for a few pairs past the
        // end of `word`. Those positions are padding of the result: the split
        // takes what is there and the rest is zeroed, which the arithmetic
        // carries through to the reduced zeros the padding has to hold.
        const uint64_t have = word->allocated_n / 2 - start;
        const uint64_t take = have < len ? have : len;

        for (uint64_t j = 0; j < d; j++)
        {
            dst.coeffs[j] = out->coeffs[j] + start;
            pair.coeffs[j] = word->coeffs[j] + 2 * start;
        }
        // The table is d planes, or one when it holds prime-field scalars;
        // either way it is read at this window's offset.
        for (uint64_t j = 0; j < untwist->d; j++)
            t2i.coeffs[j] = untwist->coeffs[j] + start;
        lo.n = hi.n = c.n = t2i.n = dst.n = len;
        lo.allocated_n = hi.allocated_n = c.allocated_n = len;
        t2i.allocated_n = dst.allocated_n = len;
        pair.n = pair.allocated_n = 2 * take;

        field_vec_split_even_odd(&lo, &hi, &pair);
        for (uint64_t j = 0; take < len && j < d; j++)
        {
            memset(lo.coeffs[j] + take, 0, (len - take) * sizeof(uint64_t));
            memset(hi.coeffs[j] + take, 0, (len - take) * sizeof(uint64_t));
        }

        // c = untwist * r + 1/2. A prime-field table scales each plane of
        // r by its one plane.
        if (t2i.d == 1 && d > 1)
            for (uint64_t j = 0; j < d; j++)
                mod_eltwise_scale(c.coeffs[j], t2i.coeffs[0], r[j], len, word->mod);
        else
            field_vec_scale(&c, &t2i, r);
        mod_eltwise_add_scalar(c.coeffs[0], c.coeffs[0], half, len, word->mod);

        field_vec_sub(&lo, &lo, &hi);
        field_vec_fma(&dst, &hi, &lo, &c);
    }

    free(planes);
    free(scratch);
}

void field_vec_fold_twisted(FieldVector out, const FieldVector word, const FieldVector untwist,
                            const uint64_t *r)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fold_twisted_w16(out, word, untwist, r, 1, field_vec_planes_overlap(out, word));
        return;
    }
    const uint64_t padded = out->allocated_n;
    if (padded == 0)
        return;
    FieldVecJob job = {.range = field_vec_fold_twisted_range,
                       .out = out,
                       .a = word,
                       .c = untwist,
                       .s = r,
                       .window = field_vec_scratch_window(3, word->d, padded)};
    if (field_vec_planes_overlap(out, word))
        field_vec_fold_twisted_range(&job, 0, padded);
    else
        field_vec_run_windows(&job, padded);
}

/* Each output element is computed as v + (u - v) * c with
   c = untwist[i] * r[b] + 1/2, which equals the header's
   (u + v) / 2 + (u - v) * untwist[i] * r[b] with two products per pair. The
   output is produced a window at a time: the window's pairs are split into
   u and v, c is built for its positions, and the result is written, all in a
   scratch buffer small enough to stay in cache. */
static void field_vec_fold_twisted_blocks_range(const FieldVecJob *job, uint64_t begin,
                                                uint64_t end)
{
    const FieldVector out = job->out, word = job->a, untwist = job->c, r = job->b;
    const uint64_t d = word->d, m = untwist->n, total = end, window = job->window;
    const uint64_t half = (word->mod->q + 1) / 2;

    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(3 * d * window * sizeof(uint64_t));
    // The vector kernels take 64-byte-aligned planes in whole groups of
    // MOD_MIN_VECTOR_LEN. When m is not a multiple of that, a run of the
    // table can start or end inside a group, and such a run is computed here
    // and copied into c.
    uint64_t *unaligned_run = NULL;
    if (m % MOD_MIN_VECTOR_LEN != 0)
        unaligned_run = (uint64_t *)safe_aligned_malloc(d * window * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)safe_malloc(7 * d * sizeof(uint64_t *));
    uint64_t *r_block = (uint64_t *)safe_malloc(d * sizeof(uint64_t));
    struct _FieldVector lo = *out, hi = *out, c = *out, pair = *word, dst = *out;
    struct _FieldVector run = *out, table = *untwist;

    lo.coeffs = planes;
    hi.coeffs = planes + d;
    c.coeffs = planes + 2 * d;
    pair.coeffs = planes + 3 * d;
    dst.coeffs = planes + 4 * d;
    run.coeffs = planes + 5 * d;
    table.coeffs = planes + 6 * d;
    for (uint64_t j = 0; j < d; j++)
    {
        lo.coeffs[j] = scratch + j * window;
        hi.coeffs[j] = scratch + (d + j) * window;
        c.coeffs[j] = scratch + (2 * d + j) * window;
    }

    for (uint64_t start = begin; start < total; start += window)
    {
        const uint64_t len = (total - start < window) ? total - start : window;
        const uint64_t padded_len = field_vec_padded_length(len, out->mod);
        for (uint64_t j = 0; j < d; j++)
        {
            dst.coeffs[j] = out->coeffs[j] + start;
            pair.coeffs[j] = word->coeffs[j] + 2 * start;
        }
        lo.n = hi.n = c.n = dst.n = len;
        lo.allocated_n = hi.allocated_n = c.allocated_n = dst.allocated_n = padded_len;
        pair.n = pair.allocated_n = 2 * len;
        field_vec_split_even_odd(&lo, &hi, &pair);
        // The kernels read the padding of a short last window: zeroed, it
        // holds values below q.
        if (padded_len > len)
            for (uint64_t j = 0; j < 3 * d; j++)
                memset(scratch + j * window + len, 0, (padded_len - len) * sizeof(uint64_t));

        /* c[t] = untwist[t mod m] * r[t / m] + 1/2 for the output positions
           t of the window. The window may cover parts of several blocks;
           the part of block b is the run of the table it covers, scaled by
           r[b] -- plane by plane when the table holds prime-field scalars. */
        for (uint64_t pos = start; pos < start + len;)
        {
            const uint64_t block = pos / m, offset = pos % m;
            const uint64_t take = (m - offset < start + len - pos) ? m - offset : start + len - pos;
            const bool aligned = offset % MOD_MIN_VECTOR_LEN == 0 &&
                                 (pos - start) % MOD_MIN_VECTOR_LEN == 0 &&
                                 take % MOD_MIN_VECTOR_LEN == 0;
            const uint64_t padded_take = field_vec_padded_length(take, out->mod);
            for (uint64_t j = 0; j < d; j++)
            {
                r_block[j] = r->coeffs[j][block];
                run.coeffs[j] = aligned ? c.coeffs[j] + (pos - start) : unaligned_run + j * window;
            }
            // Away from c, the run is scaled in place: a table over the prime
            // subfield sits in the last plane, which is the last one written.
            for (uint64_t j = 0; j < untwist->d; j++)
            {
                if (aligned)
                {
                    table.coeffs[j] = untwist->coeffs[j] + offset;
                    continue;
                }
                table.coeffs[j] = run.coeffs[untwist->d == d ? j : d - 1];
                memcpy(table.coeffs[j], untwist->coeffs[j] + offset, take * sizeof(uint64_t));
                memset(table.coeffs[j] + take, 0, (padded_take - take) * sizeof(uint64_t));
            }
            run.n = table.n = take;
            run.allocated_n = table.allocated_n = padded_take;
            if (untwist->d == 1 && d > 1)
                for (uint64_t j = 0; j < d; j++)
                    mod_eltwise_scale(run.coeffs[j], table.coeffs[0], r_block[j], take, word->mod);
            else
                field_vec_scale(&run, &table, r_block);
            if (!aligned)
                for (uint64_t j = 0; j < d; j++)
                    memcpy(c.coeffs[j] + (pos - start), run.coeffs[j], take * sizeof(uint64_t));
            pos += take;
        }
        mod_eltwise_add_scalar(c.coeffs[0], c.coeffs[0], half, len, word->mod);

        field_vec_sub(&lo, &lo, &hi);
        field_vec_fma(&dst, &hi, &lo, &c);
    }

    free(r_block);
    free(planes);
    free(unaligned_run);
    free(scratch);
}

void field_vec_fold_twisted_blocks(FieldVector out, const FieldVector word,
                                   const FieldVector untwist, const FieldVector r)
{
    const uint64_t d = word->d, total = untwist->n * r->n;
    assert(word->n == 2 * total && out->n == total && r->d == d);
    if (total == 0)
        return;
    if (field_vec_is_w16(out))
    {
        uint64_t *elements = (uint64_t *)safe_malloc(r->n * d * sizeof(uint64_t));
        field_vec_get_range(elements, r, 0, r->n);
        field_vec_fold_twisted_w16(out, word, untwist, elements, r->n,
                                   field_vec_planes_overlap(out, word));
        free(elements);
        return;
    }

    uint64_t window = FMA_INTERLEAVE_SCRATCH_BYTES / (3 * d * sizeof(uint64_t));
    window -= window % MOD_MIN_VECTOR_LEN;
    if (window < MOD_MIN_VECTOR_LEN)
        window = MOD_MIN_VECTOR_LEN;
    if (window > total)
        window = field_vec_padded_length(total, out->mod);
    FieldVecJob job = {.range = field_vec_fold_twisted_blocks_range,
                       .out = out,
                       .a = word,
                       .b = r,
                       .c = untwist,
                       .window = window};
    if (field_vec_planes_overlap(out, word))
        field_vec_fold_twisted_blocks_range(&job, 0, total);
    else
        field_vec_run_windows(&job, total);
}

void field_vec_sum(uint64_t *out, const FieldVector a)
{
    if (field_vec_is_w16(a))
    {
        field_vec_sum_w16(out, a);
        return;
    }
    for (uint64_t j = 0; j < a->d; j++)
    {
        const uint64_t q = a->mod->q;
        uint64_t acc = 0;
        for (uint64_t i = 0; i < a->n; i++)
            acc = add_modq(acc, a->coeffs[j][i], q);
        out[j] = acc;
    }
}

void field_vec_get_element(uint64_t *out, const FieldVector a, uint64_t index)
{
    if (field_vec_is_w16(a))
        for (uint64_t j = 0; j < a->d; j++)
            out[j] = a->coeffs16[j][index];
    else
        for (uint64_t j = 0; j < a->d; j++)
            out[j] = a->coeffs[j][index];
}

void field_vec_set_element(FieldVector out, uint64_t index, const uint64_t *value)
{
    if (field_vec_is_w16(out))
        for (uint64_t j = 0; j < out->d; j++)
            out->coeffs16[j][index] = (uint16_t)value[j];
    else
        for (uint64_t j = 0; j < out->d; j++)
            out->coeffs[j][index] = value[j];
}

void field_vec_set_range(FieldVector out, uint64_t start, const uint64_t *values, uint64_t count)
{
    const uint64_t d = out->d;
    for (uint64_t j = 0; field_vec_is_w16(out) && j < d; j++)
    {
        uint16_t *plane = out->coeffs16[j] + start;
        for (uint64_t i = 0; i < count; i++)
            plane[i] = (uint16_t)values[i * d + j];
    }
    for (uint64_t j = 0; !field_vec_is_w16(out) && j < d; j++)
    {
        uint64_t *plane = out->coeffs[j] + start;
        for (uint64_t i = 0; i < count; i++)
            plane[i] = values[i * d + j];
    }
}

void field_vec_get_range(uint64_t *out, const FieldVector a, uint64_t start, uint64_t count)
{
    const uint64_t d = a->d;
    for (uint64_t j = 0; field_vec_is_w16(a) && j < d; j++)
    {
        const uint16_t *plane = a->coeffs16[j] + start;
        for (uint64_t i = 0; i < count; i++)
            out[i * d + j] = plane[i];
    }
    for (uint64_t j = 0; !field_vec_is_w16(a) && j < d; j++)
    {
        const uint64_t *plane = a->coeffs[j] + start;
        for (uint64_t i = 0; i < count; i++)
            out[i * d + j] = plane[i];
    }
}

// Words a load writes and then reduces while they are in L1: 4 KiB.
#define FIELD_VEC_LOAD_BLOCK 512

// Bit field `shift`, `shift + log2(mask + 1)` of v_i = low[i] + 2^64 high[i]
// (high may be NULL, for zero), into out[i] for i < count. One loop per case,
// so none of them branches per element.
static void field_vec_bit_fields(uint64_t *out, const uint64_t *low, const uint64_t *high,
                                 uint64_t count, uint64_t shift, uint64_t mask)
{
    if (!high || shift == 0)
        for (uint64_t i = 0; i < count; i++)
            out[i] = (low[i] >> shift) & mask;
    else if (shift >= 64)
        for (uint64_t i = 0; i < count; i++)
            out[i] = (high[i] >> (shift - 64)) & mask;
    else
        for (uint64_t i = 0; i < count; i++)
            out[i] = ((low[i] >> shift) | (high[i] << (64 - shift))) & mask;
}

// words[i] = (bit field of v_i, as in field_vec_bit_fields) mod q, for
// i < count. Each block is written, then reduced while it is in L1; no
// reduction is needed when mask < q. The reductions run on 64-byte aligned
// words only, which the eltwise kernels need: the words before the first
// boundary, fewer than eight, are reduced one at a time.
static void field_vec_load_words(uint64_t *words, const uint64_t *low, const uint64_t *high,
                                 uint64_t count, uint64_t shift, uint64_t mask, Modulus mod)
{
    const bool reduce = mask >= mod->q;
    uint64_t head = (8 - ((uintptr_t)words / sizeof(uint64_t)) % 8) % 8;
    if (head > count)
        head = count;
    field_vec_bit_fields(words, low, high, head, shift, mask);
    if (reduce)
        for (uint64_t i = 0; i < head; i++)
            words[i] = modq(words[i], mod);
    for (uint64_t b = head; b < count; b += FIELD_VEC_LOAD_BLOCK)
    {
        const uint64_t n = count - b < FIELD_VEC_LOAD_BLOCK ? count - b : FIELD_VEC_LOAD_BLOCK;
        field_vec_bit_fields(words + b, low + b, high ? high + b : NULL, n, shift, mask);
        if (reduce)
            mod_eltwise_reduce(words + b, words + b, n, mod);
    }
}

// The same into 16-bit words: each block is written to a 64-bit scratch block
// and brought to 16 bits while it is in L1.
static void field_vec_load_words_w16(uint16_t *words, const uint64_t *low, const uint64_t *high,
                                     uint64_t count, uint64_t shift, uint64_t mask, Modulus mod)
{
    uint64_t scratch[FIELD_VEC_LOAD_BLOCK];
    const bool whole = shift == 0 && mask == ~0ULL; // the words of `low` as they are
    for (uint64_t b = 0; b < count; b += FIELD_VEC_LOAD_BLOCK)
    {
        const uint64_t n = count - b < FIELD_VEC_LOAD_BLOCK ? count - b : FIELD_VEC_LOAD_BLOCK;
        const uint64_t *values = whole ? low + b : scratch;
        if (!whole)
            field_vec_bit_fields(scratch, low + b, high ? high + b : NULL, n, shift, mask);
        if (mask >= mod->q)
            mod_eltwise_reduce_w16_from_u64(words + b, values, n, mod);
        else
            vec_narrow_u16_from_u64(words + b, values, n);
    }
}

// Positions [begin, end) of a load into plane job->window: the positions are
// counted from job->group, the 64-byte aligned position at or below the first
// one written, and the values start at job->element_step, the first position
// written. job->s and job->s2 are `low` and `high`, job->window_step the shift
// and job->period the mask. A load into plane 0 zeroes the other planes.
static void field_vec_load_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const uint64_t first = job->element_step;
    if (begin < first)
        begin = first;
    if (begin >= end)
        return;
    const uint64_t at = job->group + begin, from = begin - first, count = end - begin;
    const uint64_t *low = job->s + from, *high = job->s2 ? job->s2 + from : NULL;
    if (field_vec_is_w16(job->out))
        field_vec_load_words_w16(job->out->coeffs16[job->window] + at, low, high, count,
                                 job->window_step, job->period, job->out->mod);
    else
        field_vec_load_words(job->out->coeffs[job->window] + at, low, high, count, job->window_step,
                             job->period, job->out->mod);
    if (job->window == 0)
        for (uint64_t j = 1; j < job->out->d; j++)
            memset(plane_bytes(job->out, j, at), 0, count * word_bytes(job->out));
}

// Loads `count` values into plane j from position `start`, split across
// threads at positions that are 64-byte aligned in the plane.
static void field_vec_load(FieldVector out, uint64_t j, uint64_t start, const uint64_t *low,
                           const uint64_t *high, uint64_t count, uint64_t shift, uint64_t mask)
{
    const uint64_t skew = start % MOD_MIN_VECTOR_LEN;
    FieldVecJob job = {.range = field_vec_load_range,
                       .out = out,
                       .s = low,
                       .s2 = high,
                       .group = start - skew,
                       .element_step = skew,
                       .window = j,
                       .window_step = shift,
                       .period = mask};
    field_vec_run(&job, skew + count, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
}

void field_vec_set_uint64(FieldVector out, uint64_t start, const uint64_t *low,
                          const uint64_t *high, uint64_t count, uint32_t shift, uint32_t width)
{
    assert(start + count <= out->n && shift < (high ? 128u : 64u) && width >= 1 && width <= 64);
    field_vec_load(out, 0, start, low, high, count, shift,
                   width == 64 ? ~0ULL : (1ULL << width) - 1);
}

void field_vec_set_coefficient(FieldVector out, uint64_t j, uint64_t start, const uint64_t *values,
                               uint64_t count)
{
    assert(j < out->d && start + count <= out->n);
    field_vec_load(out, j, start, values, NULL, count, 0, ~0ULL);
}

// Positions [begin, end) of field_vec_get_uint64: plane 0 copied to
// job->words, and job->bytes[begin / job->window] set when a higher plane is
// nonzero there.
static void field_vec_get_uint64_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector a = job->a;
    uint64_t any = 0;
    if (field_vec_is_w16(a))
    {
        for (uint64_t j = 1; j < a->d; j++)
        {
            const uint16_t *plane = a->coeffs16[j];
            for (uint64_t i = begin; i < end; i++)
                any |= plane[i];
        }
        job->bytes[begin / job->window] = any != 0;
        vec_widen_u64_from_u16(job->words + begin, a->coeffs16[0] + begin, end - begin);
        return;
    }
    for (uint64_t j = 1; j < a->d; j++)
    {
        const uint64_t *plane = a->coeffs[j];
        for (uint64_t i = begin; i < end; i++)
            any |= plane[i];
    }
    job->bytes[begin / job->window] = any != 0;
    memcpy(job->words + begin, a->coeffs[0] + begin, (end - begin) * sizeof(uint64_t));
}

bool field_vec_get_uint64(uint64_t *out, const FieldVector a)
{
    FieldVecJob job = {.range = field_vec_get_uint64_range, .a = a, .words = out};
    uint8_t nonzero = 0;
    if (!field_vec_split(&job, a->n, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN))
    {
        job.window = a->n ? a->n : 1;
        job.bytes = &nonzero;
        job.range(&job, 0, a->n);
        return !nonzero;
    }
    job.window = job.chunks.length;
    job.bytes = (uint8_t *)safe_malloc(job.chunks.count);
    field_vec_run_chunks(&job);
    for (uint64_t c = 0; c < job.chunks.count; c++)
        nonzero |= job.bytes[c];
    free(job.bytes);
    return !nonzero;
}

void field_vec_copy(FieldVector out, const FieldVector a)
{
    for (uint64_t j = 0; j < a->d; j++)
        memcpy(plane_bytes(out, j, 0), plane_bytes(a, j, 0), length_written(a) * word_bytes(a));
}

void field_vec_split_even_odd(FieldVector even, FieldVector odd, const FieldVector a)
{
    const uint64_t half = a->n / 2;
    if (field_vec_is_w16(a))
    {
        for (uint64_t j = 0; j < a->d; j++)
            vec_split_pairs_u16(even->coeffs16[j], odd->coeffs16[j], a->coeffs16[j], half);
        return;
    }
    for (uint64_t j = 0; j < a->d; j++)
    {
        const uint64_t *plane = a->coeffs[j];
        for (uint64_t i = 0; i < half; i++)
        {
            even->coeffs[j][i] = plane[2 * i];
            odd->coeffs[j][i] = plane[2 * i + 1];
        }
    }
}

void field_vec_interleave(FieldVector out, const FieldVector even, const FieldVector odd)
{
    for (uint64_t j = 0; j < out->d; j++)
        if (field_vec_is_w16(out))
            vec_interleave_u16(out->coeffs16[j], even->coeffs16[j], odd->coeffs16[j], even->n);
        else
            vec_interleave_u64(out->coeffs[j], even->coeffs[j], odd->coeffs[j], even->n);
}

void field_vec_concat(FieldVector out, const FieldVector *parts, uint64_t count)
{
    uint64_t at = 0;
    for (uint64_t p = 0; p < count; p++)
    {
        for (uint64_t j = 0; j < out->d; j++)
            memcpy(plane_bytes(out, j, at), plane_bytes(parts[p], j, 0),
                   parts[p]->n * word_bytes(out));
        at += parts[p]->n;
    }
}

bool field_vec_gather(FieldVector out, const FieldVector a, const uint64_t *indices, uint64_t count)
{
    // Checked here rather than by the caller: a gather is one pass over the
    // indices and so is validating them, but a caller outside C pays a call
    // per index, which at a message-sized gather costs many times the gather.
    // A pass of its own, before anything is written, so a rejected gather
    // leaves `out` untouched and the bound is tested once per index and not
    // once per plane.
    for (uint64_t i = 0; i < count; i++)
        if (indices[i] >= a->n)
            return false;
    for (uint64_t j = 0; j < a->d; j++)
        if (field_vec_is_w16(a))
            for (uint64_t i = 0; i < count; i++)
                out->coeffs16[j][i] = a->coeffs16[j][indices[i]];
        else
            for (uint64_t i = 0; i < count; i++)
                out->coeffs[j][i] = a->coeffs[j][indices[i]];
    return true;
}

static void field_vec_reindex_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    for (uint64_t j = 0; j < job->a->d; j++)
        if (field_vec_is_w16(job->a))
            vec_reindex_u16(job->out->coeffs16[j], job->a->coeffs16[j], job->reindex, begin, end);
        else
            vec_reindex_u64(job->out->coeffs[j], job->a->coeffs[j], job->reindex, begin, end);
}

bool field_vec_reindex(FieldVector out, const FieldVector a, const int64_t *bits, uint64_t count,
                       uint64_t offset)
{
    if (!vec_reindex_valid(bits, count, offset, a->n))
        return false;
    VecReindex *plan = (VecReindex *)safe_malloc(sizeof(VecReindex));
    vec_reindex_plan(plan, bits, count, offset);
    FieldVecJob job = {.range = field_vec_reindex_range, .out = out, .a = a, .reindex = plan};
    field_vec_run(&job, 1ULL << count, FIELD_VEC_ADD_GRAIN, MOD_MIN_VECTOR_LEN);
    free(plan);
    return true;
}

// Deinterleave into two scratch vectors of out's shape, then three whole-plane
// operations: one allocation and no Python-visible intermediates. The scratch
// planes are `half` words each, a multiple of the eltwise vector width, so each
// stays 64-byte aligned inside the one block.
void field_vec_fold(FieldVector out, const FieldVector a, const uint64_t *r)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fold_blocks_w16(out, a, 1, r);
        return;
    }
    const uint64_t d = a->d, half = out->allocated_n;
    // Pairs that exist in a's allocation; the rest of out's padding stays zero.
    const uint64_t pairs = a->allocated_n / 2 < half ? a->allocated_n / 2 : half;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(2 * d * half * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)malloc(2 * d * sizeof(uint64_t *));
    struct _FieldVector even = *out, odd = *out;

    memset(scratch, 0, 2 * d * half * sizeof(uint64_t));
    even.coeffs = planes;
    odd.coeffs = planes + d;
    for (uint64_t j = 0; j < d; j++)
    {
        even.coeffs[j] = scratch + (2 * j) * half;
        odd.coeffs[j] = scratch + (2 * j + 1) * half;
        for (uint64_t i = 0; i < pairs; i++)
        {
            even.coeffs[j][i] = a->coeffs[j][2 * i];
            odd.coeffs[j][i] = a->coeffs[j][2 * i + 1];
        }
    }

    field_vec_sub(&odd, &odd, &even);
    field_vec_scale(&odd, &odd, r);
    field_vec_add(out, &even, &odd);

    free(planes);
    free(scratch);
}

// The runs of `block` elements that alternate between the two outputs: `lo`
// collects runs 0, 2, 4, ... and `hi` runs 1, 3, 5, .... With block == 1 that
// is field_vec_split_even_odd, which is what runs for it.
void field_vec_split_blocks(FieldVector lo, FieldVector hi, const FieldVector a, uint64_t block)
{
    if (block == 1)
    {
        field_vec_split_even_odd(lo, hi, a);
        return;
    }
    const uint64_t bytes = block * word_bytes(a);
    for (uint64_t j = 0; j < a->d; j++)
        for (uint64_t c = 0, at = 0; at + 2 * block <= a->n; c++, at += 2 * block)
        {
            memcpy(plane_bytes(lo, j, c * block), plane_bytes(a, j, at), bytes);
            memcpy(plane_bytes(hi, j, c * block), plane_bytes(a, j, at + block), bytes);
        }
}

// field_vec_fold over pairs `block` apart rather than adjacent: out[i] is
// lo[i] + r * (hi[i] - lo[i]) on the split field_vec_split_blocks makes, which
// is the interpolation binding the variable that `block` indexes.
//
// Three whole-plane passes either way; what `block` decides is whether the two
// operands have to be gathered first. At block == a->n / 2 -- the last variable
// of a multilinear table -- the halves are already contiguous, so they are used
// where they lie and the only allocation is the one temporary the passes need.
void field_vec_fold_blocks(FieldVector out, const FieldVector a, uint64_t block, const uint64_t *r)
{
    if (field_vec_is_w16(out))
    {
        field_vec_fold_blocks_w16(out, a, block, r);
        return;
    }
    if (block == 1)
    {
        field_vec_fold(out, a, r);
        return;
    }

    const uint64_t d = a->d, half = out->allocated_n;
    // The halves are contiguous runs of `half` words only when nothing was
    // rounded up to reach it; otherwise they are gathered like any other block.
    const int in_place = (block == a->n / 2) && (block == half);
    const uint64_t planes_held = in_place ? 1 : 3;
    uint64_t *scratch = (uint64_t *)safe_aligned_malloc(planes_held * d * half * sizeof(uint64_t));
    uint64_t **planes = (uint64_t **)malloc(3 * d * sizeof(uint64_t *));
    struct _FieldVector lo = *out, hi = *out, acc = *out;

    memset(scratch, 0, planes_held * d * half * sizeof(uint64_t));
    lo.coeffs = planes;
    hi.coeffs = planes + d;
    acc.coeffs = planes + 2 * d;
    for (uint64_t j = 0; j < d; j++)
        acc.coeffs[j] = scratch + j * half;

    if (in_place)
    {
        for (uint64_t j = 0; j < d; j++)
        {
            lo.coeffs[j] = a->coeffs[j];
            hi.coeffs[j] = a->coeffs[j] + block;
        }
    }
    else
    {
        for (uint64_t j = 0; j < d; j++)
        {
            lo.coeffs[j] = scratch + (d + j) * half;
            hi.coeffs[j] = scratch + (2 * d + j) * half;
        }
        field_vec_split_blocks(&lo, &hi, a, block);
    }

    field_vec_sub(&acc, &hi, &lo);
    field_vec_scale(&acc, &acc, r);
    field_vec_add(out, &lo, &acc);

    free(planes);
    free(scratch);
}

int field_vec_is_equal(const FieldVector a, const FieldVector b)
{
    if (a->n != b->n || a->d != b->d)
        return 0;
    for (uint64_t j = 0; j < a->d; j++)
    {
        if (memcmp(plane_bytes(a, j, 0), plane_bytes(b, j, 0), a->n * word_bytes(a)) != 0)
            return 0;
    }
    return 1;
}

// A window of `length` elements from `start`, as a vector in its own right:
// the planes are the parent's, offset. Both bounds are multiples of
// MOD_MIN_VECTOR_LEN, so every plane stays 64-byte aligned and the eltwise
// kernels keep their no-tail contract.
static struct _FieldVector field_vec_window(const FieldVector v, uint64_t start, uint64_t length,
                                            void *planes)
{
    struct _FieldVector window = *v;
    if (field_vec_is_w16(v))
    {
        window.coeffs16 = (uint16_t **)planes;
        for (uint64_t j = 0; j < v->d; j++)
            window.coeffs16[j] = v->coeffs16[j] + start;
    }
    else
    {
        window.coeffs = (uint64_t **)planes;
        for (uint64_t j = 0; j < v->d; j++)
            window.coeffs[j] = v->coeffs[j] + start;
    }
    window.n = length;
    window.allocated_n = length;
    return window;
}

// A vector of `length` elements over v's field whose planes are consecutive runs
// of `block`, d * length words of v's width; `planes` holds its d pointers.
static struct _FieldVector field_vec_over_block(const FieldVector v, uint64_t length, void *planes,
                                                void *block)
{
    struct _FieldVector over = *v;
    if (field_vec_is_w16(v))
    {
        over.coeffs16 = (uint16_t **)planes;
        for (uint64_t j = 0; j < v->d; j++)
            over.coeffs16[j] = (uint16_t *)block + j * length;
    }
    else
    {
        over.coeffs = (uint64_t **)planes;
        for (uint64_t j = 0; j < v->d; j++)
            over.coeffs[j] = (uint64_t *)block + j * length;
    }
    over.n = over.allocated_n = length;
    return over;
}

// Montgomery's trick an element at a time: prefix products, one inversion of
// the last, then a reverse sweep peeling each factor back off. 3(n-1)
// multiplications and one inversion, all on single elements.
static int field_vec_inv_serial(FieldVector out, const FieldVector a)
{
    const uint64_t d = a->d, n = a->n;
    if (n == 0)
        return 1;

    // Prefix products, one inversion of the last, then a reverse sweep peeling
    // each factor back off: 3(n-1) multiplications and one inversion.
    uint64_t *prefix = (uint64_t *)malloc(n * d * sizeof(uint64_t));
    uint64_t *element = (uint64_t *)malloc(d * sizeof(uint64_t));
    uint64_t *running = (uint64_t *)malloc(d * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)malloc(d * sizeof(uint64_t));

    field_vec_get_element(prefix, a, 0);
    for (uint64_t i = 1; i < n; i++)
    {
        field_vec_get_element(element, a, i);
        field_ext_mul(prefix + i * d, prefix + (i - 1) * d, element, d, a->w, a->mod);
    }

    int status = field_ext_inv(running, prefix + (n - 1) * d, d, a->w, a->mod);
    if (status)
    {
        for (uint64_t i = n; i-- > 1;)
        {
            // Read a[i] before writing out[i]: the two may be the same vector.
            field_vec_get_element(element, a, i);
            field_ext_mul(tmp, running, prefix + (i - 1) * d, d, a->w, a->mod);
            field_vec_set_element(out, i, tmp);
            field_ext_mul(running, running, element, d, a->w, a->mod);
        }
        field_vec_set_element(out, 0, running);
    }

    free(prefix);
    free(element);
    free(running);
    free(tmp);
    return status;
}

// Rows the inversion cuts a vector into. Montgomery's trick is a serial chain:
// each prefix product needs the one before it. Cut the vector into rows of
// `width` elements and every column is a chain of its own, so a step of either
// sweep is a whole-vector multiply over a run of a row, and a chain is only as
// long as there are rows. The column totals, one row of them, are inverted by
// the same function, so the part left to the single-element trick shrinks by
// this factor at every level.
#define FIELD_VEC_INV_ROWS 256

// The two sweeps of field_vec_inv over a range of columns: `a` read as `rows`
// rows of `width` elements, `prefix` the prefix products of those rows.
typedef struct FieldVecInvSweep
{
    FieldVector out, a, prefix;
    uint64_t rows, width;
    VecChunks chunks;
    void (*columns)(const struct FieldVecInvSweep *sweep, uint64_t c0, uint64_t c1);
} FieldVecInvSweep;

// Prefix row t over columns [c0, c1) is the product of rows 0..t of `a`.
static void field_vec_inv_forward(const FieldVecInvSweep *sweep, uint64_t c0, uint64_t c1)
{
    const FieldVector a = sweep->a, prefix = sweep->prefix;
    const uint64_t d = a->d, width = sweep->width, length = c1 - c0;
    uint64_t **planes = (uint64_t **)safe_malloc(3 * d * sizeof(uint64_t *));
    struct _FieldVector to = field_vec_window(prefix, c0, length, planes);
    struct _FieldVector row = field_vec_window(a, c0, length, planes + d);
    field_vec_copy(&to, &row);
    for (uint64_t t = 1; t < sweep->rows; t++)
    {
        struct _FieldVector from = field_vec_window(prefix, (t - 1) * width + c0, length, planes);
        to = field_vec_window(prefix, t * width + c0, length, planes + d);
        row = field_vec_window(a, t * width + c0, length, planes + 2 * d);
        field_vec_mul(&to, &from, &row);
    }
    free(planes);
}

// Over columns [c0, c1), starting from the inverses of the column totals in
// the last prefix row: for t from the last row down to 1, out row t is the
// running inverse times prefix row t - 1, and the running inverse then absorbs
// row t of `a`. Out row 0 is what is left. Row t of `a` is read before out row
// t is written, so `out` may be `a`.
static void field_vec_inv_backward(const FieldVecInvSweep *sweep, uint64_t c0, uint64_t c1)
{
    const FieldVector a = sweep->a, prefix = sweep->prefix, out = sweep->out;
    const uint64_t d = a->d, width = sweep->width, length = c1 - c0, rows = sweep->rows;
    uint64_t **planes = (uint64_t **)safe_malloc(5 * d * sizeof(uint64_t *));
    const uint64_t half = d * length * word_bytes(a);
    uint8_t *block = (uint8_t *)safe_aligned_malloc(2 * half);
    struct _FieldVector running = field_vec_over_block(a, length, planes, block);
    struct _FieldVector next = field_vec_over_block(a, length, planes + d, block + half);
    struct _FieldVector totals =
        field_vec_window(prefix, (rows - 1) * width + c0, length, planes + 2 * d);
    field_vec_copy(&running, &totals);
    for (uint64_t t = rows; t-- > 1;)
    {
        struct _FieldVector below =
            field_vec_window(prefix, (t - 1) * width + c0, length, planes + 2 * d);
        struct _FieldVector row = field_vec_window(a, t * width + c0, length, planes + 3 * d);
        struct _FieldVector dest = field_vec_window(out, t * width + c0, length, planes + 4 * d);
        field_vec_mul(&next, &running, &row);
        field_vec_mul(&dest, &running, &below);
        struct _FieldVector spare = running;
        running = next;
        next = spare;
    }
    struct _FieldVector first = field_vec_window(out, c0, length, planes + 2 * d);
    field_vec_copy(&first, &running);
    free(block);
    free(planes);
}

static void field_vec_inv_chunk(void *ctx, uint64_t chunk)
{
    const FieldVecInvSweep *sweep = (const FieldVecInvSweep *)ctx;
    sweep->columns(sweep, vec_chunk_begin(&sweep->chunks, chunk),
                   vec_chunk_end(&sweep->chunks, chunk));
}

// sweep->columns over every column, split across threads when they are
// allowed. A column costs a product or two per row.
static void field_vec_inv_sweep(FieldVecInvSweep *sweep)
{
    uint64_t grain = FIELD_VEC_PRODUCT_GRAIN / sweep->rows;
    if (vec_chunks_plan(&sweep->chunks, sweep->width, grain, MOD_MIN_VECTOR_LEN))
        vfhe_parallel_for(sweep->chunks.count, 0, field_vec_inv_chunk, sweep);
    else
        sweep->columns(sweep, 0, sweep->width);
}

int field_vec_inv(FieldVector out, const FieldVector a)
{
    const uint64_t d = a->d, n = a->n;
    if (n == 0)
        return 1;

    // Rows must be a whole number of SIMD vectors for the windows to be
    // aligned; below one row's worth there is nothing to parallelise anyway.
    const uint64_t width = (n / FIELD_VEC_INV_ROWS) & ~(uint64_t)(MOD_MIN_VECTOR_LEN - 1);
    if (width == 0)
        return field_vec_inv_serial(out, a);
    const uint64_t rows = n / width, body = rows * width;

    void *prefix_block = safe_aligned_malloc(d * body * word_bytes(a));
    uint64_t **planes = (uint64_t **)safe_malloc(4 * d * sizeof(uint64_t *));
    struct _FieldVector prefix = field_vec_over_block(a, body, planes, prefix_block);

    FieldVecInvSweep sweep = {.out = out,
                              .a = a,
                              .prefix = &prefix,
                              .rows = rows,
                              .width = width,
                              .columns = field_vec_inv_forward};
    field_vec_inv_sweep(&sweep);

    // The column totals are the last prefix row; their inverses replace them.
    struct _FieldVector totals = field_vec_window(&prefix, body - width, width, planes + d);
    int status = field_vec_inv(&totals, &totals);

    // Whatever did not fit into whole rows is its own vector. It is inverted
    // before any row of `out` is written, so that a zero there leaves `out`
    // untouched; the backward sweep reads only the whole rows of `a`.
    if (status && body < n)
    {
        struct _FieldVector tail_in = field_vec_window(a, body, n - body, planes + 2 * d);
        struct _FieldVector tail_out = field_vec_window(out, body, n - body, planes + 3 * d);
        status = field_vec_inv(&tail_out, &tail_in);
    }

    if (status)
    {
        sweep.columns = field_vec_inv_backward;
        field_vec_inv_sweep(&sweep);
    }

    free(prefix_block);
    free(planes);
    return status;
}

// The Frobenius applied to every element: the same permutation of coefficient
// positions and the same constant per position as field_ext_frobenius, which is
// where the map is derived -- so here it is d whole-plane scalings, independent
// of how many elements the vector holds, rather than one exponentiation each.
//
// Written through a scratch plane set because the map permutes the planes and
// `out` may be `a`.
void field_vec_frobenius(FieldVector out, const FieldVector a, uint64_t k)
{
    const uint64_t d = a->d, len = length_written(a);
    if (d <= 1 || k % d == 0)
    {
        field_vec_copy(out, a);
        return;
    }
    uint64_t *constants = (uint64_t *)malloc(d * sizeof(uint64_t));
    uint64_t *to = (uint64_t *)malloc(d * sizeof(uint64_t));
    void *scratch = safe_aligned_malloc(d * len * word_bytes(a));
    uint64_t **planes = (uint64_t **)safe_malloc(d * sizeof(uint64_t *));
    struct _FieldVector image = field_vec_over_block(a, len, planes, scratch);

    frobenius_map(constants, to, k, d, a->w, a->mod);
    for (uint64_t j = 0; j < d; j++)
        if (field_vec_is_w16(a))
            mod_eltwise_scale_w16(image.coeffs16[to[j]], a->coeffs16[j], constants[j], len, a->mod);
        else
            mod_eltwise_scale(image.coeffs[to[j]], a->coeffs[j], constants[j], len, a->mod);
    field_vec_copy(out, &image);

    free(planes);
    free(constants);
    free(to);
    free(scratch);
}

void field_vec_sample_random(FieldVector out, const uint8_t *seed, uint64_t seed_len,
                             uint64_t start)
{
    // One draw stream over all the coefficients, scattered into the planes:
    // element i takes draws i*d .. i*d + d - 1, so `start` is a position in
    // that stream and not a second stream. Drawing per plane from the same seed
    // would give every plane the same values, and hence every element the same
    // coefficient repeated.
    const uint64_t d = out->d, n = out->n;
    if (n == 0)
        return;
    uint64_t *flat = (uint64_t *)malloc(n * d * sizeof(uint64_t));
    prng_sample_below_from(flat, n * d, start * d, out->mod->q, "field_vec_sample", seed, seed_len);
    field_vec_set_range(out, 0, flat, n);
    free(flat);
}

void field_vec_sample_random_at(FieldVector out, const uint8_t *seed, uint64_t seed_len,
                                const uint64_t *indices, uint64_t count)
{
    const uint64_t d = out->d;
    if (count == 0)
        return;
    uint64_t *flat = (uint64_t *)safe_malloc(count * d * sizeof(uint64_t));
    // Consecutive indices are one run of the same draw stream, so a sorted
    // window costs what that window of a whole fill costs; anything scattered
    // falls back to a draw apiece, which is what a scattered request is.
    for (uint64_t k = 0; k < count;)
    {
        uint64_t run = 1;
        while (k + run < count && indices[k + run] == indices[k] + run)
            run++;
        prng_sample_below_from(&flat[k * d], run * d, indices[k] * d, out->mod->q,
                               "field_vec_sample", seed, seed_len);
        k += run;
    }
    field_vec_set_range(out, 0, flat, count);
    free(flat);
}

void field_vec_sample_random_element(uint64_t *out, const uint8_t *seed, uint64_t seed_len,
                                     uint64_t index, uint64_t d, uint64_t mod)
{
    // The same stream, at the d draws element `index` takes -- so this and the
    // fill above agree by construction rather than by two definitions that have
    // to be kept in step.
    prng_sample_below_from(out, d, index * d, mod, "field_vec_sample", seed, seed_len);
}

// The words of elements start + i * step, i < count, an element's d words together.
// A digest covers these bytes, in the words the vector holds.
#define STAGE_ELEMENTS(staged, planes, start, step, count)                                         \
    for (uint64_t i_ = 0; i_ < (count); i_++)                                                      \
        for (uint64_t c_ = 0; c_ < d; c_++)                                                        \
    (staged)[i_ * d + c_] = (planes)[c_][(start) + i_ * (step)]

// Bytes hash_run hands the hasher at a time, when an element is not larger.
#define FIELD_VEC_HASH_RUN_BYTES 4096

// The digest of `count` elements from `start`, `step` apart.
static void hash_run(uint8_t *out, const FieldVector a, uint64_t start, uint64_t step,
                     uint64_t count)
{
    const uint64_t d = a->d, bytes = d * word_bytes(a);
    const uint64_t batch = bytes < FIELD_VEC_HASH_RUN_BYTES ? FIELD_VEC_HASH_RUN_BYTES / bytes : 1;
    void *staged = safe_malloc(batch * bytes);
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    for (uint64_t at = 0; at < count; at += batch)
    {
        const uint64_t run = count - at < batch ? count - at : batch;
        if (field_vec_is_w16(a))
            STAGE_ELEMENTS((uint16_t *)staged, a->coeffs16, start + at * step, step, run);
        else
            STAGE_ELEMENTS((uint64_t *)staged, a->coeffs, start + at * step, step, run);
        blake3_hasher_update(&hasher, (const uint8_t *)staged, run * bytes);
    }
    blake3_hasher_finalize(&hasher, out, BLAKE3_OUT_LEN);
    free(staged);
}

void field_vec_hash(uint8_t *out, const FieldVector a) { hash_run(out, a, 0, 1, a->n); }

// Windows staged per batch, as a byte budget rather than a count: a window is
// anywhere from one element to a hundred, and what has to stay in cache is the
// bytes. The gather writes them and the hasher reads them straight back, so
// this wants to be small; 32 KiB also keeps the batch at 32 windows or more
// however large a window is, which is what keeps the SIMD lanes full.
#define FIELD_VEC_HASH_STAGE_BYTES (32 * 1024)

// One digest per window, where window k covers the `group` elements at
// `k * window_step + i * element_step`, i < group. Both window shapes this
// file offers are that: a contiguous run is (stride, 1) and a column is
// (1, stride), which is the whole difference between them.
//
// The digests go through the lane-parallel `hash_batch`, which is an order of
// magnitude over a hasher per window. It needs the windows laid end to end,
// and an element's d words live one per plane -- so a window's bytes are never
// already contiguous and a batch has to be staged. The gather is a pass over
// the vector either way; staging only decides where it writes.
//
// Windows are independent, so the digests split by runs of windows, each with
// its own staging. This is windows [begin, end), into job->bytes.
static void hash_windows_range(const FieldVecJob *job, uint64_t begin, uint64_t end)
{
    const FieldVector a = job->a;
    const uint64_t group = job->group, window_step = job->window_step;
    const uint64_t element_step = job->element_step;
    const uint64_t d = a->d;
    const uint64_t leaf = group * d * word_bytes(a);
    uint8_t *out = job->bytes;

    if (!hash_batch_fits(leaf))
    {
        // A window past a BLAKE3 chunk, which hash_batch cannot take: one
        // hasher per window.
        for (uint64_t k = begin; k < end; k++)
            hash_run(&out[k * BLAKE3_OUT_LEN], a, k * window_step, element_step, group);
        return;
    }

    // hash_batch_fits caps `leaf` at a BLAKE3 chunk, so this is at least 32.
    const uint64_t batch = FIELD_VEC_HASH_STAGE_BYTES / leaf;
    void *staged = safe_aligned_malloc(batch * leaf);
    for (uint64_t k = begin; k < end;)
    {
        uint64_t run = end - k;
        if (run > batch)
            run = batch;
        for (uint64_t j = 0; j < run; j++)
        {
            const uint64_t first = (k + j) * window_step;
            if (field_vec_is_w16(a))
                STAGE_ELEMENTS((uint16_t *)staged + j * group * d, a->coeffs16, first, element_step,
                               group);
            else
                STAGE_ELEMENTS((uint64_t *)staged + j * group * d, a->coeffs, first, element_step,
                               group);
        }
        hash_batch(&out[k * BLAKE3_OUT_LEN], (const uint8_t *)staged, run, leaf);
        k += run;
    }
    free(staged);
}

static void hash_windows(uint8_t *out, const FieldVector a, uint64_t count, uint64_t group,
                         uint64_t window_step, uint64_t element_step)
{
    if (count == 0)
        return;
    const uint64_t leaf = group * a->d * word_bytes(a);
    FieldVecJob job = {.range = hash_windows_range,
                       .a = a,
                       .group = group,
                       .window_step = window_step,
                       .element_step = element_step,
                       .bytes = out};
    field_vec_run(&job, count, FIELD_VEC_HASH_GRAIN_BYTES / leaf, 1);
}

uint64_t field_vec_hash_column_count(const FieldVector a, uint64_t group, uint64_t stride)
{
    if (group == 0 || stride == 0 || group > a->n / stride)
        return 0;
    return stride;
}

void field_vec_hash_columns(uint8_t *out, const FieldVector a, uint64_t group, uint64_t stride)
{
    hash_windows(out, a, field_vec_hash_column_count(a, group, stride), group, 1, stride);
}

uint64_t field_vec_hash_count(const FieldVector a, uint64_t group, uint64_t stride)
{
    if (group == 0 || stride == 0 || a->n < group)
        return 0;
    return (a->n - group) / stride + 1;
}

void field_vec_hash_elements(uint8_t *out, const FieldVector a, uint64_t group, uint64_t stride)
{
    hash_windows(out, a, field_vec_hash_count(a, group, stride), group, stride, 1);
}
