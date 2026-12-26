// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The body of the extension-field fold kernels for tables of 16-bit words, that
// is for q < 2^14, on every engine. field_vector_fold.c describes the kernels.
//
// A group is W16_LANES consecutive pairs, each element as d words. The unreduced
// product into a sum needs no reduction at all: a multiply-add of adjacent lanes
// gives sums of two products in 32-bit lanes, and which pairs share a lane does
// not matter to a sum over all of them. Those lanes are widened to 64 bits before
// they can overflow, and reduced once at the end of the chunk.
#include <arith.h>
#include <assert.h>
#include <string.h>
#include "arith_internal.h"
#include "field_element_w16.h"
#include "field_vector_fold.h"

// One sum's accumulators at one node, for each coefficient of the unreduced
// polynomial, and the multiply-adds the fullest 32-bit lanes have taken since
// they were last widened.
typedef struct
{
    W16Sum unreduced[FIELD_FOLD_MAX_UNREDUCED];
    uint64_t steps;
} FieldFoldW16Sum;

typedef struct
{
    FieldFoldW16Sum of[FIELD_FOLD_MAX_SUMS][FIELD_FOLD_MAX_NODES];
    uint64_t most_steps; // multiply-adds a 32-bit lane takes
} FieldFoldW16Sums;

FIELD_FOLD_INLINE void widen_all(FieldFoldW16Sum *S, const uint64_t d)
{
    W16_EACH(2 * d - 1, uint64_t k = 0, k < 2 * d - 1, k++, { w16_sum_widen(&S->unreduced[k]); });
    S->steps = 0;
}

// Add the coefficients of a * b, with no reduction, over all the lanes. A lane
// takes at least 8 multiply-adds, so rows of 8 products always fit.
FIELD_FOLD_INLINE void add_unreduced_product(FieldFoldW16Sum *S, uint64_t most_steps, const W16 *a,
                                             const W16 *b, const uint64_t d)
{
    for (uint64_t row = 0; row < d; row += 8)
    {
        const uint64_t rows = d - row < 8 ? d - row : 8;
        if (S->steps + rows > most_steps)
            widen_all(S, d);
        S->steps += rows;
        W16_EACH(2 * d - 1, uint64_t k = 0, k < 2 * d - 1, k++, {
            W16Sum sum = S->unreduced[k];
            W16_EACH(row + rows, uint64_t i = row, i < row + rows, i++, {
                if (i <= k && k - i < d)
                    sum.low = w16_sum_step(sum.low, a[i], b[k - i]);
            });
            S->unreduced[k] = sum;
        });
    }
}

// Add an element's own coefficients.
FIELD_FOLD_INLINE void add_element_to_sum(FieldFoldW16Sum *S, uint64_t most_steps, const W16 *a,
                                          const uint64_t d)
{
    if (S->steps + 1 > most_steps)
        widen_all(S, d);
    S->steps += 1;
    W16_EACH(d, uint64_t k = 0, k < d, k++,
             { S->unreduced[k].low = w16_sum_step(S->unreduced[k].low, a[k], w16_set1(1)); });
}

FIELD_FOLD_INLINE void sums_init(FieldFoldW16Sums *acc, const FieldProductShape *shape, uint64_t q,
                                 const uint64_t d)
{
    acc->most_steps = w16_sum_steps(q);
    for (uint64_t s = 0; s < shape->sums; s++)
        for (uint64_t t = 0; t < shape->nodes; t++)
        {
            for (uint64_t k = 0; k < 2 * d - 1; k++)
                acc->of[s][t].unreduced[k] = w16_sum_zero();
            acc->of[s][t].steps = 0;
        }
}

// Reduce each accumulator into the element sums[s * nodes + t]: the coefficients
// modulo q, then the polynomial modulo x^d - w.
FIELD_FOLD_INLINE void sums_finish(uint64_t *const *sums, FieldFoldW16Sums *acc,
                                   const FieldProductShape *shape, const FieldVector table,
                                   const uint64_t d)
{
    const uint64_t q = table->mod->q, w = table->w % q;
    for (uint64_t s = 0; s < shape->sums; s++)
        for (uint64_t t = 0; t < shape->nodes; t++)
        {
            FieldFoldW16Sum *S = &acc->of[s][t];
            uint64_t *out = sums[s * shape->nodes + t];
            widen_all(S, d);
            for (uint64_t k = 0; k < d; k++)
            {
                const uint64_t high = k + 1 < d ? w16_sum_total(&S->unreduced[k + d]) % q * w : 0;
                out[k] = (w16_sum_total(&S->unreduced[k]) % q + high) % q;
            }
        }
}

// The folds of a group at the nodes 0 .. nodes - 1, F[t] = u + t (v - u).
FIELD_FOLD_INLINE void group_nodes(W16 (*F)[W16_MAX_D], const W16 *u, const W16 *v, uint64_t nodes,
                                   const uint64_t d, W16 q)
{
    W16 difference[W16_MAX_D];
    sub_element(difference, v, u, d, q);
    W16_EACH(d, uint64_t k = 0, k < d, k++, {
        F[0][k] = u[k];
        F[1][k] = v[k];
    });
    for (uint64_t t = 2; t < nodes; t++)
        add_element(F[t], F[t - 1], difference, d, q);
}

// Add one group's contribution to every sum at every node, as
// field_fold_scalar_add_pair does for one pair. F[j][t] is the folds at node t of
// the group of table j; `weight` is the group's weights, or NULL for weights of
// one.
FIELD_FOLD_INLINE void add_group(FieldFoldW16Sums *acc, W16 (*F)[FIELD_FOLD_MAX_NODES][W16_MAX_D],
                                 const W16 *weight, const FieldProductShape *shape,
                                 const uint64_t d, const W16Field *C)
{
    const W16 zero = w16_set1(0);
    W16 product[W16_MAX_D], signed_sum[W16_MAX_D];
    for (uint64_t s = 0; s < shape->sums; s++)
        for (uint64_t t = 0; t < shape->nodes; t++)
        {
            FieldFoldW16Sum *target = &acc->of[s][t];
            W16_EACH(d, uint64_t k = 0, k < d, k++, { signed_sum[k] = zero; });
            for (uint64_t p = shape->first_product[s]; p < shape->first_product[s + 1]; p++)
            {
                const uint64_t *factors = shape->factors[p];
                // The factors multiplied with reduction: all of them with
                // weights, all but the last without.
                const uint64_t last = shape->factor_count[p] - (weight ? 0 : 1);
                W16_EACH(d, uint64_t k = 0, k < d, k++, { product[k] = F[factors[0]][t][k]; });
                for (uint64_t f = 1; f < last; f++)
                    w16_ext_mul(product, product, F[factors[f]][t], d, C);
                if (weight)
                {
                    if (shape->negated[p])
                        sub_element(signed_sum, signed_sum, product, d, C->q);
                    else
                        add_element(signed_sum, signed_sum, product, d, C->q);
                    continue;
                }
                if (shape->negated[p])
                    W16_EACH(d, uint64_t k = 0, k < d, k++,
                             { product[k] = w16_sub(zero, product[k], C->q); });
                if (shape->factor_count[p] == 1)
                    add_element_to_sum(target, acc->most_steps, product, d);
                else
                    add_unreduced_product(target, acc->most_steps, product, F[factors[last]][t], d);
            }
            if (weight)
                add_unreduced_product(target, acc->most_steps, signed_sum, weight, d);
        }
}

// The sums of the pairs [begin, end) of the tables, into sums[0 .. slots - 1].
FIELD_FOLD_INLINE void field_fold_w16_sums(uint64_t *const *sums, const FieldFoldJob *job,
                                           uint64_t begin, uint64_t end, const uint64_t d)
{
    const FieldProductShape *shape = job->shape;
    const FieldVector weights = job->weights, first = job->tables[0];
    const W16Field C = w16_field(first->mod, first->w);
    FieldFoldW16Sums acc;
    W16 F[FIELD_FOLD_MAX_TABLES][FIELD_FOLD_MAX_NODES][W16_MAX_D];
    sums_init(&acc, shape, first->mod->q, d);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        W16 u[W16_MAX_D];
        W16 v[W16_MAX_D];
        for (uint64_t x = 0; x < shape->used_count; x++)
        {
            const uint64_t j = shape->used[x];
            uint16_t *const *planes = job->tables[j]->coeffs16;
            W16_EACH(d, uint64_t k = 0, k < d, k++,
                     { w16_load_pairs(&u[k], &v[k], planes[k] + 2 * i, live); });
            group_nodes(F[j], u, v, shape->nodes, d, C.q);
        }
        if (weights)
            load_element(u, weights->coeffs16, i, live, d);
        add_group(&acc, F, weights ? u : NULL, shape, d, &C);
    });
    sums_finish(sums, &acc, shape, first, d);
}

// The "fold and" variant over the pairs [begin, end) of the folded tables. A
// group of folded pairs is two words of folded elements, each the folds at r of
// W16_LANES input pairs; they are stored, and split into the group's pairs from
// the registers.
FIELD_FOLD_INLINE void field_fold_w16_fold_sums(uint64_t *const *sums, const FieldFoldJob *job,
                                                uint64_t begin, uint64_t end, const uint64_t d)
{
    const FieldProductShape *shape = job->shape;
    const FieldVector weights = job->weights, first = job->tables[0];
    const W16Field C = w16_field(first->mod, first->w);
    W16Multiplier M;
    const W16Field R = fold_multiplier(&M, first, job->r, d);
    FieldFoldW16Sums acc;
    W16 F[FIELD_FOLD_MAX_TABLES][FIELD_FOLD_MAX_NODES][W16_MAX_D];
    sums_init(&acc, shape, first->mod->q, d);
    W16_FOR_EACH_WORD(i, live, begin, end, {
        // Folded elements 2i .. 2i + 2 live - 1, in two halves of the group.
        const uint64_t live0 = 2 * live < W16_LANES ? 2 * live : W16_LANES;
        const uint64_t live1 = 2 * live > live0 ? 2 * live - live0 : 0;
        W16 u[W16_MAX_D];
        W16 v[W16_MAX_D];
        W16 a0[W16_MAX_D];
        W16 a1[W16_MAX_D];
        for (uint64_t j = 0; j < job->count; j++)
        {
            uint16_t *const *in = job->tables[j]->coeffs16;
            uint16_t *const *out = job->outs[j]->coeffs16;
            W16_EACH(d, uint64_t k = 0, k < d, k++,
                     { w16_load_pairs(&u[k], &v[k], in[k] + 4 * i, live0); });
            fold_word(a0, u, v, &M, d, &R);
            W16_EACH(d, uint64_t k = 0, k < d, k++,
                     { w16_load_pairs(&u[k], &v[k], in[k] + 4 * i + 2 * W16_LANES, live1); });
            fold_word(a1, u, v, &M, d, &R);
            store_element(out, 2 * i, live0, a0, d);
            store_element(out, 2 * i + W16_LANES, live1, a1, d);
            if (shape->is_used[j])
            {
                W16_EACH(d, uint64_t k = 0, k < d, k++,
                         { w16_split_pairs(&u[k], &v[k], a0[k], a1[k]); });
                group_nodes(F[j], u, v, shape->nodes, d, C.q);
            }
        }
        if (weights)
            load_element(u, weights->coeffs16, i, live, d);
        add_group(&acc, F, weights ? u : NULL, shape, d, &C);
    });
    sums_finish(sums, &acc, shape, first, d);
}

// --- this body's ranges, for field_vector_fold.c ---------------------------

FIELD_FOLD_BODIES(field_fold_w16_sums)
FIELD_FOLD_BODIES(field_fold_w16_fold_sums)

void field_fold_w16_sums_range(const FieldFoldJob *job, uint64_t begin, uint64_t end,
                               uint64_t *const *sums)
{
    FIELD_FOLD_CALL(field_fold_w16_sums, job->tables[0]->d, sums, job, begin, end);
}

void field_fold_w16_fold_sums_range(const FieldFoldJob *job, uint64_t begin, uint64_t end,
                                    uint64_t *const *sums)
{
    FIELD_FOLD_CALL(field_fold_w16_fold_sums, job->tables[0]->d, sums, job, begin, end);
}
