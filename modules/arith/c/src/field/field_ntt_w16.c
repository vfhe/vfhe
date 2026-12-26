// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The transform over an extension field (field_ntt.c) on planes of 16-bit words.
//
// The same stages, on the same batched layout: a group's two halves are runs of
// t * blocks consecutive elements. A butterfly multiplies by one element per
// group, so every twiddle is stored as the multiplier the product reads, its
// Shoup constants included, and a stage computes nothing per group. The inverse
// folds 1/n into its last stage.
#include <arith.h>
#include <string.h>
#include "alloc.h"
#include "arith_internal.h"
#include "field_element_w16.h"
#include "field_vector_w16.h"

// Words of one twiddle: the 2d - 1 values of a W16Multiplier and their Shoup
// constants.
static uint64_t twiddle_words(uint64_t d) { return 2 * (2 * d - 1); }

static void store_twiddle(uint16_t *entry, const uint64_t *x, uint64_t d, uint64_t w, Modulus mod)
{
    const uint32_t w_mod_q = (uint32_t)(w % mod->q);
    for (uint64_t i = 0; i < d; i++)
    {
        entry[i + d - 1] = (uint16_t)x[i];
        if (i > 0)
            entry[i - 1] = (uint16_t)mod_w16_reduce(w_mod_q * (uint32_t)x[i], mod);
    }
    for (uint64_t j = 0; j < 2 * d - 1; j++)
        entry[2 * d - 1 + j] = (uint16_t)mod_w16_shoup(entry[j], mod);
}

uint16_t *field_ntt_table_w16(uint64_t n, const uint64_t *root, const uint64_t *last, uint64_t d,
                              uint64_t w, Modulus mod)
{
    const uint64_t words = twiddle_words(d), log_n = (uint64_t)__builtin_ctzll(n);
    uint16_t *table = (uint16_t *)safe_aligned_malloc((n + 1) * words * sizeof(uint16_t));
    uint64_t power[FIELD_MAX_STACK_D] = {1}, next[FIELD_MAX_STACK_D];
    for (uint64_t i = 0; i < n; i++)
    {
        store_twiddle(table + arith_bit_reverse(i, log_n) * words, power, d, w, mod);
        field_ext_mul(next, power, root, d, w, mod);
        memcpy(power, next, d * sizeof(uint64_t));
    }
    // Entry 0 is 1, which no stage reads. In the inverse's table it holds 1/n,
    // and one more entry the last stage's twiddle times 1/n.
    if (last != NULL)
    {
        store_twiddle(table, last, d, w, mod);
        uint64_t final[FIELD_MAX_STACK_D] = {0};
        for (uint64_t i = 0; n > 1 && i < d; i++)
            final[i] = table[words + i + d - 1];
        field_ext_mul(next, final, last, d, w, mod);
        store_twiddle(table + n * words, next, d, w, mod);
    }
    return table;
}

typedef struct
{
    uint16_t *const *planes;
    const uint16_t *table;
    uint64_t groups, run; // butterfly groups, and elements in half a group
    bool last;            // the inverse's last stage
    uint64_t n;
    const W16Field *F;
} NttStage;

W16_INLINE void forward_stage(const NttStage *stage, const uint64_t d)
{
    const W16Field F = *stage->F;
    const uint64_t run = stage->run;
    uint16_t *planes[W16_MAX_D];
    memcpy(planes, stage->planes, d * sizeof(uint16_t *));
    for (uint64_t g = 0; g < stage->groups; g++)
    {
        const uint64_t lo = 2 * g * run;
        W16Multiplier M;
        w16_multiplier_load(&M, stage->table + (stage->groups + g) * 2 * (2 * d - 1), d);
        W16_FOR_EACH_WORD(i, live, 0, run, {
            W16 x[W16_MAX_D];
            W16 y[W16_MAX_D];
            load_element(x, planes, lo + i, live, d);
            load_element(y, planes, lo + run + i, live, d);
            w16_ext_scale(y, NULL, y, &M, d, &F);
            W16_EACH(d, uint64_t j = 0, j < d, j++, {
                w16_store(planes[j] + lo + i, live, w16_add(x[j], y[j], F.q));
                w16_store(planes[j] + lo + run + i, live, w16_sub(x[j], y[j], F.q));
            });
        });
    }
}

W16_INLINE void inverse_stage(const NttStage *stage, const uint64_t d)
{
    const W16Field F = *stage->F;
    const uint64_t run = stage->run, words = 2 * (2 * d - 1);
    const bool last = stage->last;
    uint16_t *planes[W16_MAX_D];
    memcpy(planes, stage->planes, d * sizeof(uint16_t *));
    // 1/n, entry 0 of the inverse's table, which the last stage multiplies by.
    W16Multiplier N;
    w16_multiplier_load(&N, stage->table, d);
    for (uint64_t g = 0; g < stage->groups; g++)
    {
        const uint64_t lo = 2 * g * run;
        W16Multiplier M;
        w16_multiplier_load(&M, stage->table + (last ? stage->n : stage->groups + g) * words, d);
        W16_FOR_EACH_WORD(i, live, 0, run, {
            W16 x[W16_MAX_D];
            W16 y[W16_MAX_D];
            W16 sum[W16_MAX_D];
            load_element(x, planes, lo + i, live, d);
            load_element(y, planes, lo + run + i, live, d);
            add_element(sum, x, y, d, F.q);
            sub_element(y, x, y, d, F.q);
            w16_ext_scale(y, NULL, y, &M, d, &F);
            // 1/n is in the prime field: one product per coefficient.
            if (last)
            {
                W16_EACH(d, uint64_t j = 0, j < d, j++,
                         { sum[j] = w16_scale_by(sum[j], &N, d - 1, &F); });
            }
            store_element(planes, lo + i, live, sum, d);
            store_element(planes, lo + run + i, live, y, d);
        });
    }
}

#define NTT_STAGE_AT(BODY, SUFFIX, DEGREE)                                                         \
    static __attribute__((noinline)) void BODY##SUFFIX(const NttStage *stage, uint64_t d)          \
    {                                                                                              \
        (void)d;                                                                                   \
        BODY(stage, DEGREE);                                                                       \
    }
#define NTT_STAGE(BODY)                                                                            \
    NTT_STAGE_AT(BODY, _d1, 1)                                                                     \
    NTT_STAGE_AT(BODY, _d2, 2)                                                                     \
    NTT_STAGE_AT(BODY, _d4, 4)                                                                     \
    NTT_STAGE_AT(BODY, _d8, 8)                                                                     \
    NTT_STAGE_AT(BODY, _any, d)                                                                    \
    static void (*BODY##_of(uint64_t d))(const NttStage *, uint64_t)                               \
    {                                                                                              \
        return d == 1   ? BODY##_d1                                                                \
               : d == 2 ? BODY##_d2                                                                \
               : d == 4 ? BODY##_d4                                                                \
               : d == 8 ? BODY##_d8                                                                \
                        : BODY##_any;                                                              \
    }
NTT_STAGE(forward_stage)
NTT_STAGE(inverse_stage)

void field_ntt_forward_w16(uint16_t *const *planes, uint64_t blocks, FieldNTTPlan plan)
{
    const uint64_t n = plan->n, d = plan->d;
    const W16Field F = w16_field(plan->mod, plan->w);
    void (*run)(const NttStage *, uint64_t) = forward_stage_of(d);
    for (uint64_t m = 1; m < n; m <<= 1)
    {
        const NttStage stage = {planes, plan->table16_fwd, m, n / (2 * m) * blocks, false, n, &F};
        run(&stage, d);
    }
}

void field_ntt_inverse_w16(uint16_t *const *planes, uint64_t blocks, FieldNTTPlan plan)
{
    const uint64_t n = plan->n, d = plan->d;
    const W16Field F = w16_field(plan->mod, plan->w);
    void (*run)(const NttStage *, uint64_t) = inverse_stage_of(d);
    for (uint64_t m = n / 2; m >= 1; m >>= 1)
    {
        const NttStage stage = {planes, plan->table16_inv, m, n / (2 * m) * blocks, m == 1, n, &F};
        run(&stage, d);
    }
}
