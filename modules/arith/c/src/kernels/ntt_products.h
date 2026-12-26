// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_products.h -- the forward transform with the products that take it. */
#ifndef NTT_PRODUCTS_H
#define NTT_PRODUCTS_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"

/* What follows a leaf: the products of n elements from element `at`. NULL: nothing. */
typedef struct
{
    uint64_t *const *out, *const *key;
    uint32_t *const *out32, *const *key32;
    uint64_t count;
    uint64_t *t;
    uint32_t *t32;
    Modulus mod;
} LeafProducts;
static inline void leaf_products(const LeafProducts *p, uint64_t at, uint64_t n)
{
    for (uint64_t r = 0; r < p->count; r++)
        if (p->t32 != NULL)
            mod_eltwise_mul_subto_w32(p->out32[r] + at, p->key32[r] + at, p->t32 + at, n, p->mod);
        else
            mod_eltwise_mul_subto(p->out[r] + at, p->key[r] + at, p->t + at, n, p->mod);
}
/* The forward transform of the row s into x, s read as centered residues modulo q_in, for each
   class of prime; *_products runs the products p on each leaf as the transform leaves it. *_fits
   says whether the plan's schedule has room for that start. */
bool fwd52_lift_fits(uint64_t q_in, NTT_Plan plan);
bool fwd64_lift_fits(uint64_t q_in, NTT_Plan plan);
bool w32_fwd_lift_fits(uint64_t q_in, NTT_Plan plan);
#if VFHE_HAVE_AVX512IFMA
void fwd52_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan);
void fwd64_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan);
void w32_fwd_lift(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan);
void fwd52_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                         const LeafProducts *p);
void fwd64_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                         const LeafProducts *p);
void w32_fwd_lift_products(__m512i *x, const __m512i *s, uint64_t q_in, NTT_Plan plan,
                           const LeafProducts *p);
#endif
#endif
