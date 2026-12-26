// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// The field vector operations on planes of 16-bit words (field_vector_w16.c),
// each the operation of arith.h with the same name without the suffix. Every
// operand is such a vector, over a prime below 2^14 and of degree at most
// FIELD_MAX_STACK_D.
#ifndef VFHE_FIELD_VECTOR_W16_H
#define VFHE_FIELD_VECTOR_W16_H

#include <arith.h>
#include <stdbool.h>

// Whether v's planes hold 16-bit words.
static inline bool field_vec_is_w16(const FieldVector v) { return v->coeffs16 != NULL; }

void field_vec_add_w16(FieldVector out, const FieldVector a, const FieldVector b);
void field_vec_sub_w16(FieldVector out, const FieldVector a, const FieldVector b);
void field_vec_add_scalar_w16(FieldVector out, const FieldVector a, const uint64_t *s);
void field_vec_sub_scalar_w16(FieldVector out, const FieldVector a, const uint64_t *s);
// out = s - a; `s` NULL for zero, which is the negation.
void field_vec_scalar_sub_w16(FieldVector out, const uint64_t *s, const FieldVector a);
void field_vec_sum_w16(uint64_t *out, const FieldVector a);

void field_vec_mul_w16(FieldVector out, const FieldVector a, const FieldVector b);
void field_vec_scale_w16(FieldVector out, const FieldVector a, const uint64_t *s);
void field_vec_fma_w16(FieldVector out, const FieldVector a, const FieldVector b,
                       const FieldVector c);
void field_vec_fma_scalar_w16(FieldVector out, const FieldVector a, const FieldVector b,
                              const uint64_t *s);
void field_vec_mul_plane_w16(FieldVector out, const FieldVector a, const FieldVector t);
void field_vec_fma_plane_w16(FieldVector out, const FieldVector a, const FieldVector b,
                             const FieldVector t);
void field_vec_fma_interleave_w16(FieldVector out, const FieldVector a, const FieldVector b,
                                  const FieldVector c_even, const uint64_t *s_even,
                                  const FieldVector c_odd, const uint64_t *s_odd);
void field_vec_lift_twisted_w16(FieldVector out, const FieldVector a, const FieldVector b,
                                const FieldVector t, uint64_t period);

void field_vec_fold_blocks_w16(FieldVector out, const FieldVector a, uint64_t block,
                               const uint64_t *r);
// field_vec_fold_twisted_blocks for `blocks` elements given as d words each in
// `r`; one block is field_vec_fold_twisted. `in_order` runs it on the calling
// thread, from the first position to the last, as an `out` that overlaps `word`
// needs.
void field_vec_fold_twisted_w16(FieldVector out, const FieldVector word, const FieldVector untwist,
                                const uint64_t *r, uint64_t blocks, bool in_order);

// The twiddles of a transform of length n with the given root: entry k is
// root^brv(k), prepared for products. `last` is NULL in the forward transform's
// table and 1/n in the inverse's, which then also holds what the last stage reads.
// To be freed.
uint16_t *field_ntt_table_w16(uint64_t n, const uint64_t *root, const uint64_t *last, uint64_t d,
                              uint64_t w, Modulus mod);
void field_ntt_forward_w16(uint16_t *const *planes, uint64_t blocks, FieldNTTPlan plan);
void field_ntt_inverse_w16(uint16_t *const *planes, uint64_t blocks, FieldNTTPlan plan);

#endif // VFHE_FIELD_VECTOR_W16_H
