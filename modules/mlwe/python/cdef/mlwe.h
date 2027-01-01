// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
// Python-facing ABI of the (M)LWE engine (ported from the original ctypes
// prototypes). Handles are passed as `void *` as the old ctypes code did;
// the structs below are cdef'd only so Python can cast a handle and read
// fields. Layout is verified by cffi against mlwe.h. RNS_Polynomial / RNS_Base
// come from arith.h (parsed first).

typedef struct _IntPolynomial *IntPolynomial;

typedef struct _LWE_Key
{
    uint64_t **s;
    uint64_t n;
    uint64_t l;
    uint64_t mask;
    RNS_Base base;
    IntegerDistribution error;
} *LWE_Key;

typedef struct _LWE
{
    uint64_t **a;
    uint64_t *b;
    uint64_t n;
    uint64_t l;
    uint64_t mask;
    RNS_Base base;
} *LWE;

// One sample type: the domain lives in the element, not in the type name.
typedef struct _MLWE
{
    ArithElement *a;
    ArithElement b;
    uint64_t r;
    ArithRing ring;
} *MLWE;
typedef MLWE RNS_MLWE;

// See mlwe.h: log_base 0 is the RNS gadget; digits 0 keeps every digit, and
// fewer than a prime has needs an element over one prime.
typedef struct
{
    uint64_t log_base;
    uint64_t digits;
    uint64_t primes_per_digit;
    bool balanced;
} GadgetParams;

typedef struct _RNS_MLWE_Key
{
    ArithElement *s;
    ArithRing ring;
    uint64_t N;
    uint64_t l;
    uint64_t r;
    IntegerDistribution error;
} *RNS_MLWE_Key;

// --- lwe ---
void *lwe_alloc_key(uint64_t n, uint64_t mask, void *base);
void *lwe_alloc_sample(uint64_t n, uint64_t mask, void *base);
void free_lwe_sample(void *c);
void *lwe_new_key(uint64_t n, uint64_t mask, void *base, const IntegerDistribution *secret,
                  const IntegerDistribution *error);
void *lwe_new_sparse_ternary_key(uint64_t n, uint64_t mask, void *base, uint64_t h,
                                 const IntegerDistribution *error);
void lwe_key_set_error(void *key, const IntegerDistribution *error);
void lwe_sample(void *c, uint64_t *m, void *key);
void *lwe_new_sample(uint64_t *m, void *key);
void *lwe_new_trivial_sample(uint64_t *m, uint64_t n, uint64_t mask, void *base);
void lwe_linear_decrypt(uint64_t *out, void *c, void *key);
void lwe_subto(void *out, void *in);

// --- mlwe (rns) ---
void *mlwe_new_RNS_key_from_array(uint64_t *array, uint64_t N, uint64_t r, uint64_t l, void *base,
                                  const IntegerDistribution *error);
void *mlwe_new_RNS_key(uint64_t N, uint64_t r, uint64_t l, const IntegerDistribution *secret,
                       void *base, const IntegerDistribution *error);
void *mlwe_alloc_RNS_sample(uint64_t N, uint64_t r, uint64_t mask, void *base);
void *mlwe_alloc_RNS_sample_array(uint64_t size, uint64_t N, uint64_t r, uint64_t mask, void *base);
void *mlwe_create_copy_array(void *in, uint64_t size);
void free_mlwe_RNS_sample(void *p);
void free_mlwe_RNS_key(void *key);

void mlwe_RNSc_sample(void *out, void *key, ArithElement *m);
void mlwe_RNSc_sample_seeded(void *out, void *key, ArithElement *m, const uint8_t *seed,
                             uint64_t seed_len);
void mlwe_RNS_sample_scaled_batch(void *out, void *ring, void *key, ArithElement *msgs,
                                  uint64_t n_msgs, uint64_t **scales, uint64_t n_scales,
                                  uint8_t *mask_seeds, uint64_t n_threads);
void mlwe_RNS_linear_decrypt(ArithElement *out, void *in, void *key);
void mlwe_RNSc_to_RNS(void *out, void *in);
void mlwe_RNS_to_RNSc(void *out, void *in);
void mlwe_copy_RNS_sample(void *out, void *in);
void mlwe_RNS_trivial_sample_of_zero(void *out);
void *mlwe_new_RNSc_sample_of_zero(void *key);
void *mlwe_new_RNS_sample_of_zero(void *key);
void *mlwe_new_RNS_trivial_sample_of_zero(uint64_t N, uint64_t r, uint64_t mask, void *base);

void mlwe_RNS_mul_addto_by_poly(void *out, void *in, ArithElement *poly);
void mlwe_RNS_mul_subto_by_poly(void *out, void *in, ArithElement *poly);
void mlwe_RNS_mul_by_poly(void *out, void *in, ArithElement *poly);
void mlwe_RNS_mul_by_poly_batch(void *out, void *in, ArithElement *poly, void *to, uint64_t n,
                                uint64_t n_threads);
void mlwe_multiply_batch(void *out, void *in1, void *in2, void *ksk, uint64_t n,
                         uint64_t n_threads);
void mlwe_multiply_round_division_batch(void *out, void *in1, void *in2, void *ksk, void *to,
                                        uint64_t n, uint64_t n_threads);
void mlwe_round_division_batch(void *io, void *to, uint64_t n, uint64_t n_threads);
void mlwe_scaled_lift_round_division_batch(void *out, void *in, void *to, uint64_t n,
                                           uint64_t n_threads);
void mlwe_RNSc_to_RNS_batch(void *io, uint64_t n, uint64_t n_threads);
void mlwe_RNS_linear_combinations(void *out, void *in, ArithElement *coeff, uint64_t n_out,
                                  uint64_t n_in, uint64_t n_threads);
void mlwe_RNS_subring_matrix_linear_combinations(void *out, void *in, RNS_SubringMatrix *blocks,
                                                 uint64_t block_rows, uint64_t block_columns,
                                                 uint64_t n_out, uint64_t n_in, uint64_t n_threads);
void mlwe_RNS_integer_linear_combinations(void *out, void *in, const int64_t *weights,
                                          uint64_t n_out, uint64_t n_in, uint64_t n_threads);
void mlwe_RNS_integer_matrix_linear_combinations(void *out, void *in, void *matrix,
                                                 uint64_t n_threads);
void mlwe_scale_RNS_mlwe_RNS(void *c, uint64_t *per_component);
void mlwe_add_RNSc_sample(void *out, void *in1, void *in2);
void mlwe_sub_RNSc_sample(void *out, void *in1, void *in2);
void mlwe_RNSc_mul_by_xai(void *out, void *in, uint64_t a);
void mlwe_RNSc_mul_by_xai_minus1(void *out, void *in, uint64_t a);
void mlwe_add_RNSc_polynomial(void *out, void *in1, ArithElement *in2);
void mlwe_sub_RNSc_polynomial(void *out, void *in1, ArithElement *in2);
void mlwe_round_division(void *out, void *to);
void mlwe_mod_reduce(void *c, void *to);

void *mlwe_extract_LWE(void *in, uint64_t idx);
void *mlwe_new_RNS_ks_key(void *s, uint64_t count, const GadgetParams *gadget_params);
void free_mlwe_RNS_ks_key(void *key);
void mlwe_full_packing_keyswitch(void *out, void *in, uint64_t size, void *ksk);
void mlwe_trace_pack(void *vec, uint64_t ell, void *ksks, uint64_t n_threads);
void mlwe_ring_switch(void *out, void *in, uint64_t count, void *ksk);
void mlwe_RNSc_GHS_hybrid_keyswitch(void *out, void *in, void *ksk, uint64_t lvl);
void mlwe_RNSc_GHS_hybrid_keyswitch_batch(void *out, void *in, void *ksk, uint64_t n,
                                          uint64_t n_threads);
void mlwe_automorphism_RNSc_GHS(void *out, void *in, uint64_t gen, void *ksk, uint64_t lvl);
void *mlwe_hoist(void *in, void *ksk);
void free_mlwe_hoisted(void *h);
int mlwe_automorphisms_RNSc_GHS_hoisted(void *out, void *h, const uint64_t *gens, void *ksks,
                                        uint64_t n, uint64_t n_threads);
int mlwe_automorphisms_RNSc_GHS_hoisted_batch(void *out, void *in, const uint64_t *starts,
                                              const uint64_t *gens, void *ksks, uint64_t n_in,
                                              uint64_t n_threads);
void mlwe_automorphism_RNSc_GHS_batch(void *out, void *in, const uint64_t *gens, void *ksks,
                                      uint64_t n, uint64_t n_threads);
int mlwe_automorphism_sum_RNSc_GHS(void *out, void *in, const uint64_t *gens, void *ksks,
                                   uint64_t n, uint64_t n_threads);
int mlwe_automorphism_sum_RNSc_GHS_batch(void *out, void *in, const uint64_t *starts,
                                         const uint64_t *gens, void *ksks, uint64_t n_out,
                                         uint64_t n_threads);
int mlwe_automorphism_mux_RNSc_GHS_batch(void *out, void *in, const uint64_t *gens, void *ksks,
                                         uint64_t count, uint64_t n, uint64_t n_threads);
void mlwe_partial_trace(void *out, void *in, uint64_t *gens, void *ksks, uint64_t size,
                        uint64_t lvl);
void mlwe_trace(void *out, void *in, void *ksks, uint64_t lvl);
void mlwe_normalized_trace(void *out, void *in, uint64_t n, void *ksks);
uint64_t mlwe_extended_rank(uint64_t r);
void mlwe_tensor_product(ArithElement *out, void *in1, void *in2);
void mlwe_multiply(void *out, void *in1, void *in2, void *ksk);

// --- mgsw ---
void mgsw_external_product(void *out, void *mgsw, void *in, uint64_t ell, uint64_t special_primes,
                           const GadgetParams *gadget_params);
void mgsw_CMUX(void *out, void *in1, void *in2, void *mgsw, uint64_t ell, uint64_t special_primes,
               const GadgetParams *gadget_params);
void mgsw_CMUX_batch(void *out, void *in1, void *in2, uint64_t n, void *mgsw, uint64_t ell,
                     const GadgetParams *gadget_params, uint64_t n_threads);
void mgsw_NCMUX(void *out, void *in1, void *in2, void *mgsw, void *ksk, uint64_t ell,
                uint64_t special_primes, const GadgetParams *gadget_params);
uint64_t gadget_radix_digits(uint64_t prime, uint64_t log_base);
void mgsw_trivial(void *out, void *ring, uint64_t r, ArithElement *msg, uint64_t **scales,
                  uint64_t width);
void mgsw_internal_product(void *out, void *a, uint64_t ell, void *b, uint64_t rows,
                           const GadgetParams *gadget_params, uint64_t n_threads);
void mgsw_automorphism(void *out, void *in, uint64_t width, uint64_t gen, void *aut, void *rlk,
                       uint64_t n_threads);
