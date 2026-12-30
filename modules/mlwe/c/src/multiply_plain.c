// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "mlwe.h"
#include "rns_rows.h"
#include <parallel.h>

// Products of samples by plaintext polynomials over RNS rings, many at a
// time, each optionally round-divided to a quotient ring. A row (one prime)
// goes through all its steps in one task: the plaintext and the sample to the
// mul domain, the product, and, when a division follows, back to the
// coefficient domain and the division (rns_rows_batch_round_division).

typedef struct
{
    RNS_MLWE *out;
    RNS_MLWE *in;
    ArithElement *poly;
    ArithRing to; // the ring to divide to, or NULL
} PlainProducts;

// The row of `x` as a view, taken to the mul domain in place if x is not in it.
static RNS_Polynomial row_in_mul_domain(struct _RNS_Polynomial *storage, ArithElement *x,
                                        uint64_t row)
{
    RNS_Polynomial view = polynomial_RNS_view(storage, arith_rns_polynomial(x), 1ULL << row);
    if (x->domain != ARITH_DOMAIN_MUL)
        polynomial_RNSc_to_RNS(view, (RNSc_Polynomial)view);
    return view;
}

static void multiply_row(void *ctx, uint64_t j, uint64_t row)
{
    const PlainProducts *p = (const PlainProducts *)ctx;
    struct _RNS_Polynomial poly_storage, in_storage, out_storage;
    RNS_Polynomial poly = row_in_mul_domain(&poly_storage, &p->poly[j], row);
    for (uint64_t k = 0; k <= p->in[j]->r; k++)
    {
        RNS_Polynomial in = row_in_mul_domain(&in_storage, mlwe_component(p->in[j], k), row);
        RNS_Polynomial out =
            polynomial_RNS_view(&out_storage, mlwe_component_rows(p->out[j], k), 1ULL << row);
        polynomial_mul_RNS_polynomial(out, in, poly);
        if (p->to)
            polynomial_RNS_to_RNSc((RNSc_Polynomial)out, out);
    }
}

// One product through the generic interface, for the inputs the rows do not
// cover: another ring, primes that differ between operands, or the generic
// path.
static void generic_task(void *ctx, uint64_t j)
{
    PlainProducts *p = (PlainProducts *)ctx;
    RNS_MLWE in = p->in[j], out = p->out[j];
    if (mlwe_domain(in) != ARITH_DOMAIN_MUL)
        mlwe_RNSc_to_RNS(in, in);
    arith_to_mul(in->ring, &p->poly[j]);
    mlwe_RNS_mul_by_poly(out, in, &p->poly[j]);
    if (!p->to)
        return;
    mlwe_RNS_to_RNSc(out, out);
    mlwe_round_division(out, p->to);
}

void mlwe_RNS_mul_by_poly_batch(RNS_MLWE *out, RNS_MLWE *in, ArithElement *poly, ArithRing to,
                                uint64_t n, uint64_t n_threads)
{
    if (n == 0)
        return;
    PlainProducts p = {out, in, poly, to};
    bool by_rows = !ARITH_GENERIC_PATH() && mlwe_all_over_rns_ring(in, n);
    for (uint64_t j = 0; by_rows && j < n; j++)
        by_rows = arith_rns_polynomial(&poly[j])->rns_mask == arith_rns_ring_mask(in[0]->ring);
    if (!by_rows)
    {
        vfhe_parallel_for(n, one_thread_on_generic_path(n_threads), generic_task, &p);
        return;
    }
    rns_rows_batch_round_division(out, n, arith_rns_ring_mask(in[0]->ring), to, multiply_row, &p,
                                  n_threads);
    for (uint64_t j = 0; j < n; j++)
    {
        poly[j].domain = ARITH_DOMAIN_MUL;
        for (uint64_t k = 0; k <= in[j]->r; k++)
        {
            mlwe_component(in[j], k)->domain = ARITH_DOMAIN_MUL;
            if (!to)
                mlwe_component(out[j], k)->domain = ARITH_DOMAIN_MUL;
        }
    }
}
