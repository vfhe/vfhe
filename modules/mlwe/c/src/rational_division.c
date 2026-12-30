// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "mlwe.h"
#include "rns_rows.h"
#include <parallel.h>

// The move of samples between two rings neither of which is a quotient of the
// other, many at a time: a scaled lift into the ring holding both sets of
// primes, then a round division down to the second. A row (one prime) goes
// through both in one task (rns_rows_batch_round_division).

typedef struct
{
    RNSc_MLWE *out;
    RNSc_MLWE *in;
    ArithRing to;
    uint64_t factors[64]; // per prime of `in`: the lift's factor modulo it
} RationalDivisions;

static void lift_row(void *ctx, uint64_t j, uint64_t row)
{
    RationalDivisions *d = (RationalDivisions *)ctx;
    for (uint64_t k = 0; k <= d->in[j]->r; k++)
    {
        struct _RNS_Polynomial in_storage, out_storage;
        // Without rows when `in` lacks this prime: the lift is zero there.
        RNS_Polynomial in =
            polynomial_RNS_view(&in_storage, mlwe_component_rows(d->in[j], k), 1ULL << row);
        RNS_Polynomial out =
            polynomial_RNS_view(&out_storage, mlwe_component_rows(d->out[j], k), 1ULL << row);
        if (mlwe_component(d->in[j], k)->domain == ARITH_DOMAIN_MUL)
            polynomial_RNS_to_RNSc((RNSc_Polynomial)in, in);
        polynomial_RNSc_scaled_lift((RNSc_Polynomial)out, (RNSc_Polynomial)in, d->factors);
    }
}

static void generic_task(void *ctx, uint64_t j)
{
    RationalDivisions *d = (RationalDivisions *)ctx;
    RNSc_MLWE in = d->in[j], out = d->out[j];
    if (mlwe_domain(in) != ARITH_DOMAIN_CANONICAL)
        mlwe_RNS_to_RNSc(in, in);
    for (uint64_t k = 0; k <= in->r; k++)
        arith_scaled_lift(out->ring, mlwe_component(out, k), mlwe_component(in, k), in->ring);
    mlwe_round_division(out, d->to);
}

void mlwe_scaled_lift_round_division_batch(RNSc_MLWE *out, RNSc_MLWE *in, ArithRing to, uint64_t n,
                                           uint64_t n_threads)
{
    if (n == 0)
        return;
    RationalDivisions d = {out, in, to, {0}};
    if (ARITH_GENERIC_PATH() || !mlwe_all_over_rns_ring(in, n))
    {
        vfhe_parallel_for(n, one_thread_on_generic_path(n_threads), generic_task, &d);
        return;
    }
    const uint64_t mask = arith_rns_ring_mask(out[0]->ring);
    rns_compute_scaling_factors(d.factors, arith_rns_polynomial(&in[0]->b)->base,
                                arith_rns_ring_mask(in[0]->ring), mask);
    rns_rows_batch_round_division(out, n, mask, to, lift_row, &d, n_threads);
    for (uint64_t j = 0; j < n; j++)
        for (uint64_t k = 0; k <= in[j]->r; k++)
            mlwe_component(in[j], k)->domain = ARITH_DOMAIN_CANONICAL;
}
