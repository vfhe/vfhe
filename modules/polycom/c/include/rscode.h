// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#ifndef VFHE_RSCODE_H
#define VFHE_RSCODE_H
#include <arith.h>
#include <arith_generic.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // Reed-Solomon code kernels over R_q for the basefold commitment
    // (polycom.md §2). The code is *interleaved*: it acts on a vector of
    // `degree` ring elements coefficient-slot-wise and per RNS prime, so each
    // (prime, coefficient slot) pair carries an independent RS codeword of
    // length `size` over Z_p. Ring elements are treated as vectors of Z_p
    // values, so the transform is oblivious to their NTT representation — but
    // it reads `coeffs` directly, so every entry must be in the *same*
    // representation (the callers normalize to RNS/NTT form first).
    //
    // A codeword is the message polynomial evaluated at the `size` points of
    // arith's negacyclic NTT of that length: with psi the 2*size-th root of
    // unity `ntt_new_plan` picks, position p holds P(psi^(2*brv(p)+1)) where
    // brv reverses the log2(size) index bits (`ntt_forward` is CT_NR: natural
    // in, bit-reversed out). Two consequences the fold relies on:
    //
    //   - positions 2i and 2i+1 hold P(x_i) and P(-x_i) for
    //     x_i = psi^(2*brv_{size/2}(i)+1) — the +/- pairs are *adjacent*;
    //   - x_i^2 is the i-th evaluation point of the half-length code, because
    //     `ntt_new_plan` derives psi from the smallest quadratic non-residue
    //     mod p, a choice independent of the length, so the roots of
    //     successive lengths satisfy psi_{n/2} = psi_n^2.
    //
    // `plans` is indexed by *global* RNS prime index (like RNS_Polynomial's
    // `coeffs`), with NULL in the slots the mask excludes.
    //
    // Every kernel but the plan functions spreads a large call across up to
    // the library's thread limit (parallel.h); their results are the same at
    // any number of threads.

    // One NTT_Plan per active prime of `rns_mask`, for codewords of length
    // `size`; the array owns its plans and is one past `rns_mask`'s highest set
    // bit long -- deliberately sized by the mask rather than by `base->l`, which
    // grows in place whenever another ring of the same (N, split_degree)
    // introduces a prime and so cannot be re-read at free time. The plans
    // *borrow* the RNS_Base's moduli, so they must not outlive it.
    NTT_Plan *rs_new_plans(RNS_Base base, uint64_t rns_mask, uint64_t size);

    // Free an array from rs_new_plans. `count` is its allocation length, i.e.
    // one past the highest set bit of the `rns_mask` it was built with
    // (`Ring.rns_rows` on the Python side). Leaves the borrowed moduli alone.
    void rs_free_plans(NTT_Plan *plans, uint64_t count);

    // The 2*size-th root of unity the plan at global prime index `index`
    // transforms with — the value the fold's twists are powers of.
    uint64_t rs_plans_root(NTT_Plan *plans, uint64_t index);

    // out[0..size) = the codeword of the length-`degree` message in[0..degree)
    // (zero-padded). Out and in must not alias.
    void rs_encode(ArithElement *out, ArithElement *in, uint64_t size, uint64_t degree,
                   NTT_Plan *plans);

    // The inverse transform plus the degree check that makes it a decoder:
    // returns 1 when every codeword's coefficients above `degree` vanish (so
    // `in` is a codeword of this code), 0 otherwise. Writes the recovered
    // message to out[0..degree) when `out` is non-NULL; a failed check leaves
    // the output partially written.
    int rs_decode(ArithElement *out, ArithElement *in, uint64_t size, uint64_t degree,
                  NTT_Plan *plans);

    // One level of the general foldable code's encoder. For j < pairs it
    // replaces the pair (a[j], b[j]), position j of the codewords of the even
    // and the odd half of a message, by
    //     a[j] + T_j b[j]   and   a[j] - T_j b[j],
    // which are positions 2j and 2j + 1 of the message's codeword. The twist
    // T_j has one residue per prime: twists[j * row_count + k] is the one modulo
    // the prime of base index rows[k], below that prime. `rows` lists the
    // elements' primes. Every element is in one domain, over one ring, and none
    // appears twice among `a` and `b`.
    void rs_encode_level(ArithElement *a, ArithElement *b, const uint64_t *twists, uint64_t pairs,
                         const uint64_t *rows, uint64_t row_count);

    // The fold of a codeword, or of any pairs of it, with the challenge `r`:
    // for j < pairs, with lo = in[2j] and hi = in[2j + 1],
    //     out[j] = hi + b T_j + b r,   b = (lo - hi) / (2 T_j).
    // scales[j * row_count + k] is 1 / (2 T_j) modulo the prime of base index
    // rows[k], below that prime, and `rows` lists the elements' primes. Every
    // element is in the mul domain, over one ring. No output may be `r` or one
    // of the inputs.
    void rs_fold(ArithElement *out, ArithElement *in, ArithElement *r, const uint64_t *scales,
                 uint64_t pairs, const uint64_t *rows, uint64_t row_count);

    // The Merkle leaf digests of `word[0..length)` taken `leaf_size` adjacent
    // elements at a time: out[32 i .. 32 (i + 1)) is the BLAKE3 digest of the
    // polynomial_RNS_get_hash digests of word[leaf_size i .. leaf_size (i + 1)),
    // concatenated in order. Writes length / leaf_size digests; elements past the
    // last whole leaf are not read. The elements belong to one ring. Their
    // rows are hashed as stored, so a digest depends on each element's
    // domain: the caller passes every element in the domain the digests are
    // defined over.
    void rs_leaf_digests(uint8_t *out, ArithElement *word, uint64_t length, uint64_t leaf_size);

    // The same code over an extension field F_p[x]/(x^d - w), on FieldVector
    // planes (rscode_field.c). The evaluation points lie in F_p, so the
    // transform is F_p-linear and runs once per coefficient plane with a single
    // plan over the field's modulus; the evaluation-point layout, and hence the
    // fold, is the one described above. The message and codeword lengths are
    // the vectors' `n`.

    // A plan for codewords of length `size` over `mod`, which it borrows; NULL
    // when p - 1 has no root of unity of order 2 * size (ntt_new_plan's answer).
    NTT_Plan rs_field_new_plan(uint64_t size, Modulus mod);
    void rs_field_free_plan(NTT_Plan plan);

    // The 2*size-th root of unity the plan transforms with.
    uint64_t rs_field_plan_root(NTT_Plan plan);

    // out = the codeword of the message `in` (zero-padded to out->n). Out and
    // in must not alias, and must have the same d.
    void rs_field_encode(FieldVector out, const FieldVector in, NTT_Plan plan);

    // The inverse transform plus the degree check: returns 1 when `in` is a
    // codeword whose message has out->n coefficients, 0 otherwise. Writes the
    // message to `out` when non-NULL (a failed check leaves it partially
    // written); with `out` NULL, checks membership in the code of dimension 0.
    // A non-NULL `out` must have the same d as `in`.
    int rs_field_decode(FieldVector out, const FieldVector in, NTT_Plan plan);

#ifdef __cplusplus
}
#endif

#endif // VFHE_RSCODE_H
