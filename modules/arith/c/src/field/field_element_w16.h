// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// A word of extension-field elements over 16-bit planes: d words, word j holding
// coefficient j of W16_LANES consecutive elements. What the kernels on such
// planes share, on top of kernels/mod_w16.h.
#ifndef VFHE_FIELD_ELEMENT_W16_H
#define VFHE_FIELD_ELEMENT_W16_H

#include "../kernels/mod_w16.h"

// The d plane pointers of a vector as a local array, which no store can alias.
#define W16_PLANES(name, vector)                                                                   \
    uint16_t *name[W16_MAX_D];                                                                     \
    W16_EACH(d, uint64_t j_ = 0, j_ < d, j_++, { name[j_] = (vector)->coeffs16[j_]; })

W16_INLINE void load_element(W16 *x, uint16_t *const *planes, uint64_t at, uint64_t live,
                             const uint64_t d)
{
    W16_EACH(d, uint64_t j = 0, j < d, j++, { x[j] = w16_load(planes[j] + at, live); });
}

W16_INLINE void store_element(uint16_t *const *planes, uint64_t at, uint64_t live, const W16 *x,
                              const uint64_t d)
{
    W16_EACH(d, uint64_t j = 0, j < d, j++, { w16_store(planes[j] + at, live, x[j]); });
}

W16_INLINE void add_element(W16 *c, const W16 *a, const W16 *b, const uint64_t d, W16 q)
{
    W16_EACH(d, uint64_t j = 0, j < d, j++, { c[j] = w16_add(a[j], b[j], q); });
}

W16_INLINE void sub_element(W16 *c, const W16 *a, const W16 *b, const uint64_t d, W16 q)
{
    W16_EACH(d, uint64_t j = 0, j < d, j++, { c[j] = w16_sub(a[j], b[j], q); });
}

// u + r (v - u) for a word of pairs, with `M` and `F` from fold_multiplier. At
// degree 1 the product by r is F's product by its w, which was set to r.
W16_INLINE void fold_word(W16 *c, const W16 *u, const W16 *v, const W16Multiplier *M,
                          const uint64_t d, const W16Field *F)
{
    W16 x[W16_MAX_D];
    W16_EACH(d, uint64_t j = 0, j < d, j++, { x[j] = w16_sub_lazy(v[j], u[j], F->q); });
    if (d == 1)
        c[0] = w16_add(u[0], w16_mul_w(x[0], F), F->q);
    else
        w16_ext_scale(c, u, x, M, d, F);
}

// What fold_word reads for the element r over the field of `a`.
W16_INLINE W16Field fold_multiplier(W16Multiplier *M, const FieldVector a, const uint64_t *r,
                                    const uint64_t d)
{
    if (d > 1)
        w16_multiplier(M, r, d, a->w, a->mod);
    return w16_field(a->mod, d == 1 ? r[0] : a->w);
}

#endif // VFHE_FIELD_ELEMENT_W16_H
