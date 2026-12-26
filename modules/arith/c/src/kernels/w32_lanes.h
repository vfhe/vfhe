// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// Reductions in 32-bit lanes, for the kernels of 32-bit words.
#ifndef VFHE_W32_LANES_H
#define VFHE_W32_LANES_H
#include <arith.h>

#include "arith_internal.h"

#if VFHE_HAVE_AVX512IFMA
/* Helpers later versions use as well: outside the switch. */
#define E32 static inline __attribute__((always_inline))

/* The high halves of the even products and of the odd ones, in one vector. */
E32 __m512i e32_join(__m512i pe, __m512i po)
{
    return _mm512_mask_shuffle_epi32(po, 0x5555, pe, (_MM_PERM_ENUM)0xF5);
}
/* x - hi32(m x) q in [0, 2q), m = floor(2^32 / q), for any x; xo: its odd lanes brought down. */
E32 __m512i e32_barrett(__m512i x, __m512i xo, __m512i m, __m512i q)
{
    const __m512i Q = e32_join(_mm512_mul_epu32(m, x), _mm512_mul_epu32(m, xo));
    return _mm512_sub_epi32(x, _mm512_mullo_epi32(Q, q));
}
/* s x mod q in [0, 2q), sp = floor(2^32 s / q), for any x. */
E32 __m512i e32_shoup(__m512i x, __m512i xo, __m512i s, __m512i sp, __m512i q)
{
    const __m512i Q = e32_join(_mm512_mul_epu32(sp, x), _mm512_mul_epu32(sp, xo));
    return _mm512_sub_epi32(_mm512_mullo_epi32(s, x), _mm512_mullo_epi32(Q, q));
}
E32 __m512i e32_csub(__m512i x, __m512i m) { return _mm512_min_epu32(x, _mm512_sub_epi32(x, m)); }
#endif // VFHE_HAVE_AVX512IFMA

#endif // VFHE_W32_LANES_H
