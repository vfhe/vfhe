// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
/* ntt_tail.h -- the lane shuffles of the fused tails, and how many blocks go together.
 *
 * A block is two vectors X, Y. Lane g of the pair holds butterfly g of the current stage, which is
 * the twiddle tables' order. One single-uop shuffle a vector goes to the next stage's layout, and
 * the same pair of shuffles goes back. */
#ifndef NTT_TAIL_H
#define NTT_TAIL_H
#include <alloc.h>
#include <arith.h>
#include <inttypes.h>
#include <string.h>

#include "arith_internal.h"

#if VFHE_HAVE_AVX512IFMA
#define NTT_TAIL_BLOCKS 4

/* gcc unrolls these completely at -O3; the pragma says so at any level. */
#define EACH_BLOCK _Pragma("GCC unroll 4") for (int b = 0; b < nb; b++)

/* 256-bit halves */
NTT_INLINE void swap_half(__m512i *X, __m512i *Y)
{
    const __m512i x = *X, y = *Y;
    *X = _mm512_shuffle_i64x2(x, y, 0x44);
    *Y = _mm512_shuffle_i64x2(x, y, 0xEE);
}
/* 128-bit quarters */
NTT_INLINE void swap_quarter(__m512i *X, __m512i *Y)
{
    const __m512i x = *X, y = *Y;
    *X = _mm512_mask_permutex_epi64(x, 0xCC, y, 0x44);
    *Y = _mm512_mask_permutex_epi64(y, 0x33, x, 0xEE);
}
/* 64-bit words */
NTT_INLINE void swap_qword(__m512i *X, __m512i *Y)
{
    const __m512i x = *X, y = *Y;
    *X = _mm512_unpacklo_epi64(x, y);
    *Y = _mm512_unpackhi_epi64(x, y);
}
/* 32-bit words */
NTT_INLINE void swap_dword(__m512i *X, __m512i *Y)
{
    const __m512i x = *X, y = *Y;
    *X = _mm512_mask_shuffle_epi32(x, 0xAAAA, y, (_MM_PERM_ENUM)0xA0);
    *Y = _mm512_mask_shuffle_epi32(y, 0x5555, x, (_MM_PERM_ENUM)0xF5);
}

#endif // VFHE_HAVE_AVX512IFMA
#endif
