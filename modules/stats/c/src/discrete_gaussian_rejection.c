// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "stats.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <alloc.h>
#include <crypto.h>
#include <x86_64.h>

// The sampler is written once, over "lanes": the eight candidates of a block
// at a time in an AVX-512 register, where the engine has the 52-bit products
// (IFMA); one candidate at a time in a 64-bit word elsewhere. Both run the
// same operations on the same numbers, so they give the same samples.
//
// Nothing below branches on a candidate's values or reads memory at an
// address that depends on them. The one exception is dropping a rejected
// candidate, which says nothing about the samples that are kept.

#if VFHE_HAVE_AVX512IFMA && defined(__AVX512DQ__)
#include <immintrin.h>

// Blocks worked on at once, and candidates. With 2 blocks a sample takes 1.8
// times as long (measured): the limbs of both no longer fit the registers.
#define STEP_BLOCKS 1
#define LANES (8 * STEP_BLOCKS)
#define EACH_BLOCK for (int k = 0; k < STEP_BLOCKS; k++)

typedef struct
{
    __m512i block[STEP_BLOCKS];
} lanes_t;
typedef struct
{
    __mmask8 block[STEP_BLOCKS]; // one bit per lane
} choice_t;

#define LANEWISE(name, expression)                                                                 \
    static inline lanes_t name(lanes_t a, lanes_t b)                                               \
    {                                                                                              \
        lanes_t r;                                                                                 \
        EACH_BLOCK r.block[k] = expression(a.block[k], b.block[k]);                                \
        return r;                                                                                  \
    }
LANEWISE(l_add, _mm512_add_epi64)
LANEWISE(l_sub, _mm512_sub_epi64)
LANEWISE(l_and, _mm512_and_si512)
LANEWISE(l_or, _mm512_or_si512)
LANEWISE(l_mul_low, _mm512_mullo_epi64)
// Shifts by a count per lane; a count of 64 or more gives 0.
LANEWISE(l_shl_each, _mm512_sllv_epi64)
LANEWISE(l_shr_each, _mm512_srlv_epi64)
#undef LANEWISE

static inline lanes_t l_set(uint64_t x)
{
    lanes_t r;
    EACH_BLOCK r.block[k] = _mm512_set1_epi64((long long)x);
    return r;
}
// Shifts by one count; 64 or more gives 0 (the sign, for the signed one).
static inline lanes_t l_shl(lanes_t a, unsigned n)
{
    EACH_BLOCK a.block[k] = _mm512_sll_epi64(a.block[k], _mm_cvtsi32_si128((int)n));
    return a;
}
static inline lanes_t l_shr(lanes_t a, unsigned n)
{
    EACH_BLOCK a.block[k] = _mm512_srl_epi64(a.block[k], _mm_cvtsi32_si128((int)n));
    return a;
}
static inline lanes_t l_shr_signed(lanes_t a, unsigned n)
{
    EACH_BLOCK a.block[k] = _mm512_sra_epi64(a.block[k], _mm_cvtsi32_si128((int)n));
    return a;
}
// acc plus the low, or the high, 52 bits of the 104-bit product a b.
static inline lanes_t l_add_product_low(lanes_t acc, lanes_t a, lanes_t b)
{
    EACH_BLOCK acc.block[k] = _mm512_madd52lo_epu64(acc.block[k], a.block[k], b.block[k]);
    return acc;
}
static inline lanes_t l_add_product_high(lanes_t acc, lanes_t a, lanes_t b)
{
    EACH_BLOCK acc.block[k] = _mm512_madd52hi_epu64(acc.block[k], a.block[k], b.block[k]);
    return acc;
}
static inline choice_t l_less(lanes_t a, lanes_t b)
{
    choice_t c;
    EACH_BLOCK c.block[k] = _mm512_cmplt_epu64_mask(a.block[k], b.block[k]);
    return c;
}
static inline choice_t l_equal(lanes_t a, lanes_t b)
{
    choice_t c;
    EACH_BLOCK c.block[k] = _mm512_cmpeq_epu64_mask(a.block[k], b.block[k]);
    return c;
}
static inline lanes_t l_choose(choice_t c, lanes_t if_set, lanes_t otherwise)
{
    EACH_BLOCK otherwise.block[k] =
        _mm512_mask_mov_epi64(otherwise.block[k], c.block[k], if_set.block[k]);
    return otherwise;
}
static inline choice_t c_and(choice_t a, choice_t b)
{
    EACH_BLOCK a.block[k] &= b.block[k];
    return a;
}
static inline choice_t c_or(choice_t a, choice_t b)
{
    EACH_BLOCK a.block[k] |= b.block[k];
    return a;
}
// No lane, and every lane.
static inline choice_t c_none(void)
{
    choice_t c;
    EACH_BLOCK c.block[k] = 0;
    return c;
}
static inline choice_t c_all(void)
{
    choice_t c;
    EACH_BLOCK c.block[k] = 0xFF;
    return c;
}

// Word `index` of every candidate of STEP_BLOCKS consecutive blocks of
// `bytes` bytes: eight little-endian words from each.
static inline lanes_t l_load(const uint8_t *blocks, uint64_t bytes, uint64_t index, unsigned lane)
{
    (void)lane;
    lanes_t r;
    EACH_BLOCK r.block[k] = _mm512_loadu_si512(blocks + (uint64_t)k * bytes + 64 * index);
    return r;
}

// Write the accepted samples of each block to `out`, block after block and
// in the order of their candidates, `words` words each, and how many each
// block gave to `counts`. sample[w] holds word w of every candidate's.
static inline void l_store_accepted(uint64_t *out, uint64_t *counts, uint64_t words,
                                    const lanes_t *sample, choice_t accepted, unsigned lane)
{
    (void)lane;
    uint64_t at = 0;
    EACH_BLOCK
    {
        const uint64_t count = (uint64_t)__builtin_popcount(accepted.block[k]);
        for (uint64_t w = 0; w < words; w++)
        {
            uint64_t packed[8];
            _mm512_mask_compressstoreu_epi64(packed, accepted.block[k], sample[w].block[k]);
            for (uint64_t i = 0; i < count; i++)
                out[(at + i) * words + w] = packed[i];
        }
        counts[k] = count;
        at += count;
    }
}

#else

#define STEP_BLOCKS 1
#define LANES 1
typedef uint64_t lanes_t;
typedef uint64_t choice_t; // 0 or 1

static inline lanes_t l_set(uint64_t x) { return x; }
static inline lanes_t l_add(lanes_t a, lanes_t b) { return a + b; }
static inline lanes_t l_sub(lanes_t a, lanes_t b) { return a - b; }
static inline lanes_t l_and(lanes_t a, lanes_t b) { return a & b; }
static inline lanes_t l_or(lanes_t a, lanes_t b) { return a | b; }
static inline lanes_t l_mul_low(lanes_t a, lanes_t b) { return a * b; }
static inline lanes_t l_shl(lanes_t a, unsigned n) { return n < 64 ? a << n : 0; }
static inline lanes_t l_shr(lanes_t a, unsigned n) { return n < 64 ? a >> n : 0; }
static inline lanes_t l_shr_signed(lanes_t a, unsigned n)
{
    return (lanes_t)((int64_t)a >> (n < 64 ? n : 63));
}
// The count can depend on the candidate: no branch on it.
static inline lanes_t l_shl_each(lanes_t a, lanes_t n)
{
    return (a << (n & 63)) & (0 - (uint64_t)(n < 64));
}
static inline lanes_t l_shr_each(lanes_t a, lanes_t n)
{
    return (a >> (n & 63)) & (0 - (uint64_t)(n < 64));
}
static inline lanes_t l_add_product_low(lanes_t acc, lanes_t a, lanes_t b)
{
    return acc + ((a * b) & ((1ULL << 52) - 1));
}
static inline lanes_t l_add_product_high(lanes_t acc, lanes_t a, lanes_t b)
{
    return acc + (uint64_t)(((unsigned __int128)a * b) >> 52);
}
static inline choice_t l_less(lanes_t a, lanes_t b) { return a < b; }
static inline choice_t l_equal(lanes_t a, lanes_t b) { return a == b; }
static inline lanes_t l_choose(choice_t c, lanes_t if_set, lanes_t otherwise)
{
    const uint64_t mask = 0 - c;
    return (if_set & mask) | (otherwise & ~mask);
}
static inline choice_t c_and(choice_t a, choice_t b) { return a & b; }
static inline choice_t c_or(choice_t a, choice_t b) { return a | b; }
static inline choice_t c_none(void) { return 0; }
static inline choice_t c_all(void) { return 1; }

// Word `index` of candidate `lane` of a block.
static inline lanes_t l_load(const uint8_t *blocks, uint64_t bytes, uint64_t index, unsigned lane)
{
    (void)bytes;
    uint64_t word;
    memcpy(&word, blocks + 64 * index + 8 * lane, sizeof(word));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    return word;
}

// Write candidate `lane`'s sample after the counts[0] already in `out`, and
// count it when it is accepted: the next one overwrites a rejected one.
static inline void l_store_accepted(uint64_t *out, uint64_t *counts, uint64_t words,
                                    const lanes_t *sample, choice_t accepted, unsigned lane)
{
    if (lane == 0)
        counts[0] = 0;
    for (uint64_t w = 0; w < words; w++)
        out[counts[0] * words + w] = sample[w];
    counts[0] += accepted;
}

#endif

static inline lanes_t l_zero(void) { return l_set(0); }
// All ones in the chosen lanes, 0 in the others.
static inline lanes_t l_ones_where(choice_t c) { return l_choose(c, l_set(~0ULL), l_zero()); }

// --- Fixed-point numbers ---------------------------------------------------
//
// A number is LIMBS limbs of 52 bits, lowest first: an integer below
// 2^FRACTION read with a binary point. "Qi" below says that i of the bits
// are above the point, so the integer n stands for n / 2^(FRACTION - i).
// Every function returns limbs below 2^52 unless it says otherwise.

#define LIMBS 3
#define FRACTION (52 * LIMBS)
#define LIMB_MASK ((1ULL << 52) - 1)

typedef struct
{
    lanes_t limb[LIMBS];
} fixed_t;

static inline fixed_t f_zero(void)
{
    fixed_t r;
    for (int i = 0; i < LIMBS; i++)
        r.limb[i] = l_zero();
    return r;
}

static inline fixed_t f_constant(const uint64_t limbs[LIMBS])
{
    fixed_t r;
    for (int i = 0; i < LIMBS; i++)
        r.limb[i] = l_set(limbs[i]);
    return r;
}

// 2^bit.
static inline fixed_t f_power_of_two(int bit)
{
    fixed_t r = f_zero();
    r.limb[bit / 52] = l_set(1ULL << (bit % 52));
    return r;
}

// Move the carries, of either sign, up the limbs. The result is the number
// modulo 2^FRACTION.
static inline fixed_t f_carry(fixed_t a)
{
    lanes_t carry = l_zero();
    for (int i = 0; i < LIMBS; i++)
    {
        const lanes_t sum = l_add(a.limb[i], carry);
        a.limb[i] = l_and(sum, l_set(LIMB_MASK));
        carry = l_shr_signed(sum, 52);
    }
    return a;
}

static inline fixed_t f_add(fixed_t a, fixed_t b)
{
    for (int i = 0; i < LIMBS; i++)
        a.limb[i] = l_add(a.limb[i], b.limb[i]);
    return f_carry(a);
}

static inline fixed_t f_sub(fixed_t a, fixed_t b)
{
    for (int i = 0; i < LIMBS; i++)
        a.limb[i] = l_sub(a.limb[i], b.limb[i]);
    return f_carry(a);
}

// floor(a b / 2^FRACTION), or up to LIMBS less: the product's columns below
// the last one kept are not computed, and their carry is lost.
static inline fixed_t f_mul(fixed_t a, fixed_t b)
{
    lanes_t column[LIMBS + 1]; // columns LIMBS - 1 to 2 LIMBS - 1 of the product
    for (int k = 0; k <= LIMBS; k++)
        column[k] = l_zero();
    for (int i = 0; i < LIMBS; i++)
        for (int j = 0; j < LIMBS; j++)
        {
            const int low = i + j - (LIMBS - 1); // where the low half of a_i b_j goes
            if (low >= 0)
                column[low] = l_add_product_low(column[low], a.limb[i], b.limb[j]);
            if (low + 1 >= 0)
                column[low + 1] = l_add_product_high(column[low + 1], a.limb[i], b.limb[j]);
        }
    fixed_t r;
    lanes_t carry = l_shr(column[0], 52);
    for (int k = 1; k <= LIMBS; k++)
    {
        const lanes_t sum = l_add(column[k], carry);
        r.limb[k - 1] = l_and(sum, l_set(LIMB_MASK));
        carry = l_shr(sum, 52);
    }
    return r;
}

// a times an integer below 2^11 per lane. With `keep`, what passes
// 2^FRACTION stays in the top limb, for a shift right to bring back.
static inline fixed_t f_mul_small(fixed_t a, lanes_t k, int keep)
{
    lanes_t carry = l_zero();
    for (int i = 0; i < LIMBS; i++)
    {
        const lanes_t product = l_add(l_mul_low(a.limb[i], k), carry);
        a.limb[i] = (keep && i == LIMBS - 1) ? product : l_and(product, l_set(LIMB_MASK));
        carry = l_shr(product, 52);
    }
    return a;
}

// Shifts by 0 < n < 52. The top limb given to f_shr may pass 2^52; with
// `keep`, f_shl leaves what passes 2^FRACTION in the top limb.
static inline fixed_t f_shl(fixed_t a, unsigned n, int keep)
{
    fixed_t r;
    for (int i = LIMBS - 1; i >= 0; i--)
    {
        lanes_t moved = l_shl(a.limb[i], n);
        if (!(keep && i == LIMBS - 1))
            moved = l_and(moved, l_set(LIMB_MASK));
        r.limb[i] = i ? l_or(moved, l_shr(a.limb[i - 1], 52 - n)) : moved;
    }
    return r;
}

static inline fixed_t f_shr(fixed_t a, unsigned n)
{
    fixed_t r;
    for (int i = 0; i < LIMBS; i++)
    {
        r.limb[i] = l_shr(a.limb[i], n);
        if (i + 1 < LIMBS)
            r.limb[i] = l_or(r.limb[i], l_and(l_shl(a.limb[i + 1], 52 - n), l_set(LIMB_MASK)));
    }
    return r;
}

// A shift right by a count per lane, of any size. The top limb given may
// pass 2^52.
static inline fixed_t f_shr_each(fixed_t a, lanes_t n)
{
    fixed_t r = f_zero();
    for (int i = 0; i < LIMBS; i++)
        for (int j = i; j < LIMBS; j++)
        {
            // Limb j lands 52 (j - i) - n bits up in limb i: left when that
            // is positive, right when negative, and a count out of range
            // shifts everything out.
            const lanes_t up = l_sub(l_set(52ULL * (uint64_t)(j - i)), n);
            const lanes_t left = l_and(l_shl_each(a.limb[j], up), l_set(LIMB_MASK));
            const lanes_t right = l_shr_each(a.limb[j], l_sub(l_zero(), up));
            r.limb[i] = l_or(r.limb[i], l_or(left, right));
        }
    return r;
}

static inline fixed_t f_choose(choice_t c, fixed_t if_set, fixed_t otherwise)
{
    for (int i = 0; i < LIMBS; i++)
        otherwise.limb[i] = l_choose(c, if_set.limb[i], otherwise.limb[i]);
    return otherwise;
}

static inline choice_t f_less(fixed_t a, fixed_t b)
{
    choice_t less = c_none(), equal = c_all();
    for (int i = LIMBS - 1; i >= 0; i--)
    {
        less = c_or(less, c_and(equal, l_less(a.limb[i], b.limb[i])));
        equal = c_and(equal, l_equal(a.limb[i], b.limb[i]));
    }
    return less;
}

// table[index] for an index from 0 to 7 per lane. Every entry is read.
static inline fixed_t f_lookup(const uint64_t table[8][LIMBS], lanes_t index)
{
    fixed_t r = f_zero();
    for (uint64_t entry = 0; entry < 8; entry++)
        r = f_choose(l_equal(index, l_set(entry)), f_constant(table[entry]), r);
    return r;
}

// coefficients[0] + coefficients[1] x + ... for x in Q0, coefficients and
// result in Q1.
static inline fixed_t f_polynomial(const uint64_t coefficients[][LIMBS], int terms, fixed_t x)
{
    fixed_t p = f_constant(coefficients[terms - 1]);
    for (int j = terms - 2; j >= 0; j--)
        p = f_add(f_constant(coefficients[j]), f_mul(p, x));
    return p;
}

// --- Constants -------------------------------------------------------------
//
// All rounded down to FRACTION bits. EXP_EVEN[j] is 1 / (2 j)! and
// EXP_ODD[j] is 1 / (2 j + 1)!, both in Q1; POWERS_OF_HALF_EIGHTHS[i] is
// 2^(-i / 8) in Q1.
//
// A base table holds floor(2^FRACTION Pr[z0 > i]) at entry i, for a Gaussian
// on the non-negative integers: z0 has a probability proportional to
// exp(-z0^2 / 8) in BASE_2 (parameter 2), and to exp(-z0^2 / 16) in
// BASE_2_SQRT_2 (parameter 2 sqrt(2)).

#define EXP_TERMS 12
static const uint64_t EIGHT_OVER_LN2[LIMBS] = {0x1d3e88eb577aaULL, 0x0bbbe87fed069ULL,
                                               0xb8aa3b295c17fULL}; // Q4
static const uint64_t LN2_OVER_8[LIMBS] = {0x7e5ed5e81e686ULL, 0xf35793c767300ULL,
                                           0x162e42fefa39eULL}; // Q0
static const uint64_t POWERS_OF_HALF_EIGHTHS[8][LIMBS] = {
    {0x0000000000000ULL, 0x0000000000000ULL, 0x8000000000000ULL},
    {0x372a7d627d567ULL, 0xc976816bad9b8ULL, 0x75606373ee921ULL},
    {0x169fef0eb99d7ULL, 0x57a1cd345dcc8ULL, 0x6ba27e656b4ebULL},
    {0x6ecf9bb587c9cULL, 0xd6e9f156864b2ULL, 0x62b39508aa836ULL},
    {0xa55f4f8eb7b05ULL, 0x2422cbec4d9baULL, 0x5a827999fcef3ULL},
    {0x88380d8ee8b85ULL, 0xc750e5ebfb10bULL, 0x52ff6b54d8a89ULL},
    {0x217b7b2f09cd0ULL, 0x4b7a356918c17ULL, 0x4c1bf828c6dc5ULL},
    {0x529e480d5427fULL, 0xb737df23143acULL, 0x45cae0f1f545eULL},
};
static const uint64_t EXP_EVEN[EXP_TERMS][LIMBS] = {
    {0x0000000000000ULL, 0x0000000000000ULL, 0x8000000000000ULL},
    {0x0000000000000ULL, 0x0000000000000ULL, 0x4000000000000ULL},
    {0x5555555555555ULL, 0x5555555555555ULL, 0x0555555555555ULL},
    {0x2d82d82d82d82ULL, 0x82d82d82d82d8ULL, 0x002d82d82d82dULL},
    {0x00d00d00d00d0ULL, 0xd00d00d00d00dULL, 0x0000d00d00d00ULL},
    {0xa7d4ccf1c96c3ULL, 0xf13eb8e5de02dULL, 0x0000024fc9f6eULL},
    {0xa61eb3fa12fb0ULL, 0xbfe3625ed5136ULL, 0x000000047bb63ULL},
    {0xb7c5177e8f93aULL, 0xd2a301f27482eULL, 0x00000000064e5ULL},
    {0x76195ac3ba32bULL, 0x9fcf9ccee07c4ULL, 0x000000000006bULL},
    {0xdeec01221a8b0ULL, 0x5a09e18ee5f65ULL, 0x0000000000000ULL},
    {0x44a0f5395a57fULL, 0x003ca85748040ULL, 0x0000000000000ULL},
    {0xff0a528a19216ULL, 0x0000219c72db6ULL, 0x0000000000000ULL},
};
static const uint64_t EXP_ODD[EXP_TERMS][LIMBS] = {
    {0x0000000000000ULL, 0x0000000000000ULL, 0x8000000000000ULL},
    {0x5555555555555ULL, 0x5555555555555ULL, 0x1555555555555ULL},
    {0x1111111111111ULL, 0x1111111111111ULL, 0x0111111111111ULL},
    {0x0680680680680ULL, 0x8068068068068ULL, 0x0006806806806ULL},
    {0x8e500171de3a5ULL, 0x6c7338faac1c8ULL, 0x0000171de3a55ULL},
    {0xc9706fb8e3c40ULL, 0xfea89c71fce8fULL, 0x00000035cc8acULL},
    {0x0cc748ebda134ULL, 0x84ea1b425f28eULL, 0x0000000058491ULL},
    {0x6195ac3ba32bfULL, 0xfcf9ccee07c47ULL, 0x00000000006b9ULL},
    {0xac981465ddc6bULL, 0x54b1dc0c2b529ULL, 0x0000000000006ULL},
    {0x5c93287b0edeeULL, 0x04bd26d1a0505ULL, 0x0000000000000ULL},
    {0xeae317de28df9ULL, 0x0002e371dedb9ULL, 0x0000000000000ULL},
    {0x163819d97b870ULL, 0x000001761b413ULL, 0x0000000000000ULL},
};
#define BASE_2_LENGTH 29
static const uint64_t BASE_2[BASE_2_LENGTH][LIMBS] = {
    {0xbfd6de871df24ULL, 0x4441027f340efULL, 0xaadad36d39cf6ULL},
    {0xd5a0070052a02ULL, 0x75bb124c93e39ULL, 0x5fb6e3226f2d2ULL},
    {0x1d229dba5a35dULL, 0xf2d3508c744b4ULL, 0x2c123b9bf6e48ULL},
    {0xa045ed30e4558ULL, 0x8a3860c5768faULL, 0x106db9fb4da95ULL},
    {0x2e68a439fae19ULL, 0xb42a08cf4a872ULL, 0x04e7ccbcf5626ULL},
    {0x524f36db70a15ULL, 0xf897581252b37ULL, 0x012a1948bafa2ULL},
    {0x11d187bf2dd24ULL, 0x8282397879993ULL, 0x0037f43b96999ULL},
    {0x7d5246aaa8592ULL, 0xcb7864893d5acULL, 0x000845dd65172ULL},
    {0x84300c433f957ULL, 0xc8028bd20b680ULL, 0x0000f5f52a07bULL},
    {0x188b421f59d94ULL, 0xa09d2660a8098ULL, 0x00001663e71beULL},
    {0x82eadfbbc87c8ULL, 0xfc09587842d06ULL, 0x0000019861545ULL},
    {0x14a0c2151fe50ULL, 0xb3b039dbe0d46ULL, 0x00000016bed9dULL},
    {0x86ab7399a9d45ULL, 0x420f92684daa0ULL, 0x00000000fd4f5ULL},
    {0x7edcba8816f1fULL, 0x006fdde38b63dULL, 0x000000000899fULL},
    {0x68d5319d30c88ULL, 0x4885125584a4bULL, 0x00000000003a5ULL},
    {0xdeaf07c586e4eULL, 0x47b0f27e74fd5ULL, 0x0000000000013ULL},
    {0x777bcd188c742ULL, 0x4f7db2d266550ULL, 0x0000000000000ULL},
    {0xc0251544dd563ULL, 0x00ff72ba5d4feULL, 0x0000000000000ULL},
    {0xb21dbad6364f3ULL, 0x00027fb63a4e3ULL, 0x0000000000000ULL},
    {0x6e75c0e444154ULL, 0x000004e040ad9ULL, 0x0000000000000ULL},
    {0xda19e41649574ULL, 0x00000007699feULL, 0x0000000000000ULL},
    {0xab862c8c22966ULL, 0x0000000008c75ULL, 0x0000000000000ULL},
    {0x947b43895dcebULL, 0x0000000000081ULL, 0x0000000000000ULL},
    {0x5d1de16f2cecaULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x00341eb1b83edULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x000016b8e913fULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x00000007b72acULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x00000000020a5ULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x0000000000006ULL, 0x0000000000000ULL, 0x0000000000000ULL},
};

#define BASE_2_SQRT_2_LENGTH 41
static const uint64_t BASE_2_SQRT_2[BASE_2_SQRT_2_LENGTH][LIMBS] = {
    {0x2e2ae8b982bffULL, 0x459265bd8e462ULL, 0xc0b5e6576bde5ULL},
    {0xb06f3ce3fc707ULL, 0x19ae0fedef3d0ULL, 0x85416f676a093ULL},
    {0x11ad8ca873125ULL, 0xa5d23db402491ULL, 0x53f73a114a3edULL},
    {0xde6fff89841fcULL, 0xbbba32315cab4ULL, 0x2fe78c63630feULL},
    {0x6416e6e51feddULL, 0xa1cc406abd9ebULL, 0x189f20f9ee426ULL},
    {0x78fa5f3f7c0c9ULL, 0x7a8c22e12287dULL, 0x0b5afbeea18daULL},
    {0xbfd03dede30c3ULL, 0x5c3f07582cfbaULL, 0x04af4b9969136ULL},
    {0x25eeccce97ec8ULL, 0x697447edaee53ULL, 0x01b98353d619cULL},
    {0x4684e0bec8931ULL, 0x15c90ea7c5086ULL, 0x0090c2dcc1798ULL},
    {0x1a594478988f8ULL, 0x140d2be8b74beULL, 0x002a34dcfffb0ULL},
    {0x21652a228edffULL, 0x5b750b1da6dcaULL, 0x000aedd890f8cULL},
    {0x75a93eea8f5d1ULL, 0x57bcfb099cc60ULL, 0x000282c9572e1ULL},
    {0x92bcf6520e127ULL, 0xf3db9098fc76fULL, 0x000082ea3d173ULL},
    {0xfffc2608a709aULL, 0x3bd4a3186e2b6ULL, 0x0000179ef361fULL},
    {0x99bc7d7c87146ULL, 0xe4e0f4e64804cULL, 0x000003c6036a5ULL},
    {0x6dffe76be106fULL, 0x8e64fefc1b603ULL, 0x0000008892b7cULL},
    {0x6f515915a585fULL, 0xef34d941e6fe6ULL, 0x0000001114b75ULL},
    {0xde2d931ef3826ULL, 0xeea52aa0cf3f2ULL, 0x00000001e3a24ULL},
    {0x61d172849b6b7ULL, 0x41bc6242851dcULL, 0x000000002f4a8ULL},
    {0xe86fa5d784c14ULL, 0x7c5501b71a488ULL, 0x0000000004165ULL},
    {0xc1cd5749901a3ULL, 0xa6abda9577420ULL, 0x00000000004feULL},
    {0x432619b6f73ffULL, 0x490895a631fb9ULL, 0x0000000000056ULL},
    {0x927b59d55580fULL, 0x24cea461bb7a9ULL, 0x0000000000005ULL},
    {0xd4df2b6d35909ULL, 0x455689e51bc78ULL, 0x0000000000000ULL},
    {0x811cdbc84d601ULL, 0x03397f49e93a9ULL, 0x0000000000000ULL},
    {0x79b61b4cb0d6eULL, 0x0021e70a3cbe5ULL, 0x0000000000000ULL},
    {0xdb1479ffd8ee0ULL, 0x00013abf71fcdULL, 0x0000000000000ULL},
    {0xa412b68d6c305ULL, 0x00000a141976aULL, 0x0000000000000ULL},
    {0xa8178b8269fe9ULL, 0x00000048f1748ULL, 0x0000000000000ULL},
    {0x799d30d6af79aULL, 0x00000001d2152ULL, 0x0000000000000ULL},
    {0xd7e3e3587a231ULL, 0x000000000a451ULL, 0x0000000000000ULL},
    {0x4001588c8f43cULL, 0x0000000000332ULL, 0x0000000000000ULL},
    {0x0ccb704969f34ULL, 0x000000000000eULL, 0x0000000000000ULL},
    {0x3684198fc912dULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x00bab6faac7aeULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x000234741d28dULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x000005e221cafULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x0000000ddb1bdULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x000000001ccd2ULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x000000000034dULL, 0x0000000000000ULL, 0x0000000000000ULL},
    {0x0000000000005ULL, 0x0000000000000ULL, 0x0000000000000ULL},
};

// The table and its length for each value of DiscreteGaussianRejection.base.
static const uint64_t (*const BASE_TABLES[2])[LIMBS] = {BASE_2, BASE_2_SQRT_2};
static const int BASE_LENGTHS[2] = {BASE_2_LENGTH, BASE_2_SQRT_2_LENGTH};

// --- One block of candidates -----------------------------------------------

static uint64_t unsigned_words(uint64_t scale_bits) { return (scale_bits + 63) / 64; }

uint64_t discrete_gaussian_rejection_sample_words(uint64_t scale_bits)
{
    // |sample| <= (BASE_2_SQRT_2_LENGTH + 1) 2^scale_bits < 2^(scale_bits + 6).
    return (scale_bits + 7 + 63) / 64;
}

uint64_t discrete_gaussian_rejection_block_bytes(uint64_t scale_bits)
{
    return 64 * (2 * LIMBS + unsigned_words(scale_bits));
}

// The candidates of STEP_BLOCKS blocks in the lanes (candidate `lane` of one
// block, with one lane): which are accepted, and word w of every
// candidate's sample in sample[w].
static inline choice_t candidates(lanes_t *sample, const DiscreteGaussianRejection *parameters,
                                  const uint8_t *blocks, unsigned lane)
{
    const uint64_t bytes = discrete_gaussian_rejection_block_bytes(parameters->scale_bits);
    const uint64_t scale_bits = parameters->scale_bits, u_words = unsigned_words(scale_bits);
    const lanes_t limb_mask = l_set(LIMB_MASK), one = l_set(1), zero = l_zero();

    // z0 from the base table, and the side of 0 the candidate is on.
    const lanes_t first = l_load(blocks, bytes, 0, lane);
    const choice_t positive = l_equal(l_and(l_shr(first, 52), one), one);
    fixed_t draw;
    draw.limb[0] = l_and(first, limb_mask);
    for (uint64_t i = 1; i < LIMBS; i++)
        draw.limb[i] = l_and(l_load(blocks, bytes, i, lane), limb_mask);
    lanes_t z0 = zero;
    const uint64_t (*table)[LIMBS] = BASE_TABLES[parameters->base];
    for (int i = 0; i < BASE_LENGTHS[parameters->base]; i++)
        z0 = l_sub(z0, l_ones_where(f_less(draw, f_constant(table[i]))));

    // u below 2^scale_bits, and c = u / 2^scale_bits in Q1: bit t of u is
    // bit FRACTION - 1 - scale_bits + t of c. Bits of u below c's last are
    // left out of c.
    lanes_t u[u_words ? u_words : 1];
    u[0] = zero;
    for (uint64_t w = 0; w < u_words; w++)
        u[w] = l_load(blocks, bytes, LIMBS + w, lane);
    if (scale_bits % 64)
        u[u_words - 1] = l_and(u[u_words - 1], l_set((1ULL << (scale_bits % 64)) - 1));
    fixed_t c = f_zero();
    for (int i = 0; i < LIMBS; i++)
        for (uint64_t w = 0; w < u_words; w++)
        {
            // Bit 0 of limb i is bit `from` of u, which is bit `offset` of word w.
            const int64_t from = 52 * (int64_t)i - ((int64_t)FRACTION - 1 - (int64_t)scale_bits);
            const int64_t offset = from - 64 * (int64_t)w;
            if (offset >= 0 && offset < 64)
                c.limb[i] = l_or(c.limb[i], l_and(l_shr(u[w], (unsigned)offset), limb_mask));
            else if (offset < 0 && offset > -52)
                c.limb[i] = l_or(c.limb[i], l_and(l_shl(u[w], (unsigned)-offset), limb_mask));
        }

    // The candidate is z = z0 + 1 or z = -z0, at distance z0 + f from c:
    // f = 1 - c or f = c, in Q1. With B = 1/8 or 1/16, the base's
    // 1 / (2 parameter^2), its exponent is
    //   x = (z - c)^2 / (2 sigma0^2) - B z0^2
    //     = z0^2 (1 / (2 sigma0^2) - B) + (2 z0 f + f^2) / (2 sigma0^2),
    // below 120 for either base, in Q7.
    const fixed_t f = f_choose(positive, f_sub(f_power_of_two(FRACTION - 1), c), c);
    const fixed_t twice_z0_f = f_shr(f_mul_small(f, l_shl(z0, 1), 1), 6); // Q7
    const fixed_t cross = f_add(twice_z0_f, f_shr(f_mul(f, f), 5));       // Q7
    // The first term from the constant in Q0, so that z0^2 multiplies a
    // rounding error of 2^-156 and not one of the exponent's last place.
    const fixed_t squares = f_shr(
        f_mul_small(f_constant(parameters->inverse_twice_variance_excess), l_mul_low(z0, z0), 1),
        7); // Q7
    const fixed_t x =
        f_add(squares, f_mul(cross, f_constant(parameters->inverse_twice_variance))); // Q7

    // exp(-x) = 2^-(s / 8) exp(-r) for s = floor(8 x / ln 2), below 1400,
    // and r below (ln 2) / 8.
    const lanes_t s =
        l_shr(f_mul(x, f_constant(EIGHT_OVER_LN2)).limb[LIMBS - 1], 52 - 11); // of a Q11
    // s (ln 2) / 8 from the constant in Q0, as for the squares above.
    const fixed_t multiple = f_shr(f_mul_small(f_constant(LN2_OVER_8), s, 1), 7); // Q7
    const fixed_t r = f_shl(f_sub(x, multiple), 7, 0);                            // Q0
    const fixed_t r2 = f_mul(r, r);
    // exp(-r) as the even terms of its series less the odd ones, in Q1.
    const fixed_t exp_r = f_sub(f_polynomial(EXP_EVEN, EXP_TERMS, r2),
                                f_mul(f_polynomial(EXP_ODD, EXP_TERMS, r2), r));
    const fixed_t partial =
        f_mul(exp_r, f_lookup(POWERS_OF_HALF_EIGHTHS, l_and(s, l_set(7)))); // Q2
    // The probability in Q0. It can be 2^FRACTION, for x = 0: the top limb
    // then passes 2^52 and every uniform number is below it.
    const fixed_t threshold = f_shr_each(f_shl(partial, 2, 1), l_shr(s, 3));
    fixed_t uniform;
    for (uint64_t i = 0; i < LIMBS; i++)
        uniform.limb[i] = l_and(l_load(blocks, bytes, LIMBS + u_words + i, lane), limb_mask);
    const choice_t accepted = f_less(uniform, threshold);

    // The sample z 2^scale_bits - u, as sample_words words in two's
    // complement.
    const lanes_t z = l_choose(positive, l_add(z0, one), l_sub(zero, z0));
    const uint64_t words = discrete_gaussian_rejection_sample_words(scale_bits);
    const uint64_t whole = scale_bits / 64;
    const unsigned part = (unsigned)(scale_bits % 64);
    choice_t borrow = c_none();
    for (uint64_t w = 0; w < words; w++)
    {
        // Word w of z 2^scale_bits.
        lanes_t shifted = zero;
        if (w == whole)
            shifted = l_shl(z, part);
        else if (w > whole)
            shifted = l_shr_signed(z, w == whole + 1 && part ? 64 - part : 63);
        const lanes_t low = w < u_words ? u[w] : zero;
        sample[w] = l_sub(l_sub(shifted, low), l_and(l_ones_where(borrow), one));
        borrow = c_or(l_less(shifted, low), c_and(l_equal(shifted, low), borrow));
    }
    return accepted;
}

// Compute the accepted samples of STEP_BLOCKS consecutive blocks into
// `out`, which has room for 8 STEP_BLOCKS of them, block after block.
// counts[k] is how many block k gave.
static void step(uint64_t *out, uint64_t counts[STEP_BLOCKS],
                 const DiscreteGaussianRejection *parameters, const uint8_t *blocks)
{
    const uint64_t words = discrete_gaussian_rejection_sample_words(parameters->scale_bits);
    lanes_t sample[words];
    for (unsigned lane = 0; lane < 8 * STEP_BLOCKS; lane += LANES)
    {
        const choice_t accepted = candidates(sample, parameters, blocks, lane);
        l_store_accepted(out, counts, words, sample, accepted, lane);
    }
}

uint64_t discrete_gaussian_rejection_from_block(uint64_t *out,
                                                const DiscreteGaussianRejection *parameters,
                                                const uint8_t *block)
{
    const uint64_t words = discrete_gaussian_rejection_sample_words(parameters->scale_bits);
    const uint64_t bytes = discrete_gaussian_rejection_block_bytes(parameters->scale_bits);
    // The step takes STEP_BLOCKS blocks: the block, repeated.
    uint8_t blocks[STEP_BLOCKS * bytes];
    uint64_t samples[8 * STEP_BLOCKS * words], counts[STEP_BLOCKS];
    for (int k = 0; k < STEP_BLOCKS; k++)
        memcpy(blocks + (uint64_t)k * bytes, block, bytes);
    step(samples, counts, parameters, blocks);
    memcpy(out, samples, counts[0] * words * sizeof(uint64_t));
    return counts[0];
}

// --- Streams of blocks -----------------------------------------------------

// A source of blocks: fill `blocks` with the `count` blocks of `bytes` bytes
// from number `first` on.
typedef void (*BlockSource)(uint8_t *blocks, uint64_t bytes, uint64_t first, uint64_t count,
                            const void *state);

// The bytes of one read of a source, at most. A read of the entropy stream
// starts from a fresh seed, which costs far more than the bytes of a short
// read.
#define BYTES_PER_READ (1 << 16)

static void sample_from(uint64_t *out, uint64_t count, const DiscreteGaussianRejection *parameters,
                        BlockSource source, const void *state)
{
    assert(parameters->scale_bits <= DISCRETE_GAUSSIAN_REJECTION_MAX_SCALE_BITS);
    const uint64_t words = discrete_gaussian_rejection_sample_words(parameters->scale_bits);
    const uint64_t bytes = discrete_gaussian_rejection_block_bytes(parameters->scale_bits);
    // Whole steps, and at least one.
    const uint64_t fit = BYTES_PER_READ / (STEP_BLOCKS * bytes);
    const uint64_t most = STEP_BLOCKS * (fit ? fit : 1);
    uint8_t *blocks = NULL;
    uint64_t held = 0;
    uint64_t accepted[8 * STEP_BLOCKS * words], counts[STEP_BLOCKS];
    for (uint64_t done = 0, next = 0; done < count;)
    {
        // Enough blocks for the samples still to draw if half the
        // candidates are accepted, which is below the lowest rate.
        uint64_t wanted = (count - done) / 4 + 1;
        wanted += (STEP_BLOCKS - wanted % STEP_BLOCKS) % STEP_BLOCKS;
        wanted = wanted < most ? wanted : most;
        if (wanted > held)
        {
            free(blocks);
            blocks = (uint8_t *)safe_malloc(wanted * bytes);
            held = wanted;
        }
        source(blocks, bytes, next, wanted, state);
        for (uint64_t b = 0; b < wanted && done < count; b += STEP_BLOCKS)
        {
            // The samples of the last step are taken in their order until
            // `count` is reached.
            step(accepted, counts, parameters, blocks + b * bytes);
            uint64_t got = 0;
            for (int k = 0; k < STEP_BLOCKS; k++)
                got += counts[k];
            const uint64_t kept = got < count - done ? got : count - done;
            memcpy(out + done * words, accepted, kept * words * sizeof(uint64_t));
            done += kept;
        }
        next += wanted;
    }
    free(blocks);
}

static void entropy_blocks(uint8_t *blocks, uint64_t bytes, uint64_t first, uint64_t count,
                           const void *state)
{
    (void)first;
    (void)state;
    generate_random_bytes(count * bytes, blocks);
}

void discrete_gaussian_rejection_from_entropy(uint64_t *out, uint64_t count,
                                              const DiscreteGaussianRejection *parameters)
{
    sample_from(out, count, parameters, entropy_blocks, NULL);
}

// The context a seed is expanded under for this sampler (prng_seeded_bytes).
// It identifies this way of turning a seed into samples.
static const char SEED_CONTEXT[] = "vfhe 2026-12-27 discrete Gaussian by rejection from a seed";

typedef struct
{
    const uint8_t *seed;
    uint64_t seed_len;
} Seed;

static void seeded_blocks(uint8_t *blocks, uint64_t bytes, uint64_t first, uint64_t count,
                          const void *state)
{
    const Seed *seed = (const Seed *)state;
    prng_seeded_bytes(blocks, count * bytes, first * bytes, SEED_CONTEXT, seed->seed,
                      seed->seed_len);
}

void discrete_gaussian_rejection_from_seed(uint64_t *out, uint64_t count,
                                           const DiscreteGaussianRejection *parameters,
                                           const uint8_t *seed, uint64_t seed_len)
{
    const Seed state = {seed, seed_len};
    sample_from(out, count, parameters, seeded_blocks, &state);
}

// --- The constants, for checking ---------------------------------------------

uint64_t discrete_gaussian_rejection_base_length(uint64_t base)
{
    return (uint64_t)BASE_LENGTHS[base];
}

void discrete_gaussian_rejection_base_entry(uint64_t limbs[3], uint64_t base, uint64_t index)
{
    memcpy(limbs, BASE_TABLES[base][index], LIMBS * sizeof(uint64_t));
}
