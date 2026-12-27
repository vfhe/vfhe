// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
#include "mlwe.h"
#include "alloc.h"
#include <crypto.h>

// Generates a sparse ternary array with Hamming Weight h, balanced (h/2 ones and h/2 negative ones)
void gen_sparse_ternary_array_modq(uint64_t *out, uint64_t size, uint64_t h, uint64_t q)
{
    memset(out, 0, sizeof(uint64_t) * size);
    uint64_t hw = 0, val = 1, *rnd_buffer;
    const uint64_t buffer_size = h * 10;
    rnd_buffer = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * buffer_size);
    while (hw < h)
    {
        generate_uniform_below(rnd_buffer, buffer_size, size);
        uint64_t i = 0;
        while (i < buffer_size && hw < h)
        {
            const uint64_t idx = rnd_buffer[i++];
            if (out[idx])
                continue;
            out[idx] = (uint64_t)((q + (int64_t)val) % q);
            val = -val;
            hw++;
        }
    }
    free(rnd_buffer);
#ifndef NDEBUG
    uint64_t hw_check = 0, sum_check = 0;
    for (size_t i = 0; i < size; i++)
    {
        sum_check += out[i];
        hw_check += (out[i] != 0);
    }
    assert(hw_check == h);
    assert((sum_check % q) == 0);
#endif
}

// The modulus of limb `i` of an object over `mask`: the prime at the mask's
// i-th set bit.
static Modulus lwe_limb_mod(RNS_Base base, uint64_t mask, uint64_t i)
{
    const int idx = rns_mask_get_active_index(mask, i);
    assert(idx >= 0);
    return base->mods[idx];
}

LWE_Key lwe_alloc_key(uint64_t n, uint64_t mask, RNS_Base base)
{
    const uint64_t l = rns_mask_to_l(mask);
    LWE_Key key = (LWE_Key)safe_malloc(sizeof(*key));
    key->s = (uint64_t **)safe_malloc(sizeof(uint64_t *) * l);
    for (size_t i = 0; i < l; i++)
    {
        key->s[i] = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * n);
    }
    key->n = n;
    key->l = l;
    key->mask = mask;
    key->base = base;
    memset(&key->error, 0, sizeof(key->error));
    return key;
}

LWE lwe_alloc_sample(uint64_t n, uint64_t mask, RNS_Base base)
{
    const uint64_t l = rns_mask_to_l(mask);
    LWE c = (LWE)safe_malloc(sizeof(*c));
    c->a = (uint64_t **)safe_malloc(sizeof(uint64_t *) * l);
    for (size_t i = 0; i < l; i++)
    {
        c->a[i] = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * n);
    }
    c->b = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * l);
    c->n = n;
    c->l = l;
    c->mask = mask;
    c->base = base;
    return c;
}

void free_lwe_sample(LWE c)
{
    for (size_t i = 0; i < c->l; i++)
    {
        free(c->a[i]);
    }
    free(c->a);
    free(c->b);
    free(c);
}

void free_lwe_key(LWE_Key key)
{
    for (size_t i = 0; i < key->l; i++)
    {
        free(key->s[i]);
    }
    free(key->s);
    integer_distribution_clear(&key->error);
    free(key);
}

void lwe_key_set_error(LWE_Key key, const IntegerDistribution *error)
{
    integer_distribution_clear(&key->error);
    if (error != NULL)
        integer_distribution_copy(&key->error, error);
}

LWE_Key lwe_new_key(uint64_t n, uint64_t mask, RNS_Base base, const IntegerDistribution *secret,
                    const IntegerDistribution *error)
{
    LWE_Key key = lwe_alloc_key(n, mask, base);
    int64_t *values = (int64_t *)safe_malloc(n * sizeof(int64_t));
    integer_distribution_sample_from_entropy(values, n, secret);
    for (size_t i = 0; i < n; i++)
    {
        const int64_t s_val = values[i];
        for (size_t j = 0; j < key->l; j++)
        {
            const Modulus mod = lwe_limb_mod(base, mask, j);
            key->s[j][i] = s_val < 0 ? negate_modq(-s_val, mod->q) : modq(s_val, mod);
        }
    }
    free(values);
    lwe_key_set_error(key, error);
    return key;
}

LWE_Key lwe_new_sparse_ternary_key(uint64_t n, uint64_t mask, RNS_Base base, uint64_t h,
                                   const IntegerDistribution *error)
{
    LWE_Key key = lwe_alloc_key(n, mask, base);
    uint64_t *tmp = (uint64_t *)safe_malloc(sizeof(uint64_t) * n);
    gen_sparse_ternary_array_modq(tmp, n, h, 3);
    for (size_t j = 0; j < key->l; j++)
    {
        const uint64_t q = lwe_limb_mod(base, mask, j)->q;
        for (size_t i = 0; i < n; i++)
        {
            if (tmp[i] == 1)
                key->s[j][i] = 1;
            else if (tmp[i] == 2)
                key->s[j][i] = q - 1;
            else
                key->s[j][i] = 0;
        }
    }
    free(tmp);
    lwe_key_set_error(key, error);
    return key;
}

void lwe_sample(LWE c, uint64_t *m, LWE_Key key)
{
    assert(c->mask == key->mask && c->n == key->n);
    assert(key->error.kind != INTEGER_DISTRIBUTION_NONE);
    uint64_t *as = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * key->n);
    int64_t e_val;
    integer_distribution_sample_from_entropy(&e_val, 1, &key->error);
    for (size_t i = 0; i < key->l; i++)
    {
        const Modulus mod = lwe_limb_mod(key->base, key->mask, i);
        const uint64_t q = mod->q;
        generate_uniform_below(c->a[i], key->n, q);

        uint64_t e = e_val < 0 ? negate_modq((uint64_t)(-e_val), q) : (uint64_t)e_val;

        mod_eltwise_mul(as, c->a[i], key->s[i], key->n, mod);
        uint64_t b = e;
        for (size_t j = 0; j < key->n; j++)
        {
            b = add_modq(b, as[j], q);
        }
        if (m)
            b = add_modq(b, m[i], q);
        c->b[i] = b;
    }
    free(as);
}

LWE lwe_new_sample(uint64_t *m, LWE_Key key)
{
    LWE c = lwe_alloc_sample(key->n, key->mask, key->base);
    lwe_sample(c, m, key);
    return c;
}

LWE lwe_new_trivial_sample(uint64_t *m, uint64_t n, uint64_t mask, RNS_Base base)
{
    LWE c = lwe_alloc_sample(n, mask, base);
    for (size_t i = 0; i < c->l; i++)
    {
        memset(c->a[i], 0, sizeof(uint64_t) * n);
        c->b[i] = m ? m[i] : 0;
    }
    return c;
}

void lwe_linear_decrypt(uint64_t *out, LWE c, LWE_Key key)
{
    assert(c->mask == key->mask && c->n == key->n);
    uint64_t *as = (uint64_t *)safe_aligned_malloc(sizeof(uint64_t) * key->n);
    for (size_t i = 0; i < key->l; i++)
    {
        const Modulus mod = lwe_limb_mod(key->base, key->mask, i);
        const uint64_t q = mod->q;
        mod_eltwise_mul(as, c->a[i], key->s[i], key->n, mod);
        uint64_t sum = 0;
        for (size_t j = 0; j < key->n; j++)
        {
            sum = add_modq(sum, as[j], q);
        }
        out[i] = sub_modq(c->b[i], sum, q);
    }
    free(as);
}

void lwe_subto(LWE out, LWE in)
{
    assert(out->n == in->n);
    assert(out->mask == in->mask);
    for (size_t i = 0; i < out->l; i++)
    {
        const Modulus mod = lwe_limb_mod(out->base, out->mask, i);
        mod_eltwise_sub(out->a[i], out->a[i], in->a[i], out->n, mod);
        out->b[i] = sub_modq(out->b[i], in->b[i], mod->q);
    }
}
