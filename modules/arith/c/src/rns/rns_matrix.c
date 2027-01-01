// SPDX-FileCopyrightText: 2026 The vfhe authors
// SPDX-License-Identifier: Apache-2.0
//
// Products of a matrix of ring elements by vectors of ring elements, in the mul domain: with
// entries anywhere in the ring (polynomial_matrix_mul_RNS_polynomial), and with entries in a
// subring Z_q[X^m] (polynomial_subring_matrix_mul_RNS_polynomial).
//
// Both split each residue row into coefficient tiles and the terms of the sums into blocks, so
// that the operands of one tile and one block stay in L2 while every output reads them. A parallel
// unit is a run of coefficients of one residue row; when those are too few for the threads, the
// outputs are split into ranges as well.
#include "arith.h"
#include "alloc.h"
#include "arith_internal.h"
#include "memory_pool.h"
#include <parallel.h>
#include <string.h>

// The operands of one tile and one block of terms, in bytes.
#define MATRIX_PANEL_BYTES (1 << 17)
// Products with fewer multiply-adds than this run on the calling thread.
#define MATRIX_SERIAL_WORK (1 << 17)

// How a product over `n_active` residue rows of N coefficients is cut into parallel units.
typedef struct
{
    uint64_t threads;
    uint64_t runs;   // runs of coefficients per residue row, of N / runs each
    uint64_t ranges; // ranges of outputs
} MatrixUnits;

// Runs hold at least `min_run` coefficients and there are at most `outputs` ranges.
static MatrixUnits matrix_units(uint64_t work, uint64_t n_active, uint64_t N, uint64_t min_run,
                                uint64_t outputs, uint64_t n_threads)
{
    MatrixUnits u = {1, 1, 1};
    u.threads = work < MATRIX_SERIAL_WORK ? 1 : vfhe_threads_for(n_threads, n_active * N);
    if (u.threads == 1)
        return u;
    while (n_active * u.runs < 4 * u.threads && N / (2 * u.runs) >= min_run)
        u.runs *= 2;
    if (n_active * u.runs < 2 * u.threads)
    {
        u.ranges = (2 * u.threads + n_active * u.runs - 1) / (n_active * u.runs);
        u.ranges = u.ranges < outputs ? u.ranges : outputs;
    }
    return u;
}

static uint64_t active_rows(uint64_t mask, uint64_t *active)
{
    uint64_t count = 0;
    for (uint64_t i = 0; i < 64; i++)
        if (mask & (1ULL << i))
            active[count++] = i;
    return count;
}

// ---- entries anywhere in the ring -----------------------------------------------------------

// The smallest coefficient tile, in 64-bit words, and the most columns of b in a panel that
// cannot hold them all.
#define MATRIX_TILE_MIN 128
#define MATRIX_PANEL_COLUMNS 8

typedef struct
{
    RNS_Polynomial *out;
    RNS_Polynomial const *a, *b;
    uint64_t rows, inner, cols;
    int accumulate;
    RNS_Base base;
    const uint64_t *active; // the residue rows computed
    MatrixUnits units;
    // The coefficient tile in 64-bit words, and the terms and columns of b per panel.
    uint64_t tile, block, col_block, blocks;
    // Row r of a has its terms (the t with an a that is not NULL), ascending, at terms[starts[r *
    // (blocks + 1)]] on; those of block k start at starts[r * (blocks + 1) + k].
    const uint32_t *terms;
    const uint64_t *starts;
    // Per active residue row, the row of a behind each of `terms`, and of every b and out.
    const uint8_t *const *a_rows, *const *b_rows;
    uint8_t *const *out_rows;
    uint64_t listed;
} RingMatrixProduct;

static void ring_matrix_unit(void *ctx, uint64_t unit)
{
    const RingMatrixProduct *p = (const RingMatrixProduct *)ctx;
    const uint64_t k = unit / (p->units.runs * p->units.ranges);
    const uint64_t run = unit / p->units.ranges % p->units.runs, range = unit % p->units.ranges;
    const uint64_t r0 = range * p->rows / p->units.ranges;
    const uint64_t r1 = (range + 1) * p->rows / p->units.ranges;
    const uint64_t row = p->active[k], cols = p->cols, inner = p->inner;
    const Modulus mod = p->base->mods[row];
    const ModWord word = rns_row_word(p->base, row);
    const uint64_t length = p->base->N / p->units.runs, begin = run * length, end = begin + length;
    // Tiles of the same bytes: more coefficients at a smaller word.
    const uint64_t step = p->tile * (sizeof(uint64_t) / word);
    const uint8_t *const *a_rows = p->a_rows + k * p->listed;
    const uint8_t *const *b_rows = p->b_rows + k * cols * inner;
    uint8_t *const *out_rows = p->out_rows + k * p->rows * cols;

    const size_t bytes = 2 * p->block * sizeof(void *);
    const uint8_t **x = (const uint8_t **)mempool_aligned_malloc(bytes), **y = x + p->block;
    for (uint64_t start = begin; start < end; start += step)
    {
        const uint64_t len = end - start < step ? end - start : step, at = start * word;
        for (uint64_t block = 0; block < p->blocks; block++)
            for (uint64_t c0 = 0; c0 < cols; c0 += p->col_block)
            {
                const uint64_t c1 = c0 + p->col_block < cols ? c0 + p->col_block : cols;
                for (uint64_t r = r0; r < r1; r++)
                {
                    const uint64_t *starts = p->starts + r * (p->blocks + 1);
                    const uint64_t from = starts[block], count = starts[block + 1] - from;
                    // Addresses only: one per term, for a tile of multiply-adds each.
                    for (uint64_t t = 0; t < count; t++)
                        x[t] = a_rows[from + t] + at;
                    for (uint64_t c = c0; c < c1; c++)
                    {
                        void *o = out_rows[r * cols + c] + at;
                        if (block == 0 && !p->accumulate)
                            memset(o, 0, len * word);
                        if (count == 0)
                            continue;
                        for (uint64_t t = 0; t < count; t++)
                            y[t] = b_rows[c * inner + p->terms[from + t]] + at;
                        RNS_KERNEL(word, mod_eltwise_inner_product_addto, o, (void *)x, (void *)y,
                                   count, len, mod);
                    }
                }
            }
    }
    mempool_free(x, bytes);
}

// One output over a ring that does not split fully, where a product is a convolution of blocks:
// term by term.
static void ring_matrix_output(void *ctx, uint64_t i)
{
    const RingMatrixProduct *p = (const RingMatrixProduct *)ctx;
    const uint64_t r = i / p->cols, c = i % p->cols;
    struct _RNS_Polynomial a_view, b_view, out_view;
    const uint64_t mask = p->out[0]->rns_mask;
    RNS_Polynomial out = polynomial_RNS_view(&out_view, p->out[i], mask);
    int started = p->accumulate;
    for (uint64_t t = 0; t < p->inner; t++)
    {
        if (p->a[r * p->inner + t] == NULL)
            continue;
        RNS_Polynomial a = polynomial_RNS_view(&a_view, p->a[r * p->inner + t], mask);
        RNS_Polynomial b = polynomial_RNS_view(&b_view, p->b[c * p->inner + t], mask);
        if (started)
            polynomial_mul_addto_RNS_polynomial(out, a, b);
        else
            polynomial_mul_RNS_polynomial(out, a, b);
        started = 1;
    }
    if (!started)
        polynomial_RNS_zero(out);
}

static void ring_matrix_product(RNS_Polynomial *out, RNS_Polynomial const *a,
                                RNS_Polynomial const *b, uint64_t rows, uint64_t inner,
                                uint64_t cols, int accumulate, uint64_t n_threads)
{
    if (rows == 0 || cols == 0)
        return;
    assert(inner < (1ULL << 32));
    uint64_t active[64];
    const uint64_t n_active = active_rows(out[0]->rns_mask, active);
    RingMatrixProduct p = {.out = out,
                           .a = a,
                           .b = b,
                           .rows = rows,
                           .inner = inner,
                           .cols = cols,
                           .accumulate = accumulate,
                           .base = out[0]->base,
                           .active = active};
    if (n_active == 0)
        return;
    if (p.base->split_degree != 1)
    {
        vfhe_parallel_for(rows * cols, n_threads, ring_matrix_output, &p);
        return;
    }
    const uint64_t N = p.base->N;

    // All of b's operands in one panel when a tile of the least size allows it, else blocks of
    // terms and of columns.
    p.block = inner > 0 ? inner : 1;
    p.col_block = cols;
    const uint64_t panel = MATRIX_PANEL_BYTES / sizeof(uint64_t);
    if (cols * p.block * MATRIX_TILE_MIN > panel)
    {
        p.col_block = cols < MATRIX_PANEL_COLUMNS ? cols : MATRIX_PANEL_COLUMNS;
        const uint64_t block = panel / (p.col_block * MATRIX_TILE_MIN);
        p.block = block < p.block ? block : p.block;
    }
    p.tile = panel / (p.col_block * p.block);
    p.tile -= p.tile % MATRIX_TILE_MIN;
    p.blocks = inner == 0 ? 1 : (inner + p.block - 1) / p.block;

    // The loops from here to the parallel one move no coefficient. They list the terms of a and the
    // addresses of the rows of a, b and out: rows * inner + cols * inner + rows * cols steps per
    // prime, where the product takes N multiply-adds per term and column.
    const size_t term_bytes = (rows * inner + 1) * sizeof(uint32_t);
    const size_t start_bytes = rows * (p.blocks + 1) * sizeof(uint64_t);
    uint32_t *terms = (uint32_t *)mempool_aligned_malloc(term_bytes);
    uint64_t *starts = (uint64_t *)mempool_aligned_malloc(start_bytes);
    for (uint64_t r = 0; r < rows; r++)
    {
        for (uint64_t t = 0; t < inner; t++)
        {
            if (t % p.block == 0)
                starts[r * (p.blocks + 1) + t / p.block] = p.listed;
            if (a[r * inner + t] != NULL)
                terms[p.listed++] = (uint32_t)t;
        }
        if (inner == 0)
            starts[r * (p.blocks + 1)] = p.listed;
        starts[r * (p.blocks + 1) + p.blocks] = p.listed;
    }
    p.terms = terms;
    p.starts = starts;

    const uint64_t pointers = p.listed + cols * inner + rows * cols;
    const size_t pointer_bytes = n_active * pointers * sizeof(void *);
    const uint8_t **a_rows = (const uint8_t **)mempool_aligned_malloc(pointer_bytes);
    const uint8_t **b_rows = a_rows + n_active * p.listed;
    uint8_t **out_rows = (uint8_t **)(b_rows + n_active * cols * inner);
    for (uint64_t k = 0; k < n_active; k++)
    {
        const uint8_t **x = a_rows + k * p.listed;
        for (uint64_t r = 0; r < rows; r++)
            for (uint64_t i = starts[r * (p.blocks + 1)]; i < starts[r * (p.blocks + 1) + p.blocks];
                 i++)
                x[i] = (const uint8_t *)rns_row(a[r * inner + terms[i]], active[k]);
        for (uint64_t i = 0; i < cols * inner; i++)
            b_rows[k * cols * inner + i] = (const uint8_t *)rns_row(b[i], active[k]);
        for (uint64_t i = 0; i < rows * cols; i++)
            out_rows[k * rows * cols + i] = (uint8_t *)rns_row(out[i], active[k]);
    }
    p.a_rows = a_rows;
    p.b_rows = b_rows;
    p.out_rows = out_rows;

    p.units =
        matrix_units(p.listed * cols * N * n_active, n_active, N, MATRIX_TILE_MIN, rows, n_threads);
    vfhe_parallel_for(n_active * p.units.runs * p.units.ranges, p.units.threads, ring_matrix_unit,
                      &p);
    mempool_free(a_rows, pointer_bytes);
    mempool_free(starts, start_bytes);
    mempool_free(terms, term_bytes);
}

void polynomial_matrix_mul_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *a,
                                          RNS_Polynomial const *b, uint64_t rows, uint64_t inner,
                                          uint64_t cols, uint64_t n_threads)
{
    ring_matrix_product(out, a, b, rows, inner, cols, 0, n_threads);
}

void polynomial_matrix_mul_addto_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *a,
                                                RNS_Polynomial const *b, uint64_t rows,
                                                uint64_t inner, uint64_t cols, uint64_t n_threads)
{
    ring_matrix_product(out, a, b, rows, inner, cols, 1, n_threads);
}

// ---- entries in a subring -------------------------------------------------------------------
//
// In the mul domain, coefficients m s .. m s + m - 1 of f(X^m) all hold coefficient s of f.
//
// The reason: the transform of length N evaluates at the odd powers of a root psi_N, in
// bit-reversed order, and that of length n = N / m at the odd powers of psi_n. f(X^m) at a point x
// is f at x^m, and psi_n = psi_N^m, so m consecutive points of the first go to one point of the
// second. psi_n = psi_N^m holds because ntt_new_plan takes both roots as powers of one g: the
// least g for which g^((q - 1) / 2n) has order 2n, a condition that does not depend on n.

// The most coefficients of a run taken at a time, and the least a run may hold.
#define SUBRING_TILE_MAX 256
#define SUBRING_RUN_MIN 8

// The row of `base` with the prime of row `row` of `other`.
static uint64_t row_of_prime(RNS_Base base, RNS_Base other, uint64_t row)
{
    const uint64_t q = other->mods[row]->q;
    uint64_t i = 0;
    while (i < base->l && base->mods[i]->q != q)
        i++;
    assert(i < base->l);
    return i;
}

// Not optimized: N writes per prime. For m >= 8 that is several times faster than the transform of
// one such row.
void polynomial_RNS_embed_subring(RNS_Polynomial out, RNS_Polynomial in)
{
    const uint64_t n = in->base->N, N = out->base->N, m = N / n;
    assert(in->base->split_degree == 1 && out->base->split_degree == 1 && N % n == 0);
    out->rns_mask = 0;
    for (uint64_t i = 0; i < in->base->l; i++)
    {
        if (!(in->rns_mask & (1ULL << i)))
            continue;
        const uint64_t row = row_of_prime(out->base, in->base, i);
        RNS_WITH_WORD(rns_row_word(in->base, i), T, {
            const T *x = (const T *)rns_row(in, i);
            T *o = (T *)rns_row(out, row);
            for (uint64_t s = 0; s < n; s++)
                for (uint64_t t = 0; t < m; t++)
                    o[m * s + t] = x[s];
        });
        out->rns_mask |= 1ULL << row;
    }
}

typedef struct
{
    RNS_SubringMatrix *out;
    RNS_Polynomial const *const *elements;
} SubringMatrixBatch;

// Copies the values of matrix item / primes, at its prime number item % primes, from one row per
// element to one matrix per run. Each value is read and written once.
static void subring_matrix_job(void *ctx, uint64_t item)
{
    const SubringMatrixBatch *batch = (const SubringMatrixBatch *)ctx;
    const uint64_t primes = (uint64_t)__builtin_popcountll(batch->out[0]->mask);
    const RNS_SubringMatrix m = batch->out[item / primes];
    RNS_Polynomial const *elements = batch->elements[item / primes];
    const uint64_t k = item % primes, size = m->n_rows * m->n_columns;
    uint64_t row = 0;
    while (m->row_index[row] != (int64_t)k)
        row++;
    uint64_t *entries = m->entries + k * m->values * size;

    const size_t bytes = (size + 1) * sizeof(void *);
    const void **x = (const void **)mempool_aligned_malloc(bytes);
    ModWord word = MOD_WORD_64;
    for (uint64_t e = 0; e < size; e++)
    {
        x[e] = NULL;
        if (elements[e] == NULL)
            continue;
        const uint64_t from = row_of_prime(elements[e]->base, m->base, row);
        assert(elements[e]->rns_mask & (1ULL << from));
        x[e] = rns_row(elements[e], from);
        word = rns_row_word(elements[e]->base, from);
    }
    // A cache line of values at a time, so that each line of an element is read once.
    const uint64_t line = 64 / word, step = m->values < line ? m->values : line;
    RNS_WITH_WORD(word, T, {
        for (uint64_t s = 0; s < m->values; s += step)
            for (uint64_t e = 0; e < size; e++)
            {
                const T *value = (const T *)x[e];
                for (uint64_t i = 0; i < step; i++)
                    entries[(s + i) * size + e] = value ? value[s + i] : 0;
            }
    });
    mempool_free(x, bytes);
    if (m->shoup[k])
    {
        // One division per value, a few times the cost of copying it. The matrix is prepared once.
        const uint64_t q = m->base->mods[row]->q;
        for (uint64_t e = 0; e < m->values * size; e++)
            m->shoup[k][e] = (uint64_t)(((unsigned __int128)entries[e] << 64) / q);
    }
}

void rns_subring_matrix_new_batch(RNS_SubringMatrix *out, RNS_Base base, uint64_t mask,
                                  RNS_Polynomial const *const *elements, const uint64_t *n_rows,
                                  const uint64_t *n_columns, uint64_t count, uint64_t n_threads)
{
    assert(base->split_degree == 1);
    const uint64_t primes = (uint64_t)__builtin_popcountll(mask);
    for (uint64_t i = 0; i < count; i++)
    {
        RNS_SubringMatrix m = (RNS_SubringMatrix)safe_malloc(sizeof(*m));
        const uint64_t size = n_rows[i] * n_columns[i];
        *m = (struct _RNS_SubringMatrix){
            .base = base, .mask = mask, .n_rows = n_rows[i], .n_columns = n_columns[i]};
        for (uint64_t e = 0; e < size && m->values == 0; e++)
            if (elements[i][e] != NULL)
                m->values = elements[i][e]->base->N;
        // Some element has to say what m is.
        assert(m->values > 0 && base->N / m->values >= SUBRING_RUN_MIN);
        // Kept as long as the owner wants and freed on any thread, so not from the pool.
        m->entries = (uint64_t *)safe_aligned_malloc(primes * m->values * size * sizeof(uint64_t));
        m->shoup = (uint64_t **)safe_malloc((primes > 0 ? primes : 1) * sizeof(uint64_t *));
        for (uint64_t row = 0, k = 0; row < 64; row++)
        {
            m->row_index[row] = -1;
            if (!(mask & (1ULL << row)))
                continue;
            m->row_index[row] = (int64_t)k;
            const bool uses_shoup = rns_row_word(base, row) == MOD_WORD_64 &&
                                    mod_linear_combination_uses_shoup(base->mods[row]);
            m->shoup[k++] =
                uses_shoup ? (uint64_t *)safe_aligned_malloc(m->values * size * sizeof(uint64_t))
                           : NULL;
        }
        out[i] = m;
    }
    SubringMatrixBatch batch = {out, elements};
    vfhe_parallel_for(count * primes, n_threads, subring_matrix_job, &batch);
}

void rns_subring_matrix_free(RNS_SubringMatrix m)
{
    if (!m)
        return;
    for (uint64_t k = 0; k < (uint64_t)__builtin_popcountll(m->mask); k++)
        free(m->shoup[k]);
    free(m->shoup);
    free(m->entries);
    free(m);
}

typedef struct
{
    RNS_SubringMatrix const *blocks;
    uint64_t block_columns, vectors, values;
    RNS_Base base;
    const uint64_t *active; // the residue rows computed
    MatrixUnits units;
    uint64_t tile; // coefficients, a divisor of a run
    // Output groups of at most MOD_COMBINATION_ROWS rows of one block row: the block row, the
    // group's first row in it, its first output and how many it has.
    const uint64_t (*groups)[4];
    uint64_t n_groups;
    // Panels of block columns: panel p is panel_starts[p] .. panel_starts[p + 1] - 1. And the
    // first input of every block column.
    const uint64_t *panel_starts, *first_input;
    uint64_t panels, panel_inputs; // the inputs of the largest panel
    void **x, **o; // per active residue row and vector, the inputs' and outputs' rows
    uint64_t n_in, n_out;
} SubringMatrixProduct;

// The matrix entries an output group needs for one panel, on one run: for each of its outputs, a
// row of `count` entries, one per term.
typedef struct
{
    uint64_t count;
    const uint64_t *entries[MOD_COMBINATION_ROWS], *shoup[MOD_COMBINATION_ROWS];
} GroupEntries;

// When the group has one block in the panel, its entries are used where they are. Several blocks
// are copied side by side into `scratch`, so that each sum is reduced once. An entry is copied once
// per run and then multiplies vectors * m coefficients. `terms` receives the inputs' indices.
static GroupEntries group_entries(const SubringMatrixProduct *p, const uint64_t *group,
                                  uint64_t panel, uint64_t row, uint64_t s, uint32_t *terms,
                                  uint64_t *scratch)
{
    GroupEntries g = {0, {NULL}, {NULL}};
    RNS_SubringMatrix const *blocks = p->blocks + group[0] * p->block_columns;
    const uint64_t rows = group[3], width = p->panel_inputs;
    const uint64_t j0 = p->panel_starts[panel], j1 = p->panel_starts[panel + 1];
    uint64_t present = 0;
    for (uint64_t j = j0; j < j1; j++)
        present += blocks[j] != NULL;
    for (uint64_t j = j0; j < j1; j++)
    {
        const RNS_SubringMatrix m = blocks[j];
        if (m == NULL)
            continue;
        const uint64_t c = m->n_columns, k = (uint64_t)m->row_index[row];
        const uint64_t at = (s * m->n_rows + group[1]) * c;
        const uint64_t *entries = m->entries + k * m->values * m->n_rows * c + at;
        const uint64_t *shoup = m->shoup[k] ? m->shoup[k] + at : NULL;
        for (uint64_t i = 0; i < c; i++)
            terms[g.count + i] = (uint32_t)(p->first_input[j] + i);
        for (uint64_t r = 0; r < rows; r++)
        {
            if (present == 1)
            {
                g.entries[r] = entries + r * c;
                g.shoup[r] = shoup ? shoup + r * c : NULL;
                continue;
            }
            uint64_t *e = scratch + r * width, *f = scratch + (MOD_COMBINATION_ROWS + r) * width;
            memcpy(e + g.count, entries + r * c, c * sizeof(uint64_t));
            if (shoup)
                memcpy(f + g.count, shoup + r * c, c * sizeof(uint64_t));
            g.entries[r] = e;
            g.shoup[r] = shoup ? f : NULL;
        }
        g.count += c;
    }
    return g;
}

static void subring_matrix_unit(void *ctx, uint64_t unit)
{
    const SubringMatrixProduct *p = (const SubringMatrixProduct *)ctx;
    const uint64_t k = unit / (p->units.runs * p->units.ranges);
    const uint64_t run = unit / p->units.ranges % p->units.runs, range = unit % p->units.ranges;
    const uint64_t g0 = range * p->n_groups / p->units.ranges;
    const uint64_t g1 = (range + 1) * p->n_groups / p->units.ranges;
    const uint64_t row = p->active[k], N = p->base->N, m = N / p->values;
    const Modulus mod = p->base->mods[row];
    const ModWord word = rns_row_word(p->base, row);
    const uint64_t length = N / p->units.runs;
    void **x = p->x + k * p->vectors * p->n_in, **o = p->o + k * p->vectors * p->n_out;

    const size_t scratch_bytes = 2 * MOD_COMBINATION_ROWS * p->panel_inputs * sizeof(uint64_t);
    const size_t term_bytes = p->panel_inputs * sizeof(uint32_t);
    uint64_t *scratch = (uint64_t *)mempool_aligned_malloc(scratch_bytes);
    uint32_t *terms = (uint32_t *)mempool_aligned_malloc(term_bytes);
    for (uint64_t start = run * length; start < (run + 1) * length; start += p->tile)
        for (uint64_t panel = 0; panel < p->panels; panel++)
            for (uint64_t i = g0; i < g1; i++)
            {
                const uint64_t *group = p->groups[i];
                const GroupEntries g =
                    group_entries(p, group, panel, row, start / m, terms, scratch);
                // An empty first panel still runs, to zero the outputs.
                if (g.count == 0 && panel > 0)
                    continue;
                for (uint64_t v = 0; v < p->vectors; v++)
                {
                    void **in = x + v * p->n_in, **out = o + v * p->n_out + group[2];
                    if (word == MOD_WORD_16)
                        mod_eltwise_linear_combination_group_w16(
                            (uint16_t *const *)out, (uint16_t *const *)in, start, g.entries, terms,
                            g.count, group[3], p->tile, panel == 0, mod);
                    else if (word == MOD_WORD_32)
                        mod_eltwise_linear_combination_group_w32(
                            (uint32_t *const *)out, (uint32_t *const *)in, start, g.entries, terms,
                            g.count, group[3], p->tile, panel == 0, mod);
                    else
                        mod_eltwise_linear_combination_group(
                            (uint64_t *const *)out, (uint64_t *const *)in, start, g.entries,
                            g.shoup, terms, g.count, group[3], p->tile, panel == 0, mod);
                }
            }
    mempool_free(terms, term_bytes);
    mempool_free(scratch, scratch_bytes);
}

void polynomial_subring_matrix_mul_RNS_polynomial(RNS_Polynomial *out, RNS_Polynomial const *in,
                                                  RNS_SubringMatrix const *blocks,
                                                  uint64_t block_rows, uint64_t block_columns,
                                                  uint64_t vectors, uint64_t n_threads)
{
    if (block_rows == 0 || block_columns == 0 || vectors == 0)
        return;
    uint64_t active[64];
    const uint64_t n_active = active_rows(out[0]->rns_mask, active);
    if (n_active == 0)
        return;
    SubringMatrixProduct p = {.blocks = blocks,
                              .block_columns = block_columns,
                              .vectors = vectors,
                              .base = out[0]->base,
                              .active = active};
    // The loops from here to the parallel one move no coefficient: they visit each block twice,
    // each output group once, and list the address of each input and output row per prime.
    //
    // The sizes of the block rows and columns, from any block in them.
    const size_t size_bytes = (block_rows + 2 * block_columns + 2) * sizeof(uint64_t);
    uint64_t *first_output = (uint64_t *)mempool_aligned_malloc(size_bytes);
    uint64_t *first_input = first_output + block_rows;
    uint64_t *panel_starts = first_input + block_columns + 1;
    uint64_t work = 0, n_groups = 0;
    for (uint64_t i = 0; i < block_rows; i++)
    {
        uint64_t rows = 0;
        for (uint64_t j = 0; j < block_columns; j++)
        {
            const RNS_SubringMatrix m = blocks[i * block_columns + j];
            if (m == NULL)
                continue;
            assert(rows == 0 || rows == m->n_rows);
            assert(p.values == 0 || p.values == m->values);
            assert(m->base == p.base && (out[0]->rns_mask & ~m->mask) == 0);
            rows = m->n_rows;
            p.values = m->values;
            work += m->n_rows * m->n_columns;
        }
        assert(rows > 0);
        first_output[i] = p.n_out;
        p.n_out += rows;
        n_groups += (rows + MOD_COMBINATION_ROWS - 1) / MOD_COMBINATION_ROWS;
    }
    for (uint64_t j = 0; j < block_columns; j++)
    {
        uint64_t columns = 0;
        for (uint64_t i = 0; i < block_rows; i++)
            if (blocks[i * block_columns + j] != NULL)
            {
                assert(columns == 0 || columns == blocks[i * block_columns + j]->n_columns);
                columns = blocks[i * block_columns + j]->n_columns;
            }
        assert(columns > 0 && columns <= MOD_INNER_PRODUCT_MAX_TERMS);
        first_input[j] = p.n_in;
        p.n_in += columns;
    }
    first_input[block_columns] = p.n_in;
    p.first_input = first_input;

    const uint64_t N = p.base->N, m = N / p.values;
    p.tile = m < SUBRING_TILE_MAX ? m : SUBRING_TILE_MAX;
    // Whole block columns per panel, at least one.
    uint64_t panel = MATRIX_PANEL_BYTES / (p.tile * sizeof(uint64_t));
    panel = panel < MOD_INNER_PRODUCT_MAX_TERMS ? panel : MOD_INNER_PRODUCT_MAX_TERMS;
    panel_starts[0] = 0;
    for (uint64_t j = 0; j < block_columns; j++)
    {
        const uint64_t first = first_input[panel_starts[p.panels]];
        if (first_input[j + 1] - first > panel && j > panel_starts[p.panels])
            panel_starts[++p.panels] = j;
        const uint64_t inputs = first_input[j + 1] - first_input[panel_starts[p.panels]];
        p.panel_inputs = inputs > p.panel_inputs ? inputs : p.panel_inputs;
    }
    panel_starts[++p.panels] = block_columns;
    p.panel_starts = panel_starts;

    const size_t group_bytes = n_groups * sizeof(uint64_t[4]);
    uint64_t (*groups)[4] = (uint64_t (*)[4])mempool_aligned_malloc(group_bytes);
    for (uint64_t i = 0; i < block_rows; i++)
    {
        const uint64_t end = i + 1 < block_rows ? first_output[i + 1] : p.n_out;
        for (uint64_t r = first_output[i]; r < end; r += MOD_COMBINATION_ROWS)
        {
            uint64_t *group = groups[p.n_groups++];
            group[0] = i;
            group[1] = r - first_output[i];
            group[2] = r;
            group[3] = end - r < MOD_COMBINATION_ROWS ? end - r : MOD_COMBINATION_ROWS;
        }
    }
    p.groups = (const uint64_t (*)[4])groups;

    const size_t pointer_bytes = n_active * vectors * (p.n_in + p.n_out) * sizeof(void *);
    p.x = (void **)mempool_aligned_malloc(pointer_bytes);
    p.o = p.x + n_active * vectors * p.n_in;
    for (uint64_t k = 0; k < n_active; k++)
    {
        for (uint64_t i = 0; i < vectors * p.n_in; i++)
            p.x[k * vectors * p.n_in + i] = rns_row(in[i], active[k]);
        for (uint64_t i = 0; i < vectors * p.n_out; i++)
            p.o[k * vectors * p.n_out + i] = rns_row(out[i], active[k]);
    }
    p.units =
        matrix_units(work * vectors * N * n_active, n_active, N, p.tile, p.n_groups, n_threads);
    vfhe_parallel_for(n_active * p.units.runs * p.units.ranges, p.units.threads,
                      subring_matrix_unit, &p);
    mempool_free(p.x, pointer_bytes);
    mempool_free(groups, group_bytes);
    mempool_free(first_output, size_bytes);
}
