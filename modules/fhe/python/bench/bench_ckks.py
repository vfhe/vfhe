# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""CKKS operations at the CKKS shapes: products, rotations, encoding, and SlotToCoeff.

Ciphertexts are fresh encryptions at the top level, and keys are generated for that
level only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from harness import Case, Shape, benchmark
from vfhe.arith import Ring, RNSPolynomial, SubringMatrix
from vfhe.fhe import CKKS_Ciphertext, CKKS_LinearTransform, CKKS_Scheme
from vfhe.stats import DiscreteGaussian

NOISE = DiscreteGaussian(3.2)

if TYPE_CHECKING:
    from vfhe.mlwe import MLWE_Key

SHAPES = ["ckks-n12-3p", "ckks-n13-7p", "ckks-n14-7p"]

#: Chains with few primes for SlotToCoeff, whose rotation keys grow with the
#: number of primes.
SLOT_TO_COEFF_SHAPES = [
    Shape(
        "n10-3p", log_n=10, prime_bits=[60, 40, 40], special_bits=[60], scale_bits=40
    ),
    Shape(
        "n13-3p", log_n=13, prime_bits=[60, 40, 40], special_bits=[60], scale_bits=40
    ),
]


def _block_shape(
    log_n: int,
    bits: int,
    slots: int,
    blocks: tuple[int, int],
    baby_steps: int,
    whole: bool = False,
) -> Shape:
    """``blocks`` of ``slots x slots`` matrices over two primes of ``bits`` bits.
    ``whole`` keeps the plaintexts as elements of the full ring."""
    outputs, inputs = blocks
    return Shape(
        f"n{log_n}-w{bits}-s{slots}-{outputs}x{inputs}-b{baby_steps}"
        + ("-whole" if whole else ""),
        log_n=log_n,
        prime_bits=[bits, bits],
        special_bits=[bits + 5 if bits < 50 else 60],
        scale_bits=bits - 4,
        slots=slots,
        outputs=outputs,
        inputs=inputs,
        baby_steps=baby_steps,
        whole=whole,
    )


#: Block matrices of slot matrices. The pairs with and without ``whole`` compare
#: the two forms of a sparsely packed plaintext, whose values repeat on runs of
#: ``N / (2 * slots)`` coefficients: 32, 16 and 8.
BLOCK_SHAPES = [
    _block_shape(10, 45, 16, (2, 3), 4),
    *(
        _block_shape(14, bits, slots, blocks, b, whole)
        for bits in (29, 45, 55)
        for slots, blocks, b in (
            (256, (2, 8), 16),
            (512, (2, 4), 23),
            (1024, (1, 2), 32),
        )
        for whole in (False, True)
    ),
    _block_shape(14, 29, 256, (8, 32), 16),
    _block_shape(14, 29, 256, (8, 32), 8),
    _block_shape(14, 29, 256, (1, 29), 16),
    _block_shape(14, 29, 256, (1, 29), 4),
]

# How close a decrypted slot must be to its value.
TOLERANCE = 1e-3


def scheme_of(shape: Shape) -> CKKS_Scheme:
    """Returns the scheme over the shape's chain and special primes."""
    ring = Ring(
        1 << shape["log_n"],
        prime_size=shape["prime_bits"] + shape["special_bits"],
        split_degree=1,
    )
    return CKKS_Scheme(
        ring,
        scaling_factor=2.0 ** shape["scale_bits"],
        special_primes=len(shape["special_bits"]),
    )


def slot_values(count: int, offset: int = 0) -> list[complex]:
    """Returns ``count`` fixed complex values of magnitude below 1."""
    return [
        complex(((i * 7919 + offset) % 1000) / 1000 - 0.5, ((i * 104729) % 1000) / 2000)
        for i in range(count)
    ]


def decoded(scheme: CKKS_Scheme, c: CKKS_Ciphertext, key: MLWE_Key) -> list[complex]:
    """Returns the slots of ``c``."""
    return scheme.decode(scheme.decrypt(c, key), c.delta)


def close(got: list[complex], expected: list[complex]) -> bool:
    """Reports whether the first slots agree within `TOLERANCE`."""
    return all(
        abs(g - e) < TOLERANCE for g, e in zip(got[:8], expected[:8], strict=True)
    )


@benchmark(shapes=SHAPES, tier="headline")
def ckks_multiply_rescale(shape: Shape) -> Case:
    """Two ciphertexts multiplied, relinearized, then rescaled to the level below."""
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    rlk = scheme.gen_rlk(key, key, lvl=0)
    slots = scheme.N // 2
    x, y = slot_values(slots), slot_values(slots, offset=3)
    a = scheme.encrypt(scheme.encode(x), key)
    b = scheme.encrypt(scheme.encode(y), key)

    def check(result: CKKS_Ciphertext) -> None:
        assert result.lvl == 1
        assert close(
            decoded(scheme, result, key), [u * v for u, v in zip(x, y, strict=True)]
        )

    return Case(lambda: scheme.rescale(scheme.multiply(a, b, rlk)), check=check)


@benchmark(shapes=SHAPES, tier="headline")
def ckks_rotate(shape: Shape) -> Case:
    """The slots of one ciphertext rotated by one position."""
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    ksk = scheme.gen_ksk_automorphism(key, key, scheme.rotation_generator(1), lvl=0)
    slots = scheme.N // 2
    x = slot_values(slots)
    c = scheme.encrypt(scheme.encode(x), key)

    def check(result: CKKS_Ciphertext) -> None:
        assert close(decoded(scheme, result, key), x[1:] + x[:1])

    return Case(lambda: scheme.rotate(c, 1, ksk), check=check)


@benchmark(shapes=SHAPES)
def ckks_multiply_batch(shape: Shape) -> Case:
    """Eight products in one call, each relinearized and rescaled to the level below."""
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    rlk = scheme.gen_rlk(key, key, lvl=0)
    slots = scheme.N // 2
    xs = [slot_values(slots, offset=k) for k in range(8)]
    ys = [slot_values(slots, offset=k + 8) for k in range(8)]
    lhs = [scheme.encrypt(scheme.encode(x), key) for x in xs]
    rhs = [scheme.encrypt(scheme.encode(y), key) for y in ys]

    def check(results: list[CKKS_Ciphertext]) -> None:
        expected = [u * v for u, v in zip(xs[0], ys[0], strict=True)]
        assert close(decoded(scheme, results[0], key), expected)

    return Case(
        lambda: scheme.multiply_batch(lhs, rhs, rlk, lvl=1), check=check, items=8
    )


@benchmark(shapes=SHAPES)
def ckks_multiply_plain_batch(shape: Shape) -> Case:
    """Sixty-four ciphertexts, each multiplied by a plaintext and rescaled, in one call.

    Every input starts in the NTT domain, where the first call leaves it.
    """
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    slots = scheme.N // 2
    xs = [slot_values(slots, offset=k) for k in range(64)]
    ys = [slot_values(slots, offset=k + 64) for k in range(64)]
    cts = [scheme.encrypt(p, key) for p in scheme.encode_batch(xs)]
    plaintexts = scheme.encode_batch(ys)

    def check(results: list[CKKS_Ciphertext]) -> None:
        expected = [u * v for u, v in zip(xs[0], ys[0], strict=True)]
        assert close(decoded(scheme, results[0], key), expected)

    return Case(
        lambda: scheme.multiply_plain_batch(cts, plaintexts, lvl=1),
        check=check,
        items=64,
    )


@benchmark(shapes=SHAPES)
def ckks_encode(shape: Shape) -> Case:
    """``N/2`` complex values, given as a Python list, encoded at the top level."""
    scheme = scheme_of(shape)
    x = slot_values(scheme.N // 2)

    def check(result: RNSPolynomial) -> None:
        assert close(scheme.decode(result), x)

    return Case(lambda: scheme.encode(x), check=check)


@benchmark(shapes=SHAPES)
def ckks_decode(shape: Shape) -> Case:
    """A decrypted plaintext decoded into its ``N/2`` complex values, as a list."""
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    x = slot_values(scheme.N // 2)
    plaintext = scheme.decrypt(scheme.encrypt(scheme.encode(x), key), key)

    def check(result: list[complex]) -> None:
        assert close(result, x)

    return Case(lambda: scheme.decode(plaintext), check=check)


@benchmark(shapes=SLOT_TO_COEFF_SHAPES)
def ckks_slot_to_coeff(shape: Shape) -> Case:
    """SlotToCoeff of all ``N/2`` slots by baby-step giant-step [HS18], not rescaled."""
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    transform = CKKS_LinearTransform.slot_to_coeff(scheme)
    keys = {
        k: scheme.gen_ksk_automorphism(key, key, scheme.rotation_generator(k), lvl=0)
        for k in transform.rotations
    }
    half = scheme.N // 2
    x = slot_values(half)
    c = scheme.encrypt(scheme.encode(x), key)

    def check(result: CKKS_Ciphertext) -> None:
        m = scheme.decrypt(result, key).get_polynomial(signed=True)
        got = [complex(m[t], m[t + half]) / result.delta for t in range(8)]
        assert close(got, x)

    return Case(lambda: transform.apply(c, keys), check=check)


def _slot_matrices(shape: Shape) -> list[dict[int, list[complex]]]:
    """The diagonals of one slot matrix per block: a few distinct ones, repeated."""
    n = shape["slots"]
    distinct = [
        {d: [x / n for x in slot_values(n, offset=97 * k + d)] for d in range(n)}
        for k in range(3)
    ]
    return [distinct[i % 3] for i in range(shape["outputs"] * shape["inputs"])]


def _encoded_blocks(
    scheme: CKKS_Scheme, shape: Shape, matrices: list[dict[int, list[complex]]]
) -> list[CKKS_LinearTransform]:
    least_run = SubringMatrix.MIN_RUN
    if shape["whole"]:
        SubringMatrix.MIN_RUN = 2 * scheme.N
    try:
        return CKKS_LinearTransform.encode_batch(
            scheme, matrices, baby_steps=shape["baby_steps"]
        )
    finally:
        SubringMatrix.MIN_RUN = least_run


def _block_linear_transform(shape: Shape, one_by_one: bool) -> Case:
    scheme = scheme_of(shape)
    key = scheme.key_gen_sparse(scheme.N // 8, NOISE)
    matrices = _slot_matrices(shape)
    transforms = _encoded_blocks(scheme, shape, matrices)
    n, outputs, inputs = shape["slots"], shape["outputs"], shape["inputs"]
    rows = [transforms[r * inputs : (r + 1) * inputs] for r in range(outputs)]
    keys = {
        k: scheme.gen_ksk_automorphism(key, key, scheme.rotation_generator(k), lvl=0)
        for k in transforms[0].rotations
    }
    xs = [slot_values(n, offset=k) for k in range(inputs)]
    cts = [scheme.encrypt(scheme.encode(x), key) for x in xs]

    def separate() -> list[CKKS_Ciphertext]:
        outs = []
        for row in rows:
            terms = [t.apply(c, keys) for t, c in zip(row, cts, strict=True)]
            total = terms[0]
            for term in terms[1:]:
                total += term
            outs.append(total)
        return outs

    def check(result: list[CKKS_Ciphertext]) -> None:
        expected = [
            complex(
                sum(
                    diag[t] * x[(t + d) % n]
                    for matrix, x in zip(matrices[:inputs], xs, strict=True)
                    for d, diag in matrix.items()
                )
            )
            for t in range(8)
        ]
        assert close(decoded(scheme, result[0], key), expected)

    op = separate if one_by_one else lambda: scheme.linear_transforms(cts, rows, keys)
    return Case(op, check=check, items=outputs * inputs)


@benchmark(shapes=BLOCK_SHAPES)
def ckks_linear_transforms(shape: Shape) -> Case:
    """A block matrix of slot matrices times a vector of ciphertexts, not rescaled."""
    return _block_linear_transform(shape, one_by_one=False)


@benchmark(shapes=BLOCK_SHAPES)
def ckks_linear_transforms_one_by_one(shape: Shape) -> Case:
    """The same results with a separate application per block, then summed."""
    return _block_linear_transform(shape, one_by_one=True)


@benchmark(shapes=BLOCK_SHAPES)
def ckks_linear_transform_encode(shape: Shape) -> Case:
    """The blocks' diagonals, given as Python lists, encoded in one call."""
    scheme = scheme_of(shape)
    matrices = _slot_matrices(shape)
    return Case(lambda: _encoded_blocks(scheme, shape, matrices), items=len(matrices))
