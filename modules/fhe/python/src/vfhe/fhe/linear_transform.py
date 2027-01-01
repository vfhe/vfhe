# SPDX-FileCopyrightText: 2026 Robin Koestler
# SPDX-License-Identifier: Apache-2.0
"""Linear maps on CKKS slots, applied homomorphically.

A map is an ``n x n`` complex matrix ``A`` acting on every block of ``n``
slots, given by its diagonals ``diag_d[i] = A[i][(i + d) % n]`` (``n`` a power
of two dividing ``N/2``; ``n = N/2`` is the whole slot vector). Then
``A z = sum_d diag_d * rot(z, d)``, and the baby-step giant-step split
``d = j*b + i`` of [HS18] turns that into

    A z = sum_j rot( sum_i rot(z, i) * rot(diag_(j*b+i), -j*b), j*b )

so the plaintexts are rotated in the clear, the ``b`` baby rotations of ``z``
share one decomposition (`MLWE_Scheme.hoisted_automorphism_batch`), the giant
rotations share one division by the special primes
(`MLWE_Scheme.automorphism_sum_batch`), and the map costs ``b + n/b`` rotations
and one plaintext product per diagonal.

A block matrix of such matrices maps several ciphertexts to several:

    out_r = sum_k A_(r,k) z_k

The baby rotations depend only on the input ``k`` and the giant ones only on the
row ``r``, so ``R`` rows and ``K`` inputs cost ``K*b + R*n/b`` rotations, against
``R*K*(b + n/b)`` for one transform at a time (`CKKS_Scheme.linear_transforms`).

The diagonals of an ``n``-slot matrix encode to plaintexts in the subring
``Z[X^m]``, ``m = N/2n`` [CHKKS18]. When ``m`` is at least
`SubringMatrix.MIN_RUN`, they are kept as elements of the ring of dimension
``2n``, which takes ``m`` times less memory and less time to encode and multiply.

[HS18] S. Halevi, V. Shoup. *Faster Homomorphic Linear Transformations in
HElib.* CRYPTO 2018.
[CHKKS18] J. H. Cheon, K. Han, A. Kim, M. Kim, Y. Song. *Bootstrapping for
Approximate Homomorphic Encryption.* EUROCRYPT 2018.
"""

from __future__ import annotations

import cmath
import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

from vfhe.arith import ComplexRing, PolynomialMatrix, RNSRing, SubringMatrix
from vfhe.mlwe import MLWE_Scheme

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self

    from vfhe.arith import RNSPolynomial
    from vfhe.mlwe import MLWE_Set

    Diagonals = (
        Mapping[int, Sequence[complex]] | Iterable[tuple[int, Sequence[complex]]]
    )

    from .ckks import CKKS_Ciphertext, CKKS_Scheme

# Diagonals are encoded this many at a time, which bounds the converted copies
# of non-buffer diagonals held at once.
_ENCODE_CHUNK = 512


class CKKS_LinearTransform:
    """A slot matrix encoded for one level, ready to apply to ciphertexts there.

    ``diagonals`` maps ``d`` to ``diag_d`` (length ``n``), or is an iterable of
    such pairs; only the nonzero diagonals need be given. Each is rotated,
    repeated and encoded once, for ``scheme.rings[lvl]`` at ``scale`` (default:
    ``scaling_factor``), as :meth:`CKKS_Scheme.encode_batch` does: a diagonal
    given as a buffer of complex doubles (a numpy ``complex128`` array) is read
    in place. ``baby_steps`` is ``b`` (default: ``ceil(sqrt(n))``).

    ``plaintexts[j][i]`` is the plaintext of ``rot(diag_(j*b+i), -j*b)``. It is
    an element of ``scheme.rings[lvl]``, unless :attr:`in_subring`: then it is
    the polynomial ``f`` of dimension ``2n`` for which the plaintext is
    ``f(X^(N/2n))`` (`RNSRing.embed_subring` computes it).
    """

    def __init__(
        self,
        scheme: CKKS_Scheme,
        diagonals: Diagonals,
        *,
        lvl: int = 0,
        scale: float | None = None,
        baby_steps: int | None = None,
        n_threads: int = 0,
    ) -> None:
        self.scheme = scheme
        self.lvl = lvl
        self.scale = scheme.scaling_factor if scale is None else scale
        self._encode([self], [diagonals], baby_steps, n_threads)

    @classmethod
    def encode_batch(
        cls,
        scheme: CKKS_Scheme,
        matrices: Iterable[Diagonals],
        *,
        lvl: int = 0,
        scale: float | Sequence[float] | None = None,
        baby_steps: int | None = None,
        n_threads: int = 0,
    ) -> list[Self]:
        """Encodes several matrices at once, and returns a transform for each.

        ``[CKKS_LinearTransform(scheme, m) for m in matrices]`` gives the same
        transforms; here the diagonals of all the matrices are encoded in
        parallel. Each matrix is given by its diagonals, and they may differ in
        size. ``scale`` is one number for all of them or a sequence with one per
        matrix. The other arguments are as for a single transform.
        """
        matrices = list(matrices)
        if scale is None or isinstance(scale, (int, float)):
            scales = [scheme.scaling_factor if scale is None else scale] * len(matrices)
        else:
            scales = list(scale)
            if len(scales) != len(matrices):
                raise ValueError("expected one scale per matrix")
        out = [cls.__new__(cls) for _ in matrices]
        for transform, own_scale in zip(out, scales, strict=True):
            transform.scheme, transform.lvl = scheme, lvl
            transform.scale = own_scale
        cls._encode(out, matrices, baby_steps, n_threads)
        return out

    @staticmethod
    def _encode(
        transforms: Sequence[CKKS_LinearTransform],
        matrices: Sequence[Diagonals],
        baby_steps: int | None,
        n_threads: int,
    ) -> None:
        """Encodes the diagonals of ``matrices[k]`` into ``transforms[k]``.

        The transforms have their scheme, level and scale, and nothing else; this
        sets the rest.
        """

        def diagonals() -> Iterator[
            tuple[CKKS_LinearTransform, int, Sequence[complex]]
        ]:
            # Every diagonal of every matrix, checked, with its transform.
            for transform, matrix in zip(transforms, matrices, strict=True):
                pairs = (
                    cast("Mapping[int, Sequence[complex]]", matrix).items()
                    if isinstance(matrix, Mapping)
                    else cast("Iterable[tuple[int, Sequence[complex]]]", matrix)
                )
                seen: set[int] = set()
                for d, diag in pairs:
                    if not seen:
                        transform._set_size(  # noqa: SLF001 - this class
                            len(diag), baby_steps
                        )
                    n = transform.n
                    if not 0 <= d < n or len(diag) != n:
                        raise ValueError(
                            f"diagonal {d} must have index below {n} and length {n}"
                        )
                    if d in seen:
                        raise ValueError(f"diagonal {d} given twice")
                    seen.add(d)
                    yield transform, d, diag
                if not seen:
                    raise ValueError("expected at least one diagonal")

        # One native call for consecutive diagonals of one size and scale, at
        # most _ENCODE_CHUNK of them.
        for _, group in itertools.groupby(
            diagonals(), key=lambda item: (item[0].n, item[0].scale)
        ):
            while chunk := list(itertools.islice(group, _ENCODE_CHUNK)):
                first = chunk[0][0]
                # rotated[t] = diag[t - j*b]
                plaintexts = first._encode_rotated(  # noqa: SLF001 - this class
                    [diag for _, _, diag in chunk],
                    [-(d // t.baby_steps) * t.baby_steps for t, d, _ in chunk],
                    n_threads,
                )
                for (transform, d, _), pt in zip(chunk, plaintexts, strict=True):
                    j, i = divmod(d, transform.baby_steps)
                    transform.plaintexts.setdefault(j, {})[i] = pt
        for transform in transforms:
            transform._prepare()  # noqa: SLF001 - this class

    def _set_size(self, n: int, baby_steps: int | None) -> None:
        """Sets the size ``n`` and the number of baby steps, with no plaintexts."""
        slots = self.scheme.N // 2
        if n < 1 or n & (n - 1) or slots % n:
            raise ValueError(f"the matrix size {n} must be a power of two dividing N/2")
        b = baby_steps if baby_steps is not None else math.isqrt(n - 1) + 1
        if not 1 <= b <= n:
            raise ValueError(f"baby_steps must be between 1 and {n}")
        # giant j -> baby i -> plaintext of rot(diag_(j*b+i), -j*b)
        self.n, self.baby_steps = n, b
        self.plaintexts: dict[int, dict[int, RNSPolynomial]] = {}

    def _encode_rotated(
        self, values: Sequence[Sequence[complex]], shifts: Sequence[int], n_threads: int
    ) -> list[RNSPolynomial]:
        """Encodes each ``values[k]`` rotated left by ``shifts[k]``, in the form
        :attr:`plaintexts` holds."""
        scheme, ring = self.scheme, self.scheme.rings[self.lvl]
        if ring.split_degree != 1 or 2 * self.n * SubringMatrix.MIN_RUN > scheme.N:
            return scheme._encode_rotated(  # noqa: SLF001 - same package
                values, shifts, ring, self.scale, n_threads
            )
        return ComplexRing(self.n).values_ifft_scale_round_to_RNS_batch(
            values,
            RNSRing(2 * self.n, primes=list(ring.primes), split_degree=1),
            self.scale,
            shifts,
            n_threads,
        )

    def _prepare(self) -> None:
        """Sets what is derived from :attr:`plaintexts`: the baby and giant steps
        in use, in order, and whether the plaintexts are kept in the subring."""
        self.babies = sorted({i for row in self.plaintexts.values() for i in row})
        self.giants = sorted(self.plaintexts)
        first = next(iter(self.plaintexts[self.giants[0]].values()))
        self.in_subring = first.ring.N != self.scheme.N
        self._matrices: dict[
            tuple[tuple[int, ...], tuple[int, ...]], PolynomialMatrix | SubringMatrix
        ] = {}

    def matrix(
        self, giants: Sequence[int], babies: Sequence[int]
    ) -> PolynomialMatrix | SubringMatrix:
        """Arranges the plaintexts in a matrix, for `block_linear_combinations`.

        Entry ``(r, c)`` is ``plaintexts[giants[r]][babies[c]]``, or zero where the
        transform has no such diagonal. The last matrix built is kept, so applying
        the transform again at the same steps does not build it again.
        """
        key = tuple(giants), tuple(babies)
        if key not in self._matrices:
            rows = [[self.plaintexts.get(j, {}).get(i) for i in babies] for j in giants]
            self._matrices = {
                key: SubringMatrix(rows) if self.in_subring else PolynomialMatrix(rows)
            }
        return self._matrices[key]

    @property
    def rotations(self) -> list[int]:
        """The slot rotations :meth:`apply` needs a key for."""
        b = self.baby_steps
        babies = {i for row in self.plaintexts.values() for i in row if i}
        giants = {j * b for j in self.plaintexts if j}
        return sorted(babies | giants)

    def apply(
        self,
        ciphertext: CKKS_Ciphertext,
        ksks: Mapping[int, MLWE_Set | list[MLWE_Set]],
        n_threads: int = 0,
    ) -> CKKS_Ciphertext:
        """``A`` applied to the slots of ``ciphertext``, without rescaling.

        ``ksks[k]`` is the rotation key for ``k`` slots
        (`CKKS_Scheme.gen_rotation_key`), for every ``k`` in :attr:`rotations`. The
        result's ``delta`` is the input's times ``scale``.
        """
        return self.scheme.linear_transforms([ciphertext], [[self]], ksks, n_threads)[0]

    @classmethod
    def slot_to_coeff(
        cls,
        scheme: CKKS_Scheme,
        *,
        slots: int | None = None,
        lvl: int = 0,
        scale: float | None = None,
        baby_steps: int | None = None,
    ) -> CKKS_LinearTransform:
        """SlotToCoeff: afterwards the plaintext's coefficients hold the slots.

        For ``n = slots`` (default ``N/2``) and ``R = N/(2n)``, the ``n`` slot values
        ``z`` become the plaintext whose coefficients at ``R*t`` and ``R*t + N/2``
        are ``delta * Re z_t`` and ``delta * Im z_t``, all others zero. The matrix is
        ``U_n[j][t] = eta^(5^j * t)`` with ``eta = exp(2 pi i / 4n)``.
        """
        n, roots, powers = _encoding_tables(scheme, slots)
        m = 4 * n

        def diagonal(d: int) -> list[complex]:
            return [roots[powers[i] * ((i + d) % n) % m] for i in range(n)]

        return cls(
            scheme,
            ((d, diagonal(d)) for d in range(n)),
            lvl=lvl,
            scale=scale,
            baby_steps=baby_steps,
        )

    @classmethod
    def coeff_to_slot(
        cls,
        scheme: CKKS_Scheme,
        *,
        slots: int | None = None,
        lvl: int = 0,
        scale: float | None = None,
        baby_steps: int | None = None,
    ) -> CKKS_LinearTransform:
        """CoeffToSlot, the inverse of :meth:`slot_to_coeff` (``U_n^H / n``).

        Afterwards slot ``t`` holds ``(m[R*t] + i*m[R*t + N/2]) / delta`` for the
        input plaintext ``m``, in every block of ``n`` slots. Exact when ``m`` has
        nonzero coefficients only at multiples of ``R``, always the case for
        ``n = N/2``.
        """
        n, roots, powers = _encoding_tables(scheme, slots)
        m = 4 * n

        def diagonal(d: int) -> list[complex]:
            return [roots[-powers[(i + d) % n] * i % m] / n for i in range(n)]

        return cls(
            scheme,
            ((d, diagonal(d)) for d in range(n)),
            lvl=lvl,
            scale=scale,
            baby_steps=baby_steps,
        )


def _check_block_matrix(
    scheme: CKKS_Scheme,
    cts: Sequence[CKKS_Ciphertext],
    rows: Sequence[Sequence[CKKS_LinearTransform | None]],
) -> list[float]:
    """Raises ``ValueError`` unless the blocks fit each other, the scheme and the
    ciphertexts. Returns the scaling factor of each row's result."""
    transforms = [t for row in rows for t in row if t is not None]
    first = transforms[0]
    if any(
        (t.n, t.lvl, t.baby_steps) != (first.n, first.lvl, first.baby_steps)
        or t.scheme != scheme
        for t in transforms
    ):
        raise ValueError(
            "the transforms must share this scheme, one size, level and number "
            "of baby steps"
        )
    for ct in cts:
        if ct.lvl != first.lvl or ct.ring != scheme.rings[first.lvl]:
            raise ValueError(
                f"the transform was encoded for level {first.lvl}, "
                f"the ciphertext is at level {ct.lvl}"
            )
    deltas = []
    for row in rows:
        products = [
            ct.delta * t.scale for ct, t in zip(cts, row, strict=True) if t is not None
        ]
        if not all(math.isclose(x, products[0], rel_tol=1e-9) for x in products):
            raise ValueError(
                "the terms of a row must share one scaling factor: the "
                "ciphertext's delta times the transform's scale"
            )
        deltas.append(products[0])
    return deltas


def apply_block_matrix(
    scheme: CKKS_Scheme,
    cts: Sequence[CKKS_Ciphertext],
    rows: Sequence[Sequence[CKKS_LinearTransform | None]],
    ksks: Mapping[int, MLWE_Set | list[MLWE_Set]],
    n_threads: int = 0,
) -> list[CKKS_Ciphertext]:
    """Applies a block matrix of transforms to ``cts``, one result per row.

    This computes `CKKS_Scheme.linear_transforms`, which describes the arguments.
    Three native calls: the baby rotations of every input, the plaintext products,
    and the giant rotations of every row, summed.
    """
    if not cts or any(len(row) != len(cts) for row in rows):
        raise ValueError("expected one transform or None per ciphertext in every row")
    if any(all(t is None for t in row) for row in rows):
        raise ValueError("expected at least one transform in every row")
    if not rows:
        return []
    # An input that no row uses takes no part.
    used = [k for k in range(len(cts)) if any(row[k] is not None for row in rows)]
    cts = [cts[k] for k in used]
    rows = [[row[k] for k in used] for row in rows]
    deltas = _check_block_matrix(scheme, cts, rows)
    b = next(t.baby_steps for t in rows[0] if t is not None)

    # The baby steps of each input and the giant steps of each row.
    babies = [
        sorted({i for row in rows if (t := row[k]) is not None for i in t.babies})
        for k in range(len(cts))
    ]
    giants = [
        sorted({j for t in row if t is not None for j in t.giants}) for row in rows
    ]
    steps = {i for own in babies for i in own} | {j * b for own in giants for j in own}
    missing = sorted(k for k in steps if k and k not in ksks)
    if missing:
        raise ValueError(f"missing rotation keys for {missing}")

    turned = scheme.hoisted_automorphism_batch(
        cts,
        [[scheme.rotation_generator(i) for i in own if i] for own in babies],
        [[ksks[i] for i in own if i] for own in babies],
        n_threads,
    )
    rotated = [
        c
        for ct, own, others in zip(cts, babies, turned, strict=True)
        for c in ([ct, *others] if own[0] == 0 else others)
    ]
    # The base class's method: CKKS_Scheme's requires one delta for all the
    # ciphertexts, and here only the terms of a row agree.
    inner = MLWE_Scheme.block_linear_combinations(
        scheme,
        rotated,
        [
            [
                None if t is None else t.matrix(own_giants, own_babies)
                for t, own_babies in zip(row, babies, strict=True)
            ]
            for row, own_giants in zip(rows, giants, strict=True)
        ],
        n_threads,
    )
    ends = list(itertools.accumulate(map(len, giants)))
    outs = scheme.automorphism_sum_batch(
        [inner[end - len(own) : end] for own, end in zip(giants, ends, strict=True)],
        [[scheme.rotation_generator(j * b) for j in own] for own in giants],
        [[ksks[j * b] if j else None for j in own] for own in giants],
        n_threads,
    )
    for out, delta in zip(outs, deltas, strict=True):
        out.delta = delta
    return outs


def _encoding_tables(
    scheme: CKKS_Scheme, slots: int | None
) -> tuple[int, list[complex], list[int]]:
    """``n``, the ``4n``-th roots of unity, and ``5^j mod 4n`` for ``j < n``."""
    n = scheme.N // 2 if slots is None else slots
    if n < 1 or n & (n - 1) or (scheme.N // 2) % n:
        raise ValueError(f"slots={n} must be a power of two dividing N/2")
    m = 4 * n
    roots = [cmath.exp(2j * cmath.pi * e / m) for e in range(m)]
    return n, roots, [pow(5, j, m) for j in range(n)]
