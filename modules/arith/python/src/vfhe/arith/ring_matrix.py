# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Matrices whose entries are ring elements, prepared to multiply many vectors.

`PolynomialMatrix` takes any elements of a ring. `SubringMatrix` takes
polynomials in ``X^m``, which need ``m`` times less memory and multiply faster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vfhe.util.bindings import ffi, lib

from .impl.rns.polynomial import domain_of, repr

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .impl.rns.polynomial import RNSPolynomial, RNSRing


def _checked_rows(
    rows: Sequence[Sequence[RNSPolynomial | None]],
) -> tuple[list[list[RNSPolynomial | None]], RNSRing | None]:
    """Check the rows of a matrix and move their elements to the NTT domain.

    Returns the rows as lists, and the ring of the elements (``None`` when every
    entry is ``None``). Raises ``ValueError`` when the rows differ in length or
    the elements in ring, and when an element lacks some prime of its ring. The
    native products rely on these checks and do not repeat them.
    """
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected rows of one length")
    lists = [list(row) for row in rows]
    elements = [p for row in lists for p in row if p is not None]
    ring = elements[0].ring if elements else None
    if any(p.ring != ring for p in elements):
        raise ValueError("every coefficient must be over one ring")
    if ring is not None and any(ring.mask & ~p.rns_mask for p in elements):
        raise ValueError("a coefficient does not hold every prime of its ring")
    for p in elements:
        p.to_NTT()
    return lists, ring


def block_sizes(
    blocks: Sequence[Sequence[PolynomialMatrix | SubringMatrix | None]],
) -> tuple[list[int], list[int]]:
    """Check that ``blocks`` fit together in one matrix, and return their sizes.

    Returns two lists:

    - the number of matrix rows in each row of blocks;
    - the number of matrix columns in each column of blocks.

    For example, a 2 x 3 block beside a 2 x 1 block gives ``([2], [3, 1])``.

    ``blocks[i][j]`` is the block in position ``(i, j)``, or ``None`` for zero.
    Raises ``ValueError`` when blocks side by side differ in their number of
    rows, when blocks above each other differ in their number of columns, and
    when a row or a column of blocks holds only ``None``.
    """
    if not blocks or any(len(row) != len(blocks[0]) for row in blocks):
        raise ValueError("expected rows of blocks of one length")
    heights = [{b.n_rows for b in row if b is not None} for row in blocks]
    widths = [
        {b.n_columns for b in column if b is not None}
        for column in zip(*blocks, strict=True)
    ]
    if not widths or any(len(sizes) != 1 for sizes in (*heights, *widths)):
        raise ValueError(
            "expected blocks of one height per row and one width per column"
        )
    return [min(sizes) for sizes in heights], [min(sizes) for sizes in widths]


class PolynomialMatrix:
    """A matrix of ring elements, for :meth:`RNSRing.linear_combinations`.

    The matrix is checked and laid out for the native code once, when it is
    built, so it can multiply many vectors without repeating that work.

    ``rows`` is the list of its rows, all of one length. Each entry is an
    `RNSPolynomial`, all over one ring, or ``None`` for zero. For example, with
    ring elements ``a``, ``b`` and ``c``,
    ``PolynomialMatrix([[a, None], [b, c]])`` is a 2 x 2 matrix with a zero in
    its top right corner. A zero takes no time in a product.

    The elements are not copied: they are moved to the NTT domain, and must
    stay there, unchanged, while the matrix is in use.

    Attributes: ``n_rows`` and ``n_columns``; ``ring``, or ``None`` when every
    entry is zero; ``rows``, as given; and ``elements``, the native array of the
    entries, row by row.
    """

    def __init__(self, rows: Sequence[Sequence[RNSPolynomial | None]]) -> None:
        self.rows, self.ring = _checked_rows(rows)
        self.n_rows = len(self.rows)
        self.n_columns = len(self.rows[0])
        self.elements = ffi.new("ArithElement[]", self.n_rows * self.n_columns)
        ntt = domain_of(repr.ntt)
        for j, row in enumerate(self.rows):
            for i, p in enumerate(row):
                if p is not None:
                    self.elements[j * self.n_columns + i].handle = p.obj
                    self.elements[j * self.n_columns + i].domain = ntt

    @classmethod
    def from_blocks(
        cls, blocks: Sequence[Sequence[PolynomialMatrix | None]]
    ) -> PolynomialMatrix:
        """Join matrices into one.

        ``blocks[i][j]`` is the matrix in block position ``(i, j)``, or ``None``
        for zero. For example, ``[[A, B], [None, C]]`` puts ``B`` to the right of
        ``A`` and ``C`` below ``B``. The blocks must fit together, as
        `block_sizes` checks, and be over one ring.

        Cheaper than building the whole matrix from its elements: they are not
        checked again, and each row of a block is copied at once.
        """
        heights, widths = block_sizes(blocks)
        rings = {id(b.ring): b.ring for row in blocks for b in row if b is not None}
        present = [ring for ring in rings.values() if ring is not None]
        if any(ring != present[0] for ring in present):
            raise ValueError("every block must be over one ring")
        out = cls.__new__(cls)
        out.ring = present[0] if present else None
        out.n_rows, out.n_columns = sum(heights), sum(widths)
        out.elements = ffi.new("ArithElement[]", out.n_rows * out.n_columns)
        out.rows = []
        for block_row, height in zip(blocks, heights, strict=True):
            for r in range(height):
                at = len(out.rows) * out.n_columns
                row: list[RNSPolynomial | None] = []
                for b, width in zip(block_row, widths, strict=True):
                    if b is not None:
                        ffi.memmove(
                            out.elements + at + len(row),
                            b.elements + r * width,
                            width * ffi.sizeof("ArithElement"),
                        )
                    row += [None] * width if b is None else b.rows[r]
                out.rows.append(row)
        return out


class SubringMatrix:
    """A matrix whose entries are polynomials in ``X^m``, to multiply vectors of
    elements of a ring of dimension ``N``.

    These polynomials form a subring of the ring, ``Z_q[X^m]``. An entry
    ``f(X^m)`` is given as ``f``: an element of the ring of dimension ``N/m``
    over the same primes. For example, with ``N = 1024`` and ``m = 32``, the
    entry ``1 + 3*X^32`` is given as ``1 + 3*X`` in the ring of dimension 32.

    In the NTT domain ``f(X^m)`` is the ``N/m`` values of ``f``, each repeated
    ``m`` times (`RNSRing.embed_subring`). So this matrix takes ``m`` times less
    memory than a `PolynomialMatrix` of the same entries, and a product
    multiplies by integers instead of ring elements.

    ``rows`` is the list of its rows, all of one length. Each entry is an
    `RNSPolynomial`, all over one ring, or ``None`` for zero, and at least one is
    not ``None``. They are moved to the NTT domain.

    Attributes: ``n_rows``, ``n_columns``, ``rows`` as given, and ``ring``, the
    ring of dimension ``N/m``.
    """

    #: The smallest ``m`` a product accepts.
    MIN_RUN: int = 8

    def __init__(self, rows: Sequence[Sequence[RNSPolynomial | None]]) -> None:
        self.rows, ring = _checked_rows(rows)
        if ring is None:
            raise ValueError("expected at least one element")
        self.ring = ring
        self.n_rows = len(self.rows)
        self.n_columns = len(self.rows[0])
        #: What `prepare` made last: the address of the base and the mask of
        #: the ring it was for, and the native matrix. ``None`` before.
        self.native_form: tuple[int, int, Any] | None = None

    @staticmethod
    def prepare(
        matrices: Sequence[SubringMatrix], ring: RNSRing, n_threads: int = 0
    ) -> list[Any]:
        """Return the native form of each matrix, to multiply elements of ``ring``.

        The native form is a ``RNS_SubringMatrix``, which holds its own copy of
        the values. Each matrix keeps the last one made for it. The matrices
        that have none for ``ring`` are prepared here, in one parallel call.

        ``ring`` is the ring of dimension ``N``. Raises ``ValueError`` when a
        matrix cannot multiply its elements (`is_over_subring_of`).
        """
        key = (int(ffi.cast("uintptr_t", ring.base)), ring.mask)
        pending = [
            m
            for m in {id(m): m for m in matrices}.values()
            if m.native_form is None or m.native_form[:2] != key
        ]
        for m in pending:
            if not m.is_over_subring_of(ring):
                raise ValueError(
                    "the matrix's elements must be over a ring with the same "
                    f"primes, of dimension at most N/{SubringMatrix.MIN_RUN}, "
                    "and both must split fully"
                )
        if pending:
            elements = [
                ffi.new(
                    "RNS_Polynomial[]",
                    [
                        ffi.NULL if p is None else ffi.cast("RNS_Polynomial", p.obj)
                        for row in m.rows
                        for p in row
                    ],
                )
                for m in pending
            ]
            out = ffi.new("RNS_SubringMatrix[]", len(pending))
            lib.rns_subring_matrix_new_batch(
                out,
                ring.base,
                ring.mask,
                ffi.new("RNS_Polynomial *[]", elements),
                [m.n_rows for m in pending],
                [m.n_columns for m in pending],
                len(pending),
                n_threads,
            )
            for m, native in zip(pending, out, strict=True):
                m.native_form = (*key, ffi.gc(native, lib.rns_subring_matrix_free))
        return [m.native_form[2] for m in matrices if m.native_form is not None]

    def is_over_subring_of(self, ring: RNSRing) -> bool:
        """Tell whether the matrix can multiply elements of ``ring``.

        It can when all of these hold:

        - both rings split fully (``split_degree`` 1);
        - the matrix's ring has every prime of ``ring``;
        - the dimension of ``ring`` is ``m`` times that of the matrix's ring,
          with ``m`` at least `MIN_RUN`.
        """
        return (
            self.ring.split_degree == 1
            and ring.split_degree == 1
            and ring.N % self.ring.N == 0
            and ring.N // self.ring.N >= self.MIN_RUN
            and set(ring.primes) <= set(self.ring.primes)
        )

    def embedded(self, ring: RNSRing) -> PolynomialMatrix:
        """Return the same matrix as a `PolynomialMatrix` over ``ring``, each entry
        ``f`` replaced by ``f(X^m)`` (`RNSRing.embed_subring`)."""
        return PolynomialMatrix(
            [
                [None if p is None else ring.embed_subring(p) for p in row]
                for row in self.rows
            ]
        )
