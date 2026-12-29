# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Smooth Reed-Solomon codes, stored in columns, for the WHIR commitment.

A *smooth Reed-Solomon code* [ACFY24b, Def. 4.2] is the set of evaluations
of the polynomials of degree below `2^m` on a set `L` of the field that is
a coset of a group of roots of unity of order a power of two. `m` is the
number of variables: the `2^m` coefficients of a codeword's polynomial are
read as the coefficients of a multilinear polynomial in `m` variables. The
coefficient of `X^e` goes to the monomial whose variables are the set bits
of `e`, the first variable at the lowest bit: for `m = 2`,
`a + b X + c X^2 + d X^3` is read as `a + b X_1 + c X_2 + d X_1 X_2`.

WHIR reads such a codeword in *blocks*. With *folding parameter* `k`, the
block of a point `z` holds the values at the `2^k` points `y` of `L` with
`y^(2^k) = z`, and a verifier wants one thing from them: the codeword
folded `k` times at challenges `a_1, ..., a_k`, at `z`.

`SmoothReedSolomon` stores, for each `z`, a *column* of `2^k` elements in
place of the block's `2^k` values: the coefficients `c_0, ..., c_(2^k - 1)`
of the polynomial of degree below `2^k` that takes the block's values.
The two hold the same information, and the fold is then the multilinear
polynomial with those coefficients evaluated at the challenges, with no
division and no evaluation point ([ACFY24b, sec. 2.1.4] describes this
alternative). For a polynomial `sum_e X^e F_e(X^(2^k))` the column of `z`
is `(F_0(z), ..., F_(2^k - 1)(z))`, so a codeword is the `2^k` polynomials
`F_e` each encoded on the points `z`: an interleaved Reed-Solomon code.

[ACFY24b] Arnon, Chiesa, Fenzi, Yogev. WHIR: Reed-Solomon Proximity Testing
with Super-Fast Verification. EUROCRYPT 2025. ePrint 2024/1586.
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any

from vfhe.arith import ExtensionField, FieldVector, PseudoMersenneField
from vfhe.crypto import chain_digest, int_digest

from .code import bit_reverse_permutation
from .field_code import BatchedTransforms, PseudoMersenneBatchedTransforms

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vfhe.arith import Field, FieldElement


def geometric_sequence(
    first: FieldElement, ratio: FieldElement, length: int
) -> FieldVector:
    """Return the vector ``(first, first * ratio, first * ratio^2, ...)`` of
    `length` elements."""
    terms = FieldVector(first.field, [first])
    while len(terms) < length:
        terms = FieldVector.concat([terms, terms * ratio])
        ratio = ratio * ratio
    return terms if len(terms) == length else terms.query(range(length))


class SmoothReedSolomon:
    """The smooth Reed-Solomon code of the polynomials in `num_vars`
    variables at rate ``1 / inverse_rate``, stored in columns of
    ``2 ** folding`` elements.

    For example, over a field with enough roots of unity::

        code = SmoothReedSolomon(field, num_vars=3, inverse_rate=2, folding=2)
        word = code.encode(FieldVector(field, [1, 2, 3, 4, 5, 6, 7, 8]))
        columns = code.columns_at(word, [0, 3])
        values = code.fold_columns(columns, [a_1, a_2])

    The codeword has 16 elements in 4 columns of 4. The polynomial is
    `1 + 2X + ... + 8X^7`, and column `j` holds
    ``(1 + 5z, 2 + 6z, 3 + 7z, 4 + 8z)`` for its point `z` (`points`).
    ``values[0]`` is the codeword folded at `(a_1, a_2)`, at the point `z` of
    column 0: ``(1 + 5z) + (2 + 6z) a_1 + (3 + 7z) a_2 + (4 + 8z) a_1 a_2``.

    A codeword is one `FieldVector` of `length` elements, held row after
    row: element ``e * num_columns + j`` is entry `e` of column `j`. The leaf
    of a Merkle tree over it is a column (`leaf_digests`).

    The points `z` of the columns (`points`) are the odd powers of a root
    of unity of order ``2 * num_columns``. The field must have one:
    ``2 * num_columns`` divides the order of its multiplicative group, or
    the constructor raises ``ValueError``.

    :param field: An `ExtensionField` or a `PseudoMersenneField`.
    :param num_vars: The number of variables `m`, at least `folding`.
    :param inverse_rate: A power of two `c`; the codeword has ``c * 2**m``
        elements.
    :param folding: The folding parameter `k`, at least 1.
    """

    def __init__(self, field: Field, num_vars: int, inverse_rate: int, folding: int):
        if inverse_rate < 1 or inverse_rate & (inverse_rate - 1):
            raise ValueError(f"inverse_rate={inverse_rate} is not a power of two")
        if not 1 <= folding <= num_vars:
            raise ValueError(
                f"folding={folding} is not between 1 and num_vars={num_vars}"
            )
        self.field = field
        self.num_vars = num_vars
        self.inverse_rate = inverse_rate
        self.folding = folding
        #: The elements of a column, ``2 ** folding``.
        self.column_size = 1 << folding
        #: The number of columns, which is the number of Merkle leaves.
        self.num_columns = inverse_rate << (num_vars - folding)
        #: The elements of a codeword, ``num_columns * column_size``.
        self.length = inverse_rate << num_vars
        no_root = ValueError(
            f"{self.num_columns} columns need a root of unity of order "
            f"{2 * self.num_columns}, which the field does not have"
        )
        if isinstance(field, PseudoMersenneField):
            if self.num_columns.bit_length() > field.two_adicity:
                raise no_root
            self._transform = PseudoMersenneBatchedTransforms(field, self.num_columns)
        elif isinstance(field, ExtensionField):
            try:
                self._transform = BatchedTransforms(field, self.num_columns)
            except ValueError:
                raise no_root from None
        else:
            raise TypeError(f"no transform over a {type(field).__name__}")
        #: The root of unity of order ``2 * num_columns`` whose odd powers are
        #: the points, an element of the field.
        self.root: FieldElement = self._transform.root
        # The point of column p is root^(2 r + 1), with r the bits of p
        # reversed. For p = high * 2^l + low, with h bits in `high`, r is
        # reverse(high) + 2^h * reverse(low): the point is a product of an
        # entry for each part.
        column_bits = self.num_columns.bit_length() - 1
        self._low_bits = column_bits // 2
        high_bits = column_bits - self._low_bits
        square = self.root * self.root
        self._high_powers = geometric_sequence(self.root, square, 1 << high_bits).query(
            bit_reverse_permutation(high_bits)
        )
        self._low_powers = geometric_sequence(
            field.one, square ** (1 << high_bits), 1 << self._low_bits
        ).query(bit_reverse_permutation(self._low_bits))

    def digest(self) -> bytes:
        """Return a 32-byte digest of the code's parameters: the field, the
        number of variables, the inverse rate, the folding parameter and the
        root of unity. Two codes with equal digests encode, fold and hash
        identically."""
        return chain_digest(
            [
                b"smooth-reed-solomon",
                self.field.digest(),
                int_digest(self.num_vars),
                int_digest(self.inverse_rate),
                int_digest(self.folding),
                self.root.digest(),
            ]
        )

    def points(self, positions: Sequence[int]) -> FieldVector:
        """Return the points `z` of the columns at `positions`, in order.

        For 4 columns and the root `w` of order 8, the points of columns
        0, 1, 2, 3 are `w`, `w^5`, `w^3`, `w^7`.
        """
        for position in positions:
            if not 0 <= position < self.num_columns:
                raise IndexError(f"no column {position} among {self.num_columns}")
        low_mask = (1 << self._low_bits) - 1
        return self._high_powers.query(
            [position >> self._low_bits for position in positions]
        ) * self._low_powers.query([position & low_mask for position in positions])

    def transposed_evaluation(
        self, positions: Sequence[int], coefficients: FieldVector
    ) -> FieldVector:
        """Return the vector ``p`` with ``p[e] = sum_j coefficients[j] *
        z_j^e``, for `z_j` the point of the column at ``positions[j]`` and
        every `e` below ``2 ** (num_vars - folding)``.

        For a polynomial with coefficients `a`, the inner product of `p` and
        `a` is then the sum of ``coefficients[j]`` times its value at `z_j`:
        this is the transpose of the evaluation at those points. It takes one
        inverse transform of length `num_columns`, however many positions
        there are.

        :param positions: Columns, all different.
        :param coefficients: One element per position, over the code's field
            or, for a code over a prime field, an extension of it.
        """
        if len(set(positions)) != len(positions):
            raise ValueError("the positions are not all different")
        n = self.num_columns
        # Coefficient e of the polynomial that takes the values c_p at the
        # points z_p of all the columns is (1/n) sum_p c_p z_p^(-e). The
        # inverse of z_p is the point of column n - 1 - p, so the values go to
        # the mirrored columns.
        values = FieldVector(coefficients.field, n)
        for position, coefficient in zip(positions, coefficients, strict=True):
            values[n - 1 - position] = coefficient
        transform: Any = type(self._transform)
        length = 1 << (self.num_vars - self.folding)
        _, powers = transform(coefficients.field, n).decode_all(values, 0, length)
        return powers.scale(n)

    def encode(self, coefficients: FieldVector) -> FieldVector:
        """Encode the polynomial with the given `coefficients`.

        Returns the codeword, a new vector of `length` elements in the
        layout the class describes. `coefficients` holds the ``2 **
        num_vars`` coefficients, that of `X^e` at position `e`, and is left
        as it is.
        """
        if (
            not isinstance(coefficients, FieldVector)
            or coefficients.field != self.field
            or len(coefficients) != 1 << self.num_vars
        ):
            raise ValueError(
                f"expected a vector of {1 << self.num_vars} coefficients over "
                "the code's field"
            )
        return self._transform.encode_all(coefficients, self.folding)

    def leaf_digests(self, word: FieldVector) -> memoryview:
        """Hash every column of a whole codeword `word`.

        Returns the `num_columns` digests packed, 32 bytes each, column `j` at
        bytes ``32 j`` to ``32 j + 31``: the leaves of a Merkle tree over
        the codeword. The digest of a column is the one `leaf_digests_of`
        gives for the same column once gathered.
        """
        if len(word) != self.length:
            raise ValueError(f"a codeword has {self.length} elements, not {len(word)}")
        return word.hash_columns(group=self.column_size, stride=self.num_columns)

    def columns_at(self, word: FieldVector, positions) -> FieldVector:
        """Gather the columns of `word` at `positions` into one vector, end
        to end in that order.

        For ``positions = [3, 0]`` and columns of 2, the result is
        ``[word[3], word[num_columns + 3], word[0], word[num_columns]]``.
        """
        indices = array(
            "Q",
            [
                entry * self.num_columns + position
                for position in positions
                for entry in range(self.column_size)
            ],
        )
        return word.query(indices)

    def check_columns(self, columns, count: int) -> FieldVector:
        """Check that `columns` is `count` columns end to end, as
        `columns_at` gathers them: a vector of ``count * column_size``
        elements of the code's field. Returns it.

        Raises ``ValueError`` otherwise.
        """
        if (
            not isinstance(columns, FieldVector)
            or columns.field != self.field
            or len(columns) != count * self.column_size
        ):
            raise ValueError(
                f"expected a vector of {count * self.column_size} elements of "
                f"the code's field ({count} column(s) of {self.column_size})"
            )
        return columns

    def leaf_digests_of(self, columns: FieldVector) -> memoryview:
        """Hash columns already gathered end to end, as `columns_at`
        returns them.

        Returns one digest per column, packed, 32 bytes each, in the order
        of the columns: what `leaf_digests` gives for the same columns of
        the whole codeword.
        """
        return columns.hash_elements(group=self.column_size, stride=self.column_size)

    def fold_columns(self, columns: FieldVector, challenges: list) -> FieldVector:
        """Fold columns given end to end at `challenges`.

        Returns a vector with one element per column: for a column
        ``(c_0, ..., c_(2^k - 1))``, the sum over `e` of `c_e` times the
        product of the challenges ``challenges[i]`` with bit `i` of `e`
        set. For a column ``(c_0, c_1, c_2, c_3)`` and challenges
        ``(a_1, a_2)`` it is ``c_0 + c_1 a_1 + c_2 a_2 + c_3 a_1 a_2``.

        For a column of a codeword at the point `z`, this is the value at
        `z` of the codeword folded `folding` times at the challenges
        [ACFY24b, Def. 4.14], the first challenge first.

        The columns and the challenges are over one field, and so is the
        result: the code's field or, for a code over a prime field, an
        extension the columns were embedded in (`embed`).
        Challenges of another field than the columns raise ``ValueError``.

        :param challenges: `folding` elements of one field.
        """
        if len(challenges) != self.folding:
            raise ValueError(
                f"expected {self.folding} challenges, got {len(challenges)}"
            )
        if any(getattr(a, "field", None) != columns.field for a in challenges):
            raise ValueError("the challenges are not elements of the columns' field")
        if len(columns) % self.column_size:
            raise ValueError(
                f"{len(columns)} elements are not whole columns of {self.column_size}"
            )
        # Entries are adjacent within a column, so one step pairs the
        # coefficients that differ in the lowest remaining bit.
        folded = columns
        for challenge in challenges:
            even, odd = folded.split_even_odd()
            folded = even.fma(odd, challenge, out=even)
        return folded
