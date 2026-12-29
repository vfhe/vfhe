# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `SmoothReedSolomon`, against the definitions of [ACFY24b].

Every symbol of a codeword is compared with a Horner evaluation, and
`fold_columns` with the fold of Definition 4.14 computed from the values of
the codeword on a block, at `x` and `-x`. The reference is plain Python over
field elements.

The cases run over an extension field whose root of unity is in the prime
field, one whose root is not (`2^61 - 1` has no root of order 4), and
pseudo-Mersenne fields of three and four limbs."""

import pytest
from vfhe.arith import Field, FieldVector, PseudoMersenneField
from vfhe.polycom import SmoothReedSolomon, bit_reverse
from vfhe.polycom.reed_solomon import geometric_sequence

_FIELDS = {
    "p50": lambda: Field(562949948178433, 2, 5),
    "mersenne61": lambda: Field((1 << 61) - 1, 2, 3),
    "pmf156": lambda: PseudoMersenneField.generate(156, two_adicity=10),
    "pmf208": lambda: PseudoMersenneField.generate(208, two_adicity=10),
    "pmf100-d2": lambda: PseudoMersenneField.generate(100, two_adicity=10, degree=2),
}

# (num_vars, inverse_rate, folding): several columns of several entries, one
# fold, rate one, the shortest code (as many columns as the inverse rate),
# and a fold of every variable but one.
_SHAPES = [(3, 2, 2), (4, 4, 1), (5, 1, 3), (2, 2, 2), (4, 2, 3)]


@pytest.fixture(params=list(_FIELDS))
def field(request):
    return _FIELDS[request.param]()


@pytest.fixture(params=_SHAPES, ids=lambda shape: "m{}c{}k{}".format(*shape))
def code(request, field):
    return SmoothReedSolomon(field, *request.param)


def _coefficients(code: SmoothReedSolomon) -> list:
    """Distinct nonzero coefficients, with elements outside the prime field
    where the field has them."""
    seed = b"reed-solomon test"
    vector = FieldVector(code.field, 1 << code.num_vars)
    vector.sample_random(seed)
    return vector.to_list()


def _horner(coefficients: list, x):
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value


def _encode(code: SmoothReedSolomon, coefficients: list) -> FieldVector:
    return code.encode(FieldVector(code.field, coefficients))


def _challenges(code: SmoothReedSolomon, count: int) -> list:
    return [code.field.random_element(bytes([i]) * 32) for i in range(count)]


def _fold_once(values: dict, challenge) -> dict:
    """Definition 4.14: the function `x^2 -> (f(x) + f(-x)) / 2 +
    challenge (f(x) - f(-x)) / (2 x)`, for `f` given as a map from points to
    values. Points are keyed by their digest."""
    folded = {}
    for x, value in values.values():
        _, opposite = values[(-x).digest()]
        square = x * x
        folded[square.digest()] = (
            square,
            (value + opposite) / 2 + challenge * (value - opposite) / (x * 2),
        )
    return folded


def test_every_symbol_is_an_evaluation(code):
    coefficients = _coefficients(code)
    word = _encode(code, coefficients)
    assert len(word) == code.length == code.num_columns * code.column_size
    for position in range(code.num_columns):
        z = code.points([position])[0]
        for entry in range(code.column_size):
            # F_e has the coefficients at the positions congruent to e.
            part = coefficients[entry :: code.column_size]
            assert word[entry * code.num_columns + position] == _horner(part, z)


def test_points_are_the_odd_powers_of_the_root_in_bit_reversed_order(code):
    bits = code.num_columns.bit_length() - 1
    points = code.points(range(code.num_columns)).to_list()
    assert points == [
        code.root ** (2 * bit_reverse(j, bits) + 1) for j in range(code.num_columns)
    ]
    assert len({point.digest() for point in points}) == code.num_columns
    assert code.root**code.num_columns == -code.field.one
    last = code.num_columns - 1
    some = code.points([last, 0, last]).to_list()
    assert some == [points[last], points[0], points[last]]
    for outside in (code.num_columns, -1):
        with pytest.raises(IndexError):
            code.points([0, outside])


@pytest.mark.parametrize("length", [1, 2, 5, 8, 13])
def test_a_geometric_sequence(code, length):
    first, ratio = code.field(3), code.root
    terms = geometric_sequence(first, ratio, length).to_list()
    assert terms == [first * ratio**i for i in range(length)]


def test_fold_columns_is_the_fold_of_the_definition(code):
    """The block of `z` is the `2^k` points `y` with `y^(2^k) = z`; they are
    odd powers of a root `v` of order `2 * length` with `v^(2^k) = root`."""
    coefficients = _coefficients(code)
    word = _encode(code, coefficients)
    challenges = _challenges(code, code.folding)
    # The code of the same polynomials with one column per point of L.
    whole = SmoothReedSolomon(code.field, code.num_vars + 1, code.inverse_rate, 1)
    v = whole.root ** (whole.num_columns // code.length)
    assert v**code.column_size == code.root
    positions = list(range(code.num_columns))
    folded = code.fold_columns(code.columns_at(word, positions), challenges)
    for position in positions:
        z = code.points([position])[0]
        exponent = 2 * bit_reverse(position, code.num_columns.bit_length() - 1) + 1
        block = [
            v ** (exponent + 2 * code.num_columns * i) for i in range(code.column_size)
        ]
        values = {y.digest(): (y, _horner(coefficients, y)) for y in block}
        for challenge in challenges:
            values = _fold_once(values, challenge)
        ((point, value),) = values.values()
        assert point == z
        assert folded[position] == value


def test_folding_a_codeword_encodes_the_folded_polynomial(code):
    """Folding at `(a_1, ..., a_k)` takes the polynomial with multilinear
    coefficients `c` to the one with the first `k` variables set to the
    challenges [ACFY24b, Claim 4.15]."""
    coefficients = _coefficients(code)
    word = _encode(code, coefficients)
    challenges = _challenges(code, code.folding)
    folded_coefficients = coefficients
    for challenge in challenges:
        folded_coefficients = [
            even + challenge * odd
            for even, odd in zip(
                folded_coefficients[0::2], folded_coefficients[1::2], strict=True
            )
        ]
    folded = code.fold_columns(
        code.columns_at(word, range(code.num_columns)), challenges
    )
    for position in range(code.num_columns):
        assert folded[position] == _horner(
            folded_coefficients, code.points([position])[0]
        )


def test_the_example_of_the_class_docstring(field):
    code = SmoothReedSolomon(field, num_vars=3, inverse_rate=2, folding=2)
    word = code.encode(FieldVector(field, [1, 2, 3, 4, 5, 6, 7, 8]))
    assert (len(word), code.num_columns, code.column_size) == (16, 4, 4)
    a_1, a_2 = _challenges(code, 2)
    columns = code.columns_at(word, [0, 3])
    values = code.fold_columns(columns, [a_1, a_2])
    for index, position in enumerate([0, 3]):
        z = code.points([position])[0]
        column = [z * 5 + 1, z * 6 + 2, z * 7 + 3, z * 8 + 4]
        assert columns.to_list()[4 * index : 4 * index + 4] == column
        assert values[index] == (
            column[0] + column[1] * a_1 + column[2] * a_2 + column[3] * a_1 * a_2
        )


def test_columns_at_gathers_columns_end_to_end_in_the_order_asked(code):
    word = _encode(code, _coefficients(code))
    positions = [code.num_columns - 1, 0, code.num_columns - 1]
    gathered = code.columns_at(word, positions).to_list()
    expected = [
        word[entry * code.num_columns + position]
        for position in positions
        for entry in range(code.column_size)
    ]
    assert gathered == expected
    assert len(code.columns_at(word, [])) == 0


def test_leaf_digests_are_the_digests_of_the_gathered_columns(code):
    word = _encode(code, _coefficients(code))
    leaves = bytes(code.leaf_digests(word))
    assert len(leaves) == 32 * code.num_columns
    positions = list(reversed(range(code.num_columns)))
    digests = bytes(code.leaf_digests_of(code.columns_at(word, positions)))
    for index, position in enumerate(positions):
        assert (
            digests[32 * index : 32 * index + 32]
            == (leaves[32 * position : 32 * position + 32])
        )
    if code.folding < code.num_vars:
        # With every variable folded each F_e is a constant, and the
        # columns are equal.
        distinct = {leaves[32 * j : 32 * j + 32] for j in range(code.num_columns)}
        assert len(distinct) == code.num_columns


def test_malformed_inputs_are_refused(code, field):
    word = _encode(code, _coefficients(code))
    with pytest.raises(ValueError, match="coefficients"):
        code.encode(FieldVector(field, (1 << code.num_vars) * 2))
    with pytest.raises(ValueError, match="coefficients"):
        code.encode([1] * (1 << code.num_vars))
    with pytest.raises(ValueError, match="codeword"):
        code.leaf_digests(code.columns_at(word, [0]))
    columns = code.columns_at(word, [0, 1])
    assert code.check_columns(columns, 2) is columns
    with pytest.raises(ValueError, match="column"):
        code.check_columns(columns, 3)
    with pytest.raises(ValueError, match="column"):
        code.check_columns(columns.to_list(), 2)
    challenges = _challenges(code, code.folding)
    with pytest.raises(ValueError, match="challenges"):
        code.fold_columns(columns, challenges[:-1])
    with pytest.raises(ValueError, match="whole columns"):
        code.fold_columns(FieldVector(field, code.column_size + 1), challenges)


def test_challenges_of_another_field_are_refused(code):
    word = _encode(code, _coefficients(code))
    other = Field(1152921504577486849, 2, 11)
    challenges = [other.random_element(bytes(32))] * code.folding
    with pytest.raises(ValueError, match="not elements of the columns' field"):
        code.fold_columns(code.columns_at(word, [0]), challenges)
    with pytest.raises(ValueError, match="not elements of the columns' field"):
        code.fold_columns(code.columns_at(word, [0]), [1] * code.folding)


def test_parameters_are_validated(field):
    with pytest.raises(ValueError, match="power of two"):
        SmoothReedSolomon(field, 3, 3, 1)
    with pytest.raises(ValueError, match="folding"):
        SmoothReedSolomon(field, 3, 2, 0)
    with pytest.raises(ValueError, match="folding"):
        SmoothReedSolomon(field, 3, 2, 4)
    with pytest.raises(TypeError, match="transform"):
        SmoothReedSolomon(object(), 3, 2, 1)  # pyright: ignore[reportArgumentType]


def test_a_field_without_the_root_of_unity_is_refused():
    field = PseudoMersenneField.generate(156, two_adicity=6, max_two_adicity=6)
    SmoothReedSolomon(field, 5, 1, 1)  # 16 columns, a root of order 32
    SmoothReedSolomon(field, 5, 2, 1)  # 32 columns, a root of order 64
    with pytest.raises(ValueError, match="root of unity of order 128"):
        SmoothReedSolomon(field, 6, 2, 1)
    prime_field = Field((1 << 61) - 1, 1)  # roots of order 2 only
    with pytest.raises(ValueError, match="root of unity of order 4"):
        SmoothReedSolomon(prime_field, 2, 1, 1)


def test_the_digest_covers_every_parameter(field):
    code = SmoothReedSolomon(field, 4, 2, 2)
    assert code.digest() == SmoothReedSolomon(field, 4, 2, 2).digest()
    others = [
        SmoothReedSolomon(field, 5, 2, 2),
        SmoothReedSolomon(field, 4, 4, 2),
        SmoothReedSolomon(field, 4, 2, 1),
        SmoothReedSolomon(Field(1152921504577486849, 2, 11), 4, 2, 2),
    ]
    assert len({code.digest(), *(other.digest() for other in others)}) == 5
