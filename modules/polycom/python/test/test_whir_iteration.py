# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pieces of a WHIR iteration, against the protocol as
[ACFY24b, Construction 5.1] writes it.

`_run` below is that construction on oracles held in the clear: the two
parties in one function, every codeword readable, the challenges from a
seeded generator. It is written from the paper with the helpers of
`vfhe.polycom.whir` and plain element arithmetic, and it returns the checks
of the verifier that failed. The tests run it honestly, check what the
honest prover's tables satisfy after every iteration, and change one prover
message at a time.

The helpers themselves are compared with element-by-element definitions."""

import random

import pytest
from vfhe.arith import MLE, Field, FieldVector, PseudoMersenneField
from vfhe.piop.protocols.sumcheck.rounds import (
    interpolate_evals,
    prod_round_evals,
    prod_update_tables,
)
from vfhe.polycom import SmoothReedSolomon
from vfhe.polycom.basefold import _eq_combination, _powers
from vfhe.polycom.whir import (
    _combined_eq_table,
    _evaluate_univariate,
    _fix_first_variables,
    _query_claims_table,
    _univariate_point,
)

_FIELDS = {
    "p50": lambda: Field(562949948178433, 2, 5),
    "pmf156": lambda: PseudoMersenneField.generate(156, two_adicity=10),
}

# (num_vars, inverse_rate, folding parameters, queries per oracle): two
# iterations, one iteration, three iterations that fold every variable (the
# final polynomial is a constant), and unequal folding parameters.
_SHAPES = [
    (6, 2, (2, 2), (5, 4)),
    (5, 4, (3,), (6,)),
    (6, 2, (2, 2, 2), (4, 4, 3)),
    (7, 2, (3, 2), (5, 5)),
]


@pytest.fixture(params=list(_FIELDS))
def field(request):
    return _FIELDS[request.param]()


@pytest.fixture(
    params=_SHAPES, ids=lambda s: f"m{s[0]}c{s[1]}k{'-'.join(map(str, s[2]))}"
)
def shape(request):
    return request.param


class _Coins:
    """The verifier's randomness: field elements and distinct positions from
    a seeded generator."""

    def __init__(self, field, seed: int):
        self.field = field
        self.generator = random.Random(seed)  # noqa: S311 - test data

    def element(self):
        return self.field.random_element(self.generator.randbytes(32))

    def positions(self, bound: int, count: int) -> list[int]:
        return self.generator.sample(range(bound), count)


def _codes(field, num_vars: int, inverse_rate: int, foldings: tuple) -> list:
    """The code of each oracle: oracle `i` has the variables the earlier
    iterations left, and half the length of oracle `i - 1`."""
    codes = []
    left = num_vars
    for i, folding in enumerate(foldings):
        length = (inverse_rate << num_vars) >> i
        codes.append(SmoothReedSolomon(field, left, length >> left, folding))
        left -= folding
    return codes


def _random_polynomial(field, num_vars: int, seed: bytes = b"polynomial") -> MLE:
    table = FieldVector(field, 1 << num_vars)
    table.sample_random(seed)
    return MLE(field=field, num_vars=num_vars, evaluations=table)


def _sum_of_products(f: MLE, weight: MLE):
    return (f.table * weight.table).sum()


def _run(field, shape, point: list, value, f: MLE, tamper=None, seed: int = 1):
    """Construction 5.1 for the claim ``f(point) = value``, on oracles in
    the clear. `tamper(name, message)` returns the message the verifier
    gets in place of the prover's `message`; names are ``"round"``,
    ``"oracle"``, ``"answer"`` and ``"final"``. Returns the names of the
    verifier's checks that failed, in order."""
    num_vars, inverse_rate, foldings, queries = shape
    honest = tamper is None
    tamper = tamper or (lambda _name, message: message)
    coins = _Coins(field, seed)
    codes = _codes(field, num_vars, inverse_rate, foldings)
    failed = []

    # The prover's tables, and the verifier's weight and running claim.
    weight = MLE.eq(field, point, variables=f.variables)
    word = codes[0].encode(f.to_coefficients().table)
    claims = [_by_coordinate(field, [point], [field.one])]
    claim = value

    for i, (code, folding, count) in enumerate(
        zip(codes, foldings, queries, strict=True)
    ):
        challenges = []
        for _ in range(folding):
            evals = tamper("round", prod_round_evals([f, weight]))
            if evals[0] + evals[1] != claim:
                failed.append(f"round {i}")
            challenge = coins.element()
            claim = interpolate_evals(evals, challenge)
            (f, weight), _ = prod_update_tables(
                [f, weight], f.variables[0], challenge, [False, False]
            )
            challenges.append(challenge)
        claims = [_fix_first_variables(*terms, challenges) for terms in claims]
        if honest and not failed:
            # What the prover's tables satisfy after the rounds of a true
            # claim: the constraint on the folded polynomial.
            assert _sum_of_products(f, weight) == claim

        positions = coins.positions(code.num_columns, count)
        folded = code.fold_columns(code.columns_at(word, positions), challenges)
        if i + 1 < len(codes):
            next_code = codes[i + 1]
            next_word = tamper("oracle", next_code.encode(f.to_coefficients().table))
            sample = _univariate_point(coins.element(), f.num_vars)
            answer = tamper("answer", f.evaluate(sample, in_place=False).constant())
            gamma = coins.element()
            points = [sample] + [
                _univariate_point(z, f.num_vars) for z in code.points(positions)
            ]
            coefficients = _powers(gamma, count + 1 + 1, field.one)[1:]
            weight = weight + _eq_combination(field, points, coefficients, f.variables)
            claims.append(_by_coordinate(field, points, coefficients))
            for coefficient, y in zip(
                coefficients, [answer, *folded.to_list()], strict=True
            ):
                claim = claim + coefficient * y
            word = next_word
        else:
            final = tamper("final", f.table)
            final_polynomial = MLE(
                field=field, variables=f.variables, evaluations=final
            )
            at_queries = _evaluate_univariate(
                final_polynomial.to_coefficients().table.to_list(),
                code.points(positions),
            )
            if at_queries != folded:
                failed.append("final queries")
            tables = [_combined_eq_table(*terms) for terms in claims]
            if sum((final * table).sum() for table in tables) != claim:
                failed.append("final sum")
    return failed


def _claim(field, shape):
    f = _random_polynomial(field, shape[0])
    point = [field.random_element(bytes([i + 1]) * 32) for i in range(shape[0])]
    return f, point, f.evaluate(point, in_place=False).constant()


def test_an_honest_run_is_accepted(field, shape):
    f, point, value = _claim(field, shape)
    assert _run(field, shape, point, value, f) == []
    assert _run(field, shape, point, value, f, seed=2) == []


def test_a_false_claim_is_rejected_at_the_first_round(field, shape):
    f, point, value = _claim(field, shape)
    assert _run(field, shape, point, value + field.one, f)[0] == "round 0"


def test_a_changed_round_message_is_rejected(field, shape):
    f, point, value = _claim(field, shape)

    def tamper(name, message):
        if name == "round" and message is not None:
            return (message[0] + field.one, message[1] - field.one, message[2])
        return message

    # The sum of the first two evaluations is kept, so a round's own check
    # passes; the claim it leaves is wrong, and a later sum check fails.
    failed = _run(field, shape, point, value, f, tamper)
    assert failed and failed[0] != "final queries"


def test_a_wrong_out_of_domain_answer_is_rejected(field, shape):
    if len(shape[2]) == 1:
        pytest.skip("one iteration has no out-of-domain sample")
    f, point, value = _claim(field, shape)

    def tamper(name, message):
        if name == "answer":
            return message + field.one
        return message

    assert _run(field, shape, point, value, f, tamper)[0] == "round 1"


def test_a_wrong_new_oracle_is_rejected(field, shape):
    """The prover sends the codeword of another polynomial and goes on
    honestly: the answers to the queries on it do not match the rounds."""
    if len(shape[2]) == 1:
        pytest.skip("one iteration sends no oracle")
    f, point, value = _claim(field, shape)
    codes = _codes(field, shape[0], shape[1], shape[2])

    def tamper(name, message):
        if name == "oracle" and message is not None and len(message) == codes[1].length:
            other = _random_polynomial(field, codes[1].num_vars, b"another")
            return codes[1].encode(other.to_coefficients().table)
        return message

    failed = _run(field, shape, point, value, f, tamper)
    assert failed and failed[0] in ("round 2", "final queries")


def test_a_wrong_final_polynomial_is_rejected(field, shape):
    f, point, value = _claim(field, shape)

    def tamper(name, message):
        if name == "final":
            return message + FieldVector(field, [1] * len(message))
        return message

    assert "final queries" in _run(field, shape, point, value, f, tamper)


def _by_coordinate(field, points: list, coefficients: list) -> tuple:
    """Claims as `_combined_eq_table` takes them: one vector per coordinate
    of the points, and the coefficients as a vector."""
    coordinates = [FieldVector(field, list(z)) for z in zip(*points, strict=True)]
    return coordinates, FieldVector(field, coefficients)


def test_univariate_point_gives_the_univariate_value(field):
    f = _random_polynomial(field, 4)
    coefficients = f.to_coefficients().table.to_list()
    z = field.random_element(b"z" * 32)
    point = _univariate_point(z, 4)
    assert point == [z, z**2, z**4, z**8]
    horner = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        horner = horner * z + coefficient
    assert f.evaluate(point, in_place=False).constant() == horner
    assert _univariate_point(z, 0) == []
    # Of a vector, the points of its elements by coordinate.
    zs = [z, field(3), field.one]
    together = _univariate_point(FieldVector(field, zs), 4)
    for j, element in enumerate(zs):
        assert [c.to_list()[j] for c in together] == _univariate_point(element, 4)


def test_evaluate_univariate_is_horner_at_every_point(field):
    coefficients = [field.random_element(bytes([i]) * 32) for i in range(5)]
    points = [field.random_element(bytes([i + 9]) * 32) for i in range(3)]
    values = _evaluate_univariate(coefficients, FieldVector(field, points))
    for point, value in zip(points, values.to_list(), strict=True):
        expected = sum(
            (c * point**e for e, c in enumerate(coefficients)), start=field.zero
        )
        assert value == expected


def _eq(point: list, bits: list, one):
    value = one
    for coordinate, bit in zip(point, bits, strict=True):
        value = value * (coordinate if bit else one - coordinate)
    return value


def test_claims_added_to_a_weight_are_scaled_eq_tables(field):
    """The prover's update of its weight, against the definition of eq."""
    weight = _random_polynomial(field, 3, b"weight")
    before = weight.table.to_list()
    points = [
        [field.random_element(bytes([7 * j + i + 1]) * 32) for i in range(3)]
        for j in range(2)
    ]
    coefficients = [field(3), field.random_element(b"c" * 32)]
    claims = _eq_combination(field, points, coefficients, weight.variables)
    updated = (weight + claims).table.to_list()
    for index in range(8):
        bits = [(index >> i) & 1 for i in range(3)]
        expected = before[index]
        for point, coefficient in zip(points, coefficients, strict=True):
            expected = expected + coefficient * _eq(point, bits, field.one)
        assert updated[index] == expected
    assert weight.table.to_list() == before


def test_claims_held_by_coordinate_are_the_table_the_prover_holds(field):
    """The same claims added and the same variables fixed, by coordinate and
    as a table."""
    variables = _random_polynomial(field, 4).variables
    first = [[field.random_element(bytes([i + 1]) * 32) for i in range(4)]]
    challenges = [field.random_element(bytes([i + 40]) * 32) for i in range(2)]
    second = [
        [field.random_element(bytes([9 * j + i + 60]) * 32) for i in range(2)]
        for j in range(3)
    ]
    coefficients = _powers(field(5), 3 + 1, field.one)[1:]

    table = MLE.eq(field, first[0], variables=variables)
    for variable, challenge in zip(variables[:2], challenges, strict=True):
        table = table.evaluate({variable: challenge}, in_place=False)
    table = table + _eq_combination(field, second, coefficients, table.variables)

    coordinates, ones = _by_coordinate(field, first, [field.one])
    fixed = _fix_first_variables(coordinates, ones, challenges)
    added = _by_coordinate(field, second, coefficients)
    assert _combined_eq_table(*fixed) + _combined_eq_table(*added) == table.table


@pytest.mark.parametrize("count", [1, 7, 8, 21, 97])
def test_the_tables_built_together_are_those_built_one_by_one(field, count):
    for num_vars in (0, 1, 5):
        rng = FieldVector(field, count * (num_vars + 1))
        rng.sample_random(bytes([count, num_vars]))
        values = rng.to_list()
        coefficients = values[:count]
        points = [values[count + j :: count] for j in range(count)]
        expected = FieldVector(field, 1 << num_vars)
        for point, coefficient in zip(points, coefficients, strict=True):
            expected = expected + MLE.eq(field, point).table * coefficient
        coordinates, vector = _by_coordinate(field, points, coefficients)
        before = [c.to_list() for c in (*coordinates, vector)]
        assert _combined_eq_table(coordinates, vector) == expected
        assert [c.to_list() for c in (*coordinates, vector)] == before


@pytest.mark.parametrize("shape", [(6, 2, 2), (5, 4, 1), (4, 2, 4), (7, 8, 3)])
def test_the_table_of_the_query_claims(field, shape):
    """The transform gives the table built from the points, for the queries
    of one column, of a few and of all, the constant polynomial included."""
    code = SmoothReedSolomon(field, *shape)
    num_vars = code.num_vars - code.folding
    n = code.num_columns
    for positions in ([n - 1], [0, n - 1, n // 2], list(range(n))[::-1]):
        positions = list(dict.fromkeys(positions))
        coefficients = FieldVector(field, len(positions))
        coefficients.sample_random(bytes(positions[:2]))
        points = _univariate_point(code.points(positions), num_vars)
        expected = _combined_eq_table(points, coefficients)
        assert _query_claims_table(code, positions, coefficients) == expected
    with pytest.raises(ValueError, match="all different"):
        code.transposed_evaluation([0, 0], FieldVector(field, 2))
