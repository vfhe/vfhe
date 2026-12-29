# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for a prime field inside its extensions: arithmetic between
elements of the two, and tables over the prime field bound at values of the
extension, against the same tables embedded first."""

from __future__ import annotations

import operator
from typing import Any

import pytest
from vfhe.arith import (
    MLE,
    ExtensionField,
    MLE_Basis,
    PseudoMersenneField,
    compositum,
    embed,
    is_extension_of_prime_field,
)

P50 = 562949948178433
N = 6


@pytest.fixture(params=["word, degree 2", "word, degree 4", "pseudo_mersenne"])
def fields(request) -> tuple[Any, Any]:
    """A prime field and an extension of it."""
    if request.param == "pseudo_mersenne":
        base = PseudoMersenneField.generate(100, two_adicity=8)
        return base, PseudoMersenneField(base.prime, degree=2)
    return ExtensionField(P50, 1, 1), ExtensionField(P50, int(request.param[-1]), 5)


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_elements_of_the_two_fields_combine_in_the_extension(fields, op):
    base, extension = fields
    a = base.random_element(b"a")
    b = extension.random_element(b"b")
    embedded = embed(a, extension)
    assert embedded == extension(int(a))
    assert op(a, b) == op(embedded, b)
    assert op(b, a) == op(b, embedded)
    assert op(a, b).field == op(b, a).field == extension


def test_the_embedding_of_a_field_in_itself_is_the_identity(fields):
    for field in fields:
        table = MLE(field=field, num_vars=1, evaluations=[3, 5])
        for value in (field(3), table.table, table):
            assert embed(value, field) is value
    assert embed(7, fields[1]) == 7  # an integer is over no field
    assert embed(fields[0](7), None) == fields[0](7)


def test_values_embed_only_in_an_extension_of_their_field(fields):
    base, extension = fields
    with pytest.raises(ValueError, match="does not embed"):
        embed(extension(3), base)
    with pytest.raises(ValueError, match="does not embed"):
        embed(base(3), ExtensionField((1 << 61) - 31, 1, 1))


def test_the_compositum_of_a_prime_field_and_its_extension(fields):
    base, extension = fields
    assert compositum([None, base, extension, base]) == extension
    assert compositum([base, base]) == base
    assert compositum([None]) is None
    with pytest.raises(ValueError, match="different domains"):
        compositum([extension, ExtensionField((1 << 61) - 31, 1, 1)])


def test_an_element_is_not_equal_to_its_embedding(fields):
    base, extension = fields
    assert base(5) != extension(5)
    assert extension(5) != base(5)


def test_elements_of_unrelated_fields_do_not_combine():
    a = ExtensionField(P50, 2, 5).one
    for other in (ExtensionField(P50, 4, 5), ExtensionField((1 << 61) - 31, 1, 1)):
        for op in (operator.add, operator.sub, operator.mul):
            with pytest.raises(TypeError):
                op(a, other.one)
            with pytest.raises(TypeError):
                op(other.one, a)
        assert a != other.one


@pytest.mark.parametrize("basis", list(MLE_Basis))
def test_a_table_is_bound_and_scaled_at_values_of_the_extension(fields, basis):
    base, extension = fields
    values = [base.random_element(bytes([i])) for i in range(1 << N)]
    f = MLE(field=base, num_vars=N, evaluations=values)
    if basis is MLE_Basis.coeff:
        f = f.to_coefficients()
    g = f.embed(extension)
    assert (g.field, g.basis, g.variables) == (extension, basis, f.variables)
    assert is_extension_of_prime_field(g.field, f.field)
    point = [extension.random_element(bytes([i, 1])) for i in range(N)]
    for position in (0, 2, N - 1):  # the first, a middle and the last variable
        at = {f.variables[position]: point[position]}
        bound, expected = (t.evaluate(at, in_place=False) for t in (f, g))
        assert bound.field == extension
        assert bound.table.to_list() == expected.table.to_list()
    scaled = f * point[0]
    assert scaled.table.to_list() == (g * point[0]).table.to_list()
    assert f.field == base and f.table.to_list()[1:3] == f.copy().table.to_list()[1:3]
    expected = g.evaluate(point, in_place=False).constant()
    assert f.evaluate(point, in_place=False).constant() == expected
    assert f.evaluate(point, in_place=True).constant() == expected
    assert f.field == extension
