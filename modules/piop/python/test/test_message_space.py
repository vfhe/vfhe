# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for message spaces: each one contains the messages it names and no
other, a read rejects a message outside its message space, and the sumcheck
verifiers reject messages of another length than their statement gives."""

import pytest
from vfhe.arith import MLE, Field, FieldVector, MLE_Variable, Polynomial, Ring
from vfhe.piop import IOP, MessageSpace, Rejection, Statement, TableOracle
from vfhe.piop.message_space import is_element
from vfhe.piop.protocols import Sumcheck, SumcheckProd
from vfhe.piop.relations import Relation_Sum, Relation_SumProd


class _IntDomain:
    """A stand-in domain for integer tables: every challenge is 2."""

    def random_exceptional(self):
        return 2


def _fields():
    return Field(2**255 - 19), Field((1 << 61) - 1)


def test_an_element_belongs_to_its_own_domain_only():
    field, other = _fields()
    ring = Ring(1024, prime_size=[49], split_degree=4)
    assert is_element(field, field(3))
    assert not is_element(field, other(3))
    assert not is_element(field, 3)
    assert is_element(ring, Polynomial(ring).from_array([3]))
    assert not is_element(ring, field(3))
    # Any domain that is neither a field nor a ring stands for the integers.
    assert is_element(_IntDomain(), 3)
    assert not is_element(_IntDomain(), field(3))


def test_tuple_spaces_check_the_type_the_count_and_every_entry():
    field, other = _fields()
    a, b = field(1), field(2)
    assert MessageSpace.element(field).contains(a)
    assert not MessageSpace.element(field).contains((a,))

    pair = MessageSpace.elements(field, 2)
    assert pair.contains((a, b))
    assert not pair.contains((a, b, a))
    assert not pair.contains([a, b])
    assert not pair.contains((a, other(2)))
    assert MessageSpace.elements(field, 0).contains(())

    mixed = MessageSpace.element_per_domain([field, other])
    assert mixed.contains((a, other(2)))
    assert not mixed.contains((other(2), a))
    assert not mixed.contains((a,))


def test_vector_and_table_spaces():
    field, other = _fields()
    vector = FieldVector(field, [1, 2, 3, 4])
    assert MessageSpace.vector(field, 4).contains(vector)
    assert not MessageSpace.vector(field, 2).contains(vector)
    assert not MessageSpace.vector(other, 4).contains(vector)
    assert not MessageSpace.vector(field, 4).contains(tuple(vector.to_list()))

    # A table's entries travel as a vector, or as a tuple of elements.
    entries = MessageSpace.table_entries(field, 4)
    assert entries.contains(vector)
    assert entries.contains(tuple(vector.to_list()))
    assert not entries.contains(tuple(vector.to_list())[:3])
    assert not entries.contains((1, 2, 3, 4))


def test_byte_string_space():
    space = MessageSpace.byte_string(4)
    assert space.contains(b"abcd")
    assert not space.contains(b"abc")
    assert not space.contains("abcd")


def test_a_message_space_without_a_domain_takes_the_default():
    field, other = _fields()
    space = MessageSpace.elements(None, 2)
    assert space.contains((field(1), field(2)), field)
    assert not space.contains((field(1), field(2)), other)
    assert space.contains((1, 2))
    # A vector space built without a field takes the default too.
    vector = FieldVector(field, [1, 2])
    assert MessageSpace.vector(None, 2).contains(vector, field)
    assert not MessageSpace.vector(None, 2).contains(vector, other)


def test_read_rejects_a_message_outside_its_message_space():
    field, _ = _fields()
    iop = IOP(domain=field)

    async def run():
        t = iop.transcript
        t.write("a", (field(1), field(2)))
        t.write("b", (field(1), field(2)))
        t.write("c", (field(1), field(2)))
        assert len(await t.read("a", MessageSpace.elements(field, 2))) == 2
        # No domain named: the IOP's.
        assert len(await t.read("b", MessageSpace.elements(None, 2))) == 2
        with pytest.raises(Rejection, match="c: expected a tuple of 3 elements"):
            await t.read("c", MessageSpace.elements(field, 3))
        # Without a message space the message comes back as it was written.
        assert len(await t.read("c")) == 2

    iop.loop.run_until_complete(run())


def test_sumcheck_rejects_a_round_message_with_another_number_of_evaluations():
    # f = 1 + 2 X over one variable: g(0) = 1, g(1) = 3, sum 4. The prover
    # sends the same line on three nodes; a multilinear table's round message
    # has two.
    v = [MLE_Variable("x0")]
    f = MLE(variables=v, coefficients=[1, 2])
    statement = Statement(Relation_Sum(), oracles=[TableOracle(f)], value=4)

    def verdict(message):
        iop = IOP(domain=_IntDomain())
        iop.register(Relation_Sum, Sumcheck())
        iop.transcript.write("sumcheck/g0", message)
        return iop.loop.run_until_complete(iop.verifier.verify(statement._fork()))

    assert verdict((1, 3))
    assert not verdict((1, 3, 5))
    assert not verdict((1,))


def test_sumcheckprod_rejects_final_values_of_another_count():
    # The honest round message and final values of f * g for f = 1 + 2 X,
    # g = 1, at the challenge 2: g_0 = (1, 3, 5), f(2) = 5, g(2) = 1.
    v = [MLE_Variable("x0")]
    f = MLE(variables=v, coefficients=[1, 2])
    g = MLE(variables=v, coefficients=[1, 0])
    statement = Statement(
        Relation_SumProd(), oracles=[TableOracle(f), TableOracle(g)], value=4
    )

    def verdict(values):
        iop = IOP(domain=_IntDomain())
        iop.register(Relation_SumProd, SumcheckProd())
        iop.transcript.write("sumcheckprod/g0", (1, 3, 5))
        iop.transcript.write("sumcheckprod/vals", values)
        return iop.loop.run_until_complete(iop.verifier.verify(statement._fork()))

    assert verdict((5, 1))
    # One value more whose product still equals the claim.
    assert not verdict((5, 1, 1))
    assert not verdict((5,))
