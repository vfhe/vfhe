# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for WHIR's soundness error and parameter selection.

`whir_soundness_error` is compared with the sum of [ACFY24b, Theorems 5.2
and 5.6]'s terms written out in this file, term by term from the paper, in
both regimes. `whir_parameters` is checked for what it promises (the error
it reports is the function's, it is below the target, the Johnson regime is
never worse, a small field is refused), its choices over a 208-bit field
are pinned, and a scheme built from its result proves and verifies with
messages of the size it counted."""

import math

import pytest
from vfhe.arith import MLE, Field, FieldVector, PseudoMersenneField
from vfhe.crypto import DIGEST_LEN
from vfhe.piop import IOP, Relation_Eval, Statement
from vfhe.polycom import (
    WHIR_REGIMES,
    LayerAnswers,
    Whir,
    WhirEval,
    whir_parameters,
    whir_proximity,
    whir_soundness_error,
)
from vfhe.polycom.parameters import _whir_message_bits


def test_proximity_in_the_two_regimes():
    delta, list_size = whir_proximity(0.25, None)
    assert 0.375 * (1 - 1e-5) < delta < 0.375 and list_size == 1
    delta, list_size = whir_proximity(0.25, 10)
    assert delta == pytest.approx(0.475) and list_size == pytest.approx(40)
    # The Johnson radius 1 - sqrt(rate) is approached from below.
    assert whir_proximity(0.25, 3)[0] < whir_proximity(0.25, 100)[0] < 0.5
    with pytest.raises(ValueError, match="at least 3"):
        whir_proximity(0.25, 2)


def _error_from_the_paper(
    size,
    num_vars,
    inverse_rate,
    folding_parameters,
    queries,
    multiplicities,
    claims,
    samples,
):
    """The round-by-round errors of [ACFY24b, Thm. 5.2], with Thm. 5.6's
    for the first combination, added up. Codeword `i` is `RS[F, L_i, m_i]`
    with `|L_i| = |L_0| / 2^i`."""
    iterations = len(folding_parameters)
    m = [num_vars - sum(folding_parameters[:i]) for i in range(iterations)]
    n = [inverse_rate * 2**num_vars / 2**i for i in range(iterations)]
    rho = [2 ** m[i] / n[i] for i in range(iterations)]
    delta, ell, agreement = [], [], []
    for i, mu in enumerate(multiplicities):
        if mu is None:
            delta.append((1 - rho[i]) / 2)
            ell.append(1)
            agreement.append(lambda length: length / size)
        else:
            delta.append(1 - (1 + 1 / (2 * mu)) * math.sqrt(rho[i]))
            ell.append(mu / rho[i])
            agreement.append(
                lambda length, mu=mu, r=rho[i]: (
                    (mu + 0.5) ** 7 * length**2 / (3 * r**1.5 * size)
                )
            )
    total = (claims + samples - 1) * ell[0] / size  # Theorem 5.6
    for i in range(iterations):
        for s in range(1, folding_parameters[i] + 1):  # eps^fold_{i,s}, d = 3
            total += 3 * ell[i] / size + agreement[i](n[i] / 2**s)
        total += ell[i] ** 2 / 2 * (2 ** m[i] / size) ** samples  # eps^out_i
        if i >= 1:  # eps^shift_i
            total += (1 - delta[i - 1]) ** queries[i - 1]
            total += ell[i] * (queries[i - 1] + samples) / size
    return total + (1 - delta[-1]) ** queries[-1]  # eps^fin


@pytest.mark.parametrize(
    ("multiplicities", "claims", "samples"),
    [
        ((None, None, None), 1, 1),
        ((None, None, None), 5, 2),
        ((12, 9, 4), 1, 1),
        ((12, None, None), 3, 1),
    ],
)
def test_the_error_is_the_sum_of_the_terms_of_the_paper(
    multiplicities, claims, samples
):
    shape = (2**200, 12, 4, (3, 4, 2), (150, 90, 70))
    expected = _error_from_the_paper(*shape, multiplicities, claims, samples)
    assert whir_soundness_error(*shape, multiplicities, claims, samples) == (
        pytest.approx(expected, rel=1e-4)
    )
    if multiplicities == (None, None, None) and (claims, samples) == (1, 1):
        assert whir_soundness_error(*shape) == pytest.approx(expected, rel=1e-4)


def test_the_error_moves_the_right_way():
    def error(**changes):
        arguments = {
            "size": 2**200,
            "num_vars": 12,
            "inverse_rate": 4,
            "folding_parameters": (4, 4),
            "queries": (100, 80),
            **changes,
        }
        return whir_soundness_error(**arguments)

    assert error(queries=(101, 80)) < error()
    assert error(queries=(100, 81)) < error()
    assert error(inverse_rate=8) < error()
    small = {"size": 2**70, "queries": (300, 300)}  # the field terms decide
    assert error(**small, claims=9) > error(**small)
    assert error(**{**small, "size": 2**69}) > error(**small)
    assert error(**small, num_out_of_domain_samples=2) != error(**small)


def test_the_example_of_the_docstring():
    error = whir_soundness_error(2**208, 16, 4, (4, 4, 4), (193, 137, 132))
    assert error < 2.0**-128


@pytest.fixture(scope="module")
def field208():
    return PseudoMersenneField.generate(208, two_adicity=20)


def test_the_choices_over_a_208_bit_field_are_pinned(field208):
    unique = whir_parameters(field208, 16)
    assert (unique.inverse_rate, unique.folding_parameters, unique.queries) == (
        4,
        (3, 3, 3),
        (192, 143, 133),
    )
    assert unique.multiplicities == (None, None, None)
    assert (unique.num_out_of_domain_samples, unique.final_vars) == (1, 7)
    johnson = whir_parameters(field208, 16, regime="johnson", inverse_rates=(4,))
    assert (johnson.inverse_rate, johnson.folding_parameters, johnson.queries) == (
        4,
        (3, 3, 3),
        (133, 66, 44),
    )
    assert johnson.multiplicities == (61, 55, 50)
    assert 100 < johnson.proof_bits / 8192 < 110  # KiB
    assert johnson.proof_bits < 0.6 * unique.proof_bits


def test_the_default_rates_depend_on_the_regime(field208):
    for regime, rates in (("unique", (2, 4)), ("johnson", (2, 4, 8, 16))):
        assert whir_parameters(field208, 16, regime=regime) == whir_parameters(
            field208, 16, regime=regime, inverse_rates=rates
        )
    # Here a rate below 1/4 is the better one in both regimes, so the
    # defaults are told apart by what they choose.
    assert whir_parameters(field208, 16, regime="johnson").inverse_rate == 16
    assert whir_parameters(field208, 16, inverse_rates=(4, 16)).inverse_rate == 16


@pytest.mark.parametrize("regime", WHIR_REGIMES)
@pytest.mark.parametrize("num_vars", [10, 16, 18])
def test_the_reported_error_is_the_function_s_and_meets_the_target(
    field208, regime, num_vars
):
    for claims in (1, 4):
        chosen = whir_parameters(field208, num_vars, regime=regime, claims=claims)
        assert chosen.soundness_error <= 2.0**-128
        assert chosen.soundness_error == whir_soundness_error(
            field208.exceptional_set_size,
            num_vars,
            chosen.inverse_rate,
            chosen.folding_parameters,
            chosen.queries,
            chosen.multiplicities,
            claims,
            chosen.num_out_of_domain_samples,
        )
        assert (
            len(chosen.deltas) == len(chosen.folding_parameters) == len(chosen.queries)
        )
        assert chosen.final_vars <= 8
        assert all(
            delta == whir_proximity(rate, mu)[0]
            for delta, mu, rate in zip(
                chosen.deltas,
                chosen.multiplicities,
                _rates(num_vars, chosen.inverse_rate, chosen.folding_parameters),
                strict=True,
            )
        )


def _rates(num_vars: int, inverse_rate: int, folding_parameters: tuple) -> list[float]:
    rates, left = [], num_vars
    for i, k in enumerate(folding_parameters):
        rates.append(2.0**left / ((inverse_rate << num_vars) >> i))
        left -= k
    return rates


def test_the_johnson_regime_is_never_worse_and_falls_back(field208):
    for num_vars in (12, 16, 20):
        unique = whir_parameters(field208, num_vars)
        johnson = whir_parameters(field208, num_vars, regime="johnson")
        assert johnson.proof_bits <= unique.proof_bits
    # At 156 bits the Johnson bound fits no codeword: the same choice from
    # the same rates.
    field156 = PseudoMersenneField.generate(156, two_adicity=20)
    rates = (2, 4, 8, 16)
    assert whir_parameters(
        field156, 16, regime="johnson", inverse_rates=rates
    ) == whir_parameters(field156, 16, inverse_rates=rates)


def test_what_cannot_be_chosen_is_refused(field208):
    small = Field(562949948178433, 2, 5)  # about 2^98 elements
    with pytest.raises(ValueError, match="no whir parameters reach 2\\^-128"):
        whir_parameters(small, 10)
    assert whir_parameters(small, 10, security_bits=60).soundness_error <= 2.0**-60
    no_roots = PseudoMersenneField.generate(208, two_adicity=8, max_two_adicity=8)
    with pytest.raises(ValueError, match="no root of unity"):
        whir_parameters(no_roots, 16)
    with pytest.raises(ValueError, match="regime"):
        whir_parameters(field208, 16, regime="capacity")
    with pytest.raises(ValueError, match="challenges' field must be"):
        whir_parameters(field208, 16, challenge_domain=small)
    with pytest.raises(ValueError, match="power of two"):
        whir_parameters(field208, 16, inverse_rates=(3,))
    with pytest.raises(ValueError, match="num_vars"):
        whir_parameters(field208, 1)
    assert whir_parameters(field208, 16, max_final_vars=4).final_vars <= 4


def test_chosen_parameters_build_a_scheme_whose_proof_has_the_counted_size():
    field = Field(562949948178433, 2, 5)
    chosen = whir_parameters(field, 10, security_bits=40, claims=1)
    scheme = Whir(
        field,
        chosen.num_vars,
        chosen.inverse_rate,
        chosen.folding_parameters,
        chosen.num_out_of_domain_samples,
    )
    table = FieldVector(field, 1 << 10)
    table.sample_random(b"parameters")
    f = MLE(field=field, num_vars=10, evaluations=table)
    oracle, _ = scheme.commit(f)
    point = {
        v: field.random_element(bytes([i]) * 32) for i, v in enumerate(f.variables)
    }
    value = f.evaluate(point, in_place=False).constant()

    def iop_and_statement():
        iop = IOP(domain=field, fiat_shamir=True)
        protocol = WhirEval(scheme, chosen.queries)
        iop.register(Relation_Eval, protocol)
        statement = Statement(
            Relation_Eval(), oracles=(oracle,), point=point, value=value
        )
        return iop, protocol, statement

    iop, protocol, statement = iop_and_statement()
    proof = iop.prove(statement)
    checker, _, statement = iop_and_statement()
    assert checker.verify(statement, proof)
    assert protocol.soundness_error(
        statement, field, multiplicities=chosen.multiplicities
    ) == pytest.approx(chosen.soundness_error)
    assert protocol.soundness_error(statement) <= 2.0**-40 or any(chosen.multiplicities)

    element_bits = 2 * 64  # two words of the extension field's elements
    elements = digests = multiproof_digests = 0
    for _, message in proof.messages:
        if isinstance(message, LayerAnswers):
            elements += len(message.leaves[0])
            multiproof_digests += len(message.multiproof) // DIGEST_LEN
        elif isinstance(message, bytes):
            digests += 1
        else:
            elements += len(message)
    counted = _whir_message_bits(
        element_bits,
        8 * DIGEST_LEN,
        chosen.num_vars,
        chosen.folding_parameters,
        chosen.queries,
        chosen.num_out_of_domain_samples,
    )
    assert counted == elements * element_bits + digests * 8 * DIGEST_LEN
    # The multiproofs are at most one path per query.
    paths = sum(
        count * (code.num_columns.bit_length() - 1)
        for count, code in zip(chosen.queries, scheme.codes, strict=True)
    )
    assert 0 < multiproof_digests <= paths
