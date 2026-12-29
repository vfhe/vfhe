# SPDX-FileCopyrightText: 2026 The vfhe authors
# SPDX-License-Identifier: Apache-2.0
"""WHIR [ACFY24b]: a commitment scheme for multilinear polynomials over a
field with roots of unity.

`Whir` commits to a table of `2^m` field elements, the values of a
multilinear polynomial on the hypercube, and `WhirEval` proves claims
`f(z) = y` on committed polynomials inside an `IOP`::

    scheme = Whir(field, num_vars=16, inverse_rate=4, folding_parameters=(4, 4, 4))
    oracle, opening = scheme.commit(f, prover=iop.prover)
    iop.register(Relation_Eval, WhirEval(scheme, queries=(193, 137, 132)))
    statement = Statement(Relation_Eval(), oracles=[oracle], point=z, value=y)

The commitment is the Merkle root of a Reed-Solomon codeword
(`SmoothReedSolomon`) together with the value of the polynomial at a point
derived from the root. A proof is a few shorter codewords, each under a
Merkle root, with the columns the verifier asks to see. The parameters
above are an example: `whir_parameters` chooses them for a security level,
and `WhirEval.soundness_error` reports the error of the ones it is given.

**The protocol.** WHIR proves that a committed codeword `f` is the encoding
of a multilinear polynomial `f^` that satisfies a *constraint*

    sum over b in {0,1}^m of f^(b) W(b) = sigma,

for a *weight* `W` and a *target* `sigma`. A claim `f^(z) = y` is the
constraint with `W = eq(z, .)` and `sigma = y`.

One iteration with *folding parameter* `k` replaces the codeword by a
shorter one. It runs in this order [ACFY24b, Construction 5.1]:

1. `k` sumcheck rounds on the constraint. The challenges `a = (a_1, ...,
   a_k)` fix the first `k` variables: what is left is a constraint on
   `g^ = f^(a, .)` with the weight `W(a, .)`.
2. The prover sends a codeword `g`, the encoding of `g^`.
3. The verifier sends an *out-of-domain sample* `z_0`, any field element,
   and the prover answers `y_0 = g^(z_0, z_0^2, z_0^4, ...)`, the value at
   `z_0` of the univariate polynomial that `g` encodes.
4. The verifier sends *shift queries* `z_1, ..., z_t`, points of
   columns of `f`, and a challenge `gamma`. It computes each `y_j`,
   the value at `z_j` of `f` folded at `a`, from one column of `f`
   (`SmoothReedSolomon.fold_columns`).
5. Both add the `t + 1` claims "the polynomial of `g` takes `y_j` at
   `z_j`" to the constraint, claim `j` scaled by ``gamma ** (j + 1)``.

After the last iteration the prover sends the remaining polynomial whole,
and the verifier checks the constraint on it directly, and the polynomial
against shift queries on the last codeword.

**What is sent.** A codeword is sent as the Merkle root of its columns
(``docs/HASHING.md``), and a shift query is answered by a column with the
leaves' multiproof (`LayerAnswers`). The verifier's coins are challenges
of the `IOP`. The folds, the samples and `gamma` are field elements. The
query positions are distinct, and both parties derive them from a bit
string (`query_positions`).

**The commitment's own sample.** The out-of-domain sample of the committed
codeword is drawn when the commitment is made, as a hash of the scheme's
parameters and the root, and its answer is part of the commitment
(`WhirCommitment.out_of_domain_values`). Every proof starts from the constraint
that joins that claim and the claims being proven, claim `j` scaled by
``gamma_0 ** j`` for one more challenge `gamma_0` [ACFY24b, Construction
5.5].

**Several polynomials.** Claims on several commitments of one scheme are
proven by one run on a random combination of the polynomials; `WhirEval`
says how.

**What is proven where.** One proof for one commitment is Construction 5.1
of [ACFY24b], whose soundness is its Theorem 5.2, and a proof for several
is its Construction 7.4 with Theorem 7.5. The columns in place of blocks,
the distinct positions, the sample computed by a hash when the commitment
is made, and the reduction to a common point before Construction 7.4 are
this library's choices.

[ACFY24b] Arnon, Chiesa, Fenzi, Yogev. WHIR: Reed-Solomon Proximity Testing
with Super-Fast Verification. EUROCRYPT 2025. ePrint 2024/1586.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

from vfhe.arith import (
    MLE,
    Field,
    FieldVector,
    MLE_Variable,
    embed,
    is_extension_of_prime_field,
)
from vfhe.arith.mle import vector_table
from vfhe.crypto import DIGEST_LEN, Merkle, chain_digest, int_digest
from vfhe.piop import (
    CommittedOracle,
    FiatShamirChain,
    MessageSpace,
    OracleMessages,
    Protocol,
    Prover,
    Rejection,
    Relation,
    Relation_Eval,
    Statement,
    TableOracle,
    Verifier,
    element_digest,
)
from vfhe.piop.messages import table_from_message, table_message
from vfhe.piop.protocols.sumcheck.rounds import (
    interpolate_evals,
    prod_round_evals,
    prod_update_tables,
)

from .basefold import (
    LayerAnswers,
    _combination,
    _eq_combination,
    _powers,
    _prove_common_point,
    _verify_common_point,
)
from .queries import query_positions
from .reed_solomon import SmoothReedSolomon, geometric_sequence

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vfhe.arith import FieldElement
    from vfhe.piop import Oracle


def _univariate_point(z, num_vars: int) -> list:
    """Return the point ``(z, z^2, z^4, ..., z^(2^(num_vars - 1)))``.

    A multilinear polynomial takes there the value at `z` of the univariate
    polynomial with the same coefficients: the monomial of `X^e` has the
    variables at the set bits of `e`, and the product of `z^(2^i)` over
    those bits is `z^e`. [ACFY24b] writes it ``pow(z, m)``.

    For a vector `z` of several elements each coordinate is a vector too,
    with that coordinate of every element's point.
    """
    point = []
    power = z
    for _ in range(num_vars):
        point.append(power)
        power = power * power
    return point


def _combined_eq_table(
    coordinates: list[FieldVector], coefficients: FieldVector
) -> FieldVector:
    """Return the table of ``sum_j coefficients[j] * eq(points[j], .)``, for
    points given by coordinate: ``coordinates[k][j]`` is coordinate `k` of
    point `j`.

    The points' tables are built side by side, so the number of vector
    operations does not grow with the number of points. The memory does: this
    is for many points and a small table.
    """
    # Filled up to 2^bits points with points of coefficient zero.
    bits = (len(coefficients) - 1).bit_length()
    padding = FieldVector(coefficients.field, (1 << bits) - len(coefficients))
    # Row b of `tables` holds entry b of each point's table. A variable
    # doubles the rows: the new ones are the old times its coordinate z, and
    # the old become the old times 1 - z.
    tables = FieldVector.concat([coefficients, padding])
    for k, coordinate in enumerate(coordinates):
        z = FieldVector.concat([coordinate, padding])
        high = tables * z.reindex([*range(bits), *[None] * k])
        tables = FieldVector.concat([tables - high, high])
    # Each row summed over its points, two halves at a time.
    for _ in range(bits):
        even, odd = tables.split_even_odd()
        tables = even.add(odd, out=even)
    return tables


def _query_claims_table(
    code: SmoothReedSolomon, positions: Sequence[int], coefficients: FieldVector
) -> FieldVector:
    """Return the table of ``sum_j coefficients[j] * eq(points[j], .)``, for
    ``points[j]`` the `_univariate_point` of the column of `code` at
    ``positions[j]``.

    It is what `_combined_eq_table` gives for those points, computed with a
    transform (`SmoothReedSolomon.transposed_evaluation`), for a large table.
    """
    # The weights of a sum over the polynomial's coefficients, turned into
    # those of the same sum over its values. In each variable the
    # coefficients are (v_0, v_1 - v_0), so weights (p_0, p_1) on them are
    # (p_0 - p_1, p_1) on the values. Each round takes the lowest variable
    # and puts it last.
    weights = code.transposed_evaluation(positions, coefficients)
    for _ in range(len(weights).bit_length() - 1):
        even, odd = weights.split_even_odd()
        weights = FieldVector.concat([even - odd, odd])
    return weights


def _fix_first_variables(
    coordinates: list[FieldVector], coefficients: FieldVector, challenges: list
) -> tuple[list[FieldVector], FieldVector]:
    """Fix the first variables of ``sum_j coefficients[j] * eq(points[j], .)``
    to `challenges`, and return the coordinates and the coefficients of the
    result, for points given as in `_combined_eq_table`.

    For example, ``3 eq((p_1, p_2), .)`` with its first variable fixed to `a`
    is ``3 eq(p_1, a) eq((p_2), .)``: the points lose their first coordinate
    and the coefficients are scaled.
    """
    one = coefficients.field.one
    for z, r in zip(coordinates, challenges, strict=False):
        # eq(z, r) = z (2 r - 1) + (1 - r)
        coefficients = coefficients * (z * (r + r - one) + (one - r))
    return coordinates[len(challenges) :], coefficients


def _evaluate_univariate(coefficients: list, points: FieldVector) -> FieldVector:
    """Return the values at `points` of the polynomial with the given
    `coefficients`, that of `X^e` at position `e`, as one vector: Horner's
    rule on all the points at once."""
    values = FieldVector(points.field, len(points))
    for coefficient in reversed(coefficients):
        values.mul(points, out=values)
        values.add(coefficient, out=values)
    return values


def whir_proximity(rate: float, multiplicity: int | None) -> tuple[float, float]:
    """Return the proximity parameter and the list size that the soundness
    analysis takes for a Reed-Solomon code of the given `rate`.

    Returns ``(delta, list_size)``: every word has at most `list_size`
    codewords within relative distance `delta`.

    - With ``multiplicity=None``, unique decoding: a list of 1, and
      `delta` is ``(1 - rate) / 2`` times ``1 - 2^-20``, since the bound
      itself is excluded [ACFY24b, Corollary 4.11]. For rate 1/4, `delta`
      is just below 0.375.
    - With an integer ``multiplicity = mu``, the Johnson regime:
      ``delta = 1 - (1 + 1 / (2 mu)) sqrt(rate)`` and a list of
      ``mu / rate``, the Johnson bound [ACFY24b, Theorem 4.3] at distance
      ``sqrt(rate) / (2 mu)`` from ``1 - sqrt(rate)``. For rate 1/4 and
      ``mu = 10``, `delta` is 0.475 and the list has 40 codewords.

    The multiplicity is the parameter of [BCGM25, Theorem 9.2], which
    holds from 3 on. A larger one brings `delta` closer to the Johnson
    radius ``1 - sqrt(rate)``, and makes the list and the agreement error
    larger.
    """
    if multiplicity is None:
        # The bound of unique decoding is excluded [ACFY24b, Cor. 4.11].
        return (1 - 2.0**-20) * (1 - rate) / 2, 1.0
    if multiplicity < 3:
        raise ValueError(f"a multiplicity is at least 3, got {multiplicity}")
    return 1 - (1 + 1 / (2 * multiplicity)) * math.sqrt(rate), multiplicity / rate


def _field_terms(
    size: float,
    length: int,
    num_vars: int,
    folding: int,
    multiplicity: int | None,
    combined: int,
    num_samples: int,
) -> float:
    """Return the soundness errors of one codeword that do not depend on
    the number of queries on it.

    The codeword has `length` symbols, encodes `num_vars` variables and
    has the folding parameter `folding`; `delta` and `l` are its proximity
    parameter and list size (`whir_proximity`). The result is the sum of:

    - the combination of `combined` claims into its constraint:
      ``combined * l / size``;
    - its `num_samples` out-of-domain samples: ``(l^2 / 2)
      (2^num_vars / size)^num_samples``;
    - its `folding` sumcheck rounds, round `r` adding ``3 l / size`` and
      the mutual correlated agreement error of the code at length ``n =
      length / 2^r``: ``n / size`` in unique decoding [ACFY24b, Corollary
      4.11], and ``(mu + 1/2)^7 n^2 / (3 rate^(3/2) size)`` in the Johnson
      regime with multiplicity `mu` [BCGM25, Theorem 9.2].
    """
    rate = 2.0**num_vars / length
    _, list_size = whir_proximity(rate, multiplicity)
    error = combined * list_size / size
    error += list_size**2 / 2 * (2.0**num_vars / size) ** num_samples
    for r in range(1, folding + 1):
        error += 3 * list_size / size
        n = length / 2**r
        if multiplicity is None:
            error += n / size
        else:
            error += (multiplicity + 0.5) ** 7 * n**2 / (3 * rate**1.5 * size)
    return error


def _bundle_terms(
    size: float,
    num_vars: int,
    inverse_rate: int,
    claims: int,
    polynomials: int,
    num_samples: int,
) -> float:
    """Return the soundness errors that a run on `polynomials` committed
    polynomials adds to a run on one, in unique decoding.

    The result is the sum of: ``(2 num_vars + claims - 1) / size`` for the
    reduction of `claims` claims to a common point; ``(polynomials - 1) /
    2 (2^num_vars / size)^num_samples`` for the out-of-domain samples of
    the commitments after the first; and ``(polynomials - 1) (n + 1) /
    size`` for the combination of the polynomials, `n` being the length of
    the committed codeword, ``inverse_rate * 2^num_vars``.
    """
    length = inverse_rate << num_vars
    error = (2 * num_vars + claims - 1) / size
    error += (polynomials - 1) / 2 * (2.0**num_vars / size) ** num_samples
    return error + (polynomials - 1) * (length + 1) / size


def whir_soundness_error(
    size: int,
    num_vars: int,
    inverse_rate: int,
    folding_parameters: Sequence[int],
    queries: Sequence[int],
    multiplicities: Sequence[int | None] | None = None,
    claims: int = 1,
    num_out_of_domain_samples: int = 1,
    polynomials: int = 1,
) -> float:
    """Return an upper bound on the probability that one WHIR proof of
    `claims` evaluation claims on `polynomials` committed polynomials is
    accepted when a claim is false, for challenges from a field of `size`
    elements.

    It is the sum of the round-by-round soundness errors of [ACFY24b,
    Theorems 5.2 and 5.6]. In the terms below, for codeword `i`:

    - ``n_i = inverse_rate * 2^num_vars / 2^i`` is its number of symbols;
    - `m_i` is the number of variables it encodes, those left by the
      folding parameters before it, and `k_i` is its folding parameter;
    - `delta_i` and `l_i` are its proximity parameter and list size
      (`whir_proximity`);
    - `err_i(n)` is the mutual correlated agreement error of a code of
      its rate and of length `n`;
    - `t_i` is the number of queries on it;
    - `s` is the number of out-of-domain samples per codeword.

    The terms:

    - the first combination: ``(claims + s - 1) l_0 / size``;
    - the out-of-domain samples of codeword `i`, the committed one
      included: ``(l_i^2 / 2) (2^(m_i) / size)^s``;
    - round `r = 1..k_i` of iteration `i`: ``3 l_i / size +
      err_i(n_i / 2^r)``;
    - the shift queries on codeword `i - 1` and the combination that
      follows, for `i >= 1`: ``(1 - delta_(i-1))^(t_(i-1)) + l_i
      (t_(i-1) + s) / size``;
    - the queries on the last codeword: ``(1 - delta)^t`` with its own
      `delta` and `t`.

    For example, over a field of ``2^208`` elements, ``num_vars = 16``,
    ``inverse_rate = 4``, ``folding_parameters = (4, 4, 4)`` and
    ``queries = (193, 137, 132)`` in unique decoding give an error
    below ``2^-128``.

    With ``multiplicities=None`` every codeword is analysed in unique
    decoding, and every term is a bound of [ACFY24b] for ``s = 1``. A
    codeword with a multiplicity is analysed up to the Johnson bound, on
    the agreement theorem of [BCGM25]. With more than one sample per
    codeword the two terms in `s` follow [ACFY24b, Lemma 4.25] and the
    same argument as for one sample; the paper states its theorem for
    one.

    The bounds are the paper's, for the paper's protocol. `WhirEval`
    departs from that protocol in the ways the docstring of this module
    lists: columns in place of blocks, distinct query positions, and the
    commitment's sample computed by a hash. That the bounds hold for it
    is this library's reading, not a statement of the paper.

    With several polynomials the run is on a combination of them
    (`WhirEval`). The term of the first combination becomes the last one
    below, the term of the committed codeword's out-of-domain samples is
    counted once per commitment, and two terms are added:

    - the reduction to a common point: ``(2 num_vars + claims - 1) /
      size``, as `basefold_soundness_error` counts it [CCCFGS26];
    - the out-of-domain samples of every commitment: `polynomials` times
      ``(1 / 2) (2^num_vars / size)^s``;
    - the combination of the polynomials: ``(polynomials - 1) n_0 /
      size`` for the agreement of `polynomials` words [ACFY24b, Corollary
      4.11], and ``(polynomials - 1) / size`` more [ACFY24b, Theorem
      7.5];
    - the first combination, of one claim at the common point and
      ``polynomials * s`` out-of-domain claims: ``polynomials * s / size``.

    Several polynomials are counted in unique decoding only, where every
    list has one codeword: a multiplicity for the committed codeword then
    raises ``ValueError``.

    This is the error of the interactive protocol. A proof under
    Fiat-Shamir adds a term for the hash, which is not counted here.

    :param multiplicities: None, or one entry per codeword: None for
        unique decoding, else the multiplicity of `whir_proximity`.

    [BCGM25] Bordage, Chiesa, Guan, Manzur. All Polynomial Generators
    Preserve Distance with Mutual Correlated Agreement. CCC 2026. ePrint
    2025/2051.
    """
    if multiplicities is None:
        multiplicities = [None] * len(folding_parameters)
    field_size = float(size)
    num_samples = num_out_of_domain_samples
    error = 0.0
    variables_left = num_vars
    if polynomials > 1:
        if multiplicities[0] is not None:
            raise ValueError(
                "several polynomials are counted in unique decoding only: give "
                "the committed codeword no multiplicity"
            )
        error += _bundle_terms(
            field_size, num_vars, inverse_rate, claims, polynomials, num_samples
        )
    # The claims combined into the committed codeword's first constraint;
    # for a later codeword, the queries on the one before and its samples.
    combined = (
        claims + num_samples - 1 if polynomials == 1 else polynomials * num_samples
    )
    for i, (parameter, count, multiplicity) in enumerate(
        zip(folding_parameters, queries, multiplicities, strict=True)
    ):
        length = (inverse_rate << num_vars) >> i
        error += _field_terms(
            field_size,
            length,
            variables_left,
            parameter,
            multiplicity,
            combined,
            num_samples,
        )
        delta, _ = whir_proximity(2.0**variables_left / length, multiplicity)
        error += (1 - delta) ** count
        variables_left -= parameter
        combined = count + num_samples
    return error


class WhirCommitment:
    """A commitment to a multilinear polynomial under `Whir`: public data,
    made once by `Whir.commit` and named by any number of evaluation
    claims.

    - `variables` are the committed variables; their order is the order of
      an evaluation point's coordinates.
    - `root` is the Merkle root of the codeword's columns.
    - `out_of_domain_values` holds the values the committer gives for the
      polynomial at the scheme's out-of-domain points for this root
      (`Whir.out_of_domain_points`), in order. Every proof checks them.
    """

    def __init__(self, variables: list, root: bytes, out_of_domain_values: Sequence):
        if len(root) != DIGEST_LEN:
            raise ValueError(f"a commitment root is {DIGEST_LEN} bytes")
        self.variables = list(variables)
        self.root = bytes(root)
        self.out_of_domain_values = tuple(out_of_domain_values)

    @property
    def num_vars(self) -> int:
        return len(self.variables)

    def digest(self) -> bytes:
        """Return what a Fiat-Shamir chain absorbs for this commitment: a
        hash of the root, the variables and the out-of-domain values."""
        return chain_digest(
            [
                b"whir-commitment",
                self.root,
                element_digest(self.variables),
                element_digest(self.out_of_domain_values),
            ]
        )

    def __repr__(self) -> str:
        return f"WhirCommitment(vars={self.num_vars}, root={self.root.hex()[:16]}…)"


class WhirOpening:
    """The prover's data for one `WhirCommitment`, kept as
    ``prover.witnesses[commitment]``: the polynomial, its codeword and the
    Merkle tree over the codeword's columns. The polynomial's table is
    over the field of the challenges, and the codeword over the field of
    the committed table; the two differ only for a scheme with a
    `challenge_domain` of its own."""

    __slots__ = ("polynomial", "tree", "word")

    def __init__(self, polynomial: MLE, word: FieldVector, tree: Merkle) -> None:
        self.polynomial = polynomial
        self.word = word
        self.tree = tree

    def __repr__(self) -> str:
        return f"WhirOpening(vars={self.polynomial.num_vars}, n={len(self.word)})"


def _challenge_field(domain: Field, challenge_domain: Field | None) -> Field:
    """Return the field the challenges are drawn in for tables over
    `domain`: `challenge_domain`, or `domain` when it is None.

    Raises ``ValueError`` unless that field is `domain` itself, or an
    extension of the prime field `domain` that `is_extension_of_prime_field`
    accepts.
    """
    if challenge_domain is None or challenge_domain == domain:
        return domain
    if not is_extension_of_prime_field(challenge_domain, domain):
        raise ValueError(
            "the challenges' field must be the tables' field or, for tables "
            "over a prime field, an extension of it of the same class"
        )
    return challenge_domain


class Whir:
    """The WHIR commitment scheme for multilinear polynomials in `num_vars`
    variables over `domain`.

    `commit` encodes a table and returns its committed oracle; `open`
    checks a commitment against a table; `WhirEval` proves evaluation
    claims. For example::

        scheme = Whir(field, num_vars=6, inverse_rate=2, folding_parameters=(2, 2))
        oracle, opening = scheme.commit(f)
        assert scheme.open(oracle.commitment, f)

    Here a proof has two iterations. The committed codeword has
    ``2 * 2**6 = 128`` elements in 32 columns of 4; the second codeword
    encodes a polynomial in 4 variables in 64 elements, 16 columns of 4;
    and the polynomial sent at the end has 2 variables.

    **Tables over a small field.** With `domain` a prime field and
    `challenge_domain` an extension of it, the tables and the committed
    codeword are over the prime field. Everything a challenge touches is over the
    extension: the points and values of the claims, the out-of-domain
    values, the later codewords and the final polynomial. The commit then
    costs what it costs over the prime field, and the soundness error is
    counted in the extension, with the same queries. [ACFY24b, sec. 6.2]
    measures this setting. For example::

        base = PseudoMersenneField.generate(100, two_adicity=22)
        extension = PseudoMersenneField(base.prime, degree=2)
        scheme = Whir(base, 16, 4, (4, 4), challenge_domain=extension)
        oracle, opening = scheme.commit(f)       # `f` over `base`
        # claims on `oracle` have their point and value in `extension`

    A prime of 100 bits is too small for 128 bits of soundness on its own.
    The two fields are both an `ExtensionField`, or both a
    `PseudoMersenneField` (`is_extension_of_prime_field`).

    The committed oracle has the field of its table as `domain` and the
    extension as `challenge_domain`: `Sumcheck` and `Zerocheck` on it draw
    their challenges in the extension, and end in claims this scheme opens.

    :param domain: The field of the tables, an `ExtensionField` or a
        `PseudoMersenneField`. It must have a root of unity of order twice
        the number of columns of every codeword (`codes`); for the
        committed one that is ``2 * inverse_rate * 2**(num_vars -
        folding_parameters[0])``.
    :param num_vars: The number of variables `m` of a committed polynomial.
    :param inverse_rate: A power of two; the committed codeword has
        ``inverse_rate * 2**num_vars`` elements.
    :param folding_parameters: The folding parameter of each iteration,
        each at least 1, summing to at most `num_vars`. Codeword `i` has
        half the elements of codeword `i - 1`, and encodes a polynomial in
        the variables the earlier iterations left.
    :param num_out_of_domain_samples: How many out-of-domain samples follow
        each codeword, the committed one included.
    :param challenge_domain: The field the challenges are drawn in:
        `domain`, the default, or an extension of it as above.
    """

    def __init__(
        self,
        domain: Field,
        num_vars: int,
        inverse_rate: int,
        folding_parameters: Sequence[int],
        num_out_of_domain_samples: int = 1,
        challenge_domain: Field | None = None,
    ):
        challenge_domain = _challenge_field(domain, challenge_domain)
        if not folding_parameters or sum(folding_parameters) > num_vars:
            raise ValueError(
                f"folding_parameters={tuple(folding_parameters)} must name at least "
                "one iteration and "
                f"sum to at most num_vars={num_vars}"
            )
        if num_out_of_domain_samples < 1:
            raise ValueError("every codeword gets at least one out-of-domain sample")
        #: The field of the committed tables.
        self.domain = domain
        #: The field every challenge is drawn in.
        self.challenge_domain = challenge_domain
        self.num_vars = num_vars
        self.inverse_rate = inverse_rate
        self.folding_parameters = tuple(folding_parameters)
        self.num_out_of_domain_samples = num_out_of_domain_samples
        #: The code of each iteration's codeword, the committed one first.
        self.codes: list[SmoothReedSolomon] = []
        variables_left = num_vars
        for i, parameter in enumerate(self.folding_parameters):
            length = (inverse_rate << num_vars) >> i
            self.codes.append(
                SmoothReedSolomon(
                    # Only the committed codeword is over the tables' field.
                    domain if i == 0 else challenge_domain,
                    variables_left,
                    length >> variables_left,
                    parameter,
                )
            )
            variables_left -= parameter
        #: The number of variables of the polynomial sent at the end.
        self.final_vars = variables_left
        self.openings: dict[WhirCommitment, WhirOpening] = {}

    def digest(self) -> bytes:
        """Return a 32-byte digest of the scheme's parameters: the code of
        every codeword, the number of out-of-domain samples and the field
        of the challenges."""
        return chain_digest(
            [
                b"whir",
                *(code.digest() for code in self.codes),
                int_digest(self.num_out_of_domain_samples),
                self.challenge_domain.digest(),
            ]
        )

    def out_of_domain_points(self, root: bytes) -> list:
        """Return the out-of-domain points of the committed codeword with
        Merkle root `root`: `num_out_of_domain_samples` field elements, a
        function of the scheme's parameters and the root.

        They are the challenges ``out_of_domain/0``, ``out_of_domain/1``,
        ... of a `FiatShamirChain` seeded with the scheme's digest and the
        root.
        """
        chain = FiatShamirChain(
            chain_digest([b"whir-out-of-domain", self.digest(), root])
        )
        return chain.challenges(
            "out_of_domain", self.challenge_domain, self.num_out_of_domain_samples
        )

    def _check_polynomial(self, f) -> None:
        """Check that `f` is a table this scheme commits to: an `MLE` over
        `domain` in the evaluation basis, with `num_vars` variables. Raises
        ``TypeError`` or ``ValueError`` otherwise."""
        if not vector_table(f) or f.field != self.domain:
            raise TypeError(
                "whir commits to tables of values over its field (an MLE in "
                "the evaluation basis)"
            )
        if f.num_vars != self.num_vars:
            raise ValueError(
                f"the polynomial has {f.num_vars} variables and the scheme "
                f"commits to {self.num_vars}"
            )

    def _commit_table(self, f: MLE) -> tuple[WhirCommitment, WhirOpening]:
        """Return the commitment to `f` and the prover's data for it."""
        code = self.codes[0]
        word = code.encode(f.to_coefficients().table)
        tree = Merkle.from_digests(code.leaf_digests(word))
        # The prover works on the table in the challenges' field from here
        # on; the codeword stays over the tables' field.
        f = embed(f, self.challenge_domain)
        values = [
            f.evaluate(_univariate_point(z, self.num_vars), in_place=False).constant()
            for z in self.out_of_domain_points(tree.root)
        ]
        return (
            WhirCommitment(f.variables, tree.root, values),
            WhirOpening(f, word, tree),
        )

    def commit(
        self, f: MLE, prover: Prover | None = None
    ) -> tuple[CommittedOracle, WhirOpening]:
        """Commit to the polynomial with the table `f`.

        Returns the committed oracle, which evaluation claims name, and the
        prover's data: the codeword and its tree, which every proof
        reuses.

        With `prover`, the data is stored on it: ``witnesses[commitment]``
        is what `WhirEval` proves against, and ``witnesses[oracle]`` the
        table a sumcheck prover uses when the oracle is one of its factors.
        Without, it is recorded on the scheme (`openings`), where the
        evaluation protocol of any prover finds it. The table must not
        change after the commit.

        :param f: An `MLE` over the scheme's field in the evaluation basis,
            with `num_vars` variables.
        """
        self._check_polynomial(f)
        commitment, opening = self._commit_table(f)
        oracle = CommittedOracle(f.variables, commitment, self)
        if prover is None:
            self.openings[commitment] = opening
        else:
            prover.witnesses[oracle] = f
            prover.witnesses[commitment] = opening
        return oracle, opening

    def open(self, commitment: WhirCommitment, f) -> bool:
        """Say whether `commitment` is the commitment to the table `f`: the
        same variables, the same root and the same out-of-domain values as
        committing to `f` gives."""
        if not isinstance(f, MLE) or f.variables != commitment.variables:
            return False
        try:
            self._check_polynomial(f)
        except (TypeError, ValueError):
            return False
        expected, _ = self._commit_table(f)
        return (
            expected.root == commitment.root
            and expected.out_of_domain_values == commitment.out_of_domain_values
        )


class WhirEval(Protocol):
    """The evaluation protocol of `Whir`: proves `Relation_Eval` claims on
    the oracles committed under `scheme`.

    Register it with ``iop.register(Relation_Eval, WhirEval(scheme,
    queries))``. It then receives, together, all the claims on the oracles
    that `scheme.commit` returned, and proves them with one run of WHIR.

    Claims on one polynomial start the run as they are. Claims on several
    polynomials `f_0, ..., f_(s-1)` are first brought to one run on one
    polynomial, as [ACFY24b, Construction 7.4] does:

    1. the claims are reduced to one value per polynomial at one common
       point, by a sumcheck when their points differ (the reduction
       Basefold's batched opening uses, [CCCFGS26]);
    2. the prover sends the value of every polynomial at the out-of-domain
       points of every commitment of the bundle, and the verifier checks
       that each polynomial's values at its own commitment's points are
       the commitment's;
    3. the verifier draws `alpha`, and the run is on ``sum_c alpha^c f_c``,
       with one claim at the common point and one at every out-of-domain
       point, each the same combination of the polynomials' values. The
       first codeword is not sent: a query on it is answered by every
       commitment's column, and the verifier combines the columns.

    The prover needs the `WhirOpening` of each commitment, from
    ``prover.witnesses[commitment]`` or from the scheme's own record. The
    verifier works from the commitments.

    :param scheme: The commitment scheme.
    :param queries: How many columns of each codeword the verifier
        opens, one count per iteration, each at most the number of columns
        of that codeword.
    """

    reduces_from: type[Relation] = Relation_Eval
    reduces_to: tuple[type[Relation], ...] = ()
    supported_domains: tuple[type, ...] = (Field,)
    batching = True  # every pending claim under its scheme at once

    def __init__(self, scheme: Whir, queries: Sequence[int]):
        queries = tuple(queries)
        if len(queries) != len(scheme.codes):
            raise ValueError(
                f"{len(queries)} query counts for {len(scheme.codes)} iterations"
            )
        for count, code in zip(queries, scheme.codes, strict=True):
            if not 1 <= count <= code.num_columns:
                raise ValueError(
                    f"{count} queries on a codeword of {code.num_columns} columns"
                )
        self.scheme = scheme
        self.queries = queries
        #: The field in which every challenge of this protocol is drawn.
        self.domain = scheme.challenge_domain

    def parameters(self) -> tuple:
        return (self.scheme, self.queries)

    def soundness_error(
        self,
        statement: Statement | None = None,
        domain=None,
        multiplicities: Sequence[int | None] | None = None,
        claims: int = 1,
        polynomials: int = 1,
    ) -> float:
        """Return `whir_soundness_error` for this protocol's scheme and
        queries: an upper bound on the probability that a proof of `claims`
        claims on `polynomials` committed polynomials is accepted when a
        claim is false. That function lists the terms and where each is
        proven.

        The challenges are counted in the protocol's own field, whatever
        `domain` is. `multiplicities` says how each codeword is analysed
        and is the caller's choice, since the protocol is the same in both
        regimes: None is unique decoding, proven in [ACFY24b];
        `whir_parameters` returns the ones it chose.
        """
        del statement, domain
        scheme = self.scheme
        return whir_soundness_error(
            self.domain.exceptional_set_size,
            scheme.num_vars,
            scheme.inverse_rate,
            scheme.folding_parameters,
            self.queries,
            multiplicities,
            claims,
            scheme.num_out_of_domain_samples,
            polynomials,
        )

    def bundle_key(self, oracle) -> object:
        """Return the key that groups claims into the bundles of this
        protocol: the scheme, for every oracle committed under it, so that
        one run proves all the claims on them; the oracle itself for any
        other."""
        if isinstance(oracle, CommittedOracle) and oracle.scheme is self.scheme:
            return ("scheme", id(self.scheme))
        return id(oracle)

    def _check_statement(self, statement: Statement) -> WhirCommitment:
        """Return the commitment the claim `statement` is on. Raises
        `TypeError` for a claim on an oracle this scheme did not commit."""
        (oracle,) = statement.oracles
        commitment = getattr(oracle, "commitment", None)
        if (
            not isinstance(oracle, CommittedOracle)
            or not isinstance(commitment, WhirCommitment)
            or oracle.scheme is not self.scheme
        ):
            raise TypeError(
                "the evaluation claim is not on an oracle committed under this "
                "scheme; name the oracle scheme.commit(f) returned"
            )
        if commitment.num_vars != self.scheme.num_vars or len(
            commitment.out_of_domain_values
        ) != (self.scheme.num_out_of_domain_samples):
            raise ValueError("the commitment was not made under this scheme")
        return commitment

    def _group_claims_by_commitment(
        self, statements: list[Statement]
    ) -> tuple[list[WhirCommitment], list[int], list[list]]:
        """Return the distinct commitments of the claims `statements`, in
        order of first appearance; for each claim, the index of its
        commitment in that list; and for each claim, its point in the order
        of its commitment's variables."""
        commitments: list[WhirCommitment] = []
        owners, points = [], []
        for statement in statements:
            commitment = self._check_statement(statement)
            index = next(
                (i for i, c in enumerate(commitments) if c is commitment), None
            )
            if index is None:
                index = len(commitments)
                commitments.append(commitment)
            owners.append(index)
            points.append([statement.point[v] for v in commitment.variables])
        return commitments, owners, points

    def _find_opening(self, prover: Prover, commitment: WhirCommitment) -> WhirOpening:
        """Return the prover's data for `commitment`: from
        ``prover.witnesses``, or from the scheme's record, which is then
        stored on the prover."""
        opening = prover.witnesses.get(commitment)
        if opening is None:
            opening = self.scheme.openings.get(commitment)
            if opening is not None:
                prover.witnesses[commitment] = opening
        if opening is None:
            raise LookupError(
                "no opening for this commitment: store the WhirOpening "
                "commit() returned under prover.witnesses[commitment]"
            )
        if not isinstance(opening, WhirOpening):
            raise TypeError(
                "the witness for a whir commitment must be the WhirOpening "
                "commit() returned"
            )
        if (
            not vector_table(opening.polynomial)
            or opening.polynomial.variables != commitment.variables
        ):
            raise TypeError("the opening does not match the commitment")
        return opening

    def _out_of_domain_claim_points(self, commitments: list[WhirCommitment]) -> list:
        """Return the points of the commitments' out-of-domain claims: for
        each commitment in order, the point of each of its samples."""
        return [
            _univariate_point(z, self.scheme.num_vars)
            for commitment in commitments
            for z in self.scheme.out_of_domain_points(commitment.root)
        ]

    async def prove(
        self, prover: Prover, statements: list[Statement]
    ) -> list[Statement]:
        for statement in statements:
            await statement.resolved()
        commitments, owners, points = self._group_claims_by_commitment(statements)
        openings = [self._find_opening(prover, c) for c in commitments]
        iop = prover.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        scheme, domain = self.scheme, self.domain
        label = f"whir{statements[0].path}"
        claim_points = self._out_of_domain_claim_points(commitments)

        if len(commitments) == 1:
            f = openings[0].polynomial
            claim_points += points
        else:
            fs = [opening.polynomial for opening in openings]
            point, _ = await _prove_common_point(
                iop, label, domain, fs, owners, points, [s.value for s in statements]
            )
            # Every polynomial at every out-of-domain point of the bundle.
            iop.transcript.write(
                f"{label}/0/out_of_domain_values",
                tuple(
                    g.evaluate(x, in_place=False).constant()
                    for g in fs
                    for x in claim_points
                ),
            )
            alpha = await iop.verifier.challenge(f"{label}/polynomials", domain)
            powers = _powers(alpha, len(fs), domain.one)
            combination = _combination([g.table for g in fs], powers)
            f = MLE(field=domain, variables=fs[0].variables, evaluations=combination)
            claim_points.append(point)

        gamma = await iop.verifier.challenge(f"{label}/0/combination", domain)
        weight = _eq_combination(
            domain,
            claim_points,
            _powers(gamma, len(claim_points), domain.one),
            f.variables,
        )
        # The codewords the iteration's queries are answered from, with
        # their trees: the committed ones, then the one sent last.
        codewords = [(opening.word, opening.tree) for opening in openings]
        for i, (code, count) in enumerate(zip(scheme.codes, self.queries, strict=True)):
            f, weight = await self._prove_rounds(iop, label, i, f, weight)
            is_last = i + 1 == len(scheme.codes)
            if is_last:
                iop.transcript.write(f"{label}/final", table_message(f))
            else:
                # The next codeword, and its values at the out-of-domain
                # samples.
                next_code = scheme.codes[i + 1]
                next_word = next_code.encode(f.to_coefficients().table)
                next_tree = Merkle.from_digests(next_code.leaf_digests(next_word))
                iop.transcript.write(f"{label}/{i + 1}/root", next_tree.root)
                samples = [
                    await iop.verifier.challenge(
                        f"{label}/{i + 1}/out_of_domain/{j}", domain
                    )
                    for j in range(scheme.num_out_of_domain_samples)
                ]
                sample_points = [_univariate_point(z, f.num_vars) for z in samples]
                iop.transcript.write(
                    f"{label}/{i + 1}/out_of_domain_values",
                    tuple(
                        f.evaluate(point, in_place=False).constant()
                        for point in sample_points
                    ),
                )
            # The shift queries, answered with columns of every codeword
            # queried.
            seed = await iop.verifier.challenge_bits(f"{label}/{i}/queries")
            positions = query_positions(seed, code.num_columns, 0, count)
            answers = tuple(
                LayerAnswers(
                    (code.columns_at(word, positions),),
                    tree.open_multiproof(positions),
                )
                for word, tree in codewords
            )
            if not is_last:
                # The samples and the queries become claims on the next
                # codeword.
                gamma = await iop.verifier.challenge(
                    f"{label}/{i + 1}/combination", domain
                )
                coefficients = geometric_sequence(gamma, gamma, len(samples) + count)
                weight = weight + _eq_combination(
                    domain,
                    sample_points,
                    [coefficients[j] for j in range(len(samples))],
                    f.variables,
                )
                of_queries = coefficients.query(range(len(samples), len(coefficients)))
                weight.table.add(
                    _query_claims_table(code, positions, of_queries), out=weight.table
                )
                codewords = [(next_word, next_tree)]
            iop.transcript.write(
                f"{label}/{i}/columns", answers[0] if len(answers) == 1 else answers
            )
        return []

    async def _prove_rounds(
        self, iop, label: str, iteration: int, f: MLE, weight: MLE
    ) -> tuple[MLE, MLE]:
        """Run the sumcheck rounds of `iteration` on the constraint of `f`
        with `weight`: write each round's message and draw its challenge.
        Returns the two tables with the iteration's variables fixed to the
        challenges."""
        evals = None
        for s in range(self.scheme.codes[iteration].folding):
            if evals is None:
                evals = prod_round_evals([f, weight])
            iop.transcript.write(f"{label}/{iteration}/round{s}", evals)
            challenge = await iop.verifier.challenge(
                f"{label}/{iteration}/fold{s}", self.domain
            )
            (f, weight), evals = prod_update_tables(
                [f, weight], f.variables[0], challenge, [False, False]
            )
        return f, weight

    async def verify(
        self, verifier: Verifier, statements: list[Statement]
    ) -> list[Statement]:
        for statement in statements:
            await statement.resolved()
        commitments, owners, points = self._group_claims_by_commitment(statements)
        iop = verifier.iop
        if iop is None:
            raise RuntimeError("this party is not bound to an IOP")
        scheme, domain = self.scheme, self.domain
        label = f"whir{statements[0].path}"
        claim_points = self._out_of_domain_claim_points(commitments)
        claimed = [statement.value for statement in statements]

        if len(commitments) == 1:
            powers = [domain.one]
            claim_points += points
            claim_values = [*commitments[0].out_of_domain_values, *claimed]
        else:
            count = len(commitments)
            point, values = await _verify_common_point(
                verifier, label, domain, count, owners, points, claimed
            )
            # Row `c` holds polynomial `c` at every out-of-domain point of
            # the bundle; at its own commitment's points it must repeat the
            # commitment.
            per_commitment = scheme.num_out_of_domain_samples
            width = count * per_commitment
            sent = await iop.transcript.read(
                f"{label}/0/out_of_domain_values",
                MessageSpace.elements(domain, count * width),
            )
            rows = [sent[c * width : (c + 1) * width] for c in range(count)]
            for c, (row, commitment) in enumerate(zip(rows, commitments, strict=True)):
                own = row[c * per_commitment : (c + 1) * per_commitment]
                if not all(
                    a == b
                    for a, b in zip(own, commitment.out_of_domain_values, strict=True)
                ):
                    raise Rejection(
                        f"{label}: a value at an out-of-domain point differs "
                        "from the commitment's"
                    )
            alpha = await verifier.challenge(f"{label}/polynomials", domain)
            powers = _powers(alpha, count, domain.one)
            claim_values = [
                _weighted_sum(powers, [row[w] for row in rows]) for w in range(width)
            ]
            claim_points.append(point)
            claim_values.append(_weighted_sum(powers, list(values)))

        gamma = await verifier.challenge(f"{label}/0/combination", domain)
        coordinates = [
            FieldVector(domain, [point[k] for point in claim_points])
            for k in range(scheme.num_vars)
        ]
        coefficients = geometric_sequence(domain.one, gamma, len(claim_points))
        # The weight, as the claims it is made of: its table is needed only
        # at the end.
        claims = [(coordinates, coefficients)]
        target = (coefficients * FieldVector(domain, claim_values)).sum()
        # The roots of the codewords the iteration's queries are answered
        # from, and the coefficients that combine their columns: the
        # commitments' with `powers`, then the codeword sent last.
        roots = [commitment.root for commitment in commitments]
        variables_left = scheme.num_vars
        for i, (code, count) in enumerate(zip(scheme.codes, self.queries, strict=True)):
            target, challenges = await self._verify_rounds(verifier, label, i, target)
            claims = [_fix_first_variables(*claim, challenges) for claim in claims]
            variables_left -= len(challenges)
            is_last = i + 1 == len(scheme.codes)
            if is_last:
                final = await iop.transcript.read(
                    f"{label}/final",
                    MessageSpace.table_entries(domain, 1 << variables_left),
                )
            else:
                # The next codeword, and its values at the out-of-domain
                # samples.
                next_root = await iop.transcript.read(
                    f"{label}/{i + 1}/root", MessageSpace.byte_string(DIGEST_LEN)
                )
                samples = [
                    await verifier.challenge(
                        f"{label}/{i + 1}/out_of_domain/{j}", domain
                    )
                    for j in range(scheme.num_out_of_domain_samples)
                ]
                sample_values = await iop.transcript.read(
                    f"{label}/{i + 1}/out_of_domain_values",
                    MessageSpace.elements(domain, scheme.num_out_of_domain_samples),
                )
            # The shift queries, answered with columns of every codeword
            # queried.
            seed = await verifier.challenge_bits(f"{label}/{i}/queries")
            positions = query_positions(seed, code.num_columns, 0, count)
            if not is_last:
                gamma = await verifier.challenge(f"{label}/{i + 1}/combination", domain)
            answers = await iop.transcript.read(f"{label}/{i}/columns")
            if len(roots) == 1:
                answers = (answers,)
            if not isinstance(answers, tuple) or len(answers) != len(roots):
                raise Rejection(f"{label}: iteration {i}: malformed answers")
            opened = [
                _authenticate_columns(
                    code, root, positions, answer, f"{label}: iteration {i}"
                )
                for root, answer in zip(roots, answers, strict=True)
            ]
            columns = _combination(
                [embed(columns, domain) for columns in opened], powers
            )
            folded = code.fold_columns(columns, challenges)
            points = embed(code.points(positions), domain)
            if is_last:
                _check_final_polynomial(final, points, folded, claims, target, label)
            else:
                # The samples and the queries become claims on the next
                # codeword.
                points = FieldVector.concat([FieldVector(domain, samples), points])
                values = FieldVector.concat(
                    [FieldVector(domain, sample_values), folded]
                )
                coefficients = geometric_sequence(gamma, gamma, len(points))
                claims.append((_univariate_point(points, variables_left), coefficients))
                target = target + (coefficients * values).sum()
                roots, powers = [next_root], [domain.one]
        return []

    async def _verify_rounds(
        self, verifier: Verifier, label: str, iteration: int, target
    ) -> tuple:
        """Read the sumcheck rounds of `iteration`, checking each message
        against the running `target`, and draw their challenges. Returns
        the target the last round leaves and the challenges. Raises
        `Rejection` for a message whose values at 0 and 1 do not sum to the
        target."""
        challenges = []
        for s in range(self.scheme.codes[iteration].folding):
            evals = await verifier.iop.transcript.read(
                f"{label}/{iteration}/round{s}", MessageSpace.elements(self.domain, 3)
            )
            if not (evals[0] + evals[1] == target):
                raise Rejection(
                    f"{label}: round {s} of iteration {iteration} does not sum "
                    "to the target"
                )
            challenge = await verifier.challenge(
                f"{label}/{iteration}/fold{s}", self.domain
            )
            target = interpolate_evals(evals, challenge)
            challenges.append(challenge)
        return target, challenges


def _weighted_sum(coefficients: list, values: list) -> FieldElement:
    """Return ``sum_j coefficients[j] * values[j]``."""
    products = [c * v for c, v in zip(coefficients, values, strict=True)]
    total = products[0]
    for product in products[1:]:
        total = total + product
    return total


def _authenticate_columns(
    code: SmoothReedSolomon, root: bytes, positions, answers, where: str
) -> FieldVector:
    """Check the answers to the queries at `positions` on the codeword of
    `code` committed as `root`, and return the opened columns end to end,
    in query order.

    Raises `Rejection`, naming `where`, when `answers` is not a
    `LayerAnswers` with one vector of whole columns and no salts, or when its
    multiproof does not authenticate the columns.
    """
    if (
        not isinstance(answers, LayerAnswers)
        or not isinstance(answers.leaves, tuple)
        or len(answers.leaves) != 1
        or not isinstance(answers.multiproof, bytes)
        or answers.salts != b""
    ):
        raise Rejection(f"{where}: malformed answers")
    try:
        columns = code.check_columns(answers.leaves[0], len(positions))
    except ValueError as error:
        raise Rejection(f"{where}: malformed columns: {error}") from error
    if not Merkle.verify_multiproof(
        root,
        code.num_columns.bit_length() - 1,
        positions,
        answers.multiproof,
        code.leaf_digests_of(columns),
    ):
        raise Rejection(f"{where}: Merkle multiproof rejected")
    return columns


def _check_final_polynomial(
    entries,
    points: FieldVector,
    folded: FieldVector,
    claims: list[tuple[list[FieldVector], FieldVector]],
    target,
    label: str,
) -> None:
    """Make the verifier's last two checks on the polynomial sent at the
    end, given as the `entries` of its table of values.

    - At each of `points`, the points of the queried columns of the last
      codeword, the univariate polynomial with its coefficients takes the
      value the column folds to (`folded`).
    - The sum over the hypercube of its values times the weight's is the
      `target` the last sumcheck round left. The weight is given by its
      `claims`, each the arguments of `_combined_eq_table`.

    Raises `Rejection` when either fails.
    """
    field = points.field
    variables = [
        MLE_Variable(f"whir/final{i}") for i in range(len(entries).bit_length() - 1)
    ]
    final = table_from_message(entries, variables, field)
    at_queries = _evaluate_univariate(final.to_coefficients().table.to_list(), points)
    if at_queries != folded:
        raise Rejection(
            f"{label}: the final polynomial disagrees with the last codeword"
        )
    weight = FieldVector(field, len(entries))
    for claim in claims:
        weight.add(_combined_eq_table(*claim), out=weight)
    if not ((final.table * weight).sum() == target):
        raise Rejection(f"{label}: the final polynomial does not satisfy the target")


class WhirMessages(OracleMessages):
    """Oracle messages compiled with WHIR: a table that a protocol sends is
    committed, and the message is the commitment.

    Built from one `Whir` scheme per table size. `send` commits the table
    under the scheme for its number of variables and writes the
    commitment's Merkle root and out-of-domain values; `receive` reads
    them and names the committed oracle. The evaluation claims on those
    oracles are proven by each scheme's `WhirEval`, which the caller
    registers for `Relation_Eval`. `whir_messages` builds both for a
    security level.

    Tables of ``2^n`` entries for `n` in `sent` are not committed: their
    message is the entries, and both parties name the table by a public
    `TableOracle`.

    :param schemes: The schemes, with different `num_vars`.
    :param sent: The numbers of variables of the tables sent as their
        entries.
    """

    def __init__(self, schemes: Sequence[Whir], sent: Sequence[int] = ()) -> None:
        self.schemes: dict[int, Whir] = {}
        for scheme in schemes:
            if scheme.num_vars in self.schemes:
                raise ValueError(
                    f"two schemes for tables of 2^{scheme.num_vars} entries"
                )
            self.schemes[scheme.num_vars] = scheme
        self.sent = frozenset(sent)
        both = self.sent & self.schemes.keys()
        if both:
            raise ValueError(
                f"tables of 2^n entries for n in {sorted(both)} are both sent and "
                "committed"
            )

    def digest(self) -> bytes:
        """Return a digest of the schemes by table size and of the sizes
        sent as their entries."""
        parts = [b"whir-messages"]
        for num_vars in sorted(self.schemes):
            parts += [int_digest(num_vars), self.schemes[num_vars].digest()]
        parts += [int_digest(num_vars) for num_vars in sorted(self.sent)]
        return chain_digest(parts)

    def _find_scheme(self, num_vars: int) -> Whir:
        """Return the scheme for tables in `num_vars` variables. Raises
        ``ValueError`` when there is none."""
        scheme = self.schemes.get(num_vars)
        if scheme is None:
            raise ValueError(
                f"no scheme for tables of 2^{num_vars} entries; there are "
                f"schemes for 2^n entries with n in {sorted(self.schemes)}"
            )
        return scheme

    def send(self, prover: Prover, label: str, table: MLE) -> Oracle:
        if table.num_vars in self.sent:
            prover.iop.transcript.write(label, table_message(table))
            return TableOracle(table, public=True)
        oracle, _ = self._find_scheme(table.num_vars).commit(table, prover=prover)
        commitment = oracle.commitment
        prover.iop.transcript.write(
            label, (commitment.root, commitment.out_of_domain_values)
        )
        return oracle

    async def receive(
        self, verifier: Verifier, label: str, variables: list, field: object
    ) -> Oracle:
        if len(variables) in self.sent:
            oracle = await super().receive(verifier, label, variables, field)
            return TableOracle(cast("TableOracle", oracle).polynomial, public=True)
        scheme = self._find_scheme(len(variables))
        root, values = await verifier.iop.transcript.read(
            label,
            MessageSpace.product(
                [
                    MessageSpace.byte_string(DIGEST_LEN),
                    MessageSpace.elements(
                        scheme.challenge_domain, scheme.num_out_of_domain_samples
                    ),
                ]
            ),
        )
        return CommittedOracle(
            variables, WhirCommitment(variables, root, values), scheme
        )
